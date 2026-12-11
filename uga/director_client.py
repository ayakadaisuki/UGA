"""One-call OpenAI-compatible visual director, using only the standard library.

No environment/config-file discovery, logging, desktop imports or game input.
An injected ``transport(request, timeout)`` returns bytes or a urllib-style
response with ``read``/``close``. It must perform at most one request and must
not log headers/body or follow redirects. The default urllib opener disables
proxies and ALL redirects so credentials never migrate to another endpoint.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .director_protocol import (DirectorDecision, DirectorProtocolError, SYSTEM_RULES,
                                decision_schema, parse_decision, registered_ids, strict_json)

MAX_JPEG_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 256 * 1024
MAX_REQUEST_BYTES = 9 * 1024 * 1024
MAX_REFERENCE_IMAGES = 2
_MAX_PIXELS = 3840 * 2160
_MAX_SIDE = 4096

# Match only complete, locally defined protocol messages. Never retain an
# arbitrary exception string, interpolate server values, or use prefix matches.
_PROTOCOL_FAILURES = {
    "decision must contain exactly the required fields": ("required_fields", "decision"),
    "invalid decision action": ("action_enum", "action"),
    "task is exclusive to navigate or consult": ("action_combination", "task"),
    "max_steps is exclusive to navigate": ("action_combination", "max_steps"),
    "controls must be an array": ("array_type", "controls"),
    "direct requires one to three controls": ("control_count", "controls"),
    "controls are exclusive to direct": ("action_combination", "controls"),
    "destination is exclusive to teleport": ("action_combination", "destination"),
    "interaction is exclusive to interact": ("action_combination", "interaction"),
    "control must be an object with an op": ("control_object_or_op", "controls"),
    "invalid control fields or op": ("control_fields_or_op", "controls"),
    "invalid control op": ("control_op", "controls.op"),
    "invalid control keys": ("control_keys_type", "controls.keys"),
    "invalid walk keys": ("key_vocabulary_or_duplicates", "controls.walk.keys"),
    "walk keys must be an array": ("array_type", "controls.walk.keys"),
    "invalid walk combination": ("control_combination", "controls.walk"),
    "invalid look combination": ("control_combination", "controls.look"),
    "invalid jump_forward combination": ("control_combination", "controls.jump_forward"),
    "decision controls must be validated immutable controls": ("controls_type", "controls"),
    "duplicate JSON field": ("json_duplicate_field", "decision"),
    "nonfinite JSON number": ("json_nonfinite_number", "decision"),
    "invalid strict JSON": ("json_syntax", "decision"),
    "JSON exceeds size limit": ("size_limit", "decision"),
    "JSON exceeds size limit or is not text": ("text_type_or_size", "decision"),
    "invalid JSON encoding": ("text_encoding", "decision"),
    "decision exceeds size limit": ("size_limit", "decision"),
    "invalid decision encoding": ("text_encoding", "decision"),
    "decision must be bounded JSON text": ("text_type_or_size", "decision"),
    "expected one complete JSON fence": ("json_fence", "decision"),
}
for _field in ("assessment", "evidence", "reason", "task", "expected"):
    _PROTOCOL_FAILURES[f"invalid {_field}: expected bounded text"] = ("text_type_or_length", _field)
    _PROTOCOL_FAILURES[f"invalid {_field}: control character"] = ("text_control_character", _field)
for _label, _field in (("confidence", "confidence"), ("max_steps", "max_steps"),
                       ("walk seconds", "controls.walk.seconds"), ("look seconds", "controls.look.seconds"),
                       ("look dx", "controls.look.dx"), ("look dy", "controls.look.dy"),
                       ("jump_forward seconds", "controls.jump_forward.seconds"),
                       ("jump_seconds", "controls.jump_forward.jump_seconds")):
    _PROTOCOL_FAILURES[f"invalid {_label}: numeric type"] = ("numeric_type", _field)
    _PROTOCOL_FAILURES[f"invalid {_label}: outside finite bounds"] = ("numeric_bounds", _field)
for _field in ("destination", "interaction"):
    _PROTOCOL_FAILURES[f"invalid {_field}: expected registered ID"] = ("invalid_registered_id", _field)
    _PROTOCOL_FAILURES[f"invalid {_field}: unregistered ID"] = ("unregistered_id", _field)
for _field in ("registry", "destinations", "interactions"):
    for _reason, _code in (("expected registered IDs", "registry_type"),
                           ("registered ID", "registry_id"), ("duplicate ID", "registry_duplicate_id")):
        _PROTOCOL_FAILURES[f"invalid {_field}: {_reason}"] = (_code, _field)
del _field, _label, _reason, _code


def _safe_protocol_error(error: DirectorProtocolError) -> dict[str, str]:
    # args is checked without calling str()/repr() on unknown exception values.
    message = error.args[0] if len(error.args) == 1 and type(error.args[0]) is str else None
    code, field_name = _PROTOCOL_FAILURES.get(message, ("unclassified", "decision"))
    return {"code": code, "field": field_name}


class DirectorClientError(RuntimeError):
    """Sanitized failure: stable type/status only; never request/response content."""

    def __init__(self, kind: str, status: int | None = None):
        self.kind = kind
        self.status = status if type(status) is int and 100 <= status <= 599 else None
        message = f"director request failed: type={kind}"
        if self.status is not None:
            message += f" status={self.status}"
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class DirectorConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    timeout_s: float = 30
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        _normalize_base_url(self.base_url)
        _timeout(self.timeout_s)
        if (type(self.model) is not str or not self.model.strip() or len(self.model) > 256 or
                not self.model.isprintable()):
            raise DirectorClientError("invalid_config")
        if (type(self.api_key) is not str or len(self.api_key) > 8192 or
                any(not 33 <= ord(ch) <= 126 for ch in self.api_key)):
            raise DirectorClientError("invalid_config")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 8192:
            raise DirectorClientError("invalid_config")


def _timeout(value: Any) -> float:
    if type(value) not in (int, float):
        raise DirectorClientError("invalid_timeout")
    try:
        valid = math.isfinite(value) and 0 < value <= 120
    except (OverflowError, ValueError):
        valid = False
    if not valid:
        raise DirectorClientError("invalid_timeout")
    return float(value)


def _normalize_base_url(value: Any) -> str:
    if (type(value) is not str or not 1 <= len(value) <= 2048 or not value.isascii() or
            any(ch.isspace() or ord(ch) < 33 for ch in value) or "\\" in value):
        raise DirectorClientError("invalid_base_url")
    try:
        parts = urllib.parse.urlsplit(value)
        valid = (parts.scheme in {"http", "https"} and parts.hostname and
                 parts.username is None and parts.password is None and not parts.query and not parts.fragment)
        if parts.port is not None and not 1 <= parts.port <= 65535:
            valid = False
    except ValueError:
        raise DirectorClientError("invalid_base_url") from None
    if not valid:
        raise DirectorClientError("invalid_base_url")
    path = parts.path.rstrip("/")
    # The configured value is an API base, not a chat/models resource URL.
    if ("//" in path or any(segment in {".", ".."} for segment in path.split("/")) or
            "%" in path or path.endswith(("/chat/completions", "/models")) or
            path.endswith("/v1/v1")):
        raise DirectorClientError("invalid_base_url")
    if not path.endswith("/v1"):
        path += "/v1"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _configuration(config: Any) -> DirectorConfig:
    if type(config) is DirectorConfig:
        return config
    try:
        def get(name, default=None):
            return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)
        return DirectorConfig(base_url=get("base_url"), api_key=get("api_key", ""), model=get("model"),
                              timeout_s=get("timeout_s", 30), max_tokens=get("max_tokens", 1024))
    except DirectorClientError:
        raise
    except Exception:
        raise DirectorClientError("invalid_config") from None


def _bounded_text(value: Any, limit: int, *, nonempty: bool = False) -> str:
    if (type(value) is not str or len(value) > limit or (nonempty and not value.strip()) or
            any(0xD800 <= ord(ch) <= 0xDFFF or ord(ch) < 32 and ch not in "\n\t" for ch in value)):
        raise DirectorClientError("invalid_context")
    return value


def _jpeg_url(raw: bytes) -> str:
    """Bound compressed size and SOF dimensions without decoding image pixels.

    This is a structural header check, not a JPEG decoder. The caller supplies
    an already encoded JPEG, so no Pillow or opaque image object is needed.
    """
    if (type(raw) is not bytes or not 16 <= len(raw) <= MAX_JPEG_BYTES or
            not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9")):
        raise DirectorClientError("invalid_image")
    position = 2
    saw_frame = False
    for _ in range(4096):
        if position >= len(raw) - 2 or raw[position] != 0xFF:
            break
        while position < len(raw) and raw[position] == 0xFF:
            position += 1
        if position >= len(raw):
            break
        marker = raw[position]
        position += 1
        if marker in {0, 0xD8, 0xD9, 0x01} or 0xD0 <= marker <= 0xD7 or position + 2 > len(raw):
            break
        length = int.from_bytes(raw[position:position + 2], "big")
        stop = position + length
        if length < 2 or stop > len(raw) - 2:
            break
        if marker in {0xC0, 0xC1, 0xC2}:
            if saw_frame or length < 8:
                break
            precision = raw[position + 2]
            height = int.from_bytes(raw[position + 3:position + 5], "big")
            width = int.from_bytes(raw[position + 5:position + 7], "big")
            channels = raw[position + 7]
            if (precision != 8 or channels not in {1, 3} or length != 8 + 3 * channels or
                    not 1 <= width <= _MAX_SIDE or not 1 <= height <= _MAX_SIDE or
                    width * height > _MAX_PIXELS):
                break
            saw_frame = True
        elif marker == 0xDA:
            if not saw_frame or length < 6:
                break
            channels = raw[position + 2]
            if channels not in {1, 3} or length != 6 + 2 * channels or stop >= len(raw) - 2:
                break
            return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
        elif marker in {0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            break  # only ordinary 8-bit baseline/extended/progressive screenshots
        position = stop
    raise DirectorClientError("invalid_image")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _header_values(headers, name):
    if headers is None:
        return []
    if hasattr(headers, "get_all"):
        return headers.get_all(name, [])
    value = headers.get(name)
    return [] if value is None else [value]


def _safe_status(value):
    return value if type(value) is int and 100 <= value <= 599 else None


class DirectorClient:
    """Single owner; no retries, repair calls, automatic history, or raw logs.

    ``timeout_s`` per operation may only tighten the configured timeout. It is
    a wall-clock budget covering request preparation and the single exchange.
    A daemon transport worker lets the caller stop waiting even on stalled
    response headers; late bytes never become a decision. Injected transports
    must honor the supplied remaining timeout and perform no retries themselves.
    """

    def __init__(self, config: DirectorConfig | Any, *, transport=None):
        self.config = _configuration(config)
        self.base_url = _normalize_base_url(self.config.base_url)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self._transport = transport if transport is not None else self._open
        if not callable(self._transport):
            raise DirectorClientError("invalid_transport")
        self.last_metadata: dict[str, Any] = {}

    def _open(self, request, timeout):
        return self._opener.open(request, timeout=timeout)

    def _begin(self, operation: str, timeout_s: float | None):
        started = time.monotonic()
        self.last_metadata = {"operation": operation, "status": None, "latency_ms": 0.0, "request_count": 0}
        budget = self.config.timeout_s if timeout_s is None else min(self.config.timeout_s, _timeout(timeout_s))
        return started, started + budget

    def _metadata_error(self, error):
        self.last_metadata["error"] = error.kind
        if error.status is not None:
            self.last_metadata["status"] = error.status

    def _elapsed(self, started):
        self.last_metadata["latency_ms"] = round(max(0, time.monotonic() - started) * 1000, 3)

    def _request(self, resource: str, payload: dict | None, deadline: float) -> bytes:
        if payload is None:
            body = None
        else:
            try:
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            except (ValueError, TypeError, UnicodeError, RecursionError):
                raise DirectorClientError("invalid_request") from None
            if len(body) > MAX_REQUEST_BYTES:
                raise DirectorClientError("request_too_large")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DirectorClientError("timeout")
        request = urllib.request.Request(self.base_url + resource, data=body,
                                         method="GET" if payload is None else "POST")
        request.add_header("Accept", "application/json")
        request.add_header("User-Agent", "UGA-Director/0.1")
        request.add_header("Accept-Encoding", "identity")
        if body is not None:
            request.add_header("Content-Type", "application/json")
        if self.config.api_key:
            request.add_header("Authorization", "Bearer " + self.config.api_key)
        done = threading.Event()
        expired = threading.Event()
        result: dict[str, Any] = {}

        def run():
            response = None
            try:
                response = self._transport(request, remaining)
                if expired.is_set() or time.monotonic() >= deadline:
                    raise DirectorClientError("timeout")
                if type(response) is bytes:
                    result["status"] = 200
                    data = response
                else:
                    status = _safe_status(getattr(response, "status", None))
                    if status is None and hasattr(response, "getcode"):
                        status = _safe_status(response.getcode())
                    result["status"] = status
                    if status != 200:
                        raise DirectorClientError("http_error", status)
                    # Custom transports may expose a final URL. A changed URL is
                    # never trusted, even if the custom transport followed it.
                    if hasattr(response, "geturl") and response.geturl() != request.full_url:
                        raise DirectorClientError("redirect_blocked", status)
                    headers = getattr(response, "headers", None)
                    encodings = _header_values(headers, "Content-Encoding")
                    if len(encodings) > 1 or encodings and encodings[0].strip().lower() != "identity":
                        raise DirectorClientError("unsupported_response", status)
                    lengths = _header_values(headers, "Content-Length")
                    length = None
                    if lengths:
                        if len(lengths) != 1 or re.fullmatch(r"[0-9]{1,10}", lengths[0].strip()) is None:
                            raise DirectorClientError("invalid_response", status)
                        length = int(lengths[0])
                        if length > MAX_RESPONSE_BYTES:
                            raise DirectorClientError("response_too_large", status)
                    chunks = []
                    total = 0
                    read = getattr(response, "read1", response.read)
                    while total <= MAX_RESPONSE_BYTES:
                        if expired.is_set() or time.monotonic() >= deadline:
                            raise DirectorClientError("timeout")
                        chunk = read(min(16_384, MAX_RESPONSE_BYTES + 1 - total))
                        if type(chunk) is not bytes:
                            raise DirectorClientError("invalid_response", status)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                    data = b"".join(chunks)
                    if length is not None and len(data) != length:
                        raise DirectorClientError("invalid_response", status)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise DirectorClientError("response_too_large", result.get("status"))
                result["data"] = data
            except DirectorClientError as error:
                result["error"] = DirectorClientError(error.kind, error.status)
            except urllib.error.HTTPError as error:
                result["status"] = _safe_status(error.code)
                result["error"] = DirectorClientError("http_error", result["status"])
                # Never read the error body: servers may echo credentials/body.
                try:
                    error.close()
                except Exception:
                    pass
            except (OSError, urllib.error.URLError) as error:
                # OSError covers urllib's socket failures. A URLError reason can
                # contain arbitrary URLs/secrets; never stringify or retain it.
                timeout = isinstance(error, TimeoutError) or (isinstance(error, urllib.error.URLError) and
                                                              isinstance(error.reason, TimeoutError))
                result["error"] = DirectorClientError("timeout" if timeout else "transport_error")
            except Exception:
                result["error"] = DirectorClientError("transport_error")
            finally:
                if response is not None and hasattr(response, "close"):
                    try:
                        response.close()
                    except Exception:
                        pass
                done.set()

        self.last_metadata["request_count"] = 1
        worker = threading.Thread(target=run, name="uga-director-http", daemon=True)
        worker.start()
        if not done.wait(max(0, deadline - time.monotonic())):
            expired.set()
            self.last_metadata["status"] = result.get("status")
            raise DirectorClientError("timeout")
        self.last_metadata["status"] = result.get("status")
        if time.monotonic() >= deadline:
            raise DirectorClientError("timeout")
        if "error" in result:
            raise result["error"] from None
        return result["data"]

    def _json(self, raw):
        try:
            return strict_json(raw, limit=MAX_RESPONSE_BYTES)
        except DirectorProtocolError:
            raise DirectorClientError("invalid_json") from None

    def _check_secret(self, text):
        if self.config.api_key and self.config.api_key in text:
            raise DirectorClientError("unsafe_response")

    def list_models(self, *, timeout_s: float | None = None) -> list[str]:
        started, deadline = self._begin("list_models", timeout_s)
        try:
            payload = self._json(self._request("/models", None, deadline))
            if type(payload) is not dict or payload.get("error") is not None:
                raise DirectorClientError("invalid_response")
            data = payload.get("data")
            if type(data) is not list or len(data) > 512:
                raise DirectorClientError("invalid_response")
            models = []
            for record in data:
                if (type(record) is not dict or type(record.get("id")) is not str or
                        not 1 <= len(record["id"]) <= 256 or not record["id"].strip() or
                        not record["id"].isprintable()):
                    raise DirectorClientError("invalid_response")
                self._check_secret(record["id"])
                if record["id"] not in models:
                    models.append(record["id"])
            if time.monotonic() >= deadline:
                raise DirectorClientError("timeout")
            return models
        except DirectorClientError as error:
            self._metadata_error(error)
            raise
        finally:
            self._elapsed(started)

    def decide(self, current_jpeg: bytes, task: str, history: Sequence | str = (), rules: str = "", *,
               destinations=(), interactions=(), timeout_s: float | None = None,
               reference_jpegs: Sequence[bytes] = (), knowledge: str = "") -> DirectorDecision:
        """Send current JPEG + bounded context once; return a validated proposal.

        Up to two reference JPEGs are explicitly HISTORICAL, never observations
        of the current state. ``knowledge`` contains read-only KB search/get
        records supplied by the controller. ``consult`` requests another lookup;
        this client never performs that lookup or loops automatically.
        """
        started, deadline = self._begin("decide", timeout_s)
        try:
            task = _bounded_text(task, 8192, nonempty=True)
            rules = _bounded_text(rules, 8192)
            knowledge = _bounded_text(knowledge, 16_384)
            if isinstance(history, str):
                history = _bounded_text(history, 16_384)
            elif type(history) not in (list, tuple) or len(history) > 16:
                raise DirectorClientError("invalid_history")
            try:
                history_json = json.dumps(history, ensure_ascii=False, allow_nan=False)
                if len(history_json) > 16_384:
                    raise DirectorClientError("invalid_history")
            except (TypeError, ValueError, UnicodeError, RecursionError):
                raise DirectorClientError("invalid_history") from None
            if (not isinstance(reference_jpegs, Sequence) or isinstance(reference_jpegs, (str, bytes, bytearray)) or
                    len(reference_jpegs) > MAX_REFERENCE_IMAGES):
                raise DirectorClientError("invalid_reference_images")
            current_url = _jpeg_url(current_jpeg)
            reference_urls = [_jpeg_url(image) for image in reference_jpegs]
            destination_ids = registered_ids(destinations, "destinations")
            interaction_ids = registered_ids(interactions, "interactions")
            context = {"task": task, "history": history, "rules": rules, "knowledge": knowledge,
                       "registered_destinations": sorted(destination_ids),
                       "registered_interactions": sorted(interaction_ids)}
            content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False, allow_nan=False)}]
            for index, url in enumerate(reference_urls, 1):
                content.extend(({"type": "text", "text": f"HISTORICAL reference #{index}; NOT the current observation."},
                                {"type": "image_url", "image_url": {"url": url}}))
            content.extend(({"type": "text", "text": "CURRENT observation JPEG. Base this turn's evidence and decision on THIS image."},
                            {"type": "image_url", "image_url": {"url": current_url}}))
            system = SYSTEM_RULES + "\nJSON Schema:\n" + json.dumps(
                decision_schema(destinations=destination_ids, interactions=interaction_ids), separators=(",", ":"))
            body = {"model": self.config.model, "messages": [{"role": "system", "content": system},
                                                             {"role": "user", "content": content}],
                    "max_tokens": self.config.max_tokens, "temperature": 0, "n": 1, "stream": False,
                    "response_format": {"type": "json_object"}}
            payload = self._json(self._request("/chat/completions", body, deadline))
            if type(payload) is not dict or payload.get("error") is not None:
                raise DirectorClientError("invalid_response")
            choices = payload.get("choices")
            if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
                raise DirectorClientError("invalid_choices")
            choice = choices[0]
            finish = choice.get("finish_reason")
            if finish is not None:
                if type(finish) is str and finish in {"stop", "length", "tool_calls", "content_filter", "function_call"}:
                    self.last_metadata["finish_reason"] = finish
                if finish != "stop":
                    raise DirectorClientError("unfinished_response")
            if payload.get("truncated", False) is not False or choice.get("truncated", False) is not False:
                raise DirectorClientError("unfinished_response")
            message = choice.get("message")
            if (type(message) is not dict or message.get("role", "assistant") != "assistant" or
                    type(message.get("content")) is not str or message.get("tool_calls") or
                    message.get("function_call") or message.get("refusal")):
                raise DirectorClientError("invalid_message")
            usage = payload.get("usage", {})
            if type(usage) is not dict:
                raise DirectorClientError("invalid_usage")
            clean_usage = {}
            for field_name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(field_name)
                if value is not None:
                    if type(value) is not int or not 0 <= value <= 2**31 - 1:
                        raise DirectorClientError("invalid_usage")
                    clean_usage[field_name] = value
            self.last_metadata["usage"] = clean_usage
            self._check_secret(message["content"])
            try:
                decision = parse_decision(message["content"], destinations=destination_ids, interactions=interaction_ids)
            except DirectorProtocolError as error:
                self.last_metadata["protocol_error"] = _safe_protocol_error(error)
                raise DirectorClientError("invalid_decision") from None
            if time.monotonic() >= deadline:
                raise DirectorClientError("timeout")
            return decision
        except DirectorProtocolError:
            error = DirectorClientError("invalid_registry")
            self._metadata_error(error)
            raise error from None
        except DirectorClientError as error:
            self._metadata_error(error)
            raise
        finally:
            self._elapsed(started)

    chat = decide
