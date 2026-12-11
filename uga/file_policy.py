"""A file-backed, non-executing bridge for one fresh-frame proposal.

The bridge publishes only caller-supplied frame images, task text, and candidate
actions. It never launches or contacts a model and never executes a proposal.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import stat
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .planner import PlannerError, _candidates, _json, _png, _text


_MAX_TIMEOUT_S = 120.0
_MAX_RESPONSE_BYTES = 16 * 1024
_REQUIRED_RESPONSE_FIELDS = {"request_id", "action_id", "scene", "reason"}


class FilePlanner:
    """Publish a proposal request and wait for its matching response file.

    ``base_url`` and ``model`` are accepted for compatibility with
    :class:`JsonSearchPolicy`, but are intentionally not used or persisted.
    Files are never overwritten or automatically removed. A response must be
    written by an external caller to the exact ``response_path`` in the request.
    """

    def __init__(
        self,
        out: Path,
        timeout_s: float = 30.0,
        cancelled: Callable[[], Any] | None = None,
        poll_s: float = 0.05,
        *,
        clock: Callable[[], float] = time.monotonic,
        pause: Callable[[float], Any] = time.sleep,
        on_request: Callable[..., Any] | None = None,
    ) -> None:
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= _MAX_TIMEOUT_S:
            raise PlannerError("timeout_s must be positive and no greater than 120 seconds")
        if type(poll_s) not in (int, float) or not math.isfinite(poll_s) or poll_s <= 0:
            raise PlannerError("poll_s must be a positive finite number")
        if cancelled is not None and not callable(cancelled):
            raise PlannerError("cancelled must be callable")
        if not callable(clock) or not callable(pause):
            raise PlannerError("clock and pause must be callable")
        if on_request is not None and not callable(on_request):
            raise PlannerError("on_request must be callable")
        try:
            self.out = Path(out).expanduser().resolve()
            self.out.mkdir(parents=True, exist_ok=True)
        except (OSError, TypeError, ValueError) as exc:
            raise PlannerError("out must be a usable directory path") from exc
        if not self.out.is_dir():
            raise PlannerError("out must be a directory")
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self.cancelled = cancelled or (lambda: None)
        self.clock = clock
        self.pause = pause
        self.on_request = on_request
        self._index = 0
        self._index_lock = threading.Lock()
        self._wait_guard = None

    def set_wait_guard(self, guard: Callable[[], Any] | None) -> None:
        """Bind one trial's stop checks without changing published model inputs."""
        if guard is not None and not callable(guard):
            raise PlannerError("wait guard must be callable")
        self._wait_guard = guard

    @staticmethod
    def _exists(path: Path) -> bool:
        # Unlike Path.exists(), lexists also catches a dangling symlink.
        return os.path.lexists(path)

    @staticmethod
    def _write_new(path: Path, data: bytes) -> None:
        """Create a file exclusively; never truncate or replace existing data."""
        try:
            with path.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise PlannerError(f"refusing to overwrite existing file: {path.name}") from exc
        except OSError as exc:
            raise PlannerError(f"could not publish file: {path.name}") from exc

    def _response(self, path: Path, request_id: str, allowed_ids: set[str]) -> dict[str, str]:
        try:
            with path.open("rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise PlannerError("response_path must name a regular file")
                data = stream.read(_MAX_RESPONSE_BYTES + 1)
        except PlannerError:
            raise
        except OSError as exc:
            raise PlannerError("could not read the response file") from exc
        if len(data) > _MAX_RESPONSE_BYTES:
            raise PlannerError("response exceeds 16 KiB")

        value = _json(data)
        if type(value) is not dict or set(value) != _REQUIRED_RESPONSE_FIELDS:
            raise PlannerError("invalid file proposal response schema")
        if any(type(value[field]) is not str for field in _REQUIRED_RESPONSE_FIELDS):
            raise PlannerError("all response fields must be strings")
        if value["request_id"] != request_id:
            raise PlannerError("response request_id does not match this request")
        if value["action_id"] not in allowed_ids:
            raise PlannerError("proposed action id is not in the candidate list")
        scene = _text(value["scene"], "scene", 240, optional=True)
        reason = _text(value["reason"], "reason", 300, optional=True)
        return {"action_id": value["action_id"], "scene": scene, "reason": reason}

    def __call__(
        self,
        base_url: str,
        model: str,
        goal: str,
        png: bytes,
        candidates: list[dict],
        **options: Any,
    ) -> dict[str, str]:
        """Create one request, then accept only its bounded matching response."""
        with self._index_lock:
            self._index += 1
            index = self._index
        stem = f"{index:03d}"
        request_id = f"{stem}-{secrets.token_hex(16)}"
        request_path = self.out / f"{stem}-request.json"
        response_path = self.out / f"{stem}-response.json"

        unknown = set(options) - {"timeout_s", "use_json_schema", "additional_views"}
        if unknown:
            raise PlannerError("unsupported file planner option")
        timeout_s = options.get("timeout_s", self.timeout_s)
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= _MAX_TIMEOUT_S:
            raise PlannerError("timeout_s must be positive and no greater than 120 seconds")
        if "use_json_schema" in options and type(options["use_json_schema"]) is not bool:
            raise PlannerError("use_json_schema must be a boolean")

        task_and_rules = _text(goal, "goal", 2048, multiline=True)
        actions, allowed_ids = _candidates(candidates)
        _png(png)
        additional_views = options.get("additional_views")
        if additional_views is None:
            additional_views = []
        if type(additional_views) is not list or len(additional_views) > 2:
            raise PlannerError("additional_views must contain at most two labeled current-frame images")
        views: list[tuple[str, bytes]] = []
        for view in additional_views:
            if type(view) is not tuple or len(view) != 2:
                raise PlannerError("invalid additional view")
            label, image = view
            label = _text(label, "view label", 120)
            _png(image)
            views.append((label, image))

        image_entries = [{"path": str((self.out / f"{stem}-current.png").resolve()), "label": "current frame"}]
        image_entries.extend(
            {"path": str((self.out / f"{stem}-additional-{number}.png").resolve()), "label": label}
            for number, (label, _image) in enumerate(views, start=1)
        )
        image_paths = [Path(item["path"]) for item in image_entries]
        all_paths = [*image_paths, request_path, response_path]
        if any(self._exists(path) for path in all_paths):
            raise PlannerError("refusing to overwrite an existing request, response, or image file")

        properties = {
            "request_id": {"type": "string", "const": request_id},
            "action_id": {"type": "string", "enum": sorted(allowed_ids)},
            "scene": {"type": "string", "maxLength": 240},
            "reason": {"type": "string", "maxLength": 300},
        }
        request = {
            "request_id": request_id,
            "task_and_rules": task_and_rules,
            "images": image_entries,
            "actions": actions,
            "response_path": str(response_path.resolve()),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "uga_file_proposal",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": ["request_id", "action_id", "scene", "reason"],
                        "additionalProperties": False,
                    },
                },
            },
        }
        try:
            # Keep each protocol field readable by bounded line-oriented clients;
            # a compact one-line request can hide response_path behind truncation.
            request_bytes = json.dumps(request, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, UnicodeError) as exc:
            raise PlannerError("could not encode the file planner request") from exc

        # Save only the supplied current frame and its (optional) labeled crops.
        # The request itself is deliberately published last.
        for path, data in zip(image_paths, [png, *(image for _label, image in views)]):
            self._write_new(path, data)
        self._write_new(request_path, request_bytes)

        deadline = self.clock() + float(timeout_s)
        if self.on_request is not None:
            # Keep the callback payload limited to the public request location.
            self.on_request({"index": index, "request_path": str(request_path.resolve())})

        while True:
            # The guard may raise its own cancellation exception; it is allowed
            # to propagate and, in all cases, no fallback action is produced.
            if self._wait_guard is not None:
                self._wait_guard()
            if self.cancelled():
                raise PlannerError("file planner cancelled")
            now = self.clock()
            if now >= deadline:
                raise PlannerError("file planner response timed out")
            if self._exists(response_path):
                try:
                    if response_path.is_symlink():
                        raise PlannerError("response_path must not be a symlink")
                except OSError as exc:
                    raise PlannerError("could not inspect the response file") from exc
                return self._response(response_path, request_id, allowed_ids)
            self.pause(min(self.poll_s, deadline - now))
