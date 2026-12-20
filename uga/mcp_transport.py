"""Line-oriented JSON-RPC stdio transport with request cancellation support.

The reader runs independently of the handler so cancellation notifications can
be observed while a synchronous request is executing. Handlers still run one at
a time on the serving thread; use :func:`cancelled` in input guards before
performing side effects.
"""

from __future__ import annotations

from contextvars import ContextVar
import json
import math
import queue
import sys
import threading
from contextlib import redirect_stdout
from typing import Callable, TextIO


_CURRENT_CANCEL_EVENT: ContextVar[threading.Event | None] = ContextVar(
    "uga_mcp_current_cancel_event", default=None)


def cancelled() -> bool:
    """Return whether the currently handled request has been cancelled."""
    event = _CURRENT_CANCEL_EVENT.get()
    return event.is_set() if event is not None else False


def cancellation_event():
    """Bind a worker made for this request to the same cancellation signal."""
    return _CURRENT_CANCEL_EVENT.get()


def _id_key(request_id: object) -> str | None:
    """Make JSON-RPC ids comparable without conflating different JSON types."""
    if not (type(request_id) in (str, int) or
            type(request_id) is float and math.isfinite(request_id)):
        return None
    return json.dumps(request_id, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _error_response(request_id: object, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": code, "message": message}}


def serve_stdio(handle: Callable[[dict], dict | None], input_stream: TextIO | None = None,
                output_stream: TextIO | None = None) -> None:
    """Read JSON-RPC lines, call ``handle`` serially, and write response lines.

    The input reader is a daemon thread. It records each request's cancellation
    event before queueing the request, allowing a later
    ``notifications/cancelled`` line to set that event even while ``handle``
    blocks. Notifications other than cancellation are passed to ``handle`` as
    usual. EOF ends the loop after all earlier queued messages are handled.
    """
    if input_stream is None:
        input_stream = sys.stdin
    if output_stream is None:
        output_stream = sys.stdout

    incoming: queue.Queue[tuple[str, object, threading.Event | None]] = queue.Queue()
    pending: dict[str, set[threading.Event]] = {}
    live_inputs: set[threading.Event] = set()
    pending_lock = threading.Lock()

    def read_input() -> None:
        try:
            for line in input_stream:
                try:
                    message = json.loads(line)
                except Exception as exc:
                    incoming.put(("parse_error", exc, None))
                    continue

                if (isinstance(message, dict) and message.get("id") is None and
                        message.get("method") == "notifications/cancelled"):
                    params = message.get("params")
                    request_id = params.get("requestId") if isinstance(params, dict) else None
                    if request_id is not None:
                        key = _id_key(request_id)
                        if key is not None:
                            with pending_lock:
                                for event in pending.get(key, ()):
                                    event.set()
                    # Cancellation is transport state, not a handler call.
                    continue

                event = None
                if isinstance(message, dict) and message.get("id") is not None:
                    event = threading.Event()
                    key = _id_key(message["id"])
                    if key is not None:
                        with pending_lock:
                            pending.setdefault(key, set()).add(event)
                            params = message.get('params')
                            if (message.get('method') == 'tools/call' and isinstance(params, dict)
                                    and params.get('name') in ('start_lumine2', 'delegate_lumine2', 'execute_uga_action', 'uga_live')
                                    and not (params.get('name') == 'uga_live' and isinstance(params.get('arguments'), dict)
                                             and params['arguments'].get('op') in ('status', 'close'))):
                                live_inputs.add(event)
                incoming.put(("message", message, event))
        except Exception as exc:
            incoming.put(("input_error", exc, None))
        finally:
            # A disconnected parent cannot supervise queued or in-flight input.
            with pending_lock:
                for event in live_inputs:
                    event.set()
            incoming.put(("eof", None, None))

    reader = threading.Thread(target=read_input, name="uga-mcp-stdio-reader", daemon=True)
    reader.start()

    while True:
        kind, payload, event = incoming.get()
        if kind == "eof":
            break
        if kind == "parse_error":
            response = _error_response(None, -32700, type(payload).__name__)
        elif kind == "input_error":
            response = _error_response(None, -32603, type(payload).__name__)
        else:
            message = payload
            request_id = message.get("id") if isinstance(message, dict) else None
            valid = (isinstance(message, dict) and
                     message.get("jsonrpc") == "2.0" and
                     isinstance(message.get("method"), str) and
                     (request_id is None or _id_key(request_id) is not None))
            if not valid:
                response = _error_response(None, -32600, "Invalid Request")
            elif event is not None and event.is_set():
                response = _error_response(request_id, -32800, "Request cancelled")
            else:
                token = _CURRENT_CANCEL_EVENT.set(event)
                try:
                    with redirect_stdout(sys.stderr):
                        response = handle(message)
                except Exception as exc:
                    response = _error_response(request_id, -32603, type(exc).__name__)
                finally:
                    _CURRENT_CANCEL_EVENT.reset(token)

                if "id" not in message:
                    response = None
                elif event is not None and event.is_set():
                    response = _error_response(request_id, -32800, "Request cancelled")

            if event is not None and isinstance(message, dict):
                key = _id_key(message.get("id"))
                if key is not None:
                    with pending_lock:
                        live_inputs.discard(event)
                        events = pending.get(key)
                        if events is not None:
                            events.discard(event)
                            if not events:
                                pending.pop(key, None)

        if response is not None:
            try:
                line = json.dumps(response, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError):
                line = json.dumps(_error_response(
                    request_id, -32603, "Response is not JSON serializable"))
            output_stream.write(line + "\n")
            output_stream.flush()
