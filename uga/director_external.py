"""Lease-owning worker for one configured, registered local ``run(context)`` script.

The model supplies only a registered ID to its parent controller. This worker
accepts no source code, script path, keys or coordinates from that model. It
pins the registry, snapshots and hashes the script bytes, then compiles and
executes those same bytes in this process while holding the common input lease.
Registered scripts remain trusted, reviewed Python; restricted builtins reduce
accidental capability use and are not an adversarial Python sandbox.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

from . import director_native as native
from .director import read_registry, registry_digest

MAX_SCRIPT_BYTES = 64 * 1024
MAX_CONTEXT_OPERATIONS = 128
CHECK_INTERVAL = .01
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_CAPTURE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}(?:\.png)?", re.ASCII)
_ALLOWED_KEYS = frozenset({"f", "m", "esc"})


class DirectorExternalError(RuntimeError):
    """Terminal worker failure; no automatic replay and no raw script exception."""

    def __init__(self, code: str, receipt: dict[str, Any]):
        self.code = code
        self.receipt = dict(receipt)
        self.retry_allowed = False
        super().__init__(f"external worker failed: type={code}; no retry")


class _Failure(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _number(value, maximum, *, positive=False):
    if type(value) not in (int, float):
        raise _Failure("invalid_duration")
    try:
        valid = math.isfinite(value) and (0 < value if positive else 0 <= value) and value <= maximum
    except (OverflowError, ValueError):
        valid = False
    if not valid:
        raise _Failure("invalid_duration")
    return float(value)


def _set_cursor_position(x: int, y: int) -> bool:
    """Absolute physical screen pixels; called only inside a guarded lease."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    setter = user32.SetCursorPos
    setter.argtypes = [ctypes.c_int, ctypes.c_int]
    setter.restype = wintypes.BOOL
    return bool(setter(x, y))


class _ExternalInputSession(native._InputSession):
    """Extend the native once-only release ledger to the left mouse button."""

    _LEFT = "mouse:left"

    def __init__(self, backend, target, deadline):
        super().__init__(backend, target)
        self._deadline = deadline

    def press(self, key):
        native._guard(self.native, self.target)
        _check_deadline(self._deadline)
        self.pending.append(key)
        self.input_sent = True
        if self.native.inputs.set_key(key, True) is not True:
            raise _Failure("keydown_not_accepted")

    def press_left(self):
        native._guard(self.native, self.target)
        _check_deadline(self._deadline)
        self.pending.append(self._LEFT)  # An uncertain down still needs one up.
        self.input_sent = True
        if self.native.inputs.set_mouse_button("left", True) is not True:
            raise _Failure("mouse_down_not_accepted")

    def release(self, key):
        if key != self._LEFT:
            return super().release(key)
        if key not in self.pending:
            return True
        self.pending.remove(key)  # A failed release is recorded, never retried.
        try:
            if self.native.inputs.set_mouse_button("left", False) is not True:
                self.release_errors.append("left:not_accepted")
                return False
        except BaseException as error:
            self.release_errors.append("left:" + type(error).__name__)
            return False
        return True


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise _Failure("deadline_exceeded")


@contextmanager
def _script_deadline(deadline, filename):
    """Interrupt pure Python script loops, preserving the worker's prior trace."""
    previous = sys.gettrace()
    def trace(frame, event, _arg):
        if frame.f_code.co_filename == filename:
            if event in {"line", "call"}:
                _check_deadline(deadline)
            return trace
        return None
    sys.settrace(trace)
    try:
        _check_deadline(deadline)
        yield
        _check_deadline(deadline)
    finally:
        sys.settrace(previous)


class ExternalContext:
    """The script's four public capabilities: key, click, capture and wait.

    Click coordinates are client-area physical pixels selected by the reviewed
    script, never request/model parameters. Each click takes its own screenshot
    and requires matching live client dimensions before moving the cursor.
    """

    __slots__ = ("_native", "_target", "_session", "_out", "_deadline", "_operations", "_captures")

    def __init__(self, backend, target, session, out, deadline):
        self._native = backend
        self._target = target
        self._session = session
        self._out = out
        self._deadline = deadline
        self._operations = 0
        self._captures: list[dict] = []

    def _check(self):
        _check_deadline(self._deadline)
        native._guard(self._native, self._target)
        _check_deadline(self._deadline)

    def _operation(self):
        self._check()
        if self._operations >= MAX_CONTEXT_OPERATIONS:
            raise _Failure("operation_budget_exceeded")
        self._operations += 1

    def _wait(self, seconds):
        self._check()
        end = time.monotonic() + seconds
        if end > self._deadline:
            raise _Failure("deadline_exceeded")
        while True:
            self._check()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            delay = min(CHECK_INTERVAL, remaining, self._deadline - time.monotonic())
            if delay <= 0:
                _check_deadline(self._deadline)
                continue
            time.sleep(delay)

    def _release(self):
        self._session.release_all()
        if self._session.release_errors:
            raise _Failure("input_release_failed")

    def key(self, key: str, seconds: float = .08):
        self._operation()
        if type(key) is not str or key not in _ALLOWED_KEYS:
            raise _Failure("invalid_key")
        seconds = _number(seconds, .2, positive=True)
        if time.monotonic() + seconds > self._deadline:
            raise _Failure("deadline_exceeded")
        try:
            self._check()
            self._session.press(key)
            self._wait(seconds)
        finally:
            self._release()

    def wait(self, seconds: float):
        self._operation()
        self._wait(_number(seconds, 10))

    def capture(self, name: str):
        self._operation()
        if type(name) is not str or _CAPTURE_NAME.fullmatch(name) is None:
            raise _Failure("invalid_capture_name")
        filename = name if name.endswith(".png") else name + ".png"
        self._check()
        record = native._observe(self._native, self._target, self._out / filename)
        self._check()
        self._captures.append(dict(record))
        return dict(record)

    def click(self, x: int, y: int, seconds: float = .08):
        self._operation()
        if type(x) is not int or type(y) is not int:
            raise _Failure("invalid_click")
        seconds = _number(seconds, .2, positive=True)
        observed = self.capture(f"click-{self._operations:03d}-before")
        size = observed.get("size")
        if (type(size) not in (list, tuple) or len(size) != 2 or
                any(type(side) is not int or not 1 <= side <= 8192 for side in size) or
                size[0] * size[1] > 16_777_216 or not 0 <= x < size[0] or not 0 <= y < size[1]):
            raise _Failure("click_outside_observed_client")
        self._check()
        try:
            with self._native.physical_pixels():
                # Match the screenshot's physical pixels for both geometry checks.
                rect = self._native.gui.GetClientRect(self._target.hwnd)
                if type(rect) not in (tuple, list) or tuple(rect) != (0, 0, size[0], size[1]):
                    raise _Failure("client_size_changed")
                point = self._native.gui.ClientToScreen(self._target.hwnd, (x, y))
                if (type(point) not in (tuple, list) or len(point) != 2 or
                        any(type(n) is not int or not -(2**31) <= n < 2**31 for n in point)):
                    raise _Failure("invalid_client_position")
                if time.monotonic() + seconds > self._deadline:
                    raise _Failure("deadline_exceeded")
                self._check()  # Immediately before cursor movement.
                self._session.input_sent = True
                if _set_cursor_position(*point) is not True:
                    raise _Failure("cursor_move_not_accepted")
                self._check()  # Immediately before left-button down.
                if tuple(self._native.gui.GetClientRect(self._target.hwnd)) != tuple(rect):
                    raise _Failure("client_size_changed")
                if tuple(self._native.gui.ClientToScreen(self._target.hwnd, (x, y))) != tuple(point):
                    raise _Failure("client_position_changed")
                self._session.press_left()
                self._wait(seconds)
        finally:
            self._release()


def _read_registered(registry, group, identifier, expected_registry_hash):
    if (group not in {"destinations", "interactions"} or type(identifier) is not str or
            _SAFE_ID.fullmatch(identifier) is None or type(expected_registry_hash) is not str or
            _SHA256.fullmatch(expected_registry_hash) is None):
        raise _Failure("invalid_registration_request")
    actions = read_registry(registry)
    if registry_digest(actions) != expected_registry_hash:
        raise _Failure("registry_changed")
    entry = actions.get(group, {}).get(identifier)
    if type(entry) is not dict or entry.get("verified") is not True:
        raise _Failure("unregistered_action")
    if type(entry.get("sha256")) is not str or _SHA256.fullmatch(entry["sha256"]) is None:
        raise _Failure("invalid_script_digest")
    # Model/caller data never becomes script arguments. Backends must implement
    # run(context) and keep their fixed constants in the reviewed script itself.
    if entry.get("args", []) != []:
        raise _Failure("script_arguments_not_supported")
    timeout = _number(entry.get("timeout_s", 30), 180, positive=True)
    if timeout < 1:
        raise _Failure("invalid_duration")
    script = Path(entry["script"])
    if script.suffix != ".py" or not script.is_file():
        raise _Failure("invalid_script")
    deadline = time.monotonic() + timeout
    with script.open("rb") as stream:
        source = stream.read(MAX_SCRIPT_BYTES + 1)
    if not 0 < len(source) <= MAX_SCRIPT_BYTES:
        raise _Failure("script_size_exceeded")
    if hashlib.sha256(source).hexdigest() != entry["sha256"]:
        raise _Failure("script_changed")
    return source, deadline, entry["sha256"]


def _compile_script(source, filename):
    # No import/open/exec/eval/subprocess API is provided to registered scripts.
    builtins = {"range": range, "len": len, "min": min, "max": max, "abs": abs,
                "round": round, "enumerate": enumerate, "Exception": Exception,
                "ValueError": ValueError, "RuntimeError": RuntimeError}
    namespace = {"__builtins__": builtins, "__name__": "registered_director_action"}
    exec(compile(source, filename, "exec", dont_inherit=True), namespace, namespace)
    function = namespace.get("run")
    if (not inspect.isfunction(function) or inspect.isgeneratorfunction(function) or
            inspect.iscoroutinefunction(function) or inspect.isasyncgenfunction(function) or
            function.__code__.co_argcount != 1 or function.__code__.co_kwonlyargcount != 0 or
            function.__code__.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)):
        raise _Failure("script_run_contract")
    return function


def _write_receipt(out, receipt):
    with out.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def execute_registered(*, registry: Path, group: str, identifier: str, registry_sha256: str,
                       pid: int, hwnd: int, out: Path) -> dict[str, Any]:
    """Execute once in the current worker; every native action owns one lease."""
    out = Path(out)
    target = native.GameTarget(pid, hwnd)
    evidence = out.parent / (out.stem + "-evidence")
    receipt: dict[str, Any] = {"source": "registered_director_external", "group": group,
        "id": identifier, "pid": pid, "hwnd": hwnd, "registry_sha256": registry_sha256,
        "input_sent": False, "inputs_released": True, "accepted": False, "terminal": False,
        "before": None, "after": None, "retry_allowed": False, "success_verified": False,
        "receipt_path": str(out), "evidence_path": str(evidence)}
    ready = False
    session = context = None
    stage = "evidence_prepare"
    failure = None
    try:
        if out.suffix.lower() != ".json" or out.exists():
            raise _Failure("receipt_already_exists_or_invalid")
        out.parent.mkdir(parents=True, exist_ok=True)
        evidence.mkdir(exist_ok=False)  # Reserve the run before native/input work.
        ready = True
        stage = "safety_load"
        safety = native._load_safety()
        stage = "lease"
        with safety.ControllerLease(native.CONTROLLER_LEASE_PATH, "api-director-external"):
            stage = "handoff_preflight"
            # Inspect live controllers under the input lease; historical receipts are unused.
            receipt["bgi_handoff"] = native._preflight(safety)
            stage = "registry"
            source, deadline, script_hash = _read_registered(Path(registry), group, identifier, registry_sha256)
            receipt["script_sha256"] = script_hash
            filename = "<registered:" + group + "/" + identifier + ">"
            stage = "script_load"
            with _script_deadline(deadline, filename):
                function = _compile_script(source, filename)
            stage = "native_load"
            backend = native._load_native(with_inputs=True)
            session = _ExternalInputSession(backend, target, deadline)
            context = ExternalContext(backend, target, session, evidence, deadline)
            try:
                stage = "before_capture"
                receipt["before"] = context.capture("before")
                stage = "script_run"
                with backend.physical_pixels(), _script_deadline(deadline, filename):
                    function(context)  # No child process, tools, or model data.
                context._check()
            finally:
                # Cleanup is intentionally independent of focus/deadline checks.
                # All attempted downs are released before giving up the lease.
                session.release_all()
                receipt["input_sent"] = session.input_sent
                receipt["inputs_released"] = session.inputs_released
                receipt["captures"] = list(context._captures)
                if session.release_errors:
                    receipt["release_errors"] = list(session.release_errors)
                    raise _Failure("input_release_failed")
            stage = "after_capture"
            receipt["after"] = context.capture("after")
            receipt["captures"] = list(context._captures)
            receipt["accepted"] = True
        receipt.update(terminal=True, stage="complete", recorded_at=time.time())
    except BaseException as error:
        failure = error
        code = error.code if isinstance(error, _Failure) else stage + "_failed"
        receipt.update(accepted=False, terminal=True, stage=stage, error=code,
                       error_type=type(error).__name__, recorded_at=time.time())
    if ready:
        try:
            _write_receipt(out, receipt)
        except Exception as error:
            receipt.update(accepted=False, error="receipt_write_failed", receipt_write_error=type(error).__name__)
            raise DirectorExternalError("receipt_write_failed", receipt) from None
    if failure is not None:
        if not isinstance(failure, Exception):
            raise failure
        raise DirectorExternalError(receipt["error"], receipt) from None
    return receipt


run_external = execute_registered


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--group", choices=("destinations", "interactions"), required=True)
    parser.add_argument("--id", dest="identifier", required=True)
    parser.add_argument("--registry-sha256", required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--hwnd", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        receipt = execute_registered(**vars(args))
    except DirectorExternalError as error:
        print(json.dumps({"accepted": False, "error": error.code, "input_sent": error.receipt["input_sent"],
                          "inputs_released": error.receipt["inputs_released"], "retry_allowed": False}), file=sys.stderr)
        return 2
    except Exception as error:
        print(json.dumps({"accepted": False, "error_type": type(error).__name__, "retry_allowed": False}), file=sys.stderr)
        return 2
    print(json.dumps({"accepted": receipt["accepted"], "input_sent": receipt["input_sent"],
                      "inputs_released": receipt["inputs_released"], "receipt_path": receipt["receipt_path"],
                      "success_verified": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
