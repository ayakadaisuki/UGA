"""One-shot adapters for the existing BGI supervisor and teleport bridge.

Importing this module has no process, filesystem, native-input, or game side
 effects. The explicit factories return callbacks for ``FollowTools``; they only
 dispatch when called by an execute path. A BGI request is validated by the
 existing ``bgi_main_request`` module, and the existing supervisor owns its
 native process lease, HWND/PID checks, toggle, log tail, and terminal receipt.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from typing import Any


class FollowLateBackendError(RuntimeError):
    """A configured late-action backend cannot be used safely."""


_TERMINAL_TELEPORT = frozenset({"arrived", "returned", "stopped", "error", "cancelled", "budget_exceeded"})


def _unknown(*, request_id: str | None = None, report_path: Path | None = None,
             input_sent: bool = False, supervisor_exited: bool = False) -> dict[str, Any]:
    return {
        "state": "unknown", "stopped": False, "terminal": False,
        "toggle_count": 0, "inputs_released": False, "input_sent": input_sent,
        "ownership_reacquired": False, "outcome": "unknown",
        "request_id": request_id, "report_path": str(report_path) if report_path else None,
        "supervisor_exited": supervisor_exited,
    }


def _load_request_validator(path: Path):
    if not path.is_file():
        raise FollowLateBackendError("existing main-request validator is unavailable")
    module_name = "_uga_bgi_main_request_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise FollowLateBackendError("existing main-request validator cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    validator = getattr(module, "validate_main_agent_request", None)
    if not callable(validator):
        raise FollowLateBackendError("existing main-request validator is incomplete")
    return validator


def _pid_exists(pid: int) -> bool:
    import psutil
    return bool(psutil.pid_exists(pid))


def _valid_pid_exit(request: Mapping[str, Any], *, pid_exists: Callable[[int], bool],
                    verify_no_controller: Callable[[], bool] | None,
                    timeout_s: float, clock: Callable[[], float], sleep: Callable[[float], None],
                    poll_s: float) -> bool:
    context = request.get("controller_context")
    if context == "no_controller":
        return callable(verify_no_controller) and verify_no_controller() is True
    if context != "stopped_controller":
        return False
    pid = request.get("stopped_controller_pid")
    if type(pid) is not int or pid < 1:
        return False
    # A process cannot wait for its own exit and then continue to launch BGI.
    # This catches a caller that released a lock but is still the live runner.
    if pid == os.getpid():
        return False
    deadline = clock() + timeout_s
    while True:
        if pid_exists(pid) is False:
            return True
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        sleep(min(poll_s, remaining))


def make_bgi_supervisor_backend(*, python_executable: str | Path,
                                supervisor_path: str | Path,
                                run_root: str | Path,
                                main_request_path: str | Path | None = None,
                                max_seconds: float = 150,
                                wait_timeout_s: float | None = None,
                                controller_exit_timeout_s: float = 8,
                                pid_exists: Callable[[int], bool] = _pid_exists,
                                verify_no_controller: Callable[[], bool] | None = None,
                                popen: Callable[..., Any] = subprocess.Popen,
                                clock: Callable[[], float] = time.monotonic,
                                sleep: Callable[[float], None] = time.sleep,
                                poll_s: float = .1) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    """Build a one-toggle BGI callback backed by the inspected supervisor.

    The callback accepts the strict, already-attributed main-agent request
    unchanged. For ``stopped_controller`` requests it waits for that exact PID to
    exit before starting the supervisor; releasing only an input lock is not
    enough. A still-live PID (including this process) yields an unknown receipt
    without launching BGI. ``no_controller`` requires an independent verifier.

    A child process timeout never kills the supervisor: it may still own the BGI
    episode. Its outcome stays unknown and no callback retry is allowed.
    """
    python_executable = Path(python_executable).resolve()
    supervisor_path = Path(supervisor_path).resolve()
    run_root = Path(run_root).resolve()
    request_path = Path(main_request_path).resolve() if main_request_path else supervisor_path.with_name("bgi_main_request.py")
    if (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or
            not 5 <= max_seconds <= 600):
        raise ValueError("max_seconds must be finite and in [5, 600]")
    if wait_timeout_s is None:
        wait_timeout_s = float(max_seconds) + 35.0
    if (type(wait_timeout_s) not in (int, float) or not math.isfinite(wait_timeout_s) or
            wait_timeout_s <= 0 or wait_timeout_s > 700):
        raise ValueError("wait_timeout_s must be finite, positive, and at most 700")
    if (type(controller_exit_timeout_s) not in (int, float) or
            not math.isfinite(controller_exit_timeout_s) or controller_exit_timeout_s < 0):
        raise ValueError("controller_exit_timeout_s must be finite and nonnegative")
    if type(poll_s) not in (int, float) or not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError("poll_s must be finite and positive")
    for name, callback in (("pid_exists", pid_exists), ("popen", popen), ("clock", clock), ("sleep", sleep)):
        if not callable(callback):
            raise TypeError(f"{name} must be callable")

    consumed: set[str] = set()
    lock = threading.Lock()

    def handoff(request: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(request, Mapping):
            raise FollowLateBackendError("main-agent request must be an object")
        validator = _load_request_validator(request_path)
        record = validator(dict(request))
        if not isinstance(record, dict):
            raise FollowLateBackendError("main-agent request validator returned invalid data")
        request_id = record.get("request_id")
        if type(request_id) is not str or not request_id:
            raise FollowLateBackendError("validated request id is missing")
        with lock:
            if request_id in consumed:
                return _unknown(request_id=request_id)
            consumed.add(request_id)  # Consume before any wait/launch; never retry.

        if (not python_executable.is_file() or not supervisor_path.is_file() or
                not request_path.is_file()):
            return _unknown(request_id=request_id)
        try:
            exited = _valid_pid_exit(record, pid_exists=pid_exists,
                                     verify_no_controller=verify_no_controller,
                                     timeout_s=float(controller_exit_timeout_s),
                                     clock=clock, sleep=sleep, poll_s=float(poll_s))
        except BaseException:
            # A verifier or PID lookup that cannot answer is not proof of exit.
            return _unknown(request_id=request_id)
        if not exited:
            return _unknown(request_id=request_id)

        supervisor_dir = supervisor_path.parent
        consumed_marker = supervisor_dir / (request_id + ".main-agent-request.consumed.json")
        attempt_marker = supervisor_dir / (request_id + ".follow-backend.claimed.json")
        if consumed_marker.exists() or attempt_marker.exists():
            return _unknown(request_id=request_id)
        run_id = "follow-bgi-" + uuid.uuid4().hex[:20]
        report_path = supervisor_dir / (run_id + ".bgi.json")
        if report_path.exists():
            return _unknown(request_id=request_id, report_path=report_path)
        try:
            # Persist the wrapper's one-shot claim before launch. The supervisor's
            # own consumed marker is written later, immediately before toggle; this
            # separate marker prevents a fresh wrapper instance from retrying an
            # ambiguous launch that never produced the supervisor marker.
            with attempt_marker.open("x", encoding="utf-8") as stream:
                json.dump({"request_id": request_id, "run_id": run_id}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            run_root.mkdir(parents=True, exist_ok=True)
            run_dir = run_root / run_id
            run_dir.mkdir(exist_ok=False)
            request_file = run_dir / "combat-request.json"
            with request_file.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            console_path = run_dir / "supervisor-console.log"
            command = [str(python_executable), "-B", str(supervisor_path),
                       "--request", str(request_file), "--run-id", run_id,
                       "--max-seconds", str(max_seconds), "--allow-main-agent-request"]
            env = dict(os.environ)
            env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            with console_path.open("xb") as console:
                child = popen(command, cwd=str(supervisor_dir.parents[1]),
                              stdout=console, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, shell=False, env=env)
                deadline = clock() + float(wait_timeout_s)
                while True:
                    exit_code = child.poll()
                    if exit_code is not None:
                        break
                    remaining = deadline - clock()
                    if remaining <= 0:
                        # Do not terminate: a live supervisor may still hold its
                        # lease and be monitoring the BGI task.
                        return _unknown(request_id=request_id, report_path=report_path)
                    sleep(min(float(poll_s), remaining))
            if exit_code != 0 or not report_path.is_file() or report_path.stat().st_size > 2_000_000:
                return _unknown(request_id=request_id, report_path=report_path,
                                supervisor_exited=True)
            try:
                report = json.loads(report_path.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                return _unknown(request_id=request_id, report_path=report_path,
                                supervisor_exited=True)
            if not isinstance(report, Mapping):
                return _unknown(request_id=request_id, report_path=report_path,
                                supervisor_exited=True)
            # Keep the existing protocol's strict report normalization in one
            # shared place. Import lazily so this module stays import-side-effect
            # free and does not create a cycle during FollowTools construction.
            from .follow_tools import normalize_bgi_report
            normalized = normalize_bgi_report(report, request_id=request_id, supervisor_exited=True)
            return {**normalized, "terminal": True, "input_sent": True,
                    "ownership_reacquired": False, "report_path": str(report_path),
                    "supervisor_exited": True}
        except BaseException:
            # A launch/write/report exception is uncertain after the attempt is
            # consumed. Never retry this request or fabricate a stopped receipt.
            return _unknown(request_id=request_id, report_path=report_path,
                            supervisor_exited=False)

    return handoff


def _teleport_release_evidence(result: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return (input_sent, released) only from a terminal, completed native step."""
    state = result.get("state")
    terminal = state in {"returned", "error", "cancelled", "budget_exceeded"}
    steps = result.get("steps")
    if not terminal or not isinstance(steps, list) or len(steps) != 1:
        return False, False
    row = steps[0]
    if not isinstance(row, Mapping) or row.get("op") != "teleport_point":
        return False, False
    called = type(row.get("native_returned_at_ms")) in (int, float) and math.isfinite(row["native_returned_at_ms"])
    released = called and row.get("native_call_active") is False and row.get("state") in {"returned", "error", "cancelled", "budget_exceeded"}
    return called, released


def make_teleport_backend(bridge: Any, *, waypoint_path: str | Path | None = None,
                          timeout_s: float = 55) -> Callable[[str], Mapping[str, Any]]:
    """Adapt the existing waypoint/BGI submit-start-wait teleport callback.

    The returned callback reports ``terminal`` and ``inputs_released`` only when
    the single teleport step's existing receipt proves the native call returned
    and is no longer active. That receipt never proves visual arrival.
    """
    from .teleport import DEFAULT_TP, make_bgi_teleport
    backend = make_bgi_teleport(bridge,
                                waypoint_path=Path(waypoint_path) if waypoint_path is not None else DEFAULT_TP,
                                timeout_s=timeout_s)

    def teleport(destination: str) -> Mapping[str, Any]:
        result = backend(destination)
        if not isinstance(result, Mapping):
            raise FollowLateBackendError("BetterGI teleport returned a non-object receipt")
        raw_state = result.get("state")
        terminal = raw_state in {"returned", "error", "cancelled", "budget_exceeded"}
        input_sent, inputs_released = _teleport_release_evidence(result)
        return {
            "state": raw_state if terminal else "unknown",
            "terminal": terminal,
            "input_sent": input_sent,
            "inputs_released": inputs_released,
            "ownership_reacquired": False,
            "destination": destination,
            "arrival_verified": False,
            "request_id": result.get("request_id"),
        }

    return teleport


def transfer_teleport(backend: Callable[[str], Mapping[str, Any]], handoff: Any) -> Callable[[str], Mapping[str, Any]]:
    """Wrap one teleport call in a native ownership transfer, once only.

    A release proof is required before dispatch. Reacquisition occurs only after
    a terminal receipt and explicit ``inputs_released=True``. Unknown outcomes,
    callback exceptions, or failed reacquisition permanently consume this wrapper;
    the wrapper never replays the destination.
    """
    if not callable(backend):
        raise TypeError("teleport backend must be callable")
    if not callable(getattr(handoff, "release", None)) or not callable(getattr(handoff, "reacquire", None)):
        raise TypeError("handoff must provide release() and reacquire(receipt)")
    consumed = False
    lock = threading.Lock()

    def transfer(destination: str) -> Mapping[str, Any]:
        nonlocal consumed
        with lock:
            if consumed:
                return {"state": "unknown", "terminal": False, "input_sent": False,
                        "inputs_released": False, "ownership_reacquired": False,
                        "reason": "transfer_already_consumed"}
            consumed = True
        try:
            released = handoff.release()
            if (not isinstance(released, Mapping) or released.get("released") is not True or
                    released.get("inputs_released") is not True or
                    released.get("owner_after") not in {"none", "bgi"}):
                return {"state": "ownership_unknown", "terminal": False, "input_sent": False,
                        "inputs_released": False, "ownership_reacquired": False,
                        "reason": "controller_release_unconfirmed"}
        except BaseException:
            return {"state": "ownership_unknown", "terminal": False, "input_sent": False,
                    "inputs_released": False, "ownership_reacquired": False,
                    "reason": "controller_release_failed"}
        try:
            result = backend(destination)
        except BaseException:
            return {"state": "unknown", "terminal": False, "input_sent": True,
                    "inputs_released": False, "ownership_reacquired": False,
                    "reason": "teleport_outcome_unknown"}
        if not isinstance(result, Mapping):
            return {"state": "unknown", "terminal": False, "input_sent": True,
                    "inputs_released": False, "ownership_reacquired": False,
                    "reason": "teleport_receipt_invalid"}
        state = result.get("state")
        terminal = result.get("terminal") is True and state in _TERMINAL_TELEPORT
        if not terminal or result.get("inputs_released") is not True:
            return {"state": "unknown", "terminal": False,
                    "input_sent": result.get("input_sent") is True,
                    "inputs_released": False, "ownership_reacquired": False,
                    "reason": "terminal_release_unconfirmed", "backend_state": state}
        receipt = dict(result)
        try:
            reacquired = handoff.reacquire(receipt)
        except BaseException:
            return {"state": "ownership_unknown", "terminal": True,
                    "input_sent": result.get("input_sent") is True,
                    "inputs_released": True, "ownership_reacquired": False,
                    "reason": "controller_reacquire_failed", "backend_state": state}
        if not isinstance(reacquired, Mapping) or reacquired.get("reacquired") is not True:
            return {"state": "ownership_unknown", "terminal": True,
                    "input_sent": result.get("input_sent") is True,
                    "inputs_released": True, "ownership_reacquired": False,
                    "reason": "controller_reacquire_unconfirmed", "backend_state": state}
        return {**receipt, "state": state, "terminal": True,
                "input_sent": result.get("input_sent") is True,
                "inputs_released": True, "ownership_reacquired": True}

    return transfer


__all__ = ["FollowLateBackendError", "make_bgi_supervisor_backend",
           "make_teleport_backend", "transfer_teleport"]
