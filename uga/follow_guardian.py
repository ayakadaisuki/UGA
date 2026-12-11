"""Fail-closed bridge from an exited follow child to one BGI supervisor run.

The guardian is deliberately an injection boundary.  It reads and validates a
strict main-agent request, checks the exact reported child PID through an
injected *read-only* ``pid_exists`` function, validates visual witnesses, then
calls an injected :func:`uga.follow_late_backend.make_bgi_supervisor_backend`
callback at most once.  It never starts or kills a process itself, never sends
native input, and never treats a child report's ``exited`` claim as proof.

CLI use is dry-run by default and has no process checker or supervisor backend.
Live callers must inject both; this keeps ``python -m uga.follow_guardian``
safe for preflight and fixture validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Mapping

from .follow_tools import CurrentFrame, FollowToolsError, FrameWitness


class FollowGuardianError(ValueError):
    """Invalid guardian input or dependency wiring."""


@dataclass(frozen=True, slots=True)
class FollowExitReport:
    """Untrusted report from the follow child; it carries no exit claim.

    The schema intentionally contains no ``exited`` boolean.  ``pid_exists``
    supplied by the actual owner/supervisor is the only accepted exit proof.
    ``last_frame_id`` binds the report to the before-handoff visual frame.
    """

    request_id: str
    controller_pid: int
    game_pid: int
    game_hwnd: int
    last_frame_id: str
    reported_at: float
    source: str = "follow_runner"
    event: str = "follow_controller_exit_report"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "FollowExitReport":
        if not isinstance(value, Mapping):
            raise FollowGuardianError("follow exit report must be an object")
        allowed = {"event", "source", "request_id", "controller_pid", "game_pid",
                   "game_hwnd", "last_frame_id", "reported_at"}
        if set(value) != allowed:
            raise FollowGuardianError("follow exit report has missing or unknown fields")
        event, source = value.get("event"), value.get("source")
        if event != "follow_controller_exit_report" or source != "follow_runner":
            raise FollowGuardianError("report attribution is invalid")
        request_id = value.get("request_id")
        if type(request_id) is not str or not request_id.strip() or len(request_id) > 128:
            raise FollowGuardianError("report request_id is invalid")
        ids = (("controller_pid", value.get("controller_pid"), 0xFFFFFFFF),
               ("game_pid", value.get("game_pid"), 0xFFFFFFFF),
               ("game_hwnd", value.get("game_hwnd"), 0xFFFFFFFFFFFFFFFF))
        for name, item, maximum in ids:
            if type(item) is not int or not 1 <= item <= maximum:
                raise FollowGuardianError(f"report {name} must be a positive integer")
        last_frame_id = value.get("last_frame_id")
        if type(last_frame_id) is not str or not last_frame_id.strip() or len(last_frame_id) > 128:
            raise FollowGuardianError("report last_frame_id is invalid")
        reported_at = value.get("reported_at")
        if type(reported_at) not in (int, float) or not math.isfinite(float(reported_at)) or reported_at <= 0:
            raise FollowGuardianError("report reported_at is invalid")
        return cls(request_id, value["controller_pid"], value["game_pid"], value["game_hwnd"],
                   last_frame_id, float(reported_at))

    def public(self) -> dict[str, Any]:
        return {"event": self.event, "source": self.source, "request_id": self.request_id,
                "controller_pid": self.controller_pid, "game_pid": self.game_pid,
                "game_hwnd": self.game_hwnd, "last_frame_id": self.last_frame_id,
                "reported_at": self.reported_at}


@dataclass(frozen=True, slots=True)
class GuardianReceipt:
    """Typed outcome of preflight or the one-shot handoff.

    ``state='stopped_recovered'`` means only that BGI had a validated terminal
    report and controller reacquisition happened after a fresh visual review;
    it does not claim combat victory or task completion.  ``ok`` is true only
    when that recovery witness is independently visual and ``input_sent`` is
    true; backend/model claims alone cannot make it true.
    """

    state: str
    request_id: str | None = None
    controller_pid: int | None = None
    input_sent: bool = False
    toggle_count: int = 0
    supervisor_exited: bool = False
    controller_exited: bool = False
    inputs_released: bool = False
    ownership_reacquired: bool = False
    visual_verified: bool = False
    backend_called: bool = False
    evidence: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.state == "stopped_recovered" and self.visual_verified and self.ownership_reacquired

    def public(self) -> dict[str, Any]:
        return {
            "state": self.state, "request_id": self.request_id,
            "controller_pid": self.controller_pid, "input_sent": self.input_sent,
            "toggle_count": self.toggle_count, "supervisor_exited": self.supervisor_exited,
            "controller_exited": self.controller_exited,
            "inputs_released": self.inputs_released,
            "ownership_reacquired": self.ownership_reacquired,
            "visual_verified": self.visual_verified, "backend_called": self.backend_called,
            "evidence": self.evidence, "details": dict(self.details),
        }

    as_dict = public


@dataclass(frozen=True, slots=True)
class GuardianDependencies:
    """Explicit live seams.  None keeps the guardian preview-only."""

    pid_exists: Callable[[int], bool] | None = None
    bgi_backend: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None
    reacquire: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None
    request_validator: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None


def _default_validator_path() -> Path:
    return Path(__file__).resolve().parents[1] / "artifacts" / "lumine2-photo-event-20261205" / "bgi_main_request.py"


def _load_validator(path: Path | None = None) -> Callable[[Mapping[str, Any]], Mapping[str, Any]]:
    path = (path or _default_validator_path()).resolve()
    if not path.is_file():
        raise FollowGuardianError("validated BGI request schema is unavailable")
    name = "_uga_guardian_request_" + str(abs(hash(str(path))))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FollowGuardianError("validated BGI request schema cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    validator = getattr(module, "validate_main_agent_request", None)
    if not callable(validator):
        raise FollowGuardianError("validated BGI request schema is incomplete")
    return validator


def read_validated_request(path: str | Path, *, validator: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Read a local JSON request and run the strict existing validator."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise FollowGuardianError("BGI request must be an existing regular local JSON file")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FollowGuardianError("BGI request JSON cannot be read") from exc
    check = validator or _load_validator()
    try:
        record = check(value)
    except Exception as exc:
        raise FollowGuardianError("BGI request failed strict validation") from exc
    if not isinstance(record, Mapping):
        raise FollowGuardianError("BGI request validator returned an invalid object")
    return dict(record)


def _fresh(frame: CurrentFrame, clock: Callable[[], float], max_age_s: float) -> CurrentFrame:
    if not isinstance(frame, CurrentFrame) or frame.observed_at is None:
        raise FollowGuardianError("visual frame must be a timestamped CurrentFrame")
    now = clock()
    age = now - float(frame.observed_at)
    if not math.isfinite(now) or age < -1.0 or age > max_age_s:
        raise FollowGuardianError("visual frame is stale or timestamp is outside the accepted window")
    return frame


def _witness(callback: Callable[[CurrentFrame, str], FrameWitness] | None,
             frame: CurrentFrame, condition: str) -> FrameWitness:
    if not callable(callback):
        raise FollowGuardianError(f"independent {condition} witness is required")
    try:
        result = callback(frame, condition)
    except FollowGuardianError:
        raise
    except Exception as exc:
        raise FollowGuardianError(f"{condition} witness failed") from exc
    if not isinstance(result, FrameWitness) or result.frame_id != frame.frame_id or result.condition != condition or not result.verified:
        raise FollowGuardianError(f"{condition} witness does not identify this current frame")
    return result


class FollowGuardian:
    """One-shot, evidence-gated bridge from follow-child exit to BGI."""

    def __init__(self, dependencies: GuardianDependencies | None = None,
                 *, clock: Callable[[], float] = time.time, max_frame_age_s: float = 30.0):
        if not callable(clock):
            raise FollowGuardianError("clock must be callable")
        if type(max_frame_age_s) not in (int, float) or not math.isfinite(float(max_frame_age_s)) or not 0 < max_frame_age_s <= 120:
            raise FollowGuardianError("max_frame_age_s must be finite and in (0,120]")
        self.dependencies = dependencies or GuardianDependencies()
        self.clock = clock
        self.max_frame_age_s = float(max_frame_age_s)
        self._consumed: set[str] = set()
        self._blocked = False
        self._lock = threading.Lock()

    def _failure(self, state: str, report: FollowExitReport | None = None, *, evidence: str, details: Mapping[str, Any] | None = None, backend_called: bool = False) -> GuardianReceipt:
        return GuardianReceipt(state, report.request_id if report else None,
                               report.controller_pid if report else None,
                               evidence=evidence, details=details or {}, backend_called=backend_called)

    def _validate_pair(self, report: FollowExitReport, request: Mapping[str, Any], before: CurrentFrame,
                       after: CurrentFrame, *, before_enemy_witness, after_enemy_witness,
                       before_task_witness=None, after_task_witness=None) -> tuple[FrameWitness, FrameWitness]:
        if request.get("request_id") != report.request_id:
            raise FollowGuardianError("request_id does not match the exited follow child report")
        if request.get("controller_context") != "stopped_controller":
            raise FollowGuardianError("an exact stopped_controller PID is required; no_controller is not an implicit bypass")
        if request.get("stopped_controller_pid") != report.controller_pid:
            raise FollowGuardianError("request stopped_controller_pid does not match the report")
        if request.get("game_pid") != report.game_pid or request.get("game_hwnd") != report.game_hwnd:
            raise FollowGuardianError("game identity does not match the follow child report")
        if before.frame_id != report.last_frame_id:
            raise FollowGuardianError("before frame must match report last_frame_id")
        before = _fresh(before, self.clock, self.max_frame_age_s)
        after = _fresh(after, self.clock, self.max_frame_age_s)
        if after.frame_id == before.frame_id or (after.observed_at or 0) < (before.observed_at or 0):
            raise FollowGuardianError("new visual proof must be a later frame")
        # At each time point, require at least one independently verified
        # semantic witness. If both enemy and task roles are supplied, validate
        # both; a model/assistant source is rejected by FrameWitness.
        before_witnesses = []
        if callable(before_enemy_witness):
            before_witnesses.append(_witness(before_enemy_witness, before, "enemy_visible_before_exit"))
        if callable(before_task_witness):
            before_witnesses.append(_witness(before_task_witness, before, "task_visible_before_exit"))
        after_witnesses = []
        if callable(after_enemy_witness):
            after_witnesses.append(_witness(after_enemy_witness, after, "enemy_visible_after_exit"))
        if callable(after_task_witness):
            after_witnesses.append(_witness(after_task_witness, after, "task_visible_after_exit"))
        if not before_witnesses or not after_witnesses:
            raise FollowGuardianError("independent enemy or task witness is required at both frames")
        return before_witnesses[0], after_witnesses[0]

    def handoff(self, report: FollowExitReport | Mapping[str, Any], request: Mapping[str, Any],
                before_frame: CurrentFrame, after_frame: CurrentFrame, *, execute: bool = False,
                before_enemy_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
                after_enemy_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
                before_task_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
                after_task_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
                recovery_capture: Callable[[], CurrentFrame] | None = None,
                recovery_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None) -> GuardianReceipt:
        """Preflight or execute exactly one validated supervisor handoff.

        ``execute=False`` is the default preview and never calls the backend.
        For execution, the backend must be the existing one-shot factory and
        its receipt must prove supervisor exit, exactly one accepted toggle,
        input release, and a terminal state.  A ``recovery_capture`` callback
        obtains a fresh frame only after that terminal receipt, then its witness
        must pass before controller reacquire.  Unknown or failed results
        permanently block this guardian instance and cannot be retried.
        """
        try:
            report = report if isinstance(report, FollowExitReport) else FollowExitReport.from_mapping(report)
        except Exception as exc:
            return self._failure("invalid_report", evidence=str(exc))
        if not isinstance(request, Mapping):
            return self._failure("invalid_request", report, evidence="BGI request must be an object")
        try:
            validator = self.dependencies.request_validator or _load_validator()
            checked_request = validator(dict(request))
            if not isinstance(checked_request, Mapping):
                raise FollowGuardianError("BGI request validator returned an invalid object")
            request = dict(checked_request)
        except Exception as exc:
            return self._failure("invalid_request", report, evidence="BGI request failed strict validation")
        if self._blocked:
            with self._lock:
                if report.request_id not in self._consumed:
                    return self._failure("blocked", report, evidence="prior handoff outcome is unknown; no replay")
        with self._lock:
            if report.request_id in self._consumed:
                return self._failure("already_consumed", report, evidence="request was already consumed; no retry")
        try:
            self._validate_pair(report, request, before_frame, after_frame,
                                before_enemy_witness=before_enemy_witness,
                                after_enemy_witness=after_enemy_witness,
                                before_task_witness=before_task_witness,
                                after_task_witness=after_task_witness)
        except Exception as exc:
            return self._failure("evidence_missing", report, evidence=str(exc))
        pid_exists = self.dependencies.pid_exists
        if not callable(pid_exists):
            return self._failure("manual_required", report, evidence="actual read-only PID checker is required")
        try:
            running = pid_exists(report.controller_pid)
        except Exception:
            running = None
        if type(running) is not bool:
            return self._failure("unknown", report, evidence="PID exit lookup was indeterminate")
        if running:
            return self._failure("controller_running", report, evidence="reported controller PID is still alive")
        if not execute:
            return GuardianReceipt("preview", report.request_id, report.controller_pid,
                                   supervisor_exited=False, controller_exited=True, visual_verified=True,
                evidence="exact child PID is currently absent; no BGI input authorized")
        backend = self.dependencies.bgi_backend
        reacquire = self.dependencies.reacquire
        if not callable(backend) or not callable(reacquire):
            return self._failure("manual_required", report, evidence="one-shot BGI backend and reacquire callback are required")
        with self._lock:
            if report.request_id in self._consumed:
                return self._failure("already_consumed", report, evidence="request was already consumed; no retry")
            self._consumed.add(report.request_id)
        if self._blocked:
            return self._failure("blocked", report, evidence="prior handoff outcome is unknown; no replay")
        try:
            receipt = backend(dict(request))
            if not isinstance(receipt, Mapping):
                raise FollowGuardianError("BGI backend returned a non-object receipt")
            receipt = dict(receipt)
        except Exception:
            self._blocked = True
            return self._failure("unknown", report, evidence="BGI handoff outcome unknown; do not retry", backend_called=True)
        state = receipt.get("state")
        toggles = receipt.get("toggle_count")
        terminal = state in {"stopped", "error", "cancelled", "budget_exceeded"} and receipt.get("terminal") is True
        valid = (terminal and type(toggles) is int and toggles == 1 and
                 receipt.get("stopped") is True and receipt.get("inputs_released") is True and
                 receipt.get("supervisor_exited") is True)
        if not valid:
            self._blocked = True
            return GuardianReceipt("handoff_invalid" if toggles != 1 else "unknown", report.request_id,
                                   report.controller_pid, input_sent=receipt.get("input_sent") is True,
                                   toggle_count=toggles if type(toggles) is int else 0,
                                   supervisor_exited=receipt.get("supervisor_exited") is True,
                                   inputs_released=receipt.get("inputs_released") is True,
                                   backend_called=True, evidence="BGI receipt does not prove one natural stopped run",
                                   details=receipt)
        if not callable(recovery_capture) or not callable(recovery_witness):
            self._blocked = True
            return GuardianReceipt("recovery_required", report.request_id, report.controller_pid,
                                   input_sent=True, toggle_count=1, supervisor_exited=True,
                                   inputs_released=True, backend_called=True,
                                   evidence="post-terminal recovery_capture and witness are required before controller reacquire",
                                   details=receipt)
        try:
            recovery_frame = recovery_capture()
            recovery_frame = _fresh(recovery_frame, self.clock, self.max_frame_age_s)
            if recovery_frame.frame_id in {before_frame.frame_id, after_frame.frame_id}:
                raise FollowGuardianError("recovery frame must be newer than both handoff evidence frames")
            if (recovery_frame.observed_at or 0) < (after_frame.observed_at or 0):
                raise FollowGuardianError("recovery frame predates the post-exit proof")
            recovery = _witness(recovery_witness, recovery_frame, "bgi_recovery_ready")
        except Exception as exc:
            self._blocked = True
            return GuardianReceipt("recovery_unverified", report.request_id, report.controller_pid,
                                   input_sent=True, toggle_count=1, supervisor_exited=True,
                                   inputs_released=True, backend_called=True,
                                   evidence=str(exc), details=receipt)
        try:
            reacquired = reacquire(receipt)
            if not isinstance(reacquired, Mapping) or reacquired.get("reacquired") is not True:
                raise FollowGuardianError("controller reacquire was not proven")
        except Exception:
            self._blocked = True
            return GuardianReceipt("ownership_unknown", report.request_id, report.controller_pid,
                                   input_sent=True, toggle_count=1, supervisor_exited=True,
                                   inputs_released=True, backend_called=True,
                                   evidence="reacquire outcome unknown; input remains blocked", details=receipt)
        return GuardianReceipt("stopped_recovered", report.request_id, report.controller_pid,
                               input_sent=True, toggle_count=1, supervisor_exited=True,
                               inputs_released=True, ownership_reacquired=True,
                               visual_verified=True, backend_called=True,
                               evidence=recovery.detail or recovery.condition,
                               details={**receipt, "recovery_frame_id": recovery_frame.frame_id})


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FollowGuardianError("JSON file cannot be read") from exc


def main(argv: list[str] | None = None) -> int:
    """Safe CLI: validate files and print a dry-run plan; never launches BGI."""
    parser = argparse.ArgumentParser(description="UGA one-shot follow-to-BGI guardian (dry-run by default)")
    parser.add_argument("--request", required=True, type=Path, help="validated main-agent BGI request JSON")
    parser.add_argument("--report", required=True, type=Path, help="follow child exit report JSON")
    parser.add_argument("--execute", action="store_true", help="reject: live dependencies must be injected by Runner")
    args = parser.parse_args(argv)
    if args.execute:
        print(json.dumps({"state": "manual_required", "evidence": "CLI has no live PID checker/backend; inject them in Runner"}, ensure_ascii=False))
        return 2
    try:
        report = FollowExitReport.from_mapping(_load_json(args.report))
        request = read_validated_request(args.request)
    except FollowGuardianError as exc:
        print(json.dumps({"state": "invalid", "evidence": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps({"state": "preview", "request_id": report.request_id,
                      "controller_pid": report.controller_pid,
                      "request_validated": True, "input_sent": False,
                      "evidence": "dry-run only; provide timestamped visual frames and injected live dependencies to handoff"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["FollowGuardianError", "FollowExitReport", "GuardianReceipt", "GuardianDependencies",
           "FollowGuardian", "read_validated_request", "main"]
