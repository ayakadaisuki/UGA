"""Strict adapters for the post-navigation tools.

The adapter is intentionally orchestration-only: it never discovers a window,
starts BetterGI, presses a key, or treats a model claim as evidence.  Live
callers inject a sender and explicit lease-transfer callbacks.  Every external
receipt is treated as untrusted until its small, documented contract validates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Mapping


class FollowToolsError(ValueError):
    """A request, witness, handoff, or receipt failed closed."""


TERMINAL_BGI_STATES = frozenset({"stopped", "error", "cancelled", "budget_exceeded"})


@dataclass(frozen=True, slots=True)
class CurrentFrame:
    """A caller-owned current-game frame identity, not a capture operation."""

    frame_id: str
    payload: Any = None
    observed_at: float | None = None

    def __post_init__(self) -> None:
        if type(self.frame_id) is not str or not 1 <= len(self.frame_id) <= 128 or not self.frame_id.strip():
            raise FollowToolsError("frame_id must be nonempty bounded text")
        if self.observed_at is not None:
            if type(self.observed_at) not in (int, float) or not math.isfinite(float(self.observed_at)):
                raise FollowToolsError("observed_at must be finite")


@dataclass(frozen=True, slots=True)
class FrameWitness:
    """Independent visual witness.  ``source='model'`` is explicitly refused."""

    frame_id: str
    condition: str
    verified: bool
    source: str
    detail: str = ""

    def __post_init__(self) -> None:
        for value, name, limit in ((self.frame_id, "witness frame_id", 128),
                                   (self.condition, "witness condition", 160),
                                   (self.source, "witness source", 80),
                                   (self.detail, "witness detail", 2048)):
            if type(value) is not str or len(value) > limit or (name != "witness detail" and not value.strip()):
                raise FollowToolsError(f"invalid {name}")
        if self.source.casefold() in {"model", "llm", "assistant", "model_output"}:
            raise FollowToolsError("model self-report cannot be a frame witness")
        if type(self.verified) is not bool:
            raise FollowToolsError("witness verified must be boolean")


@dataclass(frozen=True, slots=True)
class ActionReceipt:
    tool: str
    state: str
    input_sent: bool = False
    inputs_released: bool | None = None
    visual_verified: bool = False
    frame_id: str | None = None
    evidence: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {"tool": self.tool, "state": self.state, "input_sent": self.input_sent,
                "inputs_released": self.inputs_released, "visual_verified": self.visual_verified,
                "frame_id": self.frame_id, "evidence": self.evidence,
                "details": dict(self.details)}


class ControllerHandoff:
    """Explicit transfer boundary for a live runner and the BGI supervisor.

    ``release`` must prove that the runner no longer owns native input.  The
    supervisor callback is then called once.  ``reacquire`` is required after a
    terminal BGI receipt before the runner may send another action.
    """

    def __init__(self, *, release: Callable[[], Mapping[str, Any]],
                 reacquire: Callable[[Mapping[str, Any]], Mapping[str, Any]]):
        if not callable(release) or not callable(reacquire):
            raise FollowToolsError("release and reacquire callbacks are required")
        self.release = release
        self.reacquire = reacquire


def _frame(value: CurrentFrame) -> CurrentFrame:
    if not isinstance(value, CurrentFrame):
        raise FollowToolsError("a CurrentFrame is required")
    return value


def _fresh(frame: CurrentFrame, clock: Callable[[], float], max_age_s: float = 30.0) -> CurrentFrame:
    """Require an explicit timestamp for evidence used to gate live actions."""
    if frame.observed_at is None:
        raise FollowToolsError("current frame must carry observed_at for freshness validation")
    now = clock()
    age = now - float(frame.observed_at)
    if not math.isfinite(now) or age < -1.0 or age > max_age_s:
        raise FollowToolsError("current frame is stale or timestamp is outside the accepted window")
    return frame


def _after(before: CurrentFrame, after: CurrentFrame, clock: Callable[[], float]) -> CurrentFrame:
    after = _fresh(_frame(after), clock)
    if after.frame_id == before.frame_id:
        raise FollowToolsError("result evidence must identify a fresh later frame")
    if after.observed_at is not None and before.observed_at is not None and after.observed_at < before.observed_at:
        raise FollowToolsError("result evidence timestamp predates the action frame")
    return after


def _witness(frame: CurrentFrame, callback: Callable[[CurrentFrame, str], FrameWitness] | None,
             condition: str) -> FrameWitness:
    if not callable(callback):
        raise FollowToolsError("independent current-frame witness callback is required")
    try:
        result = callback(frame, condition)
    except FollowToolsError:
        raise
    except Exception as exc:
        raise FollowToolsError("frame witness failed") from exc
    if not isinstance(result, FrameWitness) or result.frame_id != frame.frame_id:
        raise FollowToolsError("witness must identify the exact current frame")
    if result.condition != condition:
        raise FollowToolsError("witness condition mismatch")
    if not result.verified:
        raise FollowToolsError("current frame does not verify the required condition")
    return result


def _safe_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise FollowToolsError(f"{name} must return an object")
    return dict(value)


def normalize_bgi_report(report: Mapping[str, Any], *, request_id: str,
                         supervisor_exited: bool) -> dict[str, Any]:
    """Adapt the existing supervisor's report after its process/lease has exited.

    This pure helper neither launches the supervisor nor proves process exit;
    the approved runner supplies that fact from its own process handle.
    """
    report = _safe_mapping(report, "BGI report")
    parser = report.get("parser")
    toggles = report.get("toggles")
    if (report.get("event") != "supervised_bgi_handoff"
            or report.get("request_id") != request_id or not request_id
            or supervisor_exited is not True or report.get("supervisor_error")
            or not isinstance(parser, Mapping) or not isinstance(toggles, list)
            or len(toggles) != 1 or not isinstance(toggles[0], Mapping)
            or toggles[0].get("down_accepted") is not True or toggles[0].get("up_accepted") is not True
            or parser.get("started") is not True or parser.get("task_confirmed") is not True
            or parser.get("stopped") is not True or parser.get("ignored_later_tasks") != 0
            or parser.get("status") not in {"ended", "error", "cancelled"}):
        raise FollowToolsError("BGI report does not prove one stopped supervisor run")
    return {"state": "stopped", "stopped": True, "toggle_count": 1,
            "inputs_released": True, "outcome": parser.get("outcome"), "request_id": request_id}


class FollowTools:
    """Post-navigation tool adapter with preview-first and fail-closed paths."""

    def __init__(self, *, witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
                 sender: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None,
                 teleport: Callable[[str], Mapping[str, Any]] | None = None,
                 bgi_handoff: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
                 handoff: ControllerHandoff | None = None,
                 clock: Callable[[], float] = time.time):
        self.witness = witness
        self.sender = sender
        self.teleport_backend = teleport
        self.bgi_handoff = bgi_handoff
        self.handoff = handoff
        self.clock = clock
        self._combat_consumed = False
        self._controller_blocked = False
        self._combat_request_id: str | None = None

    def interact(self, frame: CurrentFrame, *, expected_prompt: str = "F",
                 execute: bool = False, after_frame: CurrentFrame | None = None,
                 after_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None) -> ActionReceipt:
        """Interact only after an independent witness sees the current prompt."""
        frame = _fresh(_frame(frame), self.clock)
        if expected_prompt not in {"F", "E"}:
            raise FollowToolsError("interaction prompt must be F or E")
        witness = _witness(frame, self.witness, f"interaction_prompt:{expected_prompt}")
        if not execute:
            return ActionReceipt("interact", "proposed", frame_id=frame.frame_id,
                                 evidence=witness.detail or witness.condition)
        if self._controller_blocked:
            return ActionReceipt("interact", "unknown", frame_id=frame.frame_id,
                                 evidence="controller ownership is unknown; input remains blocked")
        if not callable(self.sender):
            return ActionReceipt("interact", "manual_required", frame_id=frame.frame_id,
                                 evidence="no approved input sender")
        try:
            receipt = _safe_mapping(self.sender("interact", {"key": expected_prompt, "frame_id": frame.frame_id}), "interaction sender")
        except Exception as exc:
            return ActionReceipt("interact", "send_error", frame_id=frame.frame_id, evidence="sender failed")
        sent = receipt.get("input_sent") is True
        released = receipt.get("inputs_released") if type(receipt.get("inputs_released")) is bool else None
        visual = False
        evidence = "input receipt is not visual proof"
        if after_frame is not None and callable(after_witness):
            try:
                after = _witness(_after(frame, after_frame, self.clock), after_witness, "interaction_result")
                visual = True
                evidence = after.detail or after.condition
            except FollowToolsError:
                pass
        return ActionReceipt("interact", "completed" if sent and released is True and visual else "sent_unverified",
                             input_sent=sent, inputs_released=released, visual_verified=visual,
                             frame_id=after_frame.frame_id if after_frame else frame.frame_id, evidence=evidence,
                             details={"prompt": expected_prompt})

    def teleport(self, frame: CurrentFrame, destination: str, *, execute: bool = False,
                 destination_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
                 after_frame: CurrentFrame | None = None,
                 arrival_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None) -> ActionReceipt:
        """Use an already registered teleport callback; never claim arrival from its receipt."""
        frame = _fresh(_frame(frame), self.clock)
        if type(destination) is not str or not 1 <= len(destination.strip()) <= 128:
            raise FollowToolsError("destination must be bounded nonempty text")
        witness = _witness(frame, destination_witness or self.witness, f"teleport_destination:{destination.strip()}")
        destination = destination.strip()
        if not execute:
            return ActionReceipt("teleport", "proposed", frame_id=frame.frame_id, evidence=witness.detail or witness.condition)
        if self._controller_blocked:
            return ActionReceipt("teleport", "unknown", frame_id=frame.frame_id,
                                 evidence="controller ownership is unknown; input remains blocked")
        if not callable(self.teleport_backend):
            return ActionReceipt("teleport", "manual_required", frame_id=frame.frame_id,
                                 evidence="no registered teleport backend; use observed map UI")
        try:
            result = _safe_mapping(self.teleport_backend(destination), "teleport backend")
        except Exception:
            self._controller_blocked = True
            return ActionReceipt("teleport", "send_error", frame_id=frame.frame_id,
                                 evidence="teleport backend outcome unknown; block input and do not replay")
        if result.get("inputs_released") is not True or result.get("ownership_reacquired") is not True:
            self._controller_blocked = True
            return ActionReceipt("teleport", "ownership_unknown", frame_id=frame.frame_id,
                                 evidence="teleport ended without proven controller reacquire; input blocked",
                                 details={"backend_state": result.get("state")})
        arrival = False
        evidence = "backend receipt is not arrival proof"
        if after_frame is not None and callable(arrival_witness):
            try:
                after = _witness(_after(frame, after_frame, self.clock), arrival_witness, f"teleport_arrival:{destination}")
                arrival, evidence = True, after.detail or after.condition
            except FollowToolsError:
                pass
        return ActionReceipt("teleport", "arrived_verified" if arrival else "sent_unverified",
                             input_sent=result.get("input_sent") is True,
                             inputs_released=result.get("inputs_released") if type(result.get("inputs_released")) is bool else None,
                             visual_verified=arrival, frame_id=after_frame.frame_id if after_frame else frame.frame_id,
                             evidence=evidence, details={"destination": destination, "backend_state": result.get("state")})

    def construction(self, frame: CurrentFrame, *, mode: str, review: str,
                     execute: bool = False,
                     construction_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None) -> ActionReceipt:
        """Adapt the reviewed T/left construction actions without guessing keys.

        This is not a generic key API.  The fixed actions correspond to the
        reviewed main-agent scripts; a current-frame witness and independent
        human review are mandatory before an injected sender can be called.
        """
        frame = _fresh(_frame(frame), self.clock)
        if mode not in {"toggle", "confirm"}:
            raise FollowToolsError("construction mode must be toggle or confirm")
        if type(review) is not str or len(review.strip()) < 40:
            return ActionReceipt("construction", "manual_required", frame_id=frame.frame_id,
                                 evidence="independent blueprint-image review (>=40 chars) is required")
        condition = "construct_mode_target" if mode == "toggle" else "construct_confirmation_target"
        witness = _witness(frame, construction_witness or self.witness, condition)
        action = ({"key": "T", "source": "main_construct_toggle_once.py"} if mode == "toggle" else
                  {"button": "left", "seconds": 0.08, "cursor_move": False,
                   "source": "main_construct_confirm_once.py"})
        if not execute:
            return ActionReceipt("construction", "proposed", frame_id=frame.frame_id,
                                 evidence=witness.detail or witness.condition, details=action)
        if self._controller_blocked:
            return ActionReceipt("construction", "unknown", frame_id=frame.frame_id,
                                 evidence="controller ownership is unknown; input remains blocked", details=action)
        if not callable(self.sender):
            return ActionReceipt("construction", "manual_required", frame_id=frame.frame_id,
                                 evidence="no approved construction sender", details=action)
        try:
            result = _safe_mapping(self.sender("construction_" + mode, {**action, "frame_id": frame.frame_id, "review": review}), "construction sender")
        except Exception:
            return ActionReceipt("construction", "send_error", frame_id=frame.frame_id,
                                 evidence="sender failed; do not repeat", details=action)
        return ActionReceipt("construction", "sent_unverified", input_sent=result.get("input_sent") is True,
                             inputs_released=result.get("inputs_released") if type(result.get("inputs_released")) is bool else None,
                             frame_id=frame.frame_id, evidence="action receipt is not visual completion proof", details=action)

    def combat(self, frame: CurrentFrame, *, request: Mapping[str, Any], execute: bool = False,
               enemy_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
               terminal_frame: CurrentFrame | None = None,
               terminal_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None) -> ActionReceipt:
        """Hand combat to BGI once; never send a second ``0`` or infer victory.

        The injected ``bgi_handoff`` owns the existing supervisor/lease path and
        must return a receipt with ``toggle_count=1`` and a terminal state.  This
        adapter only coordinates the explicit release/reacquire boundary.
        """
        frame = _fresh(_frame(frame), self.clock)
        _witness(frame, enemy_witness or self.witness, "combat_enemy_visible")
        if self._controller_blocked:
            return ActionReceipt("combat", "unknown", frame_id=frame.frame_id,
                                 evidence="prior handoff outcome was unknown; input remains blocked")
        if self._combat_consumed:
            return ActionReceipt("combat", "already_handed_off", frame_id=frame.frame_id,
                                 evidence="combat handoff already consumed; no retry")
        if not isinstance(request, Mapping) or not request.get("request_id"):
            raise FollowToolsError("combat request_id is required")
        request = dict(request)
        if not execute:
            return ActionReceipt("combat", "proposed", frame_id=frame.frame_id,
                                 evidence="current frame independently witnesses an enemy", details=request)
        if not isinstance(self.handoff, ControllerHandoff) or not callable(self.bgi_handoff):
            return ActionReceipt("combat", "manual_required", frame_id=frame.frame_id,
                                 evidence="explicit controller release/reacquire and BGI supervisor are required")
        self._combat_consumed = True
        self._combat_request_id = str(request["request_id"])
        self._controller_blocked = True
        try:
            released = _safe_mapping(self.handoff.release(), "controller release")
            if (released.get("released") is not True or released.get("inputs_released") is not True
                    or released.get("owner_after") not in {"none", "bgi"}):
                self._controller_blocked = True
                return ActionReceipt("combat", "ownership_unknown", frame_id=frame.frame_id,
                                     evidence="runner did not prove native input release")
            receipt = _safe_mapping(self.bgi_handoff(request), "BGI handoff")
            state = receipt.get("state")
            toggles = receipt.get("toggle_count")
            if type(toggles) is not int or toggles != 1:
                self._controller_blocked = True
                return ActionReceipt("combat", "handoff_invalid", frame_id=frame.frame_id,
                                     evidence="BGI receipt did not prove exactly one start toggle")
            if (state not in TERMINAL_BGI_STATES or receipt.get("stopped") is not True
                    or receipt.get("inputs_released") is not True):
                self._controller_blocked = True
                return ActionReceipt("combat", "unknown", frame_id=frame.frame_id,
                                     inputs_released=receipt.get("inputs_released") if type(receipt.get("inputs_released")) is bool else None,
                                     evidence="BGI state or input release is unknown; block further input")
            reacquired = _safe_mapping(self.handoff.reacquire(receipt), "controller reacquire")
            if reacquired.get("reacquired") is not True:
                self._controller_blocked = True
                return ActionReceipt("combat", "ownership_unknown", frame_id=frame.frame_id,
                                     inputs_released=True, evidence="BGI stopped but runner reacquire was not proven")
            self._controller_blocked = False
            visual = False
            evidence = f"BGI terminal state={state}; no victory claim"
            if terminal_frame is not None and callable(terminal_witness):
                try:
                    w = _witness(_after(frame, terminal_frame, self.clock), terminal_witness, "combat_terminal_visual")
                    visual, evidence = True, w.detail or w.condition
                except FollowToolsError:
                    pass
            outcome = receipt.get("outcome")
            success_eligible = state == "stopped" and outcome not in {"error", "cancelled"}
            if not success_eligible:
                result_state = "terminated_error" if outcome == "error" or state == "error" else "terminated_unverified"
            else:
                result_state = "completed_verified" if visual else "completed_unverified"
            return ActionReceipt("combat", result_state,
                                 input_sent=True, inputs_released=True, visual_verified=visual,
                                 frame_id=terminal_frame.frame_id if terminal_frame else frame.frame_id,
                                 evidence=evidence, details={"bgi_state": state, "outcome": outcome})
        except Exception:
            self._controller_blocked = True
            return ActionReceipt("combat", "unknown", frame_id=frame.frame_id,
                                 evidence="BGI handoff outcome unknown; do not retry or send input")


__all__ = ["FollowTools", "FollowToolsError", "CurrentFrame", "FrameWitness", "ActionReceipt", "ControllerHandoff", "TERMINAL_BGI_STATES", "normalize_bgi_report"]
