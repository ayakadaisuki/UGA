"""Injection-only dispatch for model-proposed late follow actions.

This module is the Runner-facing boundary after :mod:`uga.follow_brain`.
It never captures a screen, starts a process, presses a key, or interprets
model text as proof.  A Runner supplies a current ``CurrentFrame`` and explicit
independent witnesses, then opts into one dispatch.  All actual I/O remains in
``FollowTools`` or in an injected one-segment glide callback.

Typical construction wiring::

    dispatcher = FollowDispatcher(
        tools,
        construction_blueprint_hud=blueprint_hud_witness,
        construction_main_review=main_review_witness,
        glide_sender=one_segment_glide,
        combat_request_factory=make_strict_bgi_request,
    )
    receipt = dispatcher.dispatch(
        decision, current_frame, execute=True,
        construction_review=review_text,
        allow_combat_handoff=True,
    )

The two construction witness callbacks are deliberately separate roles.  The
blueprint-HUD callback proves the visible in-game target; the main-review
callback proves the independently reviewed blueprint.  They must identify the
The dispatch contract is strict: ``decision.frame_id`` MUST equal
``frame.frame_id``; ``frame`` must be the original policy frame with a fresh
``observed_at`` timestamp. The dispatcher does not rewrite decision IDs or bind
a later screenshot to an older decision. If the Runner captures a newer frame,
it must obtain a new model decision on that frame (and pass that original pair)
before dispatch; any separate revalidation API must explicitly prove the
source-frame relationship and is not implied here.

For glide, the supported proposal is a short W segment only when wings are
already visibly deployed in the current frame. A jump/takeoff/wing deployment
sequence is intentionally not implemented: that would need separately reviewed
terrain and movement-mode evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Mapping

from .follow_tools import (
    ActionReceipt,
    CurrentFrame,
    FollowTools,
    FollowToolsError,
    FrameWitness,
)


_ADVANCED_ACTIONS = frozenset({"teleport", "combat", "construction", "glide"})
_DIRECTIONS = frozenset({"W", "A", "S", "D"})
_CONSTRUCTION_MODES = frozenset({"toggle", "confirm"})


class FollowDispatchError(ValueError):
    """Invalid dispatcher wiring; action failures are returned as receipts."""


@dataclass(frozen=True, slots=True)
class DispatchReceipt:
    """Typed, JSON-friendly result of one proposed/attempted late action.

    ``state`` is intentionally descriptive rather than a success boolean.
    In particular, ``sent_unverified`` and ``completed_unverified`` never
    claim visual arrival, landing, construction completion, victory, or native
    process exit.
    """

    action_kind: str
    state: str
    input_sent: bool = False
    inputs_released: bool | None = None
    visual_verified: bool = False
    frame_id: str | None = None
    evidence: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)
    tool_receipt: ActionReceipt | None = None

    @property
    def ok(self) -> bool:
        """True only when an independent visual result witness verified it.

        A proposal, input receipt, backend terminal state, or model claim is
        never reported as successful here.  ``completed_unverified`` and
        ``sent_unverified`` therefore both remain false.
        """
        return self.state in {"arrived_verified", "completed_verified"} and self.visual_verified

    def public(self) -> dict[str, Any]:
        value = {
            "action_kind": self.action_kind,
            "state": self.state,
            "input_sent": self.input_sent,
            "inputs_released": self.inputs_released,
            "visual_verified": self.visual_verified,
            "frame_id": self.frame_id,
            "evidence": self.evidence,
            "details": dict(self.details),
        }
        if self.tool_receipt is not None:
            value["tool_receipt"] = self.tool_receipt.public()
        return value

    as_dict = public


# A shorter name is useful to callers that treat receipts as generic results.
DispatchResult = DispatchReceipt


def _frame_id(frame: Any) -> str | None:
    value = getattr(frame, "frame_id", None)
    return value if isinstance(value, str) else None


def _fresh(frame: CurrentFrame, clock: Callable[[], float], max_age_s: float) -> CurrentFrame:
    if not isinstance(frame, CurrentFrame):
        raise FollowToolsError("a CurrentFrame is required")
    if frame.observed_at is None:
        raise FollowToolsError("current frame must carry observed_at for dispatch")
    now = clock()
    age = now - float(frame.observed_at)
    if not math.isfinite(now) or age < -1.0 or age > max_age_s:
        raise FollowToolsError("current frame is stale or timestamp is outside the dispatch window")
    return frame


def _safe_witness(
    callback: Callable[[CurrentFrame, str], FrameWitness] | None,
    frame: CurrentFrame,
    condition: str,
) -> FrameWitness:
    if not callable(callback):
        raise FollowToolsError(f"independent {condition} witness is required")
    result = callback(frame, condition)
    if not isinstance(result, FrameWitness):
        raise FollowToolsError(f"{condition} witness must be a FrameWitness")
    if result.frame_id != frame.frame_id or result.condition != condition or not result.verified:
        raise FollowToolsError(f"{condition} witness does not match the current frame")
    return result


def _later_frame(before: CurrentFrame, after: CurrentFrame | None, clock: Callable[[], float], max_age_s: float) -> CurrentFrame:
    if after is None:
        raise FollowToolsError("a fresh result frame is required for visual verification")
    after = _fresh(after, clock, max_age_s)
    if after.frame_id == before.frame_id:
        raise FollowToolsError("result frame must be newer than the action frame")
    if before.observed_at is not None and after.observed_at is not None and after.observed_at < before.observed_at:
        raise FollowToolsError("result frame predates the action frame")
    return after


def _result_from_tool(kind: str, result: ActionReceipt) -> DispatchReceipt:
    return DispatchReceipt(
        action_kind=kind,
        state=result.state,
        input_sent=result.input_sent,
        inputs_released=result.inputs_released,
        visual_verified=result.visual_verified,
        frame_id=result.frame_id,
        evidence=result.evidence,
        details=result.details,
        tool_receipt=result,
    )


class FollowDispatcher:
    """Dispatch validated advanced proposals through injected late-action tools.

    ``tools`` must be a configured :class:`FollowTools` instance.  Callbacks
    are data-only seams for the Runner and tests; this class never supplies a
    desktop implementation.  ``glide_sender`` has the signature
    ``(direction, duration_ms, frame) -> Mapping`` and must release input before
    returning.  A glide dispatcher consumes at most one executed segment.
    """

    def __init__(
        self,
        tools: FollowTools,
        *,
        teleport_destination_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
        enemy_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
        construction_blueprint_hud: Callable[[CurrentFrame, str], FrameWitness] | None = None,
        construction_main_review: Callable[[CurrentFrame, str], FrameWitness] | None = None,
        glide_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
        glide_sender: Callable[[str, int, CurrentFrame], Mapping[str, Any]] | None = None,
        combat_request_factory: Callable[[CurrentFrame], Mapping[str, Any]] | None = None,
        clock: Callable[[], float] = time.time,
        max_frame_age_s: float = 30.0,
    ):
        if not isinstance(tools, FollowTools):
            raise FollowDispatchError("tools must be a FollowTools instance")
        if not callable(clock):
            raise FollowDispatchError("clock must be callable")
        if type(max_frame_age_s) not in (int, float) or not math.isfinite(float(max_frame_age_s)) or not 0 < max_frame_age_s <= 120:
            raise FollowDispatchError("max_frame_age_s must be finite and in (0, 120]")
        if glide_sender is not None and not callable(glide_sender):
            raise FollowDispatchError("glide_sender must be callable")
        if combat_request_factory is not None and not callable(combat_request_factory):
            raise FollowDispatchError("combat_request_factory must be callable")
        self.tools = tools
        self.teleport_destination_witness = teleport_destination_witness
        self.enemy_witness = enemy_witness
        self.construction_blueprint_hud = construction_blueprint_hud
        self.construction_main_review = construction_main_review
        self.glide_witness = glide_witness
        self.glide_sender = glide_sender
        self.combat_request_factory = combat_request_factory
        self.clock = clock
        self.max_frame_age_s = float(max_frame_age_s)
        self._glide_consumed = False
        self._controller_blocked = False

    def _failure(self, kind: str, state: str, frame: Any = None, *, evidence: str, details: Mapping[str, Any] | None = None) -> DispatchReceipt:
        return DispatchReceipt(kind, state, frame_id=_frame_id(frame), evidence=evidence, details=details or {})

    def _prepare(self, decision: Any, frame: CurrentFrame) -> tuple[str, dict[str, Any], Mapping[str, Any]] | DispatchReceipt:
        try:
            frame = _fresh(frame, self.clock, self.max_frame_age_s)
        except FollowToolsError as exc:
            return self._failure("unknown", "frame_invalid", frame, evidence=str(exc))
        action = decision.action if hasattr(decision, "action") else decision.get("action") if isinstance(decision, Mapping) else None
        decision_frame = decision.frame_id if hasattr(decision, "frame_id") else decision.get("frame_id") if isinstance(decision, Mapping) else None
        if decision_frame != frame.frame_id:
            return self._failure("unknown", "stale_decision", frame, evidence="decision frame_id does not match current frame")
        if not isinstance(action, Mapping) or not isinstance(action.get("kind"), str):
            return self._failure("unknown", "invalid_action", frame, evidence="advanced dispatch requires one object action")
        kind = action.get("kind")
        if kind not in _ADVANCED_ACTIONS:
            return self._failure(kind if isinstance(kind, str) else "unknown", "unsupported", frame, evidence="dispatcher accepts teleport, combat, construction, or glide only")
        allowed = {
            "teleport": {"kind", "destination"},
            "combat": {"kind"},
            "construction": {"kind", "mode"},
            "glide": {"kind", "direction", "duration_ms"},
        }[kind]
        if set(action) - allowed:
            return self._failure(kind, "invalid_action", frame, evidence="action contains unsupported fields")
        return kind, dict(action), decision.evidence if hasattr(decision, "evidence") else decision.get("evidence", {}) if isinstance(decision, Mapping) else {}

    def dispatch(
        self,
        decision: Any,
        frame: CurrentFrame,
        *,
        execute: bool = False,
        allow_combat_handoff: bool = False,
        construction_review: str | None = None,
        blueprint_hud_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
        main_review_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
        after_frame: CurrentFrame | None = None,
        after_witness: Callable[[CurrentFrame, str], FrameWitness] | None = None,
    ) -> DispatchReceipt:
        """Dispatch one advanced proposal.  Suggestions never authorize input."""
        prepared = self._prepare(decision, frame)
        if isinstance(prepared, DispatchReceipt):
            return prepared
        kind, action, model_evidence = prepared
        frame = frame
        if kind == "teleport":
            destination = action.get("destination")
            if type(destination) is not str or not 1 <= len(destination.strip()) <= 128:
                return self._failure(kind, "invalid_action", frame, evidence="teleport destination must be bounded nonempty text")
            if not callable(self.teleport_destination_witness):
                return self._failure(kind, "evidence_missing", frame, evidence="independent teleport destination witness is required")
            if not execute:
                try:
                    _safe_witness(self.teleport_destination_witness, frame, f"teleport_destination:{destination.strip()}")
                except Exception as exc:
                    return self._failure(kind, "evidence_missing", frame, evidence=str(exc))
                return DispatchReceipt(kind, "proposed", frame_id=frame.frame_id, evidence="destination witnessed; no input authorized", details={"destination": destination.strip()})
            result = self.tools.teleport(frame, destination.strip(), execute=True,
                                         destination_witness=self.teleport_destination_witness,
                                         after_frame=after_frame, arrival_witness=after_witness)
            return _result_from_tool(kind, result)

        if kind == "combat":
            if not callable(self.enemy_witness):
                return self._failure(kind, "evidence_missing", frame, evidence="independent enemy witness is required")
            if not execute:
                try:
                    _safe_witness(self.enemy_witness, frame, "combat_enemy_visible")
                except Exception as exc:
                    return self._failure(kind, "evidence_missing", frame, evidence=str(exc))
                return DispatchReceipt(kind, "proposed", frame_id=frame.frame_id, evidence="enemy witnessed; handoff not authorized")
            if not allow_combat_handoff:
                return self._failure(kind, "handoff_required", frame, evidence="combat requires explicit delayed handoff authorization")
            if self._controller_blocked:
                return self._failure(kind, "controller_blocked", frame, evidence="controller ownership is unknown; input remains blocked")
            if not callable(self.combat_request_factory):
                return self._failure(kind, "manual_required", frame, evidence="strict BGI request factory is not injected")
            try:
                request = self.combat_request_factory(frame)
                if not isinstance(request, Mapping) or not request.get("request_id"):
                    return self._failure(kind, "invalid_request", frame, evidence="combat request factory did not return a request_id")
            except Exception:
                return self._failure(kind, "invalid_request", frame, evidence="combat request factory failed")
            result = self.tools.combat(frame, request=dict(request), execute=True,
                                       enemy_witness=self.enemy_witness,
                                       terminal_frame=after_frame, terminal_witness=after_witness)
            if result.state in {"unknown", "ownership_unknown", "handoff_invalid"}:
                self._controller_blocked = True
            # No field here claims the original controller process exited.  That
            # fact belongs to the injected late backend's independent receipt.
            details = dict(result.details)
            details.setdefault("controller_process_exited", None)
            return DispatchReceipt(kind, result.state, input_sent=result.input_sent,
                                   inputs_released=result.inputs_released,
                                   visual_verified=result.visual_verified,
                                   frame_id=result.frame_id, evidence=result.evidence,
                                   details=details, tool_receipt=result)

        if kind == "construction":
            mode = action.get("mode")
            if mode not in _CONSTRUCTION_MODES:
                return self._failure(kind, "invalid_action", frame, evidence="construction mode must be toggle or confirm")
            review = construction_review
            if not isinstance(review, str) or len(review.strip()) < 40:
                return self._failure(kind, "manual_required", frame, evidence="independent blueprint HUD and main-review text are required")
            blueprint_cb = blueprint_hud_witness or self.construction_blueprint_hud
            review_cb = main_review_witness or self.construction_main_review
            try:
                hud = _safe_witness(blueprint_cb, frame, "blueprint_hud")
                main = _safe_witness(review_cb, frame, "main_review")
                if hud.source == main.source:
                    raise FollowToolsError("blueprint HUD and main review witnesses must have independent sources")
                condition = "construct_mode_target" if mode == "toggle" else "construct_confirmation_target"
                combined = FrameWitness(frame.frame_id, condition, True, "blueprint_hud+main_review",
                                        f"HUD:{hud.detail}; review:{main.detail}")
            except Exception as exc:
                return self._failure(kind, "evidence_missing", frame, evidence=str(exc))
            if not execute:
                return DispatchReceipt(kind, "proposed", frame_id=frame.frame_id,
                                       evidence=combined.detail, details={"mode": mode, "reviewed": True})
            result = self.tools.construction(frame, mode=mode, review=review, execute=True,
                                             construction_witness=lambda _f, _c: combined)
            return _result_from_tool(kind, result)

        # glide
        direction = action.get("direction")
        duration = action.get("duration_ms")
        if direction != "W" or type(duration) is not int or not 50 <= duration <= 1200:
            return self._failure(kind, "invalid_action", frame, evidence="deployed-wing glide supports one W segment of 50-1200ms only")
        if not isinstance(model_evidence, Mapping) or model_evidence.get("glide_ready") is not True:
            return self._failure(kind, "evidence_missing", frame, evidence="decision must propose glide_ready from the current frame")
        try:
            if not callable(self.glide_witness):
                return self._failure(kind, "evidence_missing", frame, evidence="independent deployed-wing witness is required")
            ready = _safe_witness(self.glide_witness, frame, "glide_wings_deployed")
        except Exception as exc:
            return self._failure(kind, "evidence_missing", frame, evidence=str(exc))
        if not execute:
            return DispatchReceipt(kind, "proposed", frame_id=frame.frame_id, evidence=ready.detail or "glide-ready witness", details={"direction": direction, "duration_ms": duration})
        if self._glide_consumed:
            return self._failure(kind, "already_consumed", frame, evidence="one-segment glide dispatch already consumed; no replay")
        self._glide_consumed = True
        if not callable(self.glide_sender):
            return self._failure(kind, "manual_required", frame, evidence="no one-segment glide sender is injected")
        try:
            raw = self.glide_sender(direction, duration, frame)
            if not isinstance(raw, Mapping):
                return self._failure(kind, "unknown", frame, evidence="glide sender returned an invalid receipt")
            sent = raw.get("input_sent") is True
            released = raw.get("inputs_released") if type(raw.get("inputs_released")) is bool else None
            if not sent or released is not True:
                return self._failure(kind, "unknown", frame, evidence="glide input/release outcome is unknown", details=dict(raw))
            visual = False
            result_frame_id = frame.frame_id
            evidence = "one segment released; backend receipt is not landing proof"
            if after_frame is not None and after_witness is not None:
                after = _later_frame(frame, after_frame, self.clock, self.max_frame_age_s)
                witness = _safe_witness(after_witness, after, "glide_result")
                visual, result_frame_id, evidence = True, after.frame_id, witness.detail or witness.condition
            return DispatchReceipt(kind, "completed_verified" if visual else "sent_unverified",
                                   input_sent=True, inputs_released=True, visual_verified=visual,
                                   frame_id=result_frame_id, evidence=evidence,
                                   details={"direction": direction, "duration_ms": duration})
        except Exception:
            return self._failure(kind, "unknown", frame, evidence="glide sender outcome unknown; do not replay")

    # Explicit aliases make Runner integration discoverable and testable.
    dispatch_action = dispatch

    def dispatch_teleport(self, frame: CurrentFrame, destination: str, **kwargs) -> DispatchReceipt:
        return self.dispatch({"frame_id": frame.frame_id, "action": {"kind": "teleport", "destination": destination}}, frame, **kwargs)

    def dispatch_combat(self, frame: CurrentFrame, **kwargs) -> DispatchReceipt:
        return self.dispatch({"frame_id": frame.frame_id, "action": {"kind": "combat"}}, frame, **kwargs)

    def dispatch_construction(self, frame: CurrentFrame, mode: str, **kwargs) -> DispatchReceipt:
        return self.dispatch({"frame_id": frame.frame_id, "action": {"kind": "construction", "mode": mode}}, frame, **kwargs)

    def dispatch_glide(self, frame: CurrentFrame, direction: str, duration_ms: int, **kwargs) -> DispatchReceipt:
        return self.dispatch({"frame_id": frame.frame_id, "action": {"kind": "glide", "direction": direction, "duration_ms": duration_ms}}, frame, **kwargs)


FollowDispatch = FollowDispatcher


__all__ = [
    "FollowDispatchError", "DispatchReceipt", "DispatchResult", "FollowDispatcher", "FollowDispatch",
]
