"""A time- and action-bounded exploration run over one explicitly targeted window."""

from __future__ import annotations

import io
import json
import math
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

from .actions import candidate_actions, run_action
from .movement import MoveStatus
from .observation import describe_frame
from .planner import PlannerTimedOut
from .session import _compare, read_frame

MAX_SECONDS = 300
MAX_CALLS = 30
MIN_PACE_S = 8
MAX_MODEL_S = 17.0
_CAPTURE_S = 5
# Do not expose general action registration to this experiment.
_IDS = frozenset(("wait", "move_forward", "move_backward", "move_left", "move_right", "jump"))


def crop_frame(image):
    """Discard game-window edges before processing, storage, or transmission."""
    w, h = image.size
    if w < 320 or h < 180 or not 1.6 <= w / h <= 1.9:
        raise ValueError("This crop profile requires a landscape 16:9-like game window.")
    center = image.crop((int(w * .14), int(h * .16), int(w * .86), int(h * .80))).convert("RGB")
    center.thumbnail((640, 420))
    center.info.clear()
    return center


def _png(frame):
    buffer = io.BytesIO()
    frame.save(buffer, format="PNG")
    return buffer.getvalue()


def explore(target, run: Path, controls, *, executor, planner, seconds=300, capture=read_frame,
            ui_profile=None, max_frame_age_s=None, spread_requests=False) -> dict:
    """Observe and issue one action at a time, stopping permanently on loss of focus."""
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= MAX_SECONDS:
        raise ValueError("exploration requires a positive time budget of at most 300 seconds")
    if max_frame_age_s is not None and (not math.isfinite(max_frame_age_s) or not 0 < max_frame_age_s <= 3):
        raise ValueError("frame age limit must be positive and at most 3 seconds")
    if not 20 <= controls.move_ms <= 200:
        raise ValueError("exploration limits movement holds to 200 ms")
    backend = executor.backend
    default_candidates = [action for action in candidate_actions() if action["id"] in _IDS]
    pace = MIN_PACE_S if ui_profile is None else 3.0
    call_cap = MAX_CALLS if ui_profile is None else 40
    if spread_requests:
        # Keep the same call cap, but don't spend all 40 calls in the first two minutes.
        pace = max(pace, seconds / call_cap)
    model_timeout = MAX_MODEL_S if ui_profile is None else 26.0
    started = monotonic()
    deadline = started + seconds
    cancelled = Event()
    finished = Event()
    guard_lock = Lock()
    reason = None
    report = {"target": str(target), "run": str(run), "budget_s": seconds, "model_calls": 0,
              "inputs_sent": 0, "waits": 0, "discarded": 0, "timeouts": 0, "events": [],
              "verification": {"effect": "unknown"}}

    def stop(value):
        nonlocal reason
        with guard_lock:
            if reason is None:
                reason = value
                cancelled.set()
        return False

    def active():
        if cancelled.is_set():
            return False
        if monotonic() >= deadline:
            return stop("deadline")
        try:
            if backend.stop_requested():
                return stop("f8")
            if not backend.is_target_active():
                return stop("target_inactive")
        except (OSError, RuntimeError):
            return stop("guard_error")
        return not cancelled.is_set()

    def watchdog():
        while not finished.is_set() and active():
            finished.wait(0.04)

    baseline_size = None

    def view():
        nonlocal baseline_size
        frame = capture(target)
        if baseline_size is None:
            baseline_size = frame.size
        if frame.size != baseline_size:
            raise ValueError("Game-window dimensions changed during exploration.")
        visible = crop_frame(frame) if ui_profile is None else frame
        if describe_frame(visible)["quality"] != "usable":
            raise ValueError("Game view is not usable.")
        return visible

    watcher = Thread(target=watchdog, name="uga-exploration-guard", daemon=True)
    try:
        with (run / "explore.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            def record(kind, **fields):
                item = {"elapsed_s": round(monotonic() - started, 3), "event": kind, **fields}
                report["events"].append(item)
                log.write(json.dumps(item, ensure_ascii=False) + "\n")

            watcher.start()
            try:
                next_call = started
                consecutive_timeouts = 0
                while active():
                    now = monotonic()
                    if report["model_calls"] >= call_cap or deadline - now < _CAPTURE_S + 2:
                        cancelled.wait(max(0.0, deadline - now))
                        break
                    if now < next_call:
                        cancelled.wait(min(next_call, deadline) - now)
                        continue
                    observation_started = monotonic()
                    try:
                        before = view()
                    except (OSError, RuntimeError, ValueError) as exc:
                        record("capture_failed", error_type=type(exc).__name__)
                        stop("capture_error")
                        break
                    if not active():
                        break
                    scene = ui_profile.state(before) if ui_profile else None
                    if scene == "unknown":
                        report["waits"] += 1
                        record("unrecognized_ui")
                        next_call = monotonic() + pace
                        continue
                    candidates = ui_profile.candidates(before) if ui_profile else default_candidates
                    budget = min(model_timeout, deadline - monotonic() - 1)
                    if budget < 1:
                        cancelled.wait(max(0.0, deadline - monotonic()))
                        break
                    payload = _png(ui_profile.model_frame(before) if ui_profile else before)
                    if not active():
                        break
                    index = report["model_calls"] + 1
                    if index in (1, 6, 12, 18, 24, 30):
                        (run / f"frame-{index:02}.png").write_bytes(payload)
                    decision_at = monotonic()
                    next_call = decision_at + pace
                    report["model_calls"] = index
                    try:
                        proposal = planner(payload, [dict(action) for action in candidates], budget)
                    except PlannerTimedOut:
                        consecutive_timeouts += 1
                        report["timeouts"] += 1
                        record("planner_timeout", request=index, api_s=round(monotonic() - decision_at, 3))
                        if consecutive_timeouts >= 2 or report["timeouts"] >= 3:
                            stop("planner_timeout")
                            break
                        # No action was returned. Wait, then start over from a fresh image.
                        continue
                    except (OSError, RuntimeError, ValueError) as exc:
                        record("planner_failed", request=index, error_type=type(exc).__name__,
                               detail=str(exc)[:180] if type(exc).__name__ == "PlannerError" else "")
                        stop("planner_error")
                        break
                    consecutive_timeouts = 0
                    if not active():
                        record("proposal_unused", request=index)
                        break
                    api_s = round(monotonic() - decision_at, 3)
                    selected = proposal.get("action_id") if type(proposal) is dict else None
                    admitted = {item["id"] for item in candidates}
                    if type(selected) is not str or selected not in admitted:
                        record("proposal_rejected", request=index, api_s=api_s)
                        stop("planner_error")
                        break
                    extra = ({"ui": scene, "scene_note": str(proposal.get("scene", ""))[:100],
                              "reason": str(proposal.get("reason", ""))[:100]} if scene else {})
                    record("proposal", request=index, action=selected, api_s=api_s, **extra)
                    if selected == "wait":
                        report["waits"] += 1
                        continue
                    if deadline - monotonic() < _CAPTURE_S + 0.45:
                        report["discarded"] += 1
                        record("proposal_discarded", request=index, reason="time_budget")
                        continue
                    try:
                        fresh = view()
                    except (OSError, RuntimeError, ValueError) as exc:
                        record("capture_failed", request=index, error_type=type(exc).__name__)
                        stop("capture_error")
                        break
                    if not active():
                        break
                    if ui_profile and (ui_profile.state(fresh) != scene or selected not in {
                            item["id"] for item in ui_profile.candidates(fresh)}):
                        report["discarded"] += 1
                        record("proposal_discarded", request=index, reason="ui_changed")
                        continue
                    delta = _compare(before, fresh)
                    if (ui_profile is None or scene == "world") and (
                            delta["visual_delta"] == "size_changed" or delta["mean_luma_delta"] > 19
                            or delta["changed_fraction"] > .50):
                        report["discarded"] += 1
                        record("proposal_discarded", request=index, reason="scene_changed", **delta)
                        continue
                    if max_frame_age_s is not None and monotonic() - observation_started > max_frame_age_s:
                        report["discarded"] += 1
                        record("proposal_discarded", request=index, reason="stale_frame")
                        continue
                    if not active() or deadline - monotonic() < .25:
                        break
                    try:
                        receipt = (ui_profile.execute(selected, fresh, controls, executor, cancelled) if ui_profile
                                   else run_action(selected, controls, executor, cancel=cancelled))
                    except (OSError, RuntimeError, ValueError) as exc:
                        record("input_failed", request=index, error_type=type(exc).__name__)
                        stop("input_error")
                        break
                    record("input", request=index, action=selected, **asdict(receipt))
                    if receipt.status != MoveStatus.SENT:
                        if active():
                            stop("input_refused")
                        break
                    report["inputs_sent"] += 1
                    settle_s = .85 if ui_profile and scene != "world" else .23
                    if cancelled.wait(settle_s) or not active() or deadline - monotonic() < _CAPTURE_S + .05:
                        continue
                    try:
                        after = view()
                        if active():
                            record("after_input", request=index, **_compare(fresh, after),
                                   **({"ui_after": ui_profile.state(after)} if ui_profile else {}))
                            if ui_profile and selected not in _IDS and not (run / f"result-{index:02}.png").exists() and index <= 40:
                                if ui_profile.state(after) != "unknown" and sum(1 for _ in run.glob("result-*.png")) < 10:
                                    (run / f"result-{index:02}.png").write_bytes(_png(ui_profile.model_frame(after)))
                    except (OSError, RuntimeError, ValueError) as exc:
                        record("capture_failed", request=index, error_type=type(exc).__name__)
                        stop("capture_error")
                        break
                if reason is None:
                    cancelled.wait(max(0.0, deadline - monotonic()))
                    active()
            except KeyboardInterrupt:
                stop("interrupted")
                record("interrupted")
    finally:
        finished.set()
        if watcher.ident is not None:
            watcher.join(timeout=.25)
        report["stop_reason"] = reason or "incomplete"
        report["elapsed_s"] = round(monotonic() - started, 3)
        (run / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
