from __future__ import annotations

import time
import unittest

from uga.follow_dispatch import DispatchReceipt, FollowDispatcher
from uga.follow_tools import (
    ControllerHandoff,
    CurrentFrame,
    FollowTools,
    FrameWitness,
)


class FollowDispatchTests(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.frame = CurrentFrame("policy-frame-1", payload=b"pixels", observed_at=self.now)
        self.calls = []

    def witness(self, frame, condition):
        return FrameWitness(frame.frame_id, condition, True, "independent-ocr", f"verified {condition}")

    def decision(self, action, *, frame_id=None, evidence=None):
        return {"frame_id": frame_id or self.frame.frame_id,
                "action": action, "evidence": evidence or {}}

    def test_dispatch_requires_exact_policy_frame_and_fresh_observation(self):
        tools = FollowTools(witness=self.witness)
        dispatch = FollowDispatcher(tools, teleport_destination_witness=self.witness, clock=lambda: self.now)
        stale_id = dispatch.dispatch(self.decision({"kind": "teleport", "destination": "North"}),
                                     CurrentFrame("new-frame", observed_at=self.now))
        self.assertEqual(stale_id.state, "stale_decision")
        missing_time = dispatch.dispatch(self.decision({"kind": "teleport", "destination": "North"}),
                                         CurrentFrame(self.frame.frame_id))
        self.assertEqual(missing_time.state, "frame_invalid")
        too_old = dispatch.dispatch(self.decision({"kind": "teleport", "destination": "North"}),
                                    CurrentFrame(self.frame.frame_id, observed_at=self.now - 40))
        self.assertEqual(too_old.state, "frame_invalid")

    def test_teleport_preview_never_calls_backend_and_execute_needs_destination_witness(self):
        def teleport(destination):
            self.calls.append(("teleport", destination))
            return {"state": "returned", "input_sent": True,
                    "inputs_released": True, "ownership_reacquired": True}
        tools = FollowTools(witness=self.witness, teleport=teleport, clock=lambda: self.now)
        dispatcher = FollowDispatcher(tools, teleport_destination_witness=self.witness, clock=lambda: self.now)
        action = self.decision({"kind": "teleport", "destination": "North"})
        preview = dispatcher.dispatch(action, self.frame)
        self.assertIsInstance(preview, DispatchReceipt)
        self.assertEqual(preview.state, "proposed")
        self.assertEqual(self.calls, [])
        missing = FollowDispatcher(tools, clock=lambda: self.now).dispatch(action, self.frame, execute=True)
        self.assertEqual(missing.state, "evidence_missing")
        self.assertEqual(self.calls, [])
        sent = dispatcher.dispatch(action, self.frame, execute=True)
        self.assertEqual(sent.state, "sent_unverified")
        self.assertFalse(sent.visual_verified)
        self.assertEqual(self.calls, [("teleport", "North")])

    def test_combat_requires_explicit_handoff_flag_and_request_is_runner_injected(self):
        handoff_events = []
        def release():
            handoff_events.append("release")
            return {"released": True, "inputs_released": True, "owner_after": "none"}
        def reacquire(receipt):
            handoff_events.append("reacquire")
            return {"reacquired": True}
        def bgi(request):
            handoff_events.append(("bgi", request.copy()))
            return {"state": "stopped", "stopped": True, "toggle_count": 1,
                    "inputs_released": True, "outcome": "error"}
        tools = FollowTools(handoff=ControllerHandoff(release=release, reacquire=reacquire),
                            bgi_handoff=bgi, clock=lambda: self.now)
        request = {"request_id": "req-1", "event": "strict-existing-schema"}
        dispatcher = FollowDispatcher(tools, enemy_witness=self.witness,
                                      combat_request_factory=lambda frame: request, clock=lambda: self.now)
        decision = self.decision({"kind": "combat"})
        proposed = dispatcher.dispatch(decision, self.frame)
        self.assertEqual(proposed.state, "proposed")
        no_auth = dispatcher.dispatch(decision, self.frame, execute=True)
        self.assertEqual(no_auth.state, "handoff_required")
        self.assertEqual(handoff_events, [])
        result = dispatcher.dispatch(decision, self.frame, execute=True, allow_combat_handoff=True)
        self.assertEqual(result.state, "terminated_error")
        self.assertFalse(result.ok)
        self.assertIsNone(result.details["controller_process_exited"])
        self.assertEqual(handoff_events, ["release", ("bgi", request), "reacquire"])

    def test_combat_unknown_ownership_consumes_input_and_blocks_retry(self):
        calls = []
        tools = FollowTools(handoff=ControllerHandoff(
            release=lambda: {"released": False, "inputs_released": False, "owner_after": "live_io"},
            reacquire=lambda _: {"reacquired": True}),
            bgi_handoff=lambda r: calls.append(r) or {}, clock=lambda: self.now)
        dispatcher = FollowDispatcher(tools, enemy_witness=self.witness,
                                      combat_request_factory=lambda _f: {"request_id": "req"}, clock=lambda: self.now)
        decision = self.decision({"kind": "combat"})
        result = dispatcher.dispatch(decision, self.frame, execute=True, allow_combat_handoff=True)
        self.assertEqual(result.state, "ownership_unknown")
        again = dispatcher.dispatch(decision, self.frame, execute=True, allow_combat_handoff=True)
        self.assertEqual(again.state, "controller_blocked")
        self.assertEqual(calls, [])

    def test_construction_requires_distinct_hud_and_main_review_sources(self):
        sent = []
        tools = FollowTools(sender=lambda tool, payload: sent.append((tool, payload)) or {
            "input_sent": True, "inputs_released": True}, clock=lambda: self.now)
        def hud(frame, condition):
            return FrameWitness(frame.frame_id, condition, True, "blueprint-hud-ocr", "visible construction HUD target")
        def main(frame, condition):
            return FrameWitness(frame.frame_id, condition, True, "main-independent-review", "approved blueprint review")
        dispatcher = FollowDispatcher(tools, construction_blueprint_hud=hud,
                                      construction_main_review=main, clock=lambda: self.now)
        decision = self.decision({"kind": "construction", "mode": "confirm"})
        absent_review = dispatcher.dispatch(decision, self.frame, execute=True, construction_review="short")
        self.assertEqual(absent_review.state, "manual_required")
        self.assertEqual(sent, [])
        preview = dispatcher.dispatch(decision, self.frame, construction_review="Independent human review: blueprint and target verified on this frame.")
        self.assertEqual(preview.state, "proposed")
        self.assertEqual(sent, [])
        result = dispatcher.dispatch(decision, self.frame, execute=True,
                                     construction_review="Independent human review: blueprint and target verified on this frame.")
        self.assertEqual(result.state, "sent_unverified")
        self.assertEqual(sent[0][0], "construction_confirm")
        self.assertEqual(sent[0][1]["button"], "left")

        def same_source(frame, condition):
            return FrameWitness(frame.frame_id, condition, True, "blueprint-hud-ocr", "not independent")
        unsafe = FollowDispatcher(tools, construction_blueprint_hud=hud,
                                  construction_main_review=same_source, clock=lambda: self.now)
        blocked = unsafe.dispatch(decision, self.frame, execute=True,
                                  construction_review="Independent human review: blueprint and target verified on this frame.")
        self.assertEqual(blocked.state, "evidence_missing")
        self.assertEqual(len(sent), 1)

    def test_glide_only_wings_deployed_w_short_current_frame_and_single_use(self):
        sends = []
        tools = FollowTools(clock=lambda: self.now)
        def wing_witness(frame, condition):
            self.assertEqual(condition, "glide_wings_deployed")
            return FrameWitness(frame.frame_id, condition, True, "current-frame-wing-detector", "wings visibly deployed")
        def send(direction, duration_ms, frame):
            sends.append((direction, duration_ms, frame.frame_id))
            return {"input_sent": True, "inputs_released": True, "landed": True}
        dispatcher = FollowDispatcher(tools, glide_witness=wing_witness,
                                      glide_sender=send, clock=lambda: self.now)
        missing_model_flag = dispatcher.dispatch(self.decision({"kind": "glide", "direction": "W", "duration_ms": 250}), self.frame, execute=True)
        self.assertEqual(missing_model_flag.state, "evidence_missing")
        no_space_jump = dispatcher.dispatch(self.decision({"kind": "glide", "direction": "Space", "duration_ms": 250}, evidence={"glide_ready": True}), self.frame, execute=True)
        self.assertEqual(no_space_jump.state, "invalid_action")
        no_witness = FollowDispatcher(tools, glide_sender=send, clock=lambda: self.now).dispatch(
            self.decision({"kind": "glide", "direction": "W", "duration_ms": 250}, evidence={"glide_ready": True}),
            self.frame, execute=True)
        self.assertEqual(no_witness.state, "evidence_missing")
        decision = self.decision({"kind": "glide", "direction": "W", "duration_ms": 250}, evidence={"glide_ready": True})
        result = dispatcher.dispatch(decision, self.frame, execute=True)
        self.assertEqual(result.state, "sent_unverified")
        self.assertFalse(result.visual_verified)  # An arbitrary backend "landed" flag proves nothing.
        repeated = dispatcher.dispatch(decision, self.frame, execute=True)
        self.assertEqual(repeated.state, "already_consumed")
        self.assertEqual(sends, [("W", 250, self.frame.frame_id)])

    def test_glide_unknown_receipt_is_consumed_and_never_replayed(self):
        sends = []
        tools = FollowTools(clock=lambda: self.now)
        dispatcher = FollowDispatcher(
            tools,
            glide_witness=lambda f, c: FrameWitness(f.frame_id, c, True, "wing-ocr", "wings deployed"),
            glide_sender=lambda d, ms, f: sends.append(d) or {"input_sent": True, "inputs_released": False},
            clock=lambda: self.now,
        )
        decision = self.decision({"kind": "glide", "direction": "W", "duration_ms": 100}, evidence={"glide_ready": True})
        self.assertEqual(dispatcher.dispatch(decision, self.frame, execute=True).state, "unknown")
        self.assertEqual(dispatcher.dispatch(decision, self.frame, execute=True).state, "already_consumed")
        self.assertEqual(sends, ["W"])

    def test_later_result_frame_must_be_new_and_witnessed(self):
        now = [self.now]
        tools = FollowTools(clock=lambda: now[0])
        dispatcher = FollowDispatcher(tools,
            glide_witness=lambda f, c: FrameWitness(f.frame_id, c, True, "wing-ocr", "wings deployed"),
            glide_sender=lambda *_: {"input_sent": True, "inputs_released": True},
            clock=lambda: now[0])
        decision = self.decision({"kind": "glide", "direction": "W", "duration_ms": 100}, evidence={"glide_ready": True})
        after = CurrentFrame("policy-frame-2", observed_at=self.now + 1)
        now[0] = self.now + 1
        result = dispatcher.dispatch(decision, self.frame, execute=True, after_frame=after,
                                     after_witness=lambda f, c: FrameWitness(f.frame_id, c, True, "post-frame-detector", "new frame reviewed"))
        self.assertEqual(result.state, "completed_verified")
        self.assertEqual(result.frame_id, after.frame_id)


if __name__ == "__main__":
    unittest.main()
