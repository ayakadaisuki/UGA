import unittest
import time

from uga.follow_tools import (
    ActionReceipt,
    ControllerHandoff,
    CurrentFrame,
    FollowTools,
    FollowToolsError,
    FrameWitness,
)


class FollowToolsTests(unittest.TestCase):
    def setUp(self):
        self.frame = CurrentFrame("f-001", payload=b"frame", observed_at=time.time())
        self.calls = []

    def witness(self, frame, condition):
        return FrameWitness(frame.frame_id, condition, True, "independent-ocr", "fresh visual match")

    def test_interact_requires_current_frame_witness_not_model_claim(self):
        tools = FollowTools()
        with self.assertRaises(FollowToolsError):
            tools.interact(self.frame, execute=False)

        def model_witness(frame, condition):
            return FrameWitness(frame.frame_id, condition, True, "model", "I see F")

        with self.assertRaises(FollowToolsError):
            FollowTools(witness=model_witness).interact(self.frame)

    def test_interact_preview_and_execute_never_claim_visual_success_from_receipt(self):
        tools = FollowTools(witness=self.witness)
        preview = tools.interact(self.frame)
        self.assertEqual(preview.state, "proposed")
        self.assertFalse(preview.input_sent)

        def sender(tool, payload):
            self.calls.append((tool, payload))
            return {"input_sent": True, "inputs_released": True}

        tools = FollowTools(witness=self.witness, sender=sender)
        result = tools.interact(self.frame, expected_prompt="F", execute=True)
        self.assertEqual(result.state, "sent_unverified")
        self.assertFalse(result.visual_verified)
        self.assertEqual(self.calls[0][1]["key"], "F")

        after = CurrentFrame("f-002", payload=b"after", observed_at=time.time())
        result = tools.interact(self.frame, execute=True, after_frame=after, after_witness=self.witness)
        self.assertEqual(result.state, "completed")
        self.assertTrue(result.visual_verified)

    def test_teleport_requires_destination_witness_and_never_claims_arrival(self):
        seen = []

        def tp(destination):
            seen.append(destination)
            return {"state": "returned", "input_sent": True, "inputs_released": True, "ownership_reacquired": True}

        tools = FollowTools(witness=self.witness, teleport=tp)
        self.assertEqual(tools.teleport(self.frame, "Port Ormos").state, "proposed")
        result = tools.teleport(self.frame, "Port Ormos", execute=True)
        self.assertEqual(result.state, "sent_unverified")
        self.assertFalse(result.visual_verified)
        self.assertEqual(seen, ["Port Ormos"])

        after = CurrentFrame("f-003", payload=b"arrival", observed_at=time.time())
        result = tools.teleport(self.frame, "Port Ormos", execute=True,
                                after_frame=after, arrival_witness=self.witness)
        self.assertEqual(result.state, "arrived_verified")
        self.assertTrue(result.visual_verified)

    def test_construction_is_fixed_reviewed_action_and_no_arbitrary_key(self):
        tools = FollowTools(witness=self.witness)
        short = tools.construction(self.frame, mode="toggle", review="too short")
        self.assertEqual(short.state, "manual_required")
        self.assertFalse(short.input_sent)
        review = "Independent reviewer confirms the current blueprint target and mode from this fresh frame."
        proposal = tools.construction(self.frame, mode="toggle", review=review)
        self.assertEqual(proposal.details["key"], "T")
        self.assertEqual(proposal.state, "proposed")
        with self.assertRaises(FollowToolsError):
            tools.construction(self.frame, mode="bogus", review=review)

        def sender(tool, payload):
            self.calls.append((tool, payload))
            return {"input_sent": True, "inputs_released": True}

        tools = FollowTools(witness=self.witness, sender=sender)
        receipt = tools.construction(self.frame, mode="confirm", review=review, execute=True)
        self.assertEqual(receipt.state, "sent_unverified")
        self.assertEqual(self.calls[0][0], "construction_confirm")
        self.assertEqual(self.calls[0][1]["button"], "left")
        self.assertEqual(self.calls[0][1]["cursor_move"], False)

    def test_combat_requires_explicit_release_bgi_once_natural_stop_and_reacquire(self):
        calls = []
        handoff_calls = []

        def release():
            calls.append("release")
            return {"released": True, "owner_after": "none", "inputs_released": True}

        def reacquire(receipt):
            calls.append(("reacquire", receipt["state"]))
            return {"reacquired": True, "owner": "live_io"}

        def bgi(request):
            handoff_calls.append(request)
            return {"state": "stopped", "stopped": True, "toggle_count": 1, "inputs_released": True,
                    "outcome": "error"}

        tools = FollowTools(witness=self.witness, handoff=ControllerHandoff(release=release, reacquire=reacquire),
                            bgi_handoff=bgi)
        request = {"request_id": "combat-001", "game_pid": 123, "game_hwnd": 456}
        proposed = tools.combat(self.frame, request=request)
        self.assertEqual(proposed.state, "proposed")
        result = tools.combat(self.frame, request=request, execute=True)
        self.assertEqual(result.state, "terminated_error")
        self.assertTrue(result.input_sent)
        self.assertEqual(len(handoff_calls), 1)
        self.assertEqual(handoff_calls[0], request)  # strict existing supervisor payload is passed unchanged
        self.assertEqual(calls, ["release", ("reacquire", "stopped")])
        again = tools.combat(self.frame, request={"request_id": "combat-002"}, execute=True)
        self.assertEqual(again.state, "already_handed_off")
        self.assertEqual(len(handoff_calls), 1)

    def test_combat_invalid_receipt_or_lease_never_retries(self):
        def release():
            return {"released": False, "owner_after": "live_io"}

        tools = FollowTools(witness=self.witness,
                            handoff=ControllerHandoff(release=release, reacquire=lambda _: {"reacquired": True}),
                            bgi_handoff=lambda _: self.fail("must not call BGI"))
        result = tools.combat(self.frame, request={"request_id": "combat-003"}, execute=True)
        self.assertEqual(result.state, "ownership_unknown")

        calls = []
        tools = FollowTools(witness=self.witness,
                            handoff=ControllerHandoff(release=lambda: {"released": True, "owner_after": "none", "inputs_released": True},
                                                       reacquire=lambda _: {"reacquired": True}),
                            bgi_handoff=lambda request: calls.append(request) or {"state": "stopped", "toggle_count": 2, "inputs_released": True})
        result = tools.combat(self.frame, request={"request_id": "combat-004"}, execute=True)
        self.assertEqual(result.state, "handoff_invalid")
        self.assertEqual(len(calls), 1)
        again = tools.combat(self.frame, request={"request_id": "combat-004"}, execute=True)
        self.assertEqual(again.state, "unknown")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
