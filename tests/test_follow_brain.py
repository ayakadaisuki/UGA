import json
import unittest

from uga.follow_brain import (
    FollowBrain, FollowBrainError, Frame, ProviderConfig, compare_offline,
    preflight, preflight_3425,
)

JPEG = b"\xff\xd8" + b"x" * 64 + b"\xff\xd9"
CFG = ProviderConfig("http://127.0.0.1:3425/v1", "group/deepseek-v4.1-flash-1017")


def response(decision):
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": json.dumps(decision)}, "finish_reason": "stop"}]}).encode()


class FollowBrainTests(unittest.TestCase):
    def make_transport(self, decision):
        calls = []

        def transport(method, endpoint, path, body, api_key, timeout, maximum):
            calls.append((method, endpoint.api_url, path, body, timeout))
            return response(decision)

        return transport, calls

    def test_takeoff_is_only_a_point_bound_proposal_with_a_landing(self):
        proposal={'frame_id':'ledge','target_object':{'label':'reachable roof','point':{'x':.56,'y':.62},'confidence':.91},'walkable_points':[],'action':{'kind':'takeoff'},'evidence':{'glide_ready':True},'observation':'visible roof','confidence':.9}
        transport,_=self.make_transport(proposal);brain=FollowBrain(CFG,transport=transport)
        self.assertEqual(brain.decide(Frame('ledge',JPEG),brief='launch-visible-glide').action,{'kind':'takeoff'})
        for key,value in [('evidence',{}),('target_object',None),('action',{'kind':'takeoff','key':'Space'})]:
            tr,_=self.make_transport(dict(proposal,**{key:value}))
            with self.assertRaises(FollowBrainError):FollowBrain(CFG,transport=tr).decide(Frame('ledge',JPEG),brief='launch-visible-glide')

    def test_single_step_contains_current_frame_and_context(self):
        decision = {
            "frame_id": "f002", "target_object": {"label": "星镜", "point": {"x": .7, "y": .4, "confidence": .9}, "confidence": .8},
            "walkable_points": [{"x": .5, "y": .8, "confidence": .7}],
            "action": {"kind": "move", "direction": "W", "speed": "normal", "duration_ms": 300},
            "evidence": {"interaction_prompt": "", "completion_cue": "金属支架可见", "notes": "沿道路前进"},
            "observation": "地面连续", "confidence": .8,
        }
        transport, calls = self.make_transport(decision)
        brain = FollowBrain(CFG, transport=transport)
        result = brain.decide(Frame("f002", JPEG), brief="从短阶走到首个星镜", current_segment="短阶→星镜",
                              previous_frame=Frame("f001", JPEG, "previous"),
                              reference_frame=Frame("guide", JPEG, "reference"),
                              local_views=[Frame("crop-a", JPEG, "local")])
        self.assertEqual(result.frame_id, "f002")
        self.assertEqual(result.action["direction"], "W")
        self.assertEqual(result.action["speed"], "normal")
        self.assertEqual(len(calls), 1)
        sent = json.loads(calls[0][3])
        self.assertEqual(sent["model"], CFG.model)
        self.assertEqual(sent["messages"][1]["content"][0]["text"][:1], "{")
        self.assertEqual(sent["messages"][1]["content"][1]["text"], "CURRENT frame_id=f002; base decision on this.")

    def test_action_restrictions_and_frame_binding(self):
        bad = {
            "frame_id": "old", "walkable_points": [], "action": {"kind": "move", "direction": "X", "speed": "normal"},
            "evidence": {},
        }
        brain = FollowBrain(CFG, transport=self.make_transport(bad)[0])
        with self.assertRaises(FollowBrainError):
            brain.decide(Frame("new", JPEG))

        bad["frame_id"] = "new"
        bad["action"] = {"kind": "interact", "key": "Enter"}
        with self.assertRaises(FollowBrainError):
            brain.decide(Frame("new", JPEG))

        bad["action"] = {"kind": "device_exit", "key": "Space", "ready": True}
        bad["evidence"] = {"device_exit_ready": False}
        with self.assertRaises(FollowBrainError):
            brain.decide(Frame("new", JPEG))

    def test_non_key_actions_are_validated_proposals_only(self):
        proposals = [
            ({"kind": "teleport", "destination": "Waypoint Alpha"}, {}),
            ({"kind": "combat"}, {}),
            ({"kind": "construction", "mode": "toggle"}, {}),
            ({"kind": "construction", "mode": "confirm"}, {}),
            ({"kind": "glide", "direction": "W", "duration_ms": 300}, {"glide_ready": True}),
        ]
        for action, evidence in proposals:
            with self.subTest(action=action):
                decision = {"frame_id": "f", "target_object": None, "walkable_points": [],
                            "action": action, "evidence": evidence}
                transport, calls = self.make_transport(decision)
                result = FollowBrain(CFG, transport=transport).decide(Frame("f", JPEG))
                self.assertEqual(result.action, action)
                self.assertEqual(len(calls), 1)  # Only the configured model request; no tool executes here.
                sent = json.loads(calls[0][3])
                prompt = sent["messages"][0]["content"]
                self.assertIn("proposals only", prompt)
                self.assertIn('"kind":"device_exit","key":"Space","ready":true', prompt)
                self.assertIn('"device_exit_ready":true', prompt)
                self.assertIn("seven top-level keys", prompt)

    def test_non_key_actions_reject_extra_or_invalid_parameters(self):
        invalid_actions = [
            {"kind": "teleport", "destination": "   "},
            {"kind": "teleport", "destination": "Waypoint", "key": "F"},
            {"kind": "combat", "target": "enemy"},
            {"kind": "construction", "mode": "destroy"},
            {"kind": "glide", "direction": "W", "duration_ms": 1201},
            {"kind": "glide", "direction": "W", "duration_ms": 300, "segments": 2},
        ]
        for action in invalid_actions:
            with self.subTest(action=action):
                decision = {"frame_id": "f", "walkable_points": [], "action": action, "evidence": {"glide_ready": True}}
                with self.assertRaises(FollowBrainError):
                    FollowBrain(CFG, transport=self.make_transport(decision)[0]).decide(Frame("f", JPEG))

    def test_device_exit_requires_current_frame_evidence_and_readiness(self):
        action = {"kind": "device_exit", "key": "Space", "ready": True}
        for evidence in ({}, {"device_exit_ready": False}):
            with self.subTest(evidence=evidence):
                decision = {"frame_id": "f", "walkable_points": [], "action": action, "evidence": evidence}
                with self.assertRaises(FollowBrainError):
                    FollowBrain(CFG, transport=self.make_transport(decision)[0]).decide(Frame("f", JPEG))
        decision = {"frame_id": "f", "walkable_points": [], "action": action,
                    "evidence": {"device_exit_ready": True}}
        result = FollowBrain(CFG, transport=self.make_transport(decision)[0]).decide(Frame("f", JPEG))
        self.assertEqual(result.action, action)
        self.assertIs(result.evidence["device_exit_ready"], True)

    def test_glide_requires_current_frame_precondition_and_one_bounded_segment(self):
        action = {"kind": "glide", "direction": "A", "duration_ms": 900}
        decision = {"frame_id": "f", "walkable_points": [], "action": action, "evidence": {}}
        with self.assertRaisesRegex(FollowBrainError, "glide_ready"):
            FollowBrain(CFG, transport=self.make_transport(decision)[0]).decide(Frame("f", JPEG))
        decision["evidence"] = {"glide_ready": True}
        result = FollowBrain(CFG, transport=self.make_transport(decision)[0]).decide(Frame("f", JPEG))
        self.assertEqual(result.action, action)

    def test_preflight_does_not_post_and_keeps_capability_unknown_when_unlisted(self):
        calls = []

        def transport(method, endpoint, path, body, api_key, timeout, maximum):
            calls.append((method, path, body))
            return json.dumps({"data": [{"id": "other", "modalities": {"input": ["text"]}}]}).encode()

        result = preflight(ProviderConfig("http://127.0.0.1:3425/v1", "not-listed"), transport=transport)
        self.assertTrue(result.reachable)
        self.assertEqual(result.models_status, "unlisted")
        self.assertIsNone(result.model_present)
        self.assertEqual(result.vision_capability, "unknown")
        self.assertEqual(calls[0][0], "GET")
        self.assertIsNone(calls[0][2])

    def test_offline_comparison_uses_same_frame_and_never_executes(self):
        decision = {"frame_id": "f", "target_object": None, "walkable_points": [], "action": {"kind": "stop"}, "evidence": {"notes": "停"}}
        transport, calls = self.make_transport(decision)
        results = compare_offline([CFG], {"current_frame": Frame("f", JPEG), "brief": "停下"}, transport_factory=lambda _: transport)
        self.assertTrue(results[0]["ok"])
        self.assertEqual(results[0]["decision"]["frame_id"], "f")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
