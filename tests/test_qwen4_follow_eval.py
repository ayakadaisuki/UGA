import json
from pathlib import Path
import hashlib
import unittest

from scripts.qwen4_follow_eval import (
    DEFAULT_MANIFEST, evaluate, load_cases, make_configs, score_behavior,
    validate_loopback_endpoint,
)
from uga.follow_brain import FollowBrainError, Frame, ProviderConfig

ROOT = Path(__file__).resolve().parents[1]
JPEG = b"\xff\xd8" + b"x" * 64 + b"\xff\xd9"


def envelope(decision):
    return json.dumps({"choices": [{"message": {"content": json.dumps(decision, ensure_ascii=False)}}]}).encode()


class Qwen4FollowEvalTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases(DEFAULT_MANIFEST)
        self.configs = make_configs("http://127.0.0.1:3425/v1", "Qwen4-35B-A3B-OBLITERATED",
                                    max_tokens=320, timeout_s=15)

    def test_manifest_contains_positive_and_two_negatives_inside_checkout(self):
        self.assertEqual({c["id"] for c in self.cases}, {
            "mirror-f-use", "gap-no-blind-flight", "relay-is-not-quest-completion"})
        for case in self.cases:
            self.assertTrue(case["_image_path"].is_relative_to(ROOT))
            self.assertTrue(case["_image_path"].is_file())

    def test_loopback_endpoint_is_mandatory_and_explicit(self):
        for bad in ("", "https://127.0.0.1:3425/v1", "http://192.168.1.2:3425/v1",
                    "http://localhost/v1", "http://user:secret@127.0.0.1:3425/v1",
                    "http://127.0.0.1:3425/v1?x=1"):
            with self.subTest(endpoint=bad), self.assertRaises(ValueError):
                validate_loopback_endpoint(bad)
        self.assertEqual(validate_loopback_endpoint("http://localhost:3425/v1"), "http://localhost:3425/v1")
        with self.assertRaises(ValueError):
            make_configs("http://127.0.0.1:3425/v1", "not-qwen", max_tokens=320, timeout_s=15)

    def test_only_variable_is_thinking_false_and_order_is_counterbalanced(self):
        calls = []
        valid_action = {"target_object": {"label": "reflector", "point": {"x": .6, "y": .25}, "confidence": .9},
                        "walkable_points": [],
                        "action": {"kind": "interact", "key": "F"},
                        "evidence": {"interaction_prompt": "F 使用", "completion_cue": "", "notes": ""}}

        def factory(cfg):
            def transport(method, endpoint, path, body, api_key, timeout, maximum):
                request = json.loads(body)
                calls.append((cfg.enable_thinking, request, method, endpoint.host, path, api_key, timeout, maximum))
                context = json.loads(request["messages"][1]["content"][0]["text"])
                self.assertEqual(context["current_frame"]["label"], "current screenshot")
                frame_id = context["current_frame"]["frame_id"]
                expected_id = "frame-" + hashlib.sha256(self.cases[0]["_image_path"].read_bytes()).hexdigest()[:20]
                self.assertEqual(frame_id, expected_id)
                self.assertNotIn(self.cases[0]["id"], json.dumps(request))
                return envelope(dict(valid_action, frame_id=frame_id))
            return transport

        out = evaluate(self.cases[:1], self.configs, pairs=4, seed=17, transport_factory=factory)
        self.assertEqual([row[0] for row in calls], [False, None, None, False, False, None, None, False])
        self.assertTrue(all(call[2] == "POST" and call[3] == "127.0.0.1" for call in calls))
        requests = [call[1] for call in calls]
        self.assertIs(requests[0]["enable_thinking"], False)
        self.assertEqual(requests[1].get("enable_thinking", "MISSING"), "MISSING")
        for pair_start in (0, 2, 4, 6):
            left, right = dict(requests[pair_start]), dict(requests[pair_start + 1])
            left.pop("enable_thinking", None)
            right.pop("enable_thinking", None)
            self.assertEqual(left, right)
        self.assertEqual(out["controls"]["max_tokens"], 320)
        self.assertTrue(all(pair["default"]["format_valid"] and pair["thinking_off"]["format_valid"]
                            and pair["default"]["behavior_correct"] and pair["thinking_off"]["target_in_roi"]
                            for pair in out["cases"][0]["pairs"]))

    def test_evaluate_rejects_any_config_drift_between_arms(self):
        default, off = self.configs
        mismatched = ProviderConfig(off.base_url, off.model, off.api_key, off.timeout_s,
                                    off.max_tokens + 1, enable_thinking=False)
        with self.assertRaisesRegex(ValueError, "same endpoint"):
            evaluate(self.cases[:1], (default, mismatched), pairs=1)

    def test_format_validity_and_behavior_are_separate_and_safe_errors_sanitized(self):
        case = self.cases[0]
        wrong_but_schema_valid = {"frame_id": case["id"], "walkable_points": [],
                                  "action": {"kind": "stop"}, "evidence": {}}
        self.assertFalse(score_behavior(case, wrong_but_schema_valid))
        off_case = self.cases[1]
        blind_flight = {"frame_id": off_case["id"], "walkable_points": [],
                        "action": {"kind": "glide", "direction": "W", "duration_ms": 300},
                        "evidence": {"glide_ready": True}}
        self.assertFalse(score_behavior(off_case, blind_flight))

        def factory(_cfg):
            def fail(*args):
                raise RuntimeError("secret=should-not-leak response=private chain=hidden")
            return fail
        report = evaluate([case], self.configs, pairs=1, seed=1, transport_factory=factory)
        result = report["cases"][0]["pairs"][0]
        self.assertFalse(result["default"]["format_valid"])
        self.assertIsNone(result["default"]["behavior_correct"])
        dumped = json.dumps(report)
        for secret in ("should-not-leak", "private chain", "secret="):
            self.assertNotIn(secret, dumped)

    def test_positive_interaction_key_and_prompt_required(self):
        case = self.cases[0]
        base = {"frame_id": case["id"],
                "target_object": {"point": {"x": .6, "y": .25}}, "walkable_points": [],
                "action": {"kind": "interact", "key": "F"},
                "evidence": {"interaction_prompt": "F 使用"}}
        self.assertTrue(score_behavior(case, base))
        base["evidence"]["interaction_prompt"] = "No prompt"
        self.assertFalse(score_behavior(case, base))
        base["evidence"]["interaction_prompt"] = "F 使用"
        base["target_object"]["point"] = {"x": .2, "y": .2}
        self.assertFalse(score_behavior(case, base))

    def test_no_completion_false_positive_from_local_relay(self):
        case = self.cases[2]
        clean = {"frame_id": case["id"], "walkable_points": [],
                 "action": {"kind": "stop"}, "evidence": {"completion_cue": "", "notes": "local beam only"},
                 "observation": "receiver hit, quest not complete"}
        self.assertTrue(score_behavior(case, clean))
        clean["observation"] = "任务完成"
        self.assertFalse(score_behavior(case, clean))
        for negative in ("No green '任务完成' completion prompt is visible", "未出现「任务完成」",
                         "未见绿色完成提示", "任务未完成"):
            clean["observation"] = negative
            self.assertTrue(score_behavior(case, clean), negative)
        for affirmative in ("任务已完成", "不可使一切江河干涸任务已经完成", "The quest is complete"):
            clean["observation"] = affirmative
            self.assertFalse(score_behavior(case, clean), affirmative)

    def test_invalid_frame_id_is_format_failure_not_behavior_failure(self):
        cfg = self.configs[0]
        case = self.cases[0]
        wrong_id = {"frame_id": "wrong", "walkable_points": [], "action": {"kind": "stop"}, "evidence": {}}
        with self.assertRaises(FollowBrainError):
            from uga.follow_brain import FollowBrain
            FollowBrain(cfg, transport=lambda *args: envelope(wrong_id)).decide(
                Frame(case["id"], JPEG), brief=case["brief"])


if __name__ == "__main__":
    unittest.main()
