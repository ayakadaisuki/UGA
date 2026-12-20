import json
import unittest

from scripts.lumine2_idle_study import build_body, decode_kind, make_messages, sample_from_row


class IdleStudyTests(unittest.TestCase):
    def setUp(self):
        self.sample = sample_from_row({
            "observation_index": 0,
            "instruction": "沿石路前进",
            "system_message": {"role": "system", "content": "目标：沿石路前进"},
            "processed_frame": "/9j/AA==",
        }, user_text="屏外任务箭头左上", label="saved-frame-0")

    def test_classifies_native_empty_camera_and_movement_batches(self):
        empty = "<|action_start|>0 0 0" + "<|action_sep|>" * 6 + "<|action_end|>"
        camera = "<|action_start|>15 -2 0" + "<|action_sep|>" * 6 + "<|action_end|>"
        movement = "<|action_start|>0 0 0<|action_sep|>W" + "<|action_sep|>" * 5 + "<|action_end|>"
        self.assertEqual(decode_kind(empty), "empty")
        self.assertEqual(decode_kind(camera), "camera_only")
        self.assertEqual(decode_kind(movement), "movement")

    def test_hintless_and_guided_conditions_change_only_user_text(self):
        baseline = make_messages(self.sample, "baseline")
        hintless = make_messages(self.sample, "hintless")
        guided = make_messages(self.sample, "guided")
        self.assertEqual(baseline[0], hintless[0])
        self.assertEqual(baseline[1]["content"][-1], hintless[1]["content"][-1])
        self.assertEqual(baseline[1]["content"][0]["text"], "屏外任务箭头左上")
        self.assertIn("屏外任务箭头左上", guided[1]["content"][0]["text"])
        self.assertIn("总体目标", guided[1]["content"][0]["text"])
        self.assertEqual(len(baseline[1]["content"]), 2)
        self.assertEqual(len(hintless[1]["content"]), 1)

    def test_action_only_request_keeps_the_same_frame(self):
        body = json.loads(build_body(self.sample, "action_only", observation_index=7))
        self.assertTrue(body["action_only"])
        self.assertTrue(body["include_reasoning_context"])
        self.assertEqual(body["messages"][-1]["observation_index"], 7)
        self.assertEqual(body["messages"][-1]["content"][-1]["image_url"], "data:image/jpeg;base64,/9j/AA==")

    def test_non_action_reply_is_invalid(self):
        self.assertEqual(decode_kind("<|action_start|>0 0"), "invalid")


if __name__ == "__main__":
    unittest.main()
