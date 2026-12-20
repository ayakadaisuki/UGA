"""Offline checks for native SASH request construction and reply adaptation."""

import ast
import base64
from io import BytesIO
import json
from pathlib import Path
import unittest

from PIL import Image

from uga.lumine2_native_client import (NativeLumine2Client, NativeLumine2Error,
                                      encode_native_frame)


CLIENT_ROOT = Path(r"F:\Universal Game Agent\third_party\Lumine2\client")


@unittest.skipUnless(CLIENT_ROOT.is_dir(), "native Lumine2 client checkout is unavailable")
class NativeRequestTests(unittest.TestCase):
    def _client(self, **kwargs):
        return NativeLumine2Client(CLIENT_ROOT, session_goal="沿当前路线前进。", **kwargs)

    def test_instant_request_matches_native_sash_contract_without_network(self):
        client = self._client()
        req = client.build_request(Image.new("RGB", (320, 180), (20, 70, 110)),
                                  request_id="offline-test")
        self.assertEqual(req.payload["model"], "Lumine2")
        self.assertEqual(req.payload["max_tokens"], 512)
        self.assertIs(req.payload["stream"], False)
        self.assertIs(req.payload["action_only"], True)
        self.assertNotIn("temperature", req.payload)
        self.assertEqual([m["role"] for m in req.payload["messages"]], ["system", "user"])
        self.assertIn("Instant", req.payload["messages"][0]["content"])
        self.assertIn("沿当前路线前进。", req.payload["messages"][0]["content"])
        content = req.payload["messages"][1]["content"]
        self.assertEqual([part["type"] for part in content], ["image_url"])
        url = content[0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        image_bytes = base64.b64decode(url.partition(",")[2])
        image = Image.open(BytesIO(image_bytes))
        self.assertEqual(image.size, (1280, 720))
        self.assertEqual(req.image_size, (1280, 720))
        self.assertEqual(json.loads(req.body), req.payload)
        self.assertEqual(req.headers["X-Evaluation-Request-Id"], "offline-test")
        self.assertEqual(req.headers["Content-Type"], "application/json")

    def test_stable_system_goal_and_optional_per_turn_instruction(self):
        client = self._client()
        image = Image.new("RGB", (1280, 720))
        a = client.build_request(image, current_instruction="向前方石阶走。", request_id="a")
        b = client.build_request(image, current_instruction="继续沿石阶前进。", request_id="b")
        self.assertEqual(a.system_prompt, b.system_prompt)
        self.assertEqual(a.payload["messages"][0], b.payload["messages"][0])
        self.assertEqual(a.payload["messages"][1]["content"][0], {
            "type": "text", "text": "向前方石阶走。"})
        self.assertEqual(a.payload["messages"][1]["content"][1]["type"], "image_url")
        self.assertEqual(b.payload["messages"][1]["content"][0]["text"], "继续沿石阶前进。")

    def test_reasoning_request_uses_native_context_fields(self):
        client = self._client(mode="reasoning", reasoning_history_rounds=3)
        req = client.build_request(Image.new("RGB", (640, 360)), observation_index=12,
                                  request_id="reasoning-test")
        self.assertTrue(req.payload["include_reasoning_context"])
        self.assertNotIn("action_only", req.payload)
        self.assertNotIn("<history_rounds>", req.system_prompt)
        self.assertIn("最多 3 轮", req.system_prompt)
        self.assertEqual(req.payload["messages"][-1]["observation_index"], 12)
        action_text = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"
        reply = client.decode_response({"choices": [{"message": {
            "role": "assistant", "content": action_text}}],
            "reasoning_context": {"history": [{"observation_index": 10}]}})
        self.assertEqual(reply.reasoning_context["history"][0]["observation_index"], 10)

    def test_native_parser_and_uga_chunk_adapter_retain_wire_action(self):
        client = self._client()
        text = ("<|thought_start|>沿路前进<|thought_end|>"
                "<|action_start|>30 -10 1<|action_sep|>W<|action_sep|>W<|action_end|>")
        result = client.decode_response({"choices": [{"message": {
            "role": "assistant", "content": text}}]})
        self.assertEqual(result.thought, "沿路前进")
        self.assertEqual(result.chunk.mouse, (30, -10, 1))
        self.assertEqual(result.uga_step["op"], "chunk")
        self.assertEqual(result.uga_step["action"].count(";"), 6)
        self.assertEqual(len(result.native_actions), 6)
        self.assertEqual(sum(a[0][0] for a in result.native_actions), 30)
        self.assertEqual(sum(a[0][1] for a in result.native_actions), -10)
        self.assertEqual(sum(a[0][2] for a in result.native_actions), 1)
        self.assertEqual([a[1] for a in result.native_actions], [["w"], ["w"], [], [], [], []])

    def test_number_row_and_function_key_names_are_preserved(self):
        result = self._client().decode_response(
            "<|action_start|>0 0 0<|action_sep|>One<|action_sep|>F1<|action_end|>")
        self.assertEqual(result.native_actions[0][1], ["1"])
        self.assertEqual(result.native_actions[1][1], ["f1"])
        self.assertEqual(result.chunk.steps[:2], (("one",), ("One",)))

    def test_encoder_matches_the_native_preprocess_function_byte_for_byte(self):
        # Only extract the pure process_frame function. The worktree's UGA
        # inference patch is outside this function, as verified against HEAD.
        import cv2
        import numpy as np
        source_path = CLIENT_ROOT / "lumine2_client" / "model" / "inference.py"
        source = ast.parse(source_path.read_text(encoding="utf-8"))
        function = next(n for n in source.body
                        if isinstance(n, ast.FunctionDef) and n.name == "process_frame")
        pure_module = ast.Module(body=[function], type_ignores=[])
        scope = {"cv2": cv2, "np": np, "base64": base64}
        exec(compile(pure_module, str(source_path), "exec"), scope)
        # A multicolor, non-16:9 frame checks resize interpolation and RGB/BGR.
        array = np.zeros((257, 503, 3), dtype=np.uint8)
        array[:, :250] = (240, 40, 90)
        array[:, 250:] = (10, 210, 80)
        frame = Image.fromarray(array, "RGB")
        url, _ = encode_native_frame(frame)
        upstream_encoded = scope["process_frame"](cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
        self.assertEqual(url.partition(",")[2], upstream_encoded)

    def test_current_request_is_consumable_by_the_sash_content_parser(self):
        # Read only the two pure SASH wire helpers; never import its model,
        # configuration, CUDA executor, FastAPI app, or process state.
        source_path = CLIENT_ROOT.parent / "server" / "sash" / "server.py"
        source = ast.parse(source_path.read_text(encoding="utf-8"))
        functions = [node for node in source.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"_decode_image", "_parse_user_content"}]
        scope = {"base64": base64}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source_path), "exec"), scope)
        req = self._client().build_request(Image.new("RGB", (320, 180), (200, 30, 20)),
                                          current_instruction="走向前方石门。")
        text, (jpeg, is_jpeg) = scope["_parse_user_content"](
            req.payload["messages"][-1]["content"])
        self.assertEqual(text, "走向前方石门。")
        self.assertTrue(is_jpeg)
        with Image.open(BytesIO(jpeg)) as frame:
            self.assertEqual(frame.size, (1280, 720))

    def test_pillow_encoding_is_an_explicit_compatible_option(self):
        request = self._client(image_backend="pillow").build_request(
            Image.new("RGB", (192, 108), (180, 20, 40)))
        raw = request.payload["messages"][-1]["content"][0]["image_url"]["url"]
        with Image.open(BytesIO(base64.b64decode(raw.partition(",")[2]))) as frame:
            self.assertEqual(frame.size, (1280, 720))

    def test_incomplete_or_unexecutable_action_is_not_converted_to_input(self):
        client = self._client()
        good = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"
        for value in (
            {"choices": [{"finish_reason": "length", "message": {"content": good}}]},
            {"choices": [{"message": {"content": good, "tool_calls": [{"id": "x"}]}}]},
            "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>",
            "<|action_start|>901 0 0<|action_sep|>W<|action_end|>",
        ):
            with self.subTest(value=value), self.assertRaises(NativeLumine2Error):
                client.decode_response(value)

    def test_invalid_prompt_and_bad_request_fields_fail_offline(self):
        with self.assertRaises(NativeLumine2Error):
            NativeLumine2Client(CLIENT_ROOT, session_goal="x", mode="unknown")
        with self.assertRaises(NativeLumine2Error):
            self._client(mode="reasoning")
        client = self._client()
        image = Image.new("RGB", (64, 64))
        with self.assertRaises(NativeLumine2Error):
            client.build_request(image, observation_index=True)
        with self.assertRaises(NativeLumine2Error):
            client.build_request(image, current_instruction="  ")
        with self.assertRaises(NativeLumine2Error):
            client.decode_response(b"not json")


if __name__ == "__main__":
    unittest.main()
