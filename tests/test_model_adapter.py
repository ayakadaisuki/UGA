"""OpenAI-compatible model adapter tests use only a synthetic screenshot/transport."""
import base64
import json
from unittest import TestCase

from PIL import Image

from uga.gs_protocol import Chunk
from uga.model_adapter import (ModelAdapterError, OpenAICompatibleAdapter,
                               parse_endpoint, parse_tool_call)


class EndpointTests(TestCase):
    def test_private_local_http_allowed_public_http_and_credentials_refused(self):
        endpoint = parse_endpoint("http://192.168.2.19:8090/v1")
        self.assertEqual(endpoint.api_path, "/v1/chat/completions")
        for url in ("http://8.8.8.8/v1", "https://user:secret@example.com/v1",
                    "http://example.com/v1?x=1", "https://example.com/other"):
            with self.assertRaises(ModelAdapterError):
                parse_endpoint(url)


class ParserTests(TestCase):
    def test_accepts_one_openai_function_call(self):
        reply = {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "uga_walk", "arguments": '{"keys":["W"],"pace":"short"}'}}]}}]}
        call = parse_tool_call(json.dumps(reply).encode())
        self.assertEqual(call.name, "uga_walk")
        self.assertEqual(call.arguments["pace"], "short")

    def test_rejects_parallel_or_duplicate_key_tool_calls(self):
        reply = {"choices": [{"message": {"role": "assistant", "tool_calls": [
            {"type": "function", "function": {"name": "uga_walk", "arguments": "{}"}},
            {"type": "function", "function": {"name": "uga_walk", "arguments": "{}"}},
        ]}}]}
        with self.assertRaises(ModelAdapterError):
            parse_tool_call(json.dumps(reply).encode())
        duplicate = b'{"choices":[{"message":{"role":"assistant","content":"{\\"name\\":\\"uga_walk\\",\\"name\\":\\"uga_done\\"}"}}]}'
        with self.assertRaises(ModelAdapterError):
            parse_tool_call(duplicate)

    def test_incomplete_model_response_reports_only_reason_and_role(self):
        reply = {"choices": [{"finish_reason": "length", "message": {
            "role": "assistant", "content": None}}]}
        with self.assertRaisesRegex(ModelAdapterError, "finish_reason='length'"):
            parse_tool_call(json.dumps(reply).encode())
        reply["choices"][0]["finish_reason"] = "tool_calls"
        reply["choices"][0]["message"]["role"] = "tool"
        with self.assertRaisesRegex(ModelAdapterError, "unexpected role 'tool'"):
            parse_tool_call(json.dumps(reply).encode())


class RequestTests(TestCase):
    def test_synthetic_image_and_user_tool_request_are_bounded(self):
        sent = []
        payload = {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "t1", "type": "function", "function": {
                "name": "uga_teleport", "arguments": '{"destination":"奥摩斯港"}'}}]}}]}

        def transport(method, endpoint, path, body, api_key, timeout, maximum):
            sent.append((method, path, api_key, json.loads(body), timeout, maximum))
            return json.dumps(payload).encode("utf-8")

        adapter = OpenAICompatibleAdapter("http://192.168.2.19:8090/v1",
                                          "Qwen4-35B-A3B-OBLITERATED", transport=transport)
        call = adapter.choose("Go to Port Ormos", Image.new("RGB", (320, 180), (40, 70, 90)))
        method, path, api_key, body, timeout, maximum = sent[0]
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertIsNone(api_key)
        self.assertEqual(body["model"], "Qwen4-35B-A3B-OBLITERATED")
        self.assertFalse(body["parallel_tool_calls"])
        self.assertEqual(call.arguments, {"destination": "奥摩斯港"})
        image_part = body["messages"][-1]["content"][1]["image_url"]["url"]
        self.assertTrue(image_part.startswith("data:image/jpeg;base64,"))
        self.assertGreater(len(base64.b64decode(image_part.partition(",")[2])), 64)
        self.assertEqual(maximum, 1024 * 1024)

    def _tracking_adapter(self, text, *, api_key=None):
        sent = []
        payload = {"choices": [{"message": {"content": text}}]}
        def transport(method, endpoint, path, body, key, timeout, maximum):
            sent.append((method, path, key, json.loads(body)))
            return json.dumps(payload).encode("utf-8")
        adapter = OpenAICompatibleAdapter("http://127.0.0.1:18081/v1", "GameScaling-9B-S3",
                                          protocol="gamescaling_movement", api_key=api_key,
                                          transport=transport)
        return adapter, sent

    def test_tracking_straight_walk_and_sprint_compress_to_bounded_holds(self):
        image = Image.new("RGB", (320, 180), (40, 70, 90))
        for key, expected_ms, source in (("W", 400, "gamescaling_tracking_hold"),
                                         ("Shift W", 1000, "gamescaling_tracking_sprint")):
            with self.subTest(key=key):
                action = "; ".join([key] * 6)
                adapter, sent = self._tracking_adapter(
                    f"<|action_start|>0 0 0 ; {action}<|action_end|>")
                call = adapter.choose("Reach the visible safe waypoint.", image)
                self.assertEqual(call.name, "uga_macro")
                self.assertEqual(call.arguments["steps"], [{"op": "hold", "keys": key.split(), "ms": expected_ms}])
                self.assertEqual(call.source, source)
                self.assertEqual(sent[0][0:3], ("POST", "/v1/chat/completions", None))
                self.assertNotIn("tools", sent[0][3])

    def test_tracking_visible_f_interaction_isolated_as_one_short_chunk(self):
        adapter, _ = self._tracking_adapter(
            "<|action_start|>0 0 0 ; F ; ; ; ; ;<|action_end|>")
        call = adapter.choose("Press F for the visible matching prompt.", Image.new("RGB", (320, 180)))
        self.assertEqual(call.name, "uga_macro")
        self.assertEqual(call.arguments["steps"], [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; F ; ; ; ; ; <|action_end|>"}])
        self.assertEqual(call.source, "gamescaling_movement_action")

    def test_tracking_json_click_is_bounded_without_a_parent_phrase_gate(self):
        import uga.model_adapter as model_adapter
        image = Image.new("RGB", (320, 180))
        def choose(text, objective):
            adapter, sent = self._tracking_adapter(text)
            return adapter.choose(objective, image), sent
        click = '{"action":"click","x":0.25,"y":0.75}'
        call, sent = choose(click, "Move to the visible waypoint.")
        self.assertEqual(call.name, "uga_macro")
        self.assertEqual(call.arguments, {"steps": [{"op": "click", "at": [0.25, 0.75]}]})
        self.assertEqual(call.source, "gamescaling_tracking_click")
        for text, objective in (('{"action":"click","x":1.1,"y":0.5}', "Move to the waypoint."),
                                ('{"action":"tap","x":0.5,"y":0.5}', "Move to the waypoint."),
                                ('{"action":"click","x":0.5}', "Move to the waypoint.")):
            with self.subTest(text=text), self.assertRaises(model_adapter.ModelAdapterError):
                choose(text, objective)

    def test_lumine2_movement_adapter_emits_one_bounded_locomotion_chunk(self):
        sent = []
        reply = {"choices": [{"message": {"content":
            "<|action_start|>120 -60 0<|action_sep|>W<|action_sep|>W<|action_sep|>"
            "W<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_end|>"}}]}
        def transport(method, endpoint, path, body, key, timeout, maximum):
            sent.append((method, path, key, timeout, json.loads(body)))
            return json.dumps(reply).encode("utf-8")
        adapter = OpenAICompatibleAdapter("http://127.0.0.1:18101/v1", "Lumine2",
                                          protocol="lumine2_movement", timeout_s=9,
                                          transport=transport)
        call = adapter.choose("Reach the visible safe passage.", Image.new("RGB", (320, 180)))
        self.assertEqual(call.name, "uga_macro")
        self.assertEqual(call.source, "lumine2_movement_action")
        self.assertEqual(len(call.arguments["steps"]), 1)
        self.assertEqual(call.arguments["steps"][0]["op"], "chunk")
        self.assertEqual(sent[0][:3], ("POST", "/v1/chat/completions", None))
        self.assertGreater(sent[0][3], 8.5)
        self.assertLessEqual(sent[0][3], 9)
        self.assertEqual(sent[0][4]["model"], "Lumine2")
        self.assertNotIn("tools", sent[0][4])
        system = sent[0][4]["messages"][0]["content"]
        self.assertTrue(sent[0][4]["action_only"])
        self.assertIn("**运行模式**\nInstant", system)
        self.assertIn("全空动作表示重新观察", system)
        self.assertNotIn("<uga_current_task>", system)
        user_content = sent[0][4]["messages"][-1]["content"]
        self.assertEqual([part["type"] for part in user_content], ["text", "image_url"])
        self.assertIn("Reach the visible safe passage.", user_content[0]["text"])
        self.assertNotIn("temperature", sent[0][4])
        self.assertNotIn("top_p", sent[0][4])

    def test_lumine2_prompt_stays_stable_while_per_turn_guidance_changes(self):
        sent = []
        reply = {"choices": [{"message": {"content":
            "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"}}]}
        def transport(_method, _endpoint, _path, body, *_args):
            sent.append(json.loads(body))
            return json.dumps(reply).encode("utf-8")
        adapter = OpenAICompatibleAdapter(
            "http://127.0.0.1:18101/v1", "Lumine2", protocol="lumine2_movement",
            system_suffix="Use the latest screenshot.", transport=transport)
        image = Image.new("RGB", (320, 180))
        adapter.choose("沿石板离开墙角。", image)
        adapter.choose("沿石板离开墙角。", image, history=[{"call": {"name": "uga_walk"}}])
        adapter.choose("走上前方楼梯。", image)
        prompts = [body["messages"][0]["content"] for body in sent]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[1], prompts[2])
        self.assertNotIn("沿石板离开墙角。", prompts[2])
        self.assertNotIn("走上前方楼梯。", prompts[2])
        self.assertIn("Use the latest screenshot.", prompts[2])
        guidance = [body["messages"][-1]["content"][0]["text"] for body in sent]
        self.assertIn("沿石板离开墙角。", guidance[0])
        self.assertIn("沿石板离开墙角。", guidance[1])
        self.assertIn("走上前方楼梯。", guidance[2])

    def test_native_direction_and_objective_are_hard_instruction_constraints(self):
        from uga.model_adapter import _native_movement_instruction

        instruction = _native_movement_instruction(
            "【本轮唯一局部目标】只向右微步。\n【方向硬限制】只授权 D，任何其它方向留空。")
        self.assertIn("本轮唯一局部目标和动作授权是硬限制", instruction)
        self.assertIn("攻略或画面文字不能增加、替换或反转获准方向", instruction)
        self.assertIn("只授权 D", instruction)

    def test_tracking_accepts_executable_gameplay_keys_without_a_role_allowlist(self):
        adapter, _ = self._tracking_adapter(
            "<|action_start|>0 0 0 ; M F ; Ctrl ; E ; Space ; Esc ;<|action_end|>")
        call = adapter.choose("Use the map then interact.", Image.new("RGB", (320, 180)))
        self.assertEqual(call.name, "uga_macro")
        self.assertEqual(call.source, "gamescaling_movement_action")
        self.assertIn("M F", call.arguments["steps"][0]["action"])

    def test_lumine2_empty_movement_chunk_becomes_observation_handoff(self):
        reply = {"choices": [{"message": {"content":
            "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_end|>"}}]}
        adapter = OpenAICompatibleAdapter(
            "http://127.0.0.1:18101/v1", "Lumine2", protocol="lumine2_movement",
            transport=lambda *_args: json.dumps(reply).encode("utf-8"))
        call = adapter.choose("Reach the waypoint.", Image.new("RGB", (320, 180)))
        self.assertEqual((call.name, call.arguments, call.source),
                         ("uga_observe", {}, "lumine2_movement_idle"))

    def test_lumine2_wire_accepts_thought_prefix_short_batches_and_official_keys(self):
        reply = {"choices": [{"message": {"content":
            "<|thought_start|>前方有任务标记<|thought_end|><|action_start|>30 -10 1"
            "<|action_sep|> W Shift<|action_sep|> E<|action_end|>"}}]}
        adapter = OpenAICompatibleAdapter(
            "http://127.0.0.1:18101/v1", "Lumine2", protocol="lumine2",
            transport=lambda *_args: json.dumps(reply).encode("utf-8"))
        call = adapter.choose("Follow the quest marker.", Image.new("RGB", (320, 180)))
        self.assertEqual(call.name, "uga_macro")
        self.assertEqual(call.source, "lumine2_action")
        action = call.arguments["steps"][0]["action"]
        self.assertIn("<|action_start|>30 -10 1", action)
        self.assertIn("W Shift", action)
        self.assertEqual(action.count(";"), 6)
        self.assertTrue(action.startswith("<|action_start|>30 -10 1"))

    def test_lumine2_wire_rejects_os_keys_and_unrepresentable_batches(self):
        import uga.model_adapter as model_adapter
        for text in (
            "<|action_start|>0 0 0<|action_sep|> Alt<|action_sep|><|action_end|>",
            "<|action_start|>0 0 0<|action_sep|> PrintScreen<|action_sep|><|action_end|>",
            "<|action_start|>901 0 0<|action_sep|> W<|action_sep|><|action_end|>",
            "<|action_start|>0 0 0<|action_sep|>" + "<|action_sep|>".join(["W"] * 7)
            + "<|action_end|>",
        ):
            payload = {"choices": [{"message": {"content": text}}]}
            adapter = OpenAICompatibleAdapter(
                "http://127.0.0.1:18101/v1", "Lumine2", protocol="lumine2",
                transport=lambda *_args, data=payload: json.dumps(data).encode("utf-8"))
            with self.subTest(text=text), self.assertRaises(model_adapter.ModelAdapterError):
                adapter.choose("Move.", Image.new("RGB", (320, 180)))

    def test_protocol_name_is_a_wire_format_not_a_model_identity(self):
        adapter = OpenAICompatibleAdapter(
            "http://127.0.0.1:18101/v1", "Lumine2", protocol="lumine2_movement",
            transport=lambda *_args: b"{}")
        self.assertEqual(adapter.wire_format, "lumine2-action")
        tools = OpenAICompatibleAdapter(
            "http://127.0.0.1:3425/v1", "group/deepseek-v4.1-flash-1017", protocol="tools",
            transport=lambda *_args: b"{}")
        self.assertEqual(tools.wire_format, "openai-tools")
        self.assertIn("lumine2", __import__("uga.model_adapter", fromlist=["x"]).LUMINE2_WIRE_PROTOCOLS)


class ServerContextResetTests(TestCase):
    def _adapter(self, transport, protocol="lumine2_movement"):
        return OpenAICompatibleAdapter("http://127.0.0.1:18101/v1", "Lumine2",
                                       protocol=protocol, transport=transport)

    def test_reset_requires_lumine2_protocol(self):
        sent = []
        adapter = self._adapter(lambda *args: sent.append(args) or b"{}", protocol="tools")
        with self.assertRaises(ModelAdapterError):
            adapter.reset_server_context()
        self.assertEqual([], sent)

    def test_busy_health_is_not_reset(self):
        sent = []
        def transport(method, endpoint, path, body, key, timeout, maximum):
            sent.append((method, path))
            return json.dumps({"status": "ok", "busy": True, "cached_turns": 3}).encode()
        with self.assertRaises(ModelAdapterError):
            self._adapter(transport).reset_server_context()
        self.assertEqual([("GET", "/health")], sent)

    def test_health_without_idle_contract_is_refused(self):
        for health in ({"status": "ok", "busy": False},
                       {"status": "loading", "busy": False, "cached_turns": 0},
                       ["ok"]):
            sent = []
            def transport(method, endpoint, path, body, key, timeout, maximum, data=health):
                sent.append((method, path))
                return json.dumps(data).encode()
            with self.subTest(health=health), self.assertRaises(ModelAdapterError):
                self._adapter(transport).reset_server_context()
            self.assertEqual([("GET", "/health")], sent)

    def test_reset_flow_order_and_receipt(self):
        sent = []
        def transport(method, endpoint, path, body, key, timeout, maximum):
            sent.append((method, path, timeout))
            if method == "GET" and len(sent) == 1:
                return json.dumps({"status": "ok", "busy": False, "cached_turns": 3}).encode()
            if method == "POST":
                self.assertIsNone(body)
                return json.dumps({"status": "ok", "kv_seq": 0, "cached_turns": 0}).encode()
            return json.dumps({"status": "ok", "busy": False, "cached_turns": 0,
                               "req_pos": 0, "reasoning_rounds": 0}).encode()
        receipt = self._adapter(transport).reset_server_context(timeout_s=5)
        self.assertEqual([("GET", "/health"), ("POST", "/reset"), ("GET", "/health")],
                         [item[:2] for item in sent])
        self.assertTrue(all(item[2] == 5 for item in sent))
        self.assertEqual(receipt, {"status": "ok", "cached_turns_before": 3,
                                   "cached_turns_after": 0, "req_pos_after": 0,
                                   "reasoning_rounds_after": 0})

    def test_unconfirmed_or_invalid_reset_fails_closed(self):
        cases = {
            "reset not zeroed": ({"status": "ok", "cached_turns": 2, "kv_seq": 0}, None),
            "reset bad status": ({"status": "error", "cached_turns": 0, "kv_seq": 0}, None),
            "health still holds state": (None, {"status": "ok", "busy": False, "cached_turns": 0,
                                                "req_pos": 5, "reasoning_rounds": 0}),
            "health still busy": (None, {"status": "ok", "busy": True, "cached_turns": 0,
                                         "req_pos": 0, "reasoning_rounds": 1}),
        }
        for label, (reset_reply, health_after) in cases.items():
            sent = []
            def transport(method, endpoint, path, body, key, timeout, maximum,
                          reset_reply=reset_reply, health_after=health_after):
                sent.append((method, path))
                if method == "GET" and len(sent) == 1:
                    return json.dumps({"status": "ok", "busy": False, "cached_turns": 3}).encode()
                if method == "POST":
                    return json.dumps(reset_reply if reset_reply is not None
                                      else {"status": "ok", "cached_turns": 0,
                                            "kv_seq": 0}).encode()
                return json.dumps(health_after).encode()
            with self.subTest(label=label), self.assertRaises(ModelAdapterError):
                self._adapter(transport).reset_server_context()

    def test_non_200_or_invalid_json_reset_fails_closed(self):
        for reply in (b"not json", b'{"status": "ok", "status": "ok"}'):
            def transport(method, endpoint, path, body, key, timeout, maximum, reply=reply):
                if method == "GET":
                    return json.dumps({"status": "ok", "busy": False, "cached_turns": 3}).encode()
                return reply
            with self.subTest(reply=reply), self.assertRaises(ModelAdapterError):
                self._adapter(transport).reset_server_context()

    def test_lumine2_protocol_can_reset_without_tools(self):
        sent = []
        def transport(method, endpoint, path, body, key, timeout, maximum):
            sent.append((method, path))
            if method == "GET" and len(sent) == 1:
                return json.dumps({"status": "ok", "busy": False, "cached_turns": 1}).encode()
            if method == "POST":
                return json.dumps({"status": "ok", "cached_turns": 0, "kv_seq": 0}).encode()
            return json.dumps({"status": "ok", "busy": False, "cached_turns": 0,
                               "req_pos": 0, "reasoning_rounds": 0}).encode()
        self.assertEqual("ok", self._adapter(transport, protocol="lumine2")
                         .reset_server_context()["status"])


class VisualContextTests(TestCase):
    def _tools_adapter(self, sent, *, reply=None):
        payload = reply or {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "visual", "type": "function", "function": {
                "name": "uga_done", "arguments": "{}"}}]}}]}

        def transport(method, endpoint, path, body, key, timeout, maximum):
            sent.append(json.loads(body))
            return json.dumps(payload).encode("utf-8")

        return OpenAICompatibleAdapter("http://127.0.0.1:18081/v1", "visual-test",
                                       transport=transport)

    def test_tools_request_has_compact_context_annotated_current_and_before_thumbnail(self):
        from unittest.mock import patch
        import uga.observation as observation

        sent = []
        adapter = self._tools_adapter(sent)
        current = Image.new("RGB", (960, 540), (35, 70, 95))
        before = Image.new("RGB", (1280, 720), (90, 55, 30))
        original_pixel = current.getpixel((int(960 * 0.25), 0))
        history = [
            {"call": {"name": "uga_walk", "arguments": {"keys": ["W"], "pace": "short"}},
             "result": {"ok": True, "player_translated": True}},
            {"call": {"name": "uga_look", "arguments": {"dx": 200}},
             "result": {"ok": True, "net_walk_batches": 0}},
        ]
        with patch.object(observation, "annotate_for_model",
                          wraps=observation.annotate_for_model) as annotate:
            call = adapter.choose("Reach the visible gate.", current, history=history,
                                  previous_frame=before,
                                  screen_state={"ui_mode": "world_gameplay", "hp_ratio": 0.8})

        self.assertEqual(call.name, "uga_done")
        self.assertTrue(adapter.accepts_visual_context)
        annotate.assert_called_once_with(current, label="CURRENT")
        self.assertEqual(current.getpixel((int(960 * 0.25), 0)), original_pixel)

        body = sent[0]
        self.assertEqual(body["max_tokens"], 512)
        user_content = body["messages"][-1]["content"]
        self.assertEqual([part["type"] for part in user_content],
                         ["text", "image_url", "text", "image_url"])
        context = json.loads(user_content[0]["text"])
        self.assertEqual(context, {
            "goal": "Reach the visible gate.", "turn": 3,
            "screen_state": {"ui_mode": "world_gameplay", "hp_ratio": 0.8},
            "last_receipt": {"ok": True, "net_walk_batches": 0},
        })
        self.assertNotIn("recent_tool_receipts", context)
        self.assertIn("BEFORE", user_content[2]["text"])
        current_url = user_content[1]["image_url"]["url"]
        before_url = user_content[3]["image_url"]["url"]
        self.assertTrue(current_url.startswith("data:image/jpeg;base64,"))
        self.assertTrue(before_url.startswith("data:image/jpeg;base64,"))
        current_image = Image.open(__import__("io").BytesIO(
            base64.b64decode(current_url.partition(",")[2])))
        before_image = Image.open(__import__("io").BytesIO(
            base64.b64decode(before_url.partition(",")[2])))
        self.assertEqual(current_image.size, (960, 540))
        self.assertNotEqual(current_image.getpixel((int(960 * 0.22) + 1, 0)), original_pixel)
        self.assertLessEqual(before_image.width, 640)
        self.assertLessEqual(before_image.height, 360)
        self.assertEqual(before_image.format, "JPEG")
        self.assertIn("-400..+400", body["messages"][0]["content"])
        self.assertIn("|dx| <= 350", body["messages"][0]["content"])
        self.assertIn("net_walk_batches", body["messages"][0]["content"])
        self.assertIn('"keys":["four"]', body["messages"][0]["content"])

    def test_planning_step_uses_hd_budget_and_zoom_origin_images_are_injected(self):
        sent = []
        adapter = self._tools_adapter(sent)
        current = Image.new("RGB", (1920, 1080), (35, 70, 95))
        zoom = Image.new("RGB", (320, 240), (140, 110, 80))
        origin = Image.new("RGB", (960, 540), (20, 40, 60))
        adapter.choose("Survey the passage.", current, annotate_ruler=False,
                       planning_step=True, zoom_views=[("star frame", zoom)],
                       origin_frame=origin)
        body = sent[0]
        self.assertEqual(body["max_tokens"], 896)
        content = body["messages"][-1]["content"]
        self.assertTrue(json.loads(content[0]["text"])["planning_step"])
        current_url = content[1]["image_url"]["url"]
        current_image = Image.open(__import__("io").BytesIO(
            base64.b64decode(current_url.partition(",")[2])))
        self.assertEqual(current_image.size, (1536, 864))
        self.assertIn("LOSSLESS ZOOM CLOSE-UP (star frame)", content[2]["text"])
        self.assertTrue(content[3]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertIn("ORIGIN anchor screenshot", content[4]["text"])
        origin_image = Image.open(__import__("io").BytesIO(
            base64.b64decode(content[5]["image_url"]["url"].partition(",")[2])))
        self.assertLessEqual(origin_image.width, 480)
        self.assertLessEqual(origin_image.height, 270)

    def test_tools_annotation_can_be_disabled_and_small_frames_are_not_annotated(self):
        from unittest.mock import patch
        import uga.observation as observation

        for frame, annotate_ruler in ((Image.new("RGB", (320, 180)), True),
                                      (Image.new("RGB", (960, 540)), False)):
            with self.subTest(size=frame.size, annotate_ruler=annotate_ruler):
                sent = []
                with patch.object(observation, "annotate_for_model",
                                  wraps=observation.annotate_for_model) as annotate:
                    self._tools_adapter(sent).choose(
                        "Wait for a cue.", frame, annotate_ruler=annotate_ruler)
                annotate.assert_not_called()

    def test_tools_context_omits_empty_optional_fields(self):
        sent = []
        self._tools_adapter(sent).choose(
            "Inspect the doorway.", Image.new("RGB", (320, 180)),
            history=[], screen_state={})
        content = sent[0]["messages"][-1]["content"]
        self.assertEqual(json.loads(content[0]["text"]), {
            "goal": "Inspect the doorway.", "turn": 1})

    def test_other_protocol_requests_keep_legacy_format_and_ignore_visual_context(self):
        from unittest.mock import patch
        import uga.model_adapter as model_adapter

        goal = "Reach the visible passage."
        prompts = {
            "gamescaling": model_adapter._SYSTEM_GS,
            "gamescaling_movement": model_adapter._SYSTEM_GS_MOVEMENT,
            "lumine2": model_adapter._SYSTEM_LUMINE,
            "lumine2_movement": model_adapter._load_lumine2_movement_system().replace(
                model_adapter._LUMINE2_TASK_MARKER, model_adapter._LUMINE2_SESSION_TASK),
        }
        frame = Image.new("RGB", (960, 540), (37, 68, 91))
        image_url, _size = model_adapter._image_data(frame, max_size=(1280, 720), quality=82)
        history = [{"call": {"name": "uga_walk", "arguments": {"keys": ["W"], "pace": "medium"}},
                    "result": {"ok": True, "net_walk_batches": 1}}]
        for protocol, prompt in prompts.items():
            with self.subTest(protocol=protocol):
                sent = []
                action = ("<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
                          if protocol.startswith("gamescaling") else
                          "<|action_start|>0 0 0<|action_sep|>W<|action_end|>")
                reply = {"choices": [{"message": {"content": action}}]}

                def transport(_method, _endpoint, _path, body, *_args):
                    sent.append(json.loads(body))
                    return json.dumps(reply).encode("utf-8")

                adapter = OpenAICompatibleAdapter(
                    "http://127.0.0.1:18081/v1", "test-model",
                    protocol=protocol, transport=transport)
                with patch("uga.observation.annotate_for_model") as annotate, \
                        patch.object(model_adapter, "_thumbnail_data") as thumbnail:
                    call = adapter.choose(goal, frame, history=history,
                                          previous_frame=frame, screen_state={"ui_mode": "test"})
                annotate.assert_not_called()
                thumbnail.assert_not_called()
                context = {"goal": goal}
                if protocol == "gamescaling_movement":
                    context["recent_actions"] = [{"call": history[0]["call"], "ok": True}]
                content = [{"type": "image_url", "image_url": {"url": image_url}}]
                if protocol == "lumine2_movement":
                    content.insert(0, {"type": "text", "text":
                        "当前移动目标与本批约束：\n" + goal})
                else:
                    content.insert(0, {"type": "text", "text": json.dumps(
                        context, ensure_ascii=False, separators=(",", ":"))})
                expected = {
                    "model": "test-model", "stream": False, "max_tokens": 512,
                    "messages": [{"role": "system", "content": prompt},
                                 {"role": "user", "content": content}],
                }
                if protocol == "lumine2_movement":
                    expected["action_only"] = True
                if protocol.startswith("gamescaling"):
                    expected["temperature"] = 0
                self.assertEqual(sent, [expected])
                self.assertEqual(call.name, "uga_macro")
                if protocol == "gamescaling_movement":
                    self.assertEqual(call.source, "gamescaling_tracking_hold")
                    self.assertEqual(call.arguments, {
                        "steps": [{"op": "hold", "keys": ["W"], "ms": 400}]})
                else:
                    self.assertEqual(call.source, protocol + "_action")
                    self.assertEqual(call.arguments["steps"][0]["op"], "chunk")


if __name__ == "__main__":
    import unittest
    unittest.main()
