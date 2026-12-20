"""Unit tests for uga.qwen4_agent (compact JSON + async pipeline overlap)."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from uga.qwen4_agent import (
    AsyncPipeline, GameActuator, Qwen4Brain, _evaluate_hp_stop_gate,
    apply_teleport_guard, extract_json_object, query_kb_context,
    run_qwen4_loop, validate_action,
)


class Qwen4AgentTests(unittest.TestCase):
    def test_extract_compact_and_verbose_json(self):
        compact = '{"s":"world","d":18,"a":{"k":"walk","keys":["w"],"ms":1200,"sp":true}}'
        obj = extract_json_object(compact)
        self.assertEqual(obj["state"], "world")
        self.assertEqual(obj["distance_m"], 18)
        act = validate_action(obj["action"])
        self.assertEqual(act, {"kind": "walk", "mode": "long", "keys": ["w"], "duration_ms": 1000, "sprint": False})

        verbose = '```json\n{"quest_text":"测试","distance_m":71,"state":"world","action":{"kind":"look","dx":50,"dy":-20}}\n```'
        obj2 = extract_json_object(verbose)
        self.assertEqual(obj2["distance_m"], 71)
        self.assertEqual(validate_action(obj2["action"]), {"kind": "look", "dx": 50, "dy": -20})

    def test_validate_action_bounds_and_disallowed_keys(self):
        self.assertEqual(validate_action({"k": "look", "dx": 9999, "dy": -9999}),
                         {"kind": "look", "dx": 600, "dy": -400})
        self.assertEqual(validate_action({"k": "walk", "keys": ["W", "alt"], "ms": 5000})["keys"], ["w"])
        self.assertEqual(validate_action({"k": "jump_glide", "fwd": 260, "ms": 7000})["glide_ms"], 7000)
        self.assertEqual(validate_action({"k": "mouse_click", "btn": "left", "ms": 80})["button"], "left")
        self.assertEqual(validate_action({"k": "done", "sum": "任务完成"})["summary"], "任务完成")
        with self.assertRaises(ValueError):
            validate_action({"k": "key_tap", "key": "f8"})
        with self.assertRaises(ValueError):
            validate_action({"k": "key_tap", "key": "alt"})

    def test_kb_search_action_and_local_kb_retrieval(self):
        act = validate_action({"k": "kb_search", "q": "第二复制镜 滑翔"})
        self.assertEqual(act, {"kind": "kb_search", "query": "第二复制镜 滑翔"})
        ctx = query_kb_context("第二复制镜 滑翔", limit=2)
        self.assertIn("第二复制", ctx)

    def test_main_loop_scoped_search_is_read_only_and_survives_quest_refresh(self):
        import tempfile
        from pathlib import Path
        from contextlib import nullcontext
        image = Image.new("RGB", (64, 36))
        brain = Mock(route_controller=None)
        brain.config.public.return_value = {}
        search = validate_action({"k": "kb_search", "q": "滑翔", "scope": "mechanics"})
        brain.decide.side_effect = [({"action": search}, 1),
                                    ({"action": {"kind": "wait", "ms": 250}, "quest_text": "新目标"}, 1),
                                    ({"action": {"kind": "done"}}, 1)]
        actuator = Mock()
        actuator.execute.return_value = {"ok": True}
        with tempfile.TemporaryDirectory() as tmp, \
             patch("uga.qwen4_agent.ProviderConfig.from_settings"), \
             patch("uga.qwen4_agent.Qwen4Brain", return_value=brain), \
             patch("uga.qwen4_agent.GameActuator", return_value=actuator), \
             patch("uga.qwen4_agent.ControllerLease", return_value=nullcontext()), \
             patch("uga.qwen4_agent.read_quest_tracker", return_value={"visible": False}) as ocr, \
             patch("uga.qwen4_agent.capture_window", return_value=image), \
             patch("uga.qwen4_agent.inspect_hud", return_value={"ui_mode": "world_gameplay"}):
            rep = run_qwen4_loop(object(), "路线", max_steps=3, settle_s=0, async_overlap=False, output_dir=Path(tmp))
        actuator.execute.assert_called_once()
        self.assertEqual(actuator.execute.call_args.args[0]["kind"], "wait")
        ocr.assert_called_once()
        self.assertTrue(rep["steps"][0]["exec_result"]["hit_ids"])
        for call in brain.decide.call_args_list[1:]:
            self.assertIn("主动查库结果", call.kwargs["kb_context"])
        self.assertIn("新目标", brain.decide.call_args.kwargs["kb_context"])
        self.assertEqual(rep["kb_metrics"]["manual_kb_calls"], 1)
        self.assertEqual(rep["kb_metrics"]["active_kb_ttl"], 4)

    def test_async_pipeline_overlaps_execution_and_inference(self):
        shared_hud = {"hp_bar_present": True}

        def fake_decide(image, *, objective, history, kb_context="", hud=None):
            self.assertIs(hud, shared_hud)
            time.sleep(0.15)
            return {"state": "world", "action": {"kind": "walk", "keys": ["w"], "duration_ms": 500, "sprint": False}}, 150.0

        pipe = AsyncPipeline(fake_decide)
        try:
            pipe.submit("fake-img", objective="test", history=[], kb_context="kb-test", hud=shared_hud)
            self.assertTrue(pipe.has_pending())
            # Simulate concurrent action execution overlapping with inference
            time.sleep(0.12)
            t0 = time.monotonic()
            dec, lat, started, img = pipe.consume()
            wait_ms = (time.monotonic() - t0) * 1000
            self.assertFalse(pipe.has_pending())
            self.assertEqual(img, "fake-img")
            self.assertEqual(dec["action"]["kind"], "walk")
            self.assertGreaterEqual(lat, 140.0)
            # Effective wait after overlap should be far below full 150ms inference
            self.assertLess(wait_ms, 80.0)
        finally:
            pipe.close()

    def test_teleport_guard_cooldown_and_failure_circuit_breaker(self):
        from uga.qwen4_agent import apply_teleport_guard

        tp = {"kind": "teleport_waypoint", "target": "nearest_quest"}
        # 1. Post-failure on map forces Esc to exit map instead of death-looping
        act, note = apply_teleport_guard(
            tp, step=23, last_tp_ok_step=19, last_tp_fail_step=22, programmatic_state="map"
        )
        self.assertEqual(act["kind"], "key_tap")
        self.assertEqual(act["key"], "esc")
        self.assertIsNotNone(note)

        # 2. Post-failure in world forces gentler look(dx=180) for 8-step cooldown
        act, note = apply_teleport_guard(
            tp, step=24, last_tp_ok_step=19, last_tp_fail_step=22, programmatic_state="on_ground"
        )
        self.assertEqual(act, {"kind": "look", "dx": 180, "dy": 0})
        self.assertIsNotNone(note)
        act_mid, note_mid = apply_teleport_guard(
            tp, step=28, last_tp_ok_step=19, last_tp_fail_step=22, programmatic_state="on_ground"
        )
        self.assertEqual(act_mid["kind"], "look")
        self.assertIsNotNone(note_mid)

        # 3. Post-success cooldown blocks immediate duplicate nearest_quest teleport in world
        act, note = apply_teleport_guard(
            tp, step=3, last_tp_ok_step=1, last_tp_fail_step=None, programmatic_state="on_ground"
        )
        self.assertEqual(act["kind"], "look")
        self.assertIsNotNone(note)

        # 4. After cooldown expires (step 8 > 1 + 5), teleport is allowed again
        act, note = apply_teleport_guard(
            tp, step=8, last_tp_ok_step=1, last_tp_fail_step=None, programmatic_state="on_ground"
        )
        self.assertEqual(act, tp)
        self.assertIsNone(note)

        # 5. teleport_statue_heal is NEVER blocked by cooldown
        heal = {"kind": "teleport_statue_heal"}
        act, note = apply_teleport_guard(
            heal, step=2, last_tp_ok_step=1, last_tp_fail_step=1, programmatic_state="on_ground"
        )
        self.assertEqual(act, heal)
        self.assertIsNone(note)

    def test_walk_fixed_step_modes_disallow_arbitrary_durations(self):
        from uga.qwen4_agent import WALK_STEP_MODES, format_action_brief, validate_action

        # Explicit fixed modes lock exact calibrated durations & ignore any model-supplied ms/sprint
        a_tap = validate_action({"k": "walk", "keys": ["w"], "mode": "tap", "ms": 2000, "sp": True})
        self.assertEqual(a_tap, {"kind": "walk", "mode": "tap", "keys": ["w"], "duration_ms": 60, "sprint": False})
        self.assertIn("tap(60ms≈0.15m)", format_action_brief(a_tap))

        a_short = validate_action({"k": "walk", "keys": ["w", "a"], "mode": "short", "ms": 999})
        self.assertEqual(a_short, {"kind": "walk", "mode": "short", "keys": ["w", "a"], "duration_ms": 300, "sprint": False})

        a_long = validate_action({"k": "walk", "keys": ["w"], "mode": "long", "ms": 2500, "sp": True})
        self.assertEqual(a_long, {"kind": "walk", "mode": "long", "keys": ["w"], "duration_ms": 1000, "sprint": False})

        # Chinese aliases also map cleanly
        self.assertEqual(validate_action({"k": "walk", "mode": "微调"})["duration_ms"], WALK_STEP_MODES["tap"])
        self.assertEqual(validate_action({"k": "walk", "mode": "小步"})["duration_ms"], WALK_STEP_MODES["short"])
        self.assertEqual(validate_action({"k": "walk", "mode": "大步"})["duration_ms"], WALK_STEP_MODES["long"])

        # Legacy ms-only inputs snap strictly to {60, 300, 1000} — never an arbitrary duration
        self.assertEqual(validate_action({"k": "walk", "ms": 80})["duration_ms"], 60)
        self.assertEqual(validate_action({"k": "walk", "ms": 450})["duration_ms"], 300)
        self.assertEqual(validate_action({"k": "walk", "ms": 2500})["duration_ms"], 1000)
        self.assertEqual(validate_action({"k": "walk"})["duration_ms"], 300)


    def test_video_route_lock_blocks_follow_and_glide(self):
        from uga.route_controller import VideoGuideRouteController

        route = VideoGuideRouteController(steps_path="F:/UGA/missing-route-steps.jsonl")
        route.set_stage("S1_UPPER_CORRIDOR")
        safety = {"walkable": True, "risk_level": "safe"}
        follow, why = route.enforce_decision(
            {"kind": "follow_quest"}, pstate={"state": "on_ground"}, ground_safety=safety
        )
        self.assertEqual(follow["kind"], "walk")
        self.assertTrue(why)
        glide, why = route.enforce_decision(
            {"kind": "jump_glide"}, pstate={"state": "on_ground"}, ground_safety=safety
        )
        self.assertEqual(glide["kind"], "look")
        self.assertTrue(why)

    def test_ground_hazard_and_model_unsafe_prevent_forward_walk(self):
        from uga.route_controller import VideoGuideRouteController

        route = VideoGuideRouteController(steps_path="F:/UGA/missing-route-steps.jsonl")
        route.set_stage("S1_UPPER_CORRIDOR")
        act, reason = route.enforce_decision(
            {"kind": "walk", "mode": "short"}, pstate={"state": "on_ground"},
            ground_safety={"risk_level": "danger", "walkable": False, "hazard": "model_unsafe"},
        )
        self.assertNotEqual(act.get("kind"), "walk")
        self.assertIn("安全拦截", reason)

        actuator = GameActuator.__new__(GameActuator)
        actuator.target = object()
        with patch("uga.teleport_tool.assess_path_safety", return_value={"risk_level": "danger", "walkable": False}) as safety, \
             patch("uga.qwen4_agent.capture_window", return_value=object()), \
             patch.object(actuator, "release_all"):
            result = actuator.execute({"kind": "walk", "mode": "short"})
        self.assertEqual(result["reason"], "ledge_ahead")
        safety.assert_called_once()

    def test_decide_enforces_route_and_model_safety(self):
        from uga.route_controller import VideoGuideRouteController

        cases = [
            ({"k": "follow_quest"}, True, "safe", "walk"),
            ({"k": "jump_glide"}, True, "safe", "look"),
            ({"k": "walk", "mode": "short"}, False, "safe", "look"),
            ({"k": "walk", "mode": "short"}, True, "danger", "look"),
            ({"k": "walk", "mode": "long"}, True, "caution", "walk"),
        ]
        for action, model_safe, risk, expected in cases:
            with self.subTest(action=action, model_safe=model_safe, risk=risk):
                brain = Qwen4Brain.__new__(Qwen4Brain)
                brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
                brain.max_tokens = 160
                brain.guide_tracker = None
                brain.route_controller = VideoGuideRouteController(steps_path="F:/UGA/missing-route-steps.jsonl")
                image = Image.new("RGB", (24, 24))
                ground = {"risk_level": risk, "walkable": risk != "danger"}
                reply = json.dumps({"a": action, "safe": model_safe})
                response = {"choices": [{"message": {"content": reply}}]}
                with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "on_ground"}), \
                     patch("uga.qwen4_agent.assess_path_safety", return_value=ground), \
                     patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
                    urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
                    decision, _ = brain.decide(image, objective="激活台座\n" + "详细路线" * 1000, hud={})
                self.assertEqual(decision["action"]["kind"], expected)
                self.assertEqual(decision["route_stage"], "S1_UPPER_CORRIDOR")
                self.assertIs(decision["ground_safety"], ground)
                self.assertIs(decision["safe"], model_safe)
                self.assertIn("route_override", decision)
                if expected == "walk":
                    self.assertEqual(decision["action"]["mode"], "short")
                payload = json.loads(urlopen.call_args.args[0].data)
                prompt = payload["messages"][1]["content"][-1]["text"]
                self.assertIn("【视频攻略路线锁】", prompt)
                self.assertNotIn("详细路线", prompt)

    def test_route_locked_anti_spin_prompt_respects_ground_safety(self):
        from uga.route_controller import VideoGuideRouteController

        for kinds in (("look", "turn", "align_quest"), ("align_quest",) * 3, ("look",) * 3):
            for risk in ("safe", "danger"):
                with self.subTest(kinds=kinds, risk=risk):
                    brain = Qwen4Brain.__new__(Qwen4Brain)
                    brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
                    brain.max_tokens = 160
                    brain.guide_tracker = None
                    brain.route_controller = VideoGuideRouteController(steps_path="F:/UGA/missing-route-steps.jsonl")
                    history = [{"action": {"kind": kind}} for kind in kinds]
                    response = {"choices": [{"message": {"content": '{"a":{"k":"walk","mode":"short"}}'}}]}
                    with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "on_ground"}), \
                         patch("uga.qwen4_agent.assess_path_safety", return_value={"risk_level": risk, "walkable": risk != "danger"}), \
                         patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
                        urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
                        decision, _ = brain.decide(Image.new("RGB", (24, 24)), objective="任务", history=history, hud={})
                    prompt = json.loads(urlopen.call_args.args[0].data)["messages"][1]["content"][-1]["text"]
                    self.assertIn("【禁止继续转圈】", prompt)
                    self.assertIn("开阔步道、石桥或石阶", prompt)
                    self.assertIn("walk(mode=short)", prompt)
                    self.assertIn("danger 或前方不可通行时严禁盲走", prompt)
                    if risk == "danger":
                        self.assertNotEqual(decision["action"]["kind"], "walk")

    def test_step_one_far_teleport_uses_current_decision_distance(self):
        from uga.route_controller import VideoGuideRouteController

        brain = Qwen4Brain.__new__(Qwen4Brain)
        brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
        brain.max_tokens = 160
        brain.guide_tracker = None
        brain.route_controller = VideoGuideRouteController(steps_path="F:/UGA/missing-route-steps.jsonl")
        response = {"choices": [{"message": {"content": '{"d":984,"a":{"k":"teleport_waypoint","target":"nearest_quest"}}'}}]}
        with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "on_ground"}), \
             patch("uga.qwen4_agent.assess_path_safety", return_value={"walkable": True, "risk_level": "safe"}), \
             patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            decision, _ = brain.decide(Image.new("RGB", (24, 24)), objective="任务", history=[], hud={})

        self.assertEqual(decision["action"], {"kind": "teleport_waypoint", "target": "nearest_quest"})
        self.assertEqual(brain.route_controller.distance_m, 984)
        self.assertNotIn("route_override", decision)
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertIn('距离>400m', payload["messages"][1]["content"][-1]["text"])

    def test_actuator_walk_risk_thresholds(self):
        actuator = GameActuator.__new__(GameActuator)
        actuator.target = object()
        for mode, risk, blocked in [
            ("long", "caution", False), ("long", "danger", True),
            ("short", "danger", True), ("short", "caution", False),
            ("long", "safe", False), ("tap", "danger", False),
        ]:
            with self.subTest(mode=mode, risk=risk), \
                 patch("uga.teleport_tool.assess_path_safety", return_value={"risk_level": risk}), \
                 patch("uga.qwen4_agent.capture_window"), \
                 patch.object(actuator, "release_all"), \
                 patch.object(actuator, "_key_down") as key_down, \
                 patch.object(actuator, "_sleep_guarded"):
                result = actuator.execute({"kind": "walk", "mode": mode})
                self.assertEqual(result["ok"], not blocked)
                if blocked:
                    self.assertEqual(result["reason"], "ledge_ahead")
                    key_down.assert_not_called()

    def test_brain_initial_stage_and_disabled_controller(self):
        config = SimpleNamespace(max_tokens=160)
        with patch("uga.qwen4_agent.GuideTracker") as tracker:
            brain = Qwen4Brain(config, start_stage="S3_BUILD_SECOND_MIRROR")
            self.assertEqual(brain.route_controller.stage.stage_id, "S3_BUILD_SECOND_MIRROR")
            tracker.return_value.set_stage_hint.assert_called_once_with("V1-036")
            disabled = Qwen4Brain(config, use_route_controller=False)
            self.assertIsNone(disabled.route_controller)

    def test_teleport_guard_respects_route_lock(self):
        act, reason = apply_teleport_guard(
            {"kind": "teleport_waypoint", "target": "nearest_quest"}, step=1,
            last_tp_ok_step=None, last_tp_fail_step=None, in_area=True,
            route_forbids_follow=True,
        )
        self.assertEqual(act, {"kind": "look", "dx": -180, "dy": 0})
        self.assertTrue(reason)

    def test_decide_reuses_shared_hud_and_rgb(self):

        brain = Qwen4Brain.__new__(Qwen4Brain)
        brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
        brain.max_tokens = 100
        brain.guide_tracker = Mock()
        brain.guide_tracker.localize.return_value = {"ok": False}
        brain.route_controller = None
        image = Image.new("RGB", (24, 24))
        supplied_hud = {"hp_bar_present": True}
        supplied_rgb = np.zeros((24, 24, 3), dtype=np.uint8)
        response = {"choices": [{"message": {"content": '{"a":{"k":"wait"}}'}}]}
        with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "on_ground", "guidance": ""}) as detect, \
             patch("uga.qwen4_agent.inspect_hud") as inspect, \
             patch("uga.qwen4_agent.assess_path_safety", return_value={"walkable": True}), \
             patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            brain.decide(image, objective="test", hud=supplied_hud, rgb=supplied_rgb)
        detect.assert_called_once_with(image, hud=supplied_hud, rgb=supplied_rgb)
        inspect.assert_not_called()
        brain.guide_tracker.localize.assert_called_once()
        self.assertEqual(brain.guide_tracker.localize.call_args.kwargs["hud"], supplied_hud)
        self.assertIs(brain.guide_tracker.localize.call_args.kwargs["rgb"], supplied_rgb)

    def test_device_aim_is_exempt_from_anti_spin_prompt_and_extracts_beam_ok(self):
        obj = extract_json_object('{"s":"device","beam_ok":true,"a":{"k":"key_tap","key":"space","ms":1000}}')
        self.assertTrue(obj["beam_ok"])

        brain = Qwen4Brain.__new__(Qwen4Brain)
        brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
        brain.max_tokens = 160
        brain.guide_tracker = None
        brain.route_controller = None
        history = [{"action": {"kind": "look"}} for _ in range(3)]
        response = {"choices": [{"message": {"content": '{"s":"device","beam_ok":false,"a":{"k":"look","dx":40,"dy":-60}}'}}]}
        with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "device_aim", "guidance": "机关瞄准"}), \
             patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            decision, _ = brain.decide(Image.new("RGB", (24, 24)), objective="瞄准", history=history, hud={})
        prompt = json.loads(urlopen.call_args.args[0].data)["messages"][1]["content"][-1]["text"]
        self.assertNotIn("【禁止继续转圈】", prompt)
        self.assertEqual(decision["action"]["kind"], "look")
        self.assertFalse(decision["beam_ok"])

    def test_manual_reference_fills_empty_figure_three_only_when_encoded(self):
        brain = Qwen4Brain.__new__(Qwen4Brain)
        brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
        brain.max_tokens, brain.route_controller, brain.guide_tracker = 160, None, None
        for encoded in ("aW1n", None):
            with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "unknown"}), \
                 patch.object(brain, "_encode_ref_frame_b64", return_value=encoded), \
                 patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
                urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
                    {"choices": [{"message": {"content": '{"s":"world","a":{"k":"wait"}}'}}]}).encode()
                decision, _ = brain.decide(Image.new("RGB", (640, 360)), objective="任务", history=[], hud={}, kb_ref_frame="kb.jpg")
                content = json.loads(urlopen.call_args.args[0].data)["messages"][1]["content"]
                self.assertEqual(sum(c["type"] == "image_url" for c in content), 3 if encoded else 2)
                self.assertEqual(decision["kb_ref_frame_injected"], bool(encoded))

    def test_decide_attaches_fig3_reference_frame_from_route_controller(self):
        from pathlib import Path
        from uga.route_controller import VideoGuideRouteController

        route_file = Path(r"F:\UGA\guides\routes\inexhaustible-rivers.route.json")
        if not route_file.is_file():
            self.skipTest("Route JSON missing")
        brain = Qwen4Brain.__new__(Qwen4Brain)
        brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
        brain.max_tokens = 160
        brain.guide_tracker = None
        brain.route_controller = VideoGuideRouteController(route_path=route_file)
        response = {"choices": [{"message": {"content": '{"s":"world","safe":true,"a":{"k":"walk","mode":"short"}}'}}]}
        with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "on_ground", "guidance": ""}), \
             patch("uga.qwen4_agent.assess_path_safety", return_value={"walkable": True, "risk_level": "safe"}), \
             patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            decision, _ = brain.decide(Image.new("RGB", (640, 360)), objective="任务", history=[], hud={})
        content_items = json.loads(urlopen.call_args.args[0].data)["messages"][1]["content"]
        image_items = [c for c in content_items if c.get("type") == "image_url"]
        self.assertEqual(len(image_items), 3)
        self.assertIn("图3:", content_items[-1]["text"])
        self.assertTrue(decision.get("ref_frame"))

    def test_evaluate_hp_stop_gate_ignores_jitter_and_non_world_and_catches_drop_and_low(self):
        # 1-2% pixel jitter must NOT trigger stop
        r1, base, d1 = _evaluate_hp_stop_gate(
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 1.0, "low_hp": False},
            baseline_hp=None,
        )
        self.assertIsNone(r1)
        self.assertEqual(base, 1.0)
        self.assertIsNone(d1)

        r2, base, _ = _evaluate_hp_stop_gate(
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 0.98, "low_hp": False},
            baseline_hp=base,
        )
        self.assertIsNone(r2)
        self.assertEqual(base, 1.0)

        # Menu/loading without HP bar must NOT trigger stop or corrupt baseline
        r3, base, _ = _evaluate_hp_stop_gate(
            {"ui_mode": "menu_or_overlay", "hp_bar_present": False, "hp_ratio": None, "low_hp": False},
            baseline_hp=base,
        )
        self.assertIsNone(r3)
        self.assertEqual(base, 1.0)

        # Significant HP drop (>= 8%) triggers hp_drop
        r4, base, d4 = _evaluate_hp_stop_gate(
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 0.88, "low_hp": False},
            baseline_hp=base,
        )
        self.assertEqual(r4, "hp_drop")
        self.assertEqual(d4["drop"], 0.12)

        # Already critically low HP on first observation triggers low_hp
        r5, _, d5 = _evaluate_hp_stop_gate(
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 0.18, "low_hp": True},
            baseline_hp=None,
        )
        self.assertEqual(r5, "low_hp")
        self.assertEqual(d5["current_hp"], 0.18)

    def test_run_qwen4_loop_pre_execute_fresh_hud_stops_on_hp_drop_ignoring_stale_hud(self):
        import tempfile
        from pathlib import Path
        from contextlib import nullcontext

        img = Image.new("RGB", (64, 36))
        fake_brain = Mock()
        fake_brain.config.public.return_value = {"model": "m"}
        fake_brain.route_controller = None
        fake_brain.decide.return_value = (
            {"state": "world", "action": {"kind": "walk", "mode": "short", "keys": ["w"], "duration_ms": 300, "sprint": False}},
            12.0,
        )
        fake_actuator = Mock()
        fake_actuator.ensure_foreground.return_value = True
        fake_actuator.execute.return_value = {"ok": True}

        # Step 1: before=1.0, pre_execute=1.0, after=0.99 (jitter ok);
        # Step 2: before=0.99 (stale), pre_execute=0.65 (real drop!) -> must stop before execute!
        hud_seq = iter([
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 1.0, "low_hp": False},
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 1.0, "low_hp": False},
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 0.99, "low_hp": False},
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 0.99, "low_hp": False},
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 0.65, "low_hp": False},
        ])
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch("uga.qwen4_agent.ProviderConfig.from_settings"), \
             patch("uga.qwen4_agent.Qwen4Brain", return_value=fake_brain), \
             patch("uga.qwen4_agent.GameActuator", return_value=fake_actuator), \
             patch("uga.qwen4_agent.ControllerLease", return_value=nullcontext()), \
             patch("uga.qwen4_agent.query_kb_context", return_value=""), \
             patch("uga.qwen4_agent.capture_window", return_value=img), \
             patch("uga.qwen4_agent.inspect_hud", side_effect=lambda _im: next(hud_seq)):
            rep = run_qwen4_loop(
                SimpleNamespace(__str__=lambda self: "title:原神"),
                "test",
                max_steps=5,
                execute=True,
                async_overlap=False,
                settle_s=0.0,
                stop_on_hp_drop=True,
                output_dir=Path(tmpdir),
            )
            self.assertEqual(rep["stop_reason"], "hp_drop")
            self.assertEqual(len(rep["steps"]), 2)
            self.assertEqual(fake_actuator.execute.call_count, 1)
            fake_actuator.release_all.assert_called_once()
            self.assertEqual(rep["steps"][-1]["hp_stop"]["phase"], "pre_execute")
            self.assertFalse(rep["steps"][-1]["executed"])

    def test_run_qwen4_loop_post_execute_stops_immediately_on_fall_hp_drop(self):
        import tempfile
        from pathlib import Path
        from contextlib import nullcontext

        img = Image.new("RGB", (64, 36))
        fake_brain = Mock()
        fake_brain.config.public.return_value = {"model": "m"}
        fake_brain.route_controller = None
        fake_brain.decide.return_value = (
            {"state": "world", "action": {"kind": "walk", "mode": "short", "keys": ["w"], "duration_ms": 300, "sprint": False}},
            10.0,
        )
        fake_actuator = Mock()
        fake_actuator.ensure_foreground.return_value = True
        fake_actuator.execute.return_value = {"ok": True}

        # Step 1: before=1.0, pre_execute=1.0, after=0.02 (fall damage!) -> stops right after step 1
        hud_seq = iter([
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 1.0, "low_hp": False},
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 1.0, "low_hp": False},
            {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 0.02, "low_hp": True},
        ])
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch("uga.qwen4_agent.ProviderConfig.from_settings"), \
             patch("uga.qwen4_agent.Qwen4Brain", return_value=fake_brain), \
             patch("uga.qwen4_agent.GameActuator", return_value=fake_actuator), \
             patch("uga.qwen4_agent.ControllerLease", return_value=nullcontext()), \
             patch("uga.qwen4_agent.query_kb_context", return_value=""), \
             patch("uga.qwen4_agent.capture_window", return_value=img), \
             patch("uga.qwen4_agent.inspect_hud", side_effect=lambda _im: next(hud_seq)):
            rep = run_qwen4_loop(
                SimpleNamespace(__str__=lambda self: "title:原神"),
                "test",
                max_steps=5,
                execute=True,
                async_overlap=False,
                settle_s=0.0,
                stop_on_hp_drop=True,
                output_dir=Path(tmpdir),
            )
            self.assertEqual(rep["stop_reason"], "hp_drop")
            self.assertEqual(len(rep["steps"]), 1)
            self.assertEqual(fake_actuator.execute.call_count, 1)
            fake_actuator.release_all.assert_called_once()
            self.assertEqual(rep["steps"][-1]["hp_stop"]["phase"], "post_execute")

    def test_validate_action_preserves_lateral_180ms_cap(self):
        act = validate_action({"kind": "walk", "mode": "short", "keys": ["w", "a"], "duration_ms": 180})
        self.assertEqual(act["duration_ms"], 180)
        fwd = validate_action({"kind": "walk", "mode": "short", "keys": ["w"], "duration_ms": 180})
        self.assertEqual(fwd["duration_ms"], 300)

    def test_focus_once_activates_window_before_first_input_guard(self):
        class FakeClock:
            now = 10.0
            def monotonic(self):
                return self.now
            def sleep(self, seconds):
                self.now += seconds

        clock = FakeClock()
        desktop = Mock()
        desktop.is_active.side_effect = [False, True] + [True] * 32
        desktop.activate.return_value = True
        reflex = SimpleNamespace(tick=lambda: None, stop_background_monitor=lambda: None)
        actuator = GameActuator(object(), desktop=desktop, ledge_guard=False, reflex_guard=reflex)
        try:
            with patch("uga.qwen4_agent.time", SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)), \
                 patch("uga.qwen4_agent.async_key_held", return_value=False):
                self.assertTrue(actuator.ensure_foreground())
                result = actuator.execute({"k": "wait", "ms": 40})
            self.assertTrue(result["ok"])
            desktop.activate.assert_called_once_with(actuator.target)
            self.assertGreaterEqual(desktop.is_active.call_count, 3)
        finally:
            actuator.close()

    def test_without_focus_once_a_blurred_window_fails_closed(self):
        desktop = Mock()
        desktop.is_active.return_value = False
        actuator = GameActuator(object(), desktop=desktop, ledge_guard=False)
        try:
            with patch("uga.qwen4_agent.async_key_held", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "target_not_foreground"):
                    actuator.execute({"k": "wait", "ms": 40})
            self.assertTrue(actuator.input_coordinator.cancel_event.is_set())
        finally:
            actuator.close()

    def test_action_timer_respects_injected_clock_and_sleep(self):
        from uga.timing import ActionTimer
        class FakeClock:
            now = 2.0
            def monotonic(self):
                return self.now
            def sleep(self, seconds):
                self.now += seconds
        clock = FakeClock()
        timer = ActionTimer()
        try:
            self.assertFalse(timer.wait(.055, clock=clock.monotonic, sleep=clock.sleep))
            self.assertAlmostEqual(clock.now, 2.055)
        finally:
            timer.close()

    def test_decide_sets_heading_fresh_only_after_pure_forward_walk(self):
        brain = Qwen4Brain.__new__(Qwen4Brain)
        brain.config = SimpleNamespace(model="m", base_url="http://localhost", timeout_s=1, enable_thinking=None)
        brain.max_tokens = 160
        brain.route_controller = None
        seen_fresh: list[bool] = []

        class _FakeTracker:
            last_live_gray72 = None
            def localize(self, image, **kwargs):
                seen_fresh.append(bool(kwargs.get("heading_fresh")))
                return {"ok": False}

        brain.guide_tracker = _FakeTracker()
        response = {"choices": [{"message": {"content": '{"s":"world","safe":true,"a":{"k":"walk","mode":"short"}}'}}]}
        for hist in (
            [{"action": {"kind": "walk", "keys": ["w"]}}],
            [{"action": {"kind": "walk", "keys": ["w", "d"]}}],
            [{"action": {"kind": "walk", "keys": ["d"]}}],
            [{"action": {"kind": "turn", "deg": -30}}],
        ):
            with patch("uga.qwen4_agent.detect_player_state", return_value={"state": "on_ground", "guidance": ""}), \
                 patch("uga.qwen4_agent.assess_path_safety", return_value={"walkable": True, "risk_level": "safe"}), \
                 patch("uga.qwen4_agent.urllib.request.urlopen") as urlopen:
                urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
                brain.decide(Image.new("RGB", (640, 360)), objective="任务", history=hist, hud={})
        self.assertEqual(seen_fresh, [True, False, False, False])

if __name__ == "__main__":
    unittest.main()
