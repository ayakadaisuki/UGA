from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from uga.route_controller import DEFAULT_ROUTE_PATH, VideoGuideRouteController


class RouteControllerTests(unittest.TestCase):
    def setUp(self):
        self.route = VideoGuideRouteController(steps_path="missing-steps.jsonl")

    def test_no_default_route_uses_safe_fallback_for_missing_or_empty_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty = root / "empty.json"
            empty.write_text('{"version": 1, "stages": []}', encoding="utf-8")
            for route_path in (None, root / "missing.json", empty):
                with self.subTest(route_path=route_path):
                    ctrl = VideoGuideRouteController(route_path=route_path, use_default_route=False)
                    self.assertTrue(ctrl.fallback_mode)
                    self.assertFalse(ctrl.data_driven)
                    self.assertEqual(ctrl.active_step_window(), ())
                    self.assertEqual(ctrl.get_reference_frame(), (None, ""))
                    ctrl.update_state(decision={}, pstate={}, quest_text="返回新基捷城")
                    self.assertEqual(ctrl.stage.stage_id, "FALLBACK_SAFE_NAV")
                    self.assertFalse(ctrl.confirm_green_banner(True))

    def test_green_banner_requires_independent_verification_at_final_gate(self):
        ctrl = VideoGuideRouteController(route_path=DEFAULT_ROUTE_PATH, use_default_route=False)
        self.assertTrue(ctrl.data_driven)
        self.assertFalse(ctrl.fallback_mode)
        self.assertFalse(ctrl.confirm_green_banner(True))
        ctrl.set_stage("S13_RETURN_CITY_FINISH")
        ctrl.update_state(decision={"kind": "done", "verified": True}, pstate={},
                          quest_text="任务完成", hud={"green_banner": True})
        for unverified in (False, None, 1, "true"):
            with self.subTest(unverified=unverified):
                self.assertFalse(ctrl.confirm_green_banner(unverified))
        self.assertTrue(ctrl.confirm_green_banner(verified=True))
        self.assertFalse(ctrl.confirm_green_banner(False))
        self.assertEqual(ctrl.stage.stage_id, "S13_RETURN_CITY_FINISH")

    def test_green_banner_rejects_nonterminal_gate_and_wrong_final_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route.json"
            path.write_text(json.dumps({"version": 1, "stages": [
                {"id": "early", "exit_gate": {"type": "green_banner"}},
                {"id": "end", "exit_gate": {"type": "quest_text"}},
            ]}), encoding="utf-8")
            ctrl = VideoGuideRouteController(route_path=path)
            self.assertFalse(ctrl.confirm_green_banner(True))
            self.assertEqual(ctrl.stage.stage_id, "early")
            ctrl.set_stage("end")
            self.assertFalse(ctrl.confirm_green_banner(True))

    def test_model_done_is_only_an_unverified_proposal(self):
        route = VideoGuideRouteController(route_path=DEFAULT_ROUTE_PATH)
        route.set_stage("S13_RETURN_CITY_FINISH")
        proposal = {"kind": "done", "verified": True}
        for ctrl in (self.route, route, VideoGuideRouteController.fallback()):
            with self.subTest(stage=ctrl.stage.stage_id):
                action, reason = ctrl.enforce_decision(
                    proposal, pstate={}, ground_safety=None, hud={"green_banner": True},
                    decision_meta={"verified": True, "green_banner": True},
                )
                self.assertEqual(action["kind"], "wait")
                self.assertIn("独立横幅验收", reason)
                self.assertEqual(proposal["kind"], "done")

    def test_v2_reviewed_stage_preserves_acceptance_contract(self):
        from tests.test_guide_pack_v2 import fixture

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pack.json"
            pack = fixture(path.parent)
            path.write_text(json.dumps(pack), encoding="utf-8")
            ctrl = VideoGuideRouteController(route_path=path, use_default_route=False)
            self.assertEqual(ctrl.bound_pack_id, pack["video"]["id"])
            self.assertEqual(ctrl.stage.verification_contract, pack["nodes"][0]["acceptance"])
            self.assertEqual(ctrl.stage.exit_gate, {"type": "beam_reflected"})
            self.assertFalse(ctrl.confirm_green_banner(True))

    def test_bearing_guidance_and_anti_spin_override(self):
        guide_loc = {"heading_deg": 135.0}
        directive = self.route.build_stage_directive(guide_loc=guide_loc)
        self.assertIn("当前=135° 目标=232° 建议转向=+97°", directive)
        self.route.record_exec_result({"ok": True, "action": {"kind": "turn", "deg": 97.0}})
        directive = self.route.build_stage_directive(guide_loc=guide_loc)
        self.assertNotIn("建议转向=", directive)
        self.assertIn("镜头已完成转向（小地图箭头需迈步后才更新）", directive)
        self.assertIn("禁止继续重复大角度 turn", directive)
        self.route.record_exec_result({"ok": True, "action": {"kind": "look"}})
        self.assertEqual(self.route._consecutive_turns, 2)
        for kind in ("turn", "look"):
            with self.subTest(kind=kind):
                action, reason = self.route.enforce_decision(
                    {"kind": kind, "deg": 97.0}, pstate={},
                    ground_safety={"walkable": True, "risk_level": "safe"},
                    guide_loc=guide_loc,
                )
                self.assertEqual(action, {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False})
                self.assertEqual(reason, "防镜头空转：镜头已转向且前方安全，自动迈出短步使角色朝向对齐镜头")
        self.route.record_exec_result({"ok": True, "action": action})
        self.assertFalse(self.route._camera_aligned_after_turn)
        self.assertEqual(self.route._consecutive_turns, 0)
        self.assertIn("建议转向=", self.route.build_stage_directive(guide_loc=guide_loc))

    def test_opening_bearing_probe_does_not_guess_from_lookahead(self):
        route = VideoGuideRouteController(route_path="guides/routes/inexhaustible-rivers.route.json")
        args = dict(pstate={"state": "on_ground"},
                    ground_safety={"walkable": True, "risk_level": "caution", "hazard": "uneven_floor"},
                    guide_loc={"heading_deg": None, "target_heading_deg": 243.4})
        first, _ = route.enforce_decision({"kind": "turn", "deg": 90}, **args)
        self.assertEqual((first["kind"], first["keys"], first["duration_ms"]), ("walk", ["w"], 60))
        args["guide_loc"]["heading_deg"] = 316.5
        second, _ = route.enforce_decision({"kind": "turn", "deg": -90}, **args)
        self.assertEqual(second, {"kind": "turn", "deg": -90})
        args["guide_loc"]["heading_deg"] = None
        for extra in ({"decision_meta": {"safe": False}}, {"ground_safety": {"walkable": False, "risk_level": "danger"}}):
            escape, _ = route.enforce_decision({"kind": "turn", "deg": 90}, **(args | extra))
            self.assertEqual(escape["kind"], "turn")
        query = {"kind": "kb_search", "query": "未知机关"}
        for state in ("device_aim", "climbing", "dialog_or_confirm", "gliding_forced"):
            self.assertEqual(route.enforce_decision(query, pstate={"state": state}, ground_safety=None), (query, None))

    def test_anti_spin_steps_to_refresh_stale_heading(self):
        for _ in range(2):
            self.route.record_exec_result({"ok": True, "action": {"kind": "turn"}})
        action, reason = self.route.enforce_decision(
            {"kind": "turn", "deg": 45.0}, pstate={},
            ground_safety={"walkable": True, "risk_level": "safe"},
            guide_loc={"heading_deg": None, "target_heading_deg": 232.0},
        )
        self.assertEqual(action, {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False})
        self.assertIn("刷新朝向", reason)

    def test_directive_asks_to_step_when_heading_stale(self):
        directive = self.route.build_stage_directive(
            guide_loc={"heading_deg": None, "target_heading_deg": 232.0, "off_track": False})
        self.assertIn("朝向尚未刷新", directive)

    def test_anti_spin_snaps_only_once_before_stepping(self):
        for heading, expected_delta in ((135.0, 90.0), (180.0, 52.0), (0.0, -90.0)):
            with self.subTest(heading=heading):
                route = VideoGuideRouteController(steps_path="missing-steps.jsonl")
                for _ in range(2):
                    route.record_exec_result({"ok": True, "action": {"kind": "look"}})
                args = dict(pstate={}, ground_safety={"walkable": True}, guide_loc={"heading_deg": heading})
                action, reason = route.enforce_decision({"kind": "look"}, **args)
                self.assertEqual(action, {"kind": "turn", "deg": expected_delta})
                self.assertIn("罗盘方位校准", reason)
                self.assertTrue(route._camera_aligned_after_turn)
                action, _ = route.enforce_decision({"kind": "turn", "deg": 97.0}, **args)
                self.assertEqual(action["kind"], "walk")

    def test_anti_spin_never_auto_steps_without_safe_ground(self):
        for _ in range(2):
            self.route.record_exec_result({"ok": True, "action": {"kind": "turn"}})
        for safety in ({}, {"walkable": False}, {"walkable": True, "risk_level": "danger"}):
            with self.subTest(safety=safety):
                decision = {"kind": "look", "dx": 20}
                action, reason = self.route.enforce_decision(
                    decision, pstate={}, ground_safety=safety,
                    guide_loc={"heading_deg": 135.0},
                )
                self.assertEqual(action, decision)
                self.assertIsNone(reason)

    def test_camera_alignment_tracks_turn_success_and_resets_on_movement(self):
        self.route.record_exec_result({"ok": False, "action": {"kind": "turn"}})
        self.assertFalse(self.route._camera_aligned_after_turn)
        for kind in ("walk", "jump_glide", "glide_steer", "teleport_waypoint"):
            for ok in (True, False):
                with self.subTest(kind=kind, ok=ok):
                    self.route.record_exec_result({"ok": True, "action": {"kind": "turn"}})
                    self.assertTrue(self.route._camera_aligned_after_turn)
                    self.route.record_exec_result({"ok": ok, "action": {"kind": kind}})
                    self.assertFalse(self.route._camera_aligned_after_turn)

    def test_stage_policy_and_instruction_limits(self):
        self.assertEqual(len(self.route.stages), 8)
        for stage in self.route.stages:
            self.assertLessEqual(len(stage.instruction), 160)
        self.assertFalse(self.route.stages[0].allow_follow_quest)
        self.assertEqual([s.stage_id for s in self.route.stages if s.allow_glide], ["S2_HIGH_PLATFORM_GLIDE", "S4_LOWER_MIRROR_ACTIVATE", "S7_LEAVE_RUINS"])

    def test_blocks_follow_quest_and_glide(self):
        action, reason = self.route.enforce_decision({"kind":"follow_quest"}, pstate={}, ground_safety={"walkable":True})
        self.assertEqual(action["kind"], "walk")
        self.assertIn("路线锁拦截", reason)
        action, _ = self.route.enforce_decision({"kind":"jump_glide"}, pstate={}, ground_safety={})
        self.assertEqual(action, {"kind":"look","dx":0,"dy":150})

    def test_blocks_align_quest_in_upper_corridor(self):
        for stage in self.route.stages:
            self.assertEqual("align_quest" in stage.allowed_actions, stage.allow_follow_quest)
            self.assertEqual("align_quest" in stage.forbidden_actions, not stage.allow_follow_quest)
        for side, expected in (
            ("left", {"kind": "turn", "deg": -45.0}),
            ("right", {"kind": "turn", "deg": 45.0}),
            (None, {"kind": "look", "dx": -180, "dy": 0}),
        ):
            with self.subTest(side=side):
                action, reason = self.route.enforce_decision(
                    {"kind": "align_quest"}, pstate={"state": "on_ground"},
                    ground_safety={"safe_side": side},
                )
                self.assertEqual(action, expected)
                self.assertEqual(reason, "路线锁拦截：当前阶段禁止align_quest对准跨断崖任务标，请按视频攻略视觉地标转向")
        self.route.set_stage("S7_LEAVE_RUINS")
        action, reason = self.route.enforce_decision(
            {"kind": "align_quest"}, pstate={}, ground_safety={},
        )
        self.assertEqual(action, {"kind": "align_quest"})
        self.assertIsNone(reason)

    def test_blocks_f_without_visible_prompt(self):
        for key in ("f", "F"):
            action, reason = self.route.enforce_decision(
                {"kind": "key_tap", "key": key}, pstate={"state": "on_ground"},
                ground_safety={}, hud={"f_prompt_visible": False},
            )
            self.assertEqual(action, {"kind": "turn", "deg": 45.0})
            self.assertEqual(reason, "交互拦截：当前画面无[F]交互提示（左下Enter是聊天框，装饰蓝晶不可交互），请转向寻找正确路线或真正机关")
        self.assertEqual(self.route._blocked_f_count, 2)
        for hud in (None, {}, {"f_prompt_visible": True}):
            action, reason = self.route.enforce_decision(
                {"kind": "key_tap", "key": "f"}, pstate={"state": "on_ground"},
                ground_safety={}, hud=hud,
            )
            self.assertEqual(action, {"kind": "key_tap", "key": "f"})
            self.assertIsNone(reason)
        action, reason = self.route.enforce_decision(
            {"kind": "key_tap", "key": "f"}, pstate={"state": "unknown"},
            ground_safety={}, hud={"f_prompt_visible": False},
        )
        self.assertEqual(action["kind"], "key_tap")
        self.assertIsNone(reason)

    def test_upper_corridor_unlocks_teleport_after_three_blocked_f_attempts(self):
        teleport = {"kind": "teleport_waypoint", "target": "nearest_quest"}
        for count in range(1, 4):
            action, _ = self.route.enforce_decision(
                {"kind": "key_tap", "key": "f"}, pstate={"state": "on_ground"},
                ground_safety={}, hud={"f_prompt_visible": False},
            )
            self.route.record_exec_result({"ok": True, "action": action})
            self.assertEqual(self.route._blocked_f_count, count)
            action, reason = self.route.enforce_decision(teleport, pstate={}, ground_safety={})
            self.assertEqual(action["kind"], "teleport_waypoint" if count == 3 else "look")
        self.assertIsNone(reason)
        directive = self.route.build_stage_directive()
        self.assertIn("恢复传送已解锁", directive)
        self.assertIn("nearest_quest", directive)
        self.route.set_stage("S2_HIGH_PLATFORM_GLIDE")
        action, _ = self.route.enforce_decision(teleport, pstate={}, ground_safety={})
        self.assertEqual(action["kind"], "look")
        self.route.set_stage("S1_UPPER_CORRIDOR")
        self.route.record_exec_result({"ok": False, "action": teleport})
        self.assertEqual(self.route._blocked_f_count, 3)
        self.route.record_exec_result({"ok": True, "action": teleport})
        self.assertEqual(self.route._blocked_f_count, 0)
        self.assertNotIn("恢复传送已解锁", self.route.build_stage_directive())

    def test_successful_movement_resets_blocked_f_count(self):
        self.route.enforce_decision(
            {"kind": "key_tap", "key": "f"}, pstate={"state": "on_ground"},
            ground_safety={}, hud={"f_prompt_visible": False},
        )
        walk = {"kind": "walk", "mode": "short"}
        self.route.record_exec_result({"ok": False, "action": walk})
        self.assertEqual(self.route._blocked_f_count, 1)
        self.route.record_exec_result({"ok": True, "action": walk})
        self.assertEqual(self.route._blocked_f_count, 0)

    def test_upper_corridor_long_walk_is_safety_gated(self):
        self.route.set_stage("S1_UPPER_CORRIDOR")
        self.assertEqual(self.route.stage.max_walk_mode, "long")
        action, _ = self.route.enforce_decision(
            {"kind":"walk","mode":"long"}, pstate={},
            ground_safety={"walkable":True,"risk_level":"safe","safe_for_long":True},
        )
        self.assertEqual(action["mode"], "long")
        for safety in (
            {"walkable":True,"risk_level":"caution","safe_for_long":True},
            {"walkable":True,"risk_level":"safe","safe_for_long":False},
        ):
            action, _ = self.route.enforce_decision(
                {"kind":"walk","mode":"long"}, pstate={}, ground_safety=safety,
            )
            self.assertEqual(action["mode"], "short")

    def test_ground_hazard_mode_and_teleport(self):
        action, reason = self.route.enforce_decision({"kind":"walk","mode":"long"}, pstate={}, ground_safety={"risk_level":"danger","safe_side":"right","hazard":"chasm"})
        self.assertEqual(action, {"kind":"turn","deg":45.0})
        self.assertIn("chasm", reason)
        action, _ = self.route.enforce_decision({"kind":"teleport_waypoint"}, pstate={}, ground_safety={})
        self.assertEqual(action["kind"], "look")
        self.route.set_stage("S8_RETURN_CITY_FINISH")
        action, _ = self.route.enforce_decision({"kind":"teleport_waypoint"}, pstate={}, ground_safety={})
        self.assertEqual(action["kind"], "teleport_waypoint")

    def test_ledge_recovery_lock_blocks_short_walk(self):
        self.route.record_exec_result({"ok": False, "reason": "ledge_ahead"})
        action, reason = self.route.enforce_decision(
            {"kind": "walk", "mode": "short"}, pstate={},
            ground_safety={"safe_side": "left"},
        )
        self.assertEqual(action, {"kind": "turn", "deg": -45.0})
        self.assertIn("断层恢复锁", reason)
        self.assertFalse(self.route._ledge_recovery_pending)

    def test_upper_corridor_allows_teleport_after_climbing(self):
        self.route.set_stage("S1_UPPER_CORRIDOR")
        for _ in range(3):
            self.route.record_exec_result({"ok": False}, pstate={"state": "climbing"})
        action, reason = self.route.enforce_decision(
            {"kind": "teleport_waypoint", "target": "nearest_quest"},
            pstate={}, ground_safety={},
        )
        self.assertEqual(action["kind"], "teleport_waypoint")
        self.assertIsNone(reason)
        self.assertIn("允许调用 teleport_waypoint", self.route.build_stage_directive())

    def test_monotonic_signal_progression(self):
        self.route.update_state(decision={}, pstate={}, quest_text="击败树之守卫")
        self.assertEqual(self.route.stage.stage_id,"S5_DEFEAT_GUARDIAN")
        self.route.update_state(decision={}, pstate={}, quest_text="返回新基捷城")
        self.assertEqual(self.route.stage.stage_id,"S8_RETURN_CITY_FINISH")
        self.route.update_state(decision={}, pstate={}, quest_text="激活台座")
        self.assertEqual(self.route.stage.stage_id,"S8_RETURN_CITY_FINISH")

    def test_input_not_mutated_and_prompt_has_safety(self):
        decision={"kind":"walk","mode":"long"}
        self.route.enforce_decision(decision,pstate={},ground_safety={"risk_level":"caution"})
        self.assertEqual(decision,{"kind":"walk","mode":"long"})
        card=self.route.build_stage_directive(ground_safety={"walkable":False,"hazard":"edge"})
        self.assertIn("walkable=False",card)
        self.assertIn("路线锁",card)

    def test_data_driven_route_loading_window_and_exit_gates(self):
        from pathlib import Path
        route_file = Path(r"F:\UGA\guides\routes\inexhaustible-rivers.route.json")
        if not route_file.is_file():
            self.skipTest("Route JSON missing")
        ctrl = VideoGuideRouteController(route_path=route_file)
        self.assertTrue(ctrl.data_driven)
        self.assertEqual(len(ctrl.stages), 13)
        self.assertEqual(ctrl.stage.stage_id, "S01_TO_FIRST_MIRROR")
        self.assertEqual(ctrl.active_step_window(), ("V1-030", "V1-031"))
        ref_path, ref_label = ctrl.get_reference_frame()
        self.assertIsNotNone(ref_path)
        self.assertTrue(Path(ref_path).is_file())
        self.assertTrue(ref_label)

        # Start anchor mismatch downgrades long walk to short and emits warning
        ctrl.update_state(
            decision={}, pstate={"state": "on_ground"},
            guide_loc={"step_id": "V1-030", "confidence": 0.42, "mean_v": 150.0, "ref_mean_v": 100.0, "off_track": True},
        )
        act, reason = ctrl.enforce_decision(
            {"kind": "walk", "mode": "long"}, pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
        )
        self.assertEqual(act["mode"], "short")
        self.assertIn("起点核验未通过", ctrl.build_stage_directive())

        # Advancing from S01 to S02 (device_aim) via f_prompt_or_minimap gate
        ctrl.update_state(
            decision={}, pstate={"state": "device_aim"},
            guide_loc={"step_id": "V1-031", "confidence": 0.85, "off_track": False},
        )
        self.assertEqual(ctrl.stage.stage_id, "S02_AIM_FIRST_MIRROR")
        # Premature Space exit blocked when beam_ok is not True
        act, reason = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "device_aim"}, ground_safety=None,
            decision_meta={"beam_ok": False},
        )
        self.assertEqual(act["kind"], "look")
        self.assertIn("机关验收门控", reason)
        # Confirmed beam_ok=True permits Space exit
        act, reason = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "device_aim"}, ground_safety=None,
            decision_meta={"beam_ok": True},
        )
        self.assertEqual(act["kind"], "key_tap")
        self.assertIsNone(reason)

    def test_dynamic_lookahead_heading_overrides_static_bearing(self):
        guide_loc = {"heading_deg": 180.0, "target_heading_deg": 265.0, "off_track": False}
        directive = self.route.build_stage_directive(guide_loc=guide_loc)
        self.assertIn("当前=180° 目标=265° 建议转向=+85°", directive)

    def test_fallback_no_guide_mode_is_safe(self):
        fb = VideoGuideRouteController.fallback()
        self.assertTrue(fb.fallback_mode)
        self.assertEqual(fb.active_step_window(), ())
        self.assertEqual(fb.get_reference_frame(), (None, ""))
        act, reason = fb.enforce_decision(
            {"kind": "walk", "mode": "long"}, pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
        )
        self.assertEqual(act["mode"], "short")
        self.assertIn("降为short", reason)

    def test_turn_clamped_to_90_degrees_and_aligned_safe_promotes_long_walk(self):
        for raw, expected in ((171.0, 90.0), (-165.0, -90.0)):
            with self.subTest(raw=raw):
                act, reason = self.route.enforce_decision(
                    {"kind": "turn", "deg": raw}, pstate={"state": "on_ground"},
                    ground_safety={"walkable": True, "risk_level": "safe"},
                )
                self.assertEqual(act, {"kind": "turn", "deg": expected})
                self.assertIn("转向幅度钳制", reason)
        act, reason = self.route.enforce_decision(
            {"kind": "turn", "deg": -45.0}, pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
        )
        self.assertEqual(act, {"kind": "turn", "deg": -45.0})
        self.assertIsNone(reason)
        directive = self.route.build_stage_directive(
            guide_loc={"heading_deg": 235.0, "target_heading_deg": 240.0, "off_track": False},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
        )
        self.assertIn("优先 walk(long) 快速推进", directive)

    def test_beam_reflected_requires_observed_device_aim_and_layer_mismatch_unlocks_recovery(self):
        from pathlib import Path
        route_file = Path(r"F:\UGA\guides\routes\inexhaustible-rivers.route.json")
        if not route_file.is_file():
            self.skipTest("Route JSON missing")
        ctrl = VideoGuideRouteController(route_path=route_file)
        # 1a. Layer text alone (normal stairs/multi-layer terrain) must NOT trigger warning or recovery
        for _ in range(3):
            ctrl.update_state(
                decision={}, pstate={"state": "on_ground"},
                guide_loc={"step_id": "V1-030", "confidence": 0.85, "off_track": False},
                quest_text="位于其它地图层级",
            )
        self.assertNotIn("层级偏离", ctrl.build_stage_directive())
        act_ok, _ = ctrl.enforce_decision(
            {"kind": "walk", "mode": "long"}, pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
        )
        self.assertEqual(act_ok["mode"], "long")
        tp_blocked, _ = ctrl.enforce_decision(
            {"kind": "teleport_waypoint", "target": "nearest_quest"},
            pstate={"state": "on_ground"}, ground_safety={},
        )
        self.assertEqual(tp_blocked["kind"], "look")

        # 1b. Layer text corroborated by off_track DOES downgrade long walk and unlock recovery after 3 steps
        for _ in range(3):
            ctrl.update_state(
                decision={}, pstate={"state": "on_ground"},
                guide_loc={"step_id": "V1-030", "confidence": 0.40, "off_track": True},
                quest_text="位于其它地图层级",
            )
        self.assertIn("层级偏离", ctrl.build_stage_directive())
        act, _ = ctrl.enforce_decision(
            {"kind": "walk", "mode": "long"}, pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
        )
        self.assertEqual(act["mode"], "short")
        tp, reason = ctrl.enforce_decision(
            {"kind": "teleport_waypoint", "target": "nearest_quest"},
            pstate={"state": "on_ground"}, ground_safety={},
        )
        self.assertEqual(tp["kind"], "teleport_waypoint")
        self.assertIsNone(reason)

        # 2. Cliff avoid hysteresis keeps the same turn sign instead of oscillating left/right
        a1, _ = ctrl.enforce_decision(
            {"kind": "walk", "mode": "short"}, pstate={"state": "on_ground"},
            ground_safety={"risk_level": "danger", "walkable": False, "safe_side": "left", "hazard": "cliff_drop"},
        )
        a2, _ = ctrl.enforce_decision(
            {"kind": "walk", "mode": "short"}, pstate={"state": "on_ground"},
            ground_safety={"risk_level": "danger", "walkable": False, "safe_side": "right", "hazard": "cliff_drop"},
        )
        self.assertEqual(a1, {"kind": "turn", "deg": -45.0})
        self.assertEqual(a2, {"kind": "turn", "deg": -45.0})

        # 3. beam_reflected must NOT advance if device_aim was never actually observed or beam_ok was only raw on_ground
        ctrl.set_stage("S02_AIM_FIRST_MIRROR")
        ctrl.update_state(decision={"beam_ok": True}, pstate={"state": "on_ground"})
        self.assertEqual(ctrl.stage.stage_id, "S02_AIM_FIRST_MIRROR")
        ctrl.update_state(decision={"beam_ok": False}, pstate={"state": "device_aim"})
        ctrl.update_state(decision={"beam_ok": True}, pstate={"state": "on_ground"})
        self.assertEqual(ctrl.stage.stage_id, "S02_AIM_FIRST_MIRROR")
        ctrl.update_state(decision={"beam_ok": True}, pstate={"state": "device_aim"})
        ctrl.update_state(decision={"beam_ok": False}, pstate={"state": "on_ground"})
        self.assertEqual(ctrl.stage.stage_id, "S03_TO_BLUEPRINT")

    def test_post_turn_stride_cap_lateral_cap_and_stall_bypass(self):
        # 1. Post-turn / unverified heading: post-turn downgrades walk(long) -> walk(short),
        #    while blind spawn heading_deg=None (not post-turn) caps to tap(60ms) even on safe ground.
        self.route._camera_aligned_after_turn = True
        act, reason = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "long", "duration_ms": 1000},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
            guide_loc={"heading_deg": None, "target_heading_deg": 243.0, "off_track": False},
        )
        self.assertEqual(act["mode"], "short")
        self.assertEqual(act["duration_ms"], 300)
        self.assertIn("降为short", reason)
        self.route._camera_aligned_after_turn = False
        blind_act, _ = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
            guide_loc={"heading_deg": None, "target_heading_deg": 243.0, "off_track": False},
        )
        self.assertEqual(blind_act["mode"], "tap")
        self.assertEqual(blind_act["duration_ms"], 60)

        # 2. Lateral/diagonal walk is capped at 180ms (short) or 60ms (tap on caution)
        lat_safe, lat_reason = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w", "d"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
        )
        self.assertEqual(lat_safe["mode"], "short")
        self.assertEqual(lat_safe["duration_ms"], 180)
        self.assertIn("侧移步幅", lat_reason)

        lat_caution, _ = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w", "d"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "caution", "safe_for_long": False},
        )
        self.assertEqual(lat_caution["mode"], "tap")
        self.assertEqual(lat_caution["duration_ms"], 60)

        # 3. Unverified heading on caution surface warns against walking off ledge
        directive = self.route.build_stage_directive(
            guide_loc={"heading_deg": None, "target_heading_deg": 243.0, "off_track": False},
            ground_safety={"walkable": True, "risk_level": "caution", "safe_side": "left"},
        )
        self.assertIn("向left微调视角", directive)
        self.assertIn("walk(tap)", directive)

        # 4. Two consecutive stalled forward walks trigger turn bypass instead of 3rd ram
        self.route.record_exec_result({"ok": True, "action": {"kind": "walk"}}, pstate={"state": "on_ground"})
        self.route.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=67.0)
        self.route.record_exec_result({"ok": True, "action": {"kind": "walk"}}, pstate={"state": "on_ground"})
        self.route.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=67.0)
        self.route.record_exec_result({"ok": True, "action": {"kind": "walk"}}, pstate={"state": "on_ground"})
        self.route.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=67.0)
        bypass, bypass_reason = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "long", "duration_ms": 1000},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_side": "left"},
        )
        self.assertEqual(bypass, {"kind": "turn", "deg": -30.0})
        self.assertIn("受阻绕行拦截", bypass_reason)

    def test_minimap_stall_and_pocket_stuck_escape_without_distance(self):
        import numpy as np
        from pathlib import Path
        route_file = Path(r"F:\UGA\guides\routes\inexhaustible-rivers.route.json")
        if not route_file.is_file():
            self.skipTest("Route JSON missing")
        ctrl = VideoGuideRouteController(route_path=route_file)
        # Textured 72x72 synthetic minimap patch
        rng = np.random.default_rng(7)
        base = rng.integers(30, 220, size=(72, 72), dtype=np.uint8)
        moved = np.roll(base, shift=(3, -2), axis=(0, 1))

        # 1. With distance_m=None, 3 stationary walks trigger turn bypass
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=base)
        for _ in range(3):
            ctrl.record_exec_result({"ok": True, "action": {"kind": "walk"}}, pstate={"state": "on_ground"})
            ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=base)
        act, reason = ctrl.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_side": "right"},
        )
        self.assertEqual(act, {"kind": "turn", "deg": 30.0})
        self.assertIn("受阻绕行拦截", reason)

        # 1b. Two short walks whose cumulative shift reaches 1.41px (dx=1, dy=-1) must NOT stall or trigger pocket stuck
        diag = np.roll(base, shift=(-1, 1), axis=(0, 1))
        stair_ctrl = VideoGuideRouteController(route_path=route_file)
        stair_ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=base)
        stair_ctrl.record_exec_result({"ok": True, "action": {"kind": "walk", "mode": "short"}}, pstate={"state": "on_ground"})
        stair_ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=base)
        self.assertEqual(stair_ctrl._walk_stall_steps, 1)
        stair_ctrl.record_exec_result({"ok": True, "action": {"kind": "walk", "mode": "short"}}, pstate={"state": "on_ground"})
        stair_ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=diag)
        self.assertEqual(stair_ctrl._walk_stall_steps, 0)
        self.assertEqual(stair_ctrl._pocket_stuck_walks, 0)

        # 2. walk -> turn oscillation (resets _walk_stall_steps) still triggers pocket escape at 6 walks
        for _ in range(4):
            ctrl.record_exec_result({"ok": True, "action": {"kind": "turn"}}, pstate={"state": "on_ground"})
            ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=base)
            ctrl.record_exec_result({"ok": True, "action": {"kind": "walk"}}, pstate={"state": "on_ground"})
            ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=base)
        self.assertIn("原地卡死告警", ctrl.build_stage_directive())
        escape, esc_reason = ctrl.enforce_decision(
            {"kind": "turn", "deg": 90.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            hud={"f_prompt_visible": False},
        )
        self.assertEqual(escape, {"kind": "teleport_waypoint", "target": "nearest_quest"})
        self.assertIn("原地卡死脱困", esc_reason)

        # 3. Real minimap movement (>=1.5px) resets pocket stuck counters
        ctrl.record_exec_result({"ok": True, "action": {"kind": "walk"}}, pstate={"state": "on_ground"})
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=moved)
        self.assertEqual(ctrl._pocket_stuck_walks, 0)
        self.assertEqual(ctrl._pocket_stuck_steps, 0)

    def test_lateral_safe_side_low_hp_and_non_device_aim_space_gates(self):
        # 1. Sidestepping opposite to safe_side converts to a small turn toward safe_side
        act, reason = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w", "d"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_side": "left"},
        )
        self.assertEqual(act, {"kind": "turn", "deg": -30.0})
        self.assertIn("侧移方向安全拦截", reason)

        # 2. Low HP downgrades walk(long) -> short, while flat safe lateral stays short(180ms)
        low_w, _ = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "long", "duration_ms": 1000},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_for_long": True},
            hud={"hp_ratio": 0.38, "low_hp": False},
        )
        self.assertEqual(low_w["mode"], "short")
        low_lat, _ = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w", "d"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_side": "right"},
            hud={"hp_ratio": 0.38, "low_hp": False},
        )
        self.assertEqual(low_lat["mode"], "short")
        self.assertEqual(low_lat["duration_ms"], 180)

        # 3. Non-device_aim Space (ui_or_cutscene or ground hold>=400ms) is blocked
        ui_sp, ui_reason = self.route.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "ui_or_cutscene"},
            ground_safety={},
        )
        self.assertEqual(ui_sp["kind"], "wait")
        self.assertIn("状态门控拦截", ui_reason)
        gnd_sp, _ = self.route.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "on_ground"},
            ground_safety={},
        )
        self.assertEqual(gnd_sp["kind"], "wait")

    def test_unverified_caution_tap_aligned_stall_60deg_and_retry_hint(self):
        # 1. Spawn/post-teleport heading_deg=None + caution forces walk(short) -> tap(60ms)
        act, _ = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "caution", "safe_side": "left"},
            guide_loc={"heading_deg": None, "target_heading_deg": 243.4, "off_track": False},
        )
        self.assertEqual(act["mode"], "tap")
        self.assertEqual(act["duration_ms"], 60)

        # 2. Aligned heading + 2 stalled walks -> ±60 deg exploration turn toward safe_side
        for _ in range(3):
            self.route.record_exec_result({"ok": True, "action": {"kind": "walk"}}, pstate={"state": "on_ground"})
            self.route.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=65.0)
        bypass, _ = self.route.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "long", "duration_ms": 1000},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_side": "left"},
            guide_loc={"heading_deg": 241.8, "target_heading_deg": 243.4, "off_track": False},
        )
        self.assertEqual(bypass, {"kind": "turn", "deg": -60.0})

        # 3. Recovery teleport injects retry reminder in directive
        self.route.record_exec_result({"ok": True, "action": {"kind": "teleport_waypoint"}}, pstate={"state": "on_ground"})
        self.assertIn("重走提醒", self.route.build_stage_directive())

    def test_tap_walks_excluded_from_stall_and_auto_escape_resets_with_grace(self):
        import numpy as np
        from pathlib import Path
        route_file = Path(r"F:\UGA\guides\routes\inexhaustible-rivers.route.json")
        if not route_file.is_file():
            self.skipTest("Route JSON missing")
        ctrl = VideoGuideRouteController(route_path=route_file)
        rng = np.random.default_rng(11)
        base = rng.integers(30, 220, size=(72, 72), dtype=np.uint8)

        # 1. Repeated tap(60ms) walks must NOT increment _walk_stall_steps or _pocket_stuck_walks
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=79.0, minimap_gray=base)
        for _ in range(8):
            ctrl.record_exec_result({"ok": True, "action": {"kind": "walk", "mode": "tap"}}, pstate={"state": "on_ground"})
            ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=79.0, minimap_gray=base)
        self.assertEqual(ctrl._walk_stall_steps, 0)
        self.assertEqual(ctrl._pocket_stuck_walks, 0)

        # 2. Auto-escape immediately resets counters + activates 5-step grace (no per-step override spam)
        ctrl._pocket_stuck_walks = 12
        ctrl._post_teleport_grace_steps = 0
        esc1, _ = ctrl.enforce_decision(
            {"kind": "turn", "deg": 45.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            hud={"f_prompt_visible": False},
        )
        self.assertEqual(esc1["kind"], "teleport_waypoint")
        self.assertEqual(ctrl._pocket_stuck_walks, 0)
        self.assertEqual(ctrl._post_teleport_grace_steps, 5)
        # Even if downstream teleport guard replaced it with look, next step must NOT re-trigger teleport
        ctrl.record_exec_result({"ok": True, "action": {"kind": "look"}}, pstate={"state": "on_ground"})
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None, minimap_gray=base)
        esc2, reason2 = ctrl.enforce_decision(
            {"kind": "turn", "deg": -35.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            hud={"f_prompt_visible": False},
        )
        self.assertEqual(esc2, {"kind": "turn", "deg": -35.0})
        self.assertIsNone(reason2)

        # 3. Real minimap movement (>=1.0px) clears stall even if distance_m stays constant
        moved = np.roll(base, shift=(2, -1), axis=(0, 1))
        ctrl._walk_stall_steps = 2
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=59.0, minimap_gray=base)
        ctrl.record_exec_result({"ok": True, "action": {"kind": "walk", "mode": "long"}}, pstate={"state": "on_ground"})
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=59.0, minimap_gray=moved)
        self.assertEqual(ctrl._walk_stall_steps, 0)

        # 4. Data-driven start_heading_deg guides spawn corridor (>=72m or opening steps w/o distance_m)
        fresh_ctrl = VideoGuideRouteController(route_path=route_file)
        fresh_ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=None)
        self.assertEqual(
            fresh_ctrl._effective_target_heading({"target_heading_deg": 243.4, "off_track": False, "in_quest_ring": False}),
            215.0,
        )
        self.assertEqual(
            fresh_ctrl._effective_target_heading({"target_heading_deg": 243.4, "off_track": False, "in_quest_ring": True}),
            243.4,
        )
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=79.0)
        self.assertEqual(ctrl._effective_target_heading({"target_heading_deg": 243.4, "off_track": False}), 215.0)
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=68.0)
        self.assertEqual(ctrl._effective_target_heading({"target_heading_deg": 243.4, "off_track": False}), 215.0)
        ctrl.update_state(decision={}, pstate={"state": "on_ground"}, distance_m=50.0)
        self.assertEqual(ctrl._effective_target_heading({"target_heading_deg": 243.4, "off_track": False}), 243.4)

        # 5. Persistent layer-cue (>=6 steps) escalates to layer_mismatch even when 2D minimap says off_track=False
        for _ in range(5):
            fresh_ctrl.update_state(
                decision={}, pstate={"state": "on_ground"},
                guide_loc={"step_id": "V1-030", "confidence": 0.85, "off_track": False},
                quest_text="位于其它地图层级",
            )
        self.assertEqual(fresh_ctrl._layer_mismatch_steps, 0)
        for _ in range(3):
            fresh_ctrl.update_state(
                decision={}, pstate={"state": "on_ground"},
                guide_loc={"step_id": "V1-030", "confidence": 0.85, "off_track": False},
                quest_text="位于其它地图层级",
            )
        self.assertGreaterEqual(fresh_ctrl._layer_mismatch_steps, 3)
        self.assertTrue(fresh_ctrl._recovery_teleport_unlocked())

        # 6. Navigate stage timeout (>=60 steps) unlocks recovery teleport and resets after teleport
        timeout_ctrl = VideoGuideRouteController(route_path=route_file)
        timeout_ctrl._step_counter = 60
        self.assertTrue(timeout_ctrl._recovery_teleport_unlocked())
        self.assertIn("阶段超时告警", timeout_ctrl.build_stage_directive())
        timeout_ctrl.record_exec_result({"ok": True, "action": {"kind": "teleport_waypoint"}}, pstate={"state": "on_ground"})
        self.assertFalse(timeout_ctrl._recovery_teleport_unlocked())

        # 7. Turn sign-flip auto-correction fixes +43 deg when advice is -43 deg, without overriding danger turns
        flipped, flip_reason = timeout_ctrl.enforce_decision(
            {"kind": "turn", "deg": 43.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            guide_loc={"heading_deg": 258.0, "target_heading_deg": 215.0, "off_track": False},
        )
        self.assertEqual(flipped, {"kind": "turn", "deg": -43.0})
        self.assertIn("转向符号纠偏", flip_reason)
        danger_turn, danger_reason = timeout_ctrl.enforce_decision(
            {"kind": "turn", "deg": 43.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": False, "risk_level": "danger"},
            guide_loc={"heading_deg": 258.0, "target_heading_deg": 215.0, "off_track": False},
        )
        self.assertEqual(danger_turn, {"kind": "turn", "deg": 43.0})
        self.assertIsNone(danger_reason)

        # 8. Fail-closed movement gates: ui_or_cutscene and missing ground_safety block walk,
        #    and lateral sidestep into unsupported side (right_sim<0.45) converts to turn while flat lateral stays allowed.
        ui_walk, ui_walk_reason = timeout_ctrl.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300},
            pstate={"state": "ui_or_cutscene"},
            ground_safety=None,
        )
        self.assertEqual(ui_walk["kind"], "wait")
        self.assertIn("ui_or_cutscene", ui_walk_reason)
        no_ctx_walk, no_ctx_reason = timeout_ctrl.enforce_decision(
            {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety=None,
        )
        self.assertEqual(no_ctx_walk["kind"], "wait")
        self.assertIn("安全上下文缺失", no_ctx_reason)
        edge_lat, edge_lat_reason = timeout_ctrl.enforce_decision(
            {"kind": "walk", "keys": ["w", "d"], "mode": "short", "duration_ms": 180},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_side": "center", "left_sim": 0.65, "right_sim": 0.43},
        )
        self.assertEqual(edge_lat, {"kind": "turn", "deg": -30.0})
        self.assertIn("侧移方向安全拦截", edge_lat_reason)
        flat_lat, _ = timeout_ctrl.enforce_decision(
            {"kind": "walk", "keys": ["w", "d"], "mode": "short", "duration_ms": 300},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe", "safe_side": "right", "left_sim": 0.60, "right_sim": 0.65},
        )
        self.assertEqual(flat_lat["kind"], "walk")
        self.assertEqual(flat_lat["duration_ms"], 180)

        # 9. Consecutive blind large turn (>=60 deg) right after a turn with heading_deg=None converts to short/tap walk
        turn_ctrl = VideoGuideRouteController(route_path=route_file)
        turn_ctrl.record_exec_result({"ok": True, "action": {"kind": "turn", "deg": -38.0}})
        blind_safe, blind_safe_reason = turn_ctrl.enforce_decision(
            {"kind": "turn", "deg": 180.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            guide_loc={"heading_deg": None, "target_heading_deg": 241.9, "off_track": False},
        )
        self.assertEqual(blind_safe["kind"], "walk")
        self.assertEqual(blind_safe["mode"], "short")
        self.assertIn("禁止连续大转", blind_safe_reason)
        blind_caut, _ = turn_ctrl.enforce_decision(
            {"kind": "turn", "deg": 180.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "caution"},
            guide_loc={"heading_deg": None, "target_heading_deg": 241.9, "off_track": False},
        )
        self.assertEqual(blind_caut["kind"], "walk")
        self.assertEqual(blind_caut["mode"], "tap")
        # Danger still allows turning away
        blind_danger, _ = turn_ctrl.enforce_decision(
            {"kind": "turn", "deg": 90.0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": False, "risk_level": "danger"},
            guide_loc={"heading_deg": None, "target_heading_deg": 241.9, "off_track": False},
        )
        self.assertEqual(blind_danger["kind"], "turn")

        # 10. device_aim preserves valid look signs on scene-description thoughts (no brittle substring flips),
        #     recovers from 5-step wall/ceiling saturation via reverse sweep, and blocks false S03 advance without beam_ok.
        aim_ctrl = VideoGuideRouteController(route_path=route_file)
        aim_ctrl.set_stage("S02_AIM_FIRST_MIRROR")
        # Exact Round 17 #2 and #9 thoughts must NEVER have dx=-200 flipped to +200
        for th, act_in in (
            ("光束射向右侧墙壁，需上抬并左转对准上方晶石", {"kind": "look", "dx": -200, "dy": -300}),
            ("累计右移过多，目标偏左需左移回正", {"kind": "look", "dx": -200, "dy": -100}),
        ):
            out_act, out_reason = aim_ctrl.enforce_decision(
                dict(act_in),
                pstate={"state": "device_aim"},
                ground_safety=None,
                decision_meta={"thought": th, "beam_ok": False},
            )
            self.assertEqual(out_act, act_in)
            self.assertIsNone(out_reason)

        # 3 saturated steps trigger horizontal + pitch-limit warnings; 5 steps trigger reverse recovery sweep
        for _ in range(3):
            aim_ctrl.record_exec_result({"ok": True, "action": {"kind": "look", "dx": 200, "dy": -200}}, pstate={"state": "device_aim"})
        directive = aim_ctrl.build_stage_directive()
        self.assertIn("【机关瞄准规则】", directive)
        self.assertIn("【水平漂移告警】", directive)
        self.assertIn("【俯仰上限告警】", directive)
        for _ in range(2):
            aim_ctrl.record_exec_result({"ok": True, "action": {"kind": "look", "dx": 200, "dy": -200}}, pstate={"state": "device_aim"})
        sweep_act, sweep_reason = aim_ctrl.enforce_decision(
            {"kind": "look", "dx": 200, "dy": -200},
            pstate={"state": "device_aim"},
            ground_safety=None,
            decision_meta={"thought": "光束偏左下，继续右移上抬", "beam_ok": False},
        )
        self.assertEqual(sweep_act, {"kind": "look", "dx": -350, "dy": 250})
        self.assertIn("机关瞄准饱和拉回", sweep_reason)

        # Exiting device_aim without beam_ok=True must NOT advance S02 -> S03
        aim_ctrl.update_state(decision={"beam_ok": False}, pstate={"state": "device_aim"})
        aim_ctrl.update_state(decision={"beam_ok": False}, pstate={"state": "on_ground"})
        self.assertEqual(aim_ctrl.stage.stage_id, "S02_AIM_FIRST_MIRROR")
        # Confirming beam_ok=True in device_aim and then exiting to on_ground advances to S03
        aim_ctrl.update_state(decision={"beam_ok": True}, pstate={"state": "device_aim"})
        aim_ctrl.update_state(decision={"beam_ok": False}, pstate={"state": "on_ground"})
        self.assertEqual(aim_ctrl.stage.stage_id, "S03_TO_BLUEPRINT")

    def test_device_aim_visual_scene_verifier_separates_open_hall_from_wall_and_blocks_r18_hallucination(self):
        from pathlib import Path
        from PIL import Image
        from uga.observation import assess_device_aim_scene

        route_file = Path(r"F:\UGA\guides\routes\inexhaustible-rivers.route.json")
        ref_file = Path(r"F:\UGA\artifacts\video-guides-20261207\BV1KBxS6DEAC\analysis\current_0963000.jpg")
        r16_open = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-7f7asldf\041-after.jpg")
        r18_wall = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-o_0gq_0r\003-before.jpg")
        if not (route_file.is_file() and ref_file.is_file() and r16_open.is_file() and r18_wall.is_file()):
            self.skipTest("Round 16/18 offline frames missing")

        for p in (
            Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-7f7asldf\041-after.jpg"),
            Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-7f7asldf\045-before.jpg"),
            Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-7f7asldf\055-before.jpg"),
        ):
            if p.is_file():
                with Image.open(p) as im:
                    res = assess_device_aim_scene(im, ref_file)
                self.assertTrue(res["ref_checked"])
                self.assertTrue(res["scene_matched"], f"Expected open hall match for {p.name}: {res}")

        for p in (
            Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-7f7asldf\075-before.jpg"),
            Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-9_r0xdq4\002-before.jpg"),
            Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-9_r0xdq4\040-after.jpg"),
            Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-o_0gq_0r\002-after.jpg"),
            r18_wall,
        ):
            if p.is_file():
                with Image.open(p) as im:
                    res = assess_device_aim_scene(im, ref_file)
                self.assertTrue(res["ref_checked"])
                self.assertFalse(res["scene_matched"], f"Expected wall/ceiling reject for {p.name}: {res}")

        # Open-hall visible but NOT hit (R16 041-after): scene_matched=True is ONLY a necessary scene gate,
        # NOT reflection proof — beam_ok=False or unfinished thought STILL blocks Space & S03 advance!
        with Image.open(r16_open) as im:
            open_scene = assess_device_aim_scene(im, ref_file)
        open_ctrl = VideoGuideRouteController(route_path=route_file)
        open_ctrl.set_stage("S02_AIM_FIRST_MIRROR")
        open_ctrl.update_state(decision={"beam_ok": False}, pstate={"state": "device_aim"}, aim_scene=open_scene)
        open_act, open_reason = open_ctrl.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "device_aim"},
            ground_safety=None,
            decision_meta={"beam_ok": False, "thought": "晶石在左上方，尚未命中"},
            aim_scene=open_scene,
        )
        self.assertEqual(open_act["kind"], "look")
        self.assertIn("机关验收门控", open_reason)
        open_ctrl.update_state(decision={"beam_ok": False}, pstate={"state": "on_ground"}, aim_scene=open_scene)
        self.assertEqual(open_ctrl.stage.stage_id, "S02_AIM_FIRST_MIRROR")

        # Exact Round 18 #3 hallucination: beam_ok=True + thought="光束指向顶部发光点，需微调对准" + Space on dark rock wall
        with Image.open(r18_wall) as im:
            wall_scene = assess_device_aim_scene(im, ref_file)
        ctrl = VideoGuideRouteController(route_path=route_file)
        ctrl.set_stage("S02_AIM_FIRST_MIRROR")
        ctrl.update_state(
            decision={"beam_ok": True, "thought": "光束指向顶部发光点，需微调对准"},
            pstate={"state": "device_aim"},
            aim_scene=wall_scene,
        )
        self.assertFalse(ctrl._beam_ok_confirmed)
        act, reason = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "device_aim"},
            ground_safety=None,
            decision_meta={"beam_ok": True, "thought": "光束指向顶部发光点，需微调对准"},
            aim_scene=wall_scene,
        )
        self.assertEqual(act["kind"], "look")
        self.assertEqual((act["dx"], act["dy"]), (-350, 300))
        self.assertIn("机关验收门控", reason)

        # Even if model had semantic-clean thought on wall frame, scene_matched=False STILL blocks beam_ok=True
        act2, reason2 = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "device_aim"},
            ground_safety=None,
            decision_meta={"beam_ok": True, "thought": "光束已命中晶石并折射"},
            aim_scene=wall_scene,
        )
        self.assertEqual(act2["kind"], "look")
        self.assertIn("场景未匹配图3", reason2)

        # Directive warns clearly about wall blob != crystal
        directive = ctrl.build_stage_directive(aim_scene=wall_scene)
        self.assertIn("【视野未对准参考场景", directive)

        # After 20 steps without valid beam_ok, Space exit is permitted safely WITHOUT advancing S02 -> S03
        ctrl._device_aim_steps = 20
        exit_act, exit_reason = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
            pstate={"state": "device_aim"},
            ground_safety=None,
            decision_meta={"beam_ok": False, "thought": "退出重试"},
            aim_scene=wall_scene,
        )
        self.assertEqual(exit_act["kind"], "key_tap")
        self.assertIsNone(exit_reason)
        # Even if model emits raw beam_ok=True after returning to on_ground, unlatched _beam_ok_confirmed MUST stay in S02
        ctrl.update_state(decision={"beam_ok": True}, pstate={"state": "on_ground"})
        self.assertEqual(ctrl.stage.stage_id, "S02_AIM_FIRST_MIRROR")

    def test_r19_investigate_prompt_blocked_use_prompt_allowed_and_ground_device_look_rejected(self):
        from pathlib import Path
        from PIL import Image
        from uga.observation import inspect_hud

        route_file = Path(r"F:\UGA\guides\routes\inexhaustible-rivers.route.json")
        r19_071 = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-kxvtmvhj\071-after.jpg")
        r19_072 = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-kxvtmvhj\072-before.jpg")
        r16_039 = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-7f7asldf\039-after.jpg")
        if not (route_file.is_file() and r19_071.is_file() and r19_072.is_file() and r16_039.is_file()):
            self.skipTest("R19/R16 real F-prompt frames missing")

        # 1. Real OCR semantic separation: R19 071/072 = 调查 (negative), R16 039 = 使用 (positive)
        for neg_path in (r19_071, r19_072):
            with Image.open(neg_path) as im:
                hud_neg = inspect_hud(im)
            self.assertTrue(hud_neg["f_prompt_visible"], f"{neg_path.name}: {hud_neg}")
            self.assertIn("调查", str(hud_neg.get("f_prompt_text") or ""), f"{neg_path.name}: {hud_neg}")
            self.assertNotIn("使用", str(hud_neg.get("f_prompt_text") or ""), f"{neg_path.name}: {hud_neg}")

        with Image.open(r16_039) as im:
            hud_pos = inspect_hud(im)
        self.assertTrue(hud_pos["f_prompt_visible"], f"{r16_039.name}: {hud_pos}")
        self.assertIn("使用", str(hud_pos.get("f_prompt_text") or ""), f"{r16_039.name}: {hud_pos}")

        # 2. Replay R19 #72: [F 调查] must NOT advance S01 -> S02 and must block key_tap(f)
        ctrl = VideoGuideRouteController(route_path=route_file)
        ctrl.update_state(
            decision={"thought": "F提示可见，前方有调查点即折光机关"},
            pstate={"state": "on_ground"},
            guide_loc={"step_id": "V1-030", "confidence": 0.90, "off_track": False},
            hud=hud_neg,
        )
        self.assertEqual(ctrl.stage.stage_id, "S01_TO_FIRST_MIRROR")
        act_72, reason_72 = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "f", "hold_ms": 200},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            hud=hud_neg,
        )
        self.assertEqual(act_72["kind"], "walk")
        self.assertIn("交互语义拦截", reason_72)

        # Fail-closed when f_prompt_text is unreadable (None)
        act_unk, reason_unk = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "f", "hold_ms": 200},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            hud={"f_prompt_visible": True, "f_prompt_text": None},
        )
        self.assertEqual(act_unk["kind"], "walk")
        self.assertIn("未识别", reason_unk)

        # Even if a route uses f_prompt_or_minimap before a device_aim stage, neither F nor minimap bypasses device_aim
        from dataclasses import replace as dc_replace
        ctrl.stages[0] = dc_replace(
            ctrl.stages[0],
            exit_gate={"type": "f_prompt_or_minimap", "next_video_step_ids": ("V1-031",), "min_confidence": 0.62},
        )
        ctrl.update_state(
            decision={},
            pstate={"state": "on_ground"},
            guide_loc={"step_id": "V1-031", "confidence": 0.95, "off_track": False},
            hud=hud_pos,
        )
        self.assertEqual(ctrl.stage.stage_id, "S01_TO_FIRST_MIRROR")

        # 3. Positive [F 使用] IS allowed (no deadlock), and entering real device_aim advances S01 -> S02
        act_use, reason_use = ctrl.enforce_decision(
            {"kind": "key_tap", "key": "f", "hold_ms": 200},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            hud=hud_pos,
        )
        self.assertEqual(act_use["kind"], "key_tap")
        self.assertIsNone(reason_use)
        ctrl.update_state(decision={}, pstate={"state": "device_aim"}, hud={"f_prompt_visible": False})
        self.assertEqual(ctrl.stage.stage_id, "S02_AIM_FIRST_MIRROR")

        # 4. Replay R19 #76: on_ground rejects fake device-aim look (state="device"), while allowing normal navigation look
        fake_look, fake_reason = ctrl.enforce_decision(
            {"kind": "look", "dx": 0, "dy": -200},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            decision_meta={"state": "device", "beam_ok": False},
        )
        self.assertEqual(fake_look["kind"], "walk")
        self.assertIn("状态纠偏", fake_reason)

        nav_look, nav_reason = ctrl.enforce_decision(
            {"kind": "look", "dx": -180, "dy": 0},
            pstate={"state": "on_ground"},
            ground_safety={"walkable": True, "risk_level": "safe"},
            decision_meta={"state": "world"},
        )
        self.assertEqual(nav_look, {"kind": "look", "dx": -180, "dy": 0})
        self.assertIsNone(nav_reason)









if __name__ == "__main__":
    unittest.main()
