"""Offline regression tests for the Phase 6 evidence verifiers."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from uga.phase6_verifiers import (
    BlueprintAcquireVerifier,
    BlueprintPlaceVerifier,
    CombatClearVerifier,
    CombatRotationConfig,
    CombatSlotConfig,
    detect_build_entry_prompt,
    detect_interaction_prompt,
    ConfirmDialogDetector,
    DialogAdvancer,
    GreenBannerVerifier,
    detect_damage_red_frame,
    detect_enemy_health_bar,
    enforce_zero_input_guard,
    is_cutscene_or_stream_state,
)


class TestBlueprintVerifiers(unittest.TestCase):
    def test_acquisition_requires_two_consecutive_frames_and_resets(self):
        verifier = BlueprintAcquireVerifier()
        self.assertEqual(verifier.observe(build_entry_available=None)["status"], "FAIL")
        self.assertEqual(verifier.observe(build_entry_available=True)["status"], "PENDING")
        self.assertEqual(verifier.observe(build_entry_available=False)["status"], "FAIL")
        self.assertEqual(verifier.observe(acquisition_notice="获得临时蓝图") ["status"], "PENDING")
        result = verifier.observe(acquisition_notice="获得临时蓝图")
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["verified"])

    def test_screenshot_ocr_adapters_feed_verifiers_fail_closed(self):
        image = Image.new("RGB", (640, 360), (0, 0, 0))
        build_prompt = detect_build_entry_prompt(image, ocr_fn=lambda _im: "T 建造")
        missing_prompt = detect_build_entry_prompt(image, ocr_fn=lambda _im: "普通攻击")
        self.assertTrue(build_prompt["available"])
        self.assertFalse(missing_prompt["available"])
        place = BlueprintPlaceVerifier()
        self.assertTrue(place.observe_frame(image, ocr_fn=lambda _im: "[F] 使用")["verified"])
        acquire = BlueprintAcquireVerifier()
        self.assertEqual(acquire.observe_frame(image, ocr_fn=lambda _im: "T 建造")["status"], "PENDING")
        self.assertEqual(acquire.observe_frame(image, ocr_fn=lambda _im: "T 建造")["status"], "PASS")
        prompt = detect_interaction_prompt(image, ocr_fn=lambda _im: "[F] 调查")
        self.assertIn("调查", prompt["text"])

    def test_acquisition_item_name_mismatch_fails_closed(self):
        verifier = BlueprintAcquireVerifier()
        result = verifier.observe(acquisition_notice="获得普通材料", expected_keywords=("临时蓝图",))
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(verifier.observe(has_build_entry=True)["status"], "PENDING")
        self.assertEqual(verifier.observe(has_build_entry=True)["status"], "PASS")

    def test_placed_blueprint_requires_use_not_investigate(self):
        verifier = BlueprintPlaceVerifier()
        self.assertFalse(verifier.observe(interaction_text="[F] 调查") ["verified"])
        self.assertTrue(verifier.observe(interaction_text="[F] 使用") ["verified"])
        self.assertFalse(BlueprintPlaceVerifier().observe(interaction_text="[F] 调查 / [F] 使用")["verified"])
        self.assertFalse(BlueprintPlaceVerifier().observe(interaction_text=None)["verified"])


class TestCombatVerifiers(unittest.TestCase):
    def test_combat_visual_detectors_are_shape_and_color_gated(self):
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        self.assertFalse(detect_enemy_health_bar(blank)["detected"])
        self.assertFalse(detect_enemy_health_bar(np.zeros((20, 20, 3), dtype=np.uint8))["valid_frame"])
        enemy_bar = blank.copy()
        enemy_bar[24:36, 220:420] = (220, 25, 35)
        self.assertTrue(detect_enemy_health_bar(enemy_bar)["detected"])
        damage = blank.copy()
        damage[:30, :] = (200, 20, 30)
        damage[-30:, :] = (200, 20, 30)
        self.assertTrue(detect_damage_red_frame(damage)["detected"])

    def test_clear_requires_entry_absent_bar_normal_hud_and_two_frames(self):
        verifier = CombatClearVerifier()
        self.assertEqual(verifier.observe(enemy_health_bar=False, world_hud=True)["status"], "FAIL")
        self.assertEqual(verifier.observe(damage_red_frame=True, world_hud=True)["status"], "PENDING")
        self.assertEqual(verifier.observe(enemy_health_bar=False, world_hud=None)["status"], "PENDING")
        result = verifier.observe(enemy_health_bar=False, world_hud=True,
                                  quest_text="沿水流离开", previous_quest_text="击败守卫")
        self.assertEqual(result["status"], "PENDING")
        self.assertEqual(verifier.observe(enemy_health_bar=False, world_hud=True,
                                          quest_text="沿水流离开", previous_quest_text="击败守卫")["status"], "PASS")

    def test_combat_clear_requires_optional_expected_goal(self):
        no_switch = CombatClearVerifier()
        no_switch.observe(enemy_health_bar=True, world_hud=True, quest_text="离开遗迹")
        unchanged_goal = dict(enemy_health_bar=False, world_hud=True, quest_text="离开遗迹",
                              previous_quest_text="离开遗迹", expected_keywords=("离开",))
        for _ in range(3):
            result = no_switch.observe(**unchanged_goal)
            self.assertEqual(result["status"], "PENDING")
            self.assertEqual(result["clear_streak"], 0)

        verifier = CombatClearVerifier()
        verifier.observe(enemy_health_bar=True, world_hud=True, quest_text="击败守卫")
        common = dict(enemy_health_bar=False, world_hud=True, quest_text="仍在战斗", expected_keywords=("离开",))
        self.assertEqual(verifier.observe(**common)["status"], "PENDING")
        self.assertEqual(verifier.observe(**common)["clear_streak"], 0)
        next_frame = {**common, "quest_text": "离开遗迹", "previous_quest_text": "击败守卫"}
        self.assertEqual(verifier.observe(**next_frame)["status"], "PENDING")
        steady_goal = {**next_frame, "previous_quest_text": "离开遗迹"}
        self.assertEqual(verifier.observe(**steady_goal)["status"], "PENDING")
        self.assertEqual(verifier.observe(**steady_goal)["status"], "PASS")

        switched = {**steady_goal, "quest_text": "返回营地", "expected_keywords": ("营地",)}
        self.assertEqual(verifier.observe(**switched)["status"], "PENDING")
        self.assertEqual(verifier.observe(**switched)["clear_streak"], 0)
        steady_return = {**switched, "previous_quest_text": "返回营地"}
        self.assertEqual(verifier.observe(**steady_return)["status"], "PENDING")
        self.assertEqual(verifier.observe(**steady_return)["status"], "PASS")

    def test_combat_rotation_is_configurable_and_low_health_guarded(self):
        config = CombatRotationConfig(
            slots=(CombatSlotConfig(slot=2, skill_key="e", skill_mode="hold", skill_duration_ms=650,
                                   burst_key="q", burst_mode="tap"),),
            low_health_strategy="heal", heal_slot=2, heal_key="e",
        )
        plan = config.plan(.8)
        self.assertEqual(plan[0]["slot"], 2)
        self.assertEqual(plan[1]["action"], "key_tap")
        self.assertEqual(plan[1]["press_mode"], "hold")
        self.assertEqual(plan[1]["ms"], 650)
        low = config.plan(.2)
        self.assertEqual(low[0]["action"], "switch_character")
        self.assertEqual(low[1]["reason"], "low_health_heal")
        self.assertEqual(CombatRotationConfig(low_health_strategy="dodge").plan(.1)[0]["reason"],
                         "low_health_dodge")
        with self.assertRaises(ValueError):
            CombatRotationConfig(low_health_threshold=1.2)


class TestDialogVerifiers(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (640, 360), (15, 15, 15))

    def test_confirm_dialog_requires_expected_item_and_confirm_button(self):
        def ocr(_image):
            return [{"text": "交付 树心棱晶"}, {"text": "确认", "x": .75, "y": .60}]

        detector = ConfirmDialogDetector(ocr_fn=ocr)
        result = detector.inspect(self.image, expected_item_keywords=("树心棱晶",))
        self.assertTrue(result["safe_to_confirm"])
        self.assertTrue(result["confirm_button_detected"])
        self.assertFalse(detector.inspect(self.image, expected_item_keywords=())["safe_to_confirm"])
        mismatch = ConfirmDialogDetector(ocr_fn=lambda _im: [{"text": "交付其他物品"}, {"text": "确认"}])
        self.assertFalse(mismatch.inspect(self.image, expected_item_keywords=("树心棱晶",))["safe_to_confirm"])
        no_button = ConfirmDialogDetector(ocr_fn=lambda _im: [{"text": "交付树心棱晶"}])
        self.assertFalse(no_button.inspect(self.image, expected_item_keywords=("树心棱晶",))["safe_to_confirm"])
        failed = ConfirmDialogDetector(ocr_fn=lambda _im: (_ for _ in ()).throw(RuntimeError("ocr")))
        self.assertFalse(failed.inspect(self.image, expected_item_keywords=("树心棱晶",))["safe_to_confirm"])

    def test_dialog_advancer_recommends_safe_step_and_stops_when_stuck(self):
        detector = DialogAdvancer(ocr_fn=lambda _im: "按下 Space 继续")
        first = detector.inspect(self.image)
        self.assertTrue(first["safe_to_advance"])
        self.assertEqual(first["suggested_action"], {"k": "key_tap", "key": "space", "ms": 80})
        detector.inspect(self.image)
        stuck = detector.inspect(self.image)
        self.assertFalse(stuck["safe_to_advance"])
        self.assertIsNone(stuck["suggested_action"])

    def test_dialog_advancer_only_selects_unique_matching_option(self):
        rows = [{"text": "交付棱晶", "x": .77, "y": .41}, {"text": "稍后再说", "x": .78, "y": .52}]
        detector = DialogAdvancer(ocr_fn=lambda _im: rows)
        result = detector.inspect(self.image, options_visible=True, preferred_option_keywords=("交付棱晶",))
        self.assertTrue(result["safe_to_advance"])
        self.assertEqual(result["suggested_action"]["k"], "click_client")
        ambiguous = DialogAdvancer(ocr_fn=lambda _im: [rows[0], {**rows[0], "y": .6}])
        self.assertFalse(ambiguous.inspect(self.image, options_visible=True,
                                           preferred_option_keywords=("交付",))["safe_to_advance"])
        no_preference = DialogAdvancer(ocr_fn=lambda _im: rows)
        self.assertFalse(no_preference.inspect(self.image, options_visible=True)["safe_to_advance"])


class TestGreenBannerAndZeroInputGuard(unittest.TestCase):
    @staticmethod
    def banner():
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        rgb[85:115, 35:195] = (70, 210, 110)
        return rgb

    def test_green_banner_requires_named_completion_and_records_evidence(self):
        banner = self.banner()
        task = "不可使一切江河干涸"
        verifier = GreenBannerVerifier(ocr_fn=lambda image: f"{task} 任务完成" if image.size == (640, 360) else "")
        with tempfile.TemporaryDirectory() as tmp:
            evidence_dir = Path(tmp)
            dark = np.zeros_like(banner)
            self.assertFalse(verifier.observe(dark, expected_task_name=task,
                                              ocr_text=f"{task} 任务完成", evidence_dir=evidence_dir)["done_allowed"])
            missing_arg = verifier.observe(banner, expected_task_name=task,
                                           ocr_text=f"{task} 任务完成")
            self.assertFalse(missing_arg["done_allowed"])
            self.assertEqual(missing_arg["reason"], "evidence_directory_required")
            missing_dir = verifier.observe(banner, expected_task_name=task,
                                           ocr_text=f"{task} 任务完成", evidence_dir=evidence_dir / "missing")
            self.assertFalse(missing_dir["done_allowed"])
            self.assertEqual(missing_dir["reason"], "evidence_directory_missing")
            no_title = verifier.observe(banner, ocr_text="任务完成", evidence_dir=evidence_dir)
            self.assertFalse(no_title["done_allowed"])
            self.assertEqual(no_title["reason"], "missing_task_name")
            title_only = verifier.observe(banner, expected_task_name=task,
                                          ocr_text=task, evidence_dir=evidence_dir)
            self.assertFalse(title_only["done_allowed"])
            wrong_words = verifier.observe(banner, expected_task_name=task,
                                           ocr_text="其他任务完成", evidence_dir=evidence_dir)
            self.assertFalse(wrong_words["done_allowed"])

            first = verifier.observe(banner, expected_task_name=task, evidence_dir=evidence_dir)
            self.assertEqual(first["status"], "PENDING")
            second = verifier.observe(np.roll(banner, 1, axis=0), expected_task_name=task,
                                      evidence_dir=evidence_dir)
            self.assertEqual(second["status"], "PASS")
            self.assertTrue(second["done_allowed"])
            self.assertEqual(len(second["evidence_frame_sha256"]), 2)
            self.assertEqual(len(second["evidence_paths"]), 2)
            self.assertTrue(all(Path(path).is_file() for path in second["evidence_paths"]))

    def test_green_banner_rejects_missing_or_wrong_words_duplicate_and_target_switch(self):
        banner = self.banner()
        task_a, task_b = "任务甲", "任务乙"
        with tempfile.TemporaryDirectory() as tmp:
            evidence_dir = Path(tmp)
            verifier = GreenBannerVerifier()
            only_green = verifier.observe(banner, expected_task_name=task_a,
                                          ocr_text="", evidence_dir=evidence_dir)
            self.assertFalse(only_green["done_allowed"])
            mismatch = verifier.observe(banner, expected_task_name=task_a,
                                       ocr_text=f"{task_b} 任务完成", evidence_dir=evidence_dir)
            self.assertFalse(mismatch["done_allowed"])

            first = verifier.observe(banner, expected_task_name=task_a,
                                     ocr_text=f"{task_a} 任务完成", evidence_dir=evidence_dir)
            self.assertEqual(first["status"], "PENDING")
            duplicate = verifier.observe(banner, expected_task_name=task_a,
                                         ocr_text=f"{task_a} 任务完成", evidence_dir=evidence_dir)
            self.assertFalse(duplicate["done_allowed"])
            self.assertEqual(duplicate["reason"], "duplicate_frame")
            self.assertEqual(duplicate["streak"], 0)

            switched = verifier.observe(np.roll(banner, 1, axis=0), expected_task_name=task_b,
                                        ocr_text=f"{task_b} 任务完成", evidence_dir=evidence_dir)
            self.assertEqual(switched["status"], "PENDING")
            self.assertFalse(switched["done_allowed"])
            next_frame = verifier.observe(np.roll(banner, 2, axis=0), expected_task_name=task_b,
                                          ocr_text=f"{task_b} 任务完成", evidence_dir=evidence_dir)
            self.assertEqual(next_frame["status"], "PASS")
            self.assertTrue(next_frame["done_allowed"])

    def test_green_completion_uses_existing_video_reference_samples_offline(self):
        root = Path(__file__).resolve().parents[1]
        video_dir = root / "artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis"
        positive_path = video_dir / "finale_1198000.jpg"
        before_path = video_dir / "finale_1195000.jpg"
        if not positive_path.is_file() or not before_path.is_file():
            self.skipTest("project video reference samples are unavailable")
        task = "不可使一切江河干涸"
        reference = {
            "role": "quest-title",
            "image": "artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/finale_1198000.jpg",
            "text": task,
            "roi_norm": [82 / 1920, 248 / 1080, 300 / 1920, 278 / 1080],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with Image.open(positive_path) as source:
                positive = source.convert("RGB")
            with Image.open(before_path) as source:
                before_completion = source.convert("RGB")
            verifier = GreenBannerVerifier()
            wrong_title = verifier.observe(positive, expected_task_name="不同任务", references=(reference,),
                                           evidence_dir=Path(tmp))
            self.assertFalse(wrong_title["done_allowed"])
            self.assertFalse(wrong_title["reference_evidence"]["ok"])
            result = verifier.observe(positive, expected_task_name=task, references=(reference,),
                                      evidence_dir=Path(tmp))
            self.assertEqual(result["status"], "PENDING")
            self.assertTrue(result["reference_evidence"]["ok"])
            repeated = verifier.observe(positive, expected_task_name=task, references=(reference,),
                                        evidence_dir=Path(tmp))
            self.assertFalse(repeated["done_allowed"])
            self.assertEqual(repeated["reason"], "duplicate_frame")
            negative = verifier.observe(before_completion, expected_task_name=task,
                                        references=(reference,), evidence_dir=Path(tmp))
            self.assertFalse(negative["done_allowed"])
            self.assertFalse(negative["reference_evidence"]["ok"])

    def test_cutscene_and_stream_states_force_wait_with_no_inputs(self):
        for state in ("water_stream", "slide", "cutscene", "ui_or_cutscene", "水流滑道通行"):
            self.assertTrue(is_cutscene_or_stream_state({"physical_state": state}))
            result = enforce_zero_input_guard({"physical_state": state},
                                              {"type": "walk", "keys": ["w"], "duration_ms": 500})
            self.assertEqual(result["k"], "wait")
            self.assertEqual(result["input_keys"], [])
            self.assertEqual(result["input_buttons"], [])
        self.assertFalse(is_cutscene_or_stream_state({"physical_state": "on_ground"}))
        action = {"type": "walk", "keys": ["w"]}
        self.assertIs(enforce_zero_input_guard({"physical_state": "on_ground"}, action), action)


if __name__ == "__main__":
    unittest.main()
