import json
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

_HAS_PILLOW = find_spec("PIL") is not None
if _HAS_PILLOW:
    from PIL import Image, ImageDraw

from uga.actions import Controls, candidate_actions, run_action
from uga.movement import InputReceipt, KeyLayout, MoveStatus
from uga.session import MinimapTranslationTracker, _compare, minimap_displacement, step
from uga.windows import WindowRef


@skipUnless(_HAS_PILLOW, "optional Pillow dependency absent")
class SessionTests(TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.run_dir = Path(self.temp)
        self.target = WindowRef(1234, 1234)
        self.controls = Controls()
        self.frame = Image.new("RGB", (120, 80), "skyblue")
        ImageDraw.Draw(self.frame).rectangle((0, 42, 119, 79), fill="darkgreen")
        self.next_frame = self.frame.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        self.executor = Mock()
        self.executor.execute_input.return_value = InputReceipt(MoveStatus.SENT, "w", 200, 200)

    def test_action_catalogue_maps_semantics_without_arbitrary_input(self):
        self.assertEqual(run_action("move_left", Controls(KeyLayout.ARROWS, "e")).control, "left")
        self.assertEqual(run_action("interact", Controls(interact_key="e")).control, "e")
        self.assertEqual(run_action("attack", self.controls).control, "mouse_left")
        self.assertEqual(run_action("jump", self.controls).control, "space")
        self.assertEqual(run_action("wait", self.controls).control, "none")
        self.assertNotIn("attack", [a["id"] for a in candidate_actions()])
        with self.assertRaises(ValueError):
            run_action("ctrl+w", self.controls)

    def test_live_cycle_only_once_and_never_claims_semantic_success(self):
        capture = Mock(side_effect=[self.frame, self.next_frame])
        with patch("uga.session.sleep"):
            report = step(self.target, self.run_dir, self.controls, action_id="move_forward",
                          executor=self.executor, capture=capture)
        self.executor.execute_input.assert_called_once_with("w", 200, cancel=None)
        self.assertEqual(capture.call_count, 2)
        self.assertEqual(report["verification"]["visual_delta"], "changed")
        self.assertEqual(report["verification"]["effect"], "unknown")
        self.assertTrue(all((self.run_dir / name).is_file() for name in ("before.png", "after.png", "report.json")))

    def test_settled_translation_requires_a_confident_match(self):
        for translated, ncc in ((False, 0.98), (True, 0.42), (True, 0.96)):
            with self.subTest(translated=translated, ncc=ncc), patch("uga.session._compare", return_value={
                    "player_translated": translated, "minimap_match_ncc": ncc, "minimap_shift_px": [2, 0]}):
                evidence = minimap_displacement(self.frame, self.next_frame)
                self.assertEqual(bool(evidence), translated and ncc >= 0.5)

    def test_model_is_only_a_proposal(self):
        plan = Mock(return_value={"action_id": "jump", "scene": "terrain", "reason": "test"})
        report = step(self.target, self.run_dir, self.controls, planner=plan, capture=lambda _: self.frame)
        self.assertEqual(report["decision"]["source"], "local_model")
        self.assertEqual(report["environment"]["source"], "unverified_model_description")
        self.assertEqual(report["execution"]["status"], "preview")
        with self.assertRaises(ValueError):
            step(self.target, self.run_dir, self.controls, planner=plan, executor=self.executor)
        self.executor.execute_input.assert_not_called()

    def test_observation_reaches_the_validated_model_adapter_as_png(self):
        from uga.planner import plan_local

        def fake_post(port, body, _timeout):
            self.assertEqual(port, 1234)
            request = json.loads(body)
            parts = request["messages"][1]["content"]
            self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertIn("jump", [a["id"] for a in json.loads(parts[0]["text"])["candidates"]])
            return json.dumps({"choices": [{"message": {"content": '{"action_id":"jump","scene":"terrain"}'}}]}).encode()

        with patch("uga.planner._post", side_effect=fake_post) as post:
            report = step(self.target, self.run_dir, self.controls, capture=lambda _: self.frame,
                          planner=lambda png, candidates: plan_local(
                              "http://127.0.0.1:1234/v1", "test-vision", "Describe the scene", png, candidates))
        post.assert_called_once()
        self.assertEqual(report["decision"]["action_id"], "jump")
        self.assertEqual(report["execution"]["status"], "preview")

    def test_model_cannot_select_unlisted_attack(self):
        report = step(self.target, self.run_dir, self.controls, capture=lambda _: self.frame,
                      planner=lambda *_: {"action_id": "attack"})
        self.assertIn("not available", report["error"])
        self.assertIsNone(report["execution"])

    def test_unusable_or_stale_frame_blocks_live_input(self):
        black = Image.new("RGB", (120, 80), "black")
        report = step(self.target, self.run_dir, self.controls, action_id="jump",
                      executor=self.executor, capture=lambda _: black)
        self.assertEqual(report["blocked"], "unusable_frame")
        with patch("uga.session.monotonic", side_effect=[10.0, 13.5]):
            report = step(self.target, self.run_dir, self.controls, action_id="jump",
                          executor=self.executor, capture=lambda _: self.frame)
        self.assertEqual(report["blocked"], "stale_frame")
        self.executor.execute_input.assert_not_called()

    def test_potentially_unavailable_model_does_not_receive_unusable_screenshot(self):
        planner = Mock()
        report = step(self.target, self.run_dir, self.controls, planner=planner,
                      capture=lambda _: Image.new("RGB", (120, 80), "black"))
        planner.assert_not_called()
        self.assertEqual(report["decision"]["action_id"], "wait")

    def test_failed_followup_capture_does_not_repeat_input(self):
        capture = Mock(side_effect=[self.frame, RuntimeError("capture failed")])
        with patch("uga.session.sleep"):
            report = step(self.target, self.run_dir, self.controls, action_id="move_forward",
                          executor=self.executor, capture=capture)
        self.executor.execute_input.assert_called_once()
        self.assertEqual(report["verification"]["error"], "capture failed")
        self.assertEqual(report["execution"]["status"], "sent")


class MinimapTranslationTrackerTests(TestCase):
    def test_subthreshold_steps_accumulate_to_translation(self):
        tracker = MinimapTranslationTracker()
        delta = {"camera_whip": False, "player_translated": False,
                 "minimap_match_shift_px": [1.0, 0.0], "minimap_match_ncc": 0.9}
        self.assertIsNone(tracker.observe(delta))
        self.assertTrue(tracker.last_confident_motion)
        evidence = tracker.observe(delta)
        self.assertEqual(evidence["mode"], "accumulated_forward_minimap_match")
        self.assertEqual(evidence["shift_px"], [2.0, 0.0])

    def test_zero_matches_are_explicit_and_clear_old_micro_shifts(self):
        tracker = MinimapTranslationTracker()
        tracker.observe({"minimap_match_shift_px": [1.0, 0.0], "minimap_match_ncc": 0.9})
        zero = {"minimap_match_shift_px": [0.0, 0.0], "minimap_match_ncc": 0.9}
        tracker.observe(zero)
        self.assertTrue(tracker.last_confident_zero)
        tracker.observe(zero)
        self.assertEqual(tracker.shifts, [])
        self.assertEqual(tracker.zero_observations, 2)

    def test_camera_change_and_low_confidence_reset_the_window(self):
        tracker = MinimapTranslationTracker()
        tracker.observe({"minimap_match_shift_px": [1.0, 0.0], "minimap_match_ncc": 0.9})
        tracker.observe({"camera_whip": True, "minimap_match_shift_px": [1.0, 0.0],
                         "minimap_match_ncc": 0.9})
        self.assertEqual(tracker.shifts, [])
        tracker.observe({"minimap_match_shift_px": [1.0, 0.0], "minimap_match_ncc": 0.9})
        tracker.observe({"minimap_match_shift_px": [1.0, 0.0], "minimap_match_ncc": 0.4})
        self.assertEqual(tracker.shifts, [])

    def test_opposite_micro_shifts_do_not_claim_translation(self):
        tracker = MinimapTranslationTracker()
        self.assertIsNone(tracker.observe({"minimap_match_shift_px": [1.0, 0.0],
                                           "minimap_match_ncc": 0.9}))
        self.assertIsNone(tracker.observe({"minimap_match_shift_px": [-1.0, 0.0],
                                           "minimap_match_ncc": 0.9}))


    def test_single_zero_between_consistent_steps_keeps_evidence(self):
        tracker = MinimapTranslationTracker()
        one = {"minimap_match_shift_px": [1, 0], "minimap_match_ncc": 0.91}
        self.assertIsNone(tracker.observe(one))
        self.assertIsNone(tracker.observe({**one, "minimap_match_shift_px": [0, 0]}))
        self.assertEqual(tracker.observe(one)["shift_px"], [2, 0])
        self.assertIsNone(tracker.observe(one))


@skipUnless(_HAS_PILLOW and find_spec("numpy") is not None, "optional image dependencies absent")
class CompareTests(TestCase):
    @staticmethod
    def _world_frame(*, shift=(0, 0), turned=False, background=(25, 30, 35)):
        import numpy as np

        width, height = 1280, 720
        cx, cy = round(0.0881 * width), round(0.1134 * height)
        radius = round(0.046 * width)
        rng = np.random.default_rng(472)
        terrain = Image.fromarray(rng.integers(35, 210, (64, 64), dtype=np.uint8))
        terrain = np.asarray(terrain.resize((256, 256), Image.Resampling.BICUBIC))
        yy, xx = np.mgrid[:height, :width]
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        rgb[:] = background
        dx, dy = shift
        values = terrain[yy[disk] - cy + 128 - dy, xx[disk] - cx + 128 - dx]
        rgb[disk] = values[:, None]
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        arrow = ([(cx + 8, cy), (cx - 5, cy - 5), (cx - 2, cy), (cx - 5, cy + 5)]
                 if turned else [(cx, cy - 8), (cx - 5, cy + 5), (cx, cy + 2), (cx + 5, cy + 5)])
        draw.polygon(arrow, fill=(80, 220, 245))
        x0, x1 = int(width * 0.424), int(width * 0.576)
        y0, y1 = int(height * 0.933), int(height * 0.939)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(40, 45, 50))
        draw.rectangle((x0, y0, x0 + int((x1 - x0) * 0.32) - 1, y1 - 1),
                       fill=(145, 225, 55))
        return image

    def test_close_avatar_animation_with_static_scenery_is_not_camera_whip(self):
        before = self._world_frame()
        after = before.copy()
        ImageDraw.Draw(after).rectangle((410, 0, 870, 630), fill=(190, 182, 236))
        result = _compare(before, after)
        self.assertGreater(result["changed_fraction"], 0.28)
        self.assertFalse(result["camera_whip"])
        self.assertFalse(result["player_translated"])

    def test_arrow_rotation_and_large_scene_change_are_camera_whip(self):
        from uga.observation import inspect_hud

        before = self._world_frame()
        after = self._world_frame(turned=True, background=(200, 205, 210))
        for frame in (before, after):
            self.assertEqual(inspect_hud(frame)["ui_mode"], "world_gameplay")
        result = _compare(before, after)
        self.assertFalse(result["player_translated"])
        self.assertTrue(result["camera_whip"])
        self.assertEqual(result["minimap_shift_px"], [0.0, 0.0])

    def test_minimap_terrain_translation_is_detected(self):
        from uga.observation import inspect_hud

        before = self._world_frame()
        after = self._world_frame(shift=(6, -4))
        for frame in (before, after):
            self.assertTrue(inspect_hud(frame)["minimap_present"])
        result = _compare(before, after)
        self.assertTrue(result["player_translated"])
        self.assertFalse(result["camera_whip"])
        self.assertGreaterEqual(result["minimap_match_ncc"], 0.35)
        self.assertEqual(result["minimap_shift_px"], result["minimap_match_shift_px"])
        # Reported pixels belong to the normalized 96x96 minimap patch.
        scale = 96 / (2 * 0.046 * before.width)
        self.assertAlmostEqual(result["minimap_shift_px"][0], 6 * scale, delta=1)
        self.assertAlmostEqual(result["minimap_shift_px"][1], -4 * scale, delta=1)

    def test_subthreshold_minimap_match_is_reported_without_claiming_translation(self):
        from uga.observation import inspect_hud

        before = self._world_frame()
        after = self._world_frame(shift=(1, 0))
        for frame in (before, after):
            self.assertTrue(inspect_hud(frame)["minimap_present"])
        result = _compare(before, after)
        self.assertGreaterEqual(result["minimap_match_ncc"], 0.35)
        self.assertGreater(sum(value * value for value in result["minimap_match_shift_px"]), 0)
        self.assertLess(sum(value * value for value in result["minimap_match_shift_px"]), 1.8 ** 2)
        self.assertFalse(result["player_translated"])

    def test_two_matching_frames_confirm_small_shift_without_camera_false_positive(self):
        before = self._world_frame()
        walk = self._world_frame(shift=(1, -1))
        self.assertIsNone(minimap_displacement(before, walk))
        self.assertIsNone(minimap_displacement(before, walk, previous=before))
        self.assertIsNone(minimap_displacement(before, walk, previous=self._world_frame(shift=(-1, 1))))
        evidence = minimap_displacement(before, walk, previous=walk.copy())
        self.assertEqual(evidence["mode"], "confirmed_micro_shift")
        for after in (self._world_frame(turned=True), self._world_frame(turned=True, shift=(1, -1),
                      background=(200, 205, 210))):
            self.assertIsNone(minimap_displacement(before, after, previous=after.copy()))

    def test_legacy_visual_metrics_and_size_change_defaults_are_preserved(self):
        before = Image.new("RGB", (120, 80), "black")
        after = Image.new("RGB", (120, 80), "white")
        self.assertEqual(_compare(before, after), {
            "visual_delta": "changed", "mean_luma_delta": 255.0, "changed_fraction": 1.0,
            "effect": "unknown", "minimap_shift_px": [0.0, 0.0],
            "player_translated": False, "camera_whip": True,
            "minimap_match_shift_px": [0.0, 0.0], "minimap_match_ncc": None,
        })
        self.assertEqual(_compare(before, Image.new("RGB", (100, 60))), {
            "visual_delta": "size_changed", "effect": "unknown",
            "minimap_shift_px": [0.0, 0.0], "player_translated": False, "camera_whip": False,
            "minimap_match_shift_px": [0.0, 0.0], "minimap_match_ncc": None,
        })
