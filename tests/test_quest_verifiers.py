"""Offline unit tests for Phase 6 fail-closed gameplay verifiers."""
from __future__ import annotations

import unittest
import numpy as np
from PIL import Image

from uga.quest_verifiers import (
    BlueprintAcquireVerifier,
    CombatClearVerifier,
    ConfirmDialogDetector,
    GreenBannerVerifier,
)


class TestQuestVerifiers(unittest.TestCase):
    def test_green_banner_requires_two_consecutive_frames(self):
        verifier = GreenBannerVerifier(required_frames=2)
        dark = np.zeros((360, 640, 3), dtype=np.uint8)
        self.assertEqual(verifier.observe(dark)["status"], "FAIL")

        banner = np.zeros((360, 640, 3), dtype=np.uint8)
        banner[65:95, 180:460] = (70, 210, 110)
        self.assertEqual(verifier.observe(banner)["status"], "PENDING")
        self.assertEqual(verifier.observe(banner)["status"], "PASS")

    def test_combat_clear_verifier_is_fail_closed(self):
        v = CombatClearVerifier(required_clear_frames=2)
        self.assertEqual(v.observe(combat_active=False, world_hud=True)["status"], "FAIL")
        self.assertEqual(v.observe(combat_active=True, world_hud=True)["status"], "PENDING")
        self.assertEqual(
            v.observe(combat_active=False, world_hud=True, quest_text="拾取树心棱晶", expected_keywords=("棱晶",))["status"],
            "PENDING",
        )
        self.assertEqual(
            v.observe(combat_active=False, world_hud=True, quest_text="拾取树心棱晶", expected_keywords=("棱晶",))["status"],
            "PASS",
        )

    def test_blueprint_acquire_verifier(self):
        v = BlueprintAcquireVerifier(required_frames=2)
        self.assertEqual(v.observe(has_build_entry=False)["status"], "FAIL")
        self.assertEqual(v.observe(has_build_entry=True)["status"], "PENDING")
        self.assertEqual(v.observe(has_build_entry=True)["status"], "PASS")

    def test_confirm_dialog_detector_blocks_unmatched_items(self):
        img = Image.new("RGB", (640, 360), (20, 20, 20))
        det_ok = ConfirmDialogDetector(ocr_fn=lambda _im: [{"text": "交付 树心的棱晶 确认"}])
        res_ok = det_ok.inspect(img, expected_item_keywords=("树心的棱晶", "棱晶"))
        self.assertTrue(res_ok["safe_to_confirm"])

        det_bad = ConfirmDialogDetector(ocr_fn=lambda _im: [{"text": "交付 未知消耗品 确认"}])
        res_bad = det_bad.inspect(img, expected_item_keywords=("树心的棱晶",))
        self.assertFalse(res_bad["safe_to_confirm"])

        res_no_kw = det_ok.inspect(img, expected_item_keywords=())
        self.assertFalse(res_no_kw["safe_to_confirm"])


if __name__ == "__main__":
    unittest.main()
