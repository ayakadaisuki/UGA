from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from uga.follow_placement import placement_geometry

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "follow-validation-20261210"


def synthetic_scene(*, red: bool = False, preview: bool = True) -> np.ndarray:
    """A deterministic, fake RGB frame; no desktop or game access."""
    image = np.zeros((200, 240, 3), dtype=np.uint8)
    image[72:128, 86:154] = (20, 130, 240)  # blue device/target region
    if preview:
        image[22:42, 174:220] = (255, 220, 20)  # temporary-blueprint badge cue
    if red:
        image[75:125, 90:150] = (245, 35, 55)
    return image


class PlacementGeometryTests(unittest.TestCase):
    def test_hint_geometry_reports_signed_vertical_error_and_confidence(self):
        image = synthetic_scene()
        result = placement_geometry(image, target=(120, 100), beam=(20, 130, 220, 130))
        self.assertEqual(result["visual_state"], "blue_preview")
        self.assertEqual(result["vertical_error_px"], 30.0)
        self.assertEqual(result["offset_px"], [0.0, 30.0])
        self.assertFalse(result["within_tolerance"])
        self.assertEqual(result["advice"], "beam_below_target_remeasure_after_small_trial")
        self.assertEqual(result["geometry_confidence"], 1.0)
        self.assertFalse(result["confirmed_3d"])

    def test_signed_error_flips_when_beam_is_above(self):
        image = synthetic_scene()
        result = placement_geometry(image, target=(120, 100), beam=(20, 70, 220, 70))
        self.assertEqual(result["vertical_error_px"], -30.0)
        self.assertEqual(result["advice"], "beam_above_target_remeasure_after_small_trial")

    def test_red_invalid_and_placed_unverified_never_authorize_geometry(self):
        target, beam = (120, 100), (20, 100, 220, 100)
        invalid = placement_geometry(synthetic_scene(red=True), target=target, beam=beam)
        placed = placement_geometry(synthetic_scene(preview=False), target=target, beam=beam)
        self.assertEqual(invalid["visual_state"], "red_invalid")
        self.assertEqual(placed["visual_state"], "placed_unverified")
        self.assertFalse(invalid["geometry_confirmed"])
        self.assertFalse(placed["geometry_confirmed"])
        self.assertFalse(invalid["confirmed_3d"])
        self.assertFalse(placed["confirmed_3d"])

    def test_geometry_alignment_is_never_placement_authorization(self):
        result = placement_geometry(
            synthetic_scene(), target=(120, 100), beam=(20, 100, 220, 100)
        )
        self.assertTrue(result["within_tolerance"])
        self.assertTrue(result["geometry_confirmed"])
        self.assertFalse(result["placement_authorized"])
        self.assertTrue(result["requires_post_state_evidence"])
        self.assertFalse(result["confirmed_3d"])
        self.assertEqual(result["advice"], "2d_alignment_candidate_remeasure_not_3d_proof")

    def test_low_hint_confidence_keeps_alignment_advisory(self):
        result = placement_geometry(
            synthetic_scene(), target={"center": [120, 100], "confidence": 0.2},
            beam={"line": [20, 100, 220, 100]},
        )
        self.assertTrue(result["within_tolerance"])
        self.assertEqual(result["geometry_confidence"], 0.2)
        self.assertFalse(result["geometry_confirmed"])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            placement_geometry("not an image")
        with self.assertRaises(ValueError):
            placement_geometry(np.zeros((10, 10, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            placement_geometry(synthetic_scene(), tolerance_px=float("nan"))
        with self.assertRaises(ValueError):
            placement_geometry(synthetic_scene(), roi=(.8, .2, .1, .9))

    def test_archived_same_position_sequence_preserves_signed_trend(self):
        folder = ARTIFACTS / "surveys" / "scan-l6v9liy4"
        paths = [folder / f"{i:02d}.jpg" for i in (2, 3, 4, 5)]
        if not all(path.is_file() for path in paths):
            self.skipTest("archived calibration frames are unavailable")
        errors = [placement_geometry(Image.open(path))["vertical_error_px"] for path in paths]
        self.assertTrue(all(error is not None for error in errors))
        self.assertGreater(errors[0], 24)  # beam below the crystal
        self.assertGreater(errors[1], 0)
        self.assertLess(errors[2], 0)
        self.assertLess(errors[3], errors[2])  # subsequent pitch moves above

    def test_archived_red_previews_are_classified_invalid(self):
        paths = [
            ARTIFACTS / "surveys" / "scan-4hbhnv5w" / "02.jpg",
            ARTIFACTS / "surveys" / "scan-4hbhnv5w" / "05.jpg",
        ]
        if not all(path.is_file() for path in paths):
            self.skipTest("archived invalid-preview frames are unavailable")
        for path in paths:
            with self.subTest(path=path.name):
                result = placement_geometry(Image.open(path))
                self.assertEqual(result["visual_state"], "red_invalid")
                self.assertFalse(result["geometry_confirmed"])
                self.assertFalse(result["placement_authorized"])
                self.assertFalse(result["confirmed_3d"])

    def test_archived_post_placement_state_is_unverified_not_proof(self):
        path = ARTIFACTS / "placements" / "river-copy-one-build-blhn8371" / "after.jpg"
        if not path.is_file():
            self.skipTest("archived post-placement frame is unavailable")
        result = placement_geometry(Image.open(path))
        self.assertEqual(result["visual_state"], "placed_unverified")
        self.assertEqual(result["advice"], "placed_unverified_reobserve_downstream_evidence")
        self.assertFalse(result["geometry_confirmed"])
        self.assertFalse(result["placement_authorized"])
        self.assertFalse(result["confirmed_3d"])


if __name__ == "__main__":
    unittest.main()
