import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from uga.guide_trajectory import estimate_minimap_shift, load_or_build_trajectory, shift_to_compass_deg

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis"


class GuideTrajectoryTests(unittest.TestCase):
    def test_compass_and_synthetic_shifts(self):
        for (sx, sy), expected in [((0, 5), 0), ((-5, 0), 90), ((0, -5), 180), ((5, 0), 270)]:
            self.assertAlmostEqual(shift_to_compass_deg(sx, sy), expected)
        rng = np.random.default_rng(17)
        prev = rng.integers(0, 255, (72, 72), dtype=np.uint8)
        for (dx, dy), expected in [((0, 5), 0), ((-5, 0), 90), ((0, -5), 180), ((5, 0), 270)]:
            nxt = np.zeros_like(prev)
            # Place prior core with the expected terrain translation.
            core = prev[10:62, 10:62]
            x, y = 10 + dx, 10 + dy
            nxt[y:y+52, x:x+52] = core
            sx, sy, corr = estimate_minimap_shift(prev, nxt)
            self.assertGreater(corr, .99)
            self.assertAlmostEqual(shift_to_compass_deg(sx, sy), expected, delta=1)

    def test_build_and_reload_dense_cache(self):
        if not (ANALYSIS / "steps.jsonl").is_file():
            self.skipTest("walkthrough analysis fixture unavailable")
        rows = load_or_build_trajectory(ANALYSIS, min_step_index=30)
        self.assertGreater(len(rows), 67)
        self.assertTrue(any(r["lookahead_heading_deg"] is not None for r in rows))
        cached = load_or_build_trajectory(ANALYSIS, min_step_index=30)
        self.assertEqual(len(rows), len(cached))
        self.assertEqual([r["frame_path"] for r in rows], [r["frame_path"] for r in cached])
        self.assertTrue((ANALYSIS / "trajectory_index.json").is_file())
        self.assertTrue((ANALYSIS / "trajectory_index.npz").is_file())

    def test_route_schema_and_reference_files(self):
        route_path = ROOT / "guides/routes/inexhaustible-rivers.route.json"
        route = json.loads(route_path.read_text(encoding="utf-8"))
        self.assertEqual(len(route["stages"]), 13)
        for stage in route["stages"]:
            self.assertIn("id", stage); self.assertIn("type", stage); self.assertIn("instruction", stage)
            self.assertLessEqual(len(stage["instruction"]), 140)
            self.assertTrue((ANALYSIS / stage["ref_frame"]).is_file(), stage["ref_frame"])


if __name__ == "__main__":
    unittest.main()
