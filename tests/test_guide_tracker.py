"""Unit tests for uga.guide_tracker (real-time minimap + layer + walkthrough localization)."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from PIL import Image

from uga.guide_tracker import GuideTracker, detect_minimap_heading, extract_minimap_features, shortest_turn_deg
from uga.qwen4_agent import Qwen4Client

BRIDGE_WAYPOINT = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-nb6gvkic\010-tp-07-arrived.jpg")
BRIDGE_UPPER = Path(r"F:\UGA\artifacts\live-check\live-054-on-bridge.jpg")
LOWER_MIRROR = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-nb6gvkic\024-glide-01.jpg")


class GuideTrackerTests(unittest.TestCase):
    def test_heading_detector_and_shortest_turn(self):
        patch = np.zeros((72, 72, 3), dtype=np.uint8)
        hsv = np.zeros((72, 72, 3), dtype=np.uint8)
        cv2 = __import__("cv2")
        # Cyan north-pointing triangle in the required central 28x28 crop.
        cv2.fillConvexPoly(hsv, np.array([[36, 26], [31, 42], [41, 42]], dtype=np.int32), (99, 220, 240))
        patch[:] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        heading = detect_minimap_heading(patch)
        self.assertIsNotNone(heading)
        self.assertLess(min(heading, 360 - heading), 20)
        self.assertAlmostEqual(shortest_turn_deg(350, 10), 20)
        self.assertAlmostEqual(shortest_turn_deg(10, 350), -20)

    def test_qwen4_client_initializes_guide_tracker_for_selected_route(self):
        unbound = Qwen4Client()
        self.assertIsNone(unbound.guide_tracker)
        self.assertTrue(unbound.route_controller.fallback_mode)
        client = Qwen4Client(route_path=Path(__file__).resolve().parents[1] / 'guides/routes/inexhaustible-rivers.route.json')
        self.assertIsNotNone(client.guide_tracker)
        self.assertGreater(len(client.guide_tracker.entries), 50)

    def test_minimap_localization_and_layer_brightness(self):
        gt = GuideTracker()
        self.assertGreater(len(gt.entries), 50)

        if BRIDGE_WAYPOINT.is_file():
            gt._last_step_idx = None
            res = gt.localize(Image.open(BRIDGE_WAYPOINT), quest_text="利用荧光的束流激活台座", distance_m=79)
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(res["confidence"], 0.75)
            self.assertIn("匹配攻略节点=", res["guide_card"])
            self.assertIn("分层=", res["guide_card"])

        if BRIDGE_UPPER.is_file() and BRIDGE_WAYPOINT.is_file():
            f_low = extract_minimap_features(Image.open(BRIDGE_WAYPOINT), source="live")
            f_up = extract_minimap_features(Image.open(BRIDGE_UPPER), source="live")
            self.assertTrue(f_low["valid"] and f_up["valid"])
            # Layer brightness difference between darker waypoint layer and brighter upper hall layer
            self.assertGreater(f_up["mean_v"], f_low["mean_v"] + 15.0)

        if LOWER_MIRROR.is_file():
            gt._last_step_idx = None
            res = gt.localize(Image.open(LOWER_MIRROR), quest_text="利用荧光的束流激活台座")
            self.assertTrue(res["ok"])
            self.assertTrue(res["in_quest_ring"])
            self.assertEqual(res["step_id"], "V1-037")

    def test_upper_bridge_hint_changes_at_distance_boundaries(self):
        landing = Path(r"F:\UGA\artifacts\manual-walk\40-anchor-landed.jpg")
        if not landing.is_file():
            self.skipTest("Manual landing frame unavailable")
        tracker = GuideTracker()
        with Image.open(landing) as image:
            for distance, hint in (
                (None, "小的蓝色任务追踪点"), (76, "小的蓝色任务追踪点"),
                (75, "已在西向石桥/廊道上"), (25, "已在西向石桥/廊道上"),
                (24, "已近尖塔/宽石阶"), (0, "已近尖塔/宽石阶"),
            ):
                with self.subTest(distance=distance):
                    tracker._last_step_idx = None
                    loc = tracker.localize(image, quest_text="利用荧光的束流激活台座", distance_m=distance)
                    self.assertEqual(loc["step_id"], "V1-030")
                    self.assertIn(hint, loc["guide_card"])
                    self.assertNotIn("左转90°", loc["guide_card"])

    def test_manual_walk_landing_never_routes_down_to_water_hall(self):
        tracker = GuideTracker()
        landing = Path(r"F:\UGA\artifacts\manual-walk\40-anchor-landed.jpg")
        mirror = Path(r"F:\UGA\artifacts\manual-walk\87-mirror-close.jpg")
        if landing.is_file():
            loc = tracker.localize(Image.open(landing), quest_text="利用「荧光的束流」激活台座", distance_m=79)
            self.assertTrue(loc["ok"])
            self.assertEqual(loc["step_id"], "V1-030")
            self.assertIn("小的蓝色任务追踪点", loc["guide_card"])
            self.assertNotIn("下到大厅中央水浅的平台", loc["guide_card"])
            self.assertIn("target_heading_deg", loc)
            self.assertIn("off_track", loc)
            self.assertFalse(loc["off_track"])
            self.assertTrue(loc["matched_frame_abs"])
            self.assertTrue(loc["lookahead_frame_abs"])
        if mirror.is_file():
            loc2 = tracker.localize(Image.open(mirror), quest_text="利用「荧光的束流」激活台座", distance_m=3)
            self.assertTrue(loc2["ok"])
            self.assertEqual(loc2["step_id"], "V1-031")

    def test_heading_only_reported_when_fresh(self):
        tracker = GuideTracker()
        frame = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-_4zugozf\021-before.jpg")
        if not frame.is_file():
            self.skipTest("Live oscillation frame unavailable")
        with Image.open(frame) as image:
            tracker._last_match_idx = None
            stale = tracker.localize(image, quest_text="利用「荧光的束流」激活台座",
                                     distance_m=75, heading_fresh=False)
            self.assertIsNone(stale["heading_deg"])
            self.assertNotIn("轨迹前瞻航向", stale["guide_card"])
            tracker._last_match_idx = None
            fresh = tracker.localize(image, quest_text="利用「荧光的束流」激活台座",
                                     distance_m=75)
            self.assertIsNotNone(fresh["heading_deg"])

    def test_anchor_hysteresis_keeps_previous_match(self):
        tracker = GuideTracker()
        first_frame = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-_4zugozf\021-before.jpg")
        next_frame = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-_4zugozf\026-before.jpg")
        if not (first_frame.is_file() and next_frame.is_file()):
            self.skipTest("Live oscillation frames unavailable")
        with Image.open(first_frame) as image:
            first = tracker.localize(image, quest_text="利用「荧光的束流」激活台座", distance_m=75)
        matched_idx = tracker._last_match_idx
        target_heading = first["target_heading_deg"]
        with Image.open(next_frame) as image:
            second = tracker.localize(image, quest_text="利用「荧光的束流」激活台座", distance_m=75)
        self.assertEqual(tracker._last_match_idx, matched_idx)
        self.assertEqual(second["target_heading_deg"], target_heading)

    def test_windowed_localization_and_off_track_detection(self):
        tracker = GuideTracker()
        wrong_anchor = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-abxv6a_b\001-before.jpg")
        if not wrong_anchor.is_file():
            self.skipTest("Wrong-anchor frame unavailable")
        with Image.open(wrong_anchor) as image:
            loc = tracker.localize(
                image,
                quest_text="利用「荧光的束流」激活台座",
                distance_m=236,
                allowed_step_ids=("V1-030", "V1-031"),
            )
            self.assertTrue(loc["ok"])
            self.assertIn(loc["step_id"], {"V1-030", "V1-031"})
            self.assertTrue(loc["off_track"])
            self.assertIn("偏离预警", loc["guide_card"])


if __name__ == "__main__":
    unittest.main()
