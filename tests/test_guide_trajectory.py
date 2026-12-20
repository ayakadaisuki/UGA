import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from uga.guide_trajectory import (estimate_minimap_shift, load_or_build_trajectory,
                                  match_path_anchor, shift_to_compass_deg)
from uga.guide_tracker import (LIVE_MINIMAP_GEOM, VIDEO_ZOOM_MINIMAP_GEOM,
                               _crop_minimap_rgb, extract_minimap_features)
from uga.follow_guide import load_follow_guide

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

    def test_path_hint_requires_distinct_nearby_terrain_and_fresh_direction(self):
        gray = np.random.default_rng(17).integers(0, 255, (72, 72), dtype=np.uint8)
        live = dict(valid=True, mean_v=130, std_v=26, gray72=gray, heading_deg=350, heading_confidence=.7)
        ref = {'path_hint': 'stairs', 'path_bearing': 12, 'role': 'navigation-reference', 'timestamp': '16:13'}
        anchors = [(2, ref, live)]
        self.assertNotIn('turn_error_deg', match_path_anchor(live, anchors))
        matched = match_path_anchor(live, anchors, forward_fresh=True)
        self.assertEqual(matched['turn_error_deg'], 22)
        self.assertEqual(matched['reference_index'], 2)
        self.assertEqual(matched['timestamp'], '16:13')
        self.assertFalse(matched['arrival_candidate'])
        self.assertNotIn('video_marker', matched)
        ref['video_marker'] = {'direction_only': True, 'arrow_dx_dy': [-15, -21]}
        self.assertEqual(match_path_anchor(live, anchors)['video_marker'], ref['video_marker'])
        self.assertNotIn('turn_error_deg', match_path_anchor(dict(live, heading_confidence=.3), anchors,
                                                             forward_fresh=True))
        for invalid in [dict(valid=False), dict(mean_v=155), dict(std_v=1),
                        dict(gray72=np.roll(gray, 5, axis=1)), dict(gray72=gray[::-1])]:
            self.assertIsNone(match_path_anchor(dict(live, **invalid), anchors))
        self.assertIsNone(match_path_anchor(live, anchors + [(3, dict(ref, role='arrival'), live)]))
        self.assertIsNone(match_path_anchor(live, []))

    def test_video_landmarks_in_simulated_client_layout_follow_time_order(self):
        from uga.mcp_server import _path_anchors

        guide = load_follow_guide(ROOT / 'guides/follow/inexhaustible-rivers.json')
        rows = guide.block('river-blueprint-stairs').references
        if any(not (ROOT / row['image']).is_file() for row in rows):
            self.skipTest('local video guide frames unavailable')
        anchors = _path_anchors(rows)
        sequence = [(3, '16:09'), (4, '16:11'), (0, '16:13'), (5, '16:15'), (1, '16:17'), (2, '16:19')]
        self.assertEqual(len(anchors), len(sequence))
        cx, cy, radius = LIVE_MINIMAP_GEOM
        for position, (index, timestamp) in enumerate(sequence):
            with self.subTest(timestamp=timestamp), Image.open(ROOT / rows[index]['image']) as source:
                # The video has an enlarged minimap. Simulate the client's crop after
                # resampling and changing the exposure, using its normal extraction path.
                video = ImageEnhance.Brightness(source.resize((1280, 720))).enhance(.97)
                minimap = Image.fromarray(_crop_minimap_rgb(video, VIDEO_ZOOM_MINIMAP_GEOM))
                frame = Image.new('RGB', (1152, 648))
                r = round(radius * frame.height)
                frame.paste(minimap.resize((2*r, 2*r)), (round(cx*frame.width)-r, round(cy*frame.height)-r))
                match = match_path_anchor(extract_minimap_features(frame), anchors)
                self.assertIsNotNone(match)
                self.assertEqual((match['reference_index'], match['timestamp']), (index, timestamp))
                self.assertEqual(match['reference_source'], 'video')
                self.assertGreater(match['ncc'], .95)
                if position == len(sequence) - 1:
                    self.assertTrue(match['arrival_candidate'])
                    self.assertNotIn('next_video_reference', match)
                else:
                    next_ref = match['next_video_reference']
                    self.assertEqual((next_ref['reference_index'], next_ref['timestamp']), sequence[position+1])

    def test_matched_path_anchor_carries_next_unique_timed_reference(self):
        gray = np.random.default_rng(19).integers(0, 255, (72, 72), dtype=np.uint8)
        live = dict(valid=True, mean_v=130, std_v=26, gray72=gray)
        current = {'path_hint': 'doorway', 'timestamp': '16:09'}
        next_ref = {'path_hint': 'board to stone road', 'timestamp': '16:11'}
        later = {'path_hint': 'stone corridor', 'timestamp': '16:13'}
        other = dict(live, gray72=np.random.default_rng(20).integers(0, 255, (72, 72), dtype=np.uint8))
        anchors = [(3, current, live), (8, next_ref, other), (0, later, other)]
        match = match_path_anchor(live, anchors)
        self.assertEqual(match['reference_index'], 3)
        self.assertEqual(match['reference_source'], 'video')
        self.assertEqual(match['next_video_reference'], {
            'reference_index': 8, 'timestamp': '16:11', 'hint': 'board to stone road'})
        for timestamp in ('0:16:09.0', '16:11.00'):
            duplicate = anchors + [(9, dict(next_ref, timestamp=timestamp), other)]
            self.assertNotIn('next_video_reference', match_path_anchor(live, duplicate))
        end = [(3, dict(current, role='arrival'), live), *anchors[1:]]
        self.assertNotIn('next_video_reference', match_path_anchor(live, end))
        invalid_terrain = [(3, current, live), (8, next_ref, dict(other, valid=False)), (0, later, other)]
        self.assertEqual(match_path_anchor(live, invalid_terrain)['next_video_reference']['reference_index'], 0)
        tied_later = anchors + [(9, dict(later), other)]
        self.assertEqual(match_path_anchor(live, tied_later)['next_video_reference']['reference_index'], 8)
        invalid = [(3, dict(current, timestamp='16:99'), live), (8, next_ref, other)]
        self.assertIsNone(match_path_anchor(live, invalid))

    def test_invalid_video_timestamp_is_not_loaded_as_a_video_anchor(self):
        from uga.mcp_server import _path_anchors

        row = {'image': 'tests/fixtures/route_safety/main_bridge_068.jpg', 'path_hint': 'bridge'}
        for invalid in ('16:99', '1:60:00', '', False, 0, None):
            with self.subTest(timestamp=invalid):
                self.assertEqual(_path_anchors([dict(row, timestamp=invalid)]), [])
        self.assertEqual(len(_path_anchors([row])), 1)

    def test_real_live_history_frames_match_the_declared_route_anchors(self):
        from uga.mcp_server import _path_anchors

        guide = load_follow_guide(ROOT / 'guides/follow/inexhaustible-rivers.json')
        rows = guide.block('river-upper-79m-start').references
        fixtures = {0: 'ledge_reference_041', 1: 'ledge_reference_043', 8: 'main_bridge_068'}
        # Keep original guide indices even on a machine without the raw runs.
        local = [dict(ref, image=f'tests/fixtures/route_safety/{fixtures[i]}.jpg') if i in fixtures else {}
                 for i, ref in enumerate(rows)]
        anchors = _path_anchors(local)
        expected = {
            'ledge_qoder_v3': (1, .90),
            'ledge_qoder_v5_still': (1, .89),
            'ledge_qoder_v6_glow': (1, .89),
            'ledge_qoder_v7_d': (1, .89),
            'ledge_qoder_v7_w': (1, .89),
            'main_bridge_068': (8, .99),
        }
        for name, (index, minimum) in expected.items():
            path = ROOT / 'tests/fixtures/route_safety' / f'{name}.jpg'
            with self.subTest(frame=name), Image.open(path) as image:
                match = match_path_anchor(extract_minimap_features(image.convert('RGB')), anchors)
                self.assertIsNotNone(match)
                self.assertEqual(match['reference_index'], index, match)
                self.assertGreaterEqual(match['ncc'], minimum, match)
                self.assertEqual(match['reference_source'], 'live')
                self.assertNotIn('next_video_reference', match)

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
