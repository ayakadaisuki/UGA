"""P28 camera/character heading readers checked against real saved frames."""

from pathlib import Path
import json
import math
from unittest import TestCase, skipUnless

from PIL import Image

from uga.p28_heading import measure_avatar, measure_heading

ROOT = Path(__file__).resolve().parents[1]
YAW = ROOT / 'artifacts/p28-navigation/yaw-probe'
FORWARD = ROOT / 'artifacts/p28-navigation/forward-probe'
F043 = ROOT / 'artifacts/video/frames/f043.jpg'
RECEIPT = FORWARD / 'receipt.json'


def angle_error(left, right):
    return abs((float(left) - float(right) + 180.0) % 360.0 - 180.0)


class CameraApiTests(TestCase):
    def test_heading_has_a_conservative_unknown_result(self):
        image = Image.new('RGB', (1920, 1080), (0, 0, 0))
        result = measure_heading(image, rotation_deg=25)
        self.assertIsNone(result['deg'])
        self.assertEqual(result['source'], 'camera_cone_unverified')
        self.assertEqual(result['confidence'], 0.0)
        self.assertEqual(result['rotation_deg'], 25.0)
        self.assertIn('not camera-heading substitutes', result['reason'])

    def test_nonfinite_rotation_does_not_leak_into_result(self):
        result = measure_heading(Image.new('RGB', (1920, 1080)), rotation_deg=float('nan'))
        self.assertIsNone(result['deg'])
        self.assertIsNone(result['rotation_deg'])


@skipUnless(YAW.is_dir() and FORWARD.is_dir() and RECEIPT.is_file(),
            'saved P28 heading evidence is not in this checkout')
class RecordedHeadingEvidenceTests(TestCase):
    def test_avatar_arrow_is_stable_under_camera_only_turns(self):
        names = ('0-0.png', '1-160.png', '2-160.png', '3--320.png')
        rows = [measure_avatar(YAW / name) for name in names]
        for row in rows:
            self.assertIsNotNone(row['deg'])
            self.assertEqual(row['source'], 'avatar_arrow')
            self.assertEqual(row['role'], 'avatar_not_camera')
            self.assertGreater(row['confidence'], 0.55)
        angles = [row['deg'] for row in rows]
        self.assertLess(max(angle_error(a, angles[0]) for a in angles[1:]), 1.0)
        self.assertAlmostEqual(angles[0], 28.0, delta=3.0)

    def test_camera_heading_refuses_to_copy_the_static_arrow(self):
        for path in (YAW / '0-0.png', YAW / '1-160.png', YAW / '2-160.png',
                     FORWARD / '0-turned.png', FORWARD / '1-turned.png'):
            avatar = measure_avatar(path)
            camera = measure_heading(path)
            self.assertIsNotNone(avatar['deg'])
            self.assertIsNone(camera['deg'])
            self.assertNotEqual(camera['source'], avatar['source'])
            self.assertEqual(camera['confidence'], 0.0)

    def test_arrow_moves_with_avatar_after_w_not_with_camera_only_turn(self):
        with RECEIPT.open('r', encoding='utf-8') as stream:
            receipt = json.load(stream)
        expected = [row['forward_bearing'] for row in receipt['rows']]
        for index, bearing in enumerate(expected):
            before = measure_avatar(FORWARD / f'{index}-before.png')
            turned = measure_avatar(FORWARD / f'{index}-turned.png')
            after = measure_avatar(FORWARD / f'{index}-after.png')
            # Camera-only view changes leave the avatar glyph essentially fixed.
            self.assertLess(angle_error(before['deg'], turned['deg']), 1.0)
            # After W, the character arrow faces approximately along the observed
            # 380-ms motion vector. This validates the arrow reader, not camera yaw.
            self.assertLess(angle_error(after['deg'], bearing), 6.0)
            # The camera API continues to abstain even where displacement exists.
            self.assertIsNone(measure_heading(FORWARD / f'{index}-after.png')['deg'])

    def test_rotation_correction_is_clockwise_and_normalized(self):
        base = measure_avatar(YAW / '0-0.png')
        rotated = measure_avatar(YAW / '0-0.png', rotation_deg=90.0)
        self.assertAlmostEqual(rotated['deg'], (base['deg'] + 90.0) % 360.0, places=2)
        self.assertEqual(rotated['rotation_deg'], 90.0)

    def test_empty_frame_is_rejected_for_avatar_but_not_as_a_camera_guess(self):
        blank = Image.new('RGB', (1920, 1080), (20, 30, 40))
        avatar = measure_avatar(blank)
        camera = measure_heading(blank)
        self.assertIsNone(avatar['deg'])
        self.assertEqual(avatar['source'], 'avatar_arrow_unavailable')
        self.assertIsNone(camera['deg'])
        self.assertEqual(camera['source'], 'camera_cone_unverified')

    def test_f043_reference_geometry_is_supported(self):
        if not F043.is_file():
            self.skipTest('f043 reference frame is absent')
        row = measure_avatar(F043)
        self.assertIsNotNone(row['deg'])
        self.assertEqual(row['source'], 'avatar_arrow')
        self.assertEqual(row['center_px'], [113.0, 105.0])
        self.assertAlmostEqual(row['deg'], 267.2, delta=10.0)


class SwallowTailRegressionTests(TestCase):
    def test_waypoint_overlap_and_windowed_frames_avoid_120_deg_wing_flips(self):
        run = ROOT / 'artifacts/qwen4-quest-runs/qwen4-06h1gqxg'
        if not (run / '004-before.jpg').is_file():
            self.skipTest('Round 13 frames absent')
        r2 = measure_avatar(run / '002-before.jpg')
        r3 = measure_avatar(run / '003-before.jpg')
        r4 = measure_avatar(run / '004-before.jpg')
        r6 = measure_avatar(run / '006-before.jpg')
        for row in (r2, r3, r4, r6):
            self.assertIsNotNone(row['deg'], row)
            self.assertGreater(row['confidence'], 0.55, row)
        self.assertLess(angle_error(r2['deg'], 280.0), 8.0)
        self.assertLess(angle_error(r2['deg'], r3['deg']), 2.0)
        self.assertLess(angle_error(r4['deg'], 248.0), 8.0)
        self.assertLess(angle_error(r6['deg'], 292.0), 8.0)
        blank = measure_avatar(Image.new('RGB', (1920, 1080), (20, 30, 40)))
        self.assertIsNone(blank['deg'])


if __name__ == '__main__':
    import unittest
    unittest.main()
