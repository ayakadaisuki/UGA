import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.measure_lumine_camera import _load, measure_yaw


def fan(heading):
    y, x = np.mgrid[:160, :200]
    bearing = np.degrees(np.arctan2(x - 111.5, 83.5 - y))
    radius = np.hypot(x - 111.5, y - 83.5)
    visible = (np.abs((bearing - heading + 180) % 360 - 180) < 45) & (radius < 50)
    frame = np.zeros((720, 1280), np.uint8)
    frame[:160, :200] = 80 + 40 * visible + (x // 6 + y // 7) % 2 * 50
    return frame


class MeasureYawTest(unittest.TestCase):
    def test_signed_wrap_and_arbitrary_angles(self):
        for delta in (-71, -17, -6.3, 8, 24, 39, 65):
            with self.subTest(delta=delta):
                result = measure_yaw(fan(310), fan(310 + delta))
                self.assertEqual(result['status'], 'estimated', result)
                self.assertAlmostEqual(result['yaw_deg'], delta, delta=1)

    def test_unresolved(self):
        for delta in (0, 1, 90, 130, 180):
            with self.subTest(delta=delta):
                self.assertIsNone(measure_yaw(fan(0), fan(delta))['yaw_deg'])

    def test_map_shift(self):
        self.assertIsNone(measure_yaw(fan(30), np.roll(fan(60), 5, axis=1))['yaw_deg'])

    def test_unsupported_hud_size(self):
        with self.assertRaises(ValueError):
            measure_yaw(fan(0), cv2.resize(fan(30), (640, 360)))

    def test_archived_world_pair_when_available(self):
        folder = Path(__file__).resolve().parents[1] / 'artifacts/lumine2-live/mcp-slzky65f'
        paths = [folder / f'view-{i:06}.jpg' for i in (3, 4, 5)]
        if not all(path.is_file() for path in paths):
            self.skipTest('local archive unavailable')
        before, after, idle = map(_load, paths)
        # Regression of the observed strips, not independent ground truth.
        self.assertAlmostEqual(measure_yaw(before, after)['yaw_deg'], -6.2, delta=0.5)
        self.assertIsNone(measure_yaw(after, idle)['yaw_deg'])

    def test_archived_combined_turn_when_available(self):
        folder = Path(__file__).resolve().parents[1] / 'artifacts/lumine2-live/mcp-ns3qjl9a'
        paths = [folder / f'view-{i:06}.jpg' for i in (2, 3)]
        if not all(path.is_file() for path in paths):
            self.skipTest('local archive unavailable')
        before, after = map(_load, paths)
        self.assertAlmostEqual(measure_yaw(before, after)['yaw_deg'], -77.75, delta=1)
        self.assertAlmostEqual(measure_yaw(after, before)['yaw_deg'], 77.75, delta=1)
