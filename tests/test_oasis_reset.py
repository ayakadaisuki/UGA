import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from uga.oasis_reset import reset


class OasisResetCalibrationTests(unittest.TestCase):
    def test_recovered_map_click_uses_affine_target_and_keeps_all_ui_checks(self):
        frame = Image.new('RGB', (1920, 1080), 'gray')
        landing = SimpleNamespace(offset=(0.0, 0.0), as_dict=lambda: {'offset': [0.0, 0.0]})
        locator = Mock()
        locator.fix.return_value = landing
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        anchor = {'score': .109, 'coverage': .109, 'inliers': 516,
                  'mutual_matches': 778, 'inlier_ratio': .663,
                  'span': [540.9, 363.5], 'residual_px': .39, 'scale': 2.3945,
                  'rotation_deg': 0.0, 'xy': [982.0, 541.9], 'matrix': [[1, 0, 0], [0, 1, 0]]}
        config = {'reference_geometry': [1920, 1080], 'travel_limit_px': 60,
                  'start_tolerance_px': 3.2}
        with tempfile.TemporaryDirectory() as folder, \
                patch('uga.oasis_reset.terrain_anchor', return_value=anchor) as fit, \
                patch('uga.oasis_reset.stack_match', return_value=(.1, (700, 420))), \
                patch('uga.oasis_reset.scan', side_effect=[
                    (.97, (1437, 4)), (.96, (1516, 93)), (.95, (1520, 925))]) as check, \
                patch('uga.oasis_reset.time.sleep'):
            frames = iter([frame, frame, frame, frame, frame])
            receipt = reset(driver, lambda: next(frames), locator, config, Path(folder),
                            recover_map_scale=True)
            self.assertTrue(receipt['ok'], receipt)
            fit.assert_called_once()
            self.assertEqual(check.call_count, 3)
            self.assertEqual(driver.click_at.call_args_list[0].args, (982 / 1920, 542 / 1080))
            self.assertEqual(driver.click_at.call_args_list[1].args, (1575 / 1920, 945 / 1080))
            self.assertIn('oasis-terrain', json.dumps(receipt['ui']))
            self.assertEqual(receipt['landing']['offset'], [0.0, 0.0])
            self.assertEqual(driver.release_all.call_count, 2)

    def test_map_calibration_refusal_stops_before_any_click(self):
        frame = Image.new('RGB', (1920, 1080), 'gray')
        locator = Mock()
        locator.fix.return_value = SimpleNamespace(offset=(0.0, 0.0))
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        config = {'reference_geometry': [1920, 1080], 'travel_limit_px': 60,
                  'start_tolerance_px': 3.2}
        with tempfile.TemporaryDirectory() as folder, \
                patch('uga.oasis_reset.terrain_anchor', return_value=None), \
                patch('uga.oasis_reset.time.sleep'):
            receipt = reset(driver, lambda: frame, locator, config, Path(folder),
                            recover_map_scale=True)
        self.assertFalse(receipt['ok'])
        self.assertIn('scale-aware oasis terrain', receipt['reason'])
        driver.click_at.assert_not_called()
        self.assertEqual(driver.release_all.call_count, 2)


if __name__ == '__main__':
    unittest.main()
