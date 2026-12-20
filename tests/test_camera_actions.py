import os
import unittest
from unittest.mock import patch

from uga.camera_actions import (CAMERA_ACTIONS, CAMERA_CODES, camera_calibration,
                                CAMERA_NO_TURN, camera_delta, camera_intent, camera_prompt,
                                camera_prompt_template, expand_camera_output)


def block(header):
    return f'<|thought_start|>look<|thought_end|><|action_start|>{header}<|action_sep|>W Shift<|action_sep|><|action_end|>\n'


class CameraTests(unittest.TestCase):
    def test_vocabulary_and_wire(self):
        names = {f'{d}_{a}' for d in ('up', 'down', 'left', 'right') for a in (1, 15, 30, 45, 90)}
        self.assertEqual(set(CAMERA_ACTIONS), names)
        self.assertEqual(len(set(CAMERA_CODES.values())), 20)
        for name, (x, y) in CAMERA_CODES.items():
            with self.subTest(name=name):
                self.assertIn(name, camera_prompt())
                raw = block(f'{name} +2')
                self.assertEqual(camera_intent(raw), name)
                dx, dy = camera_delta(name)
                self.assertEqual(expand_camera_output(raw), block(f'{dx} {dy} +2'))
                self.assertEqual(expand_camera_output(block(f'{name} 0')), block(f'{dx} {dy} 0'))

    def test_no_turn_does_not_change_other_fields(self):
        raw = block(f'  {CAMERA_NO_TURN} -1 ')
        self.assertIsNone(camera_intent(raw))
        self.assertEqual(expand_camera_output(raw), block('0 0 -1'))

    def test_free_values_are_not_named_choices(self):
        for header in ('-14 0 0', '15 30 0', 'left_14 0', 'right_1 left_15', 'up_1 3 0', 'left_1 0.1'):
            with self.subTest(header=header), self.assertRaises(ValueError):
                expand_camera_output(block(header))
        for name in (15, 'up_30.0', 'right_10', '0 1'):
            with self.assertRaises(ValueError):
                camera_delta(name)

    @patch.dict(os.environ, {}, clear=True)
    def test_profile_axes_and_evidence_independent(self):
        for profile in ('world', 'device'):
            self.assertEqual(camera_calibration(profile)['status'], 'unverified')
        world_x = camera_calibration()['x']
        self.assertEqual(world_x['degrees_per_count'], 0.05)
        self.assertEqual(world_x['source'], 'provisional_observation')
        self.assertFalse(world_x['verified'])
        os.environ.update(UGA_CAMERA_WORLD_X_DEG_PER_COUNT='0.05',
                          UGA_CAMERA_WORLD_X_DEG_PER_COUNT_EVIDENCE='world-x-test',
                          UGA_CAMERA_WORLD_Y_DEG_PER_COUNT='0.1',
                          UGA_CAMERA_DEVICE_X_DEG_PER_COUNT='0.2',
                          UGA_CAMERA_DEVICE_Y_DEG_PER_COUNT='0.25')
        self.assertTrue(camera_calibration()['x']['verified'])
        self.assertFalse(camera_calibration()['verified'])
        self.assertEqual(camera_delta('left_90'), (-1800, 0))
        self.assertEqual(camera_delta('right_15', 'device'), (75, 0))
        self.assertEqual(camera_delta('down_1'), (0, 10))
        self.assertEqual(camera_delta('up_30', 'device'), (0, -120))
        with self.assertRaises(ValueError):
            camera_delta('up_30', 'unknown')
        os.environ['UGA_CAMERA_DEVICE_Y_DEG_PER_COUNT'] = 'nan'
        with self.assertRaises(ValueError):
            camera_delta('up_30', 'device')

    def test_stock_prompt_uses_named_ids_and_truthful_history(self):
        from uga.stock_lumine2 import load_client
        load_client()
        from lumine2_client.cli import load_prompt
        for mode in ('instant', 'reasoning'):
            prompt = camera_prompt_template(load_prompt('genshin_impact_cn', mode))
            with self.subTest(mode=mode):
                self.assertIn('left_15', prompt)
                self.assertIn(CAMERA_NO_TURN, prompt)
                self.assertIn('历史画面采样间隔不固定', prompt)
                self.assertIn('此前的模型输出，不保证已经执行', prompt)
                self.assertIn('收到转镜观察指令时', prompt)
                self.assertIn('action-only 模式必须保持原生动作格式', prompt)
                self.assertNotIn('<|thought_start|>…<|thought_end|>', prompt)
                self.assertIn('不得把推测说成看到', prompt)
                self.assertIn('观察或原地转镜通常填0', prompt)
                self.assertNotIn('dx dy wheel', prompt)
                self.assertNotIn('200ms 间隔', prompt)
                self.assertNotIn('相邻帧间隔 200 ms', prompt)
                self.assertEqual('简报实际看到的地标' in prompt, mode == 'reasoning')
