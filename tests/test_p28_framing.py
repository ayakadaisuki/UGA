"""Offline replay tests for conservative P28 framing cues; no game inputs."""
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image

from uga.p28_framing import suggest

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = ROOT / 'artifacts/p28-navigation/held-out/lamp-f5h7wfgz'
ACCEPTANCE = ROOT / 'artifacts/p28-navigation/acceptance/lamp-urnu3o0a'


class P28FramingTests(TestCase):
    def test_second_batch_edge_lamp_returns_small_reframing_only(self):
        # Held-out trial 4 has just the lamp's cap/upper body at the bottom edge.
        cue = suggest(HELD_OUT / 'stop-4.png')
        self.assertIsNotNone(cue)
        self.assertEqual(cue['source'], 'native_lamp_cap_local_features')
        self.assertEqual(cue['cue'], 'lamp_cap_and_upper_body')
        self.assertGreater(cue['dx'], 0)
        self.assertGreater(cue['dy'], 0)
        self.assertLessEqual(abs(cue['dx']), 400)
        self.assertLessEqual(abs(cue['dy']), 350)
        self.assertGreaterEqual(cue['confidence'], .64)
        self.assertNotIn('visible', cue)
        self.assertNotIn('arrived', cue)

    def test_real_pet_counterexample_and_clipped_lamp_abstain(self):
        # #3 actually contains a cut-off lamp at the lower right: a known miss.
        self.assertIsNone(suggest(HELD_OUT / 'stop-3.png'))
        self.assertIsNone(suggest(ROOT / 'artifacts/lamp-9b/lamp-w4qay6wl/stop-2.png'))

    def test_native_lamp_example_is_reframed(self):
        cue = suggest(ACCEPTANCE / 'stop-4.png')
        self.assertIsNotNone(cue)
        self.assertLessEqual(abs(cue['dx']), 400)
        self.assertLessEqual(abs(cue['dy']), 350)

    def test_blank_and_small_frames_abstain(self):
        self.assertIsNone(suggest(Image.new('RGB', (1920, 1080), 'black')))
        self.assertIsNone(suggest(np.zeros((40, 80, 3), dtype=np.uint8)))

    def test_path_and_rgb_array_give_repeatable_single_frame_result(self):
        path = HELD_OUT / 'stop-4.png'
        with Image.open(path) as image:
            array = np.asarray(image.convert('RGB'))
        from_path = suggest(path)
        from_array = suggest(array)
        self.assertEqual((from_path['dx'], from_path['dy']), (from_array['dx'], from_array['dy']))
        self.assertEqual((from_path['dx'], from_path['dy']), (suggest(path)['dx'], suggest(path)['dy']))
