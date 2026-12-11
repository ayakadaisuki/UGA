"""Offline tests for architectural registration; never capture or send input."""
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image

from uga.follow_aim import suggest_correction

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / 'artifacts/follow-validation-20261210'
AIM = CAPTURES / 'far-window-aim/follow-i6w9pbx4'
# Stable blue leaded-glass pane and separate front masonry/cornice. These avoid
# the beam, receiver, target diamond, dialogue, foreground mirror and HUD.
ANCHORS = ((.483, .34, .519, .411), (.32, .40, .47, .62))
TARGET = (777 / 1540, 539 / 876)
SIGHT = (.5, 471 / 876)
GAIN = (.42, .42)


class AimCorrectionTests(TestCase):
    def correction(self, image, **kwargs):
        with Image.open(AIM / '001-current.jpg') as reference:
            with Image.open(image) as current:
                return suggest_correction(current, reference, anchors=ANCHORS,
                                          target=TARGET, sight=SIGHT, gain=GAIN,
                                          **kwargs)

    def test_real_frames_have_independent_registered_corrections(self):
        cases = [('001-current.jpg', 150, 175), ('011-after.jpg', 30, 60),
                 ('026-after.jpg', 375, 430)]
        for name, low, high in cases:
            with self.subTest(frame=name):
                result = self.correction(AIM / name)
                self.assertTrue(result['ok'], result)
                self.assertGreaterEqual(result['dy'], low)
                self.assertLessEqual(result['dy'], high)
                self.assertLessEqual(abs(result['dx']), 25)
                self.assertGreaterEqual(min(a['score'] for a in result['anchors']), .74)
                self.assertEqual(result['scope'], 'image-only-suggestion')

    def test_receiver_hit_frame_is_in_deadband_not_a_success_verdict(self):
        result = self.correction(CAPTURES / 'surveys/scan-nh0ekw72/burst-1.jpg')
        self.assertTrue(result['ok'], result)
        self.assertEqual((result['dx'], result['dy']), (0, 0))
        self.assertNotIn('hit', result)
        self.assertNotIn('completed', result)

    def test_unrelated_world_and_device_frames_rejected(self):
        for image in [CAPTURES / 'far-relay-run/follow-9xew6oud/007-current.jpg',
                      ROOT / 'artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/finale_1198000.jpg']:
            with self.subTest(image=image.name):
                result = self.correction(image)
                self.assertFalse(result['ok'], result)
                self.assertNotIn('dx', result)
                self.assertNotIn('dy', result)

    def test_bound_and_signed_gain(self):
        result = self.correction(AIM / '026-after.jpg', limit=40)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['dy'], 40)
        self.assertTrue(result['clamped'])
        with Image.open(AIM / '001-current.jpg') as image:
            reverse = suggest_correction(image, image, anchors=ANCHORS,
                                         target=TARGET, sight=SIGHT, gain=(-.42, -.42))
        self.assertTrue(reverse['ok'], reverse)
        self.assertAlmostEqual(reverse['dy'], -161.9, delta=1)

    def test_missing_ambiguous_or_inconsistent_anchors_rejected(self):
        rng = np.random.default_rng(19)
        pixels = rng.integers(20, 235, (400, 600, 3), dtype=np.uint8)
        reference = Image.fromarray(pixels)
        boxes = [(0.1, .15, .24, .35), (.63, .55, .79, .76)]
        duplicate = pixels.copy()
        duplicate[60:140, 300:384] = duplicate[60:140, 60:144]
        for current, anchors in [(reference, boxes[:1]),
                                 (Image.fromarray(duplicate), boxes),
                                 (reference, [boxes[0], boxes[0]])]:
            result = suggest_correction(current, reference, anchors=anchors,
                                        target=(.5, .5), sight=(.4, .4), gain=(1, 1))
            self.assertFalse(result['ok'], result)
            self.assertNotIn('dx', result)
        # Distinct crops that independently match but move in incompatible
        # directions must fail the shared-scale/translation consistency gate.
        moved = pixels.copy()
        moved[220:304, 378:474] = 0
        moved[250:334, 398:494] = pixels[220:304, 378:474]
        result = suggest_correction(Image.fromarray(moved), reference,
                                    anchors=boxes, target=(.5, .5),
                                    sight=(.4, .4), gain=(1, 1))
        self.assertFalse(result['ok'], result)
        self.assertNotIn('dy', result)

    def test_invalid_parameters_return_no_instruction(self):
        with Image.open(AIM / '001-current.jpg') as image:
            for kwargs in [dict(gain=(0, .42)), dict(target=(float('nan'), .5)),
                           dict(limit=-1), dict(deadband=-2),
                           dict(anchors=[(.3, .2, .1, .4), ANCHORS[1]])]:
                args = dict(anchors=ANCHORS, target=TARGET, sight=SIGHT, gain=GAIN)
                args.update(kwargs)
                result = suggest_correction(image, image, **args)
                self.assertFalse(result['ok'], result)
                self.assertNotIn('dx', result)
