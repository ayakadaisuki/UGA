"""The brazier witness: it must fire on the lamp and stay quiet on everything else.

Three regressions, in the order they matter:

1. a real frame of the brazier is called visible, with a box a human can check;
2. the golden pet that produced a 9.91 px false arrival is *not* called visible;
3. an occluded brazier is refused (``abstained``), never counted as an arrival.

Frames here are composed from crops stored in ``data/routes/p28-lamp/fixtures`` so
the suite does not depend on the multi-megabyte trial screenshots.
"""

from unittest import TestCase, skipUnless

from pathlib import Path

import numpy as np
from PIL import Image

from uga.lamp_evidence import (LampEvidenceError, describe, inspect_lamp, load_spec,
                               play_area, to_bgr)

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / 'data' / 'routes' / 'p28-lamp' / 'fixtures'
SPEC = ROOT / 'data' / 'routes' / 'p28-lamp' / 'lamp.json'
HAVE_FIXTURES = (SPEC.exists() and (FIX / 'lamp-video-crop.png').exists()
                 and (FIX / 'pet-glow-crop.png').exists()
                 and (FIX / 'snow-crop.png').exists())


def _crop(name):
    return np.asarray(Image.open(FIX / name).convert('RGB'))[:, :, ::-1].copy()


def background(width=1920, height=1080, seed=7):
    """Snow-coloured field with a little texture, so edge maps are not degenerate."""
    snow = _crop('snow-crop.png')
    tiled = np.tile(snow, (height // snow.shape[0] + 1, width // snow.shape[1] + 1, 1))
    tiled = tiled[:height, :width]
    rng = np.random.default_rng(seed)
    noise = rng.integers(-6, 7, size=tiled.shape, dtype=np.int16)
    return np.clip(tiled.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def paste(canvas, patch, *, x, y, scale=1.0):
    """Paste a crop at (x, y) in canvas pixels; returns the canvas and the box used."""
    if scale != 1.0:
        height, width = patch.shape[:2]
        patch = np.asarray(Image.fromarray(patch[:, :, ::-1]).resize(
            (int(width * scale), int(height * scale)), Image.LANCZOS))[:, :, ::-1]
    height, width = patch.shape[:2]
    canvas = canvas.copy()
    canvas[y:y + height, x:x + width] = patch
    return canvas, [x, y, width, height]


@skipUnless(HAVE_FIXTURES, 'lamp fixtures were not generated')
class BrazierVisibleTests(TestCase):
    def test_the_walkthrough_lamp_is_reported_visible(self):
        canvas, box = paste(background(), _crop('lamp-video-crop.png'),
                            x=860, y=470, scale=2.5)
        result = inspect_lamp(canvas)
        self.assertTrue(result['visible'], result['reason'])
        self.assertFalse(result['abstained'])
        self.assertIsNotNone(result['bbox'])
        # The box is a coarse object estimate (window plus frame and plinth) drawn by
        # scaling the window core, so it sits inside the pasted crop and is expected
        # to be smaller than it. What matters for a human check is that it lands on
        # the right part of the screen.
        bx, by, bw, bh = result['bbox']
        px, py, pw, ph = box
        self.assertGreater(bx + bw, px)
        self.assertLess(bx, px + pw)
        self.assertGreater(by + bh, py)
        self.assertLess(by, py + ph)
        self.assertTrue(px <= bx + bw / 2 <= px + pw, result['bbox'])
        self.assertTrue(py <= by + bh / 2 <= py + ph, result['bbox'])
        self.assertIn('brazier', result['reason'])

    def test_a_pil_image_and_a_numpy_array_agree(self):
        canvas, _ = paste(background(), _crop('lamp-video-crop.png'), x=860, y=470, scale=2.5)
        from_array = inspect_lamp(canvas)
        rgb = Image.fromarray(canvas[:, :, ::-1])
        from_pil = inspect_lamp(rgb)
        self.assertEqual(from_array['visible'], from_pil['visible'])
        self.assertAlmostEqual(from_array['score'], from_pil['score'], places=3)


@skipUnless(HAVE_FIXTURES, 'lamp fixtures were not generated')
class NotTheLampTests(TestCase):
    def test_the_golden_pet_is_never_the_lamp(self):
        # This is the frame at 9.91 px from the landmark: a bright golden creature
        # and nothing else warm. Warm colour alone must not pass.
        canvas, _ = paste(background(), _crop('pet-glow-crop.png'), x=840, y=380)
        result = inspect_lamp(canvas)
        self.assertFalse(result['visible'], result['reason'])

    def test_warm_colour_inside_the_hud_is_not_a_lamp(self):
        canvas, _ = paste(background(), _crop('lamp-video-crop.png'), x=40, y=40, scale=1.6)
        result = inspect_lamp(canvas)
        self.assertFalse(result['visible'], result['reason'])

    def test_empty_snow_is_not_a_lamp_and_is_not_an_abstention(self):
        result = inspect_lamp(background())
        self.assertFalse(result['visible'])
        self.assertFalse(result['abstained'])
        self.assertIn('no warm', result['reason'])


@skipUnless(HAVE_FIXTURES, 'lamp fixtures were not generated')
class OcclusionTests(TestCase):
    def test_an_occluded_lamp_is_refused_not_accepted(self):
        canvas, box = paste(background(), _crop('lamp-video-crop.png'),
                            x=860, y=440, scale=2.5)
        # A snow drift in front of the base: the window still glows, the plinth and
        # legs are gone. That is "maybe", and maybe must never count as an arrival.
        drift, _ = paste(canvas, _crop('snow-crop.png'), x=box[0] - 40,
                         y=box[1] + int(box[3] * 0.62))
        result = inspect_lamp(drift)
        self.assertFalse(result['visible'], result['reason'])
        self.assertTrue(result['reason'].startswith(('abstain', 'warm blob')),
                        result['reason'])

    def test_one_witness_only_is_an_abstention(self):
        canvas, _ = paste(background(), _crop('lamp-video-crop.png'), x=860, y=470, scale=2.5)
        result = inspect_lamp(canvas, use_template=False)
        self.assertFalse(result['visible'])
        self.assertTrue(result['abstained'], result['reason'])
        self.assertIn('one witness', result['reason'])


@skipUnless((ROOT / 'artifacts/lamp-9b/lamp-w4qay6wl/stop-2.png').exists(),
            'the 9.91 px stop screenshot is not in this checkout')
class RecordedStopTests(TestCase):
    """The two real screenshots the report quotes, judged exactly as they are."""

    def test_the_9_91_px_stop_is_not_an_arrival(self):
        # 9.91 px from the landmark, inside the 9 px threshold's shadow, and there is
        # no brazier in the frame: a golden pet and a wing glow.
        result = inspect_lamp(ROOT / 'artifacts/lamp-9b/lamp-w4qay6wl/stop-2.png')
        self.assertFalse(result['visible'], result['reason'])

    def test_the_walkthrough_frame_is_an_arrival(self):
        result = inspect_lamp(ROOT / 'artifacts/video/frames/f046.jpg')
        self.assertTrue(result['visible'], result['reason'])
        self.assertGreaterEqual(result['score'], 0.75)


class ContractTests(TestCase):
    def test_the_result_always_carries_the_documented_keys(self):
        result = inspect_lamp(Image.new('RGB', (320, 180), (30, 40, 60)))
        for key in ('visible', 'abstained', 'reason', 'bbox', 'core_bbox', 'score',
                    'checks', 'candidates', 'notes', 'version'):
            self.assertIn(key, result)
        self.assertIsInstance(result['visible'], bool)
        self.assertIsInstance(result['reason'], str)
        self.assertTrue(result['reason'])

    def test_a_broken_spec_is_loud(self):
        with self.assertRaises(LampEvidenceError):
            load_spec(ROOT / 'data' / 'routes' / 'p28-lamp' / 'not-there.json')

    def test_a_float_frame_is_refused_rather_than_misread(self):
        with self.assertRaises(LampEvidenceError):
            to_bgr(np.zeros((10, 10, 3), dtype=np.float32))

    def test_hud_zones_cover_the_mini_map(self):
        spec = load_spec()
        keep = play_area((1080, 1920), spec)
        cx, cy, _ = spec.hud_circle
        self.assertFalse(keep[int(cy * 1080), int(cx * 1920)])
        self.assertFalse(keep[int(0.90 * 1080), int(0.85 * 1920)])   # skill wheel
        self.assertTrue(keep[540, 960])                             # screen centre

    def test_describe_is_one_line(self):
        line = describe(Image.new('RGB', (200, 120), (0, 0, 0)))
        self.assertEqual(len(line.splitlines()), 1)
        self.assertIn('visible=', line)