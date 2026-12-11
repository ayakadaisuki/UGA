from math import hypot
from pathlib import Path
from unittest import TestCase

from PIL import Image, ImageDraw, ImageOps

from uga.quest_trail import trail_hint


_SIZE = (960, 540)
_DARK = (48, 59, 54)
_ARCH = ((260, 444), (280, 412), (317, 380), (357, 350), (407, 329),
         (464, 306), (512, 280), (562, 258), (594, 234), (616, 216))
_ARTIFACTS = Path(__file__).resolve().parents[1] / 'artifacts'
_GUIDES = 'kaeya-round7/guided-live-c/pilot-tup0z1tb'


def _sparkle(image, x, y, size):
    """Draw a tapered flare and soft bloom, not just a colored dot."""
    px = image.load()
    for dy in range(-size, size + 1):
        for dx in range(-size, size + 1):
            core = max(0., 1 - hypot(dx, dy) / (.70 * size))
            ray = max(0., 1 - max(abs(dx), abs(dy)) / size) * max(0., 1 - min(abs(dx), abs(dy)) / 2)
            strength = max(core, .97 * ray)
            px[x+dx, y+dy] = tuple(round(a + (b-a) * strength)
                                   for a, b in zip(px[x+dx, y+dy], (255, 255, 36)))


def _paint(image, points):
    for i, (x, y) in enumerate(points):
        _sparkle(image, x, y, max(6, 19 - i))
    return image


class TrailTests(TestCase):
    def test_a_smooth_chain_reports_image_evidence_at_multiple_scales(self):
        frame = _paint(Image.new('RGB', _SIZE, _DARK), _ARCH)
        # A nearby warm lamp is not the trail or a competing destination.
        ImageDraw.Draw(frame).ellipse((668, 190, 714, 230), fill=(255, 220, 130))
        cases = (frame, ImageOps.mirror(frame), frame.resize((1280, 720), Image.Resampling.BICUBIC),
                 frame.resize((640, 360), Image.Resampling.LANCZOS))
        for i, image in enumerate(cases):
            with self.subTest(case=i):
                original = image.tobytes()
                hint = trail_hint(image)
                self.assertEqual(image.tobytes(), original)
                self.assertIsNotNone(hint)
                self.assertEqual(set(hint), {'near_x', 'far_x', 'near_band', 'far_band', 'point_count'})
                self.assertEqual(hint['point_count'], len(_ARCH))
                near, far = _ARCH[0][0] / _SIZE[0], _ARCH[-1][0] / _SIZE[0]
                self.assertAlmostEqual(hint['near_x'], 1-near if i == 1 else near, delta=.015)
                self.assertAlmostEqual(hint['far_x'], 1-far if i == 1 else far, delta=.015)
                self.assertEqual(hint['near_band'], 'right' if i == 1 else 'left')
                self.assertEqual(hint['far_band'], 'left' if i == 1 else 'right')

    def test_disks_isolated_or_disconnected_stars_do_not_make_a_trail(self):
        disks = Image.new('RGB', _SIZE, _DARK)
        draw = ImageDraw.Draw(disks)
        for x, y in _ARCH:
            draw.ellipse((x-8, y-8, x+8, y+8), fill=(255, 255, 47))
        scattered = ((100, 230), (300, 230), (500, 230), (700, 230),
                     (100, 390), (300, 390), (500, 390), (700, 390))
        for image in (disks, _paint(Image.new('RGB', _SIZE, _DARK), scattered),
                      _paint(Image.new('RGB', _SIZE, _DARK), _ARCH[:3])):
            self.assertIsNone(trail_hint(image))

    def test_two_equally_supported_chains_abstain(self):
        frame = Image.new('RGB', _SIZE, _DARK)
        left = tuple((200 + i * 8, 450 - i * 25) for i in range(9))
        right = tuple((_SIZE[0] - 1 - x, y) for x, y in left)
        self.assertIsNotNone(trail_hint(_paint(frame, left)))
        self.assertIsNotNone(trail_hint(ImageOps.mirror(frame)))
        self.assertIsNone(trail_hint(_paint(frame, right)))

    def test_hud_only_unsupported_or_empty_frames(self):
        hud = _paint(Image.new('RGB', _SIZE, _DARK), ((50+i*36, 160-i*12) for i in range(10)))
        for image in (None, hud, Image.new('RGB', _SIZE, _DARK), Image.new('RGB', (960, 240)),
                      Image.new('RGBA', _SIZE), Image.new('RGB', (540, 540))):
            self.assertIsNone(trail_hint(image))

    def _fixture_hint(self, relative):
        path = _ARTIFACTS / relative
        if not path.is_file():
            self.skipTest('optional redacted local screenshot absent')
        with Image.open(path) as image:
            return trail_hint(image)

    def test_real_guide_chain_not_the_hovering_light_or_quest_marker(self):
        for i, lo, hi in ((1, .45, .50), (2, .37, .405), (3, .34, .396), (4, .34, .39),
                          (5, .45, .50), (6, .51, .57), (7, .52, .59),
                          (8, .55, .61), (9, .60, .66)):
            with self.subTest(frame=i):
                hint = self._fixture_hint(f'{_GUIDES}/guide-{i:03d}.png')
                self.assertIsNotNone(hint)
                self.assertEqual(hint['near_band'], 'left')
                self.assertGreaterEqual(hint['point_count'], 6)
                self.assertLessEqual(lo, hint['far_x'])
                self.assertLessEqual(hint['far_x'], hi)

    def test_real_sparse_edge_and_visible_left_chain_near_children(self):
        self.assertIsNone(self._fixture_hint(f'{_GUIDES}/guide-035.png'))
        hint = self._fixture_hint(f'{_GUIDES}/guide-046.png')
        self.assertIsNotNone(hint)
        self.assertEqual((hint['near_band'], hint['far_band']), ('left', 'left'))
        self.assertLess(hint['far_x'], .12)

    def test_real_lamps_inventory_and_sunlit_flowers_are_not_trails(self):
        for frame in ('kaeya-round7/guided-live-b/pilot-0px0t37h/last-view.png',
                      'kaeya-round6/agentloop/s01b/before.png',
                      'kaeya-round6/agentloop/s19_walk/after.png'):
            with self.subTest(frame=frame):
                self.assertIsNone(self._fixture_hint(frame))
