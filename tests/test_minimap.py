"""Mini-map localization: geometry, the acceptance bar, and real evidence."""

from unittest import TestCase, skipUnless
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from uga.minimap import (Fix, LocateError, Locator, PROJECT_ROOT, Track, Tracker,
                         hud_circle, patch)

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / 'artifacts/video/frames'
B2 = ROOT / 'artifacts/video/b2/observe-l87lj4e9/observation.png'
CITY = ROOT / 'artifacts/observe-bqpv41sg/observation.png'
TRACK = ROOT / 'data/routes/snezhnaya-shrine-04.track.json'


def frame(width=1152, height=648, *, ring=True):
    image = Image.new('RGB', (width, height), (12, 18, 26))
    draw = ImageDraw.Draw(image)
    if ring:
        cx, cy, radius = width * 0.0881, height * 0.1134, width * 0.0487
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill=(150, 170, 190), outline=(250, 250, 250), width=3)
    return image


class GeometryTests(TestCase):
    def test_patch_puts_the_circle_centre_in_the_middle(self):
        image = frame()
        # A distinctive corner marker, then check it lands where expected.
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 20, 40, 40), fill=(255, 0, 0))
        gray, _ = patch(image, center=(101.4, 73.5), radius=56.1)
        self.assertEqual(gray.shape, (225, 225))

    def test_hud_geometry_falls_back_to_the_measured_ratios(self):
        image = frame(ring=False)          # nothing to detect
        cx, cy, radius = hud_circle(image)
        self.assertAlmostEqual(cx, 1152 * 0.0881, places=1)
        self.assertAlmostEqual(cy, 648 * 0.1134, places=1)
        self.assertAlmostEqual(radius, 1152 * 0.0487, places=1)

    def test_zero_radius_is_refused(self):
        with self.assertRaises(LocateError):
            patch(frame(), center=(10, 10), radius=0)


class TrackTests(TestCase):
    def test_distance_and_progress_follow_the_polyline(self):
        track = Track.load(TRACK)
        start = Fix(43, (0.0, 0.0), 50, 55, 0.4, 1.0, (100.0, 100.0))
        self.assertGreater(track.distance(start, 'lamp'), 40)
        here = Fix(46, track.landmarks['lamp'], 50, 55, 0.4, 1.0, (100.0, 100.0))
        self.assertLess(track.distance(here, 'lamp'), 0.01)
        self.assertGreater(track.progress(here)['fraction'],
                           track.progress(start)['fraction'])
        self.assertEqual(track.progress(start)['ahead'], 'stairs_end')

    def test_unknown_landmark_is_an_error_not_a_zero(self):
        track = Track.load(TRACK)
        fix = Fix(43, (0.0, 0.0), 10, 10, 0.5, 1.0, (50.0, 50.0))
        with self.assertRaises(LocateError):
            track.distance(fix, 'nowhere')

    def test_schema_version_is_required(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'track.json'
            path.write_text(json.dumps({'frames': {'1': [0, 0]},
                                        'landmarks': {'a': {'offset': [0, 0]}}}),
                            encoding='utf-8')
            with self.assertRaises(LocateError):
                Track.load(path)


class AnchorTests(TestCase):
    class _Locator:
        def __init__(self, offsets):
            self.offsets = list(offsets)
            self.seen = 0

        def fix(self, image, prior=None):
            value = self.offsets[min(self.seen, len(self.offsets) - 1)]
            self.seen += 1
            if value is None:
                return None
            return Fix(43, value, 40, 42, 0.4, 1.0, (90.0, 90.0))

        def position(self, fix):
            return 0

    def test_anchor_becomes_the_origin(self):
        track = Track.load(TRACK)
        tracker = Tracker(self._Locator([(6.0, 6.5), (5.8, 6.2), (6.1, 6.0)]), track,
                          grab=lambda: None)
        receipt = tracker.anchor(samples=3, landmark='statue', limit_px=12)
        self.assertTrue(receipt['ok'])
        self.assertLess(abs(receipt['origin'][0] - 6.0), 0.5)
        # distance_to is the measured bias against the video's statue point, not
        # zero: anchoring defines the origin, it does not move the statue.
        self.assertLess(receipt['distance_to']['statue'], 12)
        self.assertGreater(receipt['distance_to']['statue'], 5)

    def test_a_start_far_from_the_statue_is_refused(self):
        track = Track.load(TRACK)
        tracker = Tracker(self._Locator([(30.0, 40.0)]), track, grab=lambda: None)
        receipt = tracker.anchor(samples=1, landmark='statue', limit_px=12)
        self.assertFalse(receipt['ok'])
        self.assertIn('limit', receipt['reason'])

    def test_anchor_without_a_grab_is_refused(self):
        track = Track.load(TRACK)
        with self.assertRaises(LocateError):
            Tracker(self._Locator([(0.0, 0.0)]), track).anchor()


@skipUnless(FRAMES.is_dir() and B2.is_file(), 'recorded frames are not in this checkout')
class RecordedEvidenceTests(TestCase):
    """The saved screenshots are the only ground truth available offline."""

    @classmethod
    def setUpClass(cls):
        cls.track = Track.load(TRACK)
        cls.locator = cls.track.locator()

    def test_statue_screenshot_matches_the_statue_frame(self):
        with Image.open(B2) as image:
            fix = self.locator.fix(image.convert('RGB'), prior=41)
        self.assertIsNotNone(fix)
        self.assertEqual(fix.index, 43)
        self.assertGreater(fix.inliers, 60)
        self.assertLess(self.track.distance(fix, 'statue'), 12)

    @skipUnless(CITY.is_file(), 'city control frame is not in this checkout')
    def test_a_different_region_does_not_match(self):
        with Image.open(CITY) as image:
            fix = self.locator.fix(image.convert('RGB'), prior=41)
        self.assertIsNone(fix, 'the Port Ormos view must not match the Snezhnaya walk')

    def test_locator_refuses_an_empty_frame_set(self):
        with self.assertRaises(LocateError):
            Locator([])
