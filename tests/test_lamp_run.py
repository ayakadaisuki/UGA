"""The statue -> brazier trial: what stops it, and what it refuses to call success."""

from unittest import TestCase
import tempfile
from pathlib import Path

from PIL import Image

from uga.executor import PolicyReply
from uga.guide import load_guide
from uga.lamp_run import Setup, run_trial, summarise_trials
from uga.minimap import Fix, Track

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / 'data/guides/snezhnaya-shrine-04.json'
TRACK = ROOT / 'data/routes/snezhnaya-shrine-04.track.json'


class FakeTracker:
    """Reports a scripted sequence of lamp distances; None means lost."""

    def __init__(self, lamp_px, *, misses=0, start_ok=True):
        self.track = Track.load(TRACK)
        self.lamp_px = list(lamp_px)
        self.misses = misses
        self.reset()
        self.anchors = 0
        self.start_ok = start_ok
        self.recoveries = 0

    def reset(self):
        self.calls = 0
        self.releases = 0

    @property
    def landmarks(self):
        return self.track.landmarks

    def anchor(self, samples=3, *, landmark='statue', limit_px=None):
        self.anchors += 1
        return {'ok': self.start_ok, 'origin': [0.0, 0.0], 'samples': [],
                'distance_to': {landmark: 6.0}, 'reason': None if self.start_ok else 'far'}

    def fix(self, frame):
        self.calls += 1
        if self.misses and self.calls <= self.misses:
            return None
        return Fix(43, (0.0, 0.0), 40, 42, 0.4, 1.0, (90.0, 90.0))

    def recover(self, frame):
        self.recoveries += 1
        if self.misses and self.calls <= self.misses:
            return None
        return Fix(43, (0.0, 0.0), 40, 42, 0.4, 1.0, (90.0, 90.0))

    def progress(self, fix):
        return {'fraction': 0.5, 'travelled_px': 10.0, 'ahead': 'lamp'}

    def distance(self, fix, landmark):
        if not self.lamp_px:
            return 30.0
        return self.lamp_px.pop(0) if len(self.lamp_px) > 1 else self.lamp_px[0]


class FakeDriver:
    def __init__(self):
        self.journal = []
        self.released = 0

    @property
    def held(self):
        return ()

    def release_all(self):
        self.released += 1

    def stop_requested(self):
        return False

    def execute(self, plan, *, cancel_check=None, carry=False):
        return {'slots': 6, 'held_ms': 1200.0, 'keys': [], 'carried': []}


def setup(tracker, *, policy=None, seconds=2.0):
    return Setup(guide=load_guide(GUIDE), index=2, tracker=tracker, policy=policy,
                 driver=FakeDriver(), capture=lambda: Image.new('RGB', (96, 54), 'white'),
                 seconds=seconds, stop_px=9.0, start_px=12.0,
                 position_text=lambda fix: 'half way')


class TrialTests(TestCase):
    def test_radius_without_visual_is_not_an_arrival(self):
        tracker = FakeTracker([30.0, 12.0, 8.9, 8.0])
        with tempfile.TemporaryDirectory() as folder:
            result = run_trial(setup(tracker), 1, Path(folder))
            self.assertEqual(result['stop'], 'lamp_unverified')
            self.assertFalse(result['arrived'])
            self.assertEqual(result['best_lamp_px'], 8.9)
            self.assertEqual(result['cycles'], 3)

    def test_a_lost_match_is_unknown_and_releases_the_keys(self):
        tracker = FakeTracker([30.0], misses=10)
        with tempfile.TemporaryDirectory() as folder:
            result = run_trial(setup(tracker), 1, Path(folder))
            self.assertEqual(result['stop'], 'unknown')
            self.assertFalse(result['arrived'])
            self.assertGreaterEqual(result['lost_releases'], 4)

    def test_a_bad_start_is_refused_before_walking(self):
        tracker = FakeTracker([30.0], start_ok=False)
        with tempfile.TemporaryDirectory() as folder:
            result = run_trial(setup(tracker), 1, Path(folder))
            self.assertEqual(result['stop'], 'unknown_start')
            self.assertFalse(result['start_ok'])

    def test_a_claim_of_arrival_is_not_accepted(self):
        class Claiming:
            def __call__(self, frame, brief):
                return PolicyReply(steps=(), done=True, note='there')

        tracker = FakeTracker([30.0])
        with tempfile.TemporaryDirectory() as folder:
            result = run_trial(setup(tracker, policy=Claiming(), seconds=3.0), 1, Path(folder))
            self.assertEqual(result['stop'], 'claimed_not_arrived')
            self.assertEqual(result['claims_ignored'], 3)
            self.assertFalse(result['arrived'])

    def test_summary_separates_arrived_from_unknown(self):
        rows = [{'stop': 'arrived', 'walk_ms': 1000.0},
                {'stop': 'budget', 'walk_ms': 2000.0},
                {'stop': 'unknown'},
                {'stop': 'unknown_start'}]
        summary = summarise_trials(rows)
        self.assertEqual(summary['verdicts'], {'arrived': 1, 'not_arrived': 1, 'unknown': 2})
        self.assertEqual(summary['walk_ms_total'], 3000.0)
