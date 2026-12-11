"""Display-geometry tests: the judgement, not the Win32 calls behind it."""
from unittest import TestCase

from uga.display import BGI_BASELINE, assess


class AssessTests(TestCase):
    def test_baseline_1080p_at_100_percent_is_clean(self):
        self.assertEqual(assess(client=(1920, 1080), logical_client=(1920, 1080), scale=1.0), [])

    def test_1280x720_also_clean(self):
        self.assertEqual(assess(client=(1280, 720), logical_client=(1280, 720), scale=1.0), [])

    def test_scaled_display_says_clicks_land_off(self):
        notes = assess(client=(1920, 1080), logical_client=(1280, 720), scale=1.5)
        joined = ' '.join(notes)
        self.assertIn('1.5x', joined)
        self.assertIn('physical pixels', joined)
        self.assertIn('logical client 1280x720', joined)

    def test_off_baseline_size_warns_and_names_the_baseline(self):
        notes = assess(client=(2560, 1440), logical_client=(1706, 960), scale=1.5)
        self.assertIn(f'{BGI_BASELINE[0]}x{BGI_BASELINE[1]}', notes[0])

    def test_non_16_9_aspect_is_flagged(self):
        notes = assess(client=(1920, 1200), logical_client=None, scale=1.0)
        self.assertTrue(any('aspect' in note for note in notes))

    def test_missing_logical_client_does_not_crash(self):
        self.assertEqual(assess(client=(1920, 1080), logical_client=None, scale=1.0), [])
