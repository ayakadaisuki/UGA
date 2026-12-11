"""Held-key accounting: the journal measures the keyboard, not one call."""

from unittest import TestCase

from uga.keylog import segments, summarise, walk_ms


def journal(*events):
    return [{'t': t, 'wall': 0.0, 'op': op, 'key': key} for t, key, op in events]


class SegmentsTests(TestCase):
    def test_one_press_is_one_window(self):
        rows = segments(journal((10.0, 'W', 'down'), (10.2, 'W', 'up')))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]['ms'], 200.0, places=1)

    def test_a_key_held_across_a_gap_is_one_long_window(self):
        # 1.2 s of input, then 4 s of capture and inference with the key still down.
        rows = segments(journal((10.0, 'W', 'down'), (15.2, 'W', 'up')))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]['ms'], 5200.0, places=1)

    def test_an_open_window_is_closed_at_the_end_of_the_trial(self):
        rows = segments(journal((10.0, 'W', 'down')), until=12.5)
        self.assertTrue(rows[0]['open'])
        self.assertAlmostEqual(rows[0]['ms'], 2500.0, places=1)

    def test_a_repeat_press_without_a_release_closes_the_previous_window(self):
        rows = segments(journal((10.0, 'W', 'down'), (11.0, 'W', 'down'),
                                (12.0, 'W', 'up')))
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]['ms'], 1000.0, places=1)
        self.assertAlmostEqual(rows[1]['ms'], 1000.0, places=1)


class SummaryTests(TestCase):
    def test_totals_are_per_key(self):
        rows = journal((1.0, 'W', 'down'), (2.0, 'W', 'up'),
                       (3.0, 'A', 'down'), (3.5, 'A', 'up'))
        summary = summarise(rows)
        self.assertAlmostEqual(summary['walk_ms'], 1000.0, places=1)
        self.assertEqual(summary['by_key']['A']['presses'], 1)
        self.assertAlmostEqual(summary['total_ms'], 1500.0, places=1)

    def test_walk_time_counts_overlapping_chords_once(self):
        rows = journal((1.0, 'W', 'down'), (1.0, 'A', 'down'),
                       (2.0, 'W', 'up'), (2.5, 'A', 'up'))
        self.assertAlmostEqual(walk_ms(rows, keys=('W', 'A')), 1500.0, places=1)
        self.assertAlmostEqual(walk_ms(rows), 1000.0, places=1)
