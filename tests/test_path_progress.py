import unittest

from uga.path_progress import PathProgress, parse_video_timestamp


def anchor(index=4, timestamp='16:11', **kwargs):
    return dict(reference_index=index, timestamp=timestamp, ncc=.94, **kwargs)


class PathProgressTests(unittest.TestCase):
    def test_video_timestamp_parser_rejects_overflow_and_keeps_long_durations(self):
        self.assertEqual(parse_video_timestamp('16:09'), 969)
        self.assertEqual(parse_video_timestamp('1:02:03.5'), 3723.5)
        self.assertEqual(parse_video_timestamp('123:00'), 7380)
        for invalid in ('16:90', '1:60:00', '1:02:60', '-1:02', '1:02:03:04', '', None,
                        '0:9', '1:0:09', 'nan:00', '9' * 400 + ':00'):
            with self.subTest(invalid=invalid):
                self.assertIsNone(parse_video_timestamp(invalid))

    def observe(self, *matches):
        tracker = PathProgress()
        return [tracker.observe(match, walked=True, forward=True) for match in matches]

    def test_video_time_overrides_unordered_reference_ids(self):
        early, late = anchor(), anchor(0, '16:13')
        self.assertFalse(any(self.observe(early, early, late, late)))
        self.assertEqual(self.observe(late, late, early, early), [None]*3 + ['video_backtrack'])
        self.assertFalse(any(self.observe(late, late, early, late, early, None, early)))
        self.assertFalse(any(self.observe(late, late, anchor(1, None), anchor(1, None))))

    def test_arrival_is_only_a_request_for_review(self):
        end = anchor(2, '16:19', arrival_candidate=True)
        self.assertEqual(self.observe(end, end), [None, 'arrival_candidate'])
        tracker = PathProgress()
        self.assertIsNone(tracker.observe(end, walked=False, forward=False))
        self.assertIsNone(tracker.observe(end, walked=True, forward=True))
        self.assertEqual(tracker.observe(end, walked=True, forward=True), 'arrival_candidate')
        self.assertFalse(any(self.observe(end, dict(end, ncc=.89), end, None, end)))

    def test_heading_needs_two_fresh_forward_samples_on_same_side(self):
        left, right = anchor(turn_error_deg=-44), anchor(turn_error_deg=46)
        self.assertEqual(self.observe(None, left, left)[-1], 'heading_diverged')
        self.assertFalse(any(self.observe(None, left, right, None, right)))
        self.assertFalse(any(self.observe(left, dict(left, reference_index=7))))
        self.assertFalse(any(self.observe(left, dict(left, turn_error_deg=-35))))
        tracker = PathProgress()
        for forward in (True, False, True):
            self.assertIsNone(tracker.observe(left, walked=True, forward=forward))

    def test_pause_interrupts_arrival_and_backtrack_evidence(self):
        tracker = PathProgress()
        end = anchor(2, '16:19', arrival_candidate=True)
        for sample, walked in [(anchor(0, '16:13'), True)] * 2 + [(end, True), (end, False), (end, True),
                                                                    (anchor(), True), (anchor(), True)]:
            self.assertIsNone(tracker.observe(sample, walked=walked, forward=walked))
