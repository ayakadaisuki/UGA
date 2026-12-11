import unittest
from uga.steering import Steering, wrap


class SteeringTests(unittest.TestCase):
    def test_wrap_and_signed_bounded_turn(self):
        self.assertEqual((wrap(359), wrap(181)), (-1, -179))
        for error, sign in ((110, 1), (-179, -1)):
            cmd = Steering().plan(184, {'heading_deg': 70}, error)
            self.assertEqual(cmd.kind, 'turn')
            self.assertTrue(0 < sign * cmd.value <= 520)

    def test_unreadable_bearing_range_and_distance_jump(self):
        nav = Steering()
        for distance, compass, err in ((None, {}, 0), (400, {}, 0), (20, None, 0),
                                        (20, {'heading_deg': 90}, float('nan'))):
            self.assertEqual(nav.plan(distance, compass, err).kind, 'wait')
        self.assertEqual(nav.plan(70, {'heading_deg': 5}, 0).why, 'distance_discontinuity')

    def test_bounded_probe_not_dead_reckoned_heading(self):
        nav = Steering()
        c = {'heading_deg': 73}
        for attempt in range(2):
            turn = nav.plan(180, c, 116)
            nav.sent(turn, 180, 73)
            probe = nav.plan(180, c, 116)
            self.assertEqual((probe.kind, probe.why), ('walk', 'sample_character_heading'))
            nav.sent(probe, 180, 73)
            cmd = nav.plan(180, c, 116)
        self.assertEqual(cmd.why, 'camera_heading_unresponsive')

    def test_distance_progress_measured_after_sent_walks_only(self):
        c, nav = {'heading_deg': 10}, Steering()
        for _ in range(10):
            self.assertEqual(nav.plan(20, c, 0).kind, 'walk')
        for _ in range(3):
            nav.sent(nav.plan(20, c, 0), 20, 10)
        self.assertEqual(nav.plan(20, c, 0).why, 'no_distance_progress')
