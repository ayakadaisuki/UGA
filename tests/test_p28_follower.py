from types import SimpleNamespace
from unittest import TestCase
from uga.p28_follower import Follower


def walker(): return Follower(SimpleNamespace(reference={'approach_path':[[0,0],[-4,0],[-4,4],[-10,4]]}))

class FollowerTests(TestCase):
    def test_missing_yaw_never_prompts_walk(self):
        self.assertEqual(walker().step((0,0),None)['kind'],'stop')

    def test_corner_exactly_on_vertex_is_not_zero_bearing(self):
        out=walker().step((-4,0),180)
        self.assertEqual(out['kind'],'walk'); self.assertEqual(out['waypoint'],[-4,4])

    def test_walk_is_limited_by_corner_not_endpoint(self):
        w=walker(); self.assertLess(w.step((-2.5,0),270)['walk_ms'],400)

    def test_verify_is_not_done(self):
        w=walker();w.vertex=3
        out=w.step((-9,4),180);self.assertTrue(out['inspect']);self.assertEqual(out['reason'],'verify_arrival')
        self.assertNotIn('arrived',out)

    def test_stationary_turn_learns_gain_but_no_response_fails_closed(self):
        w=walker(); turn=w.step((0,0),0);self.assertLess(turn['dx'],0);self.assertEqual(turn['walk_ms'],0)
        self.assertEqual(w.step((0,0),0)['reason'],'unknown_turn_response')
