from types import SimpleNamespace
from unittest import TestCase

from uga.abilities import Step
from uga.executor import PolicyReply
from uga.route import RouteActionRefused, noninteractive_policy, validate_noninteractive_steps


class NonInteractiveRouteTests(TestCase):
    def test_short_walk_is_counted(self):
        step = Step('hold', keys=('W',), ms=500)
        self.assertEqual(validate_noninteractive_steps(
            (step,), remaining_walk_ms=1000, max_action_walk_ms=500), 500)

    def test_camera_turn_is_allowed_but_not_counted(self):
        step = Step('look', look=(-900, 0))
        self.assertEqual(validate_noninteractive_steps(
            (step,), remaining_walk_ms=1000, max_action_walk_ms=500), 0)

    def test_long_walk_is_rejected_without_truncation(self):
        with self.assertRaisesRegex(RouteActionRefused, 'walk_pulse_limit'):
            validate_noninteractive_steps((Step('hold', keys=('W',), ms=501),),
                                          remaining_walk_ms=1000, max_action_walk_ms=500)

    def test_total_walk_budget_refuses_whole_proposal(self):
        with self.assertRaisesRegex(RouteActionRefused, 'cumulative_walk_budget'):
            validate_noninteractive_steps((Step('hold', keys=('W',), ms=500),),
                                          remaining_walk_ms=499, max_action_walk_ms=500)

    def test_conflicting_or_oversized_key_chords_are_rejected(self):
        for keys in (('W', 'S'), ('A', 'D'), ('W', 'A', 'D')):
            with self.subTest(keys=keys), self.assertRaises(RouteActionRefused):
                validate_noninteractive_steps((Step('hold', keys=keys, ms=200),),
                                              remaining_walk_ms=1000,
                                              max_action_walk_ms=500)

    def test_f_or_ui_actions_and_multiple_actions_are_rejected(self):
        for step in (Step('tap', keys=('F',), ms=60),
                     Step('click', at=(.5, .5)),
                     Step('chunk')):
            with self.subTest(op=step.op), self.assertRaises(RouteActionRefused):
                validate_noninteractive_steps((step,), remaining_walk_ms=500,
                                              max_action_walk_ms=500)
        with self.assertRaisesRegex(RouteActionRefused, 'one_action'):
            validate_noninteractive_steps((Step('look', look=(1, 0)),
                                           Step('hold', keys=('W',), ms=100)),
                                          remaining_walk_ms=500, max_action_walk_ms=500)

    def test_wrapper_tracks_cumulative_walks_only_after_validation(self):
        replies = iter((PolicyReply(steps=(Step('hold', keys=('W',), ms=300),)),
                        PolicyReply(steps=(Step('hold', keys=('D',), ms=200),))))
        trace = []
        wrapped, state = noninteractive_policy(lambda *_: next(replies),
                                                max_walk_ms=500,
                                                max_action_walk_ms=500,
                                                trace=trace)
        wrapped(None, 'first fresh frame')
        self.assertEqual(state['walk_ms'], 300)
        wrapped(None, 'second fresh frame')
        self.assertEqual(state['walk_ms'], 500)
        self.assertEqual([row['walk_ms_total'] for row in trace], [300, 500])
        with self.assertRaisesRegex(RouteActionRefused, 'cumulative_walk_budget'):
            validate_noninteractive_steps((Step('hold', keys=('W',), ms=100),),
                                          remaining_walk_ms=0, max_action_walk_ms=500)


class MapOriginGateTests(TestCase):
    def test_foreign_start_is_allowed_only_when_explicit(self):
        from uga.p28_map_reset import _origin_event
        setup = SimpleNamespace(
            tracker=SimpleNamespace(locator=SimpleNamespace(fix=lambda frame: None)))
        with self.assertRaisesRegex(RuntimeError, 'expected P28 world'):
            _origin_event(setup, object(), allow_foreign_world=False)
        event = _origin_event(setup, object(), allow_foreign_world=True)
        self.assertTrue(event['allowed_by_explicit_staging'])
        self.assertEqual(event['result'], 'not_on_reference_track')

    def test_known_start_records_measured_offset(self):
        from uga.p28_map_reset import _origin_event
        fix = object()
        tracker = SimpleNamespace(locator=SimpleNamespace(fix=lambda frame: fix),
                                  distance=lambda got, landmark: 4.25)
        event = _origin_event(SimpleNamespace(tracker=tracker), object(),
                              allow_foreign_world=False)
        self.assertEqual(event['distance_to_statue'], 4.25)


if __name__ == '__main__':
    import unittest
    unittest.main()
