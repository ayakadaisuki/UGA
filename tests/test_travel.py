"""Offline travel traces: observations, admitted chunks and receipts only."""
from dataclasses import replace
from unittest import TestCase

from uga.gs_client import GameScalingClient
from uga.gs_protocol import Chunk, parse_action
from uga.travel import TravelObservation, TravelPolicy


GROUND = TravelObservation(0, world=True, mode='ground', distance_m=43,
                           safe_directions=('forward', 'left', 'right'))
GLIDE = replace(GROUND, mode='falling', glide_requested=True, stamina=.65,
                landing_direction='left')


def commit(policy, decision, action=None):
    action = action or decision.action_id
    chunk = decision.choices[decision.action_ids.index(action)]
    policy.record_sent(decision, chunk)


class TravelTests(TestCase):
    def test_only_confirmed_directions_and_no_carry(self):
        d = TravelPolicy().step(replace(GROUND, safe_directions=['right', 'forward']))
        self.assertEqual(d.action_ids, ('move_forward', 'move_right', 'wait'))
        self.assertEqual(d.action_id, 'move_forward')
        # Only configures the local grammar. No network/capture/driver is opened.
        GameScalingClient('offline grammar validation').set_action_choices(d.choices)
        for aid, chunk in zip(d.action_ids, d.choices, strict=True):
            self.assertEqual(parse_action(chunk.history_text), chunk)
            self.assertEqual(d.action_for(chunk), aid)
            self.assertEqual(chunk.steps[-1], ())
        with self.assertRaises(ValueError):
            d.action_for(Chunk(0, 0, 0, (('F',),) * 6))

    def test_unconfirmed_world_and_missing_marker_send_no_input(self):
        for o in (replace(GLIDE, world=False), replace(GLIDE, distance_m=None), TravelObservation(0)):
            with self.subTest(o=o):
                self.assertEqual(TravelPolicy().step(o).action_ids, ('wait',))

    def test_unknown_footing_can_look_not_walk_or_jump(self):
        for o in (replace(GLIDE, mode='unknown'), replace(GROUND, safe_directions=())):
            d = TravelPolicy().step(o)
            self.assertEqual(d.action_id, 'wait')
            self.assertEqual(set(d.action_ids), {'wait', 'look_left', 'look_right'})
            self.assertTrue(all(not any(c.steps) for c in d.choices))
            GameScalingClient('offline').set_action_choices(d.choices)

    def test_low_stamina_latches_through_missing_bar_until_verified_recovery(self):
        p = TravelPolicy()
        for i, stamina in enumerate((1/3, None, .40)):
            d = p.step(replace(GROUND, frame_id=i, stamina=stamina))
            self.assertEqual((d.intent, d.action_ids), ('rest', ('wait',)))
        self.assertEqual(p.step(replace(GROUND, frame_id=3, stamina=.55)).intent, 'walk')

    def test_safe_landing_precedes_rest_and_proximity_in_air_or_water(self):
        for mode in ('gliding', 'swimming', 'climbing'):
            with self.subTest(mode=mode):
                p = TravelPolicy()
                air = replace(GLIDE, mode=mode, stamina=.15, distance_m=2)
                d = p.step(air)
                self.assertFalse(d.terminal)
                self.assertEqual((d.intent, d.action_ids), ('seek_landing', ('move_left', 'wait')))
                no_bank = p.step(replace(air, frame_id=1, landing_direction=None))
                self.assertEqual(no_bank.action_ids, ('wait',))
                ground = p.step(replace(GROUND, frame_id=2, stamina=None))
                self.assertEqual(ground.intent, 'rest')

    def test_no_blind_launch_no_unconfirmed_wing(self):
        for o in (replace(GLIDE, glide_requested=False), replace(GLIDE, stamina=None),
                  replace(GLIDE, landing_direction=None), replace(GLIDE, stamina=.40),
                  replace(GLIDE, mode='ground', safe_directions=('right',))):
            with self.subTest(o=o):
                self.assertEqual(TravelPolicy().step(o).action_ids, ('wait',))

    def test_takeoff_observe_fall_deploy_then_steer_without_toggling(self):
        p = TravelPolicy()
        jump = p.step(replace(GLIDE, mode='ground'))
        self.assertEqual((jump.intent, jump.action_id), ('takeoff', 'jump'))
        commit(p, jump)
        deploy = p.step(replace(GLIDE, frame_id=1))
        self.assertEqual((deploy.intent, deploy.action_id), ('deploy_glider', 'jump'))
        self.assertEqual(deploy.choices[0].steps, (('Space',), (), (), (), (), ()))
        commit(p, deploy)
        for i in (2, 3):
            wings_seen = p.step(replace(GLIDE, frame_id=i, mode='gliding'))
            self.assertEqual(wings_seen.action_ids, ('move_left', 'wait'))
        on_ground = p.step(replace(GROUND, frame_id=4, distance_m=2))
        self.assertTrue(on_ground.terminal)
        self.assertEqual(on_ground.reason, 'near_marker')

    def test_repeated_falling_has_a_hard_tap_budget_and_observation_gaps(self):
        p = TravelPolicy(max_glide_attempts=2)
        actions = []
        for i in range(10):
            d = p.step(replace(GLIDE, frame_id=i))
            if d.terminal:
                break
            actions.append(d.action_id)
            commit(p, d)
        self.assertEqual(actions, ['jump', 'wait', 'jump', 'wait'])
        self.assertEqual(d.reason, 'glide_budget')
        self.assertTrue(d.terminal)
        self.assertEqual(d.action_ids, ('wait',))

    def test_takeoff_retry_budget_cannot_consume_the_airborne_deployment(self):
        p = TravelPolicy(max_glide_attempts=1)
        launch = p.step(replace(GLIDE, mode='ground'))
        commit(p, launch)
        still_grounded = p.step(replace(GLIDE, mode='ground', frame_id=1))
        self.assertEqual(still_grounded.action_ids, ('wait',))
        falling = p.step(replace(GLIDE, frame_id=2))
        self.assertEqual((falling.intent, falling.action_id), ('deploy_glider', 'jump'))
        commit(p, falling)
        self.assertTrue(p.step(replace(GLIDE, mode='ground', frame_id=3)).terminal)

    def test_detour_excludes_the_actual_failed_motion_not_an_assumed_forward(self):
        p = TravelPolicy(stall_after=1)
        d = p.step(GROUND)
        commit(p, d, 'move_right')
        detour = p.step(replace(GROUND, frame_id=1))
        self.assertEqual(detour.intent, 'recover')
        self.assertEqual(set(detour.action_ids), {'wait', 'move_forward', 'move_left'})

    def test_proposals_and_waits_are_not_motion_attempts(self):
        p = TravelPolicy(stall_after=1)
        for i in range(8):
            d = p.step(replace(GROUND, frame_id=i))
            self.assertEqual(d.intent, 'walk')
            if i % 2:
                commit(p, d, 'wait')
        commit(p, p.step(replace(GROUND, frame_id=8)))
        self.assertEqual(p.step(replace(GROUND, frame_id=9)).intent, 'recover')

    def test_stalled_trace_tries_only_safe_detours_then_stops(self):
        p = TravelPolicy(stall_after=2, max_recoveries=2)
        recoveries = []
        for i in range(15):
            d = p.step(replace(GROUND, frame_id=i))
            if d.terminal:
                break
            if d.intent == 'recover':
                self.assertEqual(set(d.action_ids), {'wait', 'move_left', 'move_right'})
                recoveries.append(d.action_id)
            commit(p, d)
        self.assertEqual(recoveries, ['move_left', 'move_right'])
        self.assertTrue(d.terminal)
        self.assertEqual(d.reason, 'recovery_budget')
        self.assertIs(p.step(replace(GROUND, frame_id=100, distance_m=0)), d)

    def test_stall_without_verified_detour_allows_look_not_blind_backstep(self):
        p = TravelPolicy(stall_after=1, max_recoveries=1)
        commit(p, p.step(GROUND))
        o = replace(GROUND, frame_id=1, safe_directions=('forward',))
        d = p.step(o)
        self.assertEqual(set(d.action_ids), {'wait', 'look_left', 'look_right'})
        commit(p, d)
        self.assertEqual(p.step(replace(o, frame_id=2)).reason, 'recovery_budget')

    def test_rounding_tolerance_and_progress_reset_stall(self):
        p = TravelPolicy(stall_after=3)
        for i, distance in enumerate((43, 43, 42.6, 42, 42, 41.8, 40.9)):
            d = p.step(replace(GROUND, frame_id=i, distance_m=distance))
            self.assertEqual(d.intent, 'walk')
            commit(p, d)

    def test_revalidate_exact_decision_and_exact_chunk_once(self):
        p = TravelPolicy()
        old = p.step(GROUND)
        new = p.step(replace(GROUND, frame_id=1))
        for d in (old, replace(new)):
            with self.assertRaises(ValueError):
                commit(p, d)
        with self.assertRaises(ValueError):
            p.record_sent(new, Chunk(0, 0, 0, (('Shift', 'W'),) * 6))
        commit(p, new)
        with self.assertRaises(ValueError):
            commit(p, new)
        with self.assertRaises(ValueError):
            p.step(GROUND)

    def test_all_waits_also_run_out_of_steps(self):
        p = TravelPolicy(max_steps=2)
        for i in range(2):
            self.assertFalse(p.step(TravelObservation(i)).terminal)
        stop = p.step(TravelObservation(2))
        self.assertTrue(stop.terminal)
        self.assertEqual((stop.reason, stop.action_ids), ('step_budget', ('wait',)))
        with self.assertRaises(ValueError):
            commit(p, stop)

    def test_bad_measurements_and_budgets_are_rejected(self):
        invalid = ({'frame_id': -1}, {'world': 1}, {'mode': 'menu'}, {'glide_requested': 1},
                   {'stamina': float('nan')}, {'stamina': True}, {'stamina': 2},
                   {'distance_m': float('inf')}, {'distance_m': -1}, {'distance_m': '4m'},
                   {'safe_directions': 'left'}, {'safe_directions': ['left', 'left']},
                   {'safe_directions': ['jump']}, {'landing_direction': 'up'})
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(GROUND, **change)
        for change in ({'max_steps': True}, {'max_steps': 10**6}, {'max_glide_attempts': 0},
                       {'near_m': float('nan')}, {'max_recoveries': -1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                TravelPolicy(**change)
