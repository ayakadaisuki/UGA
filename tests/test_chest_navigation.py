import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from uga.chest_navigation import ChestNavigationClient, NavigationDecision, parse_navigation_response
from uga.gs_client import GameScalingError
from uga.chest_search import (ChestNavigationPolicy, navigation_action, validate_action,
                              _MAX_UNCERTAIN_SCANS, _MAX_ROUTE_GATE_CAMERA_TURNS,
                               _UNCERTAIN_SCAN_CHOICES)
from uga.gs_protocol import Chunk


def response(value, finish='stop', content=None):
    return json.dumps({'choices': [{'finish_reason': finish,
                                    'message': {'role': 'assistant', 'content':
                                                json.dumps(value) if content is None else content}}]}).encode()


GOOD = {'target_bearing_deg': -42, 'travel_bearing_deg': -20, 'approach': 'medium',
        'confidence': .9, 'target_visible': True, 'target_kind': 'exquisite_chest',
        'path_clear': True}


class NavigationProtocolTests(unittest.TestCase):
    def test_parses_relative_bearings_and_approach(self):
        result = parse_navigation_response(response(GOOD))
        self.assertEqual(result, NavigationDecision(-42, -20, 'medium', .9, True,
                                                    'exquisite_chest', True))

    def test_accepts_complete_json_code_fence_without_relaxing_schema(self):
        content = '```json\n' + json.dumps(GOOD) + '\n```'
        result = parse_navigation_response(response(GOOD, content=content))
        self.assertEqual(result, NavigationDecision(-42, -20, 'medium', .9, True,
                                                    'exquisite_chest', True))

    def test_rejects_incomplete_and_invalid_structured_output(self):
        cases = [({}, 'stop'), ({**GOOD, 'confidence': 1.1}, 'stop'),
                 ({**GOOD, 'target_bearing_deg': 181}, 'stop'),
                 ({**GOOD, 'approach': 'open'}, 'stop'),
                 ({**GOOD, 'path_clear': 1}, 'stop'),
                 ({**GOOD, 'extra': 'field'}, 'stop'), (GOOD, 'length')]
        for value, finish in cases:
            with self.subTest(value=value, finish=finish), self.assertRaises(GameScalingError):
                parse_navigation_response(response(value, finish))

    def test_model_request_contains_only_full_image_and_navigation_context(self):
        image = Image.new('RGB', (1920, 1080), 'navy')
        client = ChestNavigationClient()
        payload = json.dumps({'choices': [{'finish_reason': 'stop', 'message': {
            'role': 'assistant', 'content': json.dumps(GOOD)}}]}).encode()
        with patch('uga.chest_navigation._post', return_value=payload) as post:
            result = client.act(image, context='previous short step')
        sent = json.loads(post.call_args.args[1])
        self.assertEqual(result.approach, 'medium')
        self.assertIn('previous short step', sent['messages'][1]['content'][0]['text'])
        self.assertIn('minimap is optional', sent['messages'][0]['content'])
        self.assertIn('target_bearing_deg is your model-selected camera search/scan direction',
                      sent['messages'][0]['content'])
        self.assertIn('do not repeat it', sent['messages'][0]['content'])
        self.assertNotIn('120 to 180 degrees', sent['messages'][0]['content'])
        self.assertEqual(sent['temperature'], 0.0)
        self.assertEqual(len(sent['messages'][1]['content']), 2)
        self.assertEqual(post.call_args.args[0], 18081)


class NavigationControlTests(unittest.TestCase):
    def decision(self, **changes):
        return NavigationDecision(**(GOOD | changes))

    def test_relative_bearing_and_approach_map_to_short_motor_pulses(self):
        cases = [
            (self.decision(travel_bearing_deg=-18), -72, ('W',), -72, 190),
            (self.decision(travel_bearing_deg=42, approach='near'), 168, ('W',), 168, 104),
            (self.decision(travel_bearing_deg=100), 400, (), 400, 0),
            (self.decision(travel_bearing_deg=-80, approach='blocked', path_clear=False), -320, (), -320, 0),
        ]
        for decision, dx, keys, expected_dx, duration in cases:
            with self.subTest(decision=decision):
                action = navigation_action(decision)
                self.assertEqual(action.dx, expected_dx)
                self.assertEqual(action.keys, keys)
                self.assertEqual(action.ms, duration)
                self.assertIsNone(validate_action(action, allowed_keys=frozenset({'W', 'A', 'D'})))
                self.assertLessEqual(action.ms, 280)

    def test_low_confidence_never_dispatches_forward_motion(self):
        for confidence in (0, .1, .249):
            with self.subTest(confidence=confidence):
                action = navigation_action(self.decision(confidence=confidence,
                                                         target_visible=False,
                                                         approach='not_found'))
                self.assertEqual(action.id, 'abort')
                self.assertFalse(action.keys)
                self.assertEqual(action.ms, 0)
                self.assertIsNone(validate_action(action, allowed_keys=frozenset({'W', 'A', 'D'})))

    def test_interaction_range_only_requests_independent_stop(self):
        action = navigation_action(self.decision(approach='interaction'))
        self.assertEqual(action.id, 'finish')
        self.assertFalse(action.keys)
        fallback = navigation_action(self.decision(approach='interaction', target_kind='unknown'))
        self.assertEqual(fallback.id, 'navigate')
        self.assertIsNone(validate_action(fallback, allowed_keys=frozenset({'W', 'A', 'D'})))

    def test_finish_uses_the_canonical_search_primitive(self):
        finish = navigation_action(self.decision(approach='interaction', target_visible=True,
                                                 target_kind='exquisite_chest', confidence=.9))
        self.assertEqual(finish.id, 'finish')
        self.assertIsNone(validate_action(finish))

    def test_align_before_walk_uses_a_turn_only_decision_then_w_only(self):
        frame = self.decision(approach='medium', travel_bearing_deg=20)
        turn = navigation_action(frame, align_before_walk=True)
        self.assertEqual((turn.dx, turn.dy, turn.keys, turn.ms), (80, 0, (), 0))
        self.assertIsNone(validate_action(turn, allowed_keys={'W'}))

        aligned = self.decision(approach='medium', travel_bearing_deg=3)
        walk = navigation_action(aligned, align_before_walk=True)
        self.assertEqual((walk.dx, walk.dy, walk.keys), (0, 0, ('W',)))
        self.assertGreater(walk.ms, 0)
        self.assertIsNone(validate_action(walk, allowed_keys={'W'}))

    def test_closed_forward_gate_allows_only_model_selected_camera_turn(self):
        client = Mock()
        client.act.return_value = self.decision(travel_bearing_deg=18, approach='not_found',
                                                target_visible=False, target_kind='unknown')
        policy = ChestNavigationPolicy(client, route_context='从默认视角原地转向身后。',
                                       align_before_walk=True)
        policy.set_forward_gate(False)
        proposal = policy.act(Image.new('RGB', (1920, 1080)))
        self.assertEqual(proposal.action.keys, ())
        self.assertEqual(proposal.action.dx, 72)
        context = client.act.call_args.kwargs['context']
        self.assertIn('Independent chest-marker forward gate is closed', context)
        self.assertNotIn('coordinates', context)

        client.act.return_value = self.decision(travel_bearing_deg=0, approach='medium')
        policy.set_forward_gate(True)
        admitted = policy.act(Image.new('RGB', (1920, 1080)))
        self.assertEqual(admitted.action.keys, ('W',))

    def test_bounded_exploration_moves_before_target_acquisition(self):
        decision = self.decision(target_bearing_deg=0, travel_bearing_deg=0,
                                 approach='not_found', confidence=.35,
                                 target_visible=False, target_kind='unknown', path_clear=True)
        action = navigation_action(decision, align_before_walk=True, forward_gate=False,
                                   explore_before_acquisition=True)
        self.assertEqual(action.id, 'explore')
        self.assertEqual((action.dx, action.dy, action.keys), (0, 0, ('W',)))
        self.assertGreater(action.ms, 0)
        self.assertLessEqual(action.ms, 120)
        self.assertIsNone(validate_action(action, allowed_keys={'W'}))

        slight_heading = self.decision(target_bearing_deg=0, travel_bearing_deg=-12,
                                       approach='not_found', confidence=.35,
                                       target_visible=False, target_kind='unknown',
                                       path_clear=True)
        slight_step = navigation_action(slight_heading, align_before_walk=True,
                                        forward_gate=False, explore_before_acquisition=True)
        self.assertEqual(slight_step.id, 'explore')
        self.assertEqual(slight_step.keys, ('W',))
        self.assertLessEqual(slight_step.ms, 120)

        scan_heading = self.decision(target_bearing_deg=-15, travel_bearing_deg=0,
                                     approach='not_found', confidence=.4,
                                     target_visible=False, target_kind='unknown',
                                     path_clear=True)
        scan_step = navigation_action(scan_heading, align_before_walk=True,
                                      forward_gate=False, explore_before_acquisition=True)
        self.assertEqual(scan_step.id, 'navigate')
        self.assertFalse(scan_step.keys)
        self.assertEqual(scan_step.dx, -60)

        for changes in (
                {'confidence': .29},
                {'path_clear': False},
                {'target_visible': True, 'approach': 'far'},
                {'approach': 'uncertain'},
                {'exploration_turn_required': True}):
            with self.subTest(changes=changes):
                turn_required = changes.pop('exploration_turn_required', False)
                candidate = NavigationDecision(**(GOOD | {
                    'target_bearing_deg': 0, 'travel_bearing_deg': 0,
                    'approach': 'not_found', 'confidence': .35,
                    'target_visible': False, 'target_kind': 'unknown', 'path_clear': True,
                } | changes))
                blocked = navigation_action(candidate, align_before_walk=True,
                                            forward_gate=False,
                                            explore_before_acquisition=True,
                                            exploration_turn_required=turn_required)
                self.assertNotEqual(blocked.id, 'explore')

    def test_route_policy_context_includes_pre_acquisition_exploration_and_stays_bounded(self):
        client = Mock()
        client.act.return_value = self.decision(target_bearing_deg=0, travel_bearing_deg=0,
                                                approach='not_found', confidence=.4,
                                                target_visible=False, target_kind='unknown',
                                                path_clear=True)
        policy = ChestNavigationPolicy(client, route_context='沿安全地面先探索，看到目标后再靠近。',
                                       align_before_walk=True, explore_before_acquisition=True)
        policy.set_forward_gate(False)
        frame = Image.new('RGB', (1920, 1080))
        for _ in range(5):
            proposal = policy.act(frame)
            context = client.act.call_args.kwargs['context']
            self.assertIn('Exploration phase', context)
            self.assertIn('Do not wait for the chest or marker', context)
            self.assertLess(len(context), 2048)
            self.assertEqual(proposal.action.id, 'explore')
            policy.remember(proposal)
        self.assertEqual(policy.exploration_steps_since_turn, 5)
        blocked = policy.act(frame)
        context = client.act.call_args.kwargs['context']
        self.assertIn('Straight-ahead exploration streak exhausted after 5', context)
        self.assertEqual(blocked.action.id, 'abort')
        client.act.return_value = self.decision(target_bearing_deg=45, travel_bearing_deg=0,
                                                approach='not_found', confidence=.4,
                                                target_visible=False, target_kind='unknown',
                                                path_clear=True)
        scan = policy.act(frame)
        self.assertEqual(scan.action.id, 'navigate')
        self.assertFalse(scan.action.keys)
        policy.remember(scan)
        self.assertEqual(policy.exploration_steps_since_turn, 0)
        self.assertEqual(len(policy.history), 3)

    def test_unresolved_target_bearing_can_select_camera_scan_but_never_walk(self):
        decision = self.decision(target_bearing_deg=175, travel_bearing_deg=0,
                                 approach='not_found', confidence=.55,
                                 target_visible=False, path_clear=False)
        action = navigation_action(decision, forward_gate=False)
        self.assertEqual(action.dx, 700)
        self.assertFalse(action.keys)
        self.assertEqual(action.ms, 0)
        self.assertIsNone(validate_action(action, allowed_keys={'W'}))

    def test_model_selected_camera_turn_respects_per_action_cap(self):
        decision = self.decision(travel_bearing_deg=150, approach='uncertain',
                                 path_clear=False, confidence=.6, target_visible=False)
        action = navigation_action(decision, forward_gate=False, max_turn_deg=45)
        self.assertEqual(action.dx, 180)
        self.assertFalse(action.keys)
        self.assertEqual(action.ms, 0)
        self.assertIsNone(validate_action(action, allowed_keys={'W'}))

    def test_route_camera_turns_are_single_initial_then_small_and_bounded(self):
        client = Mock()
        client.act.return_value = self.decision(travel_bearing_deg=150,
                                                approach='uncertain', path_clear=False,
                                                confidence=.6, target_visible=False)
        policy = ChestNavigationPolicy(client, route_context='从默认视角原地转向身后。',
                                       align_before_walk=True)
        policy.set_forward_gate(False)
        frame = Image.new('RGB', (1920, 1080))

        first = policy.act(frame)
        self.assertEqual((first.action.dx, first.action.keys), (600, ()))
        self.assertIn('rearward camera turn once', client.act.call_args.kwargs['context'])
        policy.remember(first)
        self.assertEqual(policy.camera_only_turns, 1)

        second = policy.act(frame)
        self.assertEqual((second.action.dx, second.action.keys), (80, ()))
        self.assertIn('already been dispatched', client.act.call_args.kwargs['context'])
        self.assertIn('at most 20 degrees', client.act.call_args.kwargs['context'])
        policy.remember(second)

        for _ in range(2, _MAX_ROUTE_GATE_CAMERA_TURNS):
            proposal = policy.act(frame)
            self.assertEqual((proposal.action.dx, proposal.action.keys), (80, ()))
            policy.remember(proposal)
        self.assertEqual(policy.camera_only_turns, _MAX_ROUTE_GATE_CAMERA_TURNS)
        stopped = policy.act(frame)
        self.assertEqual(stopped.action.id, 'abort')
        self.assertEqual(stopped.trace['policy_stop'], 'route_camera_turn_budget_exhausted')
        self.assertEqual(stopped.trace['camera_only_turns'], _MAX_ROUTE_GATE_CAMERA_TURNS)

    def test_zero_heading_with_closed_gate_stops_without_auto_turning(self):
        client = Mock()
        client.act.return_value = self.decision(target_bearing_deg=0, travel_bearing_deg=0,
                                                approach='not_found', confidence=.3,
                                                target_visible=False)
        policy = ChestNavigationPolicy(client, route_context='从默认视角原地转向身后。',
                                       align_before_walk=True)
        policy.set_forward_gate(False)
        proposal = policy.act(Image.new('RGB', (1920, 1080)))
        self.assertEqual(proposal.action.id, 'abort')
        self.assertFalse(proposal.action.keys)
        self.assertEqual(proposal.action.ms, 0)
        context = client.act.call_args.kwargs['context']
        self.assertIn('Independent chest-marker forward gate is closed', context)
        self.assertIn('转向身后', context)

    def test_navigation_policy_passes_bounded_route_text_and_alignment_mode(self):
        client = Mock()
        client.act.return_value = self.decision(approach='medium', travel_bearing_deg=0)
        route = '沿桥头两盏灯之间前往楼梯右侧。'
        policy = ChestNavigationPolicy(client, route_context=route, align_before_walk=True)
        proposal = policy.act(Image.new('RGB', (1920, 1080)))
        client.act.assert_called_once()
        self.assertIn(route, client.act.call_args.kwargs['context'])
        self.assertEqual(proposal.action.keys, ('W',))
        with self.assertRaisesRegex(ValueError, 'route_context'):
            ChestNavigationPolicy(client, route_context='x' * 1025)
        with self.assertRaisesRegex(ValueError, 'align_before_walk'):
            ChestNavigationPolicy(client, align_before_walk=1)

    def test_navigation_policy_commits_only_model_decisions(self):
        client = Mock()
        client.act.return_value = self.decision()
        policy = ChestNavigationPolicy(client)
        proposal = policy.act(Image.new('RGB', (1920, 1080)))
        client.act.assert_called_once()
        self.assertEqual(proposal.action.id, 'navigate')
        self.assertEqual(policy.history, [])
        policy.remember(proposal)
        self.assertEqual(len(policy.history), 1)
        self.assertIn('id', policy.history[0])
        self.assertIn('keys', policy.history[0])
        self.assertNotIn('navigation', policy.history[0])

    def test_uncertain_scan_is_limited_to_model_chosen_camera_only_turn(self):
        nav_client = Mock()
        nav_client.act.return_value = self.decision(confidence=0, target_visible=False,
                                                   approach='not_found')
        scan_client = Mock()
        selected = _UNCERTAIN_SCAN_CHOICES[0]
        scan_client.act.return_value = SimpleNamespace(chunk=selected, error=None)
        policy = ChestNavigationPolicy(nav_client, scan_client)
        frame = Image.new('RGB', (1920, 1080))

        proposal = policy.act(frame)
        self.assertEqual(proposal.action, selected)
        self.assertEqual(proposal.action.steps, ((),) * 6)
        self.assertEqual(proposal.action.dy, 0)
        self.assertEqual(proposal.action.dz, 0)
        self.assertTrue(proposal.trace['scan_fallback'] == 'camera_only')
        self.assertEqual(policy.uncertain_scans, 1)
        policy.remember(proposal)
        scan_client.remember.assert_called_once_with(scan_client.act.return_value)

    def test_uncertain_scan_reverses_candidate_order_each_turn(self):
        nav_client = Mock()
        nav_client.act.return_value = self.decision(confidence=0, target_visible=False,
                                                   approach='not_found')
        scan_client = Mock()
        scan_client.act.side_effect = [
            SimpleNamespace(chunk=_UNCERTAIN_SCAN_CHOICES[0], error=None),
            SimpleNamespace(chunk=_UNCERTAIN_SCAN_CHOICES[0], error=None),
        ]
        policy = ChestNavigationPolicy(nav_client, scan_client)
        frame = Image.new('RGB', (1920, 1080))
        first = policy.act(frame)
        policy.remember(first)
        second = policy.act(frame)
        self.assertEqual(first.action.dx, -500)
        self.assertEqual(second.action.dx, -500)
        self.assertEqual(scan_client.set_action_choices.call_args_list[0].args[0],
                         _UNCERTAIN_SCAN_CHOICES)
        self.assertEqual(scan_client.set_action_choices.call_args_list[1].args[0],
                         tuple(reversed(_UNCERTAIN_SCAN_CHOICES)))

    def test_uncertain_scan_rejects_non_candidate_actions_and_stops_at_budget(self):
        nav_client = Mock()
        nav_client.act.return_value = self.decision(confidence=0, target_visible=False,
                                                   approach='not_found')
        scan_client = Mock()
        scan_client.act.return_value = SimpleNamespace(
            chunk=Chunk(0, 0, 0, (('W',),) + ((),) * 5), error=None)
        policy = ChestNavigationPolicy(nav_client, scan_client)
        frame = Image.new('RGB', (1920, 1080))
        proposal = policy.act(frame)
        self.assertEqual(proposal.action.id, 'abort')
        self.assertEqual(proposal.trace['scan_fallback'], 'invalid_scan')
        self.assertEqual(policy.uncertain_scans, 0)

        scan_client.act.return_value = SimpleNamespace(chunk=_UNCERTAIN_SCAN_CHOICES[0], error=None)
        policy.uncertain_scans = _MAX_UNCERTAIN_SCANS
        proposal = policy.act(frame)
        self.assertEqual(proposal.action.id, 'abort')
        self.assertEqual(proposal.trace['scan_fallback'], 'budget_exhausted')
        scan_client.act.assert_called_once()


if __name__ == '__main__':
    unittest.main()
