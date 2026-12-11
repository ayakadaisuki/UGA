"""Offline regression tests for model-owned chest search.

Only deterministic PIL images and fakes are used. No desktop, native input,
model service, network connection, game asset or recorded play is required.
"""
from __future__ import annotations

import base64
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import BytesIO, StringIO
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from uga import chest_search as cs
from uga.gs_client import GameScalingClient, GameScalingError
from uga.chest_navigation import NavigationDecision, parse_navigation_response
from uga.gs_protocol import Chunk
from uga.file_policy import FilePlanner
from uga.native import build_plan
from uga.observation import describe_frame
from uga.oasis_chest import asset
from uga.oasis_search_witness import OasisSearchWitness
from uga.oasis_reset import terrain_anchor
from uga.planner import PlannerError
from uga.windows import WindowRef
from scripts import oasis_model_search as runner


PRIMITIVES = {action.id: action for action in cs.ACTIONS}
SAFE = {'safe': True, 'candidate': False, 'arrived': False}
TERMINAL = dict(SAFE, candidate=True, arrived=True, prompt='精致的宝箱',
                position=[2.0, 3.0], body={'inliers': 15})
CONFIG = {'allow_interact': False, 'reference_geometry': [1920, 1080],
          'travel_limit_px': 80, 'terminal_offset': [2, 3],
          'terminal_tolerance_px': 3, 'start_tolerance_px': 5}


def textured_frame(brighter=False):
    """Block noise survives describe_frame's BOX downsample as usable texture."""
    rng = random.Random(314159)
    base = 144 if brighter else 16
    pixels = bytes(base + rng.randrange(80) for _ in range(64 * 36 * 3))
    small = Image.frombytes('RGB', (64, 36), pixels)
    return small.resize((1920, 1080), Image.Resampling.NEAREST)


def raw_chunk(dx=0, dy=0, dz=0, groups=None):
    return Chunk(dx, dy, dz, tuple(groups or ((),) * 6))


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []
        self.on_pause = None

    def __call__(self):
        return self.now

    def pause(self, seconds):
        if seconds < 0:
            raise AssertionError('negative fake sleep')
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_pause is not None:
            self.on_pause(seconds)


class FakeDriver:
    def __init__(self, clock):
        self.clock = clock
        self._held = set()
        self.events = []
        self.plans = []
        self.journal = []
        self.active = True
        self.stopped = False
        self.release_count = 0

    @property
    def held(self):
        return tuple(sorted(self._held))

    def is_target_active(self):
        return self.active

    def stop_requested(self):
        return self.stopped

    def apply_look(self, dx, dy):
        self.events.append(('look', dx, dy))

    def press(self, key):
        self._held.add(key)
        self.events.append(('press', key))

    def release(self, key):
        if key in self._held:
            self.events.append(('release', key))
            self._held.remove(key)

    def release_all(self):
        self.release_count += 1
        for key in tuple(self.held):
            self.release(key)

    def execute(self, plan, *, cancel_check, carry):
        self.plans.append((plan, carry))
        if any(plan.look):
            self.apply_look(*plan.look)
        try:
            for segment in plan.segments:
                for key in segment.up:
                    self.release(key)
                for key in segment.down:
                    self.press(key)
                self.clock.pause(.033)
                cancel_check()
        finally:
            if not carry:
                self.release_all()
        return {'keys': list(plan.keys), 'look': list(plan.look),
                'slots': len(plan.segments), 'carried': list(self.held)}

    @property
    def inputs(self):
        return [event for event in self.events if event[0] in ('look', 'press')]


class FakeCapture:
    def __init__(self, frame, driver, sequence=None):
        self.frame = frame
        self.driver = driver
        self.sequence = list(sequence or [])
        self.calls = 0
        self.held_seen = []

    def __call__(self):
        self.held_seen.append(self.driver.held)
        value = self.sequence[self.calls] if self.calls < len(self.sequence) else self.frame
        self.calls += 1
        if isinstance(value, BaseException):
            raise value
        return value.copy()


class FakeWitness:
    def __init__(self, sequence=None, default=None):
        self.sequence = list(sequence or [])
        self.default = dict(SAFE if default is None else default)
        self.calls = 0
        self.held_seen = []

    def __call__(self, frame, held):
        self.held_seen.append(tuple(held))
        value = self.sequence[self.calls] if self.calls < len(self.sequence) else self.default
        self.calls += 1
        if isinstance(value, BaseException):
            raise value
        return deepcopy(value)


class FakePolicy:
    def __init__(self, driver, actions=(), callback=None):
        self.driver = driver
        self.actions = list(actions)
        self.callback = callback
        self.calls = 0
        self.resets = 0
        self.proposals = []
        self.remembered = []
        self.held_seen = []
        self.frames = []

    def reset(self):
        self.resets += 1
        self.remembered.clear()

    def act(self, frame):
        index = self.calls
        self.calls += 1
        self.held_seen.append(self.driver.held)
        self.frames.append(frame)
        if self.callback is not None:
            self.callback(index)
        if index >= len(self.actions):
            raise AssertionError('unexpected fallback/model call')
        action = self.actions[index]
        if isinstance(action, BaseException):
            raise action
        if isinstance(action, str):
            action = PRIMITIVES[action]
        trace = {'action_id': getattr(action, 'id', 'raw'), 'scene': 'model scene',
                 'reason': 'model reason', 'proposal_index': index}
        proposal = cs.Proposal(action, trace, trace.copy())
        self.proposals.append(proposal)
        return proposal

    def remember(self, proposal):
        if self.driver.held:
            raise AssertionError('remember called with held keys')
        self.remembered.append(proposal)


class SearchCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = textured_frame()
        cls.changed = textured_frame(True)
        if describe_frame(cls.frame)['quality'] != 'usable':
            raise AssertionError('test image must satisfy the real quality gate')

    def setUp(self):
        self.temp = TemporaryDirectory(prefix='chest-search-unittest-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.clock = FakeClock()
        self.driver = FakeDriver(self.clock)
        self.capture = FakeCapture(self.frame, self.driver)
        self.witness = FakeWitness()
        self.policy = FakePolicy(self.driver, ['finish'])
        self.trials = 0

    def run_search(self, *, policy=None, capture=None, witness=None, **options):
        self.trials += 1
        folder = self.root / f'trial-{self.trials}'
        arguments = dict(driver=self.driver, execute=True, seed=17, max_steps=6,
                         seconds=60, clock=self.clock, pause=self.clock.pause)
        arguments.update(options)
        report = cs.search(policy or self.policy, capture or self.capture,
                           witness or self.witness, folder, **arguments)
        self.folder = folder
        self.report = report
        self.trace = [json.loads(line) for line in
                      (folder / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(json.loads(json.dumps(report)),
                         json.loads((folder / 'report.json').read_text(encoding='utf-8')))
        self.assertEqual(report['held_after'], [])
        self.assertEqual(report['model_calls'], sum(row['kind'] == 'model_call' for row in self.trace))
        self.assertFalse(report['collected'])
        self.assertEqual(report['opened'], 0)
        return report

    def model_inputs(self, report=None):
        report = self.report if report is None else report
        return self.driver.inputs[report['setup_dispatched']:]

    def assert_rejected_without_motion(self, reason):
        self.assertEqual(self.report['stop'], reason)
        self.assertFalse(self.report['arrived'])
        self.assertEqual(self.report['model_actions_dispatched'], 0)
        self.assertEqual(self.model_inputs(), [])
        self.assertEqual(self.policy.remembered, [])


class SearchLoopTests(SearchCase):
    def test_preview_sends_no_input_or_setup_randomization_and_remembers_nothing(self):
        self.policy = FakePolicy(self.driver, ['forward'])
        report = self.run_search(execute=False)
        self.assertEqual(report['mode'], 'preview')
        self.assertEqual(report['stop'], 'preview_one_proposal')
        self.assertEqual(report['setup_dispatched'], 0)
        self.assertEqual(report['model_actions_dispatched'], 0)
        self.assertEqual(report['walk_requested_ms'], 0)
        self.assertEqual(self.driver.inputs, [])
        self.assertEqual(self.driver.plans, [])
        self.assertEqual((self.policy.calls, self.policy.resets), (1, 1))
        self.assertEqual(self.policy.remembered, [])
        self.assertFalse(next(row for row in self.trace if row['kind'] == 'decision')['executed'])

    def test_account_mask_is_optional_for_saved_frames_and_model_input(self):
        self.policy = FakePolicy(self.driver, ['finish'])
        self.run_search(mask_account=False)
        expected = self.frame.getpixel((1800, 1060))
        with Image.open(self.folder / 'frame-001.png') as saved:
            self.assertEqual(saved.getpixel((1800, 1060)), expected)
        self.assertEqual(self.policy.frames[0].getpixel((1800, 1060)), expected)
        self.assertFalse(self.report['account_masked'])

        self.clock = FakeClock()
        self.driver = FakeDriver(self.clock)
        self.capture = FakeCapture(self.frame, self.driver)
        self.witness = FakeWitness()
        self.policy = FakePolicy(self.driver, ['finish'])
        self.run_search(mask_account=True)
        with Image.open(self.folder / 'frame-001.png') as saved:
            self.assertEqual(saved.getpixel((1800, 1060)), (0, 0, 0))
        self.assertEqual(self.policy.frames[0].getpixel((1800, 1060)), (0, 0, 0))
        self.assertTrue(self.report['account_masked'])

    def test_key_allowlist_rejects_interaction_attack_menu_and_wheel_before_input(self):
        allowed = frozenset(('W', 'A', 'S', 'D', 'Up', 'Down', 'Left', 'Right', 'Space', 'Shift'))
        rejected = ((raw_chunk(groups=(('F',), (), (), (), (), ())), 'game_key_not_allowed'),
                    (raw_chunk(groups=(('E',), (), (), (), (), ())), 'game_key_not_allowed'),
                    (raw_chunk(groups=(('LB',), (), (), (), (), ())), 'game_key_not_allowed'),
                    (raw_chunk(dz=1), 'wheel_not_allowed'))
        for action, reason in rejected:
            with self.subTest(action=action, reason=reason):
                self.clock = FakeClock()
                self.driver = FakeDriver(self.clock)
                self.capture = FakeCapture(self.frame, self.driver)
                self.witness = FakeWitness()
                self.policy = FakePolicy(self.driver, [action])
                self.run_search(max_steps=1, allowed_keys=allowed)
                self.assert_rejected_without_motion('action_rejected:' + reason)

        allowed_chunk = raw_chunk(groups=(('W', 'D'), ('Space',), ('Shift',), (), (), ()))
        self.assertIsNone(cs.validate_action(allowed_chunk, allowed_keys=allowed))

    def test_no_progress_stops_on_final_movement_check(self):
        repeated_position = dict(SAFE, position=[4.0, 7.0])
        self.witness = FakeWitness([repeated_position] * 6)
        self.policy = FakePolicy(self.driver, ['forward_short', 'forward_short'])
        report = self.run_search(max_steps=2, max_no_progress=2)
        self.assertEqual(report['stop'], 'movement_not_verified')
        self.assertEqual(report['model_actions_dispatched'], 2)
        self.assertEqual(report['movement_checks'], 2)
        self.assertEqual(report['movement_verified'], 0)
        self.assertEqual(report['no_progress_streak'], 2)
        self.assertEqual(self.policy.calls, 2)
        self.assertEqual([row['kind'] for row in self.trace].count('post_action_observation'), 1)
        self.assertEqual(self.model_inputs(), [('press', 'W'), ('press', 'W')])

    def test_verified_motion_resets_no_progress_streak_and_missing_position_fails_closed(self):
        positions = ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0],
                     [1.0, 0.0], [1.1, 0.0], [1.1, 0.0], [2.0, 0.0])
        self.witness = FakeWitness([dict(SAFE, position=position) for position in positions])
        self.policy = FakePolicy(self.driver, ['forward_short'] * 3)
        report = self.run_search(max_steps=3, max_no_progress=2)
        self.assertEqual(report['stop'], 'decision_budget')
        self.assertEqual(report['movement_checks'], 3)
        self.assertEqual(report['movement_verified'], 2)
        self.assertEqual(report['no_progress_streak'], 0)

        self.clock = FakeClock()
        self.driver = FakeDriver(self.clock)
        self.capture = FakeCapture(self.frame, self.driver)
        self.witness = FakeWitness([dict(SAFE, position=[0.0, 0.0]),
                                    dict(SAFE, position=[0.0, 0.0]),
                                    dict(SAFE, position=[0.0, 0.0]), SAFE])
        self.policy = FakePolicy(self.driver, ['forward_short'])
        report = self.run_search(max_steps=1, max_no_progress=1)
        self.assertEqual(report['stop'], 'movement_not_verified')
        movement = next(row for row in self.trace if row['kind'] == 'movement_verification')
        self.assertIsNone(movement['delta'])
        self.assertFalse(movement['verified'])
        self.assertEqual(report['movement_verified'], 0)

    def test_camera_only_actions_do_not_require_position_progress(self):
        self.policy = FakePolicy(self.driver, ['look_right_small'])
        report = self.run_search(max_steps=1, max_no_progress=1)
        self.assertEqual(report['stop'], 'decision_budget')
        self.assertEqual(report['movement_checks'], 0)
        self.assertNotIn('post_action_observation', [row['kind'] for row in self.trace])
        self.assertEqual(self.model_inputs(), [('look', 80, 0)])

    def test_seed_repeats_bounded_setup_without_touching_global_random_state(self):
        state = random.getstate()
        setups = [cs.randomized_look(seed) for seed in range(30)]
        self.assertEqual(random.getstate(), state)
        self.assertEqual(cs.randomized_look(113), cs.randomized_look(113))
        self.assertGreater(len({tuple(setup) for setup in setups}), 20)
        for setup in setups:
            with self.subTest(setup=setup):
                self.assertTrue(all(abs(dx) <= 500 and abs(dy) <= 90 for dx, dy in setup))
                self.assertTrue(300 <= abs(sum(dx for dx, _ in setup)) <= 1700)
                self.assertTrue(all(dy == 0 for _, dy in setup[:-1]))

    def test_every_live_motion_is_exactly_a_model_proposal_after_setup(self):
        chunk = raw_chunk(31, -12, groups=(('W', 'D'), ('W',), (), (), (), ()))
        self.policy = FakePolicy(self.driver, ['look_left_small', 'forward_short', chunk, 'finish'])
        report = self.run_search()
        setup = [('look', dx, dy) for dx, dy in report['setup_looks']]
        self.assertEqual(self.driver.inputs[:len(setup)], setup)
        self.assertEqual(self.model_inputs(), [('look', -80, 0), ('press', 'W'),
                                               ('look', 60, -13), ('press', 'W'), ('press', 'D')])
        expected_plan = replace(build_plan(chunk), look=(round(chunk.dx * 1920 / 1000),
                                                          round(chunk.dy * 1080 / 1000)))
        self.assertEqual(self.driver.plans, [(expected_plan, False)])
        self.assertEqual(report['model_actions_dispatched'], 3)
        self.assertEqual(report['decisions'], 4)
        self.assertEqual(report['walk_requested_ms'], 200 + 2 * 33)
        dispatched_rows = [row for row in self.trace
                           if row['kind'] == 'decision' and row.get('dispatch_state') == 'completed']
        self.assertEqual(len(dispatched_rows), 3)
        self.assertTrue(all(row['executed'] is True and row['receipt']['completed']
                            and row['receipt']['input_confirmed'] for row in dispatched_rows))
        self.assertEqual(self.policy.remembered, self.policy.proposals[:3])
        self.assertTrue(all(not keys for keys in self.policy.held_seen))
        self.assertTrue(all(not keys for keys in self.capture.held_seen))
        self.assertTrue(all(not keys for keys in self.witness.held_seen))

    def test_finish_is_only_a_request_and_never_claims_unverified_success(self):
        report = self.run_search()
        self.assertEqual(report['stop'], 'model_finish_unverified')
        self.assertTrue(report['model_finish_requested'])
        self.assertFalse(report['arrived'])
        self.assertEqual(report['proof'], [])
        self.assertEqual(self.model_inputs(), [])
        self.assertEqual(self.policy.remembered, [])

    def test_two_independent_terminal_frames_after_model_motion_verify_live_stop(self):
        self.policy = FakePolicy(self.driver, ['forward_short'])
        self.witness = FakeWitness([SAFE, SAFE, SAFE, TERMINAL, TERMINAL])
        report = self.run_search()
        self.assertTrue(report['arrived'])
        self.assertEqual(report['stop'], 'verified_dry_stop')
        self.assertEqual((report['decisions'], report['model_actions_dispatched']), (1, 1))
        self.assertEqual(self.model_inputs(), [('press', 'W')])
        self.assertEqual(self.capture.calls, 5)
        self.assertIn(.28, self.clock.sleeps)
        self.assertEqual(len(report['proof']), 2)
        for name in report['proof']:
            self.assertTrue((self.folder / name).is_file())
        self.assertEqual(len([row for row in self.trace if row['kind'] == 'confirmation']), 1)

    def test_preview_terminal_evidence_is_never_counted_as_live_success(self):
        self.witness = FakeWitness([SAFE, TERMINAL, TERMINAL])
        report = self.run_search(execute=False)
        self.assertFalse(report['arrived'])
        self.assertEqual(report['stop'], 'preview_terminal')
        self.assertEqual(len(report['proof']), 2)
        self.assertEqual(report['setup_dispatched'], 0)
        self.assertEqual(report['decisions'], 0)
        self.assertEqual(self.policy.calls, 0)
        self.assertEqual(self.driver.inputs, [])

    def test_one_terminal_frame_cannot_pass_confirmation(self):
        self.witness = FakeWitness([SAFE, TERMINAL, SAFE, SAFE])
        report = self.run_search()
        self.assertFalse(report['arrived'])
        self.assertEqual(report['stop'], 'arrival_confirmation_failed')
        self.assertEqual(report['proof'], [])
        self.assertEqual(report['model_calls'], 0)
        self.assertEqual(self.policy.calls, 0)

    def test_confirmation_rejects_position_drift_prompt_change_and_one_missing_position(self):
        for second in (dict(TERMINAL, prompt='普通的宝箱'),):
            with self.subTest(second=second):
                self.witness = FakeWitness([SAFE, TERMINAL, second, SAFE])
                self.policy = FakePolicy(self.driver, ['finish'])
                report = self.run_search()
                self.assertFalse(report['arrived'])
                self.assertEqual(report['stop'], 'arrival_confirmation_failed')
                self.assertEqual(report['proof'], [])
                self.assertEqual(report['model_calls'], 0)
                self.assertEqual(self.policy.calls, 0)

    def test_stale_frame_after_arrival_confirmation_stops_without_dispatch_or_memory(self):
        self.policy = FakePolicy(self.driver, ['forward_short'])
        self.capture = FakeCapture(self.frame, self.driver,
                                   [self.frame, self.frame, self.frame, self.changed])
        self.witness = FakeWitness([SAFE, SAFE, TERMINAL, SAFE])
        report = self.run_search()
        self.assertEqual(report['stop'], 'arrival_confirmation_failed')
        self.assertFalse(report['arrived'])
        self.assertEqual(report['model_calls'], 1)
        self.assertEqual(report['model_actions_attempted'], 0)
        self.assertEqual(report['model_actions_dispatched'], 0)
        self.assertEqual(self.model_inputs(), [])
        self.assertEqual(self.capture.calls, 4)
        self.assertEqual(self.policy.remembered, [])
        row = next(row for row in self.trace if row['kind'] == 'decision')
        self.assertEqual(row['rejected'], 'arrival_confirmation_failed')
        self.assertFalse(row['executed'])

    def test_observation_arrival_confirmation_failure_prevents_model_call(self):
        self.capture = FakeCapture(self.frame, self.driver,
                                   [self.frame, self.frame, self.changed])
        self.witness = FakeWitness([SAFE, TERMINAL, SAFE])
        report = self.run_search()
        self.assertEqual(report['stop'], 'arrival_confirmation_failed')
        self.assertEqual(report['model_calls'], 0)
        self.assertEqual(report['decisions'], 0)
        self.assertEqual(report['model_actions_dispatched'], 0)
        self.assertEqual(self.model_inputs(), [])
        self.assertEqual(self.capture.calls, 3)
        self.assertEqual(self.policy.calls, 0)

    def test_terminal_found_after_inference_discards_the_pending_motion(self):
        self.policy = FakePolicy(self.driver, ['forward'])
        self.witness = FakeWitness([SAFE, SAFE, TERMINAL, TERMINAL])
        report = self.run_search()
        self.assertTrue(report['arrived'])
        self.assertEqual(report['stop'], 'verified_dry_stop')
        self.assertEqual(report['decisions'], 1)
        self.assertEqual(self.model_inputs(), [])
        self.assertEqual(self.policy.remembered, [])

    def test_initial_candidate_is_confirmed_without_assuming_a_fixed_start(self):
        self.witness = FakeWitness([SAFE, TERMINAL, TERMINAL])
        report = self.run_search(setup_look_override=[])
        self.assertTrue(report['arrived'])
        self.assertEqual(report['stop'], 'verified_dry_stop')
        self.assertEqual(self.driver.inputs, [])
        self.assertEqual(self.policy.calls, 0)

    def test_scene_change_during_inference_rejects_old_action_with_no_fallback(self):
        self.policy = FakePolicy(self.driver, ['forward'])
        self.capture = FakeCapture(self.frame, self.driver,
                                   [self.frame, self.frame, self.changed])
        self.run_search()
        self.assert_rejected_without_motion('scene_changed_during_inference')
        self.assertEqual(self.policy.calls, 1)
        row = next(row for row in self.trace if row['kind'] == 'decision')
        self.assertGreater(row['frame_delta'], 18)
        self.assertEqual(row['rejected'], 'scene_changed_during_inference')
        self.assertNotIn('stale_replan', row)
        self.assertNotIn('receipt', row)
        self.assertEqual(self.report['model_actions_attempted'], 0)
        self.assertEqual(self.report['walk_requested_ms'], 0)

    def test_opt_in_discards_stale_raw_proposal_without_input_or_memory(self):
        stale = raw_chunk(90, groups=(('W',),) * 6)
        self.policy = FakePolicy(self.driver, [stale])
        self.capture = FakeCapture(self.frame, self.driver,
                                   [self.frame, self.frame, self.changed])
        report = self.run_search(replan_on_stale=True, max_steps=1)
        self.assertEqual(report['stop'], 'decision_budget')
        self.assertEqual((report['model_calls'], report['decisions']), (1, 1))
        self.assertEqual(report['model_actions_attempted'], 0)
        self.assertEqual(report['model_actions_dispatched'], 0)
        self.assertEqual(report['walk_requested_ms'], 0)
        self.assertEqual(self.model_inputs(), [])
        self.assertEqual(self.driver.plans, [])
        self.assertEqual(self.policy.remembered, [])
        row = next(row for row in self.trace if row['kind'] == 'decision')
        self.assertGreater(row['frame_delta'], 18)
        self.assertEqual(row['rejected'], 'scene_changed_during_inference')
        self.assertEqual(row['stale_replan'], 1)
        self.assertNotIn('receipt', row)
        self.assertNotIn('dispatch_state', row)

    def test_replan_uses_fresh_observation_and_only_commits_later_fresh_action(self):
        self.policy = FakePolicy(self.driver, ['forward', 'right', 'finish'])
        self.capture = FakeCapture(self.changed, self.driver,
                                   [self.frame, self.frame, self.changed,
                                    self.changed, self.changed, self.changed, self.changed])
        report = self.run_search(replan_on_stale=True)
        self.assertEqual(report['stop'], 'model_finish_unverified')
        self.assertEqual((report['model_calls'], report['decisions']), (3, 3))
        self.assertEqual(report['model_actions_attempted'], 1)
        self.assertEqual(report['model_actions_dispatched'], 1)
        self.assertEqual(report['walk_requested_ms'], PRIMITIVES['right'].ms)
        self.assertEqual(self.model_inputs(), [('press', 'D')])
        self.assertEqual(self.policy.remembered, [self.policy.proposals[1]])
        self.assertEqual(self.policy.frames[0].getpixel((500, 500)),
                         self.frame.getpixel((500, 500)))
        self.assertEqual(self.policy.frames[1].getpixel((500, 500)),
                         self.changed.getpixel((500, 500)))
        rows = [row for row in self.trace if row['kind'] == 'decision']
        self.assertEqual(rows[0]['stale_replan'], 1)
        self.assertNotIn('receipt', rows[0])
        self.assertLessEqual(rows[1]['frame_delta'], 18)
        self.assertEqual(rows[1]['dispatch_state'], 'completed')
        self.assertTrue(rows[1]['executed'])
        self.assertTrue(all(not keys for keys in self.policy.held_seen))
        self.assertTrue(all(not keys for keys in self.capture.held_seen))

    def test_consecutive_stale_limit_stops_without_third_call_or_motion(self):
        self.policy = FakePolicy(self.driver, ['forward', 'look_right_small', 'right'])
        self.capture = FakeCapture(self.frame, self.driver,
                                   [self.frame, self.frame, self.changed,
                                    self.changed, self.frame])
        report = self.run_search(replan_on_stale=True, max_stale_replans=2)
        self.assert_rejected_without_motion('scene_unstable_during_inference')
        self.assertEqual((report['model_calls'], report['decisions']), (2, 2))
        self.assertEqual(self.policy.calls, 2)
        self.assertEqual(self.capture.calls, 5)
        self.assertEqual(report['model_actions_attempted'], 0)
        self.assertEqual(report['walk_requested_ms'], 0)
        rows = [row for row in self.trace if row['kind'] == 'decision']
        self.assertEqual([row['stale_replan'] for row in rows], [1, 2])
        self.assertTrue(all(row['rejected'] == 'scene_changed_during_inference' for row in rows))
        self.assertTrue(all('receipt' not in row for row in rows))

    def test_fresh_action_resets_consecutive_stale_limit(self):
        self.policy = FakePolicy(self.driver,
                                 ['forward', 'look_right_small', 'right', 'forward_short'])
        self.capture = FakeCapture(self.frame, self.driver,
                                   [self.frame, self.frame, self.changed,
                                    self.changed, self.changed, self.changed, self.frame,
                                    self.frame, self.changed])
        report = self.run_search(replan_on_stale=True, max_stale_replans=2)
        self.assertEqual(report['stop'], 'scene_unstable_during_inference')
        self.assertEqual((report['model_calls'], report['decisions']), (4, 4))
        self.assertEqual(report['model_actions_attempted'], 1)
        self.assertEqual(report['model_actions_dispatched'], 1)
        self.assertEqual(report['walk_requested_ms'], 0)
        self.assertEqual(self.model_inputs(), [('look', 80, 0)])
        self.assertEqual(self.policy.remembered, [self.policy.proposals[1]])
        stale_rows = [row for row in self.trace if row.get('stale_replan')]
        self.assertEqual([row['stale_replan'] for row in stale_rows], [1, 1, 2])
        self.assertTrue(all('receipt' not in row for row in stale_rows))

    def test_replan_continues_when_minimap_position_is_unknown(self):
        self.policy = FakePolicy(self.driver, ['forward_short'])
        self.witness = FakeWitness([SAFE, SAFE, SAFE,
                                    {'safe': False, 'reason': 'unknown_arena_position'}])
        report = self.run_search(max_steps=1)
        self.assertEqual(report['stop'], 'decision_budget')
        self.assertEqual(report['model_actions_attempted'], 1)
        self.assertEqual(report['model_actions_dispatched'], 1)
        self.assertEqual(report['walk_requested_ms'], 200)

    def test_only_hud_animation_does_not_invalidate_the_model_motion(self):
        hud_only = self.frame.copy()
        ImageDraw.Draw(hud_only).rectangle((0, 0, 1919, 120), fill='white')
        self.assertEqual(cs.frame_delta(self.frame, hud_only), 0)
        self.policy = FakePolicy(self.driver, ['look_right_small'])
        self.capture = FakeCapture(self.frame, self.driver,
                                   [self.frame, self.frame, hud_only])
        report = self.run_search(max_steps=1)
        self.assertEqual(report['model_actions_dispatched'], 1)
        self.assertEqual(self.model_inputs(), [('look', 80, 0)])

    def test_forward_gate_veto_retries_with_model_selected_camera_only_action(self):
        class GateAwareFakePolicy(FakePolicy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.forward_gates = []

            def set_forward_gate(self, allowed):
                self.forward_gates.append(allowed)

        self.policy = GateAwareFakePolicy(self.driver, ['forward', 'look_right_small'])
        self.witness = FakeWitness(default=dict(SAFE, forward_gate=False))
        report = self.run_search(max_steps=2, require_forward_gate=True)
        decisions = [row for row in self.trace if row['kind'] == 'decision']
        self.assertEqual(decisions[0]['rejected'], 'witness_motion_gate:marker_not_centered')
        self.assertTrue(decisions[0]['replanned_after_gate_veto'])
        self.assertTrue(decisions[1]['executed'])
        self.assertEqual(self.model_inputs(), [('look', 80, 0)])
        self.assertEqual(report['model_actions_dispatched'], 1)
        self.assertEqual(self.policy.forward_gates, [False, False, False])

    def test_required_witness_motion_gate_fails_closed_when_its_evidence_is_missing(self):
        self.policy = FakePolicy(self.driver, ['forward'])
        self.witness = FakeWitness([SAFE, SAFE, SAFE])
        report = self.run_search(require_forward_gate=True)
        self.assert_rejected_without_motion('witness_motion_gate:motion_gate_missing')
        self.assertTrue(report['witness_motion_gate_required'])

    def test_witness_motion_gate_rejects_forward_when_marker_is_off_center_or_missing(self):
        for target_marker in ({'xy': [367, 524], 'score': .94}, None):
            with self.subTest(target_marker=target_marker):
                self.clock = FakeClock()
                self.driver = FakeDriver(self.clock)
                self.capture = FakeCapture(self.frame, self.driver)
                self.policy = FakePolicy(self.driver, ['forward'])
                self.witness = FakeWitness([SAFE, SAFE,
                                            dict(SAFE, forward_gate=False,
                                                 target_marker=target_marker)])
                report = self.run_search(require_forward_gate=True)
                self.assert_rejected_without_motion('witness_motion_gate:marker_not_centered')
                self.assertEqual(report['walk_requested_ms'], 0)
                row = next(row for row in self.trace if row['kind'] == 'decision')
                self.assertFalse(row['executed'])
                self.assertEqual(row['verification_witness']['target_marker'], target_marker)

    def test_witness_motion_gate_allows_centered_forward_and_camera_only_alignment(self):
        self.policy = FakePolicy(self.driver, ['forward_short'])
        self.witness = FakeWitness([SAFE, SAFE,
                                    dict(SAFE, forward_gate=True,
                                         target_marker={'xy': [960, 524], 'score': .94})])
        report = self.run_search(max_steps=1, require_forward_gate=True)
        self.assertEqual(report['model_actions_dispatched'], 1)
        self.assertEqual(self.model_inputs(), [('press', 'W')])

        self.clock = FakeClock()
        self.driver = FakeDriver(self.clock)
        self.capture = FakeCapture(self.frame, self.driver)
        self.witness = FakeWitness([SAFE, SAFE,
                                    dict(SAFE, forward_gate=False,
                                         target_marker={'xy': [367, 524], 'score': .94})])
        self.policy = FakePolicy(self.driver, ['look_right_small'])
        self.run_search(max_steps=1, require_forward_gate=True)
        self.assertEqual(self.model_inputs(), [('look', 80, 0)])

    def test_witness_motion_gate_rejects_lateral_reverse_mixed_and_steering_walks(self):
        actions = (('left', 'forward_only'), ('right', 'forward_only'),
                   ('back', 'forward_only'),
                   (raw_chunk(groups=(('W', 'D'), (), (), (), (), ())), 'forward_only'),
                   (raw_chunk(dx=10, groups=(('W',), (), (), (), (), ())), 'forward_with_look'))
        for action, reason in actions:
            with self.subTest(action=getattr(action, 'id', action), reason=reason):
                self.clock = FakeClock()
                self.driver = FakeDriver(self.clock)
                self.capture = FakeCapture(self.frame, self.driver)
                self.witness = FakeWitness([SAFE, SAFE,
                                            dict(SAFE, forward_gate=True,
                                                 target_marker={'xy': [960, 524], 'score': .94})])
                self.policy = FakePolicy(self.driver, [action])
                report = self.run_search(max_steps=1, require_forward_gate=True)
                self.assertEqual(report['stop'], 'witness_motion_gate:' + reason)
                self.assertEqual(report['model_actions_attempted'], 0)
                self.assertEqual(report['walk_requested_ms'], 0)
                self.assertEqual(self.model_inputs(), [])

    def test_free_mode_records_but_does_not_veto_on_unsafe_witness(self):
        self.policy = FakePolicy(self.driver, ['right'])
        self.witness = FakeWitness([SAFE, SAFE, {'safe': False, 'reason': 'arena_boundary'}])
        report = self.run_search(max_steps=1, require_safe_witness=False)
        self.assertEqual(report['stop'], 'decision_budget')
        self.assertFalse(report['witness_safety_stop_required'])
        self.assertEqual(report['model_actions_dispatched'], 1)
        decision = next(row for row in self.trace if row['kind'] == 'decision')
        self.assertEqual(decision['verification_witness']['reason'], 'arena_boundary')
        self.assertEqual(self.model_inputs(), [('press', 'D')])

    def test_unusable_or_wrong_size_capture_stops_before_any_setup_or_model(self):
        for frame in (Image.new('RGB', (1920, 1080), 'black'),
                      Image.new('RGB', (1920, 1080), 'gray'),
                      self.frame.resize((1280, 720))):
            with self.subTest(size=frame.size, quality=describe_frame(frame)['quality']):
                self.capture = FakeCapture(frame, self.driver)
                self.policy = FakePolicy(self.driver, ['forward'])
                report = self.run_search()
                self.assertEqual(report['stop'], 'unusable_or_wrong_size_frame')
                self.assertFalse(report['arrived'])
                self.assertEqual(self.driver.inputs, [])
                self.assertEqual(self.policy.calls, 0)

    def test_loss_of_focus_cancel_deadline_and_f8_release_during_walk(self):
        for failure in ('target_inactive', 'cancelled', 'deadline', 'f8'):
            with self.subTest(failure=failure):
                self.clock = FakeClock()
                self.driver = FakeDriver(self.clock)
                self.capture = FakeCapture(self.frame, self.driver)
                self.witness = FakeWitness()
                self.policy = FakePolicy(self.driver, ['forward'])
                cancelled = [False]
                if failure == 'deadline':
                    self.policy.callback = lambda _: setattr(self.clock, 'now', .5)

                def interrupt(_seconds):
                    if 'W' not in self.driver.held:
                        return
                    if failure == 'target_inactive':
                        self.driver.active = False
                    elif failure == 'cancelled':
                        cancelled[0] = True
                    elif failure == 'deadline':
                        self.clock.now = .99
                        self.clock.on_pause = None
                    else:
                        self.driver.stopped = True

                self.clock.on_pause = interrupt
                report = self.run_search(cancelled=lambda: cancelled[0],
                                         seconds=1 if failure == 'deadline' else 60)
                self.assertEqual(report['stop'], failure)
                self.assertIn(('press', 'W'), self.model_inputs())
                self.assertIn(('release', 'W'), self.driver.events)
                self.assertEqual(self.driver.held, ())
                self.assertEqual(self.policy.remembered, [])
                self.assertEqual(self.policy.calls, 1)
                self.assertFalse(report['arrived'])
                self.assertEqual(report['model_actions_attempted'], 1)
                self.assertEqual(report['model_actions_dispatched'], 1)
                self.assertEqual(report['model_actions_interrupted'], 1)
                self.assertEqual(report['model_actions_uncertain'], 0)
                self.assertEqual(report['walk_requested_ms'], 540)
                row = next(row for row in self.trace if row['kind'] == 'decision')
                self.assertEqual(row['dispatch_state'], 'interrupted')
                self.assertIsNone(row['executed'])
                self.assertEqual(row['held_after'], [])
                self.assertEqual(row['receipt']['keys'], ['W'])
                self.assertEqual(row['receipt']['requested_ms'], 540)
                self.assertFalse(row['receipt']['completed'])
                self.assertTrue(row['receipt']['input_attempted'])
                self.assertTrue(row['receipt']['input_confirmed'])

    def test_raw_dispatch_interruption_is_uncertain_and_never_remembers_partial_chunk(self):
        chunk = raw_chunk(groups=(('W',),) * 6)
        self.policy = FakePolicy(self.driver, [chunk])

        def lose_focus_during_native_execution(_seconds):
            if 'W' in self.driver.held:
                self.driver.active = False

        self.clock.on_pause = lose_focus_during_native_execution
        report = self.run_search()
        self.assertEqual(report['stop'], 'target_inactive')
        self.assertEqual(report['model_actions_attempted'], 1)
        self.assertEqual(report['model_actions_dispatched'], 0)
        self.assertEqual(report['model_actions_interrupted'], 1)
        self.assertEqual(report['model_actions_uncertain'], 1)
        self.assertEqual(report['walk_requested_ms'], 198)
        self.assertIn(('press', 'W'), self.model_inputs())
        self.assertEqual(self.driver.held, ())
        self.assertEqual(self.policy.remembered, [])
        row = next(row for row in self.trace if row['kind'] == 'decision')
        self.assertEqual(row['dispatch_state'], 'interrupted')
        self.assertIsNone(row['executed'])
        self.assertEqual(row['held_after'], [])
        receipt = row['receipt']
        self.assertEqual(receipt['keys'], [])
        self.assertEqual(receipt['look'], [0, 0])
        self.assertEqual(receipt['requested_ms'], 198)
        self.assertFalse(receipt['completed'])
        self.assertTrue(receipt['input_attempted'])
        self.assertFalse(receipt['input_confirmed'])

    def test_sending_refusal_has_no_confirmed_input(self):
        setup_checks = len(cs.randomized_look(17))
        cancel_at = 12 + setup_checks
        guard_checks = [0]

        def refuse_at_dispatch_guard():
            guard_checks[0] += 1
            return guard_checks[0] == cancel_at

        self.policy = FakePolicy(self.driver, ['forward_short'])
        report = self.run_search(cancelled=refuse_at_dispatch_guard, max_steps=1)
        self.assertEqual(report['stop'], 'cancelled')
        self.assertEqual(guard_checks[0], cancel_at)
        self.assertEqual(report['model_actions_attempted'], 1)
        self.assertEqual(report['model_actions_dispatched'], 0)
        self.assertEqual(report['model_actions_interrupted'], 1)
        self.assertEqual(report['model_actions_uncertain'], 0)
        self.assertEqual(report['walk_requested_ms'], 200)
        self.assertEqual(self.model_inputs(), [])
        self.assertEqual(self.policy.remembered, [])
        row = next(row for row in self.trace if row['kind'] == 'decision')
        self.assertEqual(row['dispatch_state'], 'interrupted')
        self.assertIsNone(row['executed'])
        self.assertEqual(row['receipt']['requested_ms'], 200)
        self.assertFalse(row['receipt']['completed'])
        self.assertFalse(row['receipt']['input_attempted'])
        self.assertFalse(row['receipt']['input_confirmed'])

    def test_inference_exception_after_a_real_motion_has_no_fallback_or_held_key(self):
        for error in (PlannerError('model_offline'), TimeoutError('model_timeout')):
            with self.subTest(error=error):
                self.clock = FakeClock()
                self.driver = FakeDriver(self.clock)
                self.capture = FakeCapture(self.frame, self.driver)
                self.policy = FakePolicy(self.driver, ['forward_short', error])
                report = self.run_search()
                self.assertEqual(report['stop'], str(error))
                self.assertEqual(self.policy.calls, 2)
                self.assertEqual(report['model_actions_dispatched'], 1)
                self.assertEqual(self.model_inputs(), [('press', 'W')])
                self.assertEqual(len(self.policy.remembered), 1)
                self.assertEqual(self.driver.held, ())
                self.assertTrue(all(not held for held in self.policy.held_seen))

    def test_focus_loss_during_inference_discards_the_proposal(self):
        self.policy = FakePolicy(self.driver, ['forward'],
                                 callback=lambda _: setattr(self.driver, 'active', False))
        self.run_search()
        self.assert_rejected_without_motion('target_inactive')

    def test_abort_and_idle_budget_never_turn_into_search_motion(self):
        for actions, options, expected in ((['abort'], {}, 'model_abort'),
                                           (['observe'], {'max_idle': 1}, 'model_idle_budget')):
            with self.subTest(expected=expected):
                self.clock = FakeClock()
                self.driver = FakeDriver(self.clock)
                self.capture = FakeCapture(self.frame, self.driver)
                self.policy = FakePolicy(self.driver, actions)
                self.run_search(**options)
                self.assert_rejected_without_motion(expected)
                self.assertEqual(self.policy.calls, 1)

    def test_walk_budget_refuses_whole_action_without_shortening_or_fallback(self):
        self.policy = FakePolicy(self.driver, ['forward'])
        self.run_search(max_walk_ms=539)
        self.assert_rejected_without_motion('walk_budget')
        self.assertEqual(self.policy.calls, 1)

    def test_capture_failure_cleans_up_even_preexisting_held_keys(self):
        self.driver._held.add('W')
        report = self.run_search()
        self.assertEqual(report['stop'], 'held_during_observation')
        self.assertEqual(self.capture.calls, 0)
        self.assertIn(('release', 'W'), self.driver.events)
        self.assertEqual(self.driver.held, ())

    def test_budgets_and_live_driver_are_validated_before_capture(self):
        for options in ({'seed': True}, {'max_steps': 0}, {'max_steps': 181},
                        {'seconds': float('nan')}, {'seconds': float('inf')},
                        {'seconds': 0}, {'max_idle': 0}, {'max_walk_ms': 60001},
                        {'replan_on_stale': 1}, {'replan_on_stale': None},
                        {'max_stale_replans': True}, {'max_stale_replans': 0},
                        {'max_stale_replans': 61}, {'max_stale_replans': 1.5},
                        {'mask_account': 1}, {'allowed_keys': set()},
                        {'allowed_keys': ['W']}, {'allowed_keys': {'NotAKey'}},
                        {'max_no_progress': 0}, {'max_no_progress': 11},
                        {'max_no_progress': True}, {'min_progress_px': 0},
                        {'min_progress_px': 20.1}, {'min_progress_px': float('nan')}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                cs.search(self.policy, self.capture, self.witness, self.root / 'invalid', **options)
        with self.assertRaisesRegex(ValueError, 'explicitly bound driver'):
            cs.search(self.policy, self.capture, self.witness, self.root / 'no-driver', execute=True)
        self.assertEqual(self.capture.calls, 0)


class PolicyBoundaryTests(SearchCase):
    def test_exploration_primitive_bypasses_only_target_marker_gate_and_stays_bounded(self):
        explore = cs.SearchAction('explore', 'short model-qualified exploration',
                                  keys=('W',), ms=120)
        self.assertIsNone(cs.validate_action(explore, allowed_keys={'W'}))
        self.assertIsNone(cs.witness_motion_veto(
            explore, {'forward_gate': False, 'safe': True}, required=True))
        self.assertEqual(cs.witness_motion_veto(
            explore, {'safe': True}, required=True), 'motion_gate_missing')

        for invalid in (
                cs.SearchAction('explore', 'bad key', keys=('D',), ms=100),
                cs.SearchAction('explore', 'mixed look', dx=1, keys=('W',), ms=100),
                cs.SearchAction('explore', 'too long', keys=('W',), ms=121),
                cs.SearchAction('explore', 'zero duration', keys=('W',), ms=0)):
            with self.subTest(invalid=invalid):
                self.assertEqual(cs.validate_action(invalid), 'invalid_exploration_primitive')

        pursuit = cs.SearchAction('navigate', 'target approach', keys=('W',), ms=100)
        self.assertEqual(cs.witness_motion_veto(
            pursuit, {'forward_gate': False, 'safe': True}, required=True),
            'marker_not_centered')

    def test_json_goal_and_candidates_exclude_coordinates_referee_and_setup(self):
        requests = []

        def planner(url, model, goal, png, candidates, **options):
            requests.append({'goal': goal, 'candidates': candidates, 'png': png,
                             'url': url, 'model': model, 'options': options})
            return {'action_id': 'forward_short', 'scene': 'my visual observation',
                    'reason': 'my own reasoning'}

        hidden = dict(SAFE, position=[987.125, -653.875],
                      route_document='PRIVATE_ROUTE_MARKER', terminal_offset=[219.75, 880.25],
                      reference_geometry='PRIVATE_GEOMETRY_MARKER',
                      reason='PRIVATE_WITNESS_FEEDBACK')
        goals = []
        for seed in (101, 202):
            policy = cs.JsonSearchPolicy(planner=planner)
            self.assertEqual(policy.view_mode, 'concentric')
            self.witness = FakeWitness(default=hidden)
            self.run_search(policy=policy, seed=seed, max_steps=2)
            goals.append([row['goal'] for row in requests[-2:]])
        self.assertEqual(goals[0], goals[1], 'seed/setup/referee must not alter policy context')
        expected_candidates = [{'id': action.id, 'description': action.description}
                               for action in cs.ACTIONS]
        for request in requests:
            self.assertEqual(request['candidates'], expected_candidates)
            payload = json.dumps({'goal': request['goal'], 'candidates': request['candidates']},
                                 ensure_ascii=False)
            for secret in ('987.125', '-653.875', '219.75', '880.25', 'PRIVATE_ROUTE_MARKER',
                           'PRIVATE_GEOMETRY_MARKER', 'PRIVATE_WITNESS_FEEDBACK',
                           'terminal_offset', 'reference_geometry', 'setup_looks'):
                self.assertNotIn(secret, payload)
            with Image.open(BytesIO(request['png'])) as image:
                self.assertEqual(image.size, (1280, 720))
                self.assertEqual(image.getpixel((1270, 710)), (0, 0, 0))
            self.assertEqual(request['options']['timeout_s'], 30)
            self.assertTrue(request['options']['use_json_schema'])
            views = request['options']['additional_views']
            self.assertEqual(len(views), 2)
            self.assertIn('centered 1.5x', views[0][0])
            self.assertIn('centered 3x', views[1][0])
            for label, data in views:
                with Image.open(BytesIO(data)) as crop:
                    self.assertEqual(crop.size, (1280, 720) if '1.5x' in label else (640, 360), label)
                    if 'centered 1.5x' in label:
                        self.assertEqual(crop.size, (1280, 720))
                    else:
                        self.assertEqual(crop.size, (640, 360))
        first_goal = (cs.TASK + '\n' + cs.RULES +
                      '\n第一张是完整主视野，后两张是同一帧固定中心放大图，中心和左右方向完全相同；放大图外仍以主图为准。先描述主图目标或白色宝箱标的位置（无/左/中/右），再选择下一步。'
                      '\n近期实际操作（按时间排序；当前视野可能已不同）：[]')
        self.assertEqual(goals[0][0], first_goal)
        self.assertIn('forward_short', goals[0][1])
        self.assertNotIn('my visual observation', goals[0][1])
        self.assertNotIn('my own reasoning', goals[0][1])
        self.assertIn('PRIVATE_WITNESS_FEEDBACK',
                      (self.folder / 'trace.jsonl').read_text(encoding='utf-8'))

    def test_invalid_json_view_mode_fails_before_planner_call(self):
        planner = Mock()
        for mode in ('', 'FULL', 'cropped', None, 0, True, [], {}):
            with self.subTest(view_mode=mode), self.assertRaises(ValueError):
                cs.JsonSearchPolicy(planner=planner, view_mode=mode)
        planner.assert_not_called()

    def test_full_view_sends_only_current_image_and_committed_action_context(self):
        requests = []
        action_ids = ['forward_short', 'look_right_small', 'observe']

        def planner(url, model, goal, png, candidates, **options):
            index = len(requests)
            requests.append({'goal': goal, 'png': png, 'candidates': candidates,
                             'options': options})
            return {'action_id': action_ids[index], 'scene': f'PRIVATE_SCENE_{index}',
                    'reason': f'PRIVATE_REASON_{index}'}

        policy = cs.JsonSearchPolicy(planner=planner, view_mode='full')
        images = []
        for index, color in enumerate(((30, 60, 90), (110, 140, 170), (210, 180, 150))):
            frame = Image.new('RGB', (1920, 1080), color)
            before = frame.tobytes()
            proposal = policy.act(frame)
            request = requests[-1]
            self.assertEqual(frame.tobytes(), before, 'policy must not modify its input frame')
            self.assertFalse(request['options'].get('additional_views'))
            self.assertEqual({key: value for key, value in request['options'].items()
                              if key != 'additional_views'},
                             {'timeout_s': 30, 'use_json_schema': True})
            self.assertEqual(request['candidates'],
                             [{'id': action.id, 'description': action.description}
                              for action in cs.ACTIONS])
            self.assertTrue(request['goal'].startswith(cs.TASK + '\n' + cs.RULES + '\n'))
            for unavailable in ('后两张', '放大图', '1.5x', '3x', 'PRIVATE_SCENE_',
                                'PRIVATE_REASON_'):
                self.assertNotIn(unavailable, request['goal'])
            expected = [] if index < 2 else [{'action_id': 'look_right_small'}]
            self.assertEqual(json.loads(request['goal'].rsplit('：', 1)[-1]), expected)
            self.assertEqual(policy.history, expected)
            with Image.open(BytesIO(request['png'])) as sent:
                self.assertEqual(sent.size, (1280, 720))
                self.assertEqual(sent.getpixel((0, 0)), color)
            self.assertNotIn(request['png'], images, 'past frames must not be replayed')
            images.append(request['png'])
            # The first proposal was not dispatched, so only the second may enter memory.
            if index == 1:
                policy.remember(proposal)
        policy.reset()
        self.assertEqual(policy.history, [])

    def test_file_planner_wait_uses_search_deadline_instead_of_bridge_timeout(self):
        clock = FakeClock()
        driver = FakeDriver(clock)
        capture = FakeCapture(self.frame, driver)
        witness = FakeWitness()
        with TemporaryDirectory(prefix='chest-search-file-deadline-') as tmp:
            root = Path(tmp)
            planner = FilePlanner(root / 'policy', timeout_s=120, poll_s=.05,
                                  clock=clock, pause=clock.pause)
            policy = cs.JsonSearchPolicy(planner=planner, view_mode='full')
            report = cs.search(policy, capture, witness, root / 'trial', driver=driver,
                               execute=True, seed=17, max_steps=6, seconds=1,
                               clock=clock, pause=clock.pause)
            trace = [json.loads(line) for line in
                     (root / 'trial' / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(report['stop'], 'deadline')
        self.assertAlmostEqual(report['elapsed_s'], 1.0, delta=.05)
        self.assertEqual(report['model_calls'], 1)
        self.assertEqual(report['model_actions_attempted'], 0)
        self.assertEqual(report['model_actions_dispatched'], 0)
        self.assertEqual(driver.inputs[report['setup_dispatched']:], [])
        self.assertEqual(policy.history, [])
        self.assertTrue(any(row['kind'] == 'model_call' for row in trace))

    def test_cancelled_file_wait_unbinds_search_guard_before_planner_reuse(self):
        clock = FakeClock()
        driver = FakeDriver(clock)
        capture = FakeCapture(self.frame, driver)
        witness = FakeWitness()
        cancelled = [False]
        awaiting = [False]

        with TemporaryDirectory(prefix='chest-search-file-cancel-') as tmp:
            root = Path(tmp)
            planner = FilePlanner(root / 'policy', timeout_s=120, poll_s=.05,
                                  clock=clock, pause=clock.pause)

            def on_request(row):
                request = json.loads(Path(row['request_path']).read_text(encoding='utf-8'))
                if row['index'] == 1:
                    awaiting[0] = True
                    return
                response = {'request_id': request['request_id'], 'action_id': 'forward_short',
                            'scene': '', 'reason': ''}
                Path(request['response_path']).write_text(json.dumps(response), encoding='utf-8')

            def cancel_first_wait(_seconds):
                if awaiting[0]:
                    cancelled[0] = True
                    awaiting[0] = False

            planner.on_request = on_request
            clock.on_pause = cancel_first_wait
            policy = cs.JsonSearchPolicy(planner=planner, view_mode='full')
            report = cs.search(policy, capture, witness, root / 'trial-1', driver=driver,
                               execute=True, seed=17, max_steps=6, seconds=60,
                               cancelled=lambda: cancelled[0], clock=clock, pause=clock.pause)
            self.assertEqual(report['stop'], 'cancelled')
            self.assertEqual(report['model_actions_attempted'], 0)
            self.assertEqual(report['model_actions_dispatched'], 0)
            self.assertEqual(driver.inputs[report['setup_dispatched']:], [])
            self.assertEqual(policy.history, [])

            # Keep the old trial's cancellation condition true. If search did not
            # unbind its wait guard, this call would inherit that cancelled trial.
            proposal = policy.act(self.frame)
            self.assertEqual(proposal.action.id, 'forward_short')
            self.assertEqual(policy.history, [])
            self.assertFalse(planner._wait_guard)

    def test_long_action_id_memory_fits_goal_and_keeps_only_dispatched_actions(self):
        action_ids = ['look_right_large', 'forward_short', 'look_left', 'observe',
                      'back', 'look_up', 'right', 'finish', 'abort', 'look_down']
        calls = []

        def planner(url, model, goal, png, candidates, **options):
            index = len(calls)
            scene = f'SCENE_GUESS_{index}_' + '景' * 1000
            reason = f'REASON_GUESS_{index}_' + '因' * 1000
            calls.append({'goal': goal, 'scene': scene, 'reason': reason,
                          'action_id': action_ids[index]})
            return {'action_id': action_ids[index], 'scene': scene, 'reason': reason}

        policy = cs.JsonSearchPolicy(planner=planner)
        for index in range(len(action_ids)):
            proposal = policy.act(self.frame)
            self.assertEqual(proposal.trace['scene'], calls[index]['scene'][:240])
            self.assertEqual(proposal.trace['reason'], calls[index]['reason'][:300])
            self.assertLessEqual(len(calls[index]['goal']), 2048)
            self.assertEqual(policy.history,
                             [{'action_id': value} for value in action_ids[max(0, index - 8):index]])
            for prior in calls[:index]:
                self.assertNotIn(prior['scene'], calls[index]['goal'])
                self.assertNotIn(prior['reason'], calls[index]['goal'])
            policy.remember(proposal)
        self.assertEqual(policy.history, [{'action_id': value} for value in action_ids[-8:]])
        self.assertLessEqual(len(calls[-1]['goal']), 2048)
        self.assertEqual(calls[-1]['goal'].count('"action_id"'), 8)
        policy.reset()
        self.assertEqual(policy.history, [])

    def test_unknown_json_action_raises_and_never_selects_a_default(self):
        for action_id in ('F', 'route_to_chest', None, 1, True, [], {'id': 'forward'}):
            with self.subTest(action_id=action_id):
                planner = Mock(return_value={'action_id': action_id})
                policy = cs.JsonSearchPolicy(planner=planner)
                with self.assertRaisesRegex(PlannerError, 'unknown search action'):
                    policy.act(self.frame)
                planner.assert_called_once()
                self.assertEqual(policy.history, [])

    def test_raw_policy_preserves_model_chunk_and_commits_only_on_request(self):
        chunk = raw_chunk(-41, 13, groups=(('A',), (), ('W',), (), (), ()))
        decision = SimpleNamespace(chunk=chunk, error=None, trace=lambda: {'raw': 'model block'})
        client = Mock()
        client.act.return_value = decision
        policy = cs.GameScalingSearchPolicy(client)
        policy.reset()
        proposal = policy.act(self.frame)
        self.assertIs(proposal.action, chunk)
        self.assertIs(proposal.commit, decision)
        self.assertEqual(proposal.trace, {'raw': 'model block'})
        client.remember.assert_not_called()
        policy.remember(proposal)
        client.remember.assert_called_once_with(decision)
        self.assertEqual(client.reset.call_count, 2)
        client.act.assert_called_once_with(self.frame, context='')
        self.assertEqual(policy.history, [chunk.history_text])
        self.assertEqual(policy.idle_streak, 0)

    def test_raw_policy_uses_safe_discrete_choices_until_noop_recovery(self):
        idle = raw_chunk()
        camera = raw_chunk(-260)
        decisions = [SimpleNamespace(chunk=value, error=None, trace=lambda: {})
                     for value in (idle, camera, idle)]
        client = Mock()
        client.act.side_effect = decisions
        policy = cs.GameScalingSearchPolicy(client, constrain_safe_actions=True)
        policy.reset()
        policy.set_forward_gate(True)

        first = policy.act(self.frame)
        selected = client.set_action_choices.call_args_list[-1]
        self.assertEqual(selected.args, (cs._SAFE_SEARCH_CHOICES,))
        self.assertEqual(selected.kwargs, {'horizontal_camera_only': False})
        self.assertEqual(len(cs._SAFE_SEARCH_CHOICES), 10)
        self.assertEqual(len(set(cs._SAFE_SEARCH_CHOICES)), 10)
        self.assertTrue(any(not any(chunk.mouse) and not any(chunk.steps)
                            for chunk in cs._SAFE_SEARCH_CHOICES))
        self.assertTrue(all(chunk.dz == 0 and abs(chunk.dx) <= 500 and abs(chunk.dy) <= 120
                            and all(set(group) <= {'W'} for group in chunk.steps)
                            for chunk in cs._SAFE_SEARCH_CHOICES))
        policy.remember(first)

        second = policy.act(self.frame)
        selected = client.set_action_choices.call_args_list[-1]
        self.assertEqual(selected.args, (cs._CAMERA_SCAN_CHOICES,))
        self.assertEqual(selected.kwargs, {'horizontal_camera_only': True})
        self.assertTrue(all(chunk.dx != 0 and chunk.dy == chunk.dz == 0
                            and not any(chunk.steps) for chunk in selected.args[0]))
        policy.remember(second)

        policy.act(self.frame)
        selected = client.set_action_choices.call_args_list[-1]
        self.assertEqual(selected.args, (cs._SAFE_SEARCH_CHOICES,))
        self.assertEqual(selected.kwargs, {'horizontal_camera_only': False})

    def test_forward_gate_removes_walk_options_without_forwarding_witness_context(self):
        camera = raw_chunk(-260)
        decisions = [SimpleNamespace(chunk=value, error=None, trace=lambda: {})
                     for value in (camera, camera)]
        client = Mock()
        client.act.side_effect = decisions
        policy = cs.GameScalingSearchPolicy(client, constrain_safe_actions=True)
        policy.reset()

        first = policy.act(self.frame)
        selected = client.set_action_choices.call_args_list[-1]
        self.assertEqual(selected.args, (cs._LOOK_ONLY_CHOICES,))
        self.assertFalse(any('W' in group for chunk in selected.args[0] for group in chunk.steps))
        client.act.assert_called_with(self.frame, context='')
        policy.remember(first)

        policy.set_forward_gate(True)
        policy.act(self.frame)
        selected = client.set_action_choices.call_args_list[-1]
        self.assertEqual(selected.args, (cs._SAFE_SEARCH_CHOICES,))
        self.assertTrue(any('W' in group for chunk in selected.args[0] for group in chunk.steps))

    def test_raw_policy_rejects_non_bool_safe_choice_setting(self):
        with self.assertRaisesRegex(ValueError, 'constrain_safe_actions must be a bool'):
            cs.GameScalingSearchPolicy(Mock(), constrain_safe_actions=1)

    def test_unconstrained_policy_keeps_full_action_grammar_after_noop(self):
        idle = raw_chunk()
        camera = raw_chunk(-260)
        decisions = [SimpleNamespace(chunk=value, error=None, trace=lambda: {})
                     for value in (idle, camera)]
        client = Mock()
        client.act.side_effect = decisions
        policy = cs.GameScalingSearchPolicy(client, constrain_safe_actions=False)

        first = policy.act(self.frame)
        selected = client.set_action_choices.call_args_list[-1]
        self.assertEqual(selected.args, (None,))
        self.assertEqual(selected.kwargs, {'horizontal_camera_only': False})
        policy.remember(first)
        second = policy.act(self.frame)
        selected = client.set_action_choices.call_args_list[-1]
        self.assertEqual(selected.args, (None,))
        self.assertEqual(selected.kwargs, {'horizontal_camera_only': False})
        self.assertEqual(second.action, camera)
        policy.remember(second)
        self.assertEqual(policy.idle_streak, 0)

    def test_raw_policy_tracks_noops_as_streak_without_echoing_them_as_strategy(self):
        idle = raw_chunk()
        move = raw_chunk(0, 0, groups=(('W',), (), (), (), (), ()))
        decisions = [SimpleNamespace(chunk=value, error=None, trace=lambda: {})
                     for value in (idle, idle, move)]
        client = Mock()
        client.act.side_effect = decisions
        policy = cs.GameScalingSearchPolicy(client)

        first = policy.act(self.frame)
        self.assertEqual(client.act.call_args.kwargs['context'], '')
        policy.remember(first)
        self.assertEqual(policy.history, [])
        self.assertEqual(policy.idle_streak, 1)

        second = policy.act(self.frame)
        context = client.act.call_args.kwargs['context']
        self.assertIn('连续1次全空等待', context)
        self.assertNotIn(idle.history_text, context)
        policy.remember(second)
        self.assertEqual(policy.history, [])
        self.assertEqual(policy.idle_streak, 2)

        third = policy.act(self.frame)
        self.assertIn('连续2次全空等待', client.act.call_args.kwargs['context'])
        policy.remember(third)
        self.assertEqual(policy.history, [move.history_text])
        self.assertEqual(policy.idle_streak, 0)
        policy.reset()
        self.assertEqual(policy.history, [])
        self.assertEqual(policy.idle_streak, 0)

    def test_raw_policy_uses_caller_idle_retry_context_after_noop(self):
        idle = raw_chunk()
        decision = SimpleNamespace(chunk=idle, error=None, trace=lambda: {})
        client = Mock()
        client.act.return_value = decision
        policy = cs.GameScalingSearchPolicy(client, idle_retry_context='camera scan only')
        first = policy.act(self.frame)
        policy.remember(first)
        policy.act(self.frame)
        self.assertIn('camera scan only', client.act.call_args.kwargs['context'])

    def test_raw_model_failure_is_loud_and_has_no_json_or_motion_fallback(self):
        client = Mock()
        client.act.return_value = SimpleNamespace(chunk=None, error='timeout')
        policy = cs.GameScalingSearchPolicy(client)
        with patch.object(cs, 'plan_local', side_effect=AssertionError('fallback called')) as fallback:
            with self.assertRaisesRegex(PlannerError, 'gamescaling_timeout'):
                policy.act(self.frame)
        client.act.assert_called_once_with(self.frame, context='')
        client.remember.assert_not_called()
        self.assertEqual(policy.history, [])
        fallback.assert_not_called()

    def test_raw_wire_contains_only_current_frame_and_last_committed_actions(self):
        client = GameScalingClient('generic search task', history_len=3,
                                   image_size=(1280, 720), reasoning=True)
        client.prime(self.frame, raw_chunk(499))
        policy = cs.GameScalingSearchPolicy(client)
        committed = []
        requests = []
        image_urls = []
        chunks = [raw_chunk(index + 1, groups=(('W', 'D'),) * 6)
                  for index in range(12)]

        def transport(port, wire, timeout):
            requests.append(json.loads(wire))
            return json.dumps({'choices': [{'finish_reason': 'stop', 'message': {
                'role': 'assistant', 'content': '<think>GUESS_SHOULD_NOT_LEAK</think>'
                + chunks[len(requests) - 1].history_text}}]}).encode('utf-8')

        with patch('uga.gs_client._post', side_effect=transport):
            for index in range(11):
                frame = Image.new('RGB', (1920, 1080), (index * 20, 40, 60))
                proposal = policy.act(frame)
                self.assertEqual(proposal.action, chunks[index])
                messages = requests[-1]['messages']
                self.assertEqual([m['role'] for m in messages],
                                 ['system', 'user', 'assistant'])
                content = messages[1]['content']
                self.assertEqual([part['type'] for part in content], ['text', 'image_url'])
                expected_context = ('最近实际下发的最后一段非空动作（仅作历史参考；必须按当前画面重新选择）：'
                                    + json.dumps(committed[-1:], ensure_ascii=False,
                                                 separators=(',', ':'))) if committed else ''
                expected_text = 'current game screen' + ('\n' + expected_context if expected_context else '')
                self.assertEqual(content[0]['text'], expected_text)
                self.assertLessEqual(len(expected_context), 2048)
                image_url = content[1]['image_url']['url']
                self.assertNotIn(image_url, image_urls)
                image_urls.append(image_url)
                with Image.open(BytesIO(base64.b64decode(image_url.split(',', 1)[1]))) as sent:
                    self.assertEqual(sent.size, (1280, 720))
                    self.assertLessEqual(max(abs(a - b) for a, b in
                                             zip(sent.getpixel((0, 0)), frame.getpixel((0, 0)))), 3)
                self.assertNotIn('GUESS_SHOULD_NOT_LEAK', json.dumps(messages))
                self.assertNotIn(raw_chunk(499).history_text, content[0]['text'])
                self.assertEqual(messages[2]['content'], '<think>')
                # A proposal rejected before dispatch must not be remembered.
                if index != 4:
                    policy.remember(proposal)
                    committed.append(chunks[index].history_text)
                self.assertEqual(policy.history, committed[-8:])
            self.assertEqual(len(policy.history), 8)
            self.assertNotIn(chunks[4].history_text, policy.history)
            policy.reset()
            self.assertEqual(policy.history, [])
            policy.act(Image.new('RGB', (1920, 1080), (240, 40, 60)))
            self.assertEqual(requests[-1]['messages'][1]['content'][0]['text'],
                             'current game screen')

    def test_unrestricted_chunks_pass_without_candidate_limits_but_modified_primitives_do_not(self):
        allowed = (raw_chunk(groups=(('F',), (), (), (), (), ())),
                   raw_chunk(groups=(('W', 'S'), (), (), (), (), ())),
                   raw_chunk(groups=(('A', 'D'), (), (), (), (), ())),
                   raw_chunk(900, 900, 5), raw_chunk(-900, -900, -5))
        for action in allowed:
            with self.subTest(action=action):
                self.assertIsNone(cs.validate_action(action))
        modified = cs.SearchAction('forward', 'injected F', keys=('F',), ms=540)
        self.assertEqual(cs.validate_action(modified), 'unknown_or_modified_primitive')
        self.assertEqual(cs.validate_action(object()), 'unknown_action_type')

    def test_motor_palette_has_only_admitted_wasd_and_bounded_look(self):
        for action in cs.ACTIONS:
            with self.subTest(action=action.id):
                self.assertIsNone(cs.validate_action(action))
                self.assertLessEqual(abs(action.dx), 500)
                self.assertLessEqual(abs(action.dy), 120)
                self.assertLessEqual(set(action.keys), {'W', 'A', 'S', 'D'})
        for chunk in (raw_chunk(500, 120), raw_chunk(-500, -120),
                      raw_chunk(groups=(('W', 'D'),) * 6)):
            self.assertIsNone(cs.validate_action(chunk))
        self.assertEqual(cs.validate_action(object()), 'unknown_action_type')

    def test_primitive_dispatch_receipts_confirm_only_returned_native_inputs(self):
        look_clock = FakeClock()
        look_driver = FakeDriver(look_clock)
        look_receipt = cs.dispatch(look_driver, PRIMITIVES['look_right_small'],
                                   lambda: None, look_clock.pause, look_clock)
        self.assertEqual(look_receipt['look'], [80, 0])
        self.assertEqual(look_receipt['keys'], [])
        self.assertEqual(look_receipt['requested_ms'], 0)
        self.assertTrue(look_receipt['completed'])
        self.assertTrue(look_receipt['input_attempted'])
        self.assertTrue(look_receipt['input_confirmed'])
        self.assertEqual(look_driver.inputs, [('look', 80, 0)])

        walk_clock = FakeClock()
        walk_driver = FakeDriver(walk_clock)
        walk_receipt = cs.dispatch(walk_driver, PRIMITIVES['forward_short'],
                                   lambda: None, walk_clock.pause, walk_clock)
        self.assertEqual(walk_receipt['keys'], ['W'])
        self.assertEqual(walk_receipt['requested_ms'], 200)
        self.assertTrue(walk_receipt['completed'])
        self.assertTrue(walk_receipt['input_attempted'])
        self.assertTrue(walk_receipt['input_confirmed'])
        self.assertEqual(walk_driver.inputs, [('press', 'W')])
        self.assertEqual(walk_driver.held, ())

    def test_raw_chunk_look_maps_screen_per_mille_without_clamping(self):
        chunk = raw_chunk(500, 120)
        clock = FakeClock()
        driver = FakeDriver(clock)
        receipt = cs.dispatch(driver, chunk, lambda: None, clock.pause, clock)
        self.assertEqual(driver.plans[0][0].look, (960, 130))
        self.assertEqual(receipt['wire_look'], [500, 120])
        self.assertEqual(receipt['native_look'], [960, 130])
        self.assertEqual(driver.held, ())

        chunk = raw_chunk(groups=(('W',),) * 6)

        def guard():
            if self.driver.held:
                raise RuntimeError('cancelled')

        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            cs.dispatch(self.driver, chunk, guard, self.clock.pause, self.clock)
        self.assertEqual(self.driver.held, ())
        expected_plan = replace(build_plan(chunk), look=(round(chunk.dx * 1920 / 1000),
                                                          round(chunk.dy * 1080 / 1000)))
        self.assertEqual(self.driver.plans, [(expected_plan, False)])
        self.assertIn(('release', 'W'), self.driver.events)


class TerrainAnchorTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]

    def test_full_scene_similarity_recovers_successful_and_zoomed_oasis_maps(self):
        samples = [
            ('artifacts/oasis-chests/batches/heldout-ovdh2_ax/trial-1/map.jpg', 1.0, (971, 538)),
            ('artifacts/oasis-chests/batches/heldout-ovdh2_ax/trial-3/map.jpg', 1.0, (991, 521)),
            ('artifacts/oasis-model-search/random-view-tss_a0sp/trial-1/map.jpg', .862, (988.3, 523.1)),
        ]
        for relative, expected_scale, expected_click in samples:
            with self.subTest(relative=relative):
                with Image.open(self.ROOT / relative) as source:
                    image = source.convert('RGB')
                result = terrain_anchor(image)
                self.assertIsNotNone(result)
                self.assertGreaterEqual(result['coverage'], .06)
                self.assertGreaterEqual(result['inliers'], 120)
                self.assertGreaterEqual(result['inlier_ratio'], .55)
                self.assertLessEqual(result['residual_px'], .8)
                self.assertLessEqual(abs(result['scale'] - expected_scale), .04)
                self.assertLessEqual(abs(result['rotation_deg']), 1.5)
                self.assertLessEqual(np.linalg.norm(np.asarray(result['xy']) - expected_click), 4)

    def test_high_zoom_matches_are_accepted_but_click_still_requires_live_review(self):
        for relative, zoom in (
                ('artifacts/oasis-model-search/gateway-oasis-reset-64gw4weo/map.jpg', 2.394),
                ('artifacts/oasis-model-search/stage2-oasis-map-current.jpg', 2.563)):
            with self.subTest(relative=relative):
                with Image.open(self.ROOT / relative) as source:
                    result = terrain_anchor(source.convert('RGB'))
                self.assertIsNotNone(result)
                self.assertAlmostEqual(result['scale'], zoom, delta=.04)
                self.assertGreaterEqual(result['coverage'], .06)
                self.assertGreaterEqual(result['span'][0] * result['scale'], 316)
                self.assertGreaterEqual(result['span'][1] * result['scale'], 180)
                self.assertTrue(170 <= result['xy'][0] < 1750)
                self.assertTrue(90 <= result['xy'][1] < 990)

    def test_anchor_refuses_changed_reference_hash(self):
        image = Image.new('RGB', (1920, 1080), 'gray')
        with patch('uga.oasis_reset.json.loads', return_value={'reference_sha256': 'wrong'}):
            self.assertIsNone(terrain_anchor(image))

    def test_anchor_is_deterministic_for_same_frame(self):
        image = Image.open(self.ROOT / 'artifacts/oasis-model-search/random-view-tss_a0sp/trial-1/map.jpg').convert('RGB')
        first, second = terrain_anchor(image), terrain_anchor(image)
        self.assertEqual(first, second)

    def test_anchor_is_resolution_independent_for_supported_16_by_9_frames(self):
        with Image.open(self.ROOT / 'artifacts/oasis-model-search/gateway-oasis-reset-64gw4weo/map.jpg') as source:
            image = source.convert('RGB').resize((1280, 720), Image.Resampling.LANCZOS)
        result = terrain_anchor(image)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result['scale'], 2.394, delta=.04)
        self.assertLessEqual(np.linalg.norm(np.asarray(result['xy']) - [982, 542]), 5)

    def test_wrong_aspect_wrong_region_and_unrelated_scene_are_rejected(self):
        self.assertIsNone(terrain_anchor(Image.new('RGB', (1280, 752), 'gray')))
        negative = self.ROOT / 'artifacts/p28-navigation/reset-map.png'
        with Image.open(negative) as image:
            self.assertIsNone(terrain_anchor(image.convert('RGB')))
        rng = np.random.default_rng(9901)
        noise = rng.integers(0, 256, size=(1080, 1920), dtype=np.uint8)
        self.assertIsNone(terrain_anchor(Image.fromarray(noise).convert('RGB')))


class HiddenWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = textured_frame()

    def make_witness(self, offset=(2, 3), config=None):
        locator = Mock()
        locator.fix.return_value = SimpleNamespace(offset=offset) if offset is not None else None
        return OasisSearchWitness(locator, CONFIG if config is None else config), locator

    def test_prompt_without_closed_body_never_arrives(self):
        witness, locator = self.make_witness()
        with patch('uga.oasis_search_witness.text_prompt', return_value=('精致的宝箱', {'score': 1})), \
                patch('uga.oasis_search_witness.feature_fit', return_value=None) as body:
            result = witness(self.frame, [])
        self.assertTrue(result['safe'])
        self.assertTrue(result['candidate'])
        self.assertFalse(result['arrived'])
        self.assertIsNone(result['body'])
        self.assertEqual(body.call_count, 2)
        locator.fix.assert_called_once_with(self.frame, geometry=CONFIG['reference_geometry'])

    def test_missing_prompt_never_arrives_even_if_a_body_match_would_exist(self):
        witness, _ = self.make_witness()
        with patch('uga.oasis_search_witness.text_prompt', return_value=(None, {})), \
                patch('uga.oasis_search_witness.feature_fit', return_value={'inliers': 99}) as body:
            result = witness(self.frame, [])
        self.assertFalse(result['candidate'])
        self.assertFalse(result['arrived'])
        body.assert_not_called()

    def test_prompt_and_closed_body_confirm_arrival_independent_of_map_offset(self):
        for offset in ((2, 3), (12, 3), None):
            with self.subTest(offset=offset):
                witness, _ = self.make_witness(offset)
                body = {'inliers': 12, 'xy': [800, 620]}
                with patch('uga.oasis_search_witness.text_prompt', return_value=('精致的宝箱', {})), \
                        patch('uga.oasis_search_witness.feature_fit', return_value=body):
                    result = witness(self.frame, [])
                self.assertTrue(result['safe'])
                self.assertTrue(result['arrived'])
                self.assertEqual(result['body'], body)
                self.assertEqual(result.get('position'), list(offset) if offset is not None else None)

    def test_second_closed_body_template_is_observation_only_and_can_verify(self):
        witness, _ = self.make_witness()
        body = {'inliers': 9}
        with patch('uga.oasis_search_witness.text_prompt', return_value=('精致的宝箱', {})), \
                patch('uga.oasis_search_witness.feature_fit', side_effect=[None, body]) as fit:
            result = witness(self.frame, [])
        self.assertTrue(result['arrived'])
        self.assertEqual([call.args[1] for call in fit.call_args_list],
                         ['closed-body.png', 'closed-body-mid.png'])

    def test_forward_gate_requires_a_detected_marker_within_center_tolerance(self):
        for target_marker, allowed in ((None, False),
                                       ({'xy': [767, 524], 'score': .9}, False),
                                       ({'xy': [768, 524], 'score': .9}, True),
                                       ({'xy': [1152, 524], 'score': .9}, True),
                                       ({'xy': [1153, 524], 'score': .9}, False),
                                       ({'xy': ['960', 524], 'score': .9}, False)):
            with self.subTest(target_marker=target_marker):
                witness, _ = self.make_witness()
                with patch('uga.oasis_search_witness.text_prompt', return_value=(None, {})), \
                        patch('uga.oasis_search_witness.marker', return_value=target_marker):
                    result = witness(self.frame, [])
                self.assertEqual(result['target_marker'], target_marker)
                self.assertIs(result['forward_gate'], allowed)

    def test_forward_gate_uses_the_calibrated_marker_asset_name(self):
        config = dict(CONFIG, marker='arena-marker.png')
        witness, _ = self.make_witness(config=config)
        with patch('uga.oasis_search_witness.text_prompt', return_value=(None, {})), \
                patch('uga.oasis_search_witness.marker', return_value={'xy': [960, 500], 'score': .9}) as find_marker:
            result = witness(self.frame, [])
        find_marker.assert_called_once_with(self.frame, 'arena-marker.png')
        self.assertTrue(result['forward_gate'])

    def test_marker_is_advisory_and_never_reaches_the_navigation_decision(self):
        config = dict(CONFIG, travel_limit_px=60)
        for offset, marker in (((0, 0), {'xy': [960, 524], 'score': .9}),
                               ((999, -999), None)):
            with self.subTest(offset=offset, marker=marker):
                witness, _ = self.make_witness(offset, config)
                with patch('uga.oasis_search_witness.text_prompt', return_value=(None, {})), \
                        patch('uga.oasis_search_witness.marker', return_value=marker):
                    result = witness(self.frame, [])
                self.assertTrue(result['safe'])
                self.assertEqual(result['target_marker'], marker)
                self.assertEqual(result['forward_gate'], marker is not None)
                self.assertEqual(result['forward_gate_reason'], 'advisory_only')

    def test_minimap_failure_and_drift_are_advisory_but_held_keys_are_unsafe(self):
        witness, locator = self.make_witness(None)
        with patch('uga.oasis_search_witness.text_prompt', return_value=(None, {})):
            result = witness(self.frame, [])
        self.assertTrue(result['safe'])
        self.assertNotIn('position', result)
        locator.fix.assert_called_once_with(self.frame, geometry=CONFIG['reference_geometry'])

        witness, _ = self.make_witness((2, 3))
        with patch('uga.oasis_search_witness.text_prompt', return_value=(None, {})):
            self.assertTrue(witness(self.frame, [])['safe'])
        with patch('uga.oasis_search_witness.text_prompt', return_value=(None, {})):
            held = witness(self.frame, ['W'])
        self.assertFalse(held['safe'])
        self.assertEqual(held['reason'], 'keys_not_released')

    def test_config_is_copied_and_any_interaction_enabled_configuration_is_denied(self):
        source = deepcopy(CONFIG)
        witness, _ = self.make_witness(config=source)
        source['terminal_offset'][0] = 999
        self.assertEqual(witness.config['terminal_offset'], [2, 3])
        for value in (True, None, 0, 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'no-interaction'):
                self.make_witness(config=dict(CONFIG, allow_interact=value))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix='chest-search-cli-unittest-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.target = WindowRef(4321, 0xAABB)
        self.clock = FakeClock()
        self.driver = FakeDriver(self.clock)
        self.desktop = Mock()
        self.desktop.windows.return_value = [SimpleNamespace(ref=self.target, title='原神')]
        self.desktop.activate.return_value = True
        self.locator = Mock()
        self.locator.fix.return_value = SimpleNamespace(offset=(0, 0))
        self.service = Mock()
        self.service.ready.return_value = True
        self.policy = Mock()
        self.result = {'arrived': False, 'stop': 'preview_one_proposal', 'model_calls': 1, 'decisions': 1,
                       'model_actions_dispatched': 0, 'walk_requested_ms': 0,
                       'elapsed_s': 0, 'held_after': [], 'proof': []}

    def run_main(self, arguments=(), *, ready=True, search_error=None, result=None):
        self.service.ready.return_value = ready
        self.output = StringIO()
        with ExitStack() as stack:
            def mock(name, **kwargs):
                return stack.enter_context(patch.object(runner, name, **kwargs))

            self.desktop_factory = mock('WindowsDesktop', return_value=self.desktop)
            self.native = mock('NativeInput', return_value=self.driver)
            self.capture = mock('read_frame', return_value=textured_frame())
            self.reset = mock('reset', return_value={'ok': True})
            mock('LocalVisionService', return_value=self.service)
            mock('load_guide', return_value=SimpleNamespace(source={'runtime': deepcopy(CONFIG)}))
            mock('Locator', return_value=self.locator)
            mock('new_run', return_value=self.root)
            mock('fingerprints', return_value={'unit-test': 'offline'})
            self.json_factory = mock('JsonSearchPolicy', return_value=self.policy)
            self.file_factory = mock('FilePlanner', return_value=Mock())
            self.raw_factory = mock('GameScalingClient', return_value=Mock())
            self.prompt_factory = mock('build_system_prompt', wraps=runner.build_system_prompt)
            self.search = mock('search', side_effect=search_error, return_value=result or self.result)
            mock('summarise', return_value={'keys': []})
            stack.enter_context(patch.object(runner.time, 'sleep', side_effect=self.clock.pause))
            stack.enter_context(patch.object(runner.secrets, 'randbits', return_value=123456))
            stack.enter_context(patch.object(sys, 'argv', ['oasis_model_search.py', '--target',
                                                           str(self.target), *arguments]))
            stack.enter_context(redirect_stdout(self.output))
            stack.enter_context(redirect_stderr(StringIO()))
            code = runner.main()
        self.summary = json.loads((self.root / 'summary.json').read_text(encoding='utf-8'))
        self.manifest = json.loads((self.root / 'frozen.json').read_text(encoding='utf-8'))
        return code

    def test_default_cli_is_preview_and_never_creates_driver_or_resets(self):
        self.assertEqual(self.run_main(['--seed', '77']), 1)
        self.native.assert_not_called()
        self.reset.assert_not_called()
        self.desktop.activate.assert_not_called()
        self.capture.assert_not_called()
        self.service.ensure.assert_not_called()
        self.service.close.assert_called_once_with()
        self.search.assert_called_once()
        options = self.search.call_args.kwargs
        self.assertFalse(options['execute'])
        self.assertIsNone(options['driver'])
        self.assertEqual(options['seed'], 77)
        self.assertEqual(self.summary['arrived'], 0)
        self.assertEqual(self.summary['opened'], 0)
        self.assertEqual(self.manifest['decision_authority'], 'model_only')
        self.assertEqual(self.manifest['policy_inputs'],
                         ['current_game_frame_with_native_HUD', 'generic_task_and_controls',
                          'own_recent_actions'])
        self.assertEqual(self.manifest['view_mode'], 'concentric')
        self.assertEqual(self.json_factory.call_args.kwargs['view_mode'], 'concentric')
        self.assertIn('policy_views', self.manifest)
        self.assertEqual(self.manifest['policy_views'],
                         ['full_1280x720', 'fixed_center_1280x720', 'fixed_center_640x360'])
        self.assertIn('witness_feedback', self.manifest['not_policy_inputs'])
        self.raw_factory.assert_not_called()

    def test_file_cli_has_no_model_service_or_network_and_uses_same_generic_views(self):
        self.run_main(['--backend', 'file', '--timeout', '60'], ready=False)
        self.service.ready.assert_not_called()
        self.service.ensure.assert_not_called()
        self.native.assert_not_called()
        self.raw_factory.assert_not_called()
        self.file_factory.assert_called_once()
        options = self.file_factory.call_args.kwargs
        self.assertEqual(self.file_factory.call_args.args, (self.root / 'policy',))
        self.assertEqual(options['timeout_s'], 60)
        self.assertIsNone(options['cancelled']())
        self.assertIs(self.json_factory.call_args.kwargs['planner'], self.file_factory.return_value)
        self.assertIsNone(self.manifest['base_url'])
        self.assertEqual(self.manifest['backend'], 'file')
        self.assertEqual(self.manifest['view_mode'], 'concentric')
        self.assertEqual(self.json_factory.call_args.kwargs['view_mode'], 'concentric')
        self.assertEqual(self.manifest['rules'], cs.RULES)
        self.assertEqual(self.manifest['policy_views'],
                         ['full_1280x720', 'fixed_center_1280x720', 'fixed_center_640x360'])
        self.assertEqual(len(self.manifest['motor_palette']), len(cs.ACTIONS))

    def test_json_and_file_cli_explicit_views_match_manifest_and_policy(self):
        root = self.root
        for backend in ('json', 'file'):
            for mode in ('full', 'concentric'):
                with self.subTest(backend=backend, view_mode=mode):
                    self.root = root / f'{backend}-{mode}'
                    self.root.mkdir()
                    self.run_main(['--backend', backend, '--views', mode])
                    self.json_factory.assert_called_once()
                    self.assertEqual(self.json_factory.call_args.kwargs['view_mode'], mode)
                    self.assertEqual(self.manifest['view_mode'], mode)
                    expected = ['full_1280x720']
                    if mode == 'concentric':
                        expected += ['fixed_center_1280x720', 'fixed_center_640x360']
                    self.assertEqual(self.manifest['policy_views'], expected)
                    self.assertEqual(self.manifest['policy_inputs'],
                                     ['current_game_frame_with_native_HUD',
                                      'generic_task_and_controls', 'own_recent_actions'])
                    self.assertIn('reference_images', self.manifest['not_policy_inputs'])
                    self.assertIn('witness_feedback', self.manifest['not_policy_inputs'])
                    self.raw_factory.assert_not_called()
                    self.native.assert_not_called()
                    if backend == 'file':
                        self.assertIs(self.json_factory.call_args.kwargs['planner'],
                                      self.file_factory.return_value)

    def test_file_cli_accepts_its_finite_longer_bridge_timeout(self):
        self.run_main(['--backend', 'file', '--timeout', '120'], ready=False)
        self.assertEqual(self.file_factory.call_args.kwargs['timeout_s'], 120)
        self.assertEqual(self.manifest['timeout_s'], 120)
        self.service.ready.assert_not_called()

    def test_file_wait_guard_checks_live_focus_and_f8(self):
        self.run_main(['--backend', 'file', '--execute'])
        guard = self.file_factory.call_args.kwargs['cancelled']
        self.driver.active = False
        with self.assertRaisesRegex(RuntimeError, 'target_inactive'):
            guard()
        self.driver.active = True
        self.driver.stopped = True
        with self.assertRaisesRegex(RuntimeError, 'f8'):
            guard()

    def test_raw_cli_prompt_only_has_task_rules_and_wasd_bindings(self):
        self.run_main(['--backend', 'gamescaling'])
        self.json_factory.assert_not_called()
        self.native.assert_not_called()
        raw_rules = cs.RULES.replace('选择finish停车', '输出全空按键和零鼠标位移停车').replace(
            '选择abort', '输出全空按键和零鼠标位移等待停止')
        self.prompt_factory.assert_called_once_with(
            'Genshin Impact', rules=cs.TASK + '\n' + raw_rules,
            key_bindings={'W': 'walk forward', 'S': 'walk backward',
                          'A': 'strafe left', 'D': 'strafe right'})
        options = self.raw_factory.call_args.kwargs
        self.assertEqual(options['history_len'], 0)
        self.assertEqual(self.manifest['rules'], raw_rules)
        self.assertEqual(self.manifest['view_mode'], 'full')
        self.assertEqual(self.manifest['policy_views'], ['full_1280x720'])
        self.assertFalse(options['keep_thought'])
        self.assertEqual(options['image_size'], (1280, 720))
        self.assertEqual(self.manifest['seed'], 123456)
        self.service.close.assert_called_once_with()

    def test_raw_cli_accepts_explicit_full_view_without_json_policy(self):
        self.run_main(['--backend', 'gamescaling', '--views', 'full'])
        self.raw_factory.assert_called_once()
        self.json_factory.assert_not_called()
        self.file_factory.assert_not_called()
        self.native.assert_not_called()
        self.assertEqual(self.manifest['view_mode'], 'full')
        self.assertEqual(self.manifest['policy_views'], ['full_1280x720'])
        self.assertEqual(self.raw_factory.call_args.kwargs['image_size'], (1280, 720))
        self.search.assert_called_once()

    def test_independent_live_trials_reset_and_advance_seed_without_policy_context(self):
        result = dict(self.result, arrived=True, stop='verified_dry_stop')
        self.assertEqual(self.run_main(['--execute', '--reset', '--trials', '2', '--seed', '9'],
                                       result=result), 0)
        self.assertEqual(self.reset.call_count, 2)
        self.assertTrue(all(call.kwargs == {'recover_map_scale': True}
                            for call in self.reset.call_args_list))
        self.assertEqual([call.kwargs['seed'] for call in self.search.call_args_list], [9, 10])
        self.assertTrue(all(call.kwargs['execute'] for call in self.search.call_args_list))
        self.assertTrue(all(call.kwargs['driver'] is self.driver for call in self.search.call_args_list))
        self.assertEqual(self.summary['arrived'], 2)
        self.assertEqual(self.summary['held_after'], [])
        self.assertGreater(self.driver.release_count, 0)
        self.service.close.assert_called_once_with()

    def test_unavailable_model_and_runner_exception_do_not_fallback_and_release_driver(self):
        self.assertEqual(self.run_main(ready=False), 1)
        self.native.assert_not_called()
        self.search.assert_not_called()
        self.json_factory.assert_not_called()
        self.raw_factory.assert_not_called()
        self.service.close.assert_called_once_with()
        self.assertEqual(self.summary['rows'][0]['stop'], 'runner_error')
        self.assertIn('not ready', self.summary['rows'][0]['reason'])

    def test_runner_exception_releases_any_held_key_and_closes_service(self):
        self.driver._held.add('W')
        self.assertEqual(self.run_main(['--execute'], search_error=RuntimeError('model_exception')), 1)
        self.assertEqual(self.driver.held, ())
        self.assertIn(('release', 'W'), self.driver.events)
        self.service.close.assert_called_once_with()
        self.search.assert_called_once()
        self.raw_factory.assert_not_called()
        self.assertEqual(self.summary['rows'][0]['reason'], 'model_exception')

    def test_invalid_cli_options_fail_before_loading_desktop_or_service(self):
        for arguments in (['--trials', '2'], ['--reset'], ['--steps', '0'],
                          ['--seconds', '1801'], ['--timeout', '0'], ['--timeout', '61'],
                          ['--backend', 'file', '--timeout', '121'],
                          ['--views', 'cropped'],
                          ['--backend', 'gamescaling', '--views', 'concentric'],
                          ['--backend', 'gamescaling', '--start-local-vision'],
                          ['--backend', 'file', '--start-local-vision'],
                          ['--backend', 'file', '--base-url', 'http://127.0.0.1:6657/v1']):
            with self.subTest(arguments=arguments), \
                    patch.object(runner, 'WindowsDesktop') as desktop, \
                    patch.object(runner, 'LocalVisionService') as service, \
                    patch.object(sys, 'argv', ['oasis_model_search.py', '--target',
                                               str(self.target), *arguments]), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                runner.main()
            self.assertEqual(error.exception.code, 2)
            desktop.assert_not_called()
            service.assert_not_called()


if __name__ == '__main__':
    unittest.main()
