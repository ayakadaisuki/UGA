"""Tests for the official action-block pilot: admission, guards and stop rules."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from uga.gs_client import Decision
from uga.gs_pilot import admitted, is_no_op, pilot
from uga.gs_protocol import Chunk
from uga.quest_vision import Scene


def chunk(dx=0, dy=0, dz=0, *groups):
    steps = tuple(tuple(g.split()) if isinstance(g, str) else tuple(g) for g in groups)
    steps += ((),) * (6 - len(steps))
    return Chunk(dx, dy, dz, steps)


class FakeClient:
    """Returns scripted outcomes in order; records what entered history."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.remembered = []

    def act(self, frame, *, context=''):
        item = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(item, Decision):
            return item
        if isinstance(item, str):
            return Decision(None, item, 'stop', 10, 100.0)
        return Decision(item, None, 'stop', 30, 100.0)

    def remember(self, decision):
        self.remembered.append(decision)


def frame():
    return Image.linear_gradient('L').resize((1152, 622)).convert('RGB')


class AdmissionTests(TestCase):
    def test_movement_and_model_v_are_admitted(self):
        for value in (chunk(0, 0, 0, 'W', 'W A', '', '', '', ''),
                      chunk(0, 0, 0, 'V', '', '', '', '', ''),
                      chunk(-120, 90, 0, 'D', 'D', '', '', '', 'W')):
            self.assertIsNone(admitted(value))

    def test_denied_keys_deny_the_whole_block(self):
        for value in (chunk(0, 0, 0, 'W', 'LB', '', '', '', ''),
                      chunk(0, 0, 0, 'Space', '', '', '', '', ''),
                      chunk(0, 0, 0, 'F', '', '', '', '', ''),
                      chunk(0, 0, 0, 'Shift W', '', '', '', '', '')):
            self.assertIsNotNone(admitted(value))

    def test_scroll_look_and_axis_conflicts_are_denied(self):
        self.assertEqual(admitted(chunk(0, 0, 2)), 'scroll_denied')
        self.assertEqual(admitted(chunk(121, 0, 0)), 'look_exceeds_limit')
        self.assertIn('conflicting axis', admitted(chunk(0, 0, 0, 'W S')))
        self.assertIn('conflicting axis', admitted(chunk(0, 0, 0, 'A D')))

    def test_free_keys_arm_opens_the_training_set_but_never_os_keys(self):
        for value in (chunk(0, 0, 0, 'F', '', '', '', '', ''),
                      chunk(0, 0, 0, 'LB', 'Space', '', '', '', 'Shift W'),
                      chunk(3, 4, 2, 'Esc', '', '', '', '', '')):
            self.assertIsNone(admitted(value, free=True), value)
        self.assertIn('os key', admitted(chunk(0, 0, 0, 'Alt'), free=True))
        self.assertIn('os key', admitted(chunk(0, 0, 0, 'Tab'), free=True))
        # Chunk already bounds scroll to ±5 notches; free mode forwards it.
        self.assertIsNone(admitted(chunk(0, 0, 5, 'W'), free=True))

    def test_no_op_detection(self):
        self.assertTrue(is_no_op(chunk()))
        self.assertFalse(is_no_op(chunk(1, 0, 0)))
        self.assertFalse(is_no_op(chunk(0, 0, 0, 'W')))


class PilotTests(TestCase):
    def run_pilot(self, scenes, client, *, execute=False, **kwargs):
        queue = list(scenes)
        driver = None
        if execute:
            driver = Mock()
            driver.stop_requested.return_value = False
            driver.is_target_active.return_value = True
            driver.execute.return_value = {'held_ms': 198, 'carried': []}

        def observe(_img):
            return queue.pop(0) if len(queue) > 1 else queue[0]

        with TemporaryDirectory() as d:
            report = pilot(None, Path(d), client=client, execute=execute, driver=driver,
                           capture=lambda t: frame(), observe=observe,
                           pause=lambda _: None, **kwargs)
            report['run_dir'] = d
            report['_trace'] = [json.loads(l) for l in (Path(d) / 'trace.jsonl').read_text(
                encoding='utf-8').splitlines()]
        return report, driver

    def test_preview_never_builds_or_uses_a_driver(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        with patch('uga.gs_pilot.NativeInput', side_effect=AssertionError('driver built')):
            report, _ = self.run_pilot([Scene('world', '与凯亚对话', distance=8)], client)
        self.assertEqual((report['stop_reason'], report['inputs'], report['decisions']),
                         ('preview', 0, 1))
        self.assertEqual(client.remembered, [])

    def test_admitted_move_is_sent_once_without_carry_then_dialogue_verifies(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        scenes = [Scene('world', '与凯亚对话', distance=8),
                  Scene('world', '与凯亚对话', distance=8),
                  Scene('kaeya_opening_cutscene', '？？？|你为什么不在前线')]
        report, driver = self.run_pilot(scenes, client, execute=True)
        self.assertEqual(report['stop_reason'], 'npc_dialogue_verified')
        self.assertTrue(report['verified_npc_dialogue'])
        self.assertEqual((report['inputs'], report['model_selected_movement_inputs']), (1, 1))
        self.assertIs(driver.execute.call_args.kwargs['carry'], False)
        plan = driver.execute.call_args.args[0]
        self.assertTrue(all(s.held == ('W',) for s in plan.segments))
        self.assertEqual(len(client.remembered), 1)
        self.assertEqual(report['arrival_evidence']['movement_step'], 1)

    def test_denied_block_never_reaches_the_driver(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'F', '', '', '', ''))
        report, driver = self.run_pilot([Scene('world', '与凯亚对话', distance=8)], client,
                                        execute=True, steps=1)
        self.assertEqual(report['inputs'], 0)
        self.assertEqual(report['rejected'], 1)
        driver.execute.assert_not_called()

    def test_unparsable_replies_stop_after_three_tries(self):
        client = FakeClient('invalid_action')
        report, _ = self.run_pilot([Scene('world', '与凯亚对话', distance=8)], client,
                                   execute=True, steps=5)
        self.assertEqual(report['stop_reason'], 'unparsable_actions')
        self.assertEqual(report['parse_failures'], 3)

    def test_repeated_no_ops_stop_the_run(self):
        client = FakeClient(chunk())
        report, driver = self.run_pilot([Scene('world', '与凯亚对话', distance=8)], client,
                                        execute=True, steps=40, no_op_limit=4)
        self.assertEqual(report['stop_reason'], 'stalled_no_ops')
        self.assertEqual(report['no_ops'], 4)
        self.assertEqual(report['inputs'], 0)
        driver.execute.assert_not_called()

    def test_changed_fresh_anchor_blocks_the_send(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        # The model's frame says 8 m; every fresh re-capture says 2 m.
        scenes = [Scene('world', '与凯亚对话', distance=d) for d in (8, 2) * 4]
        report, driver = self.run_pilot(scenes, client, execute=True, steps=3)
        self.assertEqual(report['stop_reason'], 'unstable_fresh_anchor')
        self.assertEqual(report['inputs'], 0)
        driver.execute.assert_not_called()

    def test_interaction_prompt_is_recorded_but_never_pressed(self):
        client = FakeClient(chunk(0, 0, 0, 'W'))
        scenes = [Scene('world', '与凯亚对话', distance=4, npc='凯亚'),
                  Scene('world', '与凯亚对话', distance=4, npc='凯亚')]
        report, driver = self.run_pilot(scenes, client, execute=True)
        self.assertEqual(report['stop_reason'], 'saw_interaction_prompt_without_opening')
        self.assertTrue(report['reached_npc'])
        self.assertFalse(report['verified_npc_dialogue'])
        self.assertEqual(report['inputs'], 0)
        self.assertEqual(client.calls, 0)

    def test_transient_ocr_dropout_is_reread_not_treated_as_a_change(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        scenes = [Scene('world', '与凯亚对话', distance=8), Scene('unknown'),
                  Scene('world', '与凯亚对话', distance=8),
                  Scene('kaeya_opening_cutscene', '？？？|你为什么不在前线')]
        report, driver = self.run_pilot(scenes, client, execute=True, steps=2)
        self.assertEqual(report['inputs'], 1)
        self.assertTrue(report['steps'][0].get('verification_recheck'))
        driver.execute.assert_called_once()

    def test_free_keys_arm_can_press_f_at_the_interaction_prompt(self):
        client = FakeClient(chunk(0, 0, 0, 'F', '', '', '', '', ''))
        scenes = [Scene('world', '与凯亚对话', distance=4, npc='凯亚'),
                  Scene('world', '与凯亚对话', distance=4, npc='凯亚'),
                  Scene('dialogue', '贝拉特|你好，旅行者')]
        report, driver = self.run_pilot(scenes, client, execute=True, steps=2, free_keys=True)
        self.assertEqual(report['inputs'], 1)
        self.assertEqual(report['stop_reason'], 'model_started_dialogue')
        self.assertEqual(report['acceptance_arm'], 'free_keys')
        self.assertEqual(report['steps'][0]['model_interaction'], ['F'])
        self.assertFalse(report['verified_npc_dialogue'])
        self.assertIs(driver.execute.call_args.kwargs['carry'], False)

    def test_continuous_mode_holds_the_keys_through_inference(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        scenes = [Scene('world', '与凯亚对话', distance=8),
                  Scene('world', '与凯亚对话', distance=1),
                  Scene('kaeya_opening_cutscene', '？？？|你为什么不在前线')]
        report, driver = self.run_pilot(scenes, client, execute=True, steps=2,
                                        free_keys=True, continuous=True)
        self.assertEqual(report['movement_mode'], 'continuous_hold')
        self.assertIs(driver.execute.call_args.kwargs['carry'], True)
        self.assertEqual(report['inputs'], 1)

    def test_continuous_mode_releases_on_a_model_no_op(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'), chunk())
        scenes = [Scene('world', '与凯亚对话', distance=8)]
        report, driver = self.run_pilot(scenes, client, execute=True, steps=2,
                                        free_keys=True, continuous=True)
        self.assertEqual(report['steps'][0]['sent'], True)
        self.assertEqual(report['steps'][1]['released'], 'no_op')
        driver.release_all.assert_called()

    def test_tap_mode_still_requires_a_matching_distance(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        scenes = [Scene('world', '与凯亚对话', distance=8),
                  Scene('world', '与凯亚对话', distance=1)]
        report, driver = self.run_pilot(scenes, client, execute=True, steps=1)
        self.assertEqual(report['inputs'], 0)
        self.assertEqual(report['steps'][0]['waiting'], 'fresh_anchor_changed')

    def test_resampling_keeps_the_first_usable_block(self):
        client = FakeClient(chunk(), chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        scenes = [Scene('world', '与凯亚对话', distance=8),
                  Scene('world', '与凯亚对话', distance=8),
                  Scene('kaeya_opening_cutscene', '？？？|你为什么不在前线')]
        report, driver = self.run_pilot(scenes, client, execute=True, steps=2,
                                        samples=2)
        self.assertEqual(report['steps'][0]['samples'], 2)
        self.assertEqual(report['proposed'], 2)
        self.assertEqual(report['inputs'], 1)
        self.assertEqual(report['samples_per_observation'], 2)

    def test_single_sample_keeps_the_no_op_accounting(self):
        client = FakeClient(chunk())
        report, _ = self.run_pilot([Scene('world', '与凯亚对话', distance=8)], client,
                                   execute=True, steps=2, no_op_limit=2, samples=1)
        self.assertEqual(report['stop_reason'], 'stalled_no_ops')
        self.assertEqual(report['proposed'], 2)

    def test_focus_loss_can_wait_for_the_window_to_return(self):
        client = FakeClient(chunk(0, 0, 0, 'W', 'W', 'W', 'W', 'W', 'W'))
        scenes = [Scene('world', '与凯亚对话', distance=8),
                  Scene('world', '与凯亚对话', distance=8),
                  Scene('kaeya_opening_cutscene', '？？？|你为什么不在前线')]
        states = iter([False, False, True, True, True, True, True, True])

        def active():
            try:
                return next(states)
            except StopIteration:
                return True

        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.side_effect = active
        driver.execute.return_value = {'carried': []}
        with TemporaryDirectory() as d:
            report = pilot(None, Path(d), client=client, execute=True, driver=driver,
                           capture=lambda t: frame(),
                           observe=lambda i: scenes.pop(0) if len(scenes) > 1 else scenes[0],
                           pause=lambda _: None, steps=2, samples=1, focus_wait=5)
        self.assertEqual(report['inputs'], 1)
        self.assertEqual(report['focus_waits'], 1)

    def test_wrong_task_stops_before_any_decision(self):
        client = FakeClient(chunk(0, 0, 0, 'W'))
        report, _ = self.run_pilot([Scene('world', '前往奥摩斯港', distance=57)], client,
                                   execute=True)
        self.assertEqual(report['stop_reason'], 'task_not_kaeya:前往奥摩斯港')
        self.assertEqual(client.calls, 0)
        self.assertFalse(report['external_guide'])
        self.assertFalse(report['program_v_refresh'])
