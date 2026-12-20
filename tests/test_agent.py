"""Tests for the autonomous decision loop and action admission boundary."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from uga.agent import _normalize_macro_steps, _validate_macro, dispatch_tool, run_agent
from uga.executor import Executor, ToolResult
from uga.model_adapter import ToolCall
from uga.movement import InputRefused, MoveStatus
from uga.windows import WindowRef


def frame(seed=0):
    image = Image.new("RGB", (320, 180))
    pixels = image.load()
    for y in range(image.height):
        for x in range(image.width):
            pixels[x, y] = ((x * 3 + seed) % 256, (y * 5 + seed) % 256, ((x + y) * 7 + seed) % 256)
    return image


def _jpeg(image):
    from uga.agent import _jpeg_bytes
    return _jpeg_bytes(image)


class ToolDispatchTests(TestCase):
    def test_teleport_preview_is_explicit_and_does_not_call_backend(self):
        backend = Mock(return_value={"state": "returned"})
        executor = Executor(teleport=backend)
        result = dispatch_tool(executor, ToolCall("uga_teleport", {"destination": "Port Ormos"}), preview=True)
        self.assertTrue(result.ok)
        self.assertTrue(result.data["preview"])
        self.assertFalse(result.data["arrival_verified"])
        backend.assert_not_called()

    def test_no_direct_backend_advertises_visual_map_fallback(self):
        result = dispatch_tool(Executor(), ToolCall("uga_teleport", {"destination": "Port Ormos"}), preview=False)
        self.assertFalse(result.ok)
        self.assertTrue(result.data["map_ui_fallback_available"])
        self.assertIn("uga_macro", result.error)

    def test_survey_aim_uses_raw_coordinates_before_rounding_receipt(self):
        result = dispatch_tool(Executor(capture=lambda: frame()), ToolCall("uga_survey", {
            "landmarks": [{"name": "gate", "at": [0.50049, 0.5],
                           "screen_bearing": "center", "est_distance_m": 5}],
            "chosen_target": "gate"}), preview=True)
        self.assertTrue(result.ok)
        self.assertEqual(result.data["target_at"], [0.5, 0.5])
        self.assertEqual(result.data["computed_aim_dx_px"], 1)

    def test_macro_allows_full_supported_game_controls_and_blocks_os_shortcuts(self):
        self.assertEqual(_validate_macro([{"op": "tap", "keys": ["M"]}]),
                         [{"op": "tap", "keys": ["M"]}])
        self.assertEqual(_validate_macro([{"op": "hold", "keys": ["M"], "ms": 120}]),
                         [{"op": "hold", "keys": ["M"], "ms": 120}])
        # A development build allows M in a chord and Ctrl (e.g. map zoom/pan).
        self.assertEqual(_validate_macro([{"op": "hold", "keys": ["M", "F"], "ms": 120}]),
                         [{"op": "hold", "keys": ["M", "F"], "ms": 120}])
        self.assertEqual(_validate_macro([{"op": "tap", "keys": ["Ctrl", "W"]}]),
                         [{"op": "tap", "keys": ["Ctrl", "W"]}])
        self.assertEqual(_validate_macro([{"op": "tap", "keys": ["Shift", "RB"]}]),
                         [{"op": "tap", "keys": ["Shift", "RB"]}])
        for key in ("Alt", "Tab", "Caps", "Pause", "Win"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _validate_macro([{"op": "tap", "keys": [key]}])

    def test_model_macro_single_operation_shorthand_is_normalized_and_still_validated(self):
        executor = Executor()
        accepted = dispatch_tool(
            executor, ToolCall("uga_macro", {"steps": [{"tap": {"keys": ["M", "F"]}}]}), preview=True)
        self.assertTrue(accepted.ok, accepted.error)
        denied = dispatch_tool(
            executor, ToolCall("uga_macro", {"steps": [{"tap": {"keys": ["Tab"]}}]}), preview=True)
        self.assertFalse(denied.ok)

    def test_chunk_uses_full_game_protocol_bounds_and_blocks_os_shortcuts(self):
        valid = "<|action_start|>501 0 0 ; M ; F ; ; ; ;<|action_end|>"
        self.assertEqual(len(_validate_macro([{"op": "chunk", "action": valid}])), 1)
        combined = "<|action_start|>0 0 0 ; M F ; ; ; ; ;<|action_end|>"
        self.assertEqual(len(_validate_macro([{"op": "chunk", "action": combined}])), 1)
        with self.assertRaises(ValueError):
            _validate_macro([{"op": "chunk", "action": "<|action_start|>1100 0 0 ; ; ; ; ; ;<|action_end|>"}])
        blocked = "<|action_start|>0 0 0 ; Alt ; ; ; ; ;<|action_end|>"
        with self.assertRaises(ValueError):
            _validate_macro([{"op": "chunk", "action": blocked}])
        with self.assertRaises(ValueError):
            _validate_macro([{"op": "chunk", "action":
                              "<|action_start|>0 0 0 ; W W ; ; ; ; ;<|action_end|>"}])

    def test_walk_only_checks_every_slice_before_any_input(self):
        driver = Mock()
        executor = Executor(driver=driver)
        executor.walk_keys = frozenset("WA")
        for key in ("D", "W Space", "D W Space", "Shift", "F", "RB", "J", "LB"):
            with self.subTest(key=key):
                call = ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
                    f"<|action_start|>-40 15 0 ; W ; W ; W ; W ; W ; {key}<|action_end|>"}]})
                self.assertFalse(dispatch_tool(executor, call, preview=False).ok)
        for call in (ToolCall("uga_macro", {"steps": [{"op": "tap", "keys": ["Space"]}]}),
                     ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
                         "<|action_start|>0 0 1 ; W ; ; ; ; ;<|action_end|>"}]}),
                     ToolCall("uga_interact", {}), ToolCall("uga_walk", {"keys": ["D"], "ms": 60})):
            self.assertFalse(dispatch_tool(executor, call, preview=False).ok)
        driver.execute.assert_not_called()
        driver.press.assert_not_called()
        walk = ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
            "<|action_start|>-25 0 0 ; W A ; W ; ; ; ;<|action_end|>"}]})
        self.assertTrue(dispatch_tool(executor, walk, preview=True).ok)
        executor.walk_keys = frozenset()
        self.assertFalse(dispatch_tool(executor, walk, preview=True).ok)
        self.assertTrue(dispatch_tool(executor, ToolCall("uga_macro", {"steps": [{"op": "chunk",
            "action": "<|action_start|>50 20 0 ; ; ; ; ; ;<|action_end|>"}]}), preview=True).ok)
        self.assertTrue(dispatch_tool(Executor(), ToolCall("uga_macro", {"steps": [{"op": "chunk",
            "action": "<|action_start|>0 0 0 ; W Space ; ; ; ; ;<|action_end|>"}]}), preview=True).ok)

    def test_max_walk_slices_hard_bounds_directional_slots_before_dispatch(self):
        executor = Executor(driver=Mock())
        executor.walk_keys = frozenset("WAD")
        executor.max_walk_slices = 2
        allowed = ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; W A ; ; D ; ; ;<|action_end|>"}]})
        self.assertTrue(dispatch_tool(executor, allowed, preview=True).ok)
        rejected = ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; W ; A ; D ; ; ;<|action_end|>"}]})
        result = dispatch_tool(executor, rejected, preview=True)
        self.assertFalse(result.ok)
        self.assertIn("max_walk_slices (2)", result.error)
        executor.driver.execute.assert_not_called()
        for value in (0, 7, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _validate_macro([{"op": "chunk", "action":
                    "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}],
                    walk_keys=frozenset("W"), max_walk_slices=value)
        with self.assertRaisesRegex(ValueError, "requires non-empty walk_keys"):
            _validate_macro([{"op": "chunk", "action":
                "<|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>"}],
                walk_keys=frozenset(), max_walk_slices=1)

    def test_locked_diagonal_rejects_single_keys_and_camera_before_any_input(self):
        executor = Executor(driver=Mock())
        executor.walk_keys = frozenset('WA')
        executor.exact_walk = True
        executor.max_camera_delta = 0
        executor.max_walk_slices = 2
        for dx, dy, groups in [(0, 0, 'W A ; W'), (0, 0, 'A ; W A'), (1, 0, 'W A ;'),
                               (0, -1, ' ;'), (0, 0, 'W A ; W A ; A W')]:
            action = f'<|action_start|>{dx} {dy} 0 ; {groups}' + ' ;' * (5 - groups.count(';')) + '<|action_end|>'
            call = ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action': action}]})
            for preview in (True, False):
                self.assertFalse(dispatch_tool(executor, call, preview=preview).ok)
        executor.driver.execute.assert_not_called()
        good = ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
            '<|action_start|>0 0 0 ; A W ; W A ; ; ; ;<|action_end|>'}]})
        self.assertTrue(dispatch_tool(executor, good, preview=True).ok)
        twice = ToolCall('uga_macro', {'steps': good.arguments['steps'] * 2})
        self.assertFalse(dispatch_tool(executor, twice, preview=False).ok)
        executor.driver.execute.assert_not_called()
        idle = ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
            '<|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>'}]})
        self.assertTrue(dispatch_tool(executor, idle, preview=True).ok)
        executor.walk_keys = frozenset('WASD')
        executor.exact_walk = False
        for pair in ('A D', 'W S'):
            call = ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
                f'<|action_start|>0 0 0 ; {pair} ; ; ; ; ;<|action_end|>'}]})
            self.assertFalse(dispatch_tool(executor, call, preview=True).ok)

    def test_only_pure_lumine_camera_proposals_can_be_scaled_for_walking(self):
        from uga.agent import _bounded_camera_proposal
        from uga.abilities import parse_step
        for dx, dy, wheel, key, expected in [(210, 55, 0, '', (120, 31)),
                                            (30, -240, 0, '', (15, -120)),
                                            (165, 20, 0, 'W', None), (220, 0, 0, 'D Space', None),
                                            (125, 0, 1, '', None), (0, 115, 0, '', None)]:
            proposal = ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
                f'<|action_start|>{dx} {dy} {wheel} ; ; ; ; ; ; {key}<|action_end|>'}]},
                source='lumine2_native_movement_action', native_proposal={'mouse': [dx, dy, wheel]})
            bounded = _bounded_camera_proposal(proposal, 120)
            self.assertEqual(bounded.native_proposal, {'mouse': [dx, dy, wheel]})
            if expected is None:
                self.assertIs(bounded, proposal)
            else:
                chunk = parse_step(bounded.arguments['steps'][0]).chunk
                self.assertEqual(chunk.mouse, (*expected, 0))
                self.assertFalse(any(chunk.steps))
                self.assertIn(f'{dx} {dy}', proposal.arguments['steps'][0]['action'])

    def test_opt_in_trim_never_adds_keys_or_hides_a_forbidden_slot(self):
        from uga.agent import _shorten_native_walk
        from uga.abilities import parse_step
        executor = Executor()
        executor.walk_keys = frozenset('W')
        executor.exact_walk = True
        executor.max_walk_slices = 2
        executor.max_camera_delta = 0
        def proposal(keys, mouse='0 0 0'):
            return ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
                '<|action_start|>' + mouse + ' ; ' + ' ; '.join(keys) + '<|action_end|>'}]},
                source='lumine2_native_movement_action')
        full = proposal(['W'] * 6)
        self.assertIs(_shorten_native_walk(full, executor), full)
        self.assertFalse(dispatch_tool(executor, full, preview=True).ok)
        executor.trim_walk = True
        for raw in (proposal([''] * 6), proposal([''] * 6, '-265 95 0'),
                    proposal(['W'] * 6, '1 0 0'), proposal(['W'] * 6, '0 0 1'),
                    *(proposal(['W'] * 5 + [key]) for key in ('A', 'Shift', 'W D', ''))):
            self.assertIs(_shorten_native_walk(raw, executor), raw)
        for keys in ('W', 'W A'):
            executor.walk_keys = frozenset(keys.split())
            shortened = _shorten_native_walk(proposal([keys] * 6), executor)
            self.assertTrue(dispatch_tool(executor, shortened, preview=True).ok)
            chunk = parse_step(shortened.arguments['steps'][0]).chunk
            self.assertEqual(chunk.steps, (tuple(keys.split()),) * 2 + ((),) * 4)

    def test_mcp_camera_delta_limit_accepts_real_lumine2_turn_and_enforces_400px_bound(self):
        executor = Executor()
        executor.max_camera_delta = 400
        allowed = dispatch_tool(executor, ToolCall("uga_macro", {"steps": [{
            "op": "chunk", "action": "<|action_start|>-185 -320 0 ; W ; W ; W ; W ; W ; W<|action_end|>"}]}),
            preview=True)
        self.assertTrue(allowed.ok, allowed.error)
        pure_camera = dispatch_tool(executor, ToolCall("uga_macro", {"steps": [{
            "op": "chunk", "action": "<|action_start|>-185 -320 0 ; ; ; ; ; ;<|action_end|>"}]}),
            preview=True)
        self.assertTrue(pure_camera.ok, pure_camera.error)
        for dx, dy in ((401, 0), (0, -401)):
            with self.subTest(dx=dx, dy=dy):
                denied = dispatch_tool(executor, ToolCall("uga_macro", {"steps": [{
                    "op": "chunk", "action":
                    f"<|action_start|>{dx} {dy} 0 ; ; ; ; ; ;<|action_end|>"}]}), preview=True)
                self.assertFalse(denied.ok)
                self.assertIn("delegation limit", denied.error)


class AgentLoopTests(TestCase):
    class Adapter:
        model = "synthetic-model"
        protocol = "tools"
        timeout_s = 5.0
        endpoint = type("EndpointStub", (), {"api_url": "http://127.0.0.1:9/v1/chat/completions"})()

        def __init__(self, call, delay_s=0.0):
            self.call = call
            self.calls = 0
            self.delay_s = delay_s

        def choose(self, goal, image, *, history, timeout_s):
            self.calls += 1
            if self.delay_s:
                sleep(self.delay_s)
            return self.call

    @staticmethod
    def _live_guard(driver):
        def guard():
            if driver.stop_requested():
                raise InputRefused(MoveStatus.CANCELLED)
            if not driver.is_target_active():
                raise InputRefused(MoveStatus.TARGET_INACTIVE)
        return guard

    @staticmethod
    def _driver():
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        return driver

    def test_preview_loop_observes_and_never_sends_input(self):
        driver = Mock()
        executor = Executor(driver=driver)
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "pace": "short"}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=2,
                               capture=lambda _target: frame(), execute=False, settle_s=0)
            saved = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_previewed"], 1)
        self.assertFalse(report["objective_verified"])
        self.assertEqual(saved["stop_reason"], "step_budget")
        driver.press.assert_not_called()
        driver.execute.assert_not_called()

    def test_launch_error_stops_without_followup_input(self):
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        calls = []

        def teleport(destination):
            calls.append(destination)
            return {"state": "launch_error", "request_id": "offline1234"}

        executor = Executor(driver=driver, teleport=teleport)
        adapter = self.Adapter(ToolCall("uga_teleport", {"destination": "Port Ormos"}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="teleport to Port Ormos", max_steps=4,
                               seconds=10, capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "teleport_outcome_unknown")
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(calls, ["Port Ormos"])
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_uncertain"], 1)

    def test_uncertain_direct_teleport_stops_without_replay(self):
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        executor = Executor(driver=driver, teleport=lambda _destination: {
            "state": "wait_timeout", "native_task_may_still_be_running": True,
            "quest_verified": False})
        adapter = self.Adapter(ToolCall("uga_teleport", {"destination": "Port Ormos"}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="teleport to Port Ormos", max_steps=4,
                               seconds=10, capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "teleport_outcome_unknown")
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_uncertain"], 1)

    def test_cold_native_preview_reports_age_without_bypassing_live_guard(self):
        for execute in (False, True):
            clock = [10.0]
            driver = self._driver()
            executor = Executor(driver=driver, guard=self._live_guard(driver))
            executor.walk_keys = frozenset('W')
            executor.max_camera_delta = 0
            executor.exact_walk = executor.trim_walk = True
            executor.max_walk_slices = 2
            adapter = self.Adapter(None)
            adapter.protocol = 'lumine2_native_movement'
            def choose(*args, **kwargs):
                clock[0] += 7.5
                return ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
                    '<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>'}]},
                    source='lumine2_native_movement_action', native_proposal={'kind': 'walk', 'slots': [['W']] * 6})
            adapter.choose = Mock(side_effect=choose)
            with (TemporaryDirectory() as tmp, patch('uga.agent.monotonic', side_effect=lambda: clock[0]),
                  patch('uga.agent._inspect_hud', return_value={'ui_mode': 'world_gameplay'}),
                  patch('uga.teleport_tool.assess_path_safety', return_value={
                      'risk_level': 'safe', 'near_ground': {'front': 'clear', 'left': 'clear', 'right': 'clear'}})):
                report = run_agent(WindowRef(1, 2), Path(tmp), executor=executor, adapter=adapter,
                    goal='walk', max_steps=1, seconds=15, capture=lambda _: frame(), execute=execute,
                    max_observation_age_s=6, settle_s=0)
            events = [e['event'] for e in report['events']]
            self.assertIn('native_proposal', events)
            self.assertEqual(report['actions_sent'], 0)
            self.assertEqual(adapter.choose.call_count, 1)
            driver.execute.assert_not_called()
            if execute:
                self.assertEqual(report['stop_reason'], 'stale_model_response')
                self.assertIn('stale_decision_discarded', events)
                self.assertNotIn('decision', events)
                self.assertNotIn('walk_shortened', events)
            else:
                self.assertEqual(report['stop_reason'], 'step_budget')
                self.assertIn('stale_preview', events)
                self.assertIn('walk_shortened', events)
                self.assertEqual(report['actions_previewed'], 0)

    def test_native_direct_fresh_landmark_turns_keep_path_and_stall_evidence_passive(self):
        def proposal(dx=0, key=''):
            return ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
                f'<|action_start|>{dx} 0 0 ; {key} ; ; ; ; ;<|action_end|>'}]},
                source='lumine2_native_movement_action')

        idle = ToolCall('uga_observe', {}, source='lumine2_native_movement_idle')
        goal = '靠近长梯脚下的铜灯'
        adapter = self.Adapter(None)
        adapter.protocol = 'lumine2_native_movement'
        adapter.native_direct = adapter.accepts_extended_vision = True
        driver = self._driver()
        driver.execute.return_value = {'released': True}
        marker = dict(hint='向右转到下一段', ncc=.95, reference_index=2, arrival_candidate=True)
        hud = dict(ui_mode='world_gameplay', minimap_present=True, hp_bar_present=True, hp_ratio=1.)
        images = [frame(i * 20) for i in range(10)]
        for actions in ([proposal(key='W')] * 7, [idle, idle] + [proposal(650)] * 5):
            executor = Executor(driver=driver, guard=self._live_guard(driver))
            executor.path_anchors = [object()]
            adapter.choose = Mock(side_effect=actions)
            capture = Mock(side_effect=images)
            with (self.subTest(action=actions[0].name), TemporaryDirectory() as tmp,
                  patch('uga.agent._inspect_hud', side_effect=[hud] + [dict(hud, f_prompt_visible=True, hp_ratio=.1)] * 18),
                  patch('uga.agent._compare', side_effect=lambda *_: dict(player_translated=False,
                        minimap_match_shift_px=[0, 0], minimap_match_ncc=.99)),
                  patch('uga.agent.minimap_displacement', return_value=None),
                  patch('uga.guide_tracker.extract_minimap_features', return_value={}),
                  patch('uga.guide_trajectory.match_path_anchor', return_value=marker),
                  patch('uga.agent.inspect_quest_marker') as quest, patch('uga.knowledge_hub.model_search') as search,
                  patch('uga.teleport_tool.assess_path_safety') as ground):
                report = run_agent(WindowRef(1, 2), Path(tmp), executor=executor, adapter=adapter,
                                   goal=goal, max_steps=7, seconds=15, execute=True, settle_s=0, capture=capture)
                self.assertEqual(report['stop_reason'], 'step_budget')
                self.assertEqual(report['model_calls'], 7)
                self.assertEqual(report['actions_sent'], 7 - actions.count(idle))
                self.assertEqual([c.args[0] for c in adapter.choose.call_args_list], [goal] * 7)
                self.assertEqual([c.args[1] for c in adapter.choose.call_args_list], images[:7])
                self.assertTrue(all(c.kwargs['history'] == [] and 'screen_state' not in c.kwargs
                                    for c in adapter.choose.call_args_list))
                quest.assert_not_called()
                search.assert_not_called()
                ground.assert_not_called()
                anchors = [e for e in report['events'] if e['event'] == 'path_anchor']
                self.assertEqual(len(anchors), 8)
                self.assertEqual(anchors[-1]['phase'], 'after_action')
                self.assertTrue(anchors[-1]['arrival_candidate'])
                receipts = [e for e in report['events'] if e['event'] == 'post_action_observation']
                self.assertEqual(len(receipts), report['actions_sent'])
                self.assertFalse(report['objective_verified'])

    def test_native_direct_rechecks_stop_focus_and_parent_deadline_after_inference(self):
        for stop in ('f8', 'target_inactive', 'time_budget'):
            clock = [10.0]
            driver = self._driver()
            executor = Executor(driver=driver, guard=self._live_guard(driver))
            adapter = self.Adapter(None)
            adapter.native_direct = True
            adapter.protocol = 'lumine2_native_movement'
            adapter.timeout_s = 15
            def choose(*args, **kwargs):
                self.assertEqual(kwargs['timeout_s'], 9)
                driver.stop_requested.return_value = stop == 'f8'
                driver.is_target_active.return_value = stop != 'target_inactive'
                clock[0] += 10 if stop == 'time_budget' else 7.5
                return ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
                    '<|action_start|>615 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>'}]},
                    source='lumine2_native_movement_action')
            adapter.choose = Mock(side_effect=choose)
            with (self.subTest(stop=stop), TemporaryDirectory() as tmp,
                  patch('uga.agent.monotonic', side_effect=lambda: clock[0])):
                report = run_agent(WindowRef(1, 2), Path(tmp), executor=executor, adapter=adapter,
                                   goal='钟楼', max_steps=2, seconds=30, execute=True, deadline_at=19,
                                   capture=lambda _: frame(), settle_s=0, max_observation_age_s=None)
                self.assertEqual(report['stop_reason'], stop)
                self.assertEqual(report['actions_sent'], 0)
                adapter.choose.assert_called_once()
                driver.execute.assert_not_called()
                driver.release_all.assert_called_once()

    def test_none_observation_age_disables_staleness_check(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}), delay_s=0.02)
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0,
                               max_observation_age_s=None)
            saved = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["stop_reason"], "step_budget")
        decisions = [e for e in report["events"] if e["event"] == "decision"]
        self.assertEqual(len(decisions), 1)
        self.assertIsNone(decisions[0]["freshness_limit_s"])
        self.assertEqual(saved["stop_reason"], "step_budget")

    def test_decision_and_post_action_frames_link_by_sha_and_time(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        before, after = frame(0), frame(40)
        captures = iter((before, after))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=5,
                               capture=lambda _target: next(captures),
                               execute=True, settle_s=0)
            files = {path.name for path in Path(tmp).glob("*.jpg")}
            before_path = Path(tmp) / "frame-001.jpg"
            after_path = Path(tmp) / "action-001.jpg"
            before_bytes = before_path.read_bytes()
            after_bytes = after_path.read_bytes()
            self.assertEqual(before_bytes, _jpeg(before))
            self.assertEqual(after_bytes, _jpeg(after))
        self.assertEqual(files, {"frame-001.jpg", "action-001.jpg"})
        decision = next(e for e in report["events"] if e["event"] == "decision")
        self.assertEqual(decision["frame_file"], "frame-001.jpg")
        self.assertEqual(decision["frame_sha256"], hashlib.sha256(before_bytes).hexdigest())
        self.assertEqual(decision["frame_phase"], "before_decision")
        self.assertEqual(decision["frame_captured_unix_s"],
                         next(e for e in report["events"]
                              if e["event"] == "frame_saved" and e["file"] == "frame-001.jpg"
                              )["captured_unix_s"])
        post = next(e for e in report["events"] if e["event"] == "post_action_observation")
        self.assertEqual(post["frame_file"], "action-001.jpg")
        self.assertEqual(post["frame_phase"], "after_action")
        self.assertEqual(post["frame_sha256"], hashlib.sha256(after_bytes).hexdigest())
        self.assertEqual(report["final_frame"]["file"], "action-001.jpg")
        self.assertTrue(report["final_frame"]["reused"])
        self.assertEqual(report["final_frame"]["phase"], "final")
        self.assertEqual([row["file"] for row in report["frames"]],
                         ["frame-001.jpg", "action-001.jpg", "action-001.jpg"])
        self.assertEqual([row["phase"] for row in report["frames"]],
                         ["before_decision", "after_action", "final"])
        self.assertEqual(len({row["sha256"] for row in report["frames"]}), 2)

    def test_identical_frames_are_not_duplicated_in_evidence(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        still = frame(0)
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=5,
                               capture=lambda _target: still, execute=True, settle_s=0)
            files = {path.name for path in Path(tmp).glob("*.jpg")}
        self.assertEqual(files, {"frame-001.jpg"})
        self.assertEqual([row["file"] for row in report["frames"]],
                         ["frame-001.jpg", "frame-001.jpg", "frame-001.jpg"])
        self.assertEqual([row["reused"] for row in report["frames"]], [False, True, True])
        self.assertEqual([row["phase"] for row in report["frames"]],
                         ["before_decision", "after_action", "final"])
        self.assertTrue(all(row["duplicate_of"] == "frame-001.jpg"
                            for row in report["frames"][1:]))
        self.assertEqual(len({row["sha256"] for row in report["frames"]}), 1)
        self.assertEqual(report["final_frame"]["sha256"], report["frames"][0]["sha256"])

    def test_f8_cancel_stops_before_any_capture_or_input(self):
        driver = self._driver()
        driver.stop_requested.return_value = True
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=3, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
            jpgs = list(Path(tmp).glob("*.jpg"))
        self.assertEqual(report["stop_reason"], "f8")
        self.assertEqual(adapter.calls, 0)
        self.assertEqual(report["actions_sent"], 0)
        self.assertIsNone(report["final_frame"])
        self.assertEqual(jpgs, [])
        driver.press.assert_not_called()
        driver.release_all.assert_called_once()

    def test_target_window_loss_stops_without_replaying_input(self):
        driver = self._driver()
        driver.is_target_active.return_value = False
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=3, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "target_inactive")
        self.assertEqual(adapter.calls, 0)
        self.assertEqual(report["actions_sent"], 0)
        driver.release_all.assert_called_once()

    def test_lumine2_pixel_camera_delta_reaches_driver_unscaled(self):
        """A Lumine2 relative-pixel header must stay raw pixels in the agent path.

        ``lumine2_movement`` adapter output is exactly ``uga_macro`` with
        ``to_uga_step`` output: one ``chunk`` step whose action is the parsed
        header re-serialised verbatim (no unit conversion). The executor then
        calls ``build_plan`` with its default ``look_scale=1.0``, so a 501 px
        camera delta must reach the driver as 501, never as a per-mille value
        scaled by ``view.width / 1000`` (which would clamp to 900 here).
        """
        driver = self._driver()
        driver.execute.return_value = {"released": True}
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        action = "<|action_start|>501 0 0 ; W ; ; ; ; ; <|action_end|>"
        step = {"op": "chunk", "action": action}
        self.assertEqual(_validate_macro([step]), [step])
        adapter = self.Adapter(ToolCall("uga_macro", {"steps": [step]}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="track the quest", max_steps=1, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "step_budget")
        self.assertEqual(report["actions_sent"], 1)
        driver.execute.assert_called_once()
        plan = driver.execute.call_args.args[0]
        self.assertEqual(plan.look, (501, 0))
        self.assertEqual([segment.held for segment in plan.segments][0], ("W",))
        self.assertEqual(plan.wheel, 0)

    def test_lumine2_stall_monitor_tracks_one_unturned_wasd_direction(self):
        from uga.agent import _pure_direction_decision
        right = ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; D ; D ; ; ; ;<|action_end|>"}]})
        mixed = ToolCall("uga_macro", {"steps": [
            {"op": "chunk", "action":"<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"},
            {"op": "chunk", "action":"<|action_start|>0 0 0 ; D ; ; ; ; ;<|action_end|>"},
        ]})
        self.assertTrue(_pure_direction_decision(right))
        self.assertFalse(_pure_direction_decision(mixed))

    def _run_local_batches(self, actions, matches, *, huds=None, danger=False, walk_keys=None,
                           settled_delta=None):
        adapter = self.Adapter(None)
        adapter.protocol = "lumine2_movement"
        adapter.choose = Mock(side_effect=[ToolCall("uga_macro", {"steps": [{"op": "chunk",
            "action": f"<|action_start|>{dx} 0 0 ; {key} ; ; ; ; ;<|action_end|>"}]},
            source='lumine2_movement_action') for key, dx in actions])
        driver = self._driver()
        driver.execute.return_value = {"released": True}
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        executor.walk_keys = walk_keys
        executor.max_camera_delta = 120
        hud = {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 1.0}
        image = frame()
        with (TemporaryDirectory() as tmp, patch("uga.agent._compare", side_effect=matches),
              patch("uga.agent.minimap_displacement", return_value=settled_delta),
              patch("uga.agent._inspect_hud", side_effect=huds, return_value=hud),
               patch("uga.teleport_tool.assess_path_safety", return_value={
                   "risk_level": "danger" if danger else "safe",
                   "near_ground": {'front': 'clear', 'left': 'clear', 'right': 'clear'}})):
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                adapter=adapter, goal="walk to the steps", max_steps=len(actions), seconds=5,
                capture=lambda _: image, execute=True, settle_s=0)
        driver.release_all.assert_called_once()
        return report, adapter.choose.call_args_list

    def test_arrival_handoff_uses_final_post_walk_frame_without_an_extra_call(self):
        adapter = self.Adapter(None)
        adapter.protocol = 'lumine2_native_movement'
        adapter.choose = Mock(return_value=ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
            '<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>'}]}))
        driver = self._driver()
        driver.execute.return_value = {'released': True}
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        executor.walk_keys = frozenset('W')
        executor.path_anchors = [object()]
        end = dict(hint='此处继续冲到下个路段', ncc=.95, reference_index=2, timestamp='16:19', arrival_candidate=True)
        hud = dict(ui_mode='world_gameplay', minimap_present=True, hp_bar_present=True, hp_ratio=1.)
        for budget in (2, 5):
            with (TemporaryDirectory() as tmp, patch('uga.agent._inspect_hud', return_value=hud),
                  patch('uga.teleport_tool.assess_path_safety', return_value={
                      'risk_level': 'safe', 'near_ground': {'front': 'clear', 'left': 'clear', 'right': 'clear'}}),
                  patch('uga.guide_tracker.extract_minimap_features', return_value={}),
                  patch('uga.guide_trajectory.match_path_anchor', side_effect=[None, end, end]) as match,
                  patch('uga.knowledge_hub.model_search') as search):
                adapter.choose.reset_mock()
                report = run_agent(WindowRef(1, 2), Path(tmp), executor=executor, adapter=adapter,
                                   goal='长梯脚下停步', max_steps=budget, seconds=5, execute=True, settle_s=0,
                                   capture=Mock(side_effect=[frame(i) for i in (0, 15, 30, 40)]))
                search.assert_not_called()
                self.assertEqual(match.call_count, 3)
                self.assertEqual(adapter.choose.call_count, 2)
                self.assertNotIn(end['hint'], adapter.choose.call_args.args[0])
                self.assertEqual(report['model_calls'], 2)
                self.assertEqual(report['actions_sent'], 2)
                self.assertEqual(report['stop_reason'], 'movement_path_handoff')
                self.assertFalse(report['objective_verified'])
                evidence = next(e for e in report['events'] if e['event'] == report['stop_reason'])
                self.assertEqual(evidence['reason'], 'arrival_candidate')
                self.assertEqual(evidence['frame_file'], 'action-002.jpg')

    def test_stair_glare_limits_walk_and_reports_rejection_before_retry(self):
        adapter = self.Adapter(None)
        adapter.protocol = 'lumine2_native_movement'
        adapter.choose = Mock(side_effect=[ToolCall('uga_macro', {'steps': [{'op': 'chunk', 'action':
            '<|action_start|>0 0 0' + ' ; W' * n + ' ;' * (6-n) + '<|action_end|>'}]}) for n in (6, 2)])
        driver = self._driver()
        driver.execute.return_value = {'released': True}
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        executor.walk_keys = frozenset('W')
        executor.max_walk_slices = 4
        hud = dict(ui_mode='world_gameplay', hp_bar_present=True, hp_ratio=1.)
        with (TemporaryDirectory() as tmp, patch('uga.agent._inspect_hud', return_value=hud),
              Image.open(Path(__file__).parent / 'fixtures/stair_safety/stone_stairs_glowing_player.png') as image):
            report = run_agent(WindowRef(1, 2), Path(tmp), executor=executor, adapter=adapter,
                               goal='沿台阶短步走', max_steps=2, seconds=5, execute=True, settle_s=0,
                               capture=lambda _: image)
        self.assertEqual((report['actions_sent'], report['tool_errors']), (1, 1))
        self.assertIn('收紧到2片', adapter.choose.call_args_list[0].args[0])
        self.assertIn('max_walk_slices (2)', adapter.choose.call_args_list[1].args[0])
        self.assertEqual(executor.max_walk_slices, 4)
        driver.release_all.assert_called_once()

    def test_walk_with_failed_post_capture_has_no_settled_evidence(self):
        driver = self._driver()
        driver.execute.return_value = {"released": True}
        adapter = self.Adapter(ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}))
        adapter.protocol = "lumine2_movement"
        capture = Mock(side_effect=[frame(), RuntimeError("capture failed")])
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=Executor(driver=driver),
                adapter=adapter, goal="bridge", max_steps=1, capture=capture, execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "post_action_capture_error")
        self.assertEqual(capture.call_count, 2)
        self.assertFalse(any(e["event"] == "settled_observation" for e in report["events"]))

    def test_lumine2_retries_bad_input_locally_then_reports_unresolved_rejections(self):
        report, calls = self._run_local_batches([("D W Space", -40), ("W", 0)], [{}],
                                                walk_keys=frozenset("WA"))
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["tool_errors"], 0)
        self.assertEqual(report["stop_reason"], "movement_safety_handoff")
        self.assertEqual(len(calls), 1)
        rejected, = [e for e in report["events"] if e["event"] == "movement_proposal_rejected"]
        self.assertEqual(rejected["rejected"], ["D"])

        report, calls = self._run_local_batches([("W Space", 0), ("W", 0)], [{}, {}],
                                                walk_keys=frozenset("W"))
        self.assertEqual(report["actions_sent"], 1)
        self.assertEqual(report["tool_errors"], 1)
        self.assertIn("Space", calls[1].args[0])
        self.assertEqual(report["stop_reason"], "step_budget")
        for attempts in (1, 2, 4):
            with self.subTest(attempts=attempts):
                report, calls = self._run_local_batches([("", -225)] * attempts, [])
                self.assertEqual(report["stop_reason"], "movement_rejected_handoff")
                self.assertEqual(report["actions_sent"], 0)
                self.assertEqual(report["tool_errors"], min(attempts, 2))
                self.assertTrue(report["handoff"])
                if attempts > 1:
                    self.assertIn("120", calls[1].args[0])
                    self.assertNotIn("valid step examples", calls[1].args[0])

    def test_late_minimap_update_is_verified_only_for_executed_movement(self):
        evidence = {"mode": "settled_minimap_match", "shift_px": [2, 0], "ncc": 0.96}
        for key, dx, expect in (("W D Space", -40, True), ("", 20, False), ("W", 180, False)):
            with self.subTest(key=key, dx=dx):
                report, _ = self._run_local_batches([(key, dx), ("", -225), ("", -165)],
                    [{"camera_whip": True, "player_translated": False}], settled_delta=evidence)
                settled = [e for e in report["events"] if e["event"] == "settled_observation"]
                self.assertEqual(bool(settled), expect)
                if expect:
                    self.assertEqual(settled[0]["translation_evidence"], evidence)
                    self.assertEqual(report["stop_reason"], "movement_rejected_handoff")

    def test_direction_change_interrupts_accumulation_and_feedback_clears_after_translation(self):
        shift = {"minimap_match_shift_px": [1, 0], "minimap_match_ncc": 0.86, "player_translated": False}
        report, calls = self._run_local_batches([("W", 0), ("D", 0), ("D", 0), ("D", 0)],
                                               [dict(shift) for _ in range(4)])
        events = [e for e in report["events"] if e["event"] == "post_action_observation"]
        self.assertEqual([e["step"] for e in events if e["player_translated"]], [3])
        self.assertEqual(events[2]["translation_evidence"]["direction"], "D")
        self.assertEqual(calls[3].args[0], calls[0].args[0])
        self.assertEqual(calls[3].args[0].splitlines()[0], 'walk to the steps')

    def test_mixed_short_steps_check_window_before_stall_and_reset_after_progress(self):
        actions = [('W A', 0), ('W', 20)] * 6
        delta = dict(minimap_match_shift_px=[0, 0], minimap_match_ncc=.88, player_translated=False)
        evidence = {'mode': 'settled_minimap_match', 'shift_px': [1, -2], 'ncc': .91}
        report, _ = self._run_local_batches(actions, [dict(delta) for _ in actions], settled_delta=evidence)
        self.assertEqual(report['stop_reason'], 'step_budget')
        windows = [e for e in report['events'] if e['event'] == 'post_action_observation' and e['player_translated']]
        self.assertEqual([e['step'] for e in windows], [4, 8, 12])
        self.assertTrue(all(e['unverified_walks'] == 0 for e in windows))
        for weak in [None, dict(evidence, ncc=.53)]:
            report, _ = self._run_local_batches(actions, [dict(delta) for _ in actions], settled_delta=weak)
            self.assertEqual(report['stop_reason'], 'movement_stall_handoff')
            self.assertEqual(report['actions_sent'], 6)

    def test_camera_only_leg_scales_look_but_refuses_walking(self):
        report, _ = self._run_local_batches([('', -180), ('W', -180)], [{}], walk_keys=frozenset())
        scaled = [e for e in report['events'] if e['event'] == 'camera_rescaled']
        self.assertEqual(len(scaled), 1)
        self.assertIn('-120 0 0', scaled[0]['bounded']['steps'][0]['action'])
        self.assertEqual(report['actions_sent'], 1)
        self.assertEqual(report['tool_errors'], 1)
        self.assertEqual(report['stop_reason'], 'movement_rejected_handoff')
        self.assertTrue(any('keys outside walk_keys: W' in e.get('error', '') for e in report['events']))

    def test_explicit_camera_search_can_use_whole_batch_budget(self):
        marker = {'visible': True, 'direction_only': True, 'arrow_dx_dy': [-22, -10]}
        with patch('uga.agent.inspect_quest_marker', return_value=marker):
            report, calls = self._run_local_batches([('', -50)] * 6, [{} for _ in range(6)], walk_keys=frozenset())
        self.assertEqual(report['stop_reason'], 'step_budget')
        self.assertEqual(report['actions_sent'], 6)
        self.assertTrue(all('不移动' in call.args[0] for call in calls))

    def test_camera_motion_never_claims_walking_and_stops_after_repeated_turns(self):
        report, _ = self._run_local_batches([("", 50), ("", -50)] * 3, [
            {"player_translated": True, "minimap_shift_px": [3, 0]} for _ in range(6)])
        self.assertEqual(report["stop_reason"], "movement_camera_handoff")
        self.assertLess(report["actions_sent"], 6)
        self.assertFalse(any(e.get("player_translated") for e in report["events"]))

    def test_danger_blocks_walk_and_new_health_or_interaction_stops_next_action(self):
        actions = [("W", 0)] * 3
        report, _ = self._run_local_batches(actions, [], danger=True)
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["stop_reason"], "movement_safety_handoff")
        hud = {"ui_mode": "world_gameplay", "hp_bar_present": True, "hp_ratio": 1.0}
        for change, expected in (({"hp_ratio": 0.78}, "movement_safety_handoff"),
                                 ({"f_prompt_visible": True}, "movement_landmark_handoff"),
                                 ({"ui_mode": "menu_or_overlay"}, "movement_safety_handoff")):
            with self.subTest(change=change):
                report, calls = self._run_local_batches(actions, [{}], huds=[hud, {**hud, **change}, {**hud, **change}])
                self.assertEqual(len(calls), 1)
                self.assertEqual(report["actions_sent"], 1)
                self.assertEqual(report["stop_reason"], expected)
                self.assertFalse(report["objective_verified"])

    def test_lumine2_forward_stall_gets_local_route_feedback_then_handoffs(self):
        action = ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"}]})

        class LumineAdapter:
            model = "synthetic-lumine2"
            protocol = "lumine2_movement"
            timeout_s = 5.0
            endpoint = AgentLoopTests.Adapter.endpoint
            def __init__(self): self.goals = []
            def choose(self, goal, image, *, history, timeout_s):
                self.goals.append(goal)
                return action

        driver = self._driver()
        driver.execute.return_value = {"released": True}
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = LumineAdapter()
        delta = {"visual_delta": "similar", "minimap_shift_px": [0.0, 0.0],
                 "player_translated": False, "camera_whip": False,
                 "minimap_match_shift_px": [0.0, 0.0], "minimap_match_ncc": 0.9}
        with TemporaryDirectory() as tmp, patch("uga.agent._compare", return_value=delta):
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                adapter=adapter, goal="Reach the bridge entrance safely", max_steps=6,
                seconds=5, capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "movement_stall_handoff")
        self.assertTrue(report["handoff"])
        self.assertEqual(report["actions_sent"], 4)
        self.assertIn("不要原样重复", adapter.goals[2])
        self.assertIn("不要原样重复", adapter.goals[3])
        self.assertFalse(report["objective_verified"])
        driver.release_all.assert_called_once()

    def test_lumine2_small_minimap_steps_do_not_trigger_stall_handoff(self):
        action = ToolCall("uga_macro", {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"}]})

        class LumineAdapter:
            model = "synthetic-lumine2"
            protocol = "lumine2_movement"
            timeout_s = 5.0
            endpoint = AgentLoopTests.Adapter.endpoint
            def choose(self, goal, image, *, history, timeout_s):
                return action

        driver = self._driver()
        driver.execute.return_value = {"released": True}
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        matches = [
            {"visual_delta": "changed", "minimap_shift_px": [0.0, 0.0],
             "player_translated": False, "camera_whip": False,
             "minimap_match_shift_px": [1.0, 0.0], "minimap_match_ncc": 0.9}
            for _ in range(4)
        ]
        with TemporaryDirectory() as tmp, patch("uga.agent._compare", side_effect=matches):
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                adapter=LumineAdapter(), goal="Reach the bridge entrance safely", max_steps=4,
                seconds=5, capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "step_budget")
        self.assertFalse(report.get("handoff", False))
        translated = [event for event in report["events"]
                      if event["event"] == "post_action_observation" and event["player_translated"]]
        self.assertEqual(len(translated), 2)

    def test_lumine2_idle_handoff_returns_to_primary_decision_loop(self):
        driver = self._driver()
        executor = Executor(driver=driver)
        executor.delegate_lumine2 = Mock(return_value=ToolResult(True, "lumine2_move", {
            "handoff": True, "stop_reason": "movement_idle_handoff", "actions_sent": 0,
            "actions_uncertain": 0, "success_verified": False}))

        class Decisions:
            model = "synthetic-model"
            protocol = "tools"
            timeout_s = 5.0
            endpoint = AgentLoopTests.Adapter.endpoint
            def __init__(self): self.calls = 0
            def choose(self, goal, image, *, history, timeout_s):
                self.calls += 1
                if self.calls == 1:
                    return ToolCall("uga_lumine2_move", {"objective": "track", "max_batches": 1})
                return ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        adapter = Decisions()
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                adapter=adapter, goal="reach goal", max_steps=2, seconds=5,
                capture=lambda _target: frame(), execute=True, settle_s=0,
                max_observation_age_s=None)
        self.assertEqual(adapter.calls, 2)
        executor.delegate_lumine2.assert_called_once()
        self.assertEqual(report["stop_reason"], "step_budget")
        self.assertFalse(report["objective_verified"])

    def test_rejection_returns_control_only_after_verified_release_and_fresh_capture(self):
        for released, uncertain, expected in [(True, 0, 'model_requested_stop_unverified'),
                                              (False, 0, 'delegation_error'), (True, 1, 'delegation_error')]:
            executor = Executor(driver=self._driver())
            executor.delegate_lumine2 = Mock(return_value=ToolResult(False, 'lumine2_move', {
                'handoff': True, 'stop_reason': 'movement_rejected_handoff', 'inputs_released': released,
                'actions_sent': 1, 'actions_uncertain': uncertain}, 'movement_action_rejected'))
            calls = [ToolCall('uga_lumine2_move', {'objective': 'bridge', 'max_batches': 2}),
                     ToolCall('uga_done', {'reason': 'review'})]
            adapter = self.Adapter(None)
            adapter.choose = Mock(side_effect=calls)
            capture = Mock(side_effect=[frame(), frame(10)])
            with TemporaryDirectory() as tmp:
                report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                    adapter=adapter, goal='bridge', max_steps=2, seconds=5, capture=capture,
                    execute=True, settle_s=0)
            self.assertEqual(report['stop_reason'], expected)
            self.assertEqual(report['actions_sent'], 1)
            self.assertEqual(capture.call_count, 2 if released and not uncertain else 1)
            self.assertEqual(report['tool_errors'], 1)

    def test_local_idle_reuses_this_frame_hud_and_keeps_custom_observers(self):
        for custom in (False, True):
            adapter = self.Adapter(ToolCall('uga_observe', {}, source='lumine2_movement_idle'))
            adapter.protocol = 'lumine2_movement'
            labels = Mock(return_value=[]) if custom else None
            executor = Executor(driver=self._driver(), labels=labels)
            capture = Mock(side_effect=[frame(0), frame(20)])
            with TemporaryDirectory() as tmp, patch('uga.observation.inspect_spatial', return_value={}) as spatial:
                report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                    adapter=adapter, goal='bridge', max_steps=3, seconds=5, capture=capture,
                    execute=True, max_movement_idle_actions=2, settle_s=0)
            self.assertEqual(report['stop_reason'], 'movement_idle_handoff')
            self.assertEqual(capture.call_count, 2)
            if custom:
                self.assertTrue(labels.called)
            else:
                spatial.assert_not_called()

    def test_marker_updates_from_first_batch_alongside_guide_then_disappears(self):
        adapter = self.Adapter(None)
        adapter.protocol = 'lumine2_movement'
        adapter.choose = Mock(return_value=ToolCall('uga_observe', {}, source='lumine2_movement_idle'))
        executor = Executor(driver=self._driver())
        executor.walk_keys = frozenset('WAD')
        executor.path_anchors = [object()]
        marker = {'visible': True, 'kind': 'world', 'direction_only': False, 'screen_bearing': 'front_right'}
        with (TemporaryDirectory() as tmp, patch('uga.agent.inspect_quest_marker', side_effect=[marker, None]),
              patch('uga.agent._inspect_hud', return_value={'ui_mode': 'world_gameplay', 'minimap_present': True}),
              patch('uga.guide_tracker.extract_minimap_features', return_value={}),
              patch('uga.guide_trajectory.match_path_anchor', return_value={'hint': '石桥通往小门', 'video_marker': marker})):
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor, adapter=adapter,
                               goal='walk', max_steps=2, seconds=5, capture=Mock(side_effect=[frame(), frame(20)]),
                               execute=True, settle_s=0, max_movement_idle_actions=2)
        first, second = (c.args[0] for c in adapter.choose.call_args_list)
        self.assertIn('任务徽标偏右', first)
        self.assertIn('石桥通往小门', first)
        self.assertIn('攻略画面也显示任务徽标偏右', first)
        self.assertNotIn('偏右', second)
        self.assertIn('未定位', second)
        readings = [e for e in report['events'] if e['event'] == 'quest_marker']
        self.assertEqual([(e['step'], e['marker']) for e in readings], [(1, marker), (2, None)])
        executor.driver.execute.assert_not_called()

    def test_idle_walker_uses_offscreen_arrow_only_to_look(self):
        adapter = self.Adapter(None)
        adapter.protocol = 'lumine2_movement'
        adapter.choose = Mock(return_value=ToolCall('uga_observe', {}, source='lumine2_movement_idle'))
        executor = Executor(driver=self._driver())
        executor.walk_keys = frozenset('W')
        marker = {'visible': True, 'kind': 'world', 'direction_only': True, 'screen_bearing': 'front_left',
                  'arrow_dx_dy': [-23, -10]}
        with (TemporaryDirectory() as tmp, patch('uga.agent.inspect_quest_marker', return_value=marker),
              patch('uga.agent._inspect_hud', return_value={'ui_mode': 'world_gameplay'})):
            run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor, adapter=adapter,
                      goal='walk', max_steps=2, seconds=5, capture=lambda _: frame(), execute=True,
                      settle_s=0, max_movement_idle_actions=2)
        self.assertIn('任务箭头偏左', adapter.choose.call_args.args[0])
        self.assertIn('原地转镜', adapter.choose.call_args.args[0])
        executor.driver.execute.assert_not_called()

    def test_lumine_idle_waits_for_fresh_frames_and_stops_at_configured_limit(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_observe", {}, source="lumine2_movement_idle"))
        adapter.protocol = "lumine2_movement"
        capture = Mock(side_effect=[frame(0), frame(20), frame(40)])
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=5, seconds=5,
                               capture=capture, execute=True, settle_s=0,
                               max_movement_idle_actions=3)
        self.assertEqual(report["stop_reason"], "movement_idle_handoff")
        self.assertEqual(adapter.calls, 3)
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(report["actions_sent"], 0)
        self.assertFalse(report["objective_verified"])
        pauses = [event for event in report["events"]
                  if event["event"] == "movement_idle_observation"]
        self.assertEqual([event["streak"] for event in pauses], [1, 2])
        self.assertEqual(report["final_frame"]["step"], 3)
        driver.press.assert_not_called()
        driver.execute.assert_not_called()
        driver.release_all.assert_called_once()

    def test_lumine_idle_streak_resets_after_model_action(self):
        idle = ToolCall("uga_observe", {}, source="lumine2_movement_idle")
        action = ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        adapter = self.Adapter(idle)
        adapter.protocol = "lumine2_movement"
        adapter.choose = Mock(side_effect=[idle, action, idle, idle])
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=6, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0,
                               max_movement_idle_actions=2)
        self.assertEqual(adapter.choose.call_count, 4)
        self.assertEqual(report["actions_sent"], 1)
        self.assertEqual(report["stop_reason"], "movement_idle_handoff")
        handoff = next(event for event in report["events"]
                       if event["event"] == "movement_idle_handoff")
        self.assertEqual(handoff["streak"], 2)

    def test_lumine_idle_limit_preserves_immediate_handoff_and_rejects_invalid_values(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_observe", {}, source="lumine2_movement_idle"))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=3, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
            self.assertEqual(adapter.calls, 1)
            self.assertEqual(report["stop_reason"], "movement_idle_handoff")
            for value in (0, 11, True, 1.5):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                              adapter=adapter, goal="move", max_movement_idle_actions=value)

    def test_macro_aliases_normalize_and_f8_is_rejected(self):
        normalized = _normalize_macro_steps([
            {"op": "tap", "key": "4"}, {"op": "tap", "key": "F4"},
            {"op": "tap", "key": "lmb"}, {"action": "key", "key": "e"}])
        self.assertEqual([step["keys"] for step in normalized],
                         [["four"], ["Four"], ["LB"], ["E"]])
        denied = dispatch_tool(Executor(), ToolCall("uga_macro", {
            "steps": [{"op": "tap", "key": "F8"}]}), preview=True)
        self.assertFalse(denied.ok)

    def test_world_gameplay_blocks_menu_keys_unless_goal_allows_menu(self):
        executor = Executor()
        executor.block_world_menu_keys = True
        for key in ("Esc", "Four"):
            result = dispatch_tool(executor, ToolCall("uga_macro", {
                "steps": [{"op": "tap", "keys": [key]}]}), preview=True)
            self.assertFalse(result.ok)
        executor.block_world_menu_keys = False
        result = dispatch_tool(executor, ToolCall("uga_macro", {
            "steps": [{"op": "tap", "keys": ["Esc"]}]}), preview=True)
        self.assertTrue(result.ok)

    def test_hud_controls_world_menu_gate_by_goal_and_mode(self):
        cases = (("move", "world_gameplay", True),
                 ("打开地图", "world_gameplay", False),
                 ("move", "inventory", False))
        for goal, ui_mode, blocked in cases:
            with self.subTest(goal=goal, ui_mode=ui_mode):
                executor = Executor()
                adapter = self.Adapter(ToolCall("uga_macro", {
                    "steps": [{"op": "tap", "key": "Esc"}]}))
                with patch("uga.agent._inspect_hud", return_value={"ui_mode": ui_mode}):
                    with TemporaryDirectory() as tmp:
                        report = run_agent(WindowRef(1234, 0x1234), Path(tmp),
                            executor=executor, adapter=adapter, goal=goal, max_steps=1,
                            seconds=2, capture=lambda _target: frame(), execute=False,
                            settle_s=0)
                self.assertEqual(executor.block_world_menu_keys, blocked)
                self.assertEqual(report["tool_errors"], int(blocked))

    def test_post_action_receipt_is_available_on_next_visual_decision(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        before, after = frame(0), frame(40)

        class VisualAdapter(self.Adapter):
            accepts_visual_context = True

            def __init__(self):
                super().__init__(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
                self.contexts = []

            def choose(self, goal, image, *, history, timeout_s, previous_frame=None,
                       screen_state=None):
                self.contexts.append((history, previous_frame, screen_state))
                self.calls += 1
                return (ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
                        if self.calls == 1 else ToolCall("uga_done", {}))

        captures = iter((before, after))
        adapter = VisualAdapter()
        with TemporaryDirectory() as tmp:
            run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                      adapter=adapter, goal="move", max_steps=2, seconds=5,
                      capture=lambda _target: next(captures), execute=True, settle_s=0)
        self.assertIsNone(adapter.contexts[0][1])
        self.assertEqual(adapter.contexts[1][1], before)
        self.assertIn("post_action", adapter.contexts[1][0][0]["result"])
        self.assertGreaterEqual(adapter.contexts[1][2]["translated_steps"], 0)

    def test_done_is_challenged_once_until_displacement_is_observed(self):
        driver = self._driver()
        executor = Executor(driver=driver)

        class DoneAdapter(self.Adapter):
            def __init__(self):
                super().__init__(ToolCall("uga_done", {"reason": "finished"}))
                self.histories = []

            def choose(self, goal, image, *, history, timeout_s):
                self.calls += 1
                self.histories.append(history)
                return self.call

        adapter = DoneAdapter()
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                              adapter=adapter, goal="move", max_steps=2, seconds=5,
                              capture=lambda _target: frame(), execute=False, settle_s=0,
                              require_displacement_before_done=True)
        self.assertEqual(adapter.calls, 2)
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")
        self.assertEqual(adapter.histories[1][0]["result"]["error"],
                         "done_rejected_once: zero character displacement observed in this session; verify actual movement on screen before claiming done")

    def test_unknown_action_is_rejected_and_bounded_before_input(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_does_not_exist", {}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=5, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "repeated_tool_errors")
        self.assertEqual(adapter.calls, 3)
        self.assertEqual(report["tool_errors"], 3)
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual({e["result"]["error"] for e in report["events"]
                          if e["event"] == "tool_rejected"}, {"unknown_tool"})
        driver.press.assert_not_called()
        driver.release_all.assert_called_once()


class VisualNavigationTests(TestCase):
    class Adapter(AgentLoopTests.Adapter):
        accepts_extended_vision = True

        def __init__(self, decisions):
            self.decisions = iter(decisions)
            self.contexts = []
            self.calls = 0

        def choose(self, goal, image, *, history, timeout_s, previous_frame=None,
                   screen_state=None, zoom_views=None, origin_frame=None, planning_step=False):
            self.contexts.append({"image": image, "history": list(history),
                "previous_frame": previous_frame, "screen_state": screen_state,
                "zoom_views": zoom_views, "origin_frame": origin_frame,
                "planning_step": planning_step})
            self.calls += 1
            return next(self.decisions)

    @staticmethod
    def survey(distance=10, at=None, **extra):
        return ToolCall("uga_survey", {"landmarks": [{"name": "gate", "at": at or [0.5, 0.5],
            "screen_bearing": "center", "est_distance_m": distance, **extra}],
            "chosen_target": "gate"})

    @staticmethod
    def move():
        return ToolCall("uga_lumine2_move", {"objective": "approach gate", "max_batches": 1})

    def run_calls(self, decisions, *, execute=True, two_stage=True, deltas=None, hud=None,
                  spatial=None, delegation_data=None):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.driver = AgentLoopTests._driver()
        self.executor = Executor(driver=self.driver)
        delegate_result = {"actions_sent": 0, "net_walk_batches": 0}
        if delegation_data:
            delegate_result.update(delegation_data)
        self.executor.delegate_lumine2 = Mock(return_value=ToolResult(
            True, "lumine2_move", delegate_result))
        self.adapter = self.Adapter(decisions)
        self.capture = Mock(return_value=frame())
        stationary = {"player_translated": False, "minimap_shift_px": [0.0, 0.0],
                      "visual_delta": "unchanged"}
        with patch("uga.agent._compare", **({"side_effect": deltas} if deltas is not None else
                   {"return_value": stationary})), patch("uga.agent._inspect_hud", return_value=(
                   hud or {"ui_mode": "world_gameplay", "f_prompt_visible": False})), \
             patch("uga.agent._inspect_spatial", return_value=spatial or {
                   "quest_marker": None, "minimap_compass": None, "in_quest_area": False}):
            return run_agent(WindowRef(1234, 0x1234), self.run_dir, executor=self.executor,
                adapter=self.adapter, goal="approach gate", max_steps=len(decisions), seconds=30,
                capture=self.capture, execute=execute, settle_s=0, max_observation_age_s=None,
                two_stage_navigation=two_stage)

    def test_readonly_knowledge_reaches_director_history_without_input(self):
        report = self.run_calls([ToolCall('uga_kb_search', {'query': '黄灯小门',
            'route_hint': 'river-blueprint-stairs', 'limit': 1}), ToolCall('uga_done', {})], two_stage=False)
        result = self.adapter.contexts[1]['history'][-1]['result']
        self.assertEqual(result['hit_ids'], ['follow:inexhaustible-rivers:river-blueprint-stairs'])
        self.assertIn('第一段长梯脚下', result['context'])
        self.assertEqual(report['actions_sent'], 0)
        self.assertFalse(any(e['event'] == 'post_action_observation' for e in report['events']))

    def test_zoom_is_forwarded_without_input_or_post_action_capture(self):
        report = self.run_calls([ToolCall("uga_zoom", {"at": [0.5, 0.5], "label": "gate"}),
                                ToolCall("uga_done", {})], two_stage=False)
        self.assertTrue((self.run_dir / "zoom-001.png").exists())
        self.assertEqual(self.adapter.contexts[1]["zoom_views"][0][0], "gate")
        self.assertEqual(self.adapter.contexts[1]["zoom_views"][0][1].size[0] > 0, True)
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_previewed"], 0)
        self.assertFalse(any(e["event"] == "post_action_observation" for e in report["events"]))

    def test_first_two_zoom_calls_are_free_before_no_progress_limit(self):
        decisions = [ToolCall("uga_zoom", {"at": [0.5, 0.5]}) for _ in range(7)]
        report = self.run_calls(decisions, two_stage=False)
        self.assertEqual(self.adapter.calls, 7)
        self.assertEqual(report["stop_reason"], "no_progress_tool_streak")
        self.assertEqual(report["actions_sent"], 0)
        self.assertTrue(all(len(context["zoom_views"]) <= 2 for context in self.adapter.contexts))
        self.assertTrue(any(context["zoom_views"] for context in self.adapter.contexts[1:]))

    def test_actual_action_resets_zoom_and_survey_noop_streaks(self):
        zoom = ToolCall("uga_zoom", {"at": [0.5, 0.5]})
        walk = ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        with patch("uga.agent.MAX_NOOP_STREAK", 1):
            report = self.run_calls([zoom, zoom, walk, zoom, zoom, ToolCall("uga_done", {})],
                                    two_stage=False)
        self.assertEqual(len(self.adapter.contexts), 6)
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")
        self.assertEqual(report["actions_sent"], 1)

        with patch("uga.agent.MAX_NOOP_STREAK", 1):
            report = self.run_calls([self.survey(), walk, self.survey(), ToolCall("uga_done", {})])
        self.assertEqual(len(self.adapter.contexts), 4)
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")

    def test_direct_delegation_requires_stage_one_and_never_calls_delegate(self):
        report = self.run_calls([self.move() for _ in range(5)])
        self.assertEqual(report["stop_reason"], "no_progress_tool_streak")
        self.assertEqual(report["tool_errors"], 0)
        self.assertEqual(report["actions_sent"], 0)
        self.executor.delegate_lumine2.assert_not_called()
        rejected = [e for e in report["events"] if e["event"] == "delegation_precheck_rejected"]
        self.assertEqual(len(rejected), 5)
        self.assertTrue(all("precheck_stage1_required" in e["reason"] for e in rejected))

    def test_f_prompt_has_priority_over_stage_one_and_close_target_is_rejected(self):
        report = self.run_calls([self.move()] * 5,
            hud={"ui_mode": "world_gameplay", "f_prompt_visible": True})
        self.assertEqual(report["stop_reason"], "no_progress_tool_streak")
        self.assertTrue(all("precheck_at_interactable" in e["reason"]
                            for e in report["events"] if e["event"] == "delegation_precheck_rejected"))
        report = self.run_calls([self.survey(2.0), self.move()])
        rejected = [e for e in report["events"] if e["event"] == "delegation_precheck_rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("precheck_too_close", rejected[0]["reason"])
        self.executor.delegate_lumine2.assert_not_called()

    def test_survey_auto_zoom_confirms_target_for_stage_two(self):
        report = self.run_calls([self.survey(15.0), self.move(), ToolCall("uga_done", {})])
        self.assertTrue((self.run_dir / "zoom-auto-001.png").exists())
        self.assertTrue(self.adapter.contexts[1]["screen_state"]["active_survey"]["zoom_confirmed"])
        self.assertTrue(self.adapter.contexts[1]["zoom_views"])
        self.assertTrue(self.adapter.contexts[1]["planning_step"] is False)
        self.executor.delegate_lumine2.assert_called_once()
        self.assertIsNone(self.adapter.contexts[2]["screen_state"].get("active_survey"))
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")

    def test_zero_displacement_delegation_requires_recovery_before_retry(self):
        still = {"player_translated": False, "minimap_shift_px": [0.0, 0.0],
                 "visual_delta": "unchanged"}
        report = self.run_calls([self.survey(10.0), self.move(), self.move()], deltas=[still])
        rejected = [e for e in report["events"] if e["event"] == "delegation_precheck_rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("precheck_stalled_retry", rejected[0]["reason"])
        self.assertNotIn("uga_walk", rejected[0]["reason"])
        self.assertEqual(self.executor.delegate_lumine2.call_count, 1)
        self.assertEqual(report["tool_errors"], 0)

    def test_multiple_walk_batches_without_translation_do_not_count_or_unlock_retry(self):
        still = {"player_translated": False, "minimap_shift_px": [0.0, 0.0],
                 "visual_delta": "changed"}
        report = self.run_calls(
            [self.survey(10.0), self.move(), self.survey(10.0), self.move()],
            deltas=[still], delegation_data={"actions_sent": 3, "net_walk_batches": 3})
        rejected = [e for e in report["events"] if e["event"] == "delegation_precheck_rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("precheck_stalled_retry", rejected[0]["reason"])
        self.assertNotIn("uga_walk", rejected[0]["reason"])
        self.assertEqual(self.executor.delegate_lumine2.call_count, 1)
        self.assertEqual(self.adapter.contexts[2]["screen_state"]["translated_steps"], 0)

    def test_only_player_translation_evidence_increments_delegated_steps(self):
        translated = {"player_translated": True, "minimap_shift_px": [3.0, 4.0],
                      "visual_delta": "changed"}
        self.run_calls([self.survey(10.0), self.move(), self.survey(10.0)],
                       deltas=[translated],
                       delegation_data={"actions_sent": 2, "net_walk_batches": 2})
        self.assertEqual(self.adapter.contexts[2]["screen_state"]["translated_steps"], 1)
        self.assertEqual(self.adapter.contexts[2]["screen_state"]["spatial_memory"]["pos_px"],
                         [-3.0, -4.0])

    def test_changed_frame_without_player_translation_does_not_count_as_walk(self):
        changed_without_translation = {"player_translated": False,
                                       "minimap_shift_px": [0.0, 0.0],
                                       "visual_delta": "changed"}
        walk = ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        self.run_calls([walk, walk], two_stage=False,
                       deltas=[changed_without_translation, changed_without_translation],
                       hud={"ui_mode": "unknown", "f_prompt_visible": False})
        self.assertEqual(self.adapter.contexts[1]["screen_state"]["translated_steps"], 0)

    def test_child_visual_translation_counts_once_without_parent_net_displacement(self):
        for parent_translated in (False, True):
            with self.subTest(parent_translated=parent_translated):
                delta = {"player_translated": parent_translated, "visual_delta": "changed",
                         "minimap_shift_px": [3.0, 4.0] if parent_translated else [0.0, 0.0]}
                report = self.run_calls(
                    [self.survey(), self.move(), self.survey(), self.move()],
                    deltas=[delta, delta], delegation_data={
                        "actions_sent": 3, "net_walk_batches": 3, "player_translated": True})
                state = self.adapter.contexts[2]["screen_state"]
                self.assertEqual(state["translated_steps"], 1)
                self.assertEqual(state["spatial_memory"]["pos_px"],
                                 [-3.0, -4.0] if parent_translated else [0.0, 0.0])
                self.assertEqual(self.executor.delegate_lumine2.call_count, 2)
                self.assertFalse(any(event["event"] == "delegation_precheck_rejected"
                                     for event in report["events"]))

    def test_camera_only_and_preview_actions_do_not_count_as_translation(self):
        camera_delta = {"player_translated": False, "minimap_shift_px": [0.0, 0.0],
                        "visual_delta": "changed", "camera_whip": True}
        cases = (
            ("delegated_camera", self.move(), True),
            ("direct_camera", ToolCall("uga_look", {"dx": 120}), True),
            ("preview_delegation", self.move(), False),
            ("preview_walk", ToolCall("uga_walk", {"keys": ["W"], "ms": 60}), False),
        )
        for label, action, execute in cases:
            with self.subTest(label=label):
                report = self.run_calls(
                    [action, ToolCall("uga_done", {})], execute=execute, two_stage=False,
                    deltas=[camera_delta], delegation_data={
                        "actions_sent": 2, "net_walk_batches": 0, "player_translated": False})
                self.assertEqual(self.adapter.contexts[1]["screen_state"]["translated_steps"], 0)
                if not execute:
                    self.assertEqual(report["actions_sent"], 0)
                    self.executor.delegate_lumine2.assert_not_called()
                    self.driver.execute.assert_not_called()
                    self.driver.press.assert_not_called()

    def test_spatial_memory_tracks_measured_minimap_translation_and_origin(self):
        shifts = [{"player_translated": True, "minimap_shift_px": [3.0, 4.0],
                   "visual_delta": "changed"},
                  {"player_translated": True, "minimap_shift_px": [-6.0, 8.0],
                   "visual_delta": "changed"}]
        walk = ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        report = self.run_calls([walk, walk, ToolCall("uga_done", {})], two_stage=False,
                                deltas=shifts)
        second = self.adapter.contexts[1]["screen_state"]["spatial_memory"]
        third = self.adapter.contexts[2]["screen_state"]["spatial_memory"]
        self.assertEqual(second["pos_px"], [-3.0, -4.0])
        self.assertEqual(second["distance_from_start_px"], 5.0)
        self.assertEqual(second["total_path_px"], 5.0)
        self.assertIsNotNone(self.adapter.contexts[1]["origin_frame"])
        self.assertEqual(third["pos_px"], [3.0, -12.0])
        self.assertEqual(third["distance_from_start_px"], 12.37)
        self.assertEqual(third["total_path_px"], 15.0)
        self.assertEqual(len(third["breadcrumbs"]), 2)
        self.assertIn("delta [-3.0,-4.0]", third["breadcrumbs"][0])
        self.assertIn("delta [+6.0,-8.0]", third["breadcrumbs"][1])
        self.assertEqual(report["actions_sent"], 2)


if __name__ == "__main__":
    import unittest
    unittest.main()
