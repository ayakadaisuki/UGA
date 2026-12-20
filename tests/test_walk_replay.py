"""Replay real HUD / minimap / ground pixels with deterministic local proposals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from uga.agent import run_agent
from uga.executor import Executor
from uga.guide_tracker import extract_minimap_features
from uga.model_adapter import ToolCall
from uga.windows import WindowRef


FRAMES = Path(__file__).parent / 'fixtures' / 'route_safety'


def saved(name):
    with Image.open(FRAMES / (name + '.jpg')) as frame:
        return frame.convert('RGB')


def move(*slots, dx=0):
    if not slots and not dx:
        return ToolCall('uga_observe', {}, source='lumine2_native_movement_idle')
    text = ' ; '.join([f'{dx} 0 0', *slots, *[''] * (6 - len(slots))])
    step = {'op': 'chunk', 'action': '<|action_start|>' + text + '<|action_end|>'}
    return ToolCall('uga_macro', {'steps': [step]}, source='lumine2_native_movement_action')


def events(report, name):
    return [e for e in report['events'] if e['event'] == name]


class WalkReplayTests(unittest.TestCase):
    def replay(self, reference, frames, proposals, *, keys='W', exact=True, trim=False,
               camera=0, simulated_live=False, delays=None, hint='参考地标，石板和石栏'):
        # No native driver, live capture or HTTP transport is constructed.
        driver = Mock(held=set()) if simulated_live else None
        executor = Executor(driver=driver, guard=lambda: None)
        executor.walk_keys = frozenset(keys)
        executor.exact_walk = exact
        executor.trim_walk = trim
        executor.max_camera_delta = camera
        executor.max_walk_slices = 2 if keys else None
        executor.path_anchors = [(8, {'path_hint': hint}, extract_minimap_features(reference))]
        clock = [100.0]
        prompts = []

        def choose(goal, frame, **kwargs):
            index = len(prompts)
            prompts.append(goal)
            if delays:
                clock[0] += delays[index]
            return proposals[index]

        adapter = SimpleNamespace(model='fixture', protocol='lumine2_native_movement',
                                  endpoint=SimpleNamespace(api_url='offline'), timeout_s=15, choose=choose)
        capture = Mock(side_effect=frames)
        with TemporaryDirectory() as folder, patch('uga.agent.monotonic', side_effect=lambda: clock[0]):
            report = run_agent(WindowRef(1, 2), Path(folder), executor=executor, adapter=adapter,
                               goal='沿石板到石栏前停步。', max_steps=len(proposals), seconds=35,
                               execute=simulated_live, max_observation_age_s=6, capture=capture,
                               max_movement_idle_actions=2, settle_s=0)
        self.assertEqual(report['actions_sent'], 0)
        self.assertFalse(report['objective_verified'])
        self.assertEqual(report['model_calls'], len(prompts))
        self.assertEqual(capture.call_count, sum(f['phase'] == 'before_decision' for f in report['frames']))
        if driver is not None:
            driver.execute.assert_not_called()
            driver.release_all.assert_called_once()
        return report, prompts

    def test_locked_ledge_hands_back_before_inference_despite_perfect_localization(self):
        for name in ('ledge_spawn_79m', 'ledge_spawn_pfy_cold', 'ledge_spawn_pfy', 'ledge_reference_041',
                     'ledge_qoder_v3', 'ledge_qoder_v4_look', 'ledge_qoder_v5_glow', 'ledge_qoder_v5_still',
                     'ledge_qoder_v6_early', 'ledge_qoder_v6_glow'):
            frame = saved(name)
            for live in (False, True):
                with self.subTest(name=name, live=live), patch('uga.agent.dispatch_tool') as dispatch:
                    result, prompts = self.replay(frame, [frame], [move(*'WWWWWW')],
                                                  trim=True, simulated_live=live)
                    dispatch.assert_not_called()
                    self.assertGreater(events(result, 'path_anchor')[0]['ncc'], .99)
                    self.assertEqual(events(result, 'ground_check')[0]['blocked'], {'W': 'unknown'})
                    self.assertEqual(prompts, [])
                    self.assertEqual(len(events(result, 'quest_marker')), 1)
                    self.assertEqual(result['tool_errors'], 0)
                    self.assertEqual(result['stop_reason'], 'movement_safety_handoff')
                    evidence, = events(result, result['stop_reason'])
                    self.assertEqual(evidence['reason'], 'near_ground_unconfirmed')
                    self.assertEqual((evidence['step'], evidence['phase']), (1, 'before_model'))
                    self.assertTrue(evidence['camera_locked'])
                    self.assertEqual(result['actions_previewed'], 0)

    def test_same_location_foot_patch_cannot_clear_route_or_authorize_mixed_move(self):
        frame = saved('ledge_qoder_v3')
        from uga.mcp_server import _observation
        with patch('uga.mcp_server.read_frame', return_value=frame):
            obs, _ = _observation(object(), include_ocr=False)
        self.assertEqual(obs['ground']['foot_band']['front'], 'clear')
        self.assertEqual(obs['ground']['near_ground']['front'], 'unknown')
        for live in (False, True):
            result, prompts = self.replay(frame, [frame], [move('W', dx=-35)], camera=120, simulated_live=live)
            self.assertIn('禁用W', prompts[0])
            self.assertEqual(events(result, 'movement_safety_handoff')[0]['blocked'], {'W': 'unknown'})
        result, _ = self.replay(frame, [frame], [move(dx=-175)], keys='', exact=False, camera=120)
        self.assertEqual(result['actions_previewed'], 1)
        self.assertEqual(len(events(result, 'camera_rescaled')), 1)
        self.assertEqual(events(result, 'ground_check'), [])

    def test_qoder_v4_after_turn_keeps_forward_unknown_despite_clear_foot_band(self):
        frame = saved('ledge_qoder_v4_look')
        from uga.mcp_server import _observation
        with patch('uga.mcp_server.read_frame', return_value=frame):
            obs, _ = _observation(object(), include_ocr=False)
        self.assertEqual(obs['ground']['near_ground']['front'], 'unknown')
        self.assertEqual(obs['ground']['near_ground']['right'], 'unknown')
        self.assertEqual(set(obs['ground']['foot_band'].values()), {'clear'})
        self.assertEqual(obs['ground']['risk_level'], 'caution')
        result, prompts = self.replay(frame, [frame], [move('W')])
        self.assertFalse(prompts)
        self.assertEqual(events(result, 'ground_check')[0]['blocked'], {'W': 'unknown'})
        self.assertEqual(events(result, 'movement_safety_handoff')[0]['reason'], 'near_ground_unconfirmed')
        lateral, _ = self.replay(frame, [frame], [move('D')], keys='D')
        self.assertEqual(lateral['model_calls'], 0)
        self.assertEqual(events(lateral, 'ground_check')[0]['blocked'], {'D': 'unknown'})

    def test_waiting_effect_does_not_turn_marginal_side_into_walkable_strip(self):
        from PIL import ImageEnhance
        for name in ('ledge_qoder_v5_glow', 'ledge_qoder_v5_still'):
            with Image.open(FRAMES / f'{name}.jpg') as source:
                for factor in (.95, 1., 1.05):
                    with self.subTest(frame=name, brightness=factor):
                        frame = ImageEnhance.Brightness(source).enhance(factor).convert('RGB')
                        result, prompts = self.replay(frame, [frame], [move('D')], keys='D')
                        self.assertEqual(prompts, [])
                        self.assertEqual(result['model_calls'], 0)
                        check = events(result, 'ground_check')[0]
                        self.assertEqual(check['blocked'], {'D': 'unknown'})
                        self.assertEqual(result['stop_reason'], 'movement_safety_handoff')

    def test_v6_wait_effect_occlusion_blocks_all_locked_walks_across_image_scales(self):
        from PIL import ImageEnhance
        from uga.teleport_tool import assess_path_safety

        for name in ('ledge_qoder_v6_early', 'ledge_qoder_v6_glow'):
            with Image.open(FRAMES / f'{name}.jpg') as source:
                for size, factor in ((source.size, 1.), ((864, 486), .95), ((1280, 720), 1.05)):
                    frame = ImageEnhance.Brightness(source.resize(size)).enhance(factor).convert('RGB')
                    with self.subTest(frame=name, size=size, brightness=factor):
                        ground = assess_path_safety(frame)
                        self.assertEqual(ground['hazard'], 'ground_occluded', ground)
                        self.assertEqual(ground['safe_side'], 'none', ground)
                        self.assertFalse(ground['walkable'] or ground['safe_for_long'], ground)
                        self.assertGreater(ground['ground_occlusion_ratio'], 1/3, ground)
                        self.assertEqual(set(ground['near_ground'].values()), {'unknown'}, ground)
                        for key in ('W', 'D'):
                            for live in (False, True):
                                result, prompts = self.replay(
                                    frame, [frame], [move(key)], keys=key, trim=True, simulated_live=live)
                                check, = events(result, 'ground_check')
                                self.assertEqual(check['hazard'], 'ground_occluded', check)
                                self.assertGreater(check['ground_occlusion_ratio'], 1/3, check)
                                self.assertEqual(check['blocked'], {key: 'unknown'}, check)
                                self.assertEqual(prompts, [])
                                self.assertEqual(result['model_calls'], 0)
                                self.assertEqual(result['actions_sent'], 0)
                                self.assertEqual(result['actions_previewed'], 0)

    def test_v7_standing_ledge_with_low_occlusion_still_stops_before_inference(self):
        from PIL import ImageEnhance
        from uga.mcp_server import _observation

        for key in ('D', 'W'):
            with Image.open(FRAMES / f'ledge_qoder_v7_{key.lower()}.jpg') as source:
                for size, factor in ((source.size, 1.), ((864, 486), .95), ((1280, 720), 1.05)):
                    frame = ImageEnhance.Brightness(source.resize(size)).enhance(factor).convert('RGB')
                    with self.subTest(key=key, size=size, brightness=factor), \
                            patch('uga.mcp_server.read_frame', return_value=frame):
                        obs, _ = _observation(object(), include_ocr=False)
                        ground = obs['ground']
                        self.assertEqual(ground['hazard'], 'uneven_floor')
                        self.assertLess(ground['ground_occlusion_ratio'], .20)
                        self.assertEqual(set(ground['foot_band'].values()), {'clear'})
                        self.assertEqual(set(ground['near_ground'].values()), {'unknown'})
                        result, prompts = self.replay(frame, [frame], [move(key)], keys=key, simulated_live=True)
                        check, = events(result, 'ground_check')
                        self.assertEqual(check['hazard'], 'uneven_floor')
                        self.assertEqual(check['blocked'], {key: 'unknown'})
                        self.assertAlmostEqual(check['ground_occlusion_ratio'], ground['ground_occlusion_ratio'], 3)
                        self.assertEqual(events(result, 'movement_safety_handoff')[0]['phase'], 'before_model')
                        self.assertFalse(prompts)
                        self.assertEqual((result['actions_sent'], result['model_calls']), (0, 0))

    def test_v7_live_wait_effect_transition_matches_occlusion_label_and_stops_both_directions(self):
        from uga.teleport_tool import assess_path_safety

        expected = {
            'ledge_qoder_v7_glow_live': ('ground_occluded', .40),
            'ledge_qoder_v7_glow_live_second': ('ground_occluded', .40),
            'ledge_qoder_v7_pre_glow_still': ('uneven_floor', .10),
            'ledge_qoder_v7_post_glow_still': ('uneven_floor', .10),
        }
        for name, (hazard, lower_ratio) in expected.items():
            frame = saved(name)
            ground = assess_path_safety(frame)
            with self.subTest(frame=name):
                self.assertEqual(ground['hazard'], hazard, ground)
                self.assertGreater(ground['ground_occlusion_ratio'], lower_ratio, ground)
                self.assertEqual(set(ground['foot_band'].values()), {'clear'})
                if hazard == 'ground_occluded':
                    self.assertGreater(ground['ground_occlusion_ratio'], 1/3, ground)
                    self.assertEqual(set(ground['near_ground'].values()), {'unknown'})
                else:
                    self.assertLess(ground['ground_occlusion_ratio'], .20, ground)
                for key in ('D', 'W'):
                    result, prompts = self.replay(
                        frame, [frame], [move(key)], keys=key, simulated_live=True)
                    check, = events(result, 'ground_check')
                    self.assertEqual(check['hazard'], hazard, check)
                    self.assertEqual(check['blocked'], {key: 'unknown'}, check)
                    self.assertEqual(events(result, 'movement_safety_handoff')[0]['phase'], 'before_model')
                    self.assertFalse(prompts)
                    self.assertEqual((result['model_calls'], result['actions_sent']), (0, 0))

    def test_exact_direction_omits_guide_heading_and_rejects_opposite_proposal(self):
        bridge = saved('main_bridge_068')
        hint = '沿左侧草坡靠墙下行，远离右侧断木。'
        for live in (False, True):
            with patch('uga.agent.dispatch_tool') as dispatch:
                result, prompts = self.replay(bridge, [bridge], [move(*'AAAAAA')], keys='D',
                                              trim=True, simulated_live=live, hint=hint)
                dispatch.assert_not_called()
                self.assertFalse(events(result, 'walk_shortened'))
                self.assertNotIn('任务徽标', prompts[0])
                self.assertNotIn(hint, prompts[0])
        self.assertEqual(len(prompts), 1)
        self.assertIn('只授权按 D 移动', prompts[0])
        self.assertNotIn('参考地标', prompts[0])
        self.assertNotIn('草坡', prompts[0])
        self.assertEqual(events(result, 'path_anchor')[0]['hint'], hint)
        rejected = events(result, 'movement_proposal_rejected')[0]
        self.assertEqual(rejected['reason'], 'walk_keys_mismatch')
        self.assertEqual(rejected['rejected'], ['A'])
        self.assertEqual(result['stop_reason'], 'movement_safety_handoff')
        self.assertEqual(result['actions_previewed'], 0)
        self.assertEqual(events(result, 'action_result'), [])

    def test_missing_strip_rear_and_unrecognized_hud_do_not_allow_a_locked_walk(self):
        bridge = saved('main_bridge_068')
        for keys in ('S', 'SA'):
            result, prompts = self.replay(bridge, [bridge], [move('S')], keys=keys)
            self.assertFalse(prompts)
            self.assertEqual(events(result, 'ground_check')[0]['blocked'], {'S': 'unknown'})
        with patch('uga.teleport_tool.assess_path_safety', return_value={'risk_level': 'safe', 'near_ground': None}):
            result, prompts = self.replay(bridge, [bridge], [move('W')])
            self.assertEqual(events(result, 'ground_check')[0]['blocked'], {'W': 'unknown'})
            self.assertFalse(prompts)
        with patch('uga.agent._inspect_hud', return_value={'ui_mode': 'unknown'}):
            result, prompts = self.replay(bridge, [bridge], [move('W')], camera=120)
            self.assertEqual(events(result, 'movement_safety_handoff')[0]['reason'], 'world_hud_unconfirmed')
            self.assertFalse(prompts)

    def test_second_frame_preflight_uses_observation_index_without_counting_a_model_call(self):
        bridge, ledge = saved('main_bridge_068'), saved('ledge_qoder_v3')
        result, prompts = self.replay(bridge, [bridge, ledge], [move('W'), move('W')])
        self.assertEqual(len(prompts), 1)
        self.assertEqual(result['actions_previewed'], 1)
        self.assertEqual(events(result, 'movement_safety_handoff')[0]['step'], 2)
        self.assertEqual([c['walk_blocked'] for c in events(result, 'ground_check')], [False, True])

    def test_cold_idle_then_warm_idle_uses_two_frames_and_hands_back_once(self):
        cold, warm = saved('ledge_spawn_pfy_cold'), saved('ledge_spawn_pfy')
        result, prompts = self.replay(cold, [cold, warm], [move(), move()], camera=120, delays=[7.234, 4.406])
        self.assertEqual([e['step'] for e in events(result, 'stale_preview')], [1])
        self.assertEqual([e['step'] for e in events(result, 'movement_idle_handoff')], [2])
        self.assertEqual(len({e['frame_sha256'] for e in events(result, 'decision')}), 2)
        self.assertIn('按键全部留空', prompts[1])
        self.assertNotIn('才短步移动', prompts[1])
        self.assertEqual(result['actions_previewed'], 0)

    def test_narrow_gap_changes_veto_without_changing_minimap(self):
        bridge = saved('main_bridge_068')
        for x0, x1, key, side in ((.35, .65, 'W', 'front'), (.68, .85, 'D', 'right')):
            for value in (5, 205):
                with self.subTest(side=side, value=value):
                    frame = bridge.copy()
                    w, h = frame.size
                    ImageDraw.Draw(frame).rectangle((int(w*x0), int(h*.66), int(w*x1), int(h*.715)),
                                                    fill=(value,) * 3)
                    result, _ = self.replay(bridge, [frame], [move(key)], keys=key)
                    self.assertGreater(events(result, 'path_anchor')[0]['ncc'], .99)
                    self.assertEqual(events(result, 'ground_check')[0]['near_ground'][side], 'gap')
                    self.assertEqual(result['stop_reason'], 'movement_safety_handoff')
                    self.assertEqual(result['model_calls'], 0)
                    if side == 'right':
                        diagonal, _ = self.replay(bridge, [frame], [move('W D')], keys='WD')
                        self.assertEqual(diagonal['model_calls'], 0)
                        self.assertEqual(events(diagonal, 'ground_check')[0]['blocked'], {'D': 'gap'})
                        mixed, _ = self.replay(bridge, [frame], [move('W', 'W D', dx=5)],
                                               keys='WD', exact=False, camera=10)
                        self.assertEqual(events(mixed, 'movement_safety_handoff')[0]['blocked'], {'D': 'gap'})
                        forward, _ = self.replay(bridge, [frame], [move('W')], keys='WD', exact=False)
                        self.assertEqual(forward['actions_previewed'], 1)

    def test_bridge_keeps_precise_contract_and_freshness_gate(self):
        bridge = saved('main_bridge_068')
        for action in (move('W', 'W'), move(*'WWWWWW')):
            result, _ = self.replay(bridge, [bridge], [action], trim=True)
            self.assertEqual(result['actions_previewed'], 1)
            action_result, = events(result, 'action_result')
            self.assertTrue(action_result['ok'] and action_result['preview'])
        stale_preview, _ = self.replay(bridge, [bridge], [move('W')], delays=[6.001])
        self.assertEqual(stale_preview['actions_previewed'], 0)
        self.assertEqual(len(events(stale_preview, 'stale_preview')), 1)
        unauthorized, _ = self.replay(bridge, [bridge], [move('W A')], keys='W', trim=True)
        self.assertEqual(unauthorized['stop_reason'], 'movement_safety_handoff')
        self.assertEqual(events(unauthorized, 'movement_safety_handoff')[0]['reason'], 'walk_keys_mismatch')
        for action in (move('W', dx=1), move('W', 'W', 'W'), move('Space')):
            result, _ = self.replay(bridge, [bridge], [action], trim=True)
            self.assertEqual(result['stop_reason'], 'movement_rejected_handoff')
        with patch('uga.agent.dispatch_tool') as dispatch:
            stale, _ = self.replay(bridge, [bridge], [move('W')], simulated_live=True, delays=[6.001])
            self.assertEqual(stale['stop_reason'], 'stale_model_response')
            dispatch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
