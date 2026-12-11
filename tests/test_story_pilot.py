import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from PIL import Image
from uga.quest_vision import Scene
from uga.story_pilot import pilot, route_bearing, transition


class PilotTests(TestCase):
    def test_absent_port_route_and_no_compass(self):
        with patch.dict(sys.modules, {'uga.port_route': None}):
            self.assertIsNone(route_bearing(None, {'error_deg': 30}))
            self.assertIsNone(route_bearing(None, None))

    def test_optional_port_module_internal_errors_not_silenced(self):
        plugin = Mock()
        plugin.read_port_route.side_effect = RuntimeError('broken route')
        with patch.dict(sys.modules, {'uga.port_route': plugin}), self.assertRaisesRegex(RuntimeError, 'broken'):
            route_bearing(None, {'error_deg': 10})

    def test_dialogue_growth_is_not_an_observed_transition(self):
        self.assertFalse(transition(Scene('dialogue','凯亚|今天'),Scene('dialogue','凯亚|今天晴天'),'advance'))
        self.assertTrue(transition(Scene('world'), Scene('dialogue'), 'npc'))
        self.assertFalse(transition(Scene('world'), Scene('menu'), 'npc'))

    def test_preview_steers_without_constructing_input_driver(self):
        frame = Image.linear_gradient('L').resize((1152, 622)).convert('RGB')
        with TemporaryDirectory() as d, patch('uga.story_pilot.NativeInput', side_effect=AssertionError), patch.dict(sys.modules, {'uga.port_route': None}):
            r = pilot(None, Path(d), capture=lambda t: frame, observe=lambda im: Scene('world','与凯亚对话',distance=184),
                      compass=lambda im: {'heading_deg':74,'error_deg':116})
        self.assertEqual((r['inputs'],r['steps'][0]['command']['kind'],r['stop_reason']), (0,'turn','preview'))
        self.assertIsNone(r['steps'][0]['local_path'])

    def run_one(self, scene, ground=None):
        frame = Image.linear_gradient('L').resize((1152, 622)).convert('RGB')
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        driver.execute.return_value = {'held_ms': 990, 'carried': []}
        with TemporaryDirectory() as d:
            result = pilot(None, Path(d), execute=True, steps=1, driver=driver,
                           capture=lambda t: frame, observe=lambda im: scene,
                           compass=lambda im: {'heading_deg': 74, 'error_deg': 0},
                           pathfinder=lambda im,c: None, terrain=lambda im: ground,
                           pause=lambda _: None)
        return result, driver

    def test_low_stamina_does_not_block_normal_ground_walking(self):
        ground = {'mode': 'ground', 'safe_directions': ('forward',), 'stamina': .2}
        result, driver = self.run_one(Scene('world', '与凯亚对话', distance=124), ground)
        self.assertEqual(result['inputs'], 1)
        self.assertEqual(result['steps'][0]['input_style'], 'hold')
        plan = driver.execute.call_args.args[0]
        self.assertEqual(plan.segments[0].down, ('W',))
        self.assertTrue(all(s.held == ('W',) for s in plan.segments))
        self.assertTrue(all(not s.up and not s.down for s in plan.segments[1:]))
        self.assertEqual(driver.execute.call_args.kwargs['slot_ms'], 165)
        self.assertIs(driver.execute.call_args.kwargs['carry'], False)
        driver.release_all.assert_called_once()

    def test_visible_side_detour_is_a_bounded_continuous_hold(self):
        for side, key in (('left', 'A'), ('right', 'D')):
            ground = {'mode': 'ground', 'safe_directions': (side,), 'stamina': None}
            result, driver = self.run_one(Scene('world', '与凯亚对话', distance=124), ground)
            self.assertEqual(result['steps'][0]['command']['kind'], 'strafe')
            self.assertEqual(result['steps'][0]['input_style'], 'hold')
            plan = driver.execute.call_args.args[0]
            self.assertEqual(plan.segments[0].down, (key,))
            self.assertTrue(all(s.held == (key,) for s in plan.segments))
            self.assertTrue(all(not s.up and not s.down for s in plan.segments[1:]))
            self.assertEqual(driver.execute.call_args.kwargs['slot_ms'], 100)

    def test_unknown_and_airborne_frames_do_not_authorize_ground_walk(self):
        for mode in ('unknown', 'falling', 'swimming'):
            result, driver = self.run_one(Scene('world', '与凯亚对话', distance=124),
                {'mode': mode, 'safe_directions': ('forward',), 'stamina': None})
            self.assertEqual(result['inputs'], 0)
            driver.execute.assert_not_called()

    def guided(self, scenes, steps=8):
        frame = Image.linear_gradient('L').resize((864, 486)).convert('RGB')
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        driver.execute.return_value = {'held_ms': 200, 'carried': []}
        seen = iter(scenes)
        last = scenes[-1]
        hint = {'id':'kaeya-port-opening', 'hint_en':'Follow the visible continuous trail.'}
        with TemporaryDirectory() as d, patch('uga.story_pilot.port_guide', return_value=hint):
            r = pilot(None, Path(d), execute=True, driver=driver, navigation='guide', steps=steps,
                      capture=lambda _:frame, observe=lambda _:next(seen, last), pause=lambda _:None)
            files = {p.name for p in Path(d).iterdir()}
        return r, driver, files

    def test_guide_stops_at_confirmed_dialogue_without_advancing_or_clicking(self):
        prompt = Scene('world','与凯亚对话',distance=2,npc='凯亚')
        line = Scene('options_unreadable','派蒙|那是凯亚吗')
        r, driver, files = self.guided([prompt, prompt, Scene('unknown'), line])
        self.assertEqual(r['decision_authority'], 'local_visual_model_with_guide')
        self.assertEqual((r['reached_npc'],r['verified_npc_dialogue'],r['inputs']), (True,True,1))
        self.assertEqual(r['stop_reason'],'npc_dialogue_verified')
        self.assertEqual(r['transitions'][0]['after_input'],'npc')
        self.assertIn(r['arrival_evidence']['prompt_frame'],files)
        self.assertIn(r['arrival_evidence']['dialogue_frame'],files)
        driver.execute.assert_called_once()
        self.assertEqual(driver.execute.call_args.args[0].segments[0].down,('F',))
        driver.click_at.assert_not_called()
        driver.release_all.assert_called_once()

    def automatic_after_step(self, line):
        from uga.steering import Command
        task = Scene('world', '与凯亚对话', distance=7)
        frame = Image.linear_gradient('L').resize((864, 486)).convert('RGB')
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        driver.execute.return_value = {'held_ms': 450}
        nav = Mock(last_decision={'action_id': 'forward_short'}, evidence_image=b'model-frame')
        nav.plan.return_value = Command('walk', 450, 'guided_forward_short')
        scenes = iter((task, task, Scene('unknown'), Scene('unknown'), line))
        with TemporaryDirectory() as d:
            r = pilot(None, Path(d), execute=True, driver=driver, navigation='guide',
                      navigator=nav, steps=2, compass=lambda _: None,
                      capture=lambda _: frame, observe=lambda _: next(scenes), pause=lambda _: None)
            files = {p.name for p in Path(d).iterdir()}
        keys = [c.args[0].segments[0].down for c in driver.execute.call_args_list]
        self.assertEqual(keys, [('V',), ('W',)])
        self.assertFalse(r['reached_npc'])  # no F prompt was used
        self.assertEqual(r['model_selected_movement_inputs'], 1)
        ev = r['arrival_evidence']
        self.assertEqual((ev['trigger'], ev['movement_step']), ('after_model_movement', 1))
        self.assertIsNone(ev['prompt_frame'])
        self.assertIn(ev['pre_move_frame'], files)
        self.assertIn(ev['dialogue_frame'], files)
        return r

    def test_guide_accepts_kaeya_dialogue_triggered_by_model_movement_without_f(self):
        for text in ('凯亚|你们也在这里', '派蒙|那边不是凯亚吗'):
            with self.subTest(text=text):
                r = self.automatic_after_step(Scene('options_unreadable', text))
                self.assertTrue(r['verified_npc_dialogue'])
                self.assertEqual(r['stop_reason'], 'npc_dialogue_verified')
                self.assertEqual(r['transitions'][0]['after_input'], 'walk')

    def test_guide_stops_without_counting_unrelated_dialogue_after_movement(self):
        r = self.automatic_after_step(Scene('dialogue', '伊娜姆|需要帮忙吗'))
        self.assertFalse(r['verified_npc_dialogue'])
        self.assertEqual(r['stop_reason'], 'auto_dialogue_needs_review')

    def test_guide_rejects_a_prompt_that_disappeared(self):
        prompt = Scene('world','与凯亚对话',distance=2,npc='凯亚')
        r, driver, _ = self.guided([prompt, Scene('world','与凯亚对话',distance=2)], steps=1)
        self.assertFalse(r['reached_npc'])
        self.assertFalse(r['verified_npc_dialogue'])
        self.assertEqual(r['inputs'],0)
        driver.execute.assert_not_called()

    def test_guide_does_not_count_prompt_as_dialogue_or_press_twice(self):
        prompt = Scene('world','与凯亚对话',distance=1,npc='凯亚')
        r, driver, _ = self.guided([prompt])
        self.assertTrue(r['reached_npc'])
        self.assertFalse(r['verified_npc_dialogue'])
        self.assertEqual(r['stop_reason'],'transition_unverified')
        driver.execute.assert_called_once()

    def test_guide_rejects_other_checkpoint_and_already_open_dialogue(self):
        for scene in (Scene('world','跟随凯亚',distance=1), Scene('dialogue','凯亚|你好旅行者')):
            with self.subTest(scene=scene):
                r, driver, _ = self.guided([scene])
                self.assertEqual((r['inputs'],r['verified_npc_dialogue']),(0,False))
                self.assertEqual(r['stop_reason'],'guide_requires_port_talk_task')
                driver.execute.assert_not_called()

    def test_guide_refreshes_only_verified_world_and_separates_navigation_input(self):
        from uga.steering import Command
        frame = Image.linear_gradient('L').resize((864, 486)).convert('RGB')
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        driver.execute.return_value = {'keys':['V'],'carried':[]}
        nav = Mock(last_decision={'action_id':'wait'})
        nav.plan.return_value = Command('wait',why='mock_model_wait')
        task = Scene('world','与凯亚对话',distance=20)
        for external, verified in ((False, True), (True, False)):
            with self.subTest(external=external), TemporaryDirectory() as d:
                driver.execute.reset_mock()
                native = Image.new('RGB',frame.size)
                result = pilot(None, Path(d), execute=True, navigation='guide', steps=1,
                               capture_dir=Path(d) if external else None, capture=lambda _:frame,
                               verify_capture=lambda _:native if external else frame,
                               compass=lambda _:None, navigator=nav, driver=driver, pause=lambda _:None,
                               observe=lambda f:Scene('unknown') if f.getpixel((0,200))==(0,0,0) else task)
                self.assertEqual((result['inputs'],result['guide_refreshes']),(0,int(verified)))
                if verified:
                    self.assertEqual(driver.execute.call_args.args[0].segments[0].down,('V',))
                    self.assertIs(driver.execute.call_args.kwargs['carry'],False)
                else:
                    driver.execute.assert_not_called()

    def test_guide_observation_only_does_not_load_guide_or_model(self):
        frame = Image.linear_gradient('L').resize((864, 486)).convert('RGB')
        with TemporaryDirectory() as d, patch('uga.story_pilot.port_guide',side_effect=AssertionError), \
                patch('uga.story_pilot.VisualNavigator',side_effect=AssertionError):
            r = pilot(None, Path(d), navigation='guide', observation_only=True,
                      capture=lambda _:frame, observe=lambda _:Scene('world','与凯亚对话'))
        self.assertEqual((r['inputs'],r['decision_authority']),(0,'observation_only'))

    def test_interaction_is_one_tap_followed_by_release(self):
        result, driver = self.run_one(Scene('world', 'F 凯亚', npc='凯亚', distance=1))
        self.assertEqual(result['steps'][0]['input_style'], 'tap')
        plan = driver.execute.call_args.args[0]
        self.assertEqual(plan.segments[0].down, ('F',))
        self.assertEqual(plan.segments[1].up, ('F',))
        self.assertTrue(all(not s.held for s in plan.segments[1:]))
