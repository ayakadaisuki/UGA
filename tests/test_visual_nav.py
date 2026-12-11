import base64
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from PIL import Image
from uga.quest_vision import Scene
from uga.visual_nav import VisualNavigator
from uga.story_pilot import pilot
from uga.steering import Command


class VisualNavTests(unittest.TestCase):
    def test_complete_max_length_guide_reaches_real_local_request_for_both_views(self):
        prefix, suffix = 'Follow the quay. ', 'Use the near end of the bridge.'
        hint = prefix + ' ' * (650 - len(prefix) - len(suffix)) + suffix
        nav = VisualNavigator(guide_hint=hint)
        nav.history.extend({'action':'forward_short','before_m':157,'after_m':157,
                            'progress_m':0,'ground_change_pct':21.5} for _ in range(8))
        scene = Scene('world', '与凯亚对话', distance=157)
        calls = []

        def post(port, body, timeout):
            request = json.loads(body)
            text, image = request['messages'][1]['content']
            payload = json.loads(text['text'])
            calls.append((port, payload, base64.b64decode(image['image_url']['url'].split(',',1)[1])))
            action = 'turn_right' if len(calls)==1 else 'face_view_1'
            response = {'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':
                         json.dumps({'action_id':action,'scene':'ground trail','reason':'visible footing'})}}]}
            return json.dumps(response).encode()

        with patch('uga.planner._post', side_effect=post):
            frame = Image.new('RGB',(960,540),'green')
            nav.plan(frame, scene, {'heading_deg':0,'error_deg':-155,'target_deg':205})
            nav.stalls = 3
            for i, heading in enumerate((0,300,240,180,120,60)):
                frame = Image.new('RGB',(960,540),(i*30,90,120))
                cmd = nav.plan(frame, scene, {'heading_deg':heading,'error_deg':-155,'target_deg':205})
                nav.sent(157)
        self.assertEqual((cmd.kind, cmd.value), ('turn', -900))  # face the chosen tile, not the quest
        self.assertEqual(len(calls), 2)
        for index, (port, payload, image) in enumerate(calls):
            self.assertEqual(port, 6657)
            with Image.open(io.BytesIO(image)) as evidence:
                self.assertEqual(evidence.size, (1536,864))
                self.assertEqual(evidence.getpixel((4,705 if index==0 else 649)),
                                 (0,128,0) if index==0 else (150,90,120))
            self.assertIn(hint, payload['goal'])
            self.assertLessEqual(len(payload['goal']), 2048)
            for phrase in ("GOLDEN STAR-DOT TRAIL", "player's feet", 'continuous dots', 'floating quest diamond',
                           'same-level', 'bridge deck', 'scene and reason', 'bystander as Kaeya', 'quest light pillar',
                           'instead of chaining diagonals', '"ground_change_pct":21.5'):
                self.assertIn(phrase.lower(), payload['goal'].lower())
            self.assertNotIn('target_deg', payload['goal'])
            self.assertNotIn('error_deg', payload['goal'])
            actions = {candidate['id']:candidate['description'] for candidate in payload['candidates']}
            self.assertIn('900ms', actions['forward'])
            self.assertIn('450ms', actions['forward_short'])
            self.assertIn('forward_right', actions)
        first, survey = (payload for _, payload, _ in calls)
        self.assertNotIn('Compare all six views', first['goal'])
        self.assertIn('Compare all six views', survey['goal'])
        self.assertIn('face_view_1', {candidate['id'] for candidate in survey['candidates']})
        self.assertEqual(nav.evidence_image, calls[-1][2])

    def test_optional_pixel_and_vertical_evidence_do_not_replace_model_selection(self):
        propose = Mock(return_value={'action_id':'turn_left','scene':'trail on left'})
        nav = VisualNavigator(proposer=propose, guide_hint='x'*650)
        frame = Image.new('RGB',(960,540),'green')
        cue = dict(near_x=.28, far_x=.13, near_band='left', far_band='left', point_count=12)
        with patch('uga.visual_nav.trail_hint',return_value=cue):
            cmd = nav.plan(frame, Scene('world','与凯亚对话',distance=12,vertical='higher'))
        goal = propose.call_args.args[2]
        self.assertIn('x'*650,goal)
        self.assertIn('HUD says target is higher',goal)
        self.assertIn('12 coherent gold dots',goal)
        self.assertLessEqual(len(goal),2048)
        self.assertEqual(nav.last_decision['trail_hint'],cue)
        self.assertEqual((cmd.kind,cmd.value),('turn',-180))

    def test_guide_rejects_oversize_instead_of_truncating_hints(self):
        with self.assertRaisesRegex(ValueError, '650'):
            VisualNavigator(guide_hint='x'*651)

    def test_guide_does_not_scale_or_reverse_model_turn_using_destination_bearing(self):
        frame = Image.new('RGB',(960,540),'green')
        scene = Scene('world','与凯亚对话',distance=157)
        for action, error, guided_counts, legacy_counts in (
            ('turn_right', 120, 180, 900),
            ('turn_right', -120, 180, 240),
            ('turn_around', -120, 720, -900),
        ):
            with self.subTest(action=action, error=error):
                propose = Mock(return_value={'action_id':action})
                compass = {'error_deg':error}
                guided = VisualNavigator(proposer=propose, guide_hint='Keep to the walkway.')
                self.assertEqual(guided.plan(frame, scene, compass).value, guided_counts)
                self.assertEqual(guided.last_decision['turn_counts'], guided_counts)
                legacy = VisualNavigator(proposer=propose)
                self.assertEqual(legacy.plan(frame, scene, compass).value, legacy_counts)
                goal, actions = propose.call_args.args[2], propose.call_args.args[4]
                self.assertIn('Reach Kaeya via GOLD quest diamond', goal)
                self.assertNotIn('forward_short', {candidate['id'] for candidate in actions})

    def test_guide_allows_turning_to_align_then_surveys_after_repeated_looks(self):
        propose = Mock(return_value={'action_id':'turn_left'})
        nav = VisualNavigator(proposer=propose, guide_hint='Keep to the walkway.')
        frame = Image.new('RGB',(960,540),'green')
        scene = Scene('world','与凯亚对话',distance=157)
        for _ in range(6):
            cmd = nav.plan(frame, scene, {'error_deg':0})
            self.assertEqual((cmd.kind, cmd.value), ('turn',-180))
            nav.sent(157)
        cmd = nav.plan(frame, scene, {'error_deg':0})
        self.assertEqual((cmd.kind, nav.last_action, propose.call_count), ('turn','survey_turn',6))

    def test_guide_short_moves_use_observed_ground_change_and_survey_only_when_still(self):
        propose = Mock(return_value={'action_id':'forward_short'})
        nav = VisualNavigator(proposer=propose, guide_hint='Stay on the bridge deck.')
        first = Image.new('RGB',(960,540),'green')
        next_frame = Image.new('RGB',(960,540),'sienna')
        scene = Scene('world','与凯亚对话',distance=157)

        cmd = nav.plan(first, scene)
        self.assertEqual((cmd.kind, cmd.value), ('walk',450))
        nav.plan(first, scene)  # merely proposing an action must not invent input evidence
        self.assertEqual(list(nav.history), [])
        nav.sent(157)
        nav.plan(next_frame, scene)
        self.assertEqual(nav.stalls, 0)
        self.assertEqual(nav.last_decision['last_input_evidence']['progress_m'], 0)
        self.assertGreater(nav.last_decision['last_input_evidence']['ground_change_pct'], 0)
        nav.sent(157)
        detour = Scene('world','与凯亚对话',distance=158)
        nav.plan(next_frame, detour)
        self.assertEqual(nav.stalls, 0)
        self.assertEqual(nav.last_decision['last_input_evidence']['progress_m'], -1)
        nav.sent(158)
        nav.plan(next_frame, detour)
        self.assertEqual(nav.stalls, 1)
        nav.sent(158)
        cmd = nav.plan(next_frame, detour)
        self.assertEqual((cmd.kind, nav.last_action, nav.stalls), ('turn','survey_turn',2))
        self.assertEqual(nav.last_decision['last_input_evidence']['ground_change_pct'], 0)
        self.assertEqual(propose.call_count, 5)

    def test_stalled_action_is_removed_and_history_contains_measured_result(self):
        calls=[]
        def propose(base,model,goal,frame,actions,**kw):
            calls.append((goal,{a['id'] for a in actions}))
            return {'action_id':'forward' if len(calls)<3 else 'left','scene':'tree','reason':'detour'}
        nav=VisualNavigator(proposer=propose,survey_after=10)
        im=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        scene=Scene('world','与凯亚对话',distance=125)
        for _ in range(3):
            nav.plan(im,scene);nav.sent(scene.distance)
        self.assertIn('forward',calls[1][1])
        self.assertNotIn('forward',calls[2][1])
        self.assertIn('progress_m',calls[2][0])
        self.assertEqual(nav.stalls,2)

    def test_climbing_hud_emits_one_release_then_waits_for_new_evidence(self):
        propose=Mock(return_value={'action_id':'left','scene':'open ground','reason':'detour'})
        nav=VisualNavigator(proposer=propose)
        frame=Image.new('RGB',(1920,1080),'#102030')
        scene=Scene('world','与凯亚对话',distance=120)
        detected=iter(({'climbing':True,'supported':True,'scores':[.99,.99]},
                       {'climbing':True,'supported':True,'scores':[.99,.99]},
                       {'climbing':False,'supported':True,'scores':[0,.4]}))
        with patch('uga.visual_nav.climb_controls',side_effect=lambda _: next(detected)):
            command=nav.plan(frame,scene)
            self.assertEqual((command.kind,nav.last_action),('drop','drop'))
            nav.sent(120)
            command=nav.plan(frame,scene)
            self.assertEqual((command.kind,nav.last_action),('wait','wait'))
            self.assertTrue(nav.climb_release_sent)
            command=nav.plan(frame,scene)

        self.assertEqual(nav.last_action,'left')
        self.assertFalse(nav.climb_release_sent)
        propose.assert_called_once()

    def test_missing_distance_is_not_invented(self):
        propose=Mock(return_value={'action_id':'left','scene':'tree','reason':'detour'})
        nav=VisualNavigator(proposer=propose)
        im=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        nav.plan(im,Scene('world','与凯亚对话'));nav.sent(None)
        nav.plan(im,Scene('world','与凯亚对话'))
        self.assertIsNone(nav.history[0]['progress_m'])
        self.assertEqual(nav.stalls,0)

    def test_visual_move_without_compass_and_missing_distance_has_released_input(self):
        frame=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        nav=Mock();nav.plan.return_value=Command('backstep',900,'detour');nav.last_decision={'action_id':'backward'}
        driver=Mock();driver.stop_requested.return_value=False;driver.is_target_active.return_value=True
        driver.execute.return_value={'held_ms':900}
        with TemporaryDirectory() as tmp:
            report=pilot(None,Path(tmp),execute=True,steps=1,navigation='vision',navigator=nav,
                         capture=lambda _:frame,observe=lambda _:Scene('world','与凯亚对话'),
                         compass=lambda _:None,driver=driver,pause=lambda _:None)
        self.assertEqual(report['inputs'],1)
        self.assertEqual(driver.execute.call_args.args[0].segments[0].down,('S',))
        self.assertFalse(driver.execute.call_args.kwargs['carry'])
        driver.release_all.assert_called_once()

    def test_fresh_scene_change_rejects_visual_proposal(self):
        frame=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        nav=Mock();nav.plan.return_value=Command('walk',900,'walk');nav.last_decision={}
        scenes=iter([Scene('world','与凯亚对话'),Scene('menu'),Scene('menu')])
        driver=Mock();driver.stop_requested.return_value=False;driver.is_target_active.return_value=True
        with TemporaryDirectory() as tmp:
            report=pilot(None,Path(tmp),execute=True,steps=1,navigation='vision',navigator=nav,
                         capture=lambda _:frame,observe=lambda _:next(scenes),compass=lambda _:None,
                         driver=driver,pause=lambda _:None)
        self.assertEqual(report['inputs'],0)
        driver.execute.assert_not_called()
        nav.sent.assert_not_called()

    def test_drop_requires_two_observed_moves_away_from_wall(self):
        menus=[]
        choices=iter(['drop','backward','left','forward'])
        def propose(base,model,goal,frame,actions,**kw):
            menus.append({a['id'] for a in actions})
            return {'action_id':next(choices),'scene':'wall','reason':'clear the wall'}
        nav=VisualNavigator(proposer=propose,survey_after=10)
        frame=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        for _ in range(4):
            nav.plan(frame,Scene('world','与凯亚对话',distance=120));nav.sent(120)
        self.assertNotIn('forward',menus[1])
        self.assertNotIn('forward',menus[2])
        self.assertIn('forward',menus[3])

    def test_missing_distance_preserves_observed_stall_count(self):
        nav=VisualNavigator(proposer=Mock(return_value={'action_id':'right'}),survey_after=10)
        nav.stalls=2;nav.pending=(125,'left');nav.last_action='left'
        frame=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        nav.plan(frame,Scene('world','与凯亚对话'))
        self.assertEqual(nav.stalls,2)
        self.assertIsNone(nav.history[-1]['progress_m'])

    def test_camera_turns_remain_available_until_measured_bearing_is_aligned(self):
        menus=[]
        def propose(base,model,goal,frame,actions,**kw):
            available={a['id'] for a in actions};menus.append(available)
            return {'action_id':'turn_around' if 'turn_around' in available else 'left'}
        nav=VisualNavigator(proposer=propose)
        frame=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        for error in (160,140,110,70,10):
            nav.plan(frame,Scene('world','与凯亚对话',distance=120),{'error_deg':error});nav.sent(120)
        self.assertIn('turn_around',menus[3])
        self.assertNotIn('turn_around',menus[4])

    def test_distance_digit_dropout_is_reported_without_inventing_progress(self):
        frame=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        scenes=iter(Scene('world','与凯亚对话',distance=d) for d in (120,120,12,12,119))
        nav=Mock();nav.plan.return_value=Command('backstep',900,'detour');nav.last_decision={}
        driver=Mock();driver.stop_requested.return_value=False;driver.is_target_active.return_value=True
        driver.execute.return_value={'held_ms':900}
        with TemporaryDirectory() as tmp:
            report=pilot(None,Path(tmp),execute=True,steps=2,navigation='vision',navigator=nav,
                         capture=lambda _:frame,observe=lambda _:next(scenes),compass=lambda _:None,
                         driver=driver,pause=lambda _:None)
        self.assertEqual(report['steps'][1]['raw_distance_m'],12)
        self.assertIsNone(report['steps'][1]['distance_m'])
        self.assertEqual(report['last_observation']['distance_m'],119)

    def test_stuck_camera_survey_collects_six_views_before_model_chooses_path(self):
        calls=[]
        def propose(base,model,goal,frame,actions,**kw):
            calls.append((goal,frame,{a['id'] for a in actions}))
            return {'action_id':'face_view_1' if len(calls)==1 else 'forward','reason':'open road in first view'}
        nav=VisualNavigator(proposer=propose);nav.stalls=3
        scene=Scene('world','与凯亚对话',distance=100)
        for i,heading in enumerate((0,300,240,180,120,60)):
            frame=Image.new('RGB',(960,540),(i*35,80,120))
            command=nav.plan(frame,scene,{'heading_deg':heading,'error_deg':20})
            if i<5:
                self.assertEqual(command.kind,'turn')
                self.assertEqual(nav.last_action,'survey_turn')
                self.assertEqual(calls,[])
            else:
                self.assertEqual(nav.last_action,'face_view_1')
                self.assertEqual(command.value,-900)
            nav.sent(100)
        self.assertEqual(len(calls),1)
        self.assertEqual(Image.open(io.BytesIO(calls[0][1])).size,(1536,624))
        self.assertIn('face_view_1',calls[0][2])
        self.assertNotIn('backward',calls[0][2])
        command=nav.plan(frame,scene,{'heading_deg':0,'error_deg':20})
        self.assertEqual(command.kind,'walk')
        self.assertNotIn('face_view_2',calls[1][2])
        self.assertNotIn('turn_left',calls[1][2])
        nav.sent(100)
        self.assertEqual(nav.survey_views,[])

    def test_unexecuted_survey_turn_does_not_invent_another_view(self):
        nav=VisualNavigator(proposer=Mock());nav.stalls=3
        frame=Image.new('RGB',(960,540),'green');scene=Scene('world','与凯亚对话',distance=100)
        first=nav.plan(frame,scene,{'heading_deg':0})
        second=nav.plan(frame,scene,{'heading_deg':0})
        self.assertEqual(first,second)
        self.assertEqual(len(nav.survey_views),1)
        nav.proposer.assert_not_called()

    def test_observation_only_never_queries_navigation_or_terrain_models(self):
        frame=Image.linear_gradient('L').resize((960,540)).convert('RGB')
        nav=Mock();terrain=Mock(side_effect=AssertionError('model must not run'))
        with TemporaryDirectory() as tmp:
            report=pilot(None,Path(tmp),observation_only=True,navigation='vision',navigator=nav,
                         capture=lambda _:frame,observe=lambda _:Scene('world','与凯亚对话',distance=117),
                         terrain=terrain,pause=lambda _:None)
        self.assertEqual((report['inputs'],report['stop_reason']),(0,'preview'))
        nav.plan.assert_not_called();terrain.assert_not_called()
