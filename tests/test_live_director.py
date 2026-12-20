import base64
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from scripts.lumine2_director import DirectorQuotaExhausted, DirectorToolError, choose, direct
from uga.director_config import StoredSettings
from uga.live_director import LiveDirector, RouteNotes, RIVER, _map_actuator
from uga.live_mcp import dispatch


class FakeNative:
    profile = 'world'
    def __init__(self):
        self.events = []
        self.ref = object()
        self.held_inputs = {'keys': [], 'buttons': []}
        self.started = threading.Event()
        self.unblock = threading.Event()
        self.captures = 0

    def capture(self):
        self.captures += 1
        return Image.new('RGB', (1280, 720), (60, 120, self.captures))

    def run(self, objective, stop, emit, *, max_steps, replies=None):
        self.worker = threading.current_thread()
        self.events.append((objective, max_steps, stop))
        if replies:
            self.events.append(replies)
            return
        self.held_inputs['keys'] = ['w']
        emit({'event': 'request', 'direction': self.direction(self.capture())})
        self.started.set()
        self.unblock.wait(3)
        emit({'event': 'decision', 'raw': 'private-response', 'camera': 'left_15'})
        if not stop.is_set():
            self.held_inputs['keys'] = []

    def interrupt(self):
        self.held_inputs['keys'] = []

    def close(self):
        self.interrupt()
        self.unblock.set()
        if hasattr(self, 'worker'):
            self.worker.join(2)


class Marker:
    def update(self, frame, **options):
        return {'direction': '左'}


def fixture(case, *, director='mcp'):
    temp = tempfile.TemporaryDirectory()
    case.addCleanup(temp.cleanup)
    session = LiveDirector(FakeNative(), temp.name, Marker, route=RouteNotes(RIVER), director=director)
    case.addCleanup(session.close)
    return session


class DirectorTests(unittest.TestCase):
    def test_prior_survey_is_historical_and_never_reissues_commands(self):
        from scripts.lumine2_director import prior_observation
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'api-previous'
            folder.mkdir()
            events = [dict(event='frame', frame=1), dict(event='frame', frame=2),
                      dict(event='director_decision', seq=3, frame=2,
                           decision=dict(op='native', replies=['do-not-replay'], observed='见桥')),
                      dict(event='decision', model_source='lumine2', epoch=1, time=1., seq=4,
                           raw='<|thought_start|>石阶接桥<|thought_end|><|action_start|>'),
                      dict(event='decision', model_source='lumine2', late=True, epoch=1, time=2., seq=5,
                           raw='<|thought_start|>迟到<|thought_end|><|action_start|>')]
            (folder / 'events.jsonl').write_text('\n'.join(map(json.dumps,events)),encoding='utf-8')
            (folder / 'stop.json').write_text(json.dumps(dict(active=False, inputs_released=True,
                held_inputs={'keys':[]}, executed_kinds={'camera_only':2})), encoding='utf-8')
            Image.new('RGB',(80,40)).save(folder / 'view-000001.jpg')
            prior = prior_observation(root, 'api-previous', 1)
            self.assertEqual(prior[0]['frame'], 1)
            self.assertEqual(prior[0]['native_report']['text'],'石阶接桥')
            self.assertNotIn('do-not-replay',str(prior[0]))
            with self.assertRaises(ValueError):
                prior_observation(root, '../api-previous')
            session = fixture(self, director='api')
            def decide(settings, data, frame, previous, ref):
                self.assertEqual(data['historical_evidence']['source'], 'historical')
                self.assertNotIn('last_native_feedback',data)
                self.assertEqual(data['previous_is_historical'], data['frame']==1)
                if data['frame']==1:
                    self.assertEqual(data['previous_command'], {})
                    self.assertIsNone(data['previous_receipt'])
                    self.assertIs(previous, prior[1])
                    return dict(op='view')
                self.assertEqual(previous.size,(1280,720))
                return dict(op='close')
            direct(session,Mock(model='api'),decide=decide,prior=prior)
            self.assertFalse(session.runtime.events)

    def test_prior_observation_separates_selected_frame_from_end_of_run(self):
        from scripts.lumine2_director import prior_observation
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'api-history'
            folder.mkdir()
            events = [dict(event='frame', frame=1, captured=1),
                      dict(event='director_decision', seq=2, frame=1, decision=dict(observed='台阶')),
                      dict(event='command', before_frame=1, epoch=1),
                      dict(event='receipt', epoch=1, time=2, action_status='executed', action_kind='movement'),
                      dict(event='receipt', epoch=1, time=2, action_status='inference_error', action_kind='empty'),
                      dict(event='receipt', epoch=1, time=2, action_status='executed', action_kind='other', late=True),
                      dict(event='receipt', epoch=1, time=4, action_status='executed', action_kind='other'),
                      dict(event='frame', frame=2, captured=3, marker=dict(hint='草坡')),
                      dict(event='director_decision', seq=9, frame=2, decision=dict(observed='草坡')),
                      dict(event='progress_note', frame=2, text='地标与桥口吻合')]
            (folder/'events.jsonl').write_text('\n'.join(map(json.dumps,events)),encoding='utf-8')
            (folder/'stop.json').write_text(json.dumps(dict(active=False,inputs_released=True,
                held_inputs={'keys':[]}, executed_kinds={'movement':1})),encoding='utf-8')
            Image.new('RGB',(80,40)).save(folder / 'view-000001.jpg')
            prior,_ = prior_observation(root,'api-history',1)
            self.assertEqual(prior['selected_observation']['text'],'台阶')
            self.assertEqual(prior['last_director_observation']['text'],'草坡')
            self.assertEqual(prior['next_frame']['executed_before_capture'],{'movement':1})
            self.assertEqual(prior['last_director_progress']['frame'],2)

    def test_director_persists_and_corrects_its_route_summary_without_automatic_stage_changes(self):
        session = fixture(self, director='api')
        def decide(settings, data, frame, previous, ref):
            if data['frame']==1:
                return dict(op='view', progress_note='已到达首镜')
            if data['frame']==2:
                raise DirectorToolError('missing op')
            if data['frame']==3:
                self.assertEqual(data['director_progress'],dict(frame=1,author='api',text='已到达首镜'))
                self.assertEqual(data['guide']['step'],'river-upper-79m-start')
                return dict(op='view', progress_note='核实折射与退出',follow_block='river-blueprint-stairs')
            self.assertEqual(data['director_progress']['text'],'核实折射与退出')
            self.assertEqual(ref['timestamp'],'16:13')
            self.assertNotIn('success_verified',data)
            return dict(op='close')
        direct(session,Mock(model='api'),decide=decide)
        self.assertFalse(session.runtime.events)

    def test_feedback_survives_event_window_with_provenance_and_ignores_late_reply(self):
        session = fixture(self)
        epoch = session.command('delegate', objective='辨认桥面')['epoch']
        self.assertTrue(session.runtime.started.wait(1))
        def report(text):
            session._native_event(epoch, dict(event='decision', observation_index=3,
                raw=f'<|thought_start|>{text}<|thought_end|><|action_start|>left_15 0'))
        report('桥在草坡另一侧')
        for _ in range(260):
            session.record('request')
        session.command('takeover')
        report('迟到的旧指令')
        status = session.status(0)
        feedback = status['last_native_feedback']
        self.assertEqual(feedback['text'], '桥在草坡另一侧')
        self.assertEqual((feedback['epoch'], feedback['observation_index']), (epoch, 3))
        self.assertLess(feedback['seq'], status['events'][0]['seq'])
        self.assertNotIn('迟到的旧指令', str(status))
        self.assertNotIn('last_native_feedback', session.status())

    def test_director_failure_records_only_transport_diagnostics(self):
        from uga.model_adapter import ModelAdapterError
        for msg, key, value in [('HTTP 400', 'http_status', 400), ('timed out', 'timed_out', True)]:
            session = fixture(self)
            with self.assertRaises(ModelAdapterError):
                direct(session, Mock(model='api'), decide=Mock(side_effect=ModelAdapterError(msg+' private')),
                       transport_retries=0)
            error = next(row for row in session._events if row['event']=='director_error')
            self.assertEqual(error[key], value)
            self.assertNotIn('private', str(error))

    def test_map_cancel_stops_actuator(self):
        cancel = threading.Event()
        with patch('uga.qwen4_agent.GameActuator.__init__', return_value=None):
            actuator = _map_actuator(object(), cancel)
        cancel.set()
        with self.assertRaises(InterruptedError):
            actuator._sleep_guarded(0)

    def test_named_teleport_closes_after_success_and_failure(self):
        session = fixture(self)
        cancel = threading.Event()
        with patch('uga.live_director._map_actuator') as factory, \
                patch('uga.quest_navigation.teleport_to_quest') as teleport:
            teleport.return_value = {'arrived_world': True, 'destination_verified': False}
            args = dict(op='teleport', target_name='guide-anchor', region='area', expected_area='bridge')
            self.assertEqual(dispatch(session, args, cancel=cancel), teleport.return_value)
            factory.assert_called_once_with(session.runtime.ref, cancel)
            teleport.assert_called_once_with(factory.return_value, session.runtime.capture,
                target_name='guide-anchor', region='area', expected_area='bridge',
                out_dir=session.directory, step_prefix='1-')
            teleport.side_effect = InterruptedError('cancelled')
            with self.assertRaises(InterruptedError):
                dispatch(session, args, cancel=cancel)
            self.assertEqual(factory.return_value.close.call_count, 2)
        self.assertEqual(session.runtime.events, [])

    def test_takeover_before_late_reply_returns(self):
        session = fixture(self)
        native = session.runtime
        session.command('delegate', objective='转镜观察桥')
        self.assertTrue(native.started.wait(1))
        self.assertEqual(session.status()['owner'], 'lumine2')
        self.assertEqual(session.observe()[0]['owner'], 'lumine2')
        self.assertEqual(native.events[0][:2], ('转镜观察桥', 0))
        result = dispatch(session, dict(op='takeover'))
        self.assertTrue(result['interrupted'])
        self.assertTrue(native.events[0][2].is_set())
        self.assertFalse(any(native.held_inputs.values()))
        self.assertTrue(native.worker.is_alive())
        native.unblock.set()
        native.worker.join(1)
        status = session.status(0)
        self.assertEqual(status['owner'], 'mcp')
        self.assertEqual(status['decisions'], 0)
        self.assertNotIn('private-response', str(status))
        self.assertTrue(any(r.get('late') for r in status['events']))
        self.assertTrue(next(r for r in status['events'] if r['event']=='takeover')['inputs_released'])
        session.command('delegate', objective='看机关', steps=1)
        self.assertTrue(session.close()['inputs_released'])

    def test_video_and_history_distinct(self):
        guide = RouteNotes(RIVER)
        self.assertEqual(guide.reference(0)['source'], 'historical')
        self.assertEqual(guide.reference()['timestamp'], '15:49')
        guide.select('river-first-mirror')
        self.assertEqual(guide.reference()['timestamp'], '15:59')
        self.assertEqual(guide.describe()['expected'], 'F 使用')

    def test_unrelated_tasks_do_not_get_route_orders(self):
        from scripts.lumine2_director import SYSTEM
        self.assertNotIn('79m', SYSTEM)
        self.assertNotIn('V1-030', SYSTEM)
        self.assertIsNone(RouteNotes().describe(full=True))
        self.assertIsNone(RouteNotes().reference())
        guided = RouteNotes(RIVER).describe(full=True)
        self.assertIn('79m', guided['order'])
        self.assertIn('V1-030', guided['order'])
        for cue in ('转镜前后实景', '小模型反馈', '树心的棱晶', '顺水', '新基捷城', '绿色'):
            self.assertIn(cue, guided['order'])

    def test_director_briefing_does_not_replace_the_game_task_or_local_order(self):
        session = fixture(self, director='api')
        session.task = '到达星镜'
        def decide(settings, data, frame, previous, ref):
            self.assertEqual(data['task'], '到达星镜')
            self.assertEqual(data['director_briefing'], '上一轮的地标')
            if data['frame'] == 1:
                return dict(op='delegate', objective='看桥')
            self.assertTrue(session.runtime.started.wait(1))
            return dict(op='close')
        direct(session, Mock(model='api'), decide=decide, briefing='上一轮的地标')
        self.assertEqual(session.runtime.events[0][0], '看桥')

    def test_openai_payload_uses_three_labelled_images(self):
        settings = StoredSettings('https://example.com/v1', 'director', 'test-secret')
        frame = Image.new('RGB', (1280,720), 'white')
        ref = RouteNotes(RIVER).reference()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'video.jpg'
            frame.save(path)
            ref.update(path=str(path), available=True)
            call = {'type': 'function', 'function': {'name': 'uga_live', 'arguments': '{"op":"view"}'}}
            exchange = Mock(return_value=json.dumps({'choices':[{'message':{'tool_calls':[call]}}]}).encode())
            self.assertEqual(choose(settings, {}, frame, frame, ref, exchange=exchange), {'op':'view'})
        payload = json.loads(exchange.call_args.args[3])
        self.assertNotIn('test-secret', str(payload))
        fields = payload['tools'][0]['function']['parameters']['properties']
        examples = fields['replies']['description'].split('<|action_start|>')[1:]
        self.assertTrue(examples[0].startswith('no_turn 0<|action_sep|> J<|action_end|>'))
        self.assertEqual([example.count('<|action_sep|>') for example in examples], [1, 6, 1])
        self.assertTrue(examples[-1].startswith('left_15 0<|action_sep|><|action_end|>'))
        content = payload['messages'][1]['content']
        self.assertEqual(sum(c['type']=='image_url' for c in content), 3)
        for item in content:
            if item['type'] == 'image_url':
                jpeg = base64.b64decode(item['image_url']['url'].split(',', 1)[1])
                with Image.open(io.BytesIO(jpeg)) as remote:
                    self.assertLess(max(remote.getpixel((1240, 708))), 10)
                    self.assertGreater(min(remote.getpixel((640, 360))), 245)
        self.assertEqual(frame.getpixel((1240, 708)), (255,255,255))
        self.assertIn('15:49', content[1]['text'])
        self.assertIn('当前现场', content[-2]['text'])

    def test_json_director_uses_identical_validation_and_unmodified_action(self):
        settings = StoredSettings('https://example.com/v1', 'director', 'test-secret')
        frame = Image.new('RGB', (1280, 720), 'white')
        args = dict(op='native', camera_profile='world', replies=[
            '<|action_start|>left_15 0<|action_sep|> A<|action_end|>'])
        for data, valid in [(args, True), (dict(name='uga_live', arguments=args), True),
                            (dict(name='uga_live', arguments={'replies':args['replies']}), False)]:
            content = json.dumps(data)
            exchange = Mock(return_value=json.dumps(dict(choices=[dict(message=dict(content=content))])).encode())
            def decide():
                return choose(settings, {'task':'核对现场'}, frame, None, None, json_decision=True, exchange=exchange)
            if valid:
                self.assertEqual(decide(), args)
            else:
                with self.assertRaisesRegex(DirectorToolError, 'expected op'):
                    decide()
            payload = json.loads(exchange.call_args.args[3])
            self.assertFalse({'tool_choice', 'tools', 'parallel_tool_calls'}.intersection(payload))
            self.assertIn('uga_live', payload['messages'][0]['content'])
            self.assertIn('核对现场', payload['messages'][1]['content'][0]['text'])

    def test_flat_json_director_never_repairs_incomplete_or_ambiguous_commands(self):
        settings = StoredSettings('https://example.com/v1', 'director', '')
        for args, reason in [({'op':'native'},'stop'), ({'op':'close','name':'other'},'stop'),
                             ({'op':'close'},'length'), ({'objective':'看桥'},'stop')]:
            exchange = Mock(return_value=json.dumps({'choices':[{'finish_reason':reason,
                'message':{'content':json.dumps(args)}}]}).encode())
            with self.assertRaises(DirectorToolError):
                choose(settings, {}, Image.new('RGB',(40,30)), None, None, json_decision=True, exchange=exchange)

    def test_director_can_watch_then_change_control_and_close(self):
        session = fixture(self, director='api')
        replies = ['<|action_start|>left_15 0<|action_sep|> A<|action_end|>']
        decisions = iter([dict(op='delegate', objective='看坡'), dict(op='view'),
                          dict(op='native', replies=replies), dict(op='close', observed='测试结束')])
        def decide(settings, data, frame, previous, ref):
            if data['frame'] == 2:
                self.assertTrue(session.runtime.started.wait(1))
                self.assertIsNotNone(previous)
                self.assertEqual(data['owner'], 'lumine2')
            return next(decisions)
        result = direct(session, Mock(model='api'), decide=decide)
        self.assertTrue(result['inputs_released'])
        self.assertEqual(session.runtime.events[-1], replies)
        self.assertTrue((session.directory/'stop.json').is_file())

    def test_failed_director_exchange_still_closes(self):
        session = fixture(self)
        with self.assertRaisesRegex(RuntimeError, 'offline'):
            direct(session, Mock(), decide=Mock(side_effect=RuntimeError('offline')))
        self.assertTrue(session.closed)

    def test_observation_changes_keep_distances_and_sources_across_retries(self):
        session = fixture(self, director='api')
        session._tracker.update = Mock(side_effect=[
            dict(tracker_distance_m=79,marker_distance_m=81),
            dict(tracker_distance_m=79,marker_distance_m=81),
            dict(tracker_distance_m=99,offscreen=True,direction='下')])
        def decide(settings, data, frame, previous, ref):
            if data['frame']==1:
                return dict(op='view')
            if data['frame']==2:
                raise DirectorToolError('missing op')
            changes = data['recent_changes']
            self.assertEqual([c['frame'] for c in changes],[1,3])
            self.assertEqual([c['state']['tracker_m'] for c in changes],[79,99])
            self.assertEqual([c['state']['diamond_m'] for c in changes],[81,None])
            self.assertEqual(changes[1]['state']['direction'],'下')
            return dict(op='close')
        direct(session, Mock(model='api'), decide=decide)
        self.assertFalse(session.runtime.events)

    def test_format_error_keeps_successful_teleport_and_before_image(self):
        session = fixture(self, director='api')
        teleport = dict(op='teleport', target_name='ruins_upper_bridge')
        receipt = dict(ok=True, arrived_world=True, clicked_xy=[.4906, .4875])
        before = []
        def decide(settings, data, frame, previous, ref):
            if data['frame'] == 1:
                before.append(frame)
                return teleport
            if data['frame'] == 2:
                raise DirectorToolError('expected op')
            self.assertIs(previous, before[0])
            self.assertEqual(data['previous_command'], teleport)
            self.assertEqual(data['previous_receipt'], receipt)
            self.assertEqual(data['tool_feedback']['frame'], 2)
            self.assertFalse(data['tool_feedback']['submitted'])
            return dict(op='close')
        with patch('scripts.lumine2_director.dispatch', return_value=receipt) as send:
            direct(session, Mock(model='api'), decide=decide)
        send.assert_called_once_with(session, teleport, cancel=None)

    @patch('scripts.lumine2_director.time.sleep')
    def test_gateway_recovery_sees_new_native_feedback_without_resending_actions(self, sleep):
        from uga.model_adapter import ModelUnavailableError
        session = fixture(self, director='api')
        def decide(settings, data, frame, previous, ref):
            if data['frame']==1:
                return dict(op='delegate', objective='勘察')
            if data['frame']==2:
                self.assertTrue(session.runtime.started.wait(1))
                session._native_event(1, dict(event='decision', observation_index=3,
                    raw='<|thought_start|>看到石桥<|thought_end|><|action_start|>'))
                raise ModelUnavailableError('HTTP 502 private-body')
            self.assertEqual(data['frame'], 3)
            self.assertTrue(data['previous_receipt']['submitted'])
            self.assertEqual(data['previous_command']['objective'],'勘察')
            self.assertEqual(data['last_native_feedback']['text'],'看到石桥')
            self.assertEqual(data['tool_feedback']['transport_failure'],{'http_status':502})
            self.assertNotIn('private-body',str(data))
            return dict(op='close')
        result = direct(session, Mock(model='api'), decide=decide)
        self.assertEqual(len(session.runtime.events),1)
        self.assertTrue(result['inputs_released'])
        sleep.assert_called_once_with(.75)

    def test_live_gateway_retry_does_not_repeat_static_http_body(self):
        from uga.model_adapter import ModelUnavailableError
        session = fixture(self, director='api')
        settings = StoredSettings('http://127.0.0.1:3425/v1', 'api', '')
        response = json.dumps({'choices':[{'message':{'content':json.dumps(
            {'name':'uga_live','arguments':{'op':'close'}})}}]}).encode()
        with patch('scripts.lumine2_director._http_exchange',
                   side_effect=[ModelUnavailableError('HTTP 502'),response]) as exchange, \
             patch('scripts.lumine2_director.time.sleep') as sleep:
            direct(session, settings)
        bodies = [json.loads(call.args[3]) for call in exchange.call_args_list]
        self.assertEqual([json.loads(b['messages'][1]['content'][0]['text'])['frame'] for b in bodies],[1,2])
        sleep.assert_called_once_with(.75)

    def test_execution_memory_tracks_receipts_not_proposals_across_handoffs(self):
        session = fixture(self)
        epoch = session.command('delegate', objective='看路', landmark='石桥', expected='看到石阶')['epoch']
        self.assertTrue(session.runtime.started.wait(1))
        session._native_event(epoch, dict(event='decision', camera='right_45', observation_index=0))
        self.assertFalse(session.status(0)['recent_executions'])
        session._native_event(epoch, dict(event='receipt', action_kind='camera_only', action_status='executed',
                                          camera_action='left_15', observation_index=0, model_source='lumine2'))
        for i in (1,2):
            session._native_event(epoch, dict(event='receipt', action_kind='empty', action_status='executed',
                                              observation_index=i, model_source='lumine2'))
        hint = session.runtime.direction(session.runtime.capture())['receipt_hint']
        self.assertIn('left_15', hint)
        self.assertIn('连续已执行空批 2', hint)
        self.assertNotIn('right_45',hint)
        before = session.status(0)
        self.assertEqual(before['recent_orders'][0]['expected'], '看到石阶')
        self.assertEqual(before['executed_empty_streak'], 2)
        self.assertTrue(any(e.get('camera_action') == 'left_15' for e in before['events']))
        session._native_event(epoch, dict(event='receipt', action_status='inference_error',
                                         action_kind='empty', observation_index=3))
        self.assertEqual(session.status(0)['executed_empty_streak'], 0)
        session.command('takeover')
        session._native_event(epoch, dict(event='receipt', action_status='executed', camera_action='up_30',
                                         action_kind='camera_only', observation_index=4))
        after = session.status(before['cursor'])
        self.assertEqual(after['recent_executions'], before['recent_executions'])
        self.assertEqual(after['recent_orders'][0]['executed'], {'camera_only':1,'empty':2})
        self.assertEqual(after['recent_orders'][1]['executed'], {})

    def test_held_key_and_release_slots_are_distinct_in_both_receipt_views(self):
        session = fixture(self)
        epoch = session.command('delegate', objective='核对机关')['epoch']
        self.assertTrue(session.runtime.started.wait(1))
        for index, count in enumerate([1,6]):
            slots = [((0,0,0), ['space'] if j < count else []) for j in range(6)]
            session._native_event(epoch, dict(event='receipt', action_kind='other', action_status='executed',
                                  observation_index=index, model_source='lumine2', action_string=slots))
        keys = [item['keys'] for item in session.status(0)['recent_executions']]
        self.assertEqual(keys,['space×1槽 / 空×5槽','space×6槽'])
        hint = session.runtime.direction(session.runtime.capture())['receipt_hint']
        self.assertTrue(all(item in hint for item in keys))

    def test_device_observation_is_independent_of_selected_action_profile(self):
        session = fixture(self)
        state = dict(state='device_aim', signals={'space_pill':.28})
        with patch('uga.live_director.inspect_hud',return_value=dict(ui_mode='unknown', minimap_present=False)), \
             patch('uga.player_state.detect_player_state',return_value=state):
            data, image = session.observe()
            self.assertEqual(data['hud']['ui_mode'],'device_aim')
            self.assertEqual(data['hud']['space_pill'],.28)
            self.assertIn('Space',session.runtime.direction(image)['device_hint'])
            self.assertEqual(data['camera_profile'],'world')
            self.assertEqual(session.runtime.events,[])

    def test_real_device_observation_separates_crystal_and_beam_if_present(self):
        from uga.live_director import _live_hud
        root = Path('artifacts/lumine2-live/api-pa0t1lyt')
        if not (root/'view-000064.jpg').exists():
            self.skipTest('optional first mirror frames absent')
        for n in (36,39,52,64):
            with self.subTest(n=n), Image.open(root / f'view-{n:06d}.jpg') as frame:
                hud = _live_hud(frame,ocr=False)
                if n in (36,52):
                    self.assertEqual(hud['ui_mode'],'world_gameplay')
                    self.assertTrue(hud['f_prompt_visible'])
                    self.assertNotIn('blue_white_boxes',hud)
                else:
                    self.assertEqual(hud['ui_mode'],'device_aim')
                    boxes = hud['blue_white_boxes']
                    if n==39:
                        self.assertTrue(any(x0 < .505 < x1 and y1 < .2 for x0,y0,x1,y1 in boxes))
                        self.assertTrue(any(x0 < .5 < x1 and y0 > .5 for x0,y0,x1,y1 in boxes))
                    else:
                        self.assertTrue(any(x1 < .45 and x1-x0 > .07 for x0,_,x1,_ in boxes))

    def test_parse_failures_persist_separately_from_executed_empty_batches(self):
        session = fixture(self)
        epoch = session.command('delegate', objective='观察石阶')['epoch']
        self.assertTrue(session.runtime.started.wait(1))
        session._native_event(epoch, dict(event='receipt', observation_index=0, action_kind='empty',
            action_status='inference_error', error='invalid keyboard slices'))
        for i in range(1, 20):
            session._native_event(epoch, dict(event='receipt', observation_index=i,
                action_kind='empty', action_status='executed'))
        snapshot = session.status(0)['last_run']
        self.assertEqual(snapshot['executed'], {'empty': 19})
        self.assertEqual(snapshot['failed_observations'], [dict(observation_index=0,
            status='inference_error', reason='invalid keyboard slices')])
        snapshot['failed_observations'][0]['reason'] = 'mutated'
        self.assertEqual(session.status()['last_run']['failed_observations'][0]['reason'], 'invalid keyboard slices')

    def test_native_failure_summaries_hide_response_bodies(self):
        session = fixture(self)
        epoch = session.command('delegate', objective='检查光路')['epoch']
        self.assertTrue(session.runtime.started.wait(1))
        labels = ['HTTP 409', 'Mouse wheel must be between -120 and 120']
        for index, label in enumerate(labels):
            session._native_event(epoch, dict(event='receipt', observation_index=index,
                http_status=409 if index == 0 else 500, action_status='inference_error',
                error=label + ' private-body'))
        public = session.status(0)
        self.assertNotIn('private-body', str(public))
        self.assertEqual([item['reason'] for item in public['last_run']['failed_observations']], labels)
        self.assertEqual([row['error'] for row in public['events'] if row['event']=='receipt'], labels)

    def test_misplaced_camera_name_reported_without_rewriting_key_group(self):
        from uga.live_director import _failure_reason
        failure = dict(error_phase='parse', error="Unsupported action key: 'up_30'")
        self.assertIn('camera header', _failure_reason(failure))
        self.assertEqual(failure['error'], "Unsupported action key: 'up_30'")
        failure.update(error="Unsupported action key: 'private-value'")
        self.assertEqual(_failure_reason(failure), 'native parse error')

    def test_api_corrects_tool_error_then_takes_over_without_replay(self):
        session = fixture(self, director='api')
        replies = ['<|action_start|>no_turn 0'+6*'<|action_sep|>w'+'<|action_end|>'] * 8
        def decide(settings, data, frame, previous, ref):
            if data['frame'] == 1:
                bad = {'type':'function', 'function':{'name':'uga_live','arguments':'{"op":"view","oops":1}'}}
                exchange = Mock(return_value=json.dumps({'choices':[{'message':{'tool_calls':[bad]}}]}).encode())
                return choose(settings, data, frame, previous, ref, exchange=exchange)
            if data['frame'] == 2:
                self.assertFalse(data['tool_feedback']['submitted'])
                self.assertFalse(session.runtime.events)
                return dict(op='takeover', replies=replies, follow_block='missing')
            self.assertFalse(data['previous_receipt']['last_run']['active'])
            self.assertEqual(data['last_run']['planned'], 8)
            self.assertEqual(data['commands_so_far'], {'takeover':1})
            self.assertIn('guide_error',data['tool_feedback'])
            return dict(op='close')
        settings = StoredSettings('https://example.com/v1', 'director', '')
        stopped = direct(session, settings, decide=decide)
        self.assertTrue(stopped['inputs_released'])
        self.assertEqual(session.runtime.events[-1], replies)
        self.assertEqual(len(session.runtime.events), 2)
        rows = [json.loads(line) for line in (session.directory/'events.jsonl').read_text('utf-8').splitlines()]
        self.assertEqual(sum(r['event']=='director_tool_error' for r in rows), 1)
        self.assertEqual([r['op'] for r in rows if r['event']=='command'], ['native'])

    def test_hotkey_during_api_request_releases_and_stops(self):
        session = fixture(self, director='api')
        controller = Mock(event=threading.Event())
        controller.call.side_effect = [dict(op='delegate', objective='看桥'), KeyboardInterrupt()]
        result = direct(session, Mock(model='api'), controller=controller)
        self.assertEqual(controller.call.call_count, 2)
        self.assertTrue(result['inputs_released'])
        self.assertFalse(result['active'])

    def test_quota_returns_control_after_release(self):
        session = fixture(self, director='api')
        with self.assertRaises(DirectorQuotaExhausted):
            direct(session, Mock(model='api'), decide=Mock(side_effect=DirectorQuotaExhausted()))
        self.assertTrue(session.closed)
        self.assertFalse(session.runtime.events)
