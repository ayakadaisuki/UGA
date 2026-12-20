"""Exercise the actual, clean native parser/loop in an isolated interpreter."""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from scripts.lumine2_director import choose, director_exchange, quota_exhausted, tool
from uga.camera_actions import expand_camera_output
from uga.model_adapter import ModelAdapterError, ModelUnavailableError, parse_endpoint
from uga.stock_lumine2 import STOCK, StockLumine2, _ObservedModel, load_client


class StockTests(unittest.TestCase):
    def test_hint_preserves_image_prompt_and_raw_response(self):
        encoded = io.BytesIO()
        Image.new('RGB',(80,40)).save(encoded, 'JPEG')
        jpeg = 'data:image/jpeg;base64,'+base64.b64encode(encoded.getvalue()).decode()
        messages = [{'role':'system','content':'原始系统提示'},
                    {'role':'user','content':[{'type':'image_url','image_url':jpeg}]}]
        events = []
        model = Mock()
        model.complete.return_value = '<|action_start|>left_15 0<|action_sep|> A W<|action_end|>'
        observed = _ObservedModel(model, events.append, lambda im: {'hint':'徽标右'}, '先行走', 'file','lumine2')
        expanded = '<|action_start|>-300 0 0<|action_sep|> A W<|action_end|>'
        self.assertEqual(observed.complete(messages,observation_index=1), expanded)
        self.assertEqual(messages[0]['content'], '原始系统提示')
        self.assertEqual(messages[1]['content'],[{'type':'text','text':'本轮指令：先行走\n本帧任务方向：徽标右'},
                                                   {'type':'image_url','image_url':jpeg}])
        self.assertEqual(events[1]['raw_named_output'],model.complete.return_value)
        self.assertEqual(events[1]['expanded_output'],expanded)
        self.assertEqual(events[1]['camera_profile'],'world')

    def test_explicit_look_instruction_is_not_rewritten_into_programmed_camera_actions(self):
        encoded = io.BytesIO()
        Image.new('RGB', (32, 24)).save(encoded, 'JPEG')
        jpeg = 'data:image/jpeg;base64,' + base64.b64encode(encoded.getvalue()).decode()
        events, model = [], Mock()
        model.complete.side_effect = [
            '<|action_start|>left_15 0<|action_sep|><|action_end|>',
            '<|action_start|>no_turn 0<|action_sep|><|action_end|>',
        ]
        observed = _ObservedModel(model, events.append, None, '观察并报告转镜前后的地标', 'file', 'lumine2')
        first = [{'role': 'system', 'content': '系统'}, {'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': jpeg}]}]
        observed.complete(first, observation_index=0)
        first_text = first[1]['content'][0]['text']
        self.assertEqual(first_text, '本轮指令：观察并报告转镜前后的地标')
        self.assertNotIn('必须实际选择', first_text)

        second = [{'role': 'system', 'content': '系统'}, {'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': jpeg}]}]
        observed.complete(second, observation_index=1)
        second_text = second[1]['content'][0]['text']
        self.assertEqual(second_text, '本轮指令：观察并报告转镜前后的地标')
        self.assertNotIn('上一批已执行转镜', second_text)
        self.assertEqual(len(events), 4)

    def test_recent_receipt_is_visible_to_native_without_changing_its_reply(self):
        encoded = io.BytesIO()
        Image.new('RGB', (32,24)).save(encoded, 'JPEG')
        jpeg = 'data:image/jpeg;base64,'+base64.b64encode(encoded.getvalue()).decode()
        events, model = [], Mock()
        model.complete.return_value = '<|action_start|>no_turn 0<|action_sep|><|action_end|>'
        marker = {'hint':'任务栏72米','receipt_hint':'已执行回执 left_15，连续已执行空批 2'}
        observed = _ObservedModel(model, events.append, lambda im: marker, '找路', 'file', 'lumine2')
        messages = [{'role':'system','content':'系统'}, {'role':'user','content':[
            {'type':'image_url','image_url':jpeg}]}]
        self.assertEqual(observed.complete(messages,observation_index=4),expand_camera_output(model.complete.return_value))
        self.assertEqual(events[0]['user_text'],messages[-1]['content'][0]['text'])
        self.assertIn(marker['receipt_hint'],events[0]['user_text'])
        self.assertEqual(events[1]['raw'], model.complete.return_value)

    def test_director_tool_lists_valid_ops_and_retries_one_upstream_502(self):
        api_tool = tool()
        self.assertTrue(all(op in api_tool['function']['description']
                            for op in api_tool['function']['parameters']['properties']['op']['enum']))
        endpoint = parse_endpoint('http://127.0.0.1:3425/v1')
        with patch('scripts.lumine2_director._http_exchange',
                   side_effect=[ModelUnavailableError('model API unavailable (HTTP 502)'), b'{"ok":true}']) as send, \
             patch('scripts.lumine2_director.time.sleep') as sleep:
            self.assertEqual(director_exchange('POST', endpoint, '/v1/chat/completions', b'{}', None, 5, 1024),
                             b'{"ok":true}')
            self.assertEqual(send.call_count, 2)
            sleep.assert_called_once_with(.75)
        with patch('scripts.lumine2_director._http_exchange',
                   side_effect=ModelUnavailableError('model API unavailable (HTTP 502)')) as send:
            with self.assertRaises(ModelUnavailableError):
                director_exchange('POST', endpoint, '/v1/chat/completions', b'{}', None, 5, 1024)
            self.assertEqual(send.call_count, 2)
        with patch('scripts.lumine2_director._http_exchange',
                   side_effect=[ModelAdapterError('model request timed out'), b'{"ok":true}']) as send, \
             patch('scripts.lumine2_director.time.sleep'):
            self.assertEqual(director_exchange('POST', endpoint, '/v1/chat/completions', b'{}', None, 5, 1024),
                             b'{"ok":true}')
            self.assertEqual(send.call_count, 2)

    def test_director_request_is_nonstreaming_and_nonparallel(self):
        from types import SimpleNamespace
        from scripts.lumine2_director import LIVE_TOOL
        sent = []
        response = {'choices': [{'finish_reason': 'tool_calls', 'message': {
            'role': 'assistant', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {
                'name': 'uga_live', 'arguments': '{"op":"view"}'}}]}}]}

        def exchange(method, endpoint, path, body, api_key, timeout, maximum):
            sent.append((method, path, api_key, json.loads(body)))
            return json.dumps(response).encode('utf-8')

        settings = SimpleNamespace(base_url='http://127.0.0.1:3425/v1', model='test-model',
                                   api_key='', timeout_s=5, max_tokens=1600, enable_thinking=None)
        result = choose(settings, {'frame': 1}, Image.new('RGB', (80, 40)), None, None,
                        exchange=exchange)
        self.assertEqual(result, {'op': 'view'})
        payload = sent[0][3]
        self.assertFalse(payload['stream'])
        self.assertFalse(payload['parallel_tool_calls'])
        self.assertEqual(payload['tools'][0]['function']['name'], LIVE_TOOL['name'])

    def test_director_policy_does_not_cap_batches_or_force_actions(self):
        from scripts.lumine2_director import SYSTEM
        self.assertNotIn('steps=1', SYSTEM)
        self.assertNotIn('每次只提供一个动作块', SYSTEM)
        self.assertNotIn('本批必须实际选择', SYSTEM)
        self.assertIn('批数、按键、时长或频率上限', SYSTEM)
        self.assertIn('随时决定接管', SYSTEM)

    def test_quota_distinct_from_throttle(self):
        self.assertTrue(quota_exhausted(403, b'{"error":{"code":"insufficient_quota"}}'))
        self.assertFalse(quota_exhausted(429, b'{"error":{"code":"rate_limit"}}'))
        self.assertFalse(quota_exhausted(401, b'{"error":{"code":"invalid_key"}}'))
        self.assertFalse(quota_exhausted(429, b'{"error":{"message":"quota exceeded per minute"}}'))
        self.assertFalse(quota_exhausted(402, b'payment provider unknown'))

    @unittest.skipUnless(STOCK.is_dir() and sys.platform == 'win32', 'needs local upstream snapshot')
    def test_exact_native_loop(self):
        subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'tests.test_stock_lumine2'],
                       cwd=Path(__file__).resolve().parents[1], check=True)


def verify_loop():
    import numpy as np
    load_client()
    from lumine2_client.model.action_protocol import parse_output
    from lumine2_client.env.stop_hotkey import StopController
    game = Mock(active_keys=set(), action_duration=1/30)
    game.observe.return_value = (np.zeros((80,160,3),dtype=np.uint8), {})
    def game_factory(ref, stop):
        game.stop_event = stop
        return game
    replies = ['<|action_start|>right_15 -2<|action_sep|> W A Shift<|action_sep|> F<|action_end|>',
               '<|action_start|>no_turn 0'+6*'<|action_sep|>'+'<|action_end|>']
    with tempfile.TemporaryDirectory() as tmp, patch.object(StopController,'__enter__',return_value=None):
        events = []
        runtime = StockLumine2(None, tmp, None, game_factory=game_factory)
        runtime.run('测试',threading.Event(),events.append,replies=replies)
        expanded = [expand_camera_output(raw) for raw in replies]
        assert [c.args[0] for c in game.step.call_args_list] == [parse_output(raw)[1] for raw in expanded]
        assert [e['action_kind'] for e in events if e['event']=='receipt'] == ['movement','empty']
        decisions = [e for e in events if e['event']=='decision']
        assert [e['raw_named_output'] for e in decisions] == replies
        assert [e['expanded_output'] for e in decisions] == expanded
        assert events[-1]['inputs_released']


def verify_inflight_takeover():
    """Use upstream run_loop/StopController with a blocked model and no Windows input."""
    from contextlib import nullcontext
    import numpy as np
    from lumine2_client.env.stop_hotkey import StopController
    from uga.live_director import LiveDirector
    from uga.live_mcp import dispatch

    pending, release, returned = (threading.Event() for _ in range(3))
    games = []
    prompts = []
    def game_factory(ref, stop):
        game = Mock(active_keys=set(), action_duration=1/30, stop_event=stop)
        game.observe.return_value = (np.zeros((80,160,3),dtype=np.uint8), {})
        def check():
            if stop.is_set():
                raise KeyboardInterrupt
        game._check_stop.side_effect = check
        games.append(game)
        return game

    def blocked(messages, **kwargs):
        prompts.append((messages[0]['content'], messages[-1]['content'][0]['text']))
        pending.set()
        release.wait(5)
        returned.set()
        return '<|action_start|>left_1 0<|action_sep|> A<|action_end|>'

    client = Mock(mode='instant', timeout=5, last_request_timing=None, last_reasoning_context=None)
    client._request.return_value.json.return_value = {'reasoning':False,'camera_protocol':'uga-camera-v1'}
    client.check_server_config.return_value = {}
    client.complete.side_effect = blocked
    marker = Mock()
    marker.update.return_value = {'hint':'任务箭头左'}
    with tempfile.TemporaryDirectory() as tmp, patch.object(StopController,'__enter__',return_value=None), \
            patch('lumine2_client.model.client.make_model_client',return_value=nullcontext(client)):
        runtime = StockLumine2(None, tmp, 'http://localhost/v1', game_factory=game_factory)
        session = LiveDirector(runtime, tmp, lambda: marker)
        try:
            session.command('delegate', objective='观察草坡')
            assert pending.wait(2)
            action = '<|action_start|>no_turn 0<|action_sep|> D<|action_end|>'
            response = dispatch(session, dict(op='takeover', replies=[action]))
            assert response['transfer']['interrupted'] and response['transfer']['inputs_released']
            session.wait_for_native()
            assert not returned.is_set()
            assert not games[0].step.called and games[1].step.call_count == 1
            assert games[1].step.call_args.args[0][0][1] == ['d']
            release.set()
            assert returned.wait(1)
            assert not games[0].step.called
            status = session.status()
            assert status['director_blocks'] == 1 and status['decisions'] == 0
            assert status['executed_kinds'] == {'movement': 1} and 'native_error' not in status
            session.command('delegate', objective='观察左侧草坡', steps=1)
            session.wait_for_native()
            assert client.reset.call_count == 1
            assert prompts[0][0] == prompts[1][0]
            assert '观察草坡' in prompts[0][1] and '观察左侧草坡' in prompts[1][1]
        finally:
            release.set()
            session.close()


def verify_action_takeover():
    """Exercise stock step and release logic, replacing the OS input sink and capture only."""
    import numpy as np
    from lumine2_client.env.game_env import GeneralGameEnv, inputs
    from lumine2_client.env.stop_hotkey import StopController
    from uga.live_director import LiveDirector
    from uga.live_mcp import dispatch

    class OfflineGame(GeneralGameEnv):
        def _init_capture(self):
            self._store_frame(np.zeros((80,160,3),dtype=np.uint8))

        def reset(self):
            self._check_stop()

    down, history = threading.Event(), []
    def sink(key, pressed):
        history.append((key, pressed))
        if pressed and len(history) == 2:
            down.set()
        return True

    def factory(ref, stop):
        return OfflineGame(stop_event=stop)

    with tempfile.TemporaryDirectory() as tmp, patch.object(StopController,'__enter__',return_value=None), \
            patch.object(inputs,'set_key',side_effect=sink), patch.object(inputs,'set_mouse_button',side_effect=sink), \
            patch.object(inputs,'move_mouse',return_value=True), patch.object(inputs,'scroll',return_value=True):
        runtime = StockLumine2(None, tmp, None, game_factory=factory)
        marker = Mock()
        marker.update.return_value = {}
        session = LiveDirector(runtime, tmp, lambda: marker)
        try:
            raw = '<|action_start|>no_turn 0'+6*'<|action_sep|> W RB'+'<|action_end|>'
            dispatch(session, dict(op='native', replies=[raw]*4))
            assert down.wait(2)
            transfer = dispatch(session, dict(op='takeover'))
            session.wait_for_native()
            assert transfer['interrupted'] and transfer['inputs_released']
            assert sorted(history[:2]) == [('right',True), ('w',True)]
            assert sorted(history[2:]) == [('right',False), ('w',False)]
            assert not any(runtime.held_inputs.values())
        finally:
            session.close()


if __name__ == '__main__':
    verify_loop()
    verify_inflight_takeover()
    verify_action_takeover()
