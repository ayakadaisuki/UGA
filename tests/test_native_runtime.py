"""Official run_loop + native model client with in-memory HTTP and game endpoints."""
import json
import site
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, Mock

from uga.native_runtime import CLIENT, NativeRuntime, CAMERA_PROTOCOL
from uga.camera_actions import camera_delta

if CLIENT.is_dir() and sys.version_info[:2] == (3, 11):
    site.addsitedir(str(CLIENT / '.venv/Lib/site-packages'))
    sys.path.insert(0, str(CLIENT))


class Game:
    action_duration = 1/30
    def __init__(self):
        self.active_keys = set()
        self.steps = []

    def _release_keys(self, keys):
        self.active_keys.difference_update(keys)

    def _execute_no_op_action(self):
        self.active_keys.clear()

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt

    def reset(self):
        self._check_stop()

    def observe(self):
        import numpy as np
        return np.full((12, 16, 3), [1, 2, 3], np.uint8), {}

    def step(self, action, *, keep_inputs):
        self.steps.append(action)

    def close(self):
        self._execute_no_op_action()


@unittest.skipUnless(CLIENT.is_dir() and sys.version_info[:2] == (3, 11), 'needs adjacent Lumine2 CPython 3.11 client')
class RuntimeTests(unittest.TestCase):
    def setUp(self):
        from lumine2_client.model.client import ModelClient
        hotkey = patch('lumine2_client.env.stop_hotkey.StopController.__enter__', return_value=None)
        hotkey.start()
        self.addCleanup(hotkey.stop)
        self.game, self.events, self.requests = Game(), [], []
        self.protocol = CAMERA_PROTOCOL
        self.reset_errors = []
        self.block = None
        self.ready, self.resume = threading.Event(), threading.Event()
        self.addCleanup(self.resume.set)
        self.raw = '<|action_start|>left_15 3<|action_sep|>W F Shift LB<|action_sep|>Space<|action_end|>'
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        def model():
            client = ModelClient('http://unused/v1/chat/completions', 'Lumine2')
            client._request = self.respond
            return client
        self.runtime = NativeRuntime(self.game, model, self.temp.name, direction=lambda image: str(image.getpixel((0,0))))

    def respond(self, method, url, **kwargs):
        self.requests.append((url, kwargs.get('data')))
        if url.endswith('/reset') and self.reset_errors:
            import requests
            status, detail = self.reset_errors.pop(0)
            response = requests.Response()
            response.status_code = status
            response._content = json.dumps({'detail': detail}).encode()
            return response
        if self.block and url.endswith(self.block):
            self.ready.set()
            self.resume.wait(5)
        response = Mock(headers={})
        response.json.return_value = dict(camera_protocol=self.protocol, reasoning=False,
            force_thinking_steps=0, action_window_frames=4, max_len=4096)
        response.content = json.dumps({'choices':[{'message':{'content':self.raw}}]}).encode()
        return response

    def run_once(self):
        self.runtime.run('沿视频到桥', threading.Event(), self.events.append, max_steps=1)

    def test_native_loop_real_payload_and_receipt(self):
        self.run_once()
        payload = json.loads(self.requests[-1][1])
        prompt = payload['messages'][0]['content']
        for text in ('沿视频到桥', 'left_15'):
            self.assertIn(text, prompt)
        self.assertIn('(3, 2, 1)', payload['messages'][-1]['content'][0]['text'])
        self.assertNotIn('dx>', prompt)
        self.assertNotIn('按 200ms 间隔采样', prompt)
        self.assertIn('上一批动作执行前', prompt)
        self.assertTrue(payload['action_only'])
        self.assertTrue(payload['messages'][1]['content'][-1]['image_url'].startswith('data:image/jpeg'))
        self.assertTrue(any(url.endswith('/reset') for url,_ in self.requests))
        self.assertEqual([e['event'] for e in self.events], ['request','decision','receipt','released'])
        self.assertEqual(self.events[1]['raw'], self.raw)
        self.assertEqual(self.events[2]['action_status'], 'executed')
        self.assertEqual(self.events[2]['action_kind'], 'movement')
        self.assertTrue(self.events[-1]['inputs_released'])
        batch, = self.game.steps
        self.assertEqual(batch[0][1], ['w','f','shift','LMB'])
        self.assertEqual(batch[1][1], ['space'])
        self.assertEqual(tuple(map(sum, zip(*(s[0] for s in batch)))), (*camera_delta('left_15'),3))

    def test_each_frame_gets_its_own_direction_in_real_payload(self):
        directions = iter(('frame-one', 'frame-two'))
        self.runtime.direction = lambda image: next(directions)
        self.runtime.run('沿视频到桥', threading.Event(), self.events.append, max_steps=2)
        payloads = [json.loads(data) for url, data in self.requests
                    if url.endswith('/chat/completions') and data]
        self.assertEqual(len(payloads), 2)
        prompts = [payload['messages'][0]['content'] for payload in payloads]
        self.assertEqual(prompts[0], prompts[1])
        hints = [p['messages'][-1]['content'][0]['text'] for p in payloads]
        self.assertIn('frame-one', hints[0])
        self.assertIn('frame-two', hints[1])
        self.assertNotIn('frame-one', hints[1])
        self.assertTrue(all('沿视频到桥' in prompt for prompt in prompts))

    def test_compact_native_hint_keeps_full_evidence_out_of_prompt(self):
        marker = dict(hint='徽标81米，任务栏79米', tracker_distance_m=79, marker_distance_m=81)
        self.runtime.direction = lambda image: marker
        self.raw = '<|action_start|>no_turn 0' + '<|action_sep|>' * 6 + '<|action_end|>'
        self.run_once()
        payload = json.loads(self.requests[-1][1])
        text = payload['messages'][-1]['content'][0]['text']
        self.assertEqual(self.events[0]['marker'], marker)
        self.assertEqual(self.events[0]['user_text'], text)
        self.assertIn('任务栏79米', text)
        self.assertTrue(text.endswith('沿视频到桥'))
        self.assertNotIn('tracker_distance_m', text)
        self.assertEqual(self.events[2]['action_kind'], 'empty')

    def test_direction_can_overlap_previous_action(self):
        calls = []
        def direction(image):
            calls.append(threading.current_thread().name)
            if len(calls) == 2:
                self.assertTrue(self.ready.wait(2), 'direction blocked action dispatch')
            return '左，79 米'
        self.runtime.direction = direction
        self.game.step = lambda action, **kwargs: self.ready.set()
        self.runtime.run('桥', threading.Event(), self.events.append, max_steps=2)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(name.startswith('general-game-inference') for name in calls))
        events = [e for e in self.events if e['event'] == 'request']
        self.assertEqual([e['observation_index'] for e in events], [0, 1])
        self.assertTrue(all(e['direction_ms'] >= 0 and e['direction'] == '左，79 米' for e in events))

    def test_reset_busy_recovers_before_observation(self):
        self.reset_errors = [(409, 'Model inference slot is busy')] * 2
        self.run_once()
        self.assertEqual([e['event'] for e in self.events[:4]],
                         ['reset_busy', 'reset_busy', 'reset_recovered', 'request'])
        self.assertEqual(self.events[2]['retries'], 2)
        self.assertGreater(self.events[2]['elapsed_s'], 0)
        self.assertEqual(len(self.game.steps), 1)

    def test_takeover_cancels_busy_wait(self):
        self.reset_errors = [(409, 'Model inference slot is busy')] * 2
        stop = threading.Event()
        def emit(event):
            self.events.append(event)
            if event['event'] == 'reset_busy':
                self.runtime.interrupt()
        self.runtime.run('桥', stop, emit, max_steps=1)
        self.assertTrue(stop.is_set())
        self.assertEqual([e['event'] for e in self.events], ['reset_busy', 'released'])
        self.assertEqual(len(self.reset_errors), 1)
        self.assertFalse(self.game.steps)

    def test_other_reset_errors_propagate(self):
        for status, detail in [(409, 'Model inference slot is busy elsewhere'),
                               (503, 'Model inference slot is busy')]:
            with self.subTest(status=status):
                self.reset_errors = [(status, detail)]
                with self.assertRaisesRegex(RuntimeError, 'Server reset failed'):
                    self.run_once()
        self.assertFalse(self.game.steps)
        self.assertFalse(any(e['event'] == 'reset_busy' for e in self.events))

    def test_legacy_server_is_not_named_protocol(self):
        self.protocol = None
        with self.assertRaisesRegex(RuntimeError, CAMERA_PROTOCOL):
            self.run_once()
        self.assertFalse(self.game.steps)

    def test_takeover_during_http_and_immediate_return(self):
        self.block = '/chat/completions'
        worker = threading.Thread(target=self.run_once)
        worker.start()
        self.assertTrue(self.ready.wait(3))
        start = time.perf_counter()
        self.runtime.interrupt()
        with patch('lumine2_client.env.windows_input.set_key', return_value=True) as key:
            self.runtime.perform({'kind':'key','key':'f','ms':0})
            self.assertEqual([call.args for call in key.call_args_list], [('f',True),('f',False)])
        self.block = None
        self.run_once()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertLess(time.perf_counter()-start, 2)
        self.resume.set()
        self.assertEqual(len(self.game.steps), 1)

    def test_close_during_health_check(self):
        self.block = '/health'
        worker = threading.Thread(target=self.run_once)
        worker.start()
        self.assertTrue(self.ready.wait(3))
        start = time.perf_counter()
        self.runtime.close()
        self.assertLess(time.perf_counter()-start, 2)
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertFalse(self.game.steps)

    def test_interrupted_step_releases_keys_before_return(self):
        def step(action, **kw):
            self.game.active_keys.add('w')
            self.ready.set()
            self.game.stop_event.wait(5)
            self.game._check_stop()
        self.game.step = step
        worker = threading.Thread(target=self.run_once)
        worker.start()
        self.assertTrue(self.ready.wait(3))
        start = time.perf_counter()
        self.assertEqual(self.runtime.held_inputs['keys'], ['w'])
        self.runtime.interrupt()
        self.assertFalse(any(self.runtime.held_inputs.values()))
        self.assertLess(time.perf_counter()-start, 2)
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertIn('interrupted', [e.get('action_status') for e in self.events])

    def test_cancel_direct_press(self):
        result, cancel = [], threading.Event()
        def key(name, pressed):
            self.ready.set()
            return True
        action = dict(kind='key', key='w', ms=5000)
        with patch('lumine2_client.env.windows_input.set_key', side_effect=key) as send:
            worker = threading.Thread(target=lambda: result.append(self.runtime.perform(action, cancel=cancel)))
            worker.start()
            self.assertTrue(self.ready.wait(1))
            cancel.set()
            worker.join(1)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result[0]['status'], 'interrupted')
            self.assertFalse(any(self.runtime.held_inputs.values()))
            self.assertEqual([c.args for c in send.call_args_list], [('w',True),('w',False)])
