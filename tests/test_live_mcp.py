import base64
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from tests.test_live_director import fixture
from uga.mcp_server import MCPServer


class LiveMCPTests(unittest.TestCase):
    def setUp(self):
        self.controller = Mock(session=None)
        self.controller.list_game_windows.return_value = {'windows':[{'target':'2:0x3'}]}
        self.server = MCPServer(self.controller, local_images=True)
        self.session = fixture(self)
        self.server.live.factory = Mock(return_value=self.session)

    def rpc(self, op, **kw):
        msg = dict(jsonrpc='2.0', id=5, method='tools/call',
                   params=dict(name='uga_live', arguments=dict(op=op, **kw)))
        return self.server.handle(msg)['result']

    def test_fast_capture_and_two_images(self):
        self.assertFalse(self.rpc('status')['structuredContent']['active'])
        data = self.rpc('open', task='不可使一切江河干涸', camera_profile='world')
        self.assertNotIn('isError', data)
        self.assertEqual(data['structuredContent']['guide']['step'], 'river-upper-79m-start')
        self.assertTrue(Path(data['structuredContent']['path']).is_file())
        preview = base64.b64decode(data['content'][1]['data'])
        self.assertEqual(Image.open(io.BytesIO(preview)).size, (960,540))
        self.assertEqual(self.server.live.factory.call_args.kwargs['follow_guide'], 'inexhaustible-rivers')
        self.assertEqual(self.server.live.factory.call_args.kwargs['camera_profile'], 'world')
        self.assertEqual(len(self.rpc('view', image='path')['content']), 1)
        self.assertEqual(self.rpc('status')['structuredContent']['events'], [])
        self.assertEqual(self.session.runtime.captures, 2)
        with patch('uga.quest_hud_ocr.read_quest_tracker',return_value={'distance_m':79}) as read:
            res = self.rpc('view', ocr=True, compare=True, reference_index=0)
            self.assertEqual(res['structuredContent']['quest']['distance_m'], 79)
            self.assertEqual(res['structuredContent']['second_image_reference']['source'],'historical')
            if res['structuredContent']['second_image_reference']['available']:
                self.assertEqual(len(res['content']), 3)
            read.assert_called_once()
        self.assertTrue(self.rpc('close')['structuredContent']['inputs_released'])

    def test_mcp_progress_and_hud_transitions_survive_status_cursor(self):
        self.rpc('open')
        self.rpc('view',progress_note='已看到新光线',image='none')
        status = self.rpc('status')['structuredContent']
        self.assertEqual(status['director_progress'],dict(frame=1, author='mcp',text='已看到新光线'))
        self.assertEqual(status['hud_transitions'][0]['frame'],1)
        self.assertNotIn('director_progress',self.rpc('view',progress_note='')['structuredContent'])
        self.assertFalse(self.session.runtime.events)

    def test_nonblocking_delegate_and_takeover(self):
        self.rpc('open', image='none')
        response = self.rpc('delegate', objective='看桥', image='none')['structuredContent']
        self.assertTrue(response['result']['submitted'])
        self.assertTrue(self.session.runtime.started.wait(1))
        data = self.rpc('takeover', image='none', since=0)['structuredContent']
        self.assertEqual(data['owner'], 'mcp')
        self.assertFalse(any(data['held_inputs'].values()))
        event = next(r for r in data['events'] if r['event']=='takeover')
        request = next(r for r in data['events'] if r['event']=='request')
        self.assertGreaterEqual(event['time'], request['time'])
        self.assertEqual(event['previous'], 'lumine2')
        self.assertEqual(event['owner'], 'mcp')
        self.assertTrue(data['result']['interrupted'])
        self.assertEqual(data['result']['release_ms'], event['release_ms'])
        self.assertFalse(self.rpc('takeover', image='none')['structuredContent']['result']['interrupted'])
        self.assertEqual(self.rpc('status')['structuredContent']['events'], [])

    def test_observation_failure_does_not_erase_command(self):
        self.rpc('open', image='none')
        self.session.runtime.capture = Mock(side_effect=RuntimeError('lost window'))
        data = self.rpc('native', replies=['<|action_start|>no_turn 0<|action_sep|> Space<|action_end|>'])['structuredContent']
        self.session.wait_for_native()
        self.assertTrue(data['result']['submitted'])
        self.assertIn('lost window', data['observation_error'])
        self.assertEqual(len(self.session.runtime.events), 2)

    def test_takeover_with_replies_submits_once_and_preserves_empty_slots(self):
        self.rpc('open', image='none')
        self.rpc('delegate',objective='看坡',image='none')
        self.assertTrue(self.session.runtime.started.wait(1))
        first_worker = self.session.runtime.worker
        replies = ['<|action_start|>no_turn 0<|action_sep|>W'+5*'<|action_sep|>'+'<|action_end|>']*8
        res = self.rpc('takeover', replies=replies, image='none')['structuredContent']['result']
        self.assertTrue(res['transfer']['interrupted'])
        self.assertTrue(res['transfer']['inputs_released'])
        self.assertEqual(res['model_source'], 'director')
        self.session.wait_for_native()
        self.session.runtime.unblock.set()
        first_worker.join(1)
        self.assertEqual(self.session.runtime.events[2:], [replies])
        self.assertEqual(self.session.status()['last_run']['planned'], len(replies))

    def test_no_silent_unused_replies_or_missing_fields(self):
        self.rpc('open', image='none')
        for op in ('native','delegate','teleport'):
            self.assertTrue(self.rpc(op)['isError'])
        invalid_op = self.rpc('look', image='none')
        self.assertTrue(invalid_op['isError'])
        self.assertIn("got 'look'", invalid_op['content'][0]['text'])
        self.assertTrue(self.rpc('view', replies=['raw'])['isError'])
        self.assertFalse(self.session.runtime.events)

    def test_upstream_model_receives_original_replies(self):
        self.assertTrue(self.rpc('view')['isError'])
        self.rpc('open', image='none')
        for invalid in (dict(dx=100),dict(name='left_22'),dict(name='up_90',ms=3)):
            self.assertTrue(self.rpc('camera', **invalid)['isError'])
        self.assertTrue(self.rpc('native', replies=['<|action_start|>15 0 0<|action_sep|><|action_end|>'],
                                 image='none')['isError'])
        self.assertFalse(self.session.runtime.events)
        replies = ['<|action_start|>right_15 1<|action_sep|> Space<|action_end|>']
        action = self.rpc('native', replies=replies, image='none')
        self.session.wait_for_native()
        self.assertTrue(action['structuredContent']['result']['submitted'])
        self.assertEqual(self.session.runtime.events[-1], replies)
        with self.assertRaisesRegex(RuntimeError, 'uga_live'):
            self.server._invoke('start_lumine2', {})

    def test_eof_closes_active_session_and_redirects_stdout(self):
        self.rpc('open', image='none')
        self.rpc('delegate', objective='观察', image='none')
        self.assertTrue(self.session.runtime.started.wait(1))
        output = io.StringIO()
        self.server.serve(io.StringIO('{"jsonrpc":"2.0","id":7,"method":"ping"}\n'), output)
        self.assertEqual(json.loads(output.getvalue())['id'], 7)
        self.assertTrue(self.session.closed)
        self.assertIsNone(self.server.live.session)
        self.assertFalse(any(self.session.runtime.held_inputs.values()))

    def test_multiple_windows_require_selection(self):
        self.controller.list_game_windows.return_value = {'windows':[{},{}]}
        self.assertFalse(self.rpc('open')['structuredContent']['active'])
        self.server.live.factory.assert_not_called()

    def test_no_leak_after_failed_initial_capture(self):
        self.session.runtime.capture = Mock(side_effect=ValueError('absent'))
        self.assertTrue(self.rpc('open')['isError'])
        self.assertTrue(self.session.closed)
        self.assertIsNone(self.server.live.session)
