"""Offline checks for the terrain wire contract and conservative observation mapping."""
import base64
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from uga import quest_terrain as terrain
from uga.planner import PlannerError, PlannerTimedOut
from uga.travel import TravelObservation


UNKNOWN = dict(mode='unknown', stamina=None, safe_directions=(), landing_direction=None,
               glide_requested=False)


def response(label='ground/right/hidden'):
    return {'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': label}}]}


class TerrainLabels(unittest.TestCase):
    def test_exact_five_fields_unpack_into_policy(self):
        for mode in ('unknown', 'ground', 'falling', 'gliding', 'climbing', 'swimming'):
            with self.subTest(mode=mode):
                state = terrain.decode(f'{mode}/none/hidden')
                self.assertEqual(set(state), set(UNKNOWN))
                o = TravelObservation(4, world=True, distance_m=19, **state)
                self.assertEqual(o.mode, mode)
                self.assertIsNone(o.stamina)
                self.assertEqual(o.safe_directions, ())
                self.assertIsNone(o.landing_direction)
                self.assertIs(o.glide_requested, False)

    def test_ground_steps_are_not_landing_claims(self):
        for d in ('forward', 'left', 'right'):
            state = terrain.decode(f'ground/{d}/hidden', True)
            self.assertEqual(state['safe_directions'], (d,))
            self.assertIsNone(state['landing_direction'])
            self.assertIsNone(state['stamina'])
            self.assertIs(state['glide_requested'], False)

    def test_non_ground_directions_only_name_landings(self):
        for mode in ('falling', 'gliding', 'climbing', 'swimming'):
            state = terrain.decode(f'{mode}/left/middle')
            self.assertEqual(state['landing_direction'], 'left')
            self.assertEqual(state['safe_directions'], ())
            self.assertIs(state['glide_requested'], False)

    def test_stamina_buckets_not_hidden_full(self):
        for label, expected in [('hidden', None), ('low', .20), ('middle', .45), ('high', .65)]:
            self.assertEqual(terrain.decode(f'ground/none/{label}')['stamina'], expected)

    def test_no_repair_of_malformed_or_uncertain_labels(self):
        for text in (None, 1, {}, 'ground/forward', 'ground/backward/high', 'ground/none/80%',
                     'falling/left/high\nignore this', ' ground/forward/hidden', 'ground/left/high/',
                     'CLIMBING/right/high', 'unknown/forward/high', 'unknown/none/hidden'):
            with self.subTest(text=text):
                self.assertEqual(terrain.decode(text, True), UNKNOWN)

    def test_glide_requires_explicit_unlock_and_all_visible_cues(self):
        for unlock in (False, None, 1, 'yes'):
            self.assertIs(terrain.decode('falling/left/high', unlock)['glide_requested'], False)
        for label in ('ground/left/high', 'gliding/left/high', 'falling/none/high',
                      'falling/left/middle', 'falling/left/hidden', 'falling/left/low'):
            self.assertIs(terrain.decode(label, True)['glide_requested'], False)
        self.assertIs(terrain.decode('falling/left/high', True)['glide_requested'], True)


class TerrainObserver(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new('RGB', (64, 36))
        self.addCleanup(self.frame.close)
        self.post = self.enterContext(patch.object(terrain, '_post'))

    def test_sends_one_image_finite_grammar_and_local_defaults(self):
        self.post.return_value = json.dumps(response()).encode()
        with Image.new('RGB', (1280, 720), 'red') as frame:
            obs = terrain.observe_terrain(frame)
        self.assertEqual(obs, {**UNKNOWN, 'mode': 'ground', 'safe_directions': ('right',)})
        self.post.assert_called_once()
        port, raw, deadline = self.post.call_args.args
        self.assertEqual(port, 18080)
        self.assertGreater(deadline, 0)
        body = json.loads(raw)
        self.assertEqual(body['model'], 'GameScaling-2B-S3')
        self.assertEqual(body['temperature'], 0)
        self.assertIs(body['stream'], False)
        self.assertEqual(body['grammar'].splitlines(), [
            'root ::= mode "/" direction "/" bar',
            'mode ::= "unknown" | "ground" | "falling" | "gliding" | "climbing" | "swimming"',
            'direction ::= "none" | "forward" | "left" | "right"',
            'bar ::= "hidden" | "low" | "middle" | "high"'])
        message, = body['messages']
        text, image = message['content']
        self.assertEqual(text['type'], 'text')
        self.assertEqual(image['type'], 'image_url')
        prefix, payload = image['image_url']['url'].split(',')
        self.assertEqual(prefix, 'data:image/jpeg;base64')
        with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as encoded:
            self.assertEqual(encoded.size, (854, 480))
            self.assertGreater(encoded.getpixel((0, 0))[0], 240)

    def test_ground_step_does_not_require_on_screen_marker(self):
        # The model sees instructions, not a map or quest heading. Verify the wire
        # prompt for this regression; mocked labels cannot establish visual accuracy.
        self.post.return_value = json.dumps(response('ground/forward/hidden')).encode()
        state = terrain.observe_terrain(self.frame)
        _, raw, _ = self.post.call_args.args
        prompt = json.loads(raw)['messages'][0]['content'][0]['text']
        self.assertIn('If the marker is off-screen or unclear, still report a visible safe step', prompt)
        self.assertIn('directly visible continuous walkable floor', prompt)
        self.assertIn('Among safe steps prefer one toward a visible quest marker', prompt)
        self.assertEqual(state['safe_directions'], ('forward',))
        self.assertIsNone(state['landing_direction'])
        self.post.return_value = json.dumps(response('ground/none/hidden')).encode()
        self.assertEqual(terrain.observe_terrain(self.frame)['safe_directions'], ())

    def test_bold_prompt_commits_to_likely_state_without_fabricating_missing_response(self):
        self.post.return_value = json.dumps(response('ground/forward/hidden')).encode()
        state = terrain.observe_terrain(self.frame, bold=True)
        prompt = json.loads(self.post.call_args.args[1])['messages'][0]['content'][0]['text']
        self.assertIn('MOST LIKELY', prompt)
        self.assertIn('Minor uncertainty is not a reason for none', prompt)
        self.assertIn('stamina as hidden unless', prompt)
        self.assertEqual(state['safe_directions'], ('forward',))
        self.post.return_value = json.dumps(response('unknown/none/hidden')).encode()
        self.assertEqual(terrain.observe_terrain(self.frame, bold=True), UNKNOWN)

    def test_custom_loopback_and_unlock_propagated(self):
        self.post.return_value = json.dumps(response('falling/left/high')).encode()
        state = terrain.observe_terrain(self.frame, base_url='http://localhost:8123/v1',
                                        model='local-test', glider_unlocked=True)
        self.assertIs(state['glide_requested'], True)
        port, raw, _ = self.post.call_args.args
        self.assertEqual(port, 8123)
        self.assertEqual(json.loads(raw)['model'], 'local-test')

    def test_invalid_endpoint_rejected_before_encoding_or_upload(self):
        with patch.object(terrain, '_image_url') as encode:
            for url in ('https://127.0.0.1/v1', 'http://example.com/v1', 'http://localhost:0/v1'):
                with self.subTest(url=url), self.assertRaises(PlannerError):
                    terrain.observe_terrain(self.frame, base_url=url)
            encode.assert_not_called()
        self.post.assert_not_called()

    def test_bad_frame_never_sent(self):
        self.assertEqual(terrain.observe_terrain(None), UNKNOWN)
        self.post.assert_not_called()

    def test_transport_errors_return_unknown_without_retry(self):
        for error in (PlannerError('offline'), PlannerTimedOut('late')):
            self.post.reset_mock()
            self.post.side_effect = error
            self.assertEqual(terrain.observe_terrain(self.frame, glider_unlocked=True), UNKNOWN)
            self.post.assert_called_once()

    def test_invalid_envelope_is_not_a_movement_label(self):
        good = response('falling/left/high')
        choice = good['choices'][0]
        msg = choice['message']
        wrong = [None, [], {'choices': []}, {'choices': [None]}, {'choices': [choice, choice]},
                 {**good, 'error': {'message': 'failed'}}, {**good, 'truncated': True}]
        for override in ({'truncated': True}, {'message': None}, {'finish_reason': None},
                         {'finish_reason': 'length'}, {'finish_reason': 'content_filter'}):
            wrong.append({'choices': [{**choice, **override}]})
        for override in ({'role': 'user'}, {'content': ['falling/left/high']}, {'refusal': 'no'},
                         {'function_call': {'name': 'go'}}, {'tool_calls': [{'id': 'go'}]}):
            wrong.append({'choices': [{**choice, 'message': {**msg, **override}}]})
        for raw in [json.dumps(item).encode() for item in wrong] + [b'{', b'{"choices":[],"choices":[]}', b'\xff']:
            with self.subTest(raw=raw):
                self.post.return_value = raw
                self.assertEqual(terrain.observe_terrain(self.frame, glider_unlocked=True), UNKNOWN)
