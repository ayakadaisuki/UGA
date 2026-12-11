"""Offline wire-contract tests for GameScaling: mock HTTP, synthetic images, no input backend."""
import base64
import hashlib
import io
import json
import unittest
from unittest.mock import patch

try:
    from PIL import Image
except ImportError:
    Image = None

from uga.gs_client import GameScalingClient, GameScalingError, build_system_prompt
from uga.gs_protocol import Chunk, parse_action
from uga.planner import PlannerError, PlannerTimedOut

# Archived Windows preflight content, returned with HTTP 200 and finish_reason=stop.
STRIPPED = '<|action_start|>254 51 0 ; LB S ; S ; LB S ; LB S ; LB S ; LB S'
ACTION = '<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>'
PREFILL = '<think>\n\n</think>'
PRIVATE = 'do-not-log-this-private-sentinel'


def payload(text=ACTION, finish='stop', **message):
    return {'choices': [{'message': {'role': 'assistant', 'content': text, **message},
                         'finish_reason': finish}], 'usage': {'completion_tokens': 37}}


def wire(obj):
    return json.dumps(obj, ensure_ascii=False).encode()


class ConfigurationTests(unittest.TestCase):
    def test_prompt_fingerprint_matches_pinned_template(self):
        # Golden digest of prompts/system_prompt_template.txt at 8eb4789 with
        # substitutions: Test Game, "Use the path.", three ordered control lines.
        prompt = build_system_prompt('Test Game', rules='  Use the path.\n',
                                     key_bindings={'LMB': 'Select', 'W': 'Walk'})
        self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(),
                         '977d3362ebfa5b967994c7c9cbf3f799a5bbda6710a11bee600e599a0dadeaf5')
        no_keys = build_system_prompt('Sample', mouse_aim=False)
        self.assertNotIn('**Game Rules**', no_keys)
        self.assertNotIn('**Common Keys', no_keys)
        self.assertIn('**Output Format**', no_keys)

    def test_endpoints_and_parameter_bounds_fail_before_post(self):
        with patch('uga.gs_client._post') as post:
            for address in ['https://127.0.0.1', 'http://example.org/v1', 'http://127.1',
                            'http://localhost@evil.invalid/v1', 'http://127.0.0.1/v1?q=x',
                            'http://127.0.0.1:65536/v1', 'http://[::1]/v1', '/v1']:
                with self.subTest(address=address), self.assertRaises(GameScalingError):
                    GameScalingClient('phase', base_url=address)
            for field, val in [('system_prompt', ''), ('model', '  '), ('history_len', -1),
                               ('history_len', 6), ('history_len', True), ('image_size', (0, 1)),
                               ('image_size', (4000, 4000)), ('max_tokens', False), ('max_tokens', 2049),
                               ('timeout_s', 0), ('timeout_s', float('inf')), ('reasoning', 1),
                               ('temperature', float('nan'))]:
                with self.subTest(field=field, val=val), self.assertRaises(GameScalingError):
                    GameScalingClient(**{'system_prompt': 'phase', field: val})
        post.assert_not_called()


@unittest.skipIf(Image is None, 'Pillow is needed for image serialization tests')
class LocalClientTests(unittest.TestCase):
    def setUp(self):
        # Known image, no desktop capture or external service. Patch the narrow
        # bounded transport; its no-DNS/proxy/redirect/socket tests live in test_planner.
        self.image = Image.new('RGBA', (72, 48), (230, 45, 80, 75))
        stub = patch('uga.gs_client._post', return_value=wire(payload()))
        self.post = stub.start()
        self.addCleanup(stub.stop)

    def body(self, index=-1):
        return json.loads(self.post.call_args_list[index].args[1])

    def test_exact_body_image_and_custom_system_prompt(self):
        src = io.BytesIO()
        self.image.save(src, format='PNG')
        client = GameScalingClient('Minecraft\nphase: explore', image_size=(854, 480),
                                   base_url='http://localhost:18080/v1/', temperature=0, max_tokens=128)
        self.post.return_value = wire(payload(PREFILL + '\n\n' + ACTION))
        decision = client.act(src.getvalue())
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(self.post.call_args.args[::2], (18080, 20))
        body = self.body()
        messages = body.pop('messages')
        self.assertEqual(body, {'model': 'GameScaling-2B-S3', 'temperature': 0, 'max_tokens': 128,
                                'continue_final_message': True, 'add_generation_prompt': False,
                                'skip_special_tokens': False})  # no action-end stop, tools, JSON schema or auth
        self.assertEqual([m['role'] for m in messages], ['system', 'user', 'assistant'])
        self.assertEqual(messages[0]['content'], 'Minecraft\nphase: explore')
        self.assertEqual(messages[2]['content'], PREFILL)
        parts = messages[1]['content']
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0], {'type': 'text', 'text': 'current game screen'})
        self.assertEqual(parts[1]['type'], 'image_url')
        mime, data = parts[1]['image_url']['url'].split(',')
        self.assertEqual(mime, 'data:image/jpeg;base64')
        expected = io.BytesIO()
        self.image.resize((854, 480), Image.Resampling.BILINEAR).convert('RGB').save(expected, 'JPEG', quality=90)
        self.assertEqual(base64.b64decode(data, validate=True), expected.getvalue())
        self.assertEqual(decision.chunk.history_text, ACTION)
        self.assertEqual(decision.finish_reason, 'stop')
        self.assertEqual(decision.completion_tokens, 37)
        self.assertIsNone(decision.error)

    def test_bad_images_rejected_before_http(self):
        client = GameScalingClient('phase')
        for image in [b'not a PNG', 'https://not-a-frame.invalid', Image.new('RGB', (5000, 1))]:
            with self.subTest(typ=type(image)), self.assertRaises(GameScalingError):
                client.act(image)
        self.post.assert_not_called()

    def test_closed_unclosed_and_separately_returned_reasoning(self):
        # Some servers return a continuation and others render the whole response.
        client = GameScalingClient('phase', reasoning=True)
        cases = [(PRIVATE + '</think>\n\n' + ACTION, True), ('<think>' + PRIVATE + '</think>' + ACTION, True),
                 (ACTION, True), ('<think>' + PRIVATE + ACTION, False), (PRIVATE + ACTION, False)]
        for text, ok in cases:
            with self.subTest(ok=ok):
                self.post.return_value = wire(payload(text, reasoning_content=PRIVATE))
                decision = client.act(self.image)
                self.assertEqual(self.body()['messages'][-1]['content'], '<think>')
                self.assertEqual(decision.chunk is not None, ok)
                self.assertNotIn(PRIVATE, repr(decision))
                self.assertNotIn(PRIVATE, json.dumps(decision.trace()))

    def test_does_not_restore_markers_or_assume_stop_is_complete(self):
        client = GameScalingClient('phase')
        for text in [STRIPPED, ACTION.removeprefix('<|action_start|>'), ACTION + ACTION,
                     ACTION.removeprefix('<|action_start|>').removesuffix('<|action_end|>'),
                     PREFILL + STRIPPED, '<think>' + ACTION, PRIVATE + ACTION]:
            with self.subTest(text=text):
                self.post.return_value = wire(payload(text, 'stop'))
                d = client.act(self.image)
                self.assertEqual((d.chunk, d.error, d.finish_reason), (None, 'invalid_action', 'stop'))
                self.assertIsNone(d.trace()['action'])
                with self.assertRaises(GameScalingError):
                    client.remember(d)

    def test_truncated_or_invalid_transport_metadata_cannot_release_chunk(self):
        client = GameScalingClient('phase')
        bad = [payload(finish=why) for why in ('length', 'tool_calls', 'content_filter', None, PRIVATE)]
        bad.extend([dict(payload(), truncated=True), {'error': PRIVATE, **payload()},
                    {'choices': payload()['choices'] * 2}, {}, [], dict(payload(), usage={'completion_tokens': True}),
                    payload(tool_calls=[{'type': 'function'}]), payload(function_call={'name': PRIVATE}),
                    payload(refusal=PRIVATE), payload(role='tool'), payload(text=[{'text': ACTION}])])
        truncated_choice = payload()
        truncated_choice['choices'][0]['truncated'] = True
        for raw in [b'\xff', b'{"choices":[],"choices":[]}', *map(wire, [*bad, truncated_choice])]:
            with self.subTest(raw=raw[:60]):
                self.post.return_value = raw
                decision = client.act(self.image)
                self.assertIsNone(decision.chunk)
                self.assertIsNotNone(decision.error)
                self.assertNotIn(PRIVATE, json.dumps(decision.trace()))

    def test_only_committed_pairs_in_order_and_bounded(self):
        client = GameScalingClient('phase1', history_len=2)
        old_urls, old_actions = [], []
        for i in range(4):
            action = ACTION.replace('0 0 0', f'{i} 0 0')
            self.post.return_value = wire(payload(f'<think>{PRIVATE}</think>{action}'))
            frame = Image.new('RGB', (22+i, 20), (255, i, 20))
            d = client.act(frame)
            self.assertEqual(d.chunk.history_text, action)
            msg = self.body()['messages']
            self.assertEqual([m['content'][1]['image_url']['url'] for m in msg[1:-2:2]], old_urls[-2:])
            self.assertEqual([m['content'] for m in msg[2:-2:2]], old_actions[-2:])
            self.assertNotIn(PRIVATE, json.dumps(msg))
            old_urls.append(msg[-2]['content'][1]['image_url']['url'])
            old_actions.append(action)
            client.remember(d)
            with self.assertRaises(GameScalingError):  # no double commit
                client.remember(d)
        client.reset(system_prompt='phase2')
        client.act(self.image)
        self.assertEqual([m['role'] for m in self.body()['messages']], ['system', 'user', 'assistant'])
        self.assertEqual(self.body()['messages'][0]['content'], 'phase2')

    def test_no_pending_reuse_or_implicit_memory_after_failure(self):
        client = GameScalingClient('phase')
        ignored = client.act(self.image)  # proposed but never sent
        current = client.act(self.image)
        self.assertEqual(len(self.body()['messages']), 3)
        outsider = GameScalingClient('phase')
        with self.assertRaises(GameScalingError):
            client.remember(ignored)
        with self.assertRaises(GameScalingError):
            outsider.remember(current)
        self.post.side_effect = PlannerTimedOut('local planner request timed out')
        with self.assertRaises(GameScalingError):
            client.act(self.image)
        self.assertEqual(self.post.call_count, 3)  # no automatic retry
        with self.assertRaises(GameScalingError):
            client.remember(current)
        self.post.side_effect = None
        current = client.act(self.image)
        client.reset()
        with self.assertRaises(GameScalingError):
            client.remember(current)
        self.post.side_effect = PlannerError('local planner returned HTTP 302; redirects are not followed')
        with self.assertRaisesRegex(GameScalingError, '302'):
            client.act(self.image)

    def test_constrained_ablation_requires_bounded_distinct_choices_and_noop(self):
        noop = Chunk(0, 0, 0, ((),) * 6)
        move = parse_action(ACTION)
        for choices in [(), (move,), (noop, noop), (move, Chunk(1, 0, 0, ((),)*6)),
                        (noop, PRIVATE), [noop, move], tuple(Chunk(i, 0, 0, ((),)*6) for i in range(33))]:
            with self.subTest(choices=choices), self.assertRaises(GameScalingError):
                GameScalingClient('phase', action_choices=choices)
        self.post.assert_not_called()

    def test_explicit_literal_grammar_and_independent_membership_check(self):
        noop = Chunk(0, 0, 0, ((),) * 6)
        slot2 = Chunk(0, 0, 0, (('two',),) + ((),)*5)
        slot3 = Chunk(0, 0, 0, (('three',),) + ((),)*5)
        options = (slot3, noop, slot2)
        client = GameScalingClient('phase', action_choices=options)
        for option in options:
            self.post.return_value = wire(payload(PREFILL + '\n\n' + option.history_text))
            self.assertEqual(client.act(self.image).chunk, option)
        grammar = self.body()['grammar']
        self.assertEqual(grammar.splitlines()[1], 'action ::= ' + ' | '.join(json.dumps(o.history_text) for o in options))
        self.assertNotIn('stop', self.body())
        self.post.return_value = wire(payload(ACTION))  # valid, but a server ignoring GBNF returned an unlisted chunk
        rejected = client.act(self.image)
        self.assertEqual((rejected.chunk, rejected.error), (None, 'outside_action_choices'))
        with self.assertRaises(GameScalingError):
            client.remember(rejected)
        self.assertEqual(self.post.call_count, 4)  # no retry or fallback

    def test_horizontal_camera_only_choices_are_strict_and_noop_free(self):
        left = Chunk(-120, 0, 0, ((),) * 6)
        right = Chunk(120, 0, 0, ((),) * 6)
        noop = Chunk(0, 0, 0, ((),) * 6)
        client = GameScalingClient('phase', action_choices=(left, right),
                                   horizontal_camera_only=True)
        self.post.return_value = wire(payload(PREFILL + '\n\n' + right.history_text))
        self.assertEqual(client.act(self.image).chunk, right)
        grammar = self.body()['grammar']
        self.assertEqual(grammar.splitlines()[1], 'action ::= ' +
                         ' | '.join(json.dumps(c.history_text) for c in (left, right)))

        # Runtime choice replacement retains strict mode rather than silently
        # re-enabling the ordinary no-op-compatible grammar.
        with self.assertRaises(GameScalingError):
            client.set_action_choices((left, noop))

    def test_horizontal_camera_only_rejects_non_scan_alternatives(self):
        left = Chunk(-120, 0, 0, ((),) * 6)
        noop = Chunk(0, 0, 0, ((),) * 6)
        invalid = [
            (noop, Chunk(120, 0, 0, ((),) * 6)),
            (Chunk(0, 1, 0, ((),) * 6), left),
            (Chunk(120, 0, 1, ((),) * 6), left),
            (Chunk(120, 0, 0, (('W',),) + ((),) * 5), left),
            (Chunk(501, 0, 0, ((),) * 6), left),
        ]
        for choices in invalid:
            with self.subTest(choices=choices), self.assertRaises(GameScalingError):
                GameScalingClient('phase', action_choices=choices,
                                  horizontal_camera_only=True)
        with self.assertRaises(GameScalingError):
            GameScalingClient('phase', horizontal_camera_only=True)
        self.post.assert_not_called()

    def test_default_choice_mode_still_requires_a_noop(self):
        left = Chunk(-120, 0, 0, ((),) * 6)
        right = Chunk(120, 0, 0, ((),) * 6)
        with self.assertRaisesRegex(GameScalingError, 'no-op'):
            GameScalingClient('phase', action_choices=(left, right))
        noop = Chunk(0, 0, 0, ((),) * 6)
        client = GameScalingClient('phase', action_choices=(left, right, noop))
        self.assertIn(json.dumps(noop.history_text), self._grammar_line(client))

    @staticmethod
    def _grammar_line(client):
        return client._grammar.splitlines()[1]

    def test_history_len_zero_retains_no_pairs(self):
        client = GameScalingClient('phase', history_len=0)
        client.remember(client.act(self.image))
        client.act(self.image)
        self.assertEqual(len(self.body()['messages']), 3)


if __name__ == '__main__':
    unittest.main()
