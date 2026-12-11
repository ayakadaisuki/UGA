"""Adapter tests: tool calls become bounded steps, nothing else gets through."""
import json
from unittest import TestCase

from PIL import Image

from uga.policy_openai import ChatPolicy, RemoteConfig

FRAME = Image.new('RGB', (1280, 720), (30, 40, 50))


def reply(*calls, content=None):
    return {'choices': [{'message': {
        'content': content,
        'tool_calls': [{'function': {'name': name, 'arguments': args}} for name, args in calls],
    }}]}


def policy(payload, *, sent=None):
    def transport(url, body, timeout):
        if sent is not None:
            sent.append((url, json.loads(body), timeout))
        return json.dumps(payload).encode('utf-8')
    return ChatPolicy(RemoteConfig(api_key='k'), transport=transport)


class TranslationTests(TestCase):
    def test_walk_becomes_one_hold(self):
        out = policy(reply(('uga_walk', '{"keys":["W","D"],"ms":600}')))(FRAME, 'brief')
        self.assertFalse(out.done)
        self.assertEqual(len(out.steps), 1)
        self.assertEqual(out.steps[0].op, 'hold')
        self.assertEqual(out.steps[0].keys, ('W', 'D'))
        self.assertEqual(out.steps[0].ms, 600)

    def test_interact_expands_to_press_and_settle(self):
        out = policy(reply(('uga_interact', '{}')))(FRAME, 'brief')
        self.assertEqual([s.op for s in out.steps], ['tap', 'wait'])

    def test_done_is_reported_separately_from_steps(self):
        out = policy(reply(('uga_done', '{"reason":"chest opened"}')))(FRAME, 'brief')
        self.assertTrue(out.done)
        self.assertEqual(out.steps, ())
        self.assertIn('chest opened', out.note)

    def test_several_calls_merge_in_order(self):
        out = policy(reply(('uga_look', '{"dx":-120}'), ('uga_walk', '{"keys":["W"],"ms":300}')))(FRAME, 'b')
        self.assertEqual([s.op for s in out.steps], ['look', 'hold'])

    def test_observe_and_teleport_do_not_produce_input(self):
        out = policy(reply(('uga_observe', '{}'), ('uga_teleport', '{"anchor":"dock"}')))(FRAME, 'b')
        self.assertEqual(out.steps, ())


class RejectionTests(TestCase):
    def test_bad_json_arguments_are_noted_not_raised(self):
        out = policy(reply(('uga_walk', '{not json')))(FRAME, 'b')
        self.assertEqual(out.steps, ())
        self.assertIn('bad arguments', out.note)

    def test_illegal_step_is_dropped_with_a_reason(self):
        out = policy(reply(('uga_macro', '{"steps":[{"op":"look","dx":0,"dy":0}]}')))(FRAME, 'b')
        self.assertEqual(out.steps, ())
        self.assertIn('rejected step', out.note)

    def test_plain_text_answer_is_kept_as_a_note_only(self):
        out = policy(reply(content='I think we should go left'))(FRAME, 'b')
        self.assertEqual(out.steps, ())
        self.assertIn('go left', out.note)


class ActionBlockTests(TestCase):
    """GameScaling checkpoints answer with an action block, not a tool call."""

    def policy(self, content, sent=None):
        payload = {'choices': [{'message': {'content': content}}]}

        def transport(url, body, timeout):
            if sent is not None:
                sent.append(json.loads(body))
            return json.dumps(payload).encode('utf-8')
        return ChatPolicy(RemoteConfig(protocol='action'), transport=transport)

    def test_block_becomes_one_chunk_step(self):
        out = self.policy('<|action_start|>-30 12 0 ; W ; W ; W ; W ; W ; W<|action_end|>')(FRAME, 'b')
        self.assertFalse(out.done)
        self.assertEqual(len(out.steps), 1)
        self.assertEqual(out.steps[0].op, 'chunk')
        self.assertTrue(out.steps[0].chunk.steps)

    def test_empty_block_is_not_a_step(self):
        out = self.policy('<|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>')(FRAME, 'b')
        self.assertEqual(out.steps, ())
        self.assertIn('no-op', out.note)

    def test_malformed_block_is_reported(self):
        out = self.policy('I would walk forward')(FRAME, 'b')
        self.assertEqual(out.steps, ())
        self.assertIn('unparsed', out.note)

    def test_request_uses_the_action_protocol_fields(self):
        sent = []
        self.policy('<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>', sent=sent)(FRAME, 'STEP 2/5')
        body = sent[0]
        self.assertFalse(body['skip_special_tokens'])
        self.assertTrue(body['continue_final_message'])
        self.assertFalse(body['add_generation_prompt'])
        self.assertEqual(body['messages'][2]['content'], '<think>\n\n</think>')
        self.assertIn('STEP 2/5', body['messages'][1]['content'][0]['text'])
        self.assertEqual(body['messages'][1]['content'][1]['type'], 'image_url')


class RequestTests(TestCase):
    def test_request_carries_tools_image_and_brief(self):
        sent = []
        policy(reply(('uga_walk', '{"keys":["W"],"ms":200}')), sent=sent)(FRAME, 'STEP 3/5 — GOTO')
        url, body, _ = sent[0]
        self.assertTrue(url.endswith('/chat/completions'))
        self.assertEqual(len(body['tools']), 10)
        self.assertEqual(body['tool_choice'], 'auto')
        parts = body['messages'][1]['content']
        self.assertEqual(parts[0]['type'], 'image_url')
        self.assertTrue(parts[0]['image_url']['url'].startswith('data:image/jpeg;base64,'))
        self.assertIn('STEP 3/5', parts[1]['text'])

    def test_noninteractive_allowed_tools_are_filtered_from_the_request(self):
        sent = []
        config = RemoteConfig(allowed_tools=('uga_observe', 'uga_walk', 'uga_look', 'uga_done'))
        policy = ChatPolicy(config, transport=lambda url, body, timeout:
                            sent.append(json.loads(body)) or
                            json.dumps(reply(('uga_walk', '{"keys":["W"],"ms":200}'))).encode())
        policy(FRAME, 'movement only')
        names = {tool['function']['name'] for tool in sent[0]['tools']}
        self.assertEqual(names, {'uga_observe', 'uga_walk', 'uga_look', 'uga_done'})
        self.assertNotIn('uga_interact', names)
        self.assertNotIn('uga_macro', names)

    def test_image_is_downscaled_to_the_configured_size(self):
        sent = []
        big = Image.new('RGB', (1920, 1080))
        policy(reply(content='ok'), sent=sent)(big, 'b')
        self.assertEqual(sent[0][1]['messages'][1]['content'][0]['type'], 'image_url')
