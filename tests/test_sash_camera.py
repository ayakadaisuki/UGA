import asyncio
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from uga.camera_actions import CAMERA_ACTIONS, CAMERA_NO_TURN, CAMERA_PROTOCOL
from uga.sash_camera import install_grammar, install_health, install_validation


class CameraProtocolGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ.get('UGA_SASH_ROOT', 'F:/Universal Game Agent/third_party/Lumine2/server'))
        with patch.object(sys, 'path', [str(root), *sys.path]):
            try:
                from sash.protocol import action_grammar as grammar, action_validation
            except ModuleNotFoundError as error:
                if error.name == 'sash':
                    raise unittest.SkipTest('set UGA_SASH_ROOT to Lumine2/server') from error
                raise
        cls.grammar = grammar
        cls.validation = action_validation
        cls.original_validator = action_validation.validate_action_reply
        cls.addClassCleanup(setattr, action_validation, 'validate_action_reply', cls.original_validator)
        cls.addClassCleanup(setattr, grammar, 'ActionDFA', grammar.ActionDFA)
        install_grammar(grammar)
        install_validation(action_validation)
        cls.dfa = grammar.ActionDFA(grammar.ALLOWED_KEYS)

    def test_complete_actions_and_native_validation(self):
        g = self.grammar
        for name in (*CAMERA_ACTIONS, CAMERA_NO_TURN):
            with self.subTest(name=name):
                header = f'{name} -1'
                state = self.dfa.step_marker(self.dfa.initial_state, g.AS)
                state = self.dfa.step_bytes(state, header.encode())
                for _ in range(6):
                    state = self.dfa.step_marker(state, g.SEP)
                    state = self.dfa.step_bytes(state, b'W Shift')
                end = self.dfa.step_marker(state, g.AE)
                self.assertGreaterEqual(end, 0)
                self.assertTrue(self.dfa.complete_states[end])
                self.validation.validate_action_reply(g.AS + header + (g.SEP + 'W Shift') * 6 + g.AE)
                self.assertNotIn(name, self.grammar.ALLOWED_KEYS)

    def test_compiled_table_preserves_prefixes_across_tokens(self):
        g = self.grammar
        markers = {m: i for i, m in enumerate(g.MARKERS)}
        tokens = {i: m.encode() for m, i in markers.items()}
        parts = [b'left', b'_15', b' 0', b'2', b'0 0 1', b'0 -450 1']
        start = len(tokens)
        tokens.update(enumerate(parts, start))
        table = g.compile_token_table(self.dfa, tokens, set(markers.values()), markers)
        state = table.initial_state
        for marker in (g.TS, g.TE, g.AS):
            state = table.next_state(state, markers[marker])
        partial = table.next_state(state, start)
        name = table.next_state(partial, start + 1)
        self.assertGreaterEqual(name, 0)
        wheel = table.next_state(name, start + 2)
        self.assertGreaterEqual(wheel, 0)
        self.assertGreaterEqual(table.next_state(wheel, start + 3), 0)
        self.assertEqual(table.next_state(partial, start + 4), g.INVALID)
        self.assertEqual(table.next_state(partial, start + 5), g.INVALID)

    def test_exact_code_language(self):
        g = self.grammar
        state = self.dfa.step_marker(self.dfa.initial_state, g.AS)
        for header in ('14 0 0', '0 14 0', '15 30 0', '-46 0 0', 'left_14 0',
                       'Left_15 0', 'left_15 0 0', 'left_15 0 1', 'no_turn 0 0'):
            with self.subTest(header=header):
                self.assertEqual(self.dfa.step_bytes(state, header.encode()), g.INVALID)
        incomplete = self.dfa.step_bytes(state, b'left_15')
        self.assertGreaterEqual(incomplete, 0)
        self.assertEqual(self.dfa.step_marker(incomplete, g.SEP), g.INVALID)

    def test_camera_names_are_not_legal_keyboard_tokens(self):
        g = self.grammar
        state = self.dfa.step_marker(self.dfa.initial_state, g.AS)
        state = self.dfa.step_bytes(state, b'no_turn 0')
        state = self.dfa.step_marker(state, g.SEP)
        self.assertEqual(self.dfa.step_bytes(state, b'left_15'), g.INVALID)
        with self.assertRaises(ValueError):
            self.validation.validate_action_reply(
                g.AS + 'no_turn 0' + (g.SEP + 'left_15') * 6 + g.AE)


class HealthTests(unittest.TestCase):
    def test_only_active_camera_table_advertises_capability(self):
        async def original():
            return {'action_grammar': True, 'status': 'ok'}

        route = SimpleNamespace(path='/health', endpoint=original)
        app = SimpleNamespace(routes=[route], get=lambda path: lambda fn: setattr(route, 'endpoint', fn))
        table = SimpleNamespace(metadata={'states': [['initial']]})
        executor = SimpleNamespace(action_grammar=SimpleNamespace(compiled=table))
        install_health(SimpleNamespace(app=app, health=original, _executor=executor))
        self.assertNotIn('camera_protocol', asyncio.run(route.endpoint()))
        table.metadata['states'].append(['camera', '0'])
        self.assertEqual(asyncio.run(route.endpoint())['camera_protocol'], CAMERA_PROTOCOL)
