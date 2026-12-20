"""Launch the original SASH server with UGA's camera vocabulary.

Put UGA and Lumine2/server on PYTHONPATH and replace ``python -m sash.server``
with ``python -m uga.sash_camera``. Keep the same model, CLI and environment.
All changes are local to the server process and its spawned Python workers.
"""
from __future__ import annotations

from .camera_actions import CAMERA_ACTIONS, CAMERA_NO_TURN, CAMERA_PROTOCOL, camera_validation_output


def install_grammar(grammar):
    """Compile literal camera names into SASH's byte DFA and GPU tables."""
    if getattr(grammar.ActionDFA, 'camera_protocol', None) == CAMERA_PROTOCOL:
        return
    words = {f'{name} ' for name in (*CAMERA_ACTIONS, CAMERA_NO_TURN)}
    prefixes = {word[:i] for word in words for i in range(len(word))}

    class CameraActionDFA(grammar.ActionDFA):
        camera_protocol = CAMERA_PROTOCOL

        def __init__(self, allowed_keys, policy=None):
            # Keep the upstream keyboard trie unchanged. Add camera bytes only
            # to the DFA alphabet, then rebuild its automaton before tokenization.
            super().__init__(allowed_keys, policy or grammar.GrammarPolicy())
            alphabet = set(self.alphabet)
            for word in words:
                alphabet.update(word.encode('ascii'))
            self.alphabet = frozenset(alphabet)
            self.states, self._ids = [], {}
            self.initial_state = self._intern(('initial',))
            self.thought_state = self._intern(('thought',))
            self.expect_action_state = self._intern(('expect_action',))
            self.byte_edges, self.marker_edges = [], []
            index = 0
            while index < len(self.states):
                state = self.states[index]
                byte_edges = {}
                for byte in sorted(self.alphabet):
                    target = self._next_byte_state(state, byte)
                    if target is not None:
                        byte_edges[byte] = self._intern(target)
                marker_edges = {marker: self._intern(target)
                                for marker, target in self._next_marker_states(state).items()}
                self.byte_edges.append(byte_edges)
                self.marker_edges.append(marker_edges)
                index += 1
            self.reasoning_states = grammar.np.array(
                [state[0] == 'thought' for state in self.states], dtype=grammar.np.bool_)
            self.action_states = grammar.np.array(
                [state[0] not in ('initial', 'thought') for state in self.states], dtype=grammar.np.bool_)
            self.complete_states = grammar.np.array(
                [state[0] in ('done', 'closed', 'tail') for state in self.states], dtype=grammar.np.bool_)

        def _next_byte_state(self, state, byte):
            # A named camera ID plus its trailing separator enters SASH's
            # ordinary integer parser at the wheel field. Numeric dx/dy headers
            # are not legal under this protocol.
            if state == ('number_start', 0, 0) or state[0] == 'camera':
                prefix = state[1] if state[0] == 'camera' else ''
                candidate = prefix + chr(byte)
                if candidate in words:
                    return ('number_start', 2, self._space(0))
                if candidate in prefixes:
                    return ('camera', candidate)
                return None
            return super()._next_byte_state(state, byte)

    # build_from_tokenizer resolves ActionDFA via this module at compile time.
    grammar.ActionDFA = CameraActionDFA


def install_validation(action_validation):
    """Keep SASH's key/wheel/envelope checks while validating named headers."""
    original = action_validation.validate_action_reply

    def validate_action_reply(reply, *, max_mouse_delta=None, max_wheel_delta=None):
        marker = action_validation.IM_END
        ending = marker if reply.endswith(marker) else ''
        body = reply[:-len(ending)] if ending else reply
        normalized = camera_validation_output(body) + ending
        options = {}
        if max_mouse_delta is not None:
            options['max_mouse_delta'] = max_mouse_delta
        if max_wheel_delta is not None:
            options['max_wheel_delta'] = max_wheel_delta
        return original(normalized, **options)

    action_validation.validate_action_reply = validate_action_reply


def install_health(server):
    """Publish capability only if the active device table has camera states."""
    app = server.app
    original = server.health
    route = next(r for r in app.routes if r.path == '/health' and r.endpoint is original)
    app.routes.remove(route)

    @app.get('/health')
    async def health():
        report = await original()
        device = getattr(server._executor, 'action_grammar', None)
        table = getattr(device, 'compiled', None)
        states = getattr(table, 'metadata', {}).get('states', ())
        if report.get('action_grammar') and any(s[0] == 'camera' for s in states):
            report['camera_protocol'] = CAMERA_PROTOCOL
        return report


def _configure():
    from sash.protocol import action_grammar, action_validation
    install_grammar(action_grammar)
    install_validation(action_validation)


def main():
    _configure()
    from sash import server
    install_health(server)
    server.main()


if __name__ == '__main__':
    main()
elif __name__ == '__mp_main__':  # SASH TP2 uses multiprocessing spawn.
    _configure()
