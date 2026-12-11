"""Adapter: any OpenAI-compatible chat model as the decision layer.

The route document says *what* to do; :mod:`uga.executor` says *how*. This
module is the third piece -- it lets a vision-capable chat model pick the verbs,
so the project no longer has to own the policy.

Any endpoint that speaks ``/chat/completions`` with tools works: a local
llama.cpp server, a hosted frontier model, or a community checkpoint. The model
never receives a keyboard; it receives the route brief and the frame, and the
returned tool calls are translated into bounded steps.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import dataclass

from .abilities import MacroError, parse_step
from .executor import PolicyReply, tool_schemas
from .guide import GuideError

SYSTEM = (
    "You operate one character in a 3D action game through a fixed set of verbs. "
    "You cannot type arbitrary keys, you cannot see the future, and you cannot "
    "move the character by describing it: you must call exactly one verb per turn. "
    "Before every action, decide from the current frame whether the route step is "
    "already complete. Prefer many small corrections over one large move. If a cue "
    "is not visible, turn the camera (uga_look) instead of walking blindly. Never "
    "claim completion you cannot see on screen."
)


@dataclass(frozen=True, slots=True)
class RemoteConfig:
    base_url: str = 'http://127.0.0.1:18081/v1'
    model: str = 'GameScaling-9B-S3'
    api_key: str = ''
    image_size: tuple[int, int] | None = (1280, 720)
    timeout_s: float = 120
    max_tokens: int = 512
    temperature: float = 0.2
    # 'tools'  : the model answers with function calls (hosted VLMs)
    # 'action' : the model answers with a GameScaling 200 ms action block
    protocol: str = 'tools'
    system: str = ''
    allowed_tools: tuple[str, ...] | None = None


def _image_part(frame, size) -> dict:
    import PIL.Image
    img = frame.convert('RGB')
    if size is not None:
        img = img.copy()
        img.thumbnail(size)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}'}}


def _steps_for(name: str, args: dict) -> tuple[list[dict], bool]:
    """Translate one tool call into primitives. Returns (steps, done)."""
    if name == 'uga_walk':
        pace_ms = {'tap': 60, 'short': 200, 'medium': 500, 'long': 1_000, 'extended': 2_000}
        ms = args.get('ms', pace_ms.get(args.get('pace'), 400))
        return [{'op': 'hold', 'keys': list(args.get('keys') or []), 'ms': ms}], False
    if name == 'uga_look':
        return [{'op': 'look', 'dx': int(args.get('dx', 0)), 'dy': int(args.get('dy', 0))}], False
    if name == 'uga_interact':
        return [{'op': 'tap', 'keys': ['F']}, {'op': 'wait', 'ms': 600}], False
    if name == 'uga_macro':
        steps = args.get('steps')
        return (list(steps) if isinstance(steps, list) else []), False
    if name == 'uga_done':
        return [], True
    # uga_observe / uga_teleport: the runner already solved or owns these.
    return [], False


class ChatPolicy:
    """A ``policy`` callable for :class:`uga.executor.Executor`."""

    def __init__(self, config: RemoteConfig | None = None, *, transport=None):
        self.config = config or RemoteConfig()
        self.transport = transport or self._post
        self.last_raw: dict | None = None

    def _post(self, url: str, payload: bytes, timeout: float) -> bytes:
        request = urllib.request.Request(url, data=payload, method='POST')
        request.add_header('Content-Type', 'application/json')
        if self.config.api_key:
            request.add_header('Authorization', 'Bearer ' + self.config.api_key)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()

    def __call__(self, frame, brief: str) -> PolicyReply:
        if self.config.protocol == 'action':
            return self._call_action(frame, brief)
        return self._call_tools(frame, brief)

    def _call_action(self, frame, brief: str) -> PolicyReply:
        """Ask a GameScaling checkpoint for one 200 ms action block.

        Such a checkpoint has no notion of tool calls and no notion of "done":
        it emits keys for this frame. Completion is therefore decided by the
        executor's own criterion, never by the model's opinion.
        """
        from .abilities import Step
        from .gs_client import _image_url, _user_turn, build_system_prompt
        from .gs_protocol import ProtocolError, parse_action
        from .gs_pilot import FREE_KEYS, FREE_RULES, is_no_op

        system = self.config.system or build_system_prompt(
            'Genshin Impact', rules=FREE_RULES, key_bindings=FREE_KEYS, mouse_aim=True)
        turn = _user_turn(_image_url(frame, self.config.image_size))
        turn['content'][0]['text'] = brief + '\n' + turn['content'][0]['text']
        body = {'model': self.config.model,
                'messages': [{'role': 'system', 'content': system}, turn,
                             {'role': 'assistant', 'content': '<think>\n\n</think>'}],
                'temperature': max(1.0, self.config.temperature),   # the protocol samples at 1.0
                'max_tokens': self.config.max_tokens,
                'skip_special_tokens': False, 'continue_final_message': True,
                'add_generation_prompt': False}
        raw = self.transport(self.config.base_url.rstrip('/') + '/chat/completions',
                             json.dumps(body, separators=(',', ':')).encode('utf-8'),
                             self.config.timeout_s)
        message = json.loads(raw)['choices'][0]['message']
        self.last_raw = message
        text = message.get('content') or ''
        try:
            chunk = parse_action(text)
        except ProtocolError as exc:
            return PolicyReply(note=f'unparsed action block: {exc}')
        if is_no_op(chunk):
            return PolicyReply(note='model returned a no-op block')
        return PolicyReply(steps=(Step('chunk', chunk=chunk),), note='action block')

    def _call_tools(self, frame, brief: str) -> PolicyReply:
        tools = tool_schemas()
        if self.config.allowed_tools is not None:
            allowed = set(self.config.allowed_tools)
            known = {entry['function']['name'] for entry in tools}
            unknown = allowed - known
            if unknown:
                raise ValueError(f'unknown allowed tool: {sorted(unknown)[0]}')
            tools = [entry for entry in tools if entry['function']['name'] in allowed]
        body = {
            'model': self.config.model,
            'messages': [
                {'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': [_image_part(frame, self.config.image_size),
                                             {'type': 'text', 'text': brief}]},
            ],
            'tools': tools,
            'tool_choice': 'auto',
            'temperature': self.config.temperature,
            'max_tokens': self.config.max_tokens,
        }
        raw = self.transport(self.config.base_url.rstrip('/') + '/chat/completions',
                             json.dumps(body, separators=(',', ':')).encode('utf-8'),
                             self.config.timeout_s)
        message = json.loads(raw)['choices'][0]['message']
        self.last_raw = message
        calls = message.get('tool_calls') or []
        steps: list[dict] = []
        done = False
        notes = []
        for call in calls:
            function = call.get('function') or {}
            name = function.get('name') or ''
            try:
                args = json.loads(function.get('arguments') or '{}')
            except json.JSONDecodeError:
                notes.append(f'{name}: bad arguments')
                continue
            if not isinstance(args, dict):
                notes.append(f'{name}: arguments must be an object')
                continue
            extra, finished = _steps_for(name, args)
            steps.extend(extra)
            done = done or finished
            if name == 'uga_done' and args.get('reason'):
                notes.append(str(args['reason'])[:160])
        if not calls and message.get('content'):
            notes.append(str(message['content'])[:160])
        parsed = []
        for raw_step in steps:
            try:
                parsed.append(parse_step(raw_step))
            except (MacroError, GuideError) as exc:
                notes.append(f'rejected step {raw_step}: {exc}')
        return PolicyReply(steps=tuple(parsed), done=done, note='; '.join(notes))
