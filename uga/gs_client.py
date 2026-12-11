"""Local GameScaling vision proposals. This module does not send game input.

Prompt literals and wire layout adapted from THUSI-Lab/GameScaling (Apache-2.0),
commit 8eb4789638f595dbb229a27055c7b38a67050c0f, gamescaling/{prompt,policy}.py.
Use the checkpoint's chat template on the server. Unlike upstream finalize(),
we never repair action tags. We omit the stop string so llama.cpp can return
its literal end marker; a normal stop alone cannot prove a whole action.
"""
from __future__ import annotations

import base64
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import io
import json
import time
from typing import TYPE_CHECKING

from .gs_protocol import Chunk, ProtocolError, parse_action
from .planner import PlannerError, _json, _png, _port, _post

if TYPE_CHECKING:
    from PIL.Image import Image

_OPENING = (
    'You are a gaming expert, and you are currently playing {name}. You are '
    'proficient in keyboard and mouse operations. You understand game mechanics '
    'and combat pacing, can quickly extract key information from the current '
    'screen, and can think and make precise decisions at critical moments. Based '
    'on the current screen, plan the next 200ms of actions, consisting of 6 steps '
    'spaced 33ms apart. Each step lasts 33ms, until the next step begins. If the '
    'current situation continues the previous strategy, output the action '
    'directly. Think only when the situation changes significantly, the previous '
    'analysis is no longer valid, or a new objective appears.'
)
_OUTPUT_AND_TAIL = '''**Output Format**
**Action only (usual)**
<think></think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10<|action_end|>
**Thinking + action (when necessary)**
<think>reasoning</think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10<|action_end|>
**Explanation**
1. **Mouse Movement**: First, specify the relative displacement X, Y (X>0 means move right, Y>0 means move down) and scroll amount Z (Z>0 means scroll up).
2. **Key Sequence**: Then list 6 groups of keys; within each group, keys are separated by spaces, and groups are separated by semicolons.
- Each group can contain up to 4 keys.
- If a group has no keys, leave it empty but keep the `;`.
3. Only output a plain string that conforms to the above format — no line breaks and no quotation marks.
**Key Naming Rules**
- Number keys `0-9`: use lowercase English words, e.g., `zero` for `0`, `one` for `1`, ... `nine` for `9`.
- Function keys `F1-F12`: use capitalized English words, e.g., `One` represents `F1`, `Two` represents `F2`, and so on.
- Mouse buttons: use `LB`, `RB`, `MB` for the left, right, and middle mouse button.
- Letters: use the uppercase letter, e.g., `A`, `D`, `W`, `S`.
- Arrow keys: use `Up`, `Down`, `Left`, `Right`.
- Modifier/special keys: `Shift`, `Ctrl`, `Alt`, `Tab`, `Caps`, `Esc`, `Space`, `Enter`, `Back` (backspace), `Delete`, `Insert`, `Home`, `End`, `Pause`.'''
_MOUSE_AIM = '- Mouse X Y -> aim / rotate the camera (X>0 right, Y>0 down)'
_PREFILL = '<think>\n\n</think>'
_MAX_JPEG = 2 * 1024 * 1024


class GameScalingError(ValueError):
    """Invalid configuration/frame, failed local transport, or stale history commit."""


def build_system_prompt(game_name: str, *, rules: str | None = None,
                        key_bindings: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
                        mouse_aim: bool = True) -> str:
    """Render the pinned training scaffold, without requiring an upstream checkout."""
    parts = [_OPENING.format(name=game_name)]
    if rules and rules.strip():
        parts.append('**Game Rules**\n' + rules.strip())
    items = key_bindings.items() if isinstance(key_bindings, Mapping) else (key_bindings or ())
    aliases = {'LMB': 'LB', 'RMB': 'RB', 'MMB': 'MB'}
    keys = [f'- {aliases.get(k, k)} -> {v}' for k, v in items]
    if mouse_aim:
        keys.append(_MOUSE_AIM)
    if keys:
        parts.append(f'**Common Keys in {game_name}**\n' + '\n'.join(keys))
    parts.append(_OUTPUT_AND_TAIL)
    return '\n'.join(parts)


def _valid_size(size) -> bool:
    return (type(size) is tuple and len(size) == 2 and
            all(type(n) is int and 1 <= n <= 4096 for n in size) and size[0] * size[1] <= 3840 * 2160)


def _image_url(frame: bytes | Image, size: tuple[int, int] | None) -> str:
    try:
        from PIL import Image
    except ImportError:
        raise GameScalingError('GameScaling image input requires Pillow') from None

    def encode(img):
        if not _valid_size(img.size):
            raise GameScalingError('frame dimensions outside bounds')
        if size is not None and img.size != size:
            img = img.resize(size, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.convert('RGB').save(buf, format='JPEG', quality=90)
        if buf.tell() > _MAX_JPEG:
            raise GameScalingError('encoded frame exceeds 2 MiB; configure a smaller image_size')
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')

    try:
        if type(frame) is bytes:
            _png(frame)  # Bound dimensions and raster inflation before Pillow loads pixels.
            with Image.open(io.BytesIO(frame), formats=['PNG']) as img:
                return encode(img)
        if isinstance(frame, Image.Image):
            return encode(frame)
    except (OSError, PlannerError, Image.DecompressionBombError):
        raise GameScalingError('invalid or oversized image') from None
    raise GameScalingError('provide a PIL image or captured PNG bytes')


def _choice_grammar(choices: tuple[Chunk, ...] | None, *, horizontal_camera_only: bool = False) -> str | None:
    """Opt-in constrained decoding, with a separate no-key horizontal scan mode."""
    if type(horizontal_camera_only) is not bool:
        raise GameScalingError('horizontal_camera_only must be a bool')
    if choices is None:
        if horizontal_camera_only:
            raise GameScalingError('horizontal_camera_only requires explicit action_choices')
        return None
    if (type(choices) is not tuple or not 2 <= len(choices) <= 32 or
            any(type(c) is not Chunk for c in choices) or len(set(choices)) != len(choices)):
        raise GameScalingError('action_choices must contain 2–32 distinct validated Chunk objects')
    if horizontal_camera_only:
        if any(c.dx == 0 or abs(c.dx) > 500 or c.dy != 0 or c.dz != 0
               or any(c.steps) for c in choices):
            raise GameScalingError('horizontal camera choices may only contain nonzero X turns, no keys or other mouse motion')
    elif not any(not any(c.mouse) and not any(c.steps) for c in choices):
        raise GameScalingError('include a valid no-op among action_choices')
    # Literal alternatives come only from frozen Chunk instances, never from the
    # model or caller-supplied grammar. Each includes BOTH action delimiters.
    alternatives = ' | '.join(json.dumps(c.history_text) for c in choices)
    return (r'root ::= ws ("<think>" ws "</think>" ws)? action ws' + '\n'
            + 'action ::= ' + alternatives + '\n' + r'ws ::= [ \t\r\n]*' + '\n')


def _user_turn(url: str) -> dict:
    return {'role': 'user', 'content': [
        {'type': 'text', 'text': 'current game screen'},
        {'type': 'image_url', 'image_url': {'url': url}},
    ]}


@dataclass(frozen=True, slots=True)
class Decision:
    """Proposal only. Neither the result nor its trace retains raw model text or pixels."""
    chunk: Chunk | None
    error: str | None
    finish_reason: str | None
    completion_tokens: int | None
    latency_ms: float
    prompt_tokens: int | None = None

    def trace(self) -> dict:
        return {'action': self.chunk.history_text if self.chunk is not None else None,
                'error': self.error, 'finish_reason': self.finish_reason,
                'completion_tokens': self.completion_tokens,
                'prompt_tokens': self.prompt_tokens, 'latency_ms': round(self.latency_ms, 1)}


def _decision(data: bytes, elapsed: float, reasoning: bool, sink: dict | None = None) -> Decision:
    finish = tokens = prompt_tokens = None

    def rejected(code):
        return Decision(None, code, finish, tokens, elapsed, prompt_tokens)

    try:
        payload = _json(data)  # strict UTF-8 JSON; rejects duplicate fields/nonfinite values
    except PlannerError:
        return rejected('invalid_json')
    if not isinstance(payload, dict) or payload.get('error') is not None:
        return rejected('invalid_response')
    choices = payload.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return rejected('invalid_choices')
    choice = choices[0]
    raw_finish = choice.get('finish_reason')
    # Do not expose arbitrary server-provided strings in logs.
    if raw_finish in ('stop', 'length', 'tool_calls', 'content_filter', 'function_call'):
        finish = raw_finish
    usage = payload.get('usage', {})
    if not isinstance(usage, dict):
        return rejected('invalid_usage')
    p = usage.get('prompt_tokens')
    if p is not None:
        if type(p) is not int or not 0 <= p <= 2**31 - 1:
            return rejected('invalid_usage')
        prompt_tokens = p
    n = usage.get('completion_tokens')
    if n is not None:
        if type(n) is not int or not 0 <= n <= 2**31 - 1:
            return rejected('invalid_usage')
        tokens = n
    if finish != 'stop':
        return rejected('unfinished_response')
    if any(x.get('truncated', False) is not False for x in (payload, choice)):
        return rejected('truncated_response')
    msg = choice.get('message')
    if (not isinstance(msg, dict) or msg.get('role') != 'assistant' or msg.get('tool_calls') or
            msg.get('function_call') or msg.get('refusal') or not isinstance(msg.get('content'), str)):
        return rejected('invalid_message')
    text = msg['content']
    thought = None
    if reasoning and '</think>' in text and not text.lstrip().startswith('<think>'):
        # vLLM returns a continuation (not the prefilled opener). Only the known
        # think prefix is restored: no action boundaries, slots or keys are inferred.
        text = '<think>' + text
    if text.lstrip().startswith('<think>'):
        head, closed, _ = text.lstrip()[len('<think>'):].partition('</think>')
        if closed:
            thought = head.strip() or None
    try:
        chunk = parse_action(text)
    except ProtocolError:
        return rejected('invalid_action')
    if sink is not None:
        sink['thought'] = thought
    return Decision(chunk, None, finish, tokens, elapsed, prompt_tokens)


class GameScalingClient:
    """Synchronous single-owner, one active frame at a time. No retries or fallback.

    Call remember(decision) only after the exact chunk was dispatched. An invalid,
    projected, stale, or denied proposal never enters history automatically.
    reset() forgets frames and actions; pass a new prompt when changing phases.
    """
    def __init__(self, system_prompt: str, *, base_url: str = 'http://127.0.0.1:18080/v1',
                 model: str = 'GameScaling-2B-S3', history_len: int = 5,
                 image_size: tuple[int, int] | None = None, reasoning: bool = False,
                 temperature: float = 1.0, max_tokens: int = 256, timeout_s: float = 20,
                  action_choices: tuple[Chunk, ...] | None = None, keep_thought: bool = False,
                  horizontal_camera_only: bool = False):
        self._grammar = _choice_grammar(action_choices, horizontal_camera_only=horizontal_camera_only)
        self._choices = action_choices
        self._horizontal_camera_only = horizontal_camera_only
        try:
            self._port = _port(base_url)
        except PlannerError:
            raise GameScalingError('expected an IPv4 loopback HTTP /v1 endpoint') from None
        if not (type(model) is str and 1 <= len(model) <= 256 and model.isprintable() and model.strip()):
            raise GameScalingError('invalid model identifier')
        if type(history_len) is not int or not 0 <= history_len <= 5:
            raise GameScalingError('history_len must be 0–5')
        if image_size is not None and not _valid_size(image_size):
            raise GameScalingError('invalid image_size')
        if type(reasoning) is not bool or type(max_tokens) is not int or not 1 <= max_tokens <= 2048:
            raise GameScalingError('invalid reasoning or max_tokens')
        if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
            raise GameScalingError('temperature must be 0–2')
        if type(timeout_s) not in (float, int) or not 0 < timeout_s <= 120:
            raise GameScalingError('timeout_s must be positive and at most 120')
        if type(keep_thought) is not bool:
            raise GameScalingError('keep_thought must be a bool')
        self._keep_thought = keep_thought
        # Opt-in only: the caller asked for the checkpoint's sparse reasoning as
        # operator evidence. It never enters Decision, the trace or later turns.
        self.last_thought: str | None = None
        self._model, self._size, self._reasoning = model, image_size, reasoning
        self._temperature, self._max_tokens, self._timeout = temperature, max_tokens, timeout_s
        self._history: deque[tuple[str, str]] = deque(maxlen=history_len)
        self._pending: tuple[Decision, str] | None = None
        self._set_prompt(system_prompt)

    def _set_prompt(self, prompt):
        if type(prompt) is not str or len(prompt) > 32768 or not prompt.strip():
            raise GameScalingError('expected a nonempty bounded system prompt')
        self._prompt = prompt

    def reset(self, system_prompt: str | None = None) -> None:
        self._pending = None
        self._history.clear()
        if system_prompt is not None:
            self._set_prompt(system_prompt)

    def set_action_choices(self, choices: tuple[Chunk, ...] | None, *,
                            horizontal_camera_only: bool | None = None) -> None:
        """Replace literal alternatives, optionally switching scan-only mode."""
        mode = self._horizontal_camera_only if horizontal_camera_only is None else horizontal_camera_only
        grammar = _choice_grammar(choices, horizontal_camera_only=mode)
        self._grammar = grammar
        self._choices = choices
        self._horizontal_camera_only = mode
        self._pending = None

    def act(self, frame: bytes | Image, *, context: str = '') -> Decision:
        """Optional bounded task-state summary for this observation (not an action)."""
        if type(context) is not str or len(context) > 2048:
            raise GameScalingError('invalid observation context')
        self._pending = None  # A new observation invalidates any uncommitted proposal.
        self.last_thought = None
        url = _image_url(frame, self._size)
        messages = [{'role': 'system', 'content': self._prompt}]
        for old_url, action in self._history:
            messages.extend((_user_turn(old_url), {'role': 'assistant', 'content': action}))
        current = _user_turn(url)
        if context:
            current['content'][0]['text'] += '\n' + context
        messages.extend((current, {'role': 'assistant', 'content': '<think>' if self._reasoning else _PREFILL}))
        body = {'model': self._model, 'messages': messages, 'temperature': self._temperature,
                'max_tokens': self._max_tokens, 'skip_special_tokens': False,
                'continue_final_message': True, 'add_generation_prompt': False}
        if self._grammar is not None:
            body['grammar'] = self._grammar
        wire = json.dumps(body, separators=(',', ':')).encode('utf-8')
        started = time.perf_counter()
        try:
            # Shared transport pins IPv4 loopback, ignores environment proxies, has
            # a wall-clock deadline, bounds the response and never follows redirects.
            data = _post(self._port, wire, self._timeout)
        except PlannerError as exc:
            raise GameScalingError(str(exc)) from None
        sink = {} if self._keep_thought else None
        decision = _decision(data, (time.perf_counter() - started) * 1000, self._reasoning, sink)
        if sink:
            self.last_thought = sink.get('thought')
        if decision.chunk is not None:
            if self._choices is not None and decision.chunk not in self._choices:
                return Decision(None, 'outside_action_choices', decision.finish_reason,
                                decision.completion_tokens, decision.latency_ms,
                                decision.prompt_tokens)
            self._pending = decision, url
        return decision

    def remember(self, decision: Decision) -> None:
        if self._pending is None or self._pending[0] is not decision:
            raise GameScalingError('not the current uncommitted decision')
        self._history.append((self._pending[1], decision.chunk.history_text))
        self._pending = None

    def prime(self, frame: bytes | Image, chunk: Chunk) -> None:
        """Insert a program-seeded (observed frame, dispatched action) turn.

        Used only when the caller really dispatched ``chunk`` after observing
        ``frame`` (a bootstrap step). It must never be used to fake progress.
        """
        if not isinstance(chunk, Chunk):
            raise GameScalingError('prime requires a parsed action chunk')
        self._history.append((_image_url(frame, self._size), chunk.history_text))
        self._pending = None
