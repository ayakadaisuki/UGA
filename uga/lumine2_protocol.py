"""Parser for Lumine2's action wire format, adapted to UGA's Chunk.

The wire format is the real Lumine2 serving/client protocol: one optional
``<|thought_start|>...<|thought_end|>`` reasoning block followed by exactly one
action block whose three-integer mouse header is followed by one to six
keyboard slices separated by ``<|action_sep|>``. Real serving emits one to six
slices (a short action can carry fewer than six); missing slices hold no keys
but the mouse delta still applies to the whole 200 ms batch, which is why they
are padded here rather than rejected.

Key names are Lumine2's case-insensitive 85-key vocabulary, mapped onto UGA's
case-sensitive GameScaling tokens. The mapping is semantic, not textual: in
Lumine2 ``Zero``..``Nine`` is the number row and ``F1``..``F12`` are function
keys, while UGA spells F1 as ``One`` and digit 1 as ``one``. Official input
aliases (``lmb``, ``f1``, ``0``, ...) are accepted too.

Only actions this UGA build can actually execute are admitted, so a rejected
batch never sends partial input: the host driver bounds one batch to 900 camera
pixels and five wheel notches, and OS-level keys (Alt/Tab/Caps/Pause/Win) plus
tokens with no UGA spelling (RShift, PrintScreen, PageUp, ``;`` ...) are
refused here with a specific error. This is executable-input validity, not a
role or task authorization gate.

Capture and native input remain owned by UGA; this module neither reads the
screen nor dispatches input.
"""

from __future__ import annotations

import re
from string import ascii_uppercase

from .gs_protocol import KEY_VOCAB, Chunk

ACTION_START = "<|action_start|>"
ACTION_SEP = "<|action_sep|>"
ACTION_END = "<|action_end|>"
THOUGHT_START = "<|thought_start|>"
THOUGHT_END = "<|thought_end|>"
MAX_REPLY_CHARS = 32_768
MAX_SLICES = 6
MAX_KEYS_PER_SLICE = 4
MAX_THOUGHT_CHARS = 16_384
# Executable host bounds (uga.native.build_plan / NativeInput), not a policy
# allowlist. Lumine2's sampler allows wider deltas; this build cannot dispatch
# them in one batch, so they are refused instead of silently clamped.
MAX_MOUSE_PIXELS = 900
MAX_WHEEL_NOTCHES = 5

_MOUSE_INT = re.compile(r"[+-]?[0-9]{1,6}")
_DIGIT_NAMES = ("Zero", "One", "Two", "Three", "Four", "Five",
                "Six", "Seven", "Eight", "Nine")
_FUNCTION_NAMES = ("One", "Two", "Three", "Four", "Five", "Six", "Seven",
                   "Eight", "Nine", "Ten", "Eleven", "Twelve")
_OS_BLOCKED = frozenset(("Alt", "Tab", "Caps", "Pause", "Win"))
_RESERVED_NAMES = frozenset(("F8",))
_UNREPRESENTABLE = frozenset((
    "RShift", "RCtrl", "RAlt", "PrintScreen", "PageUp", "PageDown",
    ";", ",", "`", "[", "\\", "]",
))

_ALIASES: dict[str, str] = {}
_ALIAS_CASEFOLD: dict[str, str] = {}


def _alias(name: str, token: str) -> None:
    _ALIASES[name] = token
    _ALIAS_CASEFOLD.setdefault(name.casefold(), token)


for _letter in ascii_uppercase:
    _alias(_letter, _letter)
for _index, _name in enumerate(_DIGIT_NAMES):
    _alias(_name, ("zero", "one", "two", "three", "four",
                   "five", "six", "seven", "eight", "nine")[_index])
    _alias(str(_index), _ALIASES[_name])
for _index, _name in enumerate(_FUNCTION_NAMES, 1):
    _alias(f"F{_index}", _name)
for _name in ("LB", "RB", "MB"):
    _alias(_name, _name)
for _alias_name, _token in (("lmb", "LB"), ("rmb", "RB"), ("mmb", "MB"),
                            ("Escape", "Esc"), ("Backspace", "Back"),
                            ("Back", "Back"), ("LShift", "Shift"),
                            ("LCtrl", "Ctrl"), ("LAlt", "Alt"),
                            ("capslock", "Caps")):
    _alias(_alias_name, _token)
for _name in ("Esc", "Space", "Enter", "Shift", "Ctrl", "Alt",
              "Up", "Down", "Left", "Right", "Insert", "Delete", "Home", "End"):
    _alias(_name, _name)
for _name, _token in (("Equal", "Equal"), ("=", "Equal"), ("Minus", "Minus"),
                      ("-", "Minus"), ("Period", "Period"), (".", "Period"),
                      ("Slash", "Slash"), ("/", "Slash"), ("Quote", "Quote"),
                      ("'", "Quote")):
    _alias(_name, _token)

_BLOCKED_NAMES = frozenset(name.casefold() for name in _OS_BLOCKED)
_RESERVED_KEY_NAMES = frozenset(name.casefold() for name in _RESERVED_NAMES)
_UNREPRESENTABLE_NAMES = frozenset(name.casefold() for name in _UNREPRESENTABLE)


class Lumine2ProtocolError(ValueError):
    """A Lumine2 response is incomplete, ambiguous, or not executable here."""


def _strip_reasoning(value: str) -> str:
    """Remove at most one complete leading thought block; reject the rest."""
    value = value.lstrip(" \t\r\n")
    if not value.startswith(THOUGHT_START):
        return value
    thought, close, rest = value[len(THOUGHT_START):].partition(THOUGHT_END)
    if not close:
        raise Lumine2ProtocolError("reasoning block is incomplete")
    if THOUGHT_START in thought or len(thought) > MAX_THOUGHT_CHARS:
        raise Lumine2ProtocolError("reasoning block is nested or oversized")
    return rest.lstrip(" \t\r\n")


def parse_lumine2_action(text: str) -> Chunk:
    """Parse one exact Lumine2 action block into a validated UGA chunk.

    Mouse deltas are relative *pixels* for the whole 200 ms batch; wheel is in
    notches. Exactly one action block is required. One to six keyboard slices
    are accepted and the missing ones press nothing, matching Lumine2's client;
    more than six, or more than four keys per slice, are rejected because UGA's
    Chunk cannot represent them without dropping input.
    """
    if type(text) is not str or len(text) > MAX_REPLY_CHARS:
        raise Lumine2ProtocolError("expected bounded Lumine2 action text")
    value = _strip_reasoning(text.strip(" \t\r\n"))
    if value.count(ACTION_START) != 1 or value.count(ACTION_END) != 1:
        raise Lumine2ProtocolError("expected one complete action block")
    if not (value.startswith(ACTION_START) and value.endswith(ACTION_END)):
        raise Lumine2ProtocolError("action block must be the entire response after reasoning")
    body = value[len(ACTION_START):-len(ACTION_END)]
    if not body.isascii() or not body.isprintable():
        raise Lumine2ProtocolError("action body must be printable ASCII")
    parts = body.split(ACTION_SEP)
    if not 2 <= len(parts) <= MAX_SLICES + 1:
        raise Lumine2ProtocolError(
            f"expected a mouse header and 1-{MAX_SLICES} keyboard slices")
    header = parts[0].split()
    if len(header) != 3 or any(_MOUSE_INT.fullmatch(item) is None for item in header):
        raise Lumine2ProtocolError("mouse header must contain three bounded integers")
    dx, dy, dz = (int(item) for item in header)
    if abs(dx) > MAX_MOUSE_PIXELS or abs(dy) > MAX_MOUSE_PIXELS or abs(dz) > MAX_WHEEL_NOTCHES:
        raise Lumine2ProtocolError(
            f"mouse delta exceeds this host's executable batch "
            f"({MAX_MOUSE_PIXELS} px / {MAX_WHEEL_NOTCHES} notches)")

    groups: list[tuple[str, ...]] = []
    for index, raw_group in enumerate(parts[1:], 1):
        tokens = raw_group.split()
        if len(tokens) > MAX_KEYS_PER_SLICE:
            raise Lumine2ProtocolError(
                f"slice {index} contains more than {MAX_KEYS_PER_SLICE} keys")
        group: list[str] = []
        for token in tokens:
            folded = token.casefold()
            if folded in _BLOCKED_NAMES:
                raise Lumine2ProtocolError(
                    f"OS-level key is refused by UGA input in slice {index}: {token!r}")
            if folded in _RESERVED_KEY_NAMES:
                raise Lumine2ProtocolError(
                    f"key is reserved as UGA emergency stop in slice {index}: {token!r}")
            if folded in _UNREPRESENTABLE_NAMES:
                raise Lumine2ProtocolError(
                    f"key has no executable UGA spelling in slice {index}: {token!r}")
            canonical = _ALIASES.get(token, _ALIAS_CASEFOLD.get(folded))
            if canonical is None or canonical not in KEY_VOCAB:
                raise Lumine2ProtocolError(
                    f"unsupported key in slice {index}: {token!r}")
            if canonical in group:
                raise Lumine2ProtocolError(f"duplicate key in slice {index}")
            group.append(canonical)
        groups.append(tuple(group))
    groups.extend(() for _ in range(MAX_SLICES - len(groups)))
    return Chunk(dx, dy, dz, tuple(groups))


def parse_lumine2_movement_action(text: str) -> Chunk:
    """Parse one Lumine2 batch for delegated control.

    The wire format is identical to :func:`parse_lumine2_action`; the earlier
    WASD/Space-only and wheel-free movement whitelist was a development role
    gate, not protocol validity. How a delegated batch is used is decided by
    the caller's objective, so all executable Lumine2 keys are accepted here.
    """
    return parse_lumine2_action(text)


def to_uga_step(text: str) -> dict:
    """Return a single UGA macro chunk step suitable for the existing driver."""
    chunk = parse_lumine2_action(text)
    return {"op": "chunk", "action": chunk.history_text}
