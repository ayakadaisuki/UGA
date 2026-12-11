"""Strict, side-effect-free GameScaling trace admission and offline replay.

Wire reference: THUSI-Lab/GameScaling @ 8eb4789638f595dbb229a27055c7b38a67050c0f,
``gamescaling/action.py`` and ``prompts/system_prompt_template.txt``. Unlike the
upstream evaluation parser we never recover a partial action, pad or drop a
slot/key, or clamp a model's numbers. A valid wire chunk is NOT permission to
execute it. This module neither sends input nor imports an input backend.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from string import ascii_uppercase

ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
CHUNK_MS = 200
STEP_COUNT = 6
MAX_LOOK = 120  # local movement policy, per axis, in per-mille of the view
_MAX_REPLY_CHARS = 32_768
_OUTER_WHITESPACE = " \t\r\n"
_INT = re.compile(r"-?[0-9]{1,4}")

# Exact training vocabulary, not the host's key names. In particular 'one'
# is number row 1, 'One' is F1; 'LeftArrow' is NOT a training token.
KEY_VOCAB = frozenset(ascii_uppercase).union(
    "zero one two three four five six seven eight nine".split(),
    "One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve".split(),
    "LB RB MB Up Down Left Right Shift Ctrl Alt Tab Caps Esc Space Enter Back".split(),
    "Delete Insert Home End Pause Equal Minus Period Slash Quote".split(),
)
_LONGITUDINAL = frozenset(("W", "S", "Up", "Down"))
_LATERAL = frozenset(("A", "D", "Left", "Right"))
MOVEMENT_KEYS = _LONGITUDINAL | _LATERAL | {"Space"}


class ProtocolError(ValueError):
    """The complete reply is not an unambiguous, losslessly parsed chunk."""


class PolicyError(ValueError):
    """The whole chunk is denied by the movement policy (no partial replay)."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """Six immutable held-key sets (in wire order) plus whole-window deltas."""

    dx: int
    dy: int
    dz: int
    steps: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        # Enforce invariants for programmatic callers, not just parsed replies.
        for n, limit in zip(self.mouse, (1000, 1000, 5)):
            if type(n) is not int or not -limit <= n <= limit:
                raise ProtocolError("mouse delta outside integer wire bounds")
        if type(self.steps) is not tuple or len(self.steps) != STEP_COUNT:
            raise ProtocolError("expected exactly six key groups")
        for i, group in enumerate(self.steps):
            if type(group) is not tuple or len(group) > 4:
                raise ProtocolError(f"group {i + 1}: expected at most four keys")
            if any(type(k) is not str or k not in KEY_VOCAB for k in group):
                raise ProtocolError(f"group {i + 1}: unknown training token")
            if len(set(group)) != len(group):
                raise ProtocolError(f"group {i + 1}: duplicate key")

    @property
    def mouse(self) -> tuple[int, int, int]:
        return self.dx, self.dy, self.dz

    @property
    def history_text(self) -> str:
        """The action alone; model reasoning must not be replayed as history."""
        # One separator per group, including adjacent empties. Match the
        # canonical upstream no-op spelling rather than inserting double spaces.
        body = f"{self.dx} {self.dy} {self.dz}"
        for group in self.steps:
            body += " ;" + (" " + " ".join(group) if group else "")
        if not self.steps[-1]:
            body += " "
        return ACTION_START + body + ACTION_END


def parse_action(text: str) -> Chunk:
    """Require one explicitly wrapped action after optional, closed reasoning.

    ASCII integer deltas, six literal semicolons (even for trailing empty
    groups), and space-separated training tokens are mandatory. Whitespace
    around the reply/think block is harmless. Never infer a stop marker from
    transport metadata, search for a matching substring, or return a no-op on
    error; callers can distinguish valid waiting from malformed output.
    """
    if type(text) is not str or len(text) > _MAX_REPLY_CHARS:
        raise ProtocolError("expected bounded reply text")
    tail = text.strip(_OUTER_WHITESPACE)
    if tail.startswith("<think>"):
        thought, close, tail = tail[len("<think>"):].partition("</think>")
        if not close or "<think>" in thought:
            raise ProtocolError("unclosed or nested reasoning")
        tail = tail.lstrip(_OUTER_WHITESPACE)
    if not (tail.startswith(ACTION_START) and tail.endswith(ACTION_END)):
        raise ProtocolError("expected one complete tagged action")
    body = tail[len(ACTION_START):-len(ACTION_END)]
    if not body.isascii() or not body.isprintable():
        raise ProtocolError("action body must be single-line printable ASCII")
    parts = body.split(";")
    if len(parts) != STEP_COUNT + 1:
        raise ProtocolError("expected exactly six key groups")
    nums = parts[0].split()
    if len(nums) != 3 or not all(_INT.fullmatch(n) for n in nums):
        raise ProtocolError("expected three bounded decimal integers")
    dx, dy, dz = map(int, nums)
    return Chunk(dx, dy, dz, tuple(tuple(part.split()) for part in parts[1:]))


def check_movement(chunk: Chunk, *, max_look: int = MAX_LOOK,
                   allow_sprint: bool = False, allow_interaction: bool = False) -> None:
    """Admit movement, optional sprint/interact, jump, and bounded camera.

    A caller may tighten (never relax) the per-axis look limit. Sprint and simple
    quest/UI interaction keys are separate opt-ins so other movement policies
    remain unchanged.
    """
    if not isinstance(chunk, Chunk):
        raise PolicyError("movement policy requires a parsed Chunk")
    if type(max_look) is not int or not 0 <= max_look <= MAX_LOOK:
        raise PolicyError(f"max_look must be an integer from 0 to {MAX_LOOK}")
    if type(allow_sprint) is not bool or type(allow_interaction) is not bool:
        raise PolicyError("movement policy options must be boolean")
    if chunk.dz:
        raise PolicyError("scroll denied")
    if abs(chunk.dx) > max_look or abs(chunk.dy) > max_look:
        raise PolicyError("relative look exceeds movement limit")
    allowed_keys = MOVEMENT_KEYS | ({"Shift"} if allow_sprint else set())
    interaction_keys = {"F", "Enter"} if allow_interaction else set()
    allowed_keys |= interaction_keys
    interaction_count = 0
    for i, group in enumerate(chunk.steps):
        if not allowed_keys.issuperset(group):
            raise PolicyError(f"group {i + 1}: non-movement key")
        if len(_LONGITUDINAL.intersection(group)) > 1 or len(_LATERAL.intersection(group)) > 1:
            raise PolicyError(f"group {i + 1}: conflicting or redundant same-axis movement")
        used_interactions = interaction_keys.intersection(group)
        if used_interactions:
            if len(group) != 1 or len(used_interactions) != 1:
                raise PolicyError(f"group {i + 1}: interaction key must be isolated")
            interaction_count += 1
    if interaction_count > 1:
        raise PolicyError("one interaction per action block is allowed")


def replay_chunk(chunk: Chunk) -> dict:
    """Build an isolated, JSON-serializable *simulation*, not a send receipt.

    All times are nominal offsets, never observed wall-clock timings. At each
    boundary simulate releases before new presses; common keys remain held.
    The mouse vector/scroll belongs to the WINDOW, not to each segment. The
    final release returns this preview to neutral for the next model decision.
    This diagnostic can describe policy-denied tokens without authorizing them.
    """
    if not isinstance(chunk, Chunk):
        raise ProtocolError("replay requires a parsed Chunk")
    previous: tuple[str, ...] = ()
    segments = []
    for i, held in enumerate(chunk.steps):
        segments.append({
            "index": i, "at_ms": i * CHUNK_MS / STEP_COUNT, "duration_ms": CHUNK_MS / STEP_COUNT,
            "up": [k for k in previous if k not in held],
            "down": [k for k in held if k not in previous], "held": list(held),
        })
        previous = held
    return {
        "mode": "offline_replay", "input_sent": False, "duration_ms": CHUNK_MS,
        "mouse": {"dx": chunk.dx, "dy": chunk.dy, "dz": chunk.dz},
        "segments": segments, "final_at_ms": CHUNK_MS, "final_up": list(previous),
    }
