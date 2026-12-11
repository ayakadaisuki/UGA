"""Game-facing action catalogue: no arbitrary keys, code, coordinates, or sequences."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event

from .movement import Direction, InputReceipt, KeyLayout, Move, MovementController, MoveStatus


@dataclass(frozen=True, slots=True)
class ActionSpec:
    id: str
    description: str
    direction: Direction | None = None
    control: str | None = None
    duration_ms: int | None = None


_ACTIONS = {spec.id: spec for spec in (
    ActionSpec("wait", "Wait without sending input when the scene or next action is unclear."),
    ActionSpec("move_forward", "Move forward a short step.", direction=Direction.FORWARD),
    ActionSpec("move_backward", "Move backward a short step.", direction=Direction.BACKWARD),
    ActionSpec("move_left", "Move left a short step.", direction=Direction.LEFT),
    ActionSpec("move_right", "Move right a short step.", direction=Direction.RIGHT),
    ActionSpec("jump", "Tap jump once.", control="space", duration_ms=60),
    ActionSpec("interact", "Tap the game's interaction key once, only when an intended interaction is visible.",
               control="interact", duration_ms=60),
    ActionSpec("attack", "Tap the primary attack button once, only if explicitly allowed and appropriate in-game.",
               control="mouse_left", duration_ms=55),
)}


def action_ids() -> tuple[str, ...]:
    return tuple(_ACTIONS)


def candidate_actions(*, include_attack: bool = False) -> list[dict[str, str]]:
    return [{"id": item.id, "description": item.description} for item in _ACTIONS.values()
            if item.id != "attack" or include_attack]


@dataclass(frozen=True, slots=True)
class Controls:
    layout: KeyLayout = KeyLayout.WASD
    interact_key: str = "f"
    move_ms: int = 200

    def __post_init__(self) -> None:
        if not isinstance(self.layout, KeyLayout) or self.interact_key not in ("e", "f"):
            raise ValueError("controls require layout wasd/arrows and interaction key e/f")
        # Same validation and limits as the original movement API.
        Move(Direction.FORWARD, self.move_ms)


def run_action(action_id: str, controls: Controls, executor: MovementController | None = None,
               *, cancel: Event | None = None) -> InputReceipt:
    """Resolve a single known action; omitting executor produces a side-effect-free preview."""
    spec = _ACTIONS.get(action_id)
    if spec is None:
        raise ValueError("unknown action id")
    if spec.id == "wait":
        return InputReceipt(MoveStatus.WAITED if executor is not None else MoveStatus.PREVIEW, "none")
    if spec.direction is not None:
        move = Move(spec.direction, controls.move_ms)
        key, duration = move.key(controls.layout), move.duration_ms
    else:
        key = controls.interact_key if spec.control == "interact" else spec.control
        duration = spec.duration_ms
    assert key is not None and duration is not None
    if executor is None:
        return InputReceipt(MoveStatus.PREVIEW, key, duration)
    return executor.execute_input(key, duration, cancel=cancel)
