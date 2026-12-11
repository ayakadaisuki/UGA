"""Typed, bounded movement; no desktop dependency at this layer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from threading import Event, Lock
from time import monotonic
from typing import Protocol

MIN_HOLD_MS = 20
MAX_HOLD_MS = 1000
DEFAULT_HOLD_MS = 200
_POLL_S = 0.015


class Direction(StrEnum):
    FORWARD = "forward"
    BACKWARD = "backward"
    LEFT = "left"
    RIGHT = "right"


class KeyLayout(StrEnum):
    WASD = "wasd"
    ARROWS = "arrows"


_KEYS = {
    KeyLayout.WASD: dict(zip(Direction, ("w", "s", "a", "d"), strict=True)),
    KeyLayout.ARROWS: dict(zip(Direction, ("up", "down", "left", "right"), strict=True)),
}


@dataclass(frozen=True, slots=True)
class Move:
    direction: Direction
    duration_ms: int = DEFAULT_HOLD_MS

    def __post_init__(self) -> None:
        if not isinstance(self.direction, Direction):
            raise ValueError("direction must be a Direction")
        if type(self.duration_ms) is not int or not MIN_HOLD_MS <= self.duration_ms <= MAX_HOLD_MS:
            raise ValueError(f"duration_ms must be an integer in [{MIN_HOLD_MS}, {MAX_HOLD_MS}]")

    def key(self, layout: KeyLayout) -> str:
        return _KEYS[layout][self.direction]


class InputBackend(Protocol):
    """Bound to one target; key_up must still work after focus is lost."""

    def is_target_active(self) -> bool: ...

    def stop_requested(self) -> bool: ...

    def key_down(self, key: str) -> None: ...

    def key_up(self, key: str) -> None: ...


class MoveStatus(StrEnum):
    PREVIEW = "preview"
    SENT = "sent"
    CANCELLED = "cancelled"
    TARGET_INACTIVE = "target_inactive"
    INPUT_BUSY = "input_busy"
    POINTER_OUTSIDE_TARGET = "pointer_outside_target"
    WAITED = "waited"


@dataclass(frozen=True, slots=True)
class InputReceipt:
    status: MoveStatus
    control: str
    requested_ms: int | None = None
    held_ms: int | None = None


@dataclass(frozen=True, slots=True)
class MoveReceipt:
    status: MoveStatus
    direction: Direction
    key: str
    requested_ms: int
    # None means no completed down/up pair. Movement in the world is never verified here.
    held_ms: int | None = None


def preview(move: Move, layout: KeyLayout = KeyLayout.WASD) -> MoveReceipt:
    return MoveReceipt(MoveStatus.PREVIEW, move.direction, move.key(layout), move.duration_ms)


class InputRefused(RuntimeError):
    """Backend guarantees it did not attempt to send a key-down event."""

    def __init__(self, status: MoveStatus) -> None:
        super().__init__(status)
        self.status = status


class InputReleaseFailed(RuntimeError):
    """Key release could not be confirmed; the controller is locked out."""


class MovementController:
    """Execute at most one movement at a time through an injected input backend."""

    def __init__(self, backend: InputBackend, layout: KeyLayout = KeyLayout.WASD) -> None:
        self.backend = backend
        self.layout = layout
        self._lock = Lock()
        self._release_failed = False

    def _blocked(self, cancelled: Event) -> MoveStatus | None:
        if cancelled.is_set() or self.backend.stop_requested():
            return MoveStatus.CANCELLED
        if not self.backend.is_target_active():
            return MoveStatus.TARGET_INACTIVE
        return None

    def execute(self, move: Move, *, cancel: Event | None = None) -> MoveReceipt:
        """Send a short key hold; 'sent' is not evidence that the player moved."""
        if not isinstance(move, Move):
            raise TypeError("execute requires a validated Move")
        result = self.execute_input(move.key(self.layout), move.duration_ms, cancel=cancel)
        return MoveReceipt(result.status, move.direction, result.control, move.duration_ms, result.held_ms)

    def execute_input(self, key: str, duration_ms: int, *, cancel: Event | None = None) -> InputReceipt:
        """Shared press/release guard for controls resolved by a trusted action catalogue."""
        if type(duration_ms) is not int or not MIN_HOLD_MS <= duration_ms <= MAX_HOLD_MS:
            raise ValueError("control duration is out of range")
        cancel = Event() if cancel is None else cancel

        def receipt(status: MoveStatus, held_ms: int | None = None) -> InputReceipt:
            return InputReceipt(status, key, duration_ms, held_ms)

        if not self._lock.acquire(blocking=False):
            return receipt(MoveStatus.INPUT_BUSY)
        try:
            if self._release_failed:
                raise InputReleaseFailed("Previous release failed; check the key and reset the input session.")
            if status := self._blocked(cancel):
                return receipt(status)

            # Even an interrupted/partially successful key-down attempt needs cleanup.
            release_required = True
            try:
                try:
                    self.backend.key_down(key)
                except InputRefused as exc:
                    release_required = False
                    return receipt(exc.status)
                started = monotonic()
                deadline = started + duration_ms / 1000
                while not (status := self._blocked(cancel)):
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        status = MoveStatus.SENT
                        break
                    cancel.wait(min(remaining, _POLL_S))
            finally:
                if release_required:
                    try:
                        self.backend.key_up(key)
                    except BaseException as exc:
                        self._release_failed = True
                        raise InputReleaseFailed(f"Could not confirm release of {key!r}.") from exc
            return receipt(status, round((monotonic() - started) * 1000))
        finally:
            self._lock.release()
