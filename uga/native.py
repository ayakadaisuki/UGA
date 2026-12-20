"""Native six-slot driver: a GameScaling chunk is dispatched as real key/mouse input.

Unlike ``inspection``/``gs_window`` this does not project the model onto a small
candidate list. The training vocabulary is translated 1:1 into scan-code key
events, relative mouse motion, wheel notches and mouse buttons, then held for
the six nominal 33 ms slots. It stays a foreground-only, explicitly enabled
driver: Windows keys are never mapped, focus loss and F8 release everything.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic, sleep, time

from .movement import InputRefused, MoveStatus
from .windows import VK_F8, WindowRef, WindowState

SLOT_MS = 33
LOOK_LIMIT = 900  # per-mille displacement scaled to client pixels
# Training tokens that would hand control to the operating system instead of
# the game. Alt/Tab are reported as blocked rather than silently remapped.
_OS_KEYS = frozenset(("Alt", "Tab", "Caps", "Pause"))
_DIGITS = dict(zip(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
                   ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")))
_FUNCTIONS = dict(zip(("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
                       "Eleven", "Twelve"), (f"f{n}" for n in range(1, 13))))
_ARROWS = {"Up": "up", "Down": "down", "Left": "left", "Right": "right"}
_SPECIAL = {"Space": "space", "Shift": "shift", "Ctrl": "ctrl", "Esc": "esc", "Enter": "enter",
            "Back": "backspace", "Delete": "delete", "Insert": "insert", "Home": "home",
            "End": "end", "Minus": "-", "Equal": "=", "Period": ".", "Slash": "/", "Quote": "'"}
_BUTTONS = {"LB": "left", "RB": "right", "MB": "middle"}
_MOVE_FLAGS = {"left": 0x0002, "right": 0x0008, "middle": 0x0020}
_UP_FLAGS = {"left": 0x0004, "right": 0x0010, "middle": 0x0040}
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_WHEEL = 0x0800
_WHEEL_NOTCH = 120


def trail_name(token: str) -> str | None:
    """Training token -> PyDirectInput key name; ``None`` for mouse and OS keys."""
    if token in _BUTTONS or token in _OS_KEYS:
        return None
    if token in _DIGITS:
        return _DIGITS[token]
    if token in _FUNCTIONS:
        return _FUNCTIONS[token]
    if token in _ARROWS:
        return _ARROWS[token]
    if token in _SPECIAL:
        return _SPECIAL[token]
    return token.lower() if len(token) == 1 else None


@dataclass(frozen=True, slots=True)
class Segment:
    up: tuple[str, ...]
    down: tuple[str, ...]
    held: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    """Timing-free expansion of a chunk; identical to what the driver dispatches."""

    look: tuple[int, int]
    wheel: int
    segments: tuple[Segment, ...]
    blocked: tuple[str, ...]

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted({k for segment in self.segments for k in segment.held}))

    @property
    def buttons(self) -> tuple[str, ...]:
        return tuple(sorted({k for k in self.keys if k in _BUTTONS}))

    @property
    def final(self) -> tuple[str, ...]:
        return self.segments[-1].held if self.segments else ()


def _drop_conflicts(group: tuple[str, ...]) -> list[str]:
    """Keep at most one key per movement axis; the game ignores the rest."""
    longitudinal = {"W", "S", "Up", "Down"}
    lateral = {"A", "D", "Left", "Right"}
    kept: list[str] = []
    for token in group:
        axis = longitudinal if token in longitudinal else lateral if token in lateral else None
        if axis is not None and any(k in axis for k in kept):
            continue
        if token not in kept:
            kept.append(token)
    return kept


def _split_evenly(total: int, count: int) -> tuple[int, ...]:
    """Match Lumine2's signed remainder-first split for per-slice mouse motion."""
    if count <= 0:
        return ()
    base, remainder = divmod(abs(total), count)
    direction = 1 if total >= 0 else -1
    return tuple(direction * (base + (index < remainder)) for index in range(count))


def build_plan(chunk, *, look_scale: float = 1.0, max_look: int = LOOK_LIMIT,
               held_before: tuple[str, ...] = (), native_keys: bool = False) -> Plan:
    """Expand a parsed chunk; unknown or OS-level tokens are dropped and reported.

    ``held_before`` is what is still physically down from the previous chunk, so
    the first slot only releases keys the model no longer asks for. That is what
    lets a repeated key stay held through the capture/inference gap.
    """
    blocked: list[str] = []
    segments: list[Segment] = []
    previous: tuple[str, ...] = tuple(
        k for k in held_before if k in _BUTTONS or trail_name(k) is not None)
    for group in chunk.steps:
        kept: list[str] = []
        # The original six-slot policy may press opposite directions together.
        # Dropping only one would turn a cancellation into a movement.
        for token in (dict.fromkeys(group) if native_keys else _drop_conflicts(tuple(group))):
            if token in _OS_KEYS or (trail_name(token) is None and token not in _BUTTONS):
                blocked.append(token)
                continue
            kept.append(token)
        held = tuple(kept)
        segments.append(Segment(tuple(k for k in previous if k not in held),
                                tuple(k for k in held if k not in previous), held))
        previous = held
    dx = max(-max_look, min(max_look, round(chunk.dx * look_scale)))
    dy = max(-max_look, min(max_look, round(chunk.dy * look_scale)))
    return Plan((dx, dy), max(-5, min(5, chunk.dz)), tuple(segments), tuple(dict.fromkeys(blocked)))


class NativeInput:
    """Foreground-only keyboard/mouse dispatch for one explicitly targeted window."""

    def __init__(self, target: WindowRef, desktop: WindowState, *,
                 native_lumine_timing: bool = False) -> None:
        if type(native_lumine_timing) is not bool:
            raise TypeError("native_lumine_timing must be a bool")
        import pydirectinput

        self.target = target
        self.desktop = desktop
        self._lib = pydirectinput
        self._release = getattr(pydirectinput.keyUp, "__wrapped__", pydirectinput.keyUp)
        self._held: set[str] = set()
        self._buttons: set[str] = set()
        # Opt-in for the Lumine2 protocol's six 33 ms mouse-turn slices. The
        # public attribute can also be set by the MCP-side driver setup.
        self.native_lumine_timing = native_lumine_timing
        # Every physical transition, with a monotonic stamp. `held_ms` in a
        # receipt measures one call; this measures the keyboard. The two differ
        # by every carried key across an inference gap, which is exactly the
        # number a walk test has to report.
        self.journal: list[dict] = []

    @property
    def native_lumine_timing(self) -> bool:
        """Whether camera motion follows Lumine2's six action slices."""
        return self._native_lumine_timing

    @native_lumine_timing.setter
    def native_lumine_timing(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise TypeError("native_lumine_timing must be a bool")
        self._native_lumine_timing = enabled

    def _note(self, token: str, op: str) -> None:
        self.journal.append({'t': monotonic(), 'wall': time(), 'op': op, 'key': token})

    # -- guards ---------------------------------------------------------
    def is_target_active(self) -> bool:
        return self.desktop.is_active(self.target)

    def stop_requested(self) -> bool:
        return self.desktop.key_held(VK_F8)

    def _check(self) -> None:
        if self.stop_requested():
            raise InputRefused(MoveStatus.CANCELLED)
        if not self.is_target_active():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)

    # -- primitives -----------------------------------------------------
    def _send_mouse(self, flag: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
        lib = self._lib
        extra = ctypes.c_ulong(0)
        payload = lib.Input_I()
        payload.mi = lib.MouseInput(dx, dy, data, flag, 0, ctypes.pointer(extra))
        event = lib.Input(0, payload)
        if lib.SendInput(1, ctypes.pointer(event), ctypes.sizeof(event)) != 1:
            raise RuntimeError("Windows did not accept the mouse event.")

    def press(self, token: str) -> None:
        if token in _BUTTONS:
            self._check()
            if token == "LB" and not self.desktop.cursor_in_client(self.target):
                raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
            self._send_mouse(_MOVE_FLAGS[_BUTTONS[token]])
            self._buttons.add(token)
            self._note(token, 'down')
            return
        name = trail_name(token)
        if name is None:
            raise InputRefused(MoveStatus.INPUT_BUSY)
        self._check()
        self._lib.keyDown(name, _pause=False)
        self._held.add(token)
        self._note(token, 'down')

    def release(self, token: str) -> None:
        if token in _BUTTONS:
            if token not in self._buttons:
                return
            self._send_mouse(_UP_FLAGS[_BUTTONS[token]])
            self._buttons.discard(token)
            self._note(token, 'up')
            return
        name = trail_name(token)
        if name is None or token not in self._held:
            return
        # Releasing a possibly-held key must not depend on cursor position.
        if self._release(name, _pause=False) is False:
            # pydirectinput may report a rejected SendInput without raising.
            # Retain ownership so release_all(), receipts, and callers do not
            # incorrectly forget a key that may still be physically down.
            raise RuntimeError(f"Windows did not accept key-up for {token!r}.")
        self._held.discard(token)
        self._note(token, 'up')

    def release_all(self) -> None:
        for token in tuple(self._held) + tuple(self._buttons):
            try:
                self.release(token)
            except (OSError, RuntimeError):
                pass

    def click_at(self, x: float, y: float) -> None:
        """Click one normalized client point; the target must already be foreground."""
        self._check()
        expected = self.desktop.place_cursor_at_client(self.target, x, y)
        if expected is None:
            raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
        if not self.desktop.cursor_matches_client(self.target, x, y, expected):
            raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
        self._send_mouse(0x0002)   # LEFTDOWN
        sleep(0.04)
        self._send_mouse(0x0004)   # LEFTUP

    def recenter(self) -> None:
        """Bring the cursor back into the client area without activating anything."""
        if not self.desktop.cursor_in_client(self.target):
            self.desktop.place_cursor_at_client(self.target, 0.5, 0.5)

    # -- chunk ----------------------------------------------------------
    def apply_look(self, dx: int, dy: int) -> None:
        if not dx and not dy:
            return
        self._check()
        # Split large per-mille displacements into a few steady sub-moves.
        parts = max(1, (max(abs(dx), abs(dy)) + 199) // 200)
        for index in range(parts):
            step_x = round(dx * (index + 1) / parts) - round(dx * index / parts)
            step_y = round(dy * (index + 1) / parts) - round(dy * index / parts)
            if step_x or step_y:
                self._send_mouse(_MOUSEEVENTF_MOVE, step_x, step_y)
            if index + 1 < parts:
                sleep(0.012)

    def apply_wheel(self, notches: int) -> None:
        if notches:
            self._check()
            self._send_mouse(_MOUSEEVENTF_WHEEL, data=notches * _WHEEL_NOTCH)

    @property
    def held(self) -> tuple[str, ...]:
        return tuple(sorted(self._held | self._buttons))

    def execute(self, plan: Plan, *, slot_ms: int = SLOT_MS, cancel_check=None,
                carry: bool = False) -> dict:
        """Hold each slot for ``slot_ms``; common keys stay down across boundaries.

        With ``carry`` the keys of the last slot are left physically down so a
        repeated key keeps the character moving while the next frame is captured
        and inferred. The caller must release them (deadline, focus loss, F8).
        """
        if not 10 <= slot_ms <= 500:
            raise ValueError("slot_ms must be in [10, 500]")
        if self.native_lumine_timing:
            return self._execute_native_lumine(plan, slot_ms=slot_ms,
                                               cancel_check=cancel_check, carry=carry)
        self._check()
        started = monotonic()
        if plan.wheel:
            self.apply_wheel(plan.wheel)
        self.apply_look(*plan.look)
        try:
            for index, segment in enumerate(plan.segments):
                for token in segment.up:
                    self.release(token)
                for token in segment.down:
                    self.press(token)
                target_at = started + (index + 1) * slot_ms / 1000
                while (remaining := target_at - monotonic()) > 0:
                    sleep(min(remaining, 0.004))
                if cancel_check is not None:
                    cancel_check()
        except BaseException:
            self.release_all()
            raise
        if not carry:
            self.release_all()
        return {"slots": len(plan.segments), "held_ms": round((monotonic() - started) * 1000, 1),
                "keys": list(plan.keys), "buttons": list(plan.buttons),
                "blocked": list(plan.blocked), "carried": list(self.held) if carry else []}

    def _execute_native_lumine(self, plan: Plan, *, slot_ms: int,
                               cancel_check=None, carry: bool = False) -> dict:
        """Dispatch camera deltas alongside the six Lumine2 key-time slices.

        Upstream ``action_protocol.split_evenly`` sends every X/Y unit exactly
        once, with signed remainders assigned to the earliest slices. Wheel
        dispatch deliberately remains the legacy whole-batch operation: this
        driver receives a padded six-group Chunk and cannot recover the source
        reply's original keyboard-slice count used by the upstream wheel rule.
        """
        count = len(plan.segments)
        mouse_x = _split_evenly(plan.look[0], count)
        mouse_y = _split_evenly(plan.look[1], count)
        try:
            self._check()
            if cancel_check is not None:
                cancel_check()
            started = monotonic()
            if plan.wheel:
                self.apply_wheel(plan.wheel)
            for index, segment in enumerate(plan.segments):
                self._check()
                for token in segment.up:
                    self.release(token)
                for token in segment.down:
                    self.press(token)
                dx, dy = mouse_x[index], mouse_y[index]
                if dx or dy:
                    self._check()
                    self._send_mouse(_MOUSEEVENTF_MOVE, dx, dy)
                target_at = started + (index + 1) * slot_ms / 1000
                while (remaining := target_at - monotonic()) > 0:
                    sleep(min(remaining, 0.004))
                # Recheck emergency-stop/focus at every boundary, including
                # the last one, before an optional cancellation callback.
                self._check()
                if cancel_check is not None:
                    cancel_check()
        except BaseException:
            self.release_all()
            raise
        if not carry:
            self.release_all()
        return {"slots": len(plan.segments), "held_ms": round((monotonic() - started) * 1000, 1),
                "keys": list(plan.keys), "buttons": list(plan.buttons),
                "blocked": list(plan.blocked), "carried": list(self.held)}


@contextmanager
def exclusive_session(driver: NativeInput):
    """Guarantee every key and button is released, even on interrupt."""
    try:
        yield driver
    finally:
        driver.release_all()
