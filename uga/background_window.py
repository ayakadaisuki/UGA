"""Experimental background-only window capture and keyboard message bridge.

This module never activates a window and never calls SendInput, SetCursorPos,
mouse_event, or WM_ACTIVATE. Keyboard posts are asynchronous best-effort
WM_KEYDOWN/WM_KEYUP messages addressed to one PID/HWND. A successful post means
only that Windows accepted the message into the target thread's queue; it does
not prove the game consumed it. Games using Raw Input/DirectInput may ignore it.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import asdict, dataclass
from time import sleep
from typing import Callable

from .session import read_frame
from .windows import WindowRef

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
MAPVK_VK_TO_VSC = 0
MAX_HOLD_MS = 1000
SW_SHOWNOACTIVATE = 4

# Keep the bridge deliberately narrow: no interaction, combat, skill, jump,
# sprint, mouse, or operating-system shortcut keys.
KEYS: dict[str, int] = {
    "W": 0x57, "A": 0x41, "S": 0x53, "D": 0x44,
    "M": 0x4D, "ESC": 0x1B,
}


class BackgroundWindowError(RuntimeError):
    """The exact target window is no longer usable as a background target."""


class BackgroundPostError(OSError):
    """PostMessageW rejected a targeted key message."""


@dataclass(frozen=True, slots=True)
class KeyPostReceipt:
    target: str
    key: str
    hold_ms: int
    down_accepted: bool
    up_accepted: bool
    foreground_before: int
    foreground_after: int
    effect: str = "unverified"

    def as_dict(self) -> dict:
        return asdict(self)


class BackgroundWindowSession:
    """Capture and post short keys to a visible, non-foreground window only.

    ``capture`` uses the existing PrintWindow-backed ``read_frame`` path and
    verifies that this exact PID/HWND remains in the background. ``tap_key``
    posts a paired keydown/keyup with a bounded hold. It intentionally does not
    send WM_ACTIVATE: prior experiments found that activation messages can have
    unexplained cursor side effects, while a background key post should not
    disturb the foreground application.
    """

    def __init__(self, target: WindowRef, *, api=None,
                 capture_fn: Callable[..., object] | None = None,
                 sleep_fn: Callable[[float], None] = sleep) -> None:
        if (not isinstance(target, WindowRef) or type(target.pid) is not int or target.pid <= 0
                or type(target.hwnd) is not int or target.hwnd <= 0):
            raise ValueError("an explicit positive PID/HWND target is required")
        if api is None:
            if sys.platform != "win32":
                raise RuntimeError("background window input requires Windows")
            api = ctypes.WinDLL("user32", use_last_error=True)
            self._configure(api)
        self.target = target
        self._api = api
        self._capture_fn = capture_fn or read_frame
        self._sleep = sleep_fn

    @staticmethod
    def _configure(api) -> None:
        hwnd = wintypes.HWND
        for name, argtypes, restype in (
            ("IsWindow", [hwnd], wintypes.BOOL),
            ("IsWindowVisible", [hwnd], wintypes.BOOL),
            ("IsIconic", [hwnd], wintypes.BOOL),
            ("GetWindowThreadProcessId", [hwnd, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            ("GetForegroundWindow", [], hwnd),
            ("MapVirtualKeyW", [wintypes.UINT, wintypes.UINT], wintypes.UINT),
            ("PostMessageW", [hwnd, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM], wintypes.BOOL),
            ("ShowWindowAsync", [hwnd, ctypes.c_int], wintypes.BOOL),
        ):
            function = getattr(api, name)
            function.argtypes = argtypes
            function.restype = restype

    def _window_pid(self, hwnd: int) -> int:
        if not hwnd:
            return 0
        pid = wintypes.DWORD()
        if not self._api.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
            return 0
        return int(pid.value)

    def _validate_identity(self) -> None:
        api, hwnd = self._api, self.target.hwnd
        if not api.IsWindow(hwnd):
            raise BackgroundWindowError("target HWND no longer exists")
        if self._window_pid(hwnd) != self.target.pid:
            raise BackgroundWindowError("target HWND no longer belongs to the requested PID")

    def _validate_window(self) -> None:
        self._validate_identity()
        if not self._api.IsWindowVisible(self.target.hwnd):
            raise BackgroundWindowError("target window is hidden")
        if self._api.IsIconic(self.target.hwnd):
            raise BackgroundWindowError("target window is minimized")

    def restore_nonactivating(self) -> dict:
        """Restore a hidden/minimized target without requesting foreground focus.

        This is explicit because it changes the target window's visibility. It
        refuses to run if the target already owns the foreground. The caller
        must check the returned foreground identity before capturing/typing.
        """
        self._validate_identity()
        api, hwnd = self._api, self.target.hwnd
        foreground_before = int(api.GetForegroundWindow() or 0)
        if foreground_before == hwnd or self._window_pid(foreground_before) == self.target.pid:
            raise BackgroundWindowError("target is foreground; non-activating restore refused")
        was_visible = bool(api.IsWindowVisible(hwnd))
        was_minimized = bool(api.IsIconic(hwnd))
        if was_visible and not was_minimized:
            return {"changed": False, "was_visible": True, "was_minimized": False,
                    "foreground_before": foreground_before, "foreground_after": foreground_before}
        ctypes.set_last_error(0)
        if not api.ShowWindowAsync(hwnd, SW_SHOWNOACTIVATE):
            code = ctypes.get_last_error()
            raise BackgroundWindowError(f"ShowWindowAsync(SW_SHOWNOACTIVATE) failed: {code}")
        # ShowWindowAsync queues a request; give the window thread a bounded
        # opportunity to process it while continuously guarding foreground.
        for _ in range(20):
            self._sleep(0.05)
            self._validate_identity()
            foreground_after = int(api.GetForegroundWindow() or 0)
            if foreground_after != foreground_before:
                raise BackgroundWindowError("foreground changed during non-activating restore")
            if api.IsWindowVisible(hwnd) and not api.IsIconic(hwnd):
                break
        else:
            raise BackgroundWindowError("target did not become visible and non-minimized")
        self._validate_window()
        if self._window_pid(foreground_after) == self.target.pid:
            raise BackgroundWindowError("target became foreground during non-activating restore")
        return {"changed": True, "was_visible": was_visible, "was_minimized": was_minimized,
                "foreground_before": foreground_before, "foreground_after": foreground_after}

    def _require_background(self) -> int:
        self._validate_window()
        foreground = int(self._api.GetForegroundWindow() or 0)
        if foreground == self.target.hwnd or self._window_pid(foreground) == self.target.pid:
            raise BackgroundWindowError("target is foreground; background-only operation refused")
        return foreground

    def capture(self, *, native: bool = True):
        """Return a fresh client frame without activating the target window."""
        foreground_before = self._require_background()
        frame = self._capture_fn(self.target, native=native)
        foreground_after = self._require_background()
        if foreground_after != foreground_before:
            # Another app may have changed focus while PrintWindow was running.
            # The capture itself never changes focus; require the caller to retry.
            raise BackgroundWindowError("foreground changed during capture")
        return frame

    def tap_key(self, key: str, *, hold_ms: int = 75) -> KeyPostReceipt:
        """Post one bounded, non-activating keyboard message pair to this HWND."""
        if not isinstance(key, str):
            raise TypeError("key must be a string")
        normalized = key.strip().upper()
        if normalized not in KEYS:
            raise ValueError(f"unsupported background key {key!r}; allowed: {', '.join(KEYS)}")
        if type(hold_ms) is not int or not 1 <= hold_ms <= MAX_HOLD_MS:
            raise ValueError(f"hold_ms must be an integer in 1..{MAX_HOLD_MS}")
        foreground_before = self._require_background()
        vk = KEYS[normalized]
        scan = int(self._api.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC))
        if not scan:
            raise BackgroundWindowError(f"Windows returned no scan code for {normalized}")
        down_lparam = 1 | ((scan & 0xFF) << 16)
        up_lparam = down_lparam | (1 << 30) | (1 << 31)
        api, hwnd = self._api, self.target.hwnd

        ctypes.set_last_error(0)
        down_ok = bool(api.PostMessageW(hwnd, WM_KEYDOWN, vk, down_lparam))
        if not down_ok:
            code = ctypes.get_last_error()
            raise BackgroundPostError(code, f"PostMessageW(WM_KEYDOWN {normalized}) failed", code)
        up_ok = False
        try:
            self._sleep(hold_ms / 1000)
        finally:
            # Always attempt the paired release, but only for this target HWND.
            ctypes.set_last_error(0)
            up_ok = bool(api.PostMessageW(hwnd, WM_KEYUP, vk, up_lparam))
        if not up_ok:
            code = ctypes.get_last_error()
            raise BackgroundPostError(code, f"PostMessageW(WM_KEYUP {normalized}) failed", code)
        foreground_after = int(api.GetForegroundWindow() or 0)
        return KeyPostReceipt(str(self.target), normalized, hold_ms, down_ok, up_ok,
                              foreground_before, foreground_after)
