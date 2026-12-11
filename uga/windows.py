"""Windows foreground window guard and PyDirectInput keyboard backend."""

from __future__ import annotations

import ctypes
import math
import re
import sys
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol

from .movement import InputRefused, MoveStatus


@dataclass(frozen=True, slots=True)
class WindowRef:
    pid: int
    hwnd: int

    def __str__(self) -> str:
        return f"{self.pid}:0x{self.hwnd:X}"

    @classmethod
    def parse(cls, text: str) -> WindowRef:
        if not re.fullmatch(r"[0-9]{1,10}:0[xX][0-9a-fA-F]{1,16}", text):
            raise ValueError("target must be PID:0xHWND, as printed by 'uga windows'")
        pid, hwnd = text.split(":")
        ref = cls(int(pid), int(hwnd, 16))
        if not 0 < ref.pid <= 0xFFFFFFFF or not 0 < ref.hwnd < 1 << (8 * ctypes.sizeof(ctypes.c_void_p)):
            raise ValueError("target PID or window handle is out of range")
        return ref


@dataclass(frozen=True, slots=True)
class WindowInfo:
    ref: WindowRef
    title: str


class WindowState(Protocol):
    def is_active(self, ref: WindowRef) -> bool: ...

    def key_held(self, vk: int) -> bool: ...

    def cursor_in_client(self, ref: WindowRef) -> bool: ...

    def place_cursor_at_client(self, ref: WindowRef, x: float, y: float) -> tuple[int, int] | None: ...

    def cursor_matches_client(self, ref: WindowRef, x: float, y: float, expected: tuple[int, int]) -> bool: ...


@contextmanager
def physical_pixels(user32=None):
    """Use unscaled Win32 coordinates without changing process DPI policy."""
    api = ctypes.WinDLL("user32", use_last_error=True) if user32 is None else user32
    set_context = api.SetThreadDpiAwarenessContext
    set_context.argtypes = [ctypes.c_void_p]
    set_context.restype = ctypes.c_void_p
    # Win10 1703+ per-monitor-v2; per-monitor-v1 for earlier supporting builds.
    previous = set_context(-4) or set_context(-3)
    if not previous:
        raise OSError("Cannot select physical-pixel DPI awareness for this thread.")
    try:
        yield
    finally:
        set_context(previous)


class WindowsDesktop:
    """Query windows and place the cursor without activating a window."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Live input and window listing require Windows.")
        user32 = self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        for name, argtypes, restype in (
            ("EnumWindows", [self._enum_proc, wintypes.LPARAM], wintypes.BOOL),
            ("GetForegroundWindow", [], wintypes.HWND),
            ("IsWindowVisible", [wintypes.HWND], wintypes.BOOL),
            ("IsIconic", [wintypes.HWND], wintypes.BOOL),
            ("GetWindowThreadProcessId", [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            ("GetWindowTextLengthW", [wintypes.HWND], ctypes.c_int),
            ("GetWindowTextW", [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            ("GetAsyncKeyState", [ctypes.c_int], ctypes.c_short),
            ("GetCursorPos", [ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
            ("SetCursorPos", [ctypes.c_int, ctypes.c_int], wintypes.BOOL),
            ("WindowFromPoint", [wintypes.POINT], wintypes.HWND),
            ("GetAncestor", [wintypes.HWND, wintypes.UINT], wintypes.HWND),
            ("ScreenToClient", [wintypes.HWND, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
            ("ClientToScreen", [wintypes.HWND, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
            ("GetClientRect", [wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
        ):
            func = getattr(user32, name)
            func.argtypes = argtypes
            func.restype = restype

    def _pid(self, hwnd: int) -> int:
        pid = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value

    def is_active(self, ref: WindowRef) -> bool:
        api = self._user32
        return (
            self._pid(ref.hwnd) == ref.pid
            and bool(api.IsWindowVisible(ref.hwnd))
            and not api.IsIconic(ref.hwnd)
            and api.GetForegroundWindow() == ref.hwnd
        )

    def activate(self, ref: WindowRef) -> bool:
        """Restore and foreground the target; used only by an explicitly enabled loop."""
        api = self._user32
        if self._pid(ref.hwnd) != ref.pid or not api.IsWindowVisible(ref.hwnd):
            return False
        if api.IsIconic(ref.hwnd):
            api.ShowWindowAsync(ref.hwnd, 9)  # SW_RESTORE
        if api.SetForegroundWindow(ref.hwnd) and self.is_active(ref):
            return True
        # Windows only honours a foreground change from the foreground thread or
        # a process that received recent input; borrow that thread's input state.
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        foreground = api.GetForegroundWindow()
        try:
            current = kernel.GetCurrentThreadId()
            owner = api.GetWindowThreadProcessId(foreground, None) if foreground else 0
            attached = bool(owner and owner != current and api.AttachThreadInput(current, owner, True))
            try:
                api.BringWindowToTop(ref.hwnd)
                api.SetForegroundWindow(ref.hwnd)
            finally:
                if attached:
                    api.AttachThreadInput(current, owner, False)
        except (AttributeError, OSError):
            pass
        if self.is_active(ref):
            return True
        try:
            api.SwitchToThisWindow(ref.hwnd, True)  # Undocumented but stable fallback.
        except (AttributeError, OSError):
            return False
        return self.is_active(ref)

    def key_held(self, vk: int) -> bool:
        return bool(self._user32.GetAsyncKeyState(vk) & 0x8000)

    def cursor_in_client(self, ref: WindowRef) -> bool:
        api = self._user32
        point, client = wintypes.POINT(), wintypes.RECT()
        try:
            with physical_pixels(api):
                if not api.GetCursorPos(ctypes.byref(point)):
                    return False
                over = api.WindowFromPoint(point)
                return bool(over and api.GetAncestor(over, 2) == ref.hwnd  # GA_ROOT
                            and api.ScreenToClient(ref.hwnd, ctypes.byref(point))
                            and api.GetClientRect(ref.hwnd, ctypes.byref(client))
                            and client.left <= point.x < client.right and client.top <= point.y < client.bottom)
        except (AttributeError, OSError):
            return False

    def _client_screen_point(self, ref: WindowRef, x: float, y: float) -> wintypes.POINT | None:
        """Resolve a point in the caller's physical-pixel DPI context."""
        api = self._user32
        if not self.is_active(ref):
            return None
        bounds = wintypes.RECT()
        if not api.GetClientRect(ref.hwnd, ctypes.byref(bounds)):
            return None
        width, height = bounds.right - bounds.left, bounds.bottom - bounds.top
        if width <= 0 or height <= 0:
            return None
        point = wintypes.POINT(bounds.left + round((width - 1) * x), bounds.top + round((height - 1) * y))
        if not api.ClientToScreen(ref.hwnd, ctypes.byref(point)):
            return None
        hit = api.WindowFromPoint(point)
        if not hit or api.GetAncestor(hit, 2) != ref.hwnd or self._pid(hit) != ref.pid:  # GA_ROOT
            return None
        return point

    def place_cursor_at_client(self, ref: WindowRef, x: float, y: float) -> tuple[int, int] | None:
        api = self._user32
        try:
            with physical_pixels(api):
                point = self._client_screen_point(ref, x, y)
                if point is None or not self.is_active(ref):
                    return None
                for attempt in range(2):
                    api.SetCursorPos(point.x, point.y)
                    cursor = wintypes.POINT()
                    if api.GetCursorPos(ctypes.byref(cursor)) and abs(cursor.x-point.x) <= 1 and abs(cursor.y-point.y) <= 1:
                        break
                else:
                    return None
                # Unity reads the absolute SendInput stream as well as the OS cursor.
                sx = api.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
                sy = api.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
                sw = max(1, api.GetSystemMetrics(78))
                sh = max(1, api.GetSystemMetrics(79))
                dx = round((point.x - sx) * 65535 / max(1, sw - 1))
                dy = round((point.y - sy) * 65535 / max(1, sh - 1))
                class _MI(ctypes.Structure):
                    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]
                class _INPUT(ctypes.Structure):
                    _fields_ = [("type", wintypes.DWORD), ("mi", _MI)]
                if api.SendInput(1, ctypes.byref(_INPUT(0, _MI(dx, dy, 0, 0x0001|0x8000|0x4000, 0, None))), ctypes.sizeof(_INPUT)) != 1:
                    return None
                cursor = wintypes.POINT()
                if not api.GetCursorPos(ctypes.byref(cursor)) or abs(cursor.x-point.x) > 1 or abs(cursor.y-point.y) > 1:
                    return None
                return point.x, point.y
        except (AttributeError, OSError):
            return None

    def cursor_matches_client(self, ref: WindowRef, x: float, y: float, expected: tuple[int, int]) -> bool:
        api = self._user32
        try:
            with physical_pixels(api):
                point = self._client_screen_point(ref, x, y)
                cursor = wintypes.POINT()
                return bool(point is not None and (point.x, point.y) == expected
                            and api.GetCursorPos(ctypes.byref(cursor)) and (cursor.x, cursor.y) == expected)
        except (AttributeError, OSError):
            return False

    def windows(self) -> list[WindowInfo]:
        api = self._user32
        found: list[WindowInfo] = []

        @self._enum_proc
        def visit(hwnd: int, _data: int) -> bool:
            if not api.IsWindowVisible(hwnd):
                return True
            length = api.GetWindowTextLengthW(hwnd)
            if length > 0:
                title = ctypes.create_unicode_buffer(length + 1)
                if api.GetWindowTextW(hwnd, title, len(title)) > 0 and (pid := self._pid(hwnd)):
                    found.append(WindowInfo(WindowRef(pid, hwnd), title.value))
            return True

        if not api.EnumWindows(visit, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        return found


VK_F8 = 0x77
_MODIFIERS = (0x10, 0x11, 0x12, 0x5B, 0x5C)  # Shift, Ctrl, Alt, Win keys
_VK = {
    "w": 0x57, "s": 0x53, "a": 0x41, "d": 0x44, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "e": 0x45, "f": 0x46, "space": 0x20, "esc": 0x1B, "mouse_left": 0x01,
}
_LOOK_LIMIT = 240
_MOUSEEVENTF_MOVE = 0x0001


class WindowsKeyboard:
    """Send allowlisted game controls to the current foreground input stream."""

    def __init__(self, target: WindowRef, desktop: WindowState) -> None:
        try:
            if version("PyDirectInput") != "1.0.4":
                raise RuntimeError("Live input requires PyDirectInput 1.0.4; use requirements-windows.txt.")
            import pydirectinput
        except (PackageNotFoundError, ImportError) as exc:
            raise RuntimeError("Install the optional Windows dependency: python -m pip install -r requirements-windows.txt") from exc
        # keyUp's outer wrapper can refuse at the cursor failsafe corner. Keep that guard
        # on keyDown, but make releasing a possibly-held key unconditional on cursor/focus.
        release = getattr(pydirectinput.keyUp, "__wrapped__", None)
        if not callable(release):
            raise RuntimeError("Unsupported PyDirectInput keyUp API; refusing live input.")
        self.target = target
        self.desktop = desktop
        self._keyboard = pydirectinput
        self._release = release

    def is_target_active(self) -> bool:
        return self.desktop.is_active(self.target)

    def stop_requested(self) -> bool:
        return self.desktop.key_held(VK_F8)

    def _mouse_event(self, flag: int, extra: ctypes.c_ulong, dx: int = 0, dy: int = 0):
        lib = self._keyboard
        payload = lib.Input_I()
        payload.mi = lib.MouseInput(dx, dy, 0, flag, 0, ctypes.pointer(extra))
        return lib.Input(0, payload)

    def _mouse_button(self, flag: int) -> None:
        # The public mouseDown/mouseUp helpers discard the SendInput result.
        extra = ctypes.c_ulong(0)
        event = self._mouse_event(flag, extra)
        if self._keyboard.SendInput(1, ctypes.pointer(event), ctypes.sizeof(event)) != 1:
            raise RuntimeError("Windows did not accept the requested mouse button event.")

    def _guard_pointer(self) -> None:
        if self.stop_requested():
            raise InputRefused(MoveStatus.CANCELLED)
        if any(self.desktop.key_held(code) for code in (*_MODIFIERS, 0x01, 0x02, 0x04, 0x05, 0x06)):
            raise InputRefused(MoveStatus.INPUT_BUSY)
        try:
            self._keyboard.failSafeCheck()
        except self._keyboard.FailSafeException as exc:
            raise InputRefused(MoveStatus.CANCELLED) from exc
        if not self.is_target_active():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)

    def look(self, dx: int, dy: int) -> None:
        """Apply one bounded relative motion; game sensitivity determines the angle."""
        if any(type(delta) is not int or not -_LOOK_LIMIT <= delta <= _LOOK_LIMIT for delta in (dx, dy)):
            raise ValueError("Relative motion requires integer offsets from -240 through 240.")
        self._guard_pointer()
        extra = ctypes.c_ulong(0)
        event = self._mouse_event(_MOUSEEVENTF_MOVE, extra, dx, dy)
        if self._keyboard.SendInput(1, ctypes.pointer(event), ctypes.sizeof(event)) != 1:
            raise RuntimeError("Windows did not accept the requested relative motion.")

    def click_client(self, x: float, y: float) -> None:
        """Click the matching visible client pixel, without activating the target."""
        if any(type(coord) not in (int, float) or not 0 <= coord <= 1 or not math.isfinite(coord)
               for coord in (x, y)):
            raise ValueError("Client click requires finite normalized coordinates from 0 through 1.")
        self._guard_pointer()
        expected = self.desktop.place_cursor_at_client(self.target, x, y)
        if expected is None:
            self._guard_pointer()
            raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
        self._guard_pointer()
        if not self.desktop.cursor_matches_client(self.target, x, y, expected):
            self._guard_pointer()
            raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
        if not self.is_target_active():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)

        lib = self._keyboard
        extra = ctypes.c_ulong(0)
        down = self._mouse_event(lib.MOUSEEVENTF_LEFTDOWN, extra)
        up = self._mouse_event(lib.MOUSEEVENTF_LEFTUP, extra)
        events = (type(down) * 2)(down, up)
        try:
            accepted = lib.SendInput(2, events, ctypes.sizeof(down))
        except BaseException:
            # An interrupted dispatch has unknown effects. Release without rechecking focus.
            self._release_after_click_failure()
            raise
        if accepted != 2:
            if accepted != 0:
                self._release_after_click_failure()
            raise RuntimeError("Windows did not accept the complete client click.")

    def _release_after_click_failure(self) -> None:
        try:
            self._mouse_button(self._keyboard.MOUSEEVENTF_LEFTUP)
        except Exception as exc:
            raise RuntimeError("Windows did not complete the client click or confirm button release.") from exc

    def key_down(self, key: str) -> None:
        if key not in _VK:
            raise ValueError(f"Not an allowed game control: {key!r}")
        if any(self.desktop.key_held(code) for code in (*_MODIFIERS, _VK[key])):
            raise InputRefused(MoveStatus.INPUT_BUSY)
        if self.stop_requested():
            raise InputRefused(MoveStatus.CANCELLED)
        if not self.is_target_active():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)
        if key == "mouse_left" and not self.desktop.cursor_in_client(self.target):
            raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
        try:
            if key == "mouse_left":
                self._keyboard.failSafeCheck()
                if not self.is_target_active():
                    raise InputRefused(MoveStatus.TARGET_INACTIVE)
                self._mouse_button(self._keyboard.MOUSEEVENTF_LEFTDOWN)
                return
            accepted = self._keyboard.keyDown(key, _pause=False)
        except self._keyboard.FailSafeException as exc:
            raise InputRefused(MoveStatus.CANCELLED) from exc
        if accepted is not True:
            raise RuntimeError(f"Windows did not accept all key-down events for {key!r}.")

    def key_up(self, key: str) -> None:
        if key not in _VK:
            raise ValueError(f"Not an allowed game control: {key!r}")
        if key == "mouse_left":
            self._mouse_button(self._keyboard.MOUSEEVENTF_LEFTUP)
            return
        if self._release(key, _pause=False) is not True:
            raise RuntimeError(f"Windows did not accept all key-up events for {key!r}.")
