"""Pure-ctypes Win32 foreground client BitBlt capture and focus helpers.

Self-contained replacement for legacy pywin32-dependent native_capture.py.
Requires only ctypes, Pillow, and numpy (no pywin32 dependency).
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from .windows import WindowRef, physical_pixels

if TYPE_CHECKING:
    from PIL.Image import Image

SRCCOPY = 0x00CC0020
DI_NORMAL = 0x0003
SW_RESTORE = 9
CURSOR_SHOWING = 0x00000001


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("planes", ctypes.c_uint16),
        ("bit_count", ctypes.c_uint16),
        ("compression", ctypes.c_uint32),
        ("size_image", ctypes.c_uint32),
        ("x_pixels_per_meter", ctypes.c_int32),
        ("y_pixels_per_meter", ctypes.c_int32),
        ("colors_used", ctypes.c_uint32),
        ("colors_important", ctypes.c_uint32),
    ]


class _BitmapInfo(ctypes.Structure):
    _fields_ = [("header", _BitmapInfoHeader), ("colors", ctypes.c_uint32 * 1)]


class _CursorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", wintypes.HANDLE),
        ("ptScreenPos", wintypes.POINT),
    ]


class _IconInfo(ctypes.Structure):
    _fields_ = [
        ("fIcon", wintypes.BOOL),
        ("xHotspot", wintypes.DWORD),
        ("yHotspot", wintypes.DWORD),
        ("hbmMask", wintypes.HBITMAP),
        ("hbmColor", wintypes.HBITMAP),
    ]


class Win32GuiShim:
    """Minimal win32gui-compatible subset backed by pure ctypes."""

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)

    def IsWindow(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindow(wintypes.HWND(hwnd)))

    def IsIconic(self, hwnd: int) -> bool:
        return bool(self._user32.IsIconic(wintypes.HWND(hwnd)))

    def GetForegroundWindow(self) -> int:
        return int(self._user32.GetForegroundWindow())

    def GetWindowText(self, hwnd: int) -> str:
        length = int(self._user32.GetWindowTextLengthW(wintypes.HWND(hwnd)))
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        self._user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
        return buf.value


class Win32ProcessShim:
    """Minimal win32process-compatible subset backed by pure ctypes."""

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)

    def GetWindowThreadProcessId(self, hwnd: int) -> tuple[int, int]:
        pid = wintypes.DWORD(0)
        tid = int(self._user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid)))
        return tid, int(pid.value)


def async_key_held(vk: int) -> bool:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    return bool(user32.GetAsyncKeyState(int(vk)) & 0x8000)


def force_focus_hwnd(hwnd: int, timeout_s: float = 1.5) -> bool:
    """Reliably bring target HWND to foreground using AttachThreadInput."""
    if sys.platform != "win32":
        raise RuntimeError("force_focus_hwnd requires Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    with physical_pixels():
        if not user32.IsWindow(wintypes.HWND(hwnd)):
            raise RuntimeError(f"Target HWND {hwnd} is no longer valid")
        if user32.IsIconic(wintypes.HWND(hwnd)):
            user32.ShowWindow(wintypes.HWND(hwnd), SW_RESTORE)
        fg = int(user32.GetForegroundWindow())
        if fg == hwnd:
            return True
        fg_tid = int(user32.GetWindowThreadProcessId(wintypes.HWND(fg), None)) if fg else 0
        cur_tid = int(kernel32.GetCurrentThreadId())
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        try:
            user32.BringWindowToTop(wintypes.HWND(hwnd))
            user32.SetForegroundWindow(wintypes.HWND(hwnd))
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if int(user32.GetForegroundWindow()) == hwnd:
                return True
            time.sleep(0.02)
        return int(user32.GetForegroundWindow()) == hwnd


def capture_native_bgr(ref: WindowRef, *, draw_cursor: bool = True) -> np.ndarray:
    """Capture foreground client area as contiguous BGR uint8 ndarray with optional cursor."""
    if sys.platform != "win32":
        raise RuntimeError("capture_native_bgr requires Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    with physical_pixels():
        hwnd = ref.hwnd
        if int(user32.GetForegroundWindow()) != hwnd:
            raise RuntimeError("Refusing screen capture: selected game is not foreground")
        if user32.IsIconic(wintypes.HWND(hwnd)):
            raise RuntimeError("Refusing screen capture: selected game is minimized")
        rect = wintypes.RECT()
        if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            raise RuntimeError("GetClientRect failed for selected game")
        w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Invalid game client size: {w}x{h}")
        origin = wintypes.POINT(0, 0)
        if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin)):
            raise RuntimeError("ClientToScreen failed for selected game")
        left, top = int(origin.x), int(origin.y)

        buffer_size = w * h * 4
        info = _BitmapInfo()
        info.header = _BitmapInfoHeader(
            ctypes.sizeof(_BitmapInfoHeader), w, -h, 1, 32, 0, buffer_size, 0, 0, 0, 0
        )
        hdc_screen = user32.GetDC(None)
        if not hdc_screen:
            raise RuntimeError("GetDC(0) failed")
        mem_dc = gdi32.CreateCompatibleDC(hdc_screen)
        bitmap = None
        previous = None
        try:
            if not mem_dc:
                raise RuntimeError("CreateCompatibleDC failed")
            bits = ctypes.c_void_p()
            bitmap = gdi32.CreateDIBSection(
                mem_dc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0
            )
            if not bitmap or not bits.value:
                raise RuntimeError("CreateDIBSection failed")
            previous = gdi32.SelectObject(mem_dc, bitmap)
            if not gdi32.BitBlt(mem_dc, 0, 0, w, h, hdc_screen, left, top, SRCCOPY):
                raise RuntimeError("BitBlt failed")

            if draw_cursor:
                ci = _CursorInfo()
                ci.cbSize = ctypes.sizeof(_CursorInfo)
                if user32.GetCursorInfo(ctypes.byref(ci)) and (ci.flags & CURSOR_SHOWING) and ci.hCursor:
                    rel_x = int(ci.ptScreenPos.x) - left
                    rel_y = int(ci.ptScreenPos.y) - top
                    if -64 <= rel_x < w + 64 and -64 <= rel_y < h + 64:
                        ii = _IconInfo()
                        if user32.GetIconInfo(ci.hCursor, ctypes.byref(ii)):
                            try:
                                user32.DrawIconEx(
                                    mem_dc,
                                    rel_x - int(ii.xHotspot),
                                    rel_y - int(ii.yHotspot),
                                    ci.hCursor,
                                    0,
                                    0,
                                    0,
                                    None,
                                    DI_NORMAL,
                                )
                            finally:
                                if ii.hbmMask:
                                    gdi32.DeleteObject(ii.hbmMask)
                                if ii.hbmColor:
                                    gdi32.DeleteObject(ii.hbmColor)

            gdi32.GdiFlush()
            raw = ctypes.string_at(bits, buffer_size)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
            bgr = np.ascontiguousarray(arr[:, :, :3])
        finally:
            if previous is not None and mem_dc:
                gdi32.SelectObject(mem_dc, previous)
            if bitmap:
                gdi32.DeleteObject(bitmap)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, hdc_screen)

        if int(user32.GetForegroundWindow()) != hwnd or user32.IsIconic(wintypes.HWND(hwnd)):
            raise RuntimeError("Game lost focus during screen capture")
        return bgr


def capture_native_pil(ref: WindowRef, *, draw_cursor: bool = True) -> Image:
    from PIL import Image
    bgr = capture_native_bgr(ref, draw_cursor=draw_cursor)
    return Image.fromarray(bgr[:, :, ::-1], mode="RGB")
