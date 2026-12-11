# Adapted from PyDirectInput (https://github.com/learncodebygaming/pydirectinput),
# Copyright (c) 2020 Ben Johnson, MIT License, which includes code derived from
# PyAutoGUI, Copyright (c) 2014 Al Sweigart, BSD 3-Clause License.
# Integrated directly into UGA for self-contained Windows scan-code input.
"""Windows scan-code keyboard and relative mouse input via ctypes SendInput."""

from __future__ import annotations

import ctypes

if hasattr(ctypes, "windll"):
    SendInput = ctypes.windll.user32.SendInput
    MapVirtualKey = ctypes.windll.user32.MapVirtualKeyW
else:  # pragma: no cover - non-Windows import safety
    SendInput = None
    MapVirtualKey = lambda vk, mode: 0  # noqa: E731

MAPVK_VK_TO_VSC = 0
EXTENDED_KEY_OFFSET = 1024
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120
MOUSE_BUTTON_FLAGS = {
    "left": (0x0002, 0x0004),
    "middle": (0x0020, 0x0040),
    "right": (0x0008, 0x0010),
}

KEYBOARD_MAPPING = {
    "escape": 0x01,
    "esc": 0x01,
    "f1": 0x3B,
    "f2": 0x3C,
    "f3": 0x3D,
    "f4": 0x3E,
    "f5": 0x3F,
    "f6": 0x40,
    "f7": 0x41,
    "f8": 0x42,
    "f9": 0x43,
    "f10": 0x44,
    "f11": 0x57,
    "f12": 0x58,
    "printscreen": 0x37 + EXTENDED_KEY_OFFSET,
    "prntscrn": 0x37 + EXTENDED_KEY_OFFSET,
    "prtsc": 0x37 + EXTENDED_KEY_OFFSET,
    "prtscr": 0x37 + EXTENDED_KEY_OFFSET,
    "scrolllock": 0x46,
    "pause": 0xC5,
    "`": 0x29,
    "1": 0x02,
    "2": 0x03,
    "3": 0x04,
    "4": 0x05,
    "5": 0x06,
    "6": 0x07,
    "7": 0x08,
    "8": 0x09,
    "9": 0x0A,
    "0": 0x0B,
    "-": 0x0C,
    "=": 0x0D,
    "backspace": 0x0E,
    "insert": 0x52 + EXTENDED_KEY_OFFSET,
    "home": 0x47 + EXTENDED_KEY_OFFSET,
    "pageup": 0x49 + EXTENDED_KEY_OFFSET,
    "pagedown": 0x51 + EXTENDED_KEY_OFFSET,
    "numlock": 0x45,
    "divide": 0x35 + EXTENDED_KEY_OFFSET,
    "multiply": 0x37,
    "subtract": 0x4A,
    "add": 0x4E,
    "decimal": 0x53,
    "numpadenter": 0x1C + EXTENDED_KEY_OFFSET,
    "numpad1": 0x4F,
    "numpad2": 0x50,
    "numpad3": 0x51,
    "numpad4": 0x4B,
    "numpad5": 0x4C,
    "numpad6": 0x4D,
    "numpad7": 0x47,
    "numpad8": 0x48,
    "numpad9": 0x49,
    "numpad0": 0x52,
    "tab": 0x0F,
    "q": 0x10,
    "w": 0x11,
    "e": 0x12,
    "r": 0x13,
    "t": 0x14,
    "y": 0x15,
    "u": 0x16,
    "i": 0x17,
    "o": 0x18,
    "p": 0x19,
    "[": 0x1A,
    "]": 0x1B,
    "\\": 0x2B,
    "del": 0x53 + EXTENDED_KEY_OFFSET,
    "delete": 0x53 + EXTENDED_KEY_OFFSET,
    "end": 0x4F + EXTENDED_KEY_OFFSET,
    "capslock": 0x3A,
    "a": 0x1E,
    "s": 0x1F,
    "d": 0x20,
    "f": 0x21,
    "g": 0x22,
    "h": 0x23,
    "j": 0x24,
    "k": 0x25,
    "l": 0x26,
    ";": 0x27,
    "'": 0x28,
    "enter": 0x1C,
    "return": 0x1C,
    "shift": 0x2A,
    "shiftleft": 0x2A,
    "z": 0x2C,
    "x": 0x2D,
    "c": 0x2E,
    "v": 0x2F,
    "b": 0x30,
    "n": 0x31,
    "m": 0x32,
    ",": 0x33,
    ".": 0x34,
    "/": 0x35,
    "shiftright": 0x36,
    "ctrl": 0x1D,
    "ctrlleft": 0x1D,
    "win": 0x5B + EXTENDED_KEY_OFFSET,
    "winleft": 0x5B + EXTENDED_KEY_OFFSET,
    "alt": 0x38,
    "altleft": 0x38,
    " ": 0x39,
    "space": 0x39,
    "altright": 0x38 + EXTENDED_KEY_OFFSET,
    "winright": 0x5C + EXTENDED_KEY_OFFSET,
    "apps": 0x5D + EXTENDED_KEY_OFFSET,
    "ctrlright": 0x1D + EXTENDED_KEY_OFFSET,
    "up": MapVirtualKey(0x26, MAPVK_VK_TO_VSC),
    "left": MapVirtualKey(0x25, MAPVK_VK_TO_VSC),
    "down": MapVirtualKey(0x28, MAPVK_VK_TO_VSC),
    "right": MapVirtualKey(0x27, MAPVK_VK_TO_VSC),
}

PUL = ctypes.POINTER(ctypes.c_ulong)


class KeyBdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_short),
        ("wParamH", ctypes.c_ushort),
    ]


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", PUL),
    ]


class Input_I(ctypes.Union):
    _fields_ = [
        ("ki", KeyBdInput),
        ("mi", MouseInput),
        ("hi", HardwareInput),
    ]


class Input(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("ii", Input_I),
    ]


def set_key(key: str, pressed: bool) -> bool:
    """Press or release one key; report whether Windows accepted the event."""
    if SendInput is None:
        return False
    scan_code = KEYBOARD_MAPPING.get(key)
    if scan_code is None:
        return False
    flags = KEYEVENTF_SCANCODE | (0 if pressed else KEYEVENTF_KEYUP)
    if scan_code >= EXTENDED_KEY_OFFSET:
        scan_code -= EXTENDED_KEY_OFFSET
        flags |= KEYEVENTF_EXTENDEDKEY
    if key in {"up", "left", "down", "right"}:
        flags |= KEYEVENTF_EXTENDEDKEY
    extra = ctypes.c_ulong(0)
    payload = Input_I()
    payload.ki = KeyBdInput(0, scan_code, flags, 0, ctypes.pointer(extra))
    command = Input(ctypes.c_ulong(1), payload)
    return SendInput(1, ctypes.pointer(command), ctypes.sizeof(command)) == 1


def _send_mouse(dx: int, dy: int, data: int, flags: int) -> bool:
    if SendInput is None:
        return False
    extra = ctypes.c_ulong(0)
    payload = Input_I()
    payload.mi = MouseInput(dx, dy, data, flags, 0, ctypes.pointer(extra))
    command = Input(ctypes.c_ulong(0), payload)
    return SendInput(1, ctypes.pointer(command), ctypes.sizeof(command)) == 1


def set_mouse_button(button: str, pressed: bool) -> bool:
    down, up = MOUSE_BUTTON_FLAGS[button]
    return _send_mouse(0, 0, 0, down if pressed else up)


def move_mouse(dx: int, dy: int) -> bool:
    return _send_mouse(dx, dy, 0, MOUSEEVENTF_MOVE)


def scroll(clicks: int) -> bool:
    return _send_mouse(0, 0, clicks * WHEEL_DELTA, MOUSEEVENTF_WHEEL)
