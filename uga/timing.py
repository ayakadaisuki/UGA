"""High-resolution waits for short action timing, with injectable offline clocks."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import sys
import threading
import time
import warnings


def _open_timer():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateWaitableTimerExW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR,
                                             wintypes.DWORD, wintypes.DWORD]
    kernel.CreateWaitableTimerExW.restype = wintypes.HANDLE
    kernel.SetWaitableTimer.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong),
                                       wintypes.LONG, ctypes.c_void_p, ctypes.c_void_p,
                                       wintypes.BOOL]
    kernel.SetWaitableTimer.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = kernel.CreateWaitableTimerExW(None, None, 0x2, 0x100002)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


class ActionTimer:
    """One-shot high-resolution wait; fake clocks always use their injected sleep.

    Native Windows waits are enabled only when the caller uses the real standard
    clock/sleep functions. Each wait is one-shot and never extends its deadline.
    """

    def __init__(self):
        self._kernel = self._handle = None
        self._closed = False
        self._lock = threading.Lock()
        if sys.platform == "win32":
            try:
                self._kernel, self._handle = _open_timer()
            except (OSError, AttributeError) as exc:
                warnings.warn(f"High-resolution action timer unavailable; using time.sleep: {exc}",
                              RuntimeWarning, stacklevel=2)

    def wait(self, seconds, *, clock=None, sleep=None, stop_event=None):
        if not math.isfinite(seconds):
            raise ValueError("Action wait must be finite")
        clock = time.monotonic if clock is None else clock
        sleep = time.sleep if sleep is None else sleep
        if seconds <= 0:
            return bool(stop_event and stop_event.is_set())
        native = (self._handle is not None and clock is time.monotonic and sleep is time.sleep
                  and stop_event is None)
        if not native:
            if stop_event is None:
                sleep(seconds)
                return False
            deadline = clock() + seconds
            while not stop_event.is_set():
                remaining = deadline - clock()
                if remaining <= 0:
                    break
                sleep(min(.01, remaining))
            return stop_event.is_set()

        with self._lock:
            if self._closed:
                raise RuntimeError("Action timer is closed")
            due = ctypes.c_longlong(-max(1, math.ceil(seconds * 10_000_000)))
            if not self._kernel.SetWaitableTimer(self._handle, ctypes.byref(due), 0,
                                                None, None, False):
                raise ctypes.WinError(ctypes.get_last_error())
            result = self._kernel.WaitForSingleObject(self._handle, 0xFFFFFFFF)
            if result != 0:  # WAIT_OBJECT_0
                raise ctypes.WinError(ctypes.get_last_error())
            return False

    def close(self):
        with self._lock:
            if self._handle is not None:
                if not self._kernel.CloseHandle(self._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                self._handle = None
            self._closed = True
