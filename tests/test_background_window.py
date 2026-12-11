from __future__ import annotations

import unittest
from unittest.mock import Mock

from uga.background_window import (
    BackgroundPostError,
    BackgroundWindowError,
    BackgroundWindowSession,
    KEYS,
    SW_SHOWNOACTIVATE,
    WM_KEYDOWN,
    WM_KEYUP,
)
from uga.windows import WindowRef


class FakeUser32:
    def __init__(self):
        self.target = 0x100
        self.foreground = 0x300
        self.pids = {self.target: 1234, self.foreground: 5678}
        self.visible = True
        self.iconic = False
        self.posts = []
        self.post_results = [True, True]
        self.restore_calls = []
        self.restore_foreground_on_show = False
        self.map = {0x57: 0x11, 0x41: 0x1E, 0x53: 0x1F, 0x44: 0x20,
                    0x4D: 0x32, 0x1B: 0x01}

    def IsWindow(self, hwnd):
        return hwnd == self.target

    def IsWindowVisible(self, hwnd):
        return hwnd == self.target and self.visible

    def IsIconic(self, hwnd):
        return hwnd == self.target and self.iconic

    def GetWindowThreadProcessId(self, hwnd, pid_ptr):
        pid = self.pids.get(hwnd, 0)
        if pid_ptr is not None:
            pid_ptr._obj.value = pid
        return 1 if pid else 0

    def GetForegroundWindow(self):
        return self.foreground

    def ShowWindowAsync(self, hwnd, command):
        self.restore_calls.append((hwnd, command))
        if hwnd != self.target:
            return False
        self.visible = True
        self.iconic = False
        if self.restore_foreground_on_show:
            self.foreground = self.target
        return True

    def MapVirtualKeyW(self, vk, _mode):
        return self.map.get(vk, 0)

    def PostMessageW(self, hwnd, message, wparam, lparam):
        self.posts.append((hwnd, message, wparam, lparam))
        return self.post_results.pop(0) if self.post_results else True


class BackgroundWindowTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeUser32()
        self.target = WindowRef(1234, self.api.target)
        self.sleeps = []
        self.capture_fn = Mock(return_value=object())
        self.session = BackgroundWindowSession(
            self.target, api=self.api, capture_fn=self.capture_fn,
            sleep_fn=lambda seconds: self.sleeps.append(seconds),
        )

    def test_capture_is_targeted_and_rechecks_that_target_stayed_background(self):
        frame = self.session.capture(native=True)
        self.capture_fn.assert_called_once_with(self.target, native=True)
        self.assertIsNotNone(frame)
        self.assertEqual(self.api.posts, [])

    def test_capture_rejects_if_target_becomes_foreground_during_capture(self):
        self.api.pids[0x400] = 1234
        self.api.foreground = 0x300
        def capture(*_args, **_kwargs):
            self.api.foreground = 0x400
            return object()
        self.session._capture_fn = capture
        with self.assertRaisesRegex(BackgroundWindowError, "foreground"):
            self.session.capture()
        self.assertEqual(self.api.posts, [])

    def test_restore_nonactivating_restores_minimized_target_and_preserves_foreground(self):
        self.api.iconic = True
        result = self.session.restore_nonactivating()
        self.assertEqual(result, {"changed": True, "was_visible": True, "was_minimized": True,
                                  "foreground_before": 0x300, "foreground_after": 0x300})
        self.assertEqual(self.api.restore_calls, [(self.api.target, SW_SHOWNOACTIVATE)])
        self.assertTrue(self.api.visible)
        self.assertFalse(self.api.iconic)
        self.assertEqual(self.api.foreground, 0x300)
        self.assertEqual(self.sleeps, [0.05])

    def test_restore_nonactivating_hidden_target_and_noop_visible_target(self):
        self.api.visible = False
        hidden_result = self.session.restore_nonactivating()
        self.assertTrue(hidden_result["changed"])
        self.assertFalse(hidden_result["was_visible"])
        self.assertTrue(self.api.visible)
        self.api.restore_calls.clear()
        noop = self.session.restore_nonactivating()
        self.assertFalse(noop["changed"])
        self.assertEqual(self.api.restore_calls, [])

    def test_restore_refuses_foreground_and_detects_focus_steal(self):
        self.api.iconic = True
        self.api.foreground = self.api.target
        with self.assertRaisesRegex(BackgroundWindowError, "foreground"):
            self.session.restore_nonactivating()
        self.assertEqual(self.api.restore_calls, [])
        self.api.foreground = 0x300
        self.api.restore_foreground_on_show = True
        with self.assertRaisesRegex(BackgroundWindowError, "foreground changed"):
            self.session.restore_nonactivating()
        self.assertEqual(self.api.restore_calls, [(self.api.target, SW_SHOWNOACTIVATE)])

    def test_key_tap_posts_paired_messages_only_to_target(self):
        receipt = self.session.tap_key("m", hold_ms=80)
        self.assertEqual(receipt.target, str(self.target))
        self.assertEqual(receipt.key, "M")
        self.assertEqual(receipt.hold_ms, 80)
        self.assertTrue(receipt.down_accepted and receipt.up_accepted)
        vk, scan = KEYS["M"], self.api.map[KEYS["M"]]
        down_lparam = 1 | (scan << 16)
        up_lparam = down_lparam | (1 << 30) | (1 << 31)
        self.assertEqual(self.api.posts, [
            (self.api.target, WM_KEYDOWN, vk, down_lparam),
            (self.api.target, WM_KEYUP, vk, up_lparam),
        ])
        self.assertEqual(self.sleeps, [0.08])
        self.assertEqual(receipt.foreground_before, self.api.foreground)
        self.assertEqual(receipt.foreground_after, self.api.foreground)
        # No activation, mouse, or global-input API is present or invoked.
        self.assertFalse(hasattr(self.api, "SetCursorPos"))
        self.assertFalse(hasattr(self.api, "SendInput"))

    def test_target_foreground_or_same_process_foreground_is_refused(self):
        for foreground, pid in ((self.api.target, 1234), (0x400, 1234)):
            with self.subTest(foreground=foreground):
                self.api.foreground = foreground
                self.api.pids[foreground] = pid
                with self.assertRaisesRegex(BackgroundWindowError, "foreground"):
                    self.session.tap_key("M")
                self.assertEqual(self.api.posts, [])

    def test_stale_hidden_or_minimized_target_is_refused_before_posting(self):
        cases = (
            ("stale pid", lambda: self.api.pids.__setitem__(self.api.target, 9999), "PID"),
            ("hidden", lambda: setattr(self.api, "visible", False), "hidden"),
            ("minimized", lambda: setattr(self.api, "iconic", True), "minimized"),
        )
        for label, prepare, message in cases:
            with self.subTest(label=label):
                self.setUp()
                prepare()
                with self.assertRaisesRegex(BackgroundWindowError, message):
                    self.session.tap_key("M")
                self.assertEqual(self.api.posts, [])

    def test_rejects_interaction_and_os_keys_and_bad_durations(self):
        for key in ("F", "Q", "E", "SPACE", "TAB", "ALT", "LB", "unknown"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.session.tap_key(key)
        for hold in (True, 0, -1, 1001, 75.0, "75"):
            with self.subTest(hold=hold), self.assertRaises(ValueError):
                self.session.tap_key("M", hold_ms=hold)
        self.assertEqual(self.api.posts, [])

    def test_keyup_is_attempted_if_hold_is_interrupted(self):
        def interrupted(_seconds):
            raise KeyboardInterrupt
        session = BackgroundWindowSession(self.target, api=self.api, capture_fn=self.capture_fn,
                                          sleep_fn=interrupted)
        with self.assertRaises(KeyboardInterrupt):
            session.tap_key("W", hold_ms=10)
        self.assertEqual([row[1] for row in self.api.posts], [WM_KEYDOWN, WM_KEYUP])

    def test_failed_down_is_reported_without_fabricating_a_success(self):
        self.api.post_results = [False]
        with self.assertRaises(BackgroundPostError):
            self.session.tap_key("M")
        self.assertEqual([row[1] for row in self.api.posts], [WM_KEYDOWN])

    def test_failed_keyup_is_reported_after_release_attempt(self):
        self.api.post_results = [True, False]
        with self.assertRaises(BackgroundPostError):
            self.session.tap_key("M")
        self.assertEqual([row[1] for row in self.api.posts], [WM_KEYDOWN, WM_KEYUP])


if __name__ == "__main__":
    unittest.main()
