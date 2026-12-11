"""Exercise Windows input wiring without ever calling native SendInput."""

import ctypes
import sys
from ctypes import wintypes
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from uga.movement import Direction, InputRefused, Move, MovementController, MoveStatus
from uga.windows import VK_F8, WindowRef, WindowsDesktop, WindowsKeyboard


class FakeDesktop:
    active = True
    held = None
    pointer_inside = True
    cursor_matches = True
    placed = None

    def is_active(self, _ref):
        return self.active

    def key_held(self, vk):
        return self.held == vk

    def cursor_in_client(self, _ref):
        return self.pointer_inside

    def place_cursor_at_client(self, ref, x, y):
        self.placed = (ref, x, y)
        return (34, -10) if self.pointer_inside else None

    def cursor_matches_client(self, ref, x, y, expected):
        return self.placed == (ref, x, y) and expected == (34, -10) and self.cursor_matches


class FakePointerAPI:
    def __init__(self):
        self.hit = 11
        self.pointer = (-20, 50)
        self.origin = (-80, 17)
        self.calls = []

    def GetClientRect(self, hwnd, rect):
        self.calls.append(("rect", hwnd))
        rect._obj.left, rect._obj.top, rect._obj.right, rect._obj.bottom = 0, 0, 101, 51
        return 1

    def ClientToScreen(self, hwnd, point):
        self.calls.append(("physical_translate", hwnd, point._obj.x, point._obj.y))
        point._obj.x += self.origin[0]
        point._obj.y += self.origin[1]
        return 1

    def WindowFromPoint(self, point):
        self.calls.append(("hit", point.x, point.y))
        return self.hit

    def GetAncestor(self, hwnd, kind):
        return 10 if hwnd in (10, 11, 12) and kind == 2 else hwnd

    def SetCursorPos(self, x, y):
        self.calls.append(("place", x, y))
        self.pointer = (x, y)
        return 1

    def GetCursorPos(self, point):
        point._obj.x, point._obj.y = self.pointer
        return 1


class ClientPointTests(TestCase):
    def setUp(self):
        self.api = FakePointerAPI()
        self.desktop = WindowsDesktop.__new__(WindowsDesktop)
        self.desktop._user32 = self.api
        self.desktop.is_active = Mock(return_value=True)
        self.desktop._pid = Mock(side_effect=lambda hwnd: 42 if hwnd in (10, 11) else 99)
        self.target = WindowRef(42, 10)
        self.dpi = self.enterContext(patch("uga.windows.physical_pixels"))

    def test_last_normalized_pixel_maps_in_physical_dpi_context(self):
        target_point = self.desktop.place_cursor_at_client(self.target, 1.0, 1.0)
        self.assertEqual(target_point, (20, 67))
        self.assertIn(("physical_translate", 10, 100, 50), self.api.calls)
        self.assertIn(("place", 20, 67), self.api.calls)
        self.assertTrue(self.desktop.cursor_matches_client(self.target, 1.0, 1.0, (20, 67)))
        self.assertEqual(self.dpi.call_count, 2)
        self.dpi.assert_called_with(self.api)

    def test_foreign_window_or_foreign_child_prevents_cursor_move(self):
        for hwnd in (65, 12):
            with self.subTest(hwnd=hwnd):
                self.api.hit = hwnd
                self.assertIsNone(self.desktop.place_cursor_at_client(self.target, 0.5, 0.5))
        self.assertFalse(any(call[0] == "place" for call in self.api.calls))

    def test_revalidation_rejects_stale_geometry_clipped_cursor_and_overlay(self):
        target_point = self.desktop.place_cursor_at_client(self.target, 0.0, 0.0)
        self.api.pointer = (-80, 18)
        self.assertFalse(self.desktop.cursor_matches_client(self.target, 0.0, 0.0, target_point))
        self.api.pointer = target_point
        self.api.origin = (-79, 17)
        self.assertFalse(self.desktop.cursor_matches_client(self.target, 0.0, 0.0, target_point))
        self.api.origin = (-80, 17)
        self.api.hit = 65
        self.assertFalse(self.desktop.cursor_matches_client(self.target, 0.0, 0.0, target_point))


@skipUnless(sys.platform == "win32" and find_spec("pydirectinput"), "optional Windows dependency absent")
class PyDirectInputContractTests(TestCase):
    def setUp(self):
        import pydirectinput

        self.lib = pydirectinput
        self.desktop = FakeDesktop()
        self.driver = WindowsKeyboard(WindowRef(1, 1), self.desktop)
        self.ctrl = MovementController(self.driver)

    def test_real_library_builds_paired_scan_code_events_and_releases_after_loss(self):
        events = []

        def record(count, event, size):
            self.assertEqual((count, size), (1, 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28))
            code = event.contents.ii.ki
            events.append((code.wScan, code.dwFlags))
            # Simulate focus loss and the cursor reaching the failsafe corner after down.
            self.desktop.active = False
            position.return_value = (0, 0)
            return 1

        with patch.object(self.lib, "position", return_value=(100, 100)) as position:
            with patch.object(self.lib, "SendInput", side_effect=record):
                receipt = self.ctrl.execute(Move(Direction.FORWARD, 20))
        self.assertEqual(receipt.status, MoveStatus.TARGET_INACTIVE)
        self.assertEqual(events, [(0x11, 0x0008), (0x11, 0x000A)])

    def test_attack_checks_pointer_and_releases_even_after_focus_loss(self):
        events = []

        def record(_count, event, _event_size):
            self.assertEqual(event.contents.type, 0)
            events.append(event.contents.ii.mi.dwFlags)
            self.desktop.active = False
            self.desktop.pointer_inside = False
            return 1

        self.desktop.pointer_inside = False
        with patch.object(self.lib, "position", return_value=(200, 100)):
            with patch.object(self.lib, "SendInput", side_effect=record) as send:
                self.assertEqual(self.ctrl.execute_input("mouse_left", 55).status, MoveStatus.POINTER_OUTSIDE_TARGET)
                send.assert_not_called()
                self.desktop.pointer_inside = True
                self.assertEqual(self.ctrl.execute_input("mouse_left", 55).status, MoveStatus.TARGET_INACTIVE)
        self.assertEqual(events, [self.lib.MOUSEEVENTF_LEFTDOWN, self.lib.MOUSEEVENTF_LEFTUP])

    def test_failsafe_corner_prevents_down_and_up(self):
        with patch.object(self.lib, "position", return_value=(0, 0)):
            with patch.object(self.lib, "SendInput") as send:
                self.assertEqual(self.ctrl.execute(Move(Direction.FORWARD, 20)).status, MoveStatus.CANCELLED)
                send.assert_not_called()

    def test_f8_or_held_modifier_refuses_movement(self):
        with patch.object(self.lib, "SendInput") as send:
            self.desktop.held = VK_F8
            self.assertEqual(self.ctrl.execute(Move(Direction.FORWARD, 20)).status, MoveStatus.CANCELLED)
            self.desktop.held = 0x11  # Ctrl
            self.assertEqual(self.ctrl.execute(Move(Direction.FORWARD, 20)).status, MoveStatus.INPUT_BUSY)
            self.desktop.held = 0x57  # W already held
            self.assertEqual(self.ctrl.execute(Move(Direction.FORWARD, 20)).status, MoveStatus.INPUT_BUSY)
            send.assert_not_called()

    def test_look_is_one_checked_relative_event(self):
        seen = []

        def send(count, pointer, size):
            event = pointer.contents
            self.assertEqual((count, event.type, size), (1, 0, ctypes.sizeof(self.lib.Input)))
            seen.append((event.ii.mi.dx, event.ii.mi.dy, event.ii.mi.dwFlags))
            return 1

        with patch.object(self.lib, "position", return_value=(100, 100)):
            with patch.object(self.lib, "SendInput", side_effect=send):
                self.driver.look(-240, 240)
            with patch.object(self.lib, "SendInput", return_value=0):
                with self.assertRaisesRegex(RuntimeError, "relative motion"):
                    self.driver.look(1, 0)
        self.assertEqual(seen, [(-240, 240, 0x0001)])

    def test_invalid_pointer_parameters_refuse_before_moving_or_sending(self):
        with patch.object(self.lib, "SendInput") as send:
            for delta in (True, 2.0, "2", -241, 241):
                with self.subTest(delta=delta), self.assertRaises(ValueError):
                    self.driver.look(delta, 0)
            for coord in (True, "0.2", -0.001, 1.001, float("nan"), float("inf")):
                with self.subTest(coord=coord), self.assertRaises(ValueError):
                    self.driver.click_client(0.5, coord)
            send.assert_not_called()
        self.assertIsNone(self.desktop.placed)

    def test_pointer_actions_obey_focus_stop_and_modifier_guards(self):
        with patch.object(self.lib, "position", return_value=(100, 100)):
            with patch.object(self.lib, "SendInput") as send:
                for state, held, status in (
                    (False, None, MoveStatus.TARGET_INACTIVE),
                    (True, VK_F8, MoveStatus.CANCELLED),
                    (True, 0x10, MoveStatus.INPUT_BUSY),
                    (True, 0x01, MoveStatus.INPUT_BUSY),
                ):
                    self.desktop.active, self.desktop.held = state, held
                    for fn, args in ((self.driver.look, (2, 3)), (self.driver.click_client, (0.2, 0.9))):
                        with self.subTest(state=state, held=held, action=fn.__name__):
                            with self.assertRaises(InputRefused) as refused:
                                fn(*args)
                            self.assertEqual(refused.exception.status, status)
                send.assert_not_called()
        self.assertIsNone(self.desktop.placed)

    def test_click_checks_target_before_sending_paired_down_and_up(self):
        def check_pair(count, events, size):
            self.assertEqual((count, size), (2, ctypes.sizeof(self.lib.Input)))
            self.assertEqual([(events[i].type, events[i].ii.mi.dwFlags) for i in range(count)],
                             [(0, self.lib.MOUSEEVENTF_LEFTDOWN), (0, self.lib.MOUSEEVENTF_LEFTUP)])
            return count

        with patch.object(self.lib, "position", return_value=(100, 100)):
            with patch.object(self.lib, "SendInput", side_effect=check_pair) as send:
                for inside, matches in ((False, True), (True, False)):
                    self.desktop.pointer_inside, self.desktop.cursor_matches = inside, matches
                    with self.assertRaises(InputRefused) as refused:
                        self.driver.click_client(0, 1)
                    self.assertEqual(refused.exception.status, MoveStatus.POINTER_OUTSIDE_TARGET)
                send.assert_not_called()
                self.desktop.cursor_matches = True
                self.driver.click_client(0, 1)
                send.assert_called_once()
                self.assertEqual(self.desktop.placed, (WindowRef(1, 1), 0, 1))

    def test_partial_or_interrupted_click_releases_without_sending_another_down(self):
        for result in (1, KeyboardInterrupt()):
            with self.subTest(result=result):
                self.desktop.active = True
                calls = []

                def send(count, events, size):
                    self.assertEqual(size, ctypes.sizeof(self.lib.Input))
                    if count == 2:
                        calls.append((2, events[0].ii.mi.dwFlags, events[1].ii.mi.dwFlags))
                        self.desktop.active = False
                        if isinstance(result, BaseException):
                            raise result
                        return result
                    calls.append((1, events.contents.ii.mi.dwFlags))
                    return 1

                with patch.object(self.lib, "position", return_value=(100, 100)):
                    with patch.object(self.lib, "SendInput", side_effect=send):
                        with self.assertRaises(KeyboardInterrupt if isinstance(result, BaseException) else RuntimeError):
                            self.driver.click_client(0.25, 0.75)
                self.assertEqual(calls, [(2, self.lib.MOUSEEVENTF_LEFTDOWN, self.lib.MOUSEEVENTF_LEFTUP),
                                         (1, self.lib.MOUSEEVENTF_LEFTUP)])

    def test_escape_allowed_as_a_guarded_key(self):
        with patch.object(self.lib, "position", return_value=(100, 100)):
            with patch.object(self.lib, "SendInput", return_value=1) as send:
                self.assertEqual(self.ctrl.execute_input("esc", 55).status, MoveStatus.SENT)
                self.assertEqual(send.call_count, 2)
