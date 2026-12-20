"""Offline tests for the opt-in Lumine2 six-slice native timing mode."""

from __future__ import annotations

from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from uga.gs_protocol import parse_action
from uga.movement import InputRefused, MoveStatus
from uga.native import NativeInput, _split_evenly, build_plan


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def chunk(body: str):
    return parse_action(f"<|action_start|>{body}<|action_end|>")


class NativeLumineTimingTests(unittest.TestCase):
    def make_driver(self, *, native_lumine_timing=False, key_up=None):
        events = []

        def key_down(key, **kwargs):
            events.append(("key_down", key))

        def default_key_up(key, **kwargs):
            events.append(("key_up", key))
            return True

        fake_input = SimpleNamespace(keyDown=key_down, keyUp=key_up or default_key_up)
        module_patch = patch.dict(sys.modules, {"pydirectinput": fake_input})
        module_patch.start()
        self.addCleanup(module_patch.stop)
        desktop = SimpleNamespace(
            is_active=lambda target: True,
            key_held=lambda key: False,
        )
        driver = NativeInput(object(), desktop, native_lumine_timing=native_lumine_timing)
        driver._send_mouse = lambda flag, dx=0, dy=0, data=0: events.append(
            ("mouse", flag, dx, dy, data))
        return driver, events

    def run_with_fake_clock(self, callback):
        clock = FakeClock()
        with patch("uga.native.monotonic", clock.monotonic), \
                patch("uga.native.sleep", clock.sleep):
            return callback()

    def test_split_matches_upstream_signed_remainder_first_distribution(self):
        self.assertEqual(_split_evenly(100, 6), (17, 17, 17, 17, 16, 16))
        self.assertEqual(_split_evenly(-5, 6), (-1, -1, -1, -1, -1, 0))
        self.assertEqual(sum(_split_evenly(-903, 6)), -903)

    def test_native_macro_keeps_opposing_keys_in_the_same_slice(self):
        from uga.abilities import parse_step, run
        step = parse_step({'op': 'chunk', 'action': '<|action_start|>0 0 0 ; W S ; A D ; ; ; ; <|action_end|>'})
        for native, expected in [(True, ('W', 'S')), (False, ('W',))]:
            plans = []
            driver = SimpleNamespace(native_lumine_timing=native, execute=lambda plan, **kw: plans.append(plan))
            run(driver, [step])
            self.assertEqual(plans[0].segments[0].held, expected)
            self.assertEqual(plans[0].segments[1].held, ('A', 'D') if native else ('A',))

    def test_native_mode_sends_camera_piece_with_each_of_six_key_slices(self):
        driver, events = self.make_driver()
        # This is the public MCP-side opt-in; the constructor keyword is also
        # available when the caller owns construction.
        driver.native_lumine_timing = True
        plan = build_plan(chunk("5 -5 0 ; W ; W D ; D ; ; D ;"))

        receipt = self.run_with_fake_clock(lambda: driver.execute(plan, slot_ms=10))

        per_slot = [event for event in events if event[0] in ("mouse", "key_down", "key_up")]
        self.assertEqual(
            per_slot,
            [
                ("key_down", "w"), ("mouse", 0x0001, 1, -1, 0),
                ("key_down", "d"), ("mouse", 0x0001, 1, -1, 0),
                ("key_up", "w"), ("mouse", 0x0001, 1, -1, 0),
                ("key_up", "d"), ("mouse", 0x0001, 1, -1, 0),
                ("key_down", "d"), ("mouse", 0x0001, 1, -1, 0),
                ("key_up", "d"),
            ],
        )
        self.assertEqual(receipt["slots"], 6)
        self.assertEqual(receipt["carried"], [])

    def test_default_mode_keeps_whole_batch_camera_dispatch(self):
        driver, events = self.make_driver()
        plan = build_plan(chunk("5 -5 0 ; W ; W ; ; ; ;"))

        self.run_with_fake_clock(lambda: driver.execute(plan, slot_ms=10))

        moves = [event for event in events if event[0] == "mouse"]
        self.assertEqual(moves, [("mouse", 0x0001, 5, -5, 0)])

    def test_native_mode_keeps_wheel_as_one_legacy_batch_event(self):
        driver, events = self.make_driver(native_lumine_timing=True)
        plan = build_plan(chunk("3 0 2 ; W ; W ; W ; W ; W ; W"))

        self.run_with_fake_clock(lambda: driver.execute(plan, slot_ms=10))

        wheel = [event for event in events if event[:2] == ("mouse", 0x0800)]
        self.assertEqual(wheel, [("mouse", 0x0800, 0, 0, 240)])
        self.assertLess(events.index(wheel[0]), next(
            index for index, event in enumerate(events)
            if event[:2] == ("mouse", 0x0001)))

    def test_native_camera_slices_are_emitted_at_slot_boundaries(self):
        driver, _ = self.make_driver(native_lumine_timing=True)
        clock = FakeClock()
        times = []
        driver._send_mouse = lambda flag, dx=0, dy=0, data=0: times.append(clock.now)
        plan = build_plan(chunk("60 0 0 ; ; ; ; ; ;"))

        with patch("uga.native.monotonic", clock.monotonic), \
                patch("uga.native.sleep", clock.sleep):
            driver.execute(plan, slot_ms=33)

        self.assertEqual(len(times), 6)
        for index, actual in enumerate(times):
            self.assertAlmostEqual(actual, index * 0.033, places=9)

    def test_cancellation_after_slice_releases_owned_keys(self):
        driver, events = self.make_driver(native_lumine_timing=True)
        plan = build_plan(chunk("12 0 0 ; W ; W ; W ; ; ;"))
        checks = 0

        def cancel_after_second_slice():
            nonlocal checks
            checks += 1
            if checks == 3:  # initial guard, then first and second slice boundaries
                raise InputRefused(MoveStatus.CANCELLED)

        with self.assertRaises(InputRefused):
            self.run_with_fake_clock(
                lambda: driver.execute(plan, slot_ms=10, cancel_check=cancel_after_second_slice))

        self.assertEqual(driver.held, ())
        self.assertEqual([e[0] for e in events if e[0] == "key_up"], ["key_up"])
        self.assertEqual(len([e for e in events if e[0] == "mouse"]), 2)

    def test_pre_cancel_emits_neither_wheel_nor_keyboard_or_mouse_input(self):
        driver, events = self.make_driver(native_lumine_timing=True)
        plan = build_plan(chunk("12 0 1 ; W ; W ; ; ; ;"))

        with self.assertRaises(InputRefused) as caught:
            driver.execute(plan, cancel_check=lambda: (_ for _ in ()).throw(
                InputRefused(MoveStatus.CANCELLED)))

        self.assertEqual(caught.exception.status, MoveStatus.CANCELLED)
        self.assertEqual(events, [])
        self.assertEqual(driver.held, ())

    def test_emergency_stop_or_focus_loss_at_slice_boundary_releases_keys(self):
        for stop_kind, expected in (
                ("f8", MoveStatus.CANCELLED),
                ("focus", MoveStatus.TARGET_INACTIVE)):
            with self.subTest(stop_kind=stop_kind):
                driver, events = self.make_driver(native_lumine_timing=True)
                state = {"f8": False, "active": True}
                driver.desktop = SimpleNamespace(
                    is_active=lambda target: state["active"],
                    key_held=lambda key: state["f8"],
                )
                clock = FakeClock()
                real_sleep = clock.sleep

                def stop_after_first_slice(seconds):
                    real_sleep(seconds)
                    if clock.now >= 0.01:
                        state["f8" if stop_kind == "f8" else "active"] = (
                            True if stop_kind == "f8" else False)

                plan = build_plan(chunk("6 0 0 ; W ; W ; W ; W ; W ; W"))
                with patch("uga.native.monotonic", clock.monotonic), \
                        patch("uga.native.sleep", stop_after_first_slice):
                    with self.assertRaises(InputRefused) as caught:
                        driver.execute(plan, slot_ms=10)

                self.assertEqual(caught.exception.status, expected)
                self.assertEqual(driver.held, ())
                self.assertEqual([e[0] for e in events if e[0] == "key_up"], ["key_up"])
                self.assertEqual(len([e for e in events if e[0] == "mouse"]), 1)

    def test_carried_key_stays_down_across_chunks_then_releases(self):
        driver, events = self.make_driver(native_lumine_timing=True)
        continuous = build_plan(chunk("0 0 0 ; W ; W ; W ; W ; W ; W"))
        self.run_with_fake_clock(lambda: driver.execute(continuous, slot_ms=10, carry=True))
        self.assertEqual(driver.held, ("W",))

        next_chunk = build_plan(
            chunk("0 0 0 ; W ; W ; W ; W ; W ; W"), held_before=driver.held)
        self.run_with_fake_clock(lambda: driver.execute(next_chunk, slot_ms=10))

        self.assertEqual(driver.held, ())
        self.assertEqual([e for e in events if e[0] == "key_down"], [("key_down", "w")])
        self.assertEqual([e for e in events if e[0] == "key_up"], [("key_up", "w")])

    def test_stop_before_next_chunk_releases_a_previously_carried_key(self):
        driver, events = self.make_driver(native_lumine_timing=True)
        continuous = build_plan(chunk("0 0 0 ; W ; W ; W ; W ; W ; W"))
        self.run_with_fake_clock(lambda: driver.execute(continuous, slot_ms=10, carry=True))
        self.assertEqual(driver.held, ("W",))
        driver.desktop = SimpleNamespace(
            is_active=lambda target: True,
            key_held=lambda key: True,
        )
        waiting = build_plan(chunk("0 0 0 ; ; ; ; ; ;"), held_before=driver.held)

        with self.assertRaises(InputRefused) as caught:
            driver.execute(waiting, slot_ms=10)

        self.assertEqual(caught.exception.status, MoveStatus.CANCELLED)
        self.assertEqual(driver.held, ())
        self.assertEqual([e for e in events if e[0] == "key_up"], [("key_up", "w")])

    def test_key_up_false_does_not_forget_possibly_held_key(self):
        calls = []

        def rejected_key_up(key, **kwargs):
            calls.append(key)
            return False

        driver, _ = self.make_driver(key_up=rejected_key_up)
        driver._held.add("W")

        with self.assertRaisesRegex(RuntimeError, "key-up"):
            driver.release("W")
        self.assertEqual(driver.held, ("W",))

        driver.release_all()
        self.assertEqual(driver.held, ("W",))
        self.assertEqual(calls, ["w", "w"])


if __name__ == "__main__":
    unittest.main()
