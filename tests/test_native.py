"""Offline tests for the native chunk driver: no key or mouse event is sent."""

from __future__ import annotations

import unittest

from uga.gs_protocol import parse_action
from uga.native import build_plan, trail_name


def chunk(body: str):
    return parse_action(f"<|action_start|>{body}<|action_end|>")


class TrailNameTests(unittest.TestCase):
    def test_letters_digits_and_functions(self):
        self.assertEqual(trail_name("W"), "w")
        self.assertEqual(trail_name("one"), "1")
        self.assertEqual(trail_name("One"), "f1")
        self.assertEqual(trail_name("Twelve"), "f12")
        self.assertEqual(trail_name("Up"), "up")
        self.assertEqual(trail_name("Space"), "space")

    def test_mouse_and_os_keys_have_no_keyboard_name(self):
        for token in ("LB", "RB", "MB", "Alt", "Tab", "Caps"):
            self.assertIsNone(trail_name(token))


class BuildPlanTests(unittest.TestCase):
    def test_slots_release_before_press_and_keep_common_keys(self):
        plan = build_plan(chunk("0 0 0 ; W ; W D ; D ; ; D ; D"))
        self.assertEqual([segment.down for segment in plan.segments],
                         [("W",), ("D",), (), (), ("D",), ()])
        self.assertEqual([segment.up for segment in plan.segments],
                         [(), (), ("W",), ("D",), (), ()])
        self.assertEqual(plan.keys, ("D", "W"))

    def test_conflicting_axis_keeps_first_and_reports_os_keys(self):
        plan = build_plan(chunk("0 0 0 ; W S ; Alt ; Tab ; LB ; one ;"))
        self.assertEqual(plan.segments[0].held, ("W",))
        self.assertEqual(plan.blocked, ("Alt", "Tab"))
        self.assertEqual(plan.buttons, ("LB",))
        self.assertEqual(plan.keys, ("LB", "W", "one"))

    def test_look_is_scaled_and_bounded(self):
        plan = build_plan(chunk("1000 -1000 4 ; ; ; ; ; ;"), look_scale=1.9)
        self.assertEqual(plan.look, (900, -900))
        self.assertEqual(plan.wheel, 4)
        self.assertEqual(build_plan(chunk("40 20 0 ; ; ; ; ; ;"), look_scale=0.5).look, (20, 10))

    def test_carried_key_is_not_released_at_the_next_chunk_start(self):
        plan = build_plan(chunk("0 0 0 ; W ; W ; W ; W ; W ; W"), held_before=("W",))
        self.assertEqual(plan.segments[0].down, ())
        self.assertEqual(plan.segments[0].up, ())

    def test_changed_action_releases_the_carried_key(self):
        plan = build_plan(chunk("0 0 0 ; D ; D ; D ; D ; D ; D"), held_before=("W",))
        self.assertEqual(plan.segments[0].up, ("W",))
        self.assertEqual(plan.segments[0].down, ("D",))

    def test_final_slot_reports_what_stays_held(self):
        self.assertEqual(build_plan(chunk("0 0 0 ; W ; W ; ; ; ; ")).final, ())
        self.assertEqual(build_plan(chunk("0 0 0 ; W ; W ; W ; W ; W ; W")).final, ("W",))

    def test_empty_chunk_is_a_wait(self):
        plan = build_plan(chunk("0 0 0 ; ; ; ; ; ;"))
        self.assertEqual(plan.keys, ())
        self.assertFalse(any(plan.look))
        self.assertEqual(plan.wheel, 0)


if __name__ == "__main__":
    unittest.main()
