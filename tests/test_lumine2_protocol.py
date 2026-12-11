"""Offline fixtures for the Lumine2 action wire adapter.

The fixtures follow the real wire format documented in third_party/Lumine2:
one optional thought block, a three-integer mouse header, and one to six
keyboard slices separated by ``<|action_sep|>``.
"""
import unittest

from uga.lumine2_protocol import (
    Lumine2ProtocolError, parse_lumine2_action, parse_lumine2_movement_action,
    to_uga_step,
)
from uga.agent import _validate_macro


def action(header="0 0 0", groups=("", "", "", "", "", "")):
    return ("<|action_start|>" + "<|action_sep|>".join((header, *groups))
            + "<|action_end|>")


class Lumine2ProtocolTests(unittest.TestCase):
    def test_six_slices_pixel_mouse_and_macro_step(self):
        chunk = parse_lumine2_action(action("120 -60 1", ("w", "W", "", "", "", "")))
        self.assertEqual(chunk.mouse, (120, -60, 1))
        self.assertEqual(chunk.steps, (("W",), ("W",), (), (), (), ()))
        step = to_uga_step(action("120 -60 1", ("w", "", "", "", "", "")))
        self.assertEqual(step["op"], "chunk")
        self.assertEqual(len(_validate_macro([step])), 1)

    def test_official_vocabulary_maps_semantically(self):
        chunk = parse_lumine2_action(action(groups=("m", "one", "One", "1", "F1", "lmb rb")))
        self.assertEqual(chunk.steps, (("M",), ("one",), ("one",), ("one",),
                                       ("One",), ("LB", "RB")))
        ctrl = parse_lumine2_action(action(groups=("Escape", "lctrl", "Backspace", "=", "-", "F12")))
        self.assertEqual(ctrl.steps, (("Esc",), ("Ctrl",), ("Back",),
                                      ("Equal",), ("Minus",), ("Twelve",)))
        self.assertEqual(parse_lumine2_action(action(groups=("E", "Q", "R", "Space", "LB", "MB"))).steps,
                         (("E",), ("Q",), ("R",), ("Space",), ("LB",), ("MB",)))

    def test_official_function_and_digit_names_do_not_collide(self):
        chunk = parse_lumine2_action(action(groups=("One", "F1", "Eight", "", "", "")))
        self.assertEqual(chunk.steps[:3], (("one",), ("One",), ("eight",)))
        with self.assertRaisesRegex(Lumine2ProtocolError, "emergency stop"):
            parse_lumine2_action(action(groups=("F8", "", "", "", "", "")))

    def test_short_batches_pad_missing_slices_with_the_same_mouse_delta(self):
        for count in (1, 2, 4, 5):
            with self.subTest(count=count):
                chunk = parse_lumine2_action(action("30 -10 0", ("W",) * count))
                self.assertEqual(len(chunk.steps), 6)
                self.assertEqual(chunk.steps[:count], (("W",),) * count)
                self.assertTrue(all(not group for group in chunk.steps[count:]))
                self.assertEqual(chunk.mouse, (30, -10, 0))

    def test_reasoning_block_and_real_full_batch_example(self):
        text = ("<|thought_start|>对话结束，任务标记指向右侧电梯，转向走过去。"
                "<|thought_end|><|action_start|>24 -6 0<|action_sep|> W Shift"
                "<|action_sep|> W Shift<|action_sep|> W Shift<|action_sep|> W Shift"
                "<|action_sep|> W<|action_sep|> W<|action_end|>")
        chunk = parse_lumine2_action(text)
        self.assertEqual(chunk.mouse, (24, -6, 0))
        self.assertEqual(chunk.steps[0], ("W", "Shift"))
        self.assertEqual(len(_validate_macro([to_uga_step(text)])), 1)
        # Real serving may also omit the thought block entirely.
        self.assertEqual(parse_lumine2_action(action()).mouse, (0, 0, 0))

    def test_incomplete_ambiguous_and_non_executable_actions_are_rejected(self):
        for text in (
            action(groups=("W",) * 7),
            action() + action(),
            "prose " + action(),
            action("901 0 0"),
            action("0 0 6"),
            action("0.5 0 0"),
            action(groups=("Alt", "", "", "", "", "")),
            action(groups=("Tab", "", "", "", "", "")),
            action(groups=("Caps", "", "", "", "", "")),
            action(groups=("PrintScreen", "", "", "", "", "")),
            action(groups=("RShift", "", "", "", "", "")),
            action(groups=(";", "", "", "", "", "")),
            action(groups=("W W", "", "", "", "", "")),
            action(groups=("W A S D F", "", "", "", "", "")),
            action() + " trailing",
            "<|thought_start|>unclosed" + action(),
            "<|thought_start|>a<|thought_end|><|thought_start|>b<|thought_end|>" + action(),
        ):
            with self.subTest(text=text):
                with self.assertRaises(Lumine2ProtocolError):
                    parse_lumine2_action(text)

    def test_execution_layer_accepts_current_unrestricted_semantics(self):
        # Map M may repeat and may share a slice with gameplay keys now.
        _validate_macro([to_uga_step(action(groups=("M F", "M", "", "", "", "")))])
        _validate_macro([to_uga_step(action(groups=("Ctrl", "", "", "", "", "")))])
        _validate_macro([to_uga_step(action(groups=("M", "", "", "", "", "")))])

    def test_movement_parser_has_no_role_key_or_wheel_gate(self):
        text = action("0 0 1", ("F", "", "", "", "", ""))
        chunk = parse_lumine2_movement_action(text)
        self.assertEqual(chunk.mouse, (0, 0, 1))
        self.assertEqual(chunk.steps[0], ("F",))
        self.assertEqual(parse_lumine2_movement_action(action(groups=("M",) * 6)).steps,
                         (("M",),) * 6)


if __name__ == "__main__":
    unittest.main()
