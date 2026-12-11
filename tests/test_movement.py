from dataclasses import asdict
from threading import Event
from unittest import TestCase

from uga.movement import (
    Direction, InputRefused, InputReleaseFailed, KeyLayout, Move, MovementController, MoveStatus, preview,
)


class FakeInput:
    def __init__(self):
        self.events = []
        self.active = True
        self.stop = False
        self.after_down = lambda: None
        self.fail_up = False

    def is_target_active(self):
        return self.active

    def stop_requested(self):
        return self.stop

    def key_down(self, key):
        self.events.append(("down", key))
        self.after_down()

    def key_up(self, key):
        self.events.append(("up", key))
        if self.fail_up:
            raise OSError("key up rejected")


class MovementTests(TestCase):
    def setUp(self):
        self.backend = FakeInput()
        self.controller = MovementController(self.backend)
        self.move = Move(Direction.FORWARD, 20)

    def test_all_directions_match_both_layouts(self):
        self.assertEqual([Move(d).key(KeyLayout.WASD) for d in Direction], ["w", "s", "a", "d"])
        self.assertEqual([Move(d).key(KeyLayout.ARROWS) for d in Direction], ["up", "down", "left", "right"])

    def test_preview_does_not_report_motion(self):
        self.assertEqual(asdict(preview(self.move)), {
            "status": "preview", "direction": "forward", "key": "w", "requested_ms": 20, "held_ms": None,
        })
        self.assertEqual(self.backend.events, [])

    def test_duration_and_direction_are_strictly_validated(self):
        for invalid in (True, 100.0, "100", -1, 19, 1001):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Move(Direction.FORWARD, invalid)
        with self.assertRaises(ValueError):
            Move("forward")

    def test_normal_press_and_release(self):
        receipt = self.controller.execute(self.move)
        self.assertEqual(receipt.status, MoveStatus.SENT)
        self.assertGreaterEqual(receipt.held_ms, 20)
        self.assertEqual(self.backend.events, [("down", "w"), ("up", "w")])

    def test_wrong_initial_focus_sends_nothing(self):
        self.backend.active = False
        self.assertEqual(self.controller.execute(self.move).status, MoveStatus.TARGET_INACTIVE)
        self.assertEqual(self.backend.events, [])

    def test_losing_focus_releases(self):
        self.backend.after_down = lambda: setattr(self.backend, "active", False)
        self.assertEqual(self.controller.execute(self.move).status, MoveStatus.TARGET_INACTIVE)
        self.assertEqual(self.backend.events, [("down", "w"), ("up", "w")])

    def test_stop_before_down_sends_nothing(self):
        self.backend.stop = True
        self.assertEqual(self.controller.execute(self.move).status, MoveStatus.CANCELLED)
        self.assertEqual(self.backend.events, [])

    def test_stop_during_hold_releases(self):
        self.backend.after_down = lambda: setattr(self.backend, "stop", True)
        self.assertEqual(self.controller.execute(self.move).status, MoveStatus.CANCELLED)
        self.assertEqual(self.backend.events, [("down", "w"), ("up", "w")])

    def test_programmatic_cancel_releases(self):
        cancel = Event()
        self.backend.after_down = cancel.set
        self.assertEqual(self.controller.execute(self.move, cancel=cancel).status, MoveStatus.CANCELLED)
        self.assertEqual(self.backend.events, [("down", "w"), ("up", "w")])

    def test_pre_press_refusal_does_not_release_user_key(self):
        def refuse(_key):
            raise InputRefused(MoveStatus.INPUT_BUSY)

        self.backend.key_down = refuse
        self.assertEqual(self.controller.execute(self.move).status, MoveStatus.INPUT_BUSY)
        self.assertEqual(self.backend.events, [])

    def test_interrupted_or_partially_failed_key_down_still_releases(self):
        for error in (KeyboardInterrupt(), OSError("partial key-down")):
            def crash():
                raise error

            self.backend.events.clear()
            self.backend.after_down = crash
            with self.subTest(error=type(error)), self.assertRaises(type(error)):
                self.controller.execute(self.move)
            self.assertEqual(self.backend.events, [("down", "w"), ("up", "w")])

    def test_release_failure_disables_further_input(self):
        self.backend.fail_up = True
        with self.assertRaisesRegex(InputReleaseFailed, "Could not confirm release"):
            self.controller.execute(self.move)
        with self.assertRaisesRegex(InputReleaseFailed, "Previous release failed"):
            self.controller.execute(self.move)
        self.assertEqual(self.backend.events, [("down", "w"), ("up", "w")])

    def test_second_action_is_rejected_while_first_is_held(self):
        nested = []
        self.backend.after_down = lambda: nested.append(self.controller.execute(Move(Direction.LEFT)))
        self.assertEqual(self.controller.execute(self.move).status, MoveStatus.SENT)
        self.assertEqual(nested[0].status, MoveStatus.INPUT_BUSY)
        self.assertEqual(self.backend.events, [("down", "w"), ("up", "w")])
