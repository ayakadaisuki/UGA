"""Offline GameScaling grammar, policy, and key-state replay (no input backend)."""

from dataclasses import FrozenInstanceError
import itertools
import json
from unittest import TestCase

from uga.gs_protocol import (
    ACTION_END, ACTION_START, Chunk, KEY_VOCAB, MAX_LOOK, MOVEMENT_KEYS,
    PolicyError, ProtocolError, check_movement, parse_action, replay_chunk,
)


def tagged(body):
    return ACTION_START + body + ACTION_END


WAIT = tagged("0 0 0 ; ; ; ; ; ; ")


class ParseTests(TestCase):
    def test_reference_example_including_empty_think(self):
        # Pinned upstream examples/doom_battle1_action.txt, including group 6.
        action = tagged("-37 -3 0 ; LB S ; LB ; LB ; LB ; LB ; LB")
        chunk = parse_action("<think>\n\n</think>\n\n" + action + "\n")
        self.assertEqual(chunk.mouse, (-37, -3, 0))
        self.assertEqual(chunk.steps, (("LB", "S"),) + (("LB",),) * 5)
        self.assertEqual(chunk.history_text, action)
        with self.assertRaises(PolicyError):
            check_movement(chunk)

    def test_reasoning_quotes_are_not_replayed_or_saved_in_history(self):
        actual = tagged("0 0 0 ; Left ; ; ; ; ; Space")
        quoted = tagged("5 0 0 ; D ; ; ; ; ; ")
        chunk = parse_action(f"\r\n<think>I considered {quoted}, but no.</think>\n{actual}")
        self.assertEqual(chunk.history_text, actual)
        self.assertEqual(parse_action(chunk.history_text), chunk)

    def test_exactly_one_complete_action_is_required(self):
        bare = "0 0 0 ; ; ; ; ; ;"
        for bad in (
            None, 15, b"", "", "\t", bare, "<think></think>" + bare,
            ACTION_START + bare, bare + ACTION_END, WAIT + WAIT,
            WAIT.replace(ACTION_START, "<|action_start|}"), WAIT.replace(ACTION_END, "<|action|>"),
            "Example: " + WAIT, WAIT + " done", '"' + WAIT + '"', "```\n" + WAIT + "\n```",
            "<think>" + WAIT, "<think>" + WAIT + "</think>", "</think>" + WAIT,
            "<think><think>x</think>" + WAIT, "<think>x</think></think>" + WAIT,
            "<think></think> stray " + WAIT, "<think></think><think></think>" + WAIT,
            WAIT + "\0", "<think>" + "x" * 33_000 + "</think>" + WAIT,
        ):
            with self.subTest(reply=repr(bad)[:100]), self.assertRaises(ProtocolError):
                parse_action(bad)

    def test_exact_bounded_ascii_integers_without_coercion(self):
        for mouse in (
            "0 0", "0 0 0 0", "W 0 0", "1.9 0 0", "1.0 0 0", "2e2 0 0", "NaN 0 0",
            "-Inf 0 0", "+1 0 0", "９ 0 0", "0\u00a00 0", "0\n0 0", "0\t0 0",
            "1001 0 0", "-1001 0 0", "0 1001 0", "0 -1001 0", "0 0 -6", "0 0 6",
            "9" * 5000 + " 0 0",
        ):
            with self.subTest(mouse=mouse[:40]), self.assertRaises(ProtocolError):
                parse_action(tagged(mouse + ";;;;;;"))
        self.assertEqual(parse_action(tagged("-1000 1000 -5;;;;;;")).mouse, (-1000, 1000, -5))
        self.assertEqual(parse_action(tagged("1000 -1000 5;;;;;;")).mouse, (1000, -1000, 5))

    def test_six_groups_are_not_padded_truncated_or_shifted(self):
        for semis in (0, 1, 2, 4, 5, 7, 8, 20):
            with self.subTest(semis=semis), self.assertRaises(ProtocolError):
                parse_action(tagged("0 0 0" + ";" * semis))
        for i in range(6):
            slots = [""] * 6
            slots[i] = "Up"
            chunk = parse_action(tagged("0 0 0;" + ";".join(slots)))
            self.assertEqual(chunk.steps, tuple((s,) if s else () for s in slots))

    def test_exact_vocabulary_and_case_distinctions(self):
        self.assertEqual(len(KEY_VOCAB), 74)
        chunk = parse_action(tagged("0 0 0 ; one One ; nine Nine ; Shift Ctrl Alt ; LB RB MB ; ; Quote"))
        self.assertEqual(chunk.steps[:2], (("one", "One"), ("nine", "Nine")))
        for token in KEY_VOCAB:
            with self.subTest(token=token):
                self.assertEqual(parse_action(tagged("0 0 0;;;;;;" + token)).steps[-1], (token,))

    def test_invalid_group_anywhere_rejects_all_six(self):
        for i, bad in itertools.product(range(6), (
            "W W", "W A S D Space", "W Foo", "F1", "1", "w", "ArrowLeft", "UpArrow", "LMB",
            "W,A", "W\nA", "W\tA", "Ｓ", "W\0", "<|action_start|>",
        )):
            slots = ["W"] * 6
            slots[i] = bad
            with self.subTest(i=i, bad=bad), self.assertRaises(ProtocolError):
                parse_action(tagged("0 0 0;" + ";".join(slots)))
        self.assertEqual(parse_action(tagged("0 0 0; W A S D;;;;;")).steps[0], ("W", "A", "S", "D"))

    def test_wait_is_a_real_chunk_and_chunk_construction_is_checked(self):
        wait = parse_action(WAIT)
        self.assertEqual(wait.steps, ((),) * 6)
        self.assertEqual(wait.history_text, WAIT)
        with self.assertRaises(FrozenInstanceError):
            wait.dx = 10
        for nums, steps in (
            ((True, 0, 0), wait.steps), ((1.0, 0, 0), wait.steps), ((0, 1001, 0), wait.steps),
            ((0, 0, 0), []), ((0, 0, 0), ((),) * 5), ((0, 0, 0), ([],) * 6),
            ((0, 0, 0), (([],),) * 6),
        ):
            with self.subTest(nums=nums, steps=steps), self.assertRaises(ProtocolError):
                Chunk(*nums, steps)


class MovementPolicyTests(TestCase):
    def test_explicit_allowlist_distinct_from_wire_vocabulary(self):
        allowed = {"W", "A", "S", "D", "Up", "Left", "Down", "Right", "Space"}
        self.assertEqual(MOVEMENT_KEYS, allowed)
        for token in KEY_VOCAB:
            # Unsafe element only in the LAST slot must still deny the entire chunk.
            chunk = parse_action(tagged("0 0 0 ; W ; W ; W ; W ; W ; " + token))
            with self.subTest(token=token):
                if token in allowed:
                    self.assertIsNone(check_movement(chunk))
                else:
                    with self.assertRaises(PolicyError):
                        check_movement(chunk)

    def test_combinations_and_window_bounds(self):
        good = parse_action(tagged(f"{-MAX_LOOK} {MAX_LOOK} 0 ; W Left Space ; Down Right ; ; ; ;"))
        self.assertIsNone(check_movement(good))
        self.assertIsNone(check_movement(parse_action(WAIT), max_look=0))
        for n in (False, -1, MAX_LOOK + 1, 1.0, "0"):
            with self.subTest(n=n), self.assertRaises(PolicyError):
                check_movement(parse_action(WAIT), max_look=n)
        with self.assertRaises(PolicyError):
            check_movement(good, max_look=MAX_LOOK - 1)
        for mouse in ("121 0 0", "-121 0 0", "0 121 0", "0 -121 0", "0 0 1", "0 0 -1"):
            with self.subTest(mouse=mouse), self.assertRaises(PolicyError):
                check_movement(parse_action(tagged(mouse + ";W;;;;;")))

    def test_conflicting_or_redundant_movement_in_a_slot_is_denied(self):
        for axis in (("W", "S", "Up", "Down"), ("A", "D", "Left", "Right")):
            for k, j in itertools.combinations(axis, 2):
                with self.subTest(k=k, j=j), self.assertRaises(PolicyError):
                    check_movement(parse_action(tagged(f"0 0 0;;;;;;{k} {j}")))
        # Changing direction across slot boundaries is not a conflict.
        self.assertIsNone(check_movement(parse_action(tagged("0 0 0;W;S;D;A;Up;Down"))))


class OfflineReplayTests(TestCase):
    def test_key_set_differences_preserve_motion_and_releases(self):
        chunk = parse_action(tagged("8 -7 0;W Space;Space W;W D;;D;D Space"))
        receipt = replay_chunk(chunk)
        self.assertIs(receipt["input_sent"], False)
        self.assertEqual(receipt["mode"], "offline_replay")
        self.assertEqual(receipt["mouse"], {"dx": 8, "dy": -7, "dz": 0})
        self.assertEqual(receipt["duration_ms"], 200)
        self.assertEqual(receipt["final_at_ms"], 200)
        self.assertEqual(receipt["final_up"], ["D", "Space"])
        rows = receipt["segments"]
        self.assertEqual([(r["up"], r["down"]) for r in rows], [
            ([], ["W", "Space"]), ([], []), (["Space"], ["D"]),
            (["W", "D"], []), ([], ["D"]), ([], ["Space"]),
        ])
        held = set()
        self.assertEqual(len(rows), 6)
        for i, row in enumerate(rows):
            held.difference_update(row["up"])
            held.update(row["down"])
            self.assertEqual(row["index"], i)
            self.assertAlmostEqual(row["at_ms"], 200 * i / 6)
            self.assertAlmostEqual(row["duration_ms"], 200 / 6)
            self.assertEqual(row["held"], list(chunk.steps[i]))
            self.assertEqual(held, set(row["held"]))
            self.assertNotIn("mouse", row)
        held.difference_update(receipt["final_up"])
        self.assertFalse(held)
        self.assertEqual(json.loads(json.dumps(receipt)), receipt)

    def test_denied_actions_can_be_audited_without_authorization_or_cross_chunk_state(self):
        chunk = parse_action(tagged("10 0 -2;LB;LB;LB;LB;LB;LB"))
        with self.assertRaises(PolicyError):
            check_movement(chunk)
        replay = replay_chunk(chunk)
        self.assertFalse(replay["input_sent"])
        self.assertEqual(replay["final_up"], ["LB"])
        self.assertEqual(replay["mouse"]["dz"], -2)
        replay["segments"][0]["held"].clear()
        self.assertEqual(replay_chunk(chunk)["segments"][0]["down"], ["LB"])
        self.assertEqual(replay_chunk(chunk)["segments"][0]["held"], ["LB"])
        wait = replay_chunk(parse_action(WAIT))
        self.assertEqual(wait["final_up"], [])
        self.assertTrue(all(r["up"] == r["down"] == r["held"] == [] for r in wait["segments"]))
