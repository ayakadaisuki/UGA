"""Tests for the BGI-style macro layer: bounds, ordering and release guarantees."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from uga.abilities import MacroError, describe, load_script, parse_step, run
from uga.movement import InputRefused, MoveStatus


class ParseTests(TestCase):
    def test_known_ops_parse(self):
        self.assertEqual(parse_step({'op': 'wait', 'ms': 300}).ms, 300)
        self.assertEqual(parse_step({'op': 'hold', 'keys': ['W'], 'ms': 1200}).keys, ('W',))
        self.assertEqual(parse_step({'op': 'scroll', 'notches': -3}).notches, -3)
        self.assertEqual(parse_step({'op': 'look', 'dx': 120, 'dy': -40}).look, (120, -40))
        drag = parse_step({'op': 'drag', 'at': [0.5, 0.5], 'to': [0.2, 0.5], 'steps': 12})
        self.assertEqual((drag.at, drag.to, drag.count), ((0.5, 0.5), (0.2, 0.5), 12))

    def test_unknown_op_field_or_key_is_rejected(self):
        for bad in ({'op': 'teleport'}, {'op': 'hold', 'keys': ['W'], 'ms': 100, 'x': 1},
                    {'op': 'hold', 'keys': ['Win'], 'ms': 100},
                    {'op': 'click', 'at': [1.4, 0.5]},
                    {'op': 'scroll', 'notches': 0},
                    {'op': 'look', 'dx': 0, 'dy': 0}):
            with self.assertRaises(MacroError):
                parse_step(bad)

    def test_hold_and_drag_bounds(self):
        for bad in ({'op': 'hold', 'keys': ['W'], 'ms': 9000},
                    {'op': 'hold', 'keys': ['W'], 'ms': 5},
                    {'op': 'drag', 'at': [.5, .5], 'to': [.1, .5], 'steps': 1},
                    {'op': 'scroll', 'notches': 9}):
            with self.assertRaises(MacroError):
                parse_step(bad)

    def test_script_file_requires_schema_and_budget(self):
        with TemporaryDirectory() as d:
            good = Path(d) / 'ok.json'
            good.write_text(json.dumps({'schema_version': 1,
                                        'steps': [{'op': 'hold', 'keys': ['W'], 'ms': 500}]}),
                            encoding='utf-8')
            self.assertEqual(len(load_script(good)), 1)
            bad = Path(d) / 'bad.json'
            bad.write_text(json.dumps({'steps': []}), encoding='utf-8')
            with self.assertRaises(MacroError):
                load_script(bad)
            over = Path(d) / 'over.json'
            over.write_text(json.dumps([{'op': 'hold', 'keys': ['W'], 'ms': 8000}] * 4),
                            encoding='utf-8')
            with self.assertRaises(MacroError):
                load_script(over)


def driver():
    d = Mock()
    d.target = 'target'
    d.stop_requested.return_value = False
    d.is_target_active.return_value = True
    d.desktop.place_cursor_at_client.side_effect = (
        lambda ref, x, y: (round(x * 1920), round(y * 1080)))
    d.execute.return_value = {'carried': []}
    return d


class RunTests(TestCase):
    def test_hold_presses_and_releases_in_order(self):
        d = driver()
        calls = []
        d.press.side_effect = lambda k: calls.append(('down', k))
        d.release.side_effect = lambda k: calls.append(('up', k))
        run(d, [parse_step({'op': 'hold', 'keys': ['W'], 'ms': 30})])
        self.assertEqual(calls, [('down', 'W'), ('up', 'W')])

    def test_hold_releases_even_when_the_guard_raises(self):
        d = driver()
        calls = []
        d.press.side_effect = lambda k: calls.append(('down', k))
        d.release.side_effect = lambda k: calls.append(('up', k))
        checks = {'n': 0}

        def guard():
            checks['n'] += 1
            if checks['n'] > 1:  # first check passes (before the press), then focus is lost
                raise InputRefused(MoveStatus.TARGET_INACTIVE)

        with self.assertRaises(InputRefused):
            run(d, [parse_step({'op': 'hold', 'keys': ['W'], 'ms': 2000})], cancel_check=guard)
        self.assertEqual(calls, [('down', 'W'), ('up', 'W')])

    def test_click_drag_scroll_and_chunk_dispatch(self):
        d = driver()
        steps = [parse_step({'op': 'click', 'at': [0.5, 0.5]}),
                 parse_step({'op': 'scroll', 'notches': -2}),
                 parse_step({'op': 'drag', 'at': [0.6, 0.5], 'to': [0.3, 0.5], 'steps': 4}),
                 parse_step({'op': 'chunk', 'action': '<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>'})]
        receipts = run(d, steps)
        d.click_at.assert_called_once_with(0.5, 0.5)
        d.apply_wheel.assert_called_once_with(-2)
        d.press.assert_called_once_with('LB')
        d.release.assert_called_once_with('LB')
        self.assertEqual(d.execute.call_args.kwargs['carry'], False)
        self.assertEqual([r['op'] for r in receipts], ['click', 'scroll', 'drag', 'chunk'])

    def test_drag_uses_relative_moves_across_the_client(self):
        d = driver()
        run(d, [parse_step({'op': 'drag', 'at': [0.6, 0.5], 'to': [0.3, 0.5], 'steps': 3})])
        deltas = [c.args for c in d.apply_look.call_args_list]
        self.assertEqual(sum(dx for dx, dy in deltas), round(-0.3 * 1920))
        self.assertEqual(sum(dy for dx, dy in deltas), 0)

    def test_preview_describe_never_touches_a_driver(self):
        steps = [parse_step({'op': 'hold', 'keys': ['W'], 'ms': 800}),
                 parse_step({'op': 'drag', 'at': [0.5, 0.5], 'to': [0.5, 0.2], 'steps': 6})]
        rows = describe(steps)
        self.assertEqual(rows[0], {'op': 'hold', 'keys': ['W'], 'ms': 800})
        self.assertEqual(rows[1]['steps'], 6)
