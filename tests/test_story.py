"""Offline tests for the skill and story layers: no key, mouse or capture call."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from uga.story import DEFAULT_OPTIONS, StoryError, load_options, load_script, run_script
from uga.windows import WindowRef


class ScriptLoadingTests(unittest.TestCase):
    def test_script_requires_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            path.write_text(json.dumps({"name": "x", "steps": []}), encoding="utf-8")
            with self.assertRaises(StoryError):
                load_script(path)

    def test_options_are_normalized_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "o.json"
            path.write_text(json.dumps({"options": [[0.5, 0.4], [0.5, 0.6]]}), encoding="utf-8")
            self.assertEqual(load_options(path), ((0.5, 0.4), (0.5, 0.6)))
            path.write_text(json.dumps({"options": [[1.5, 0.4]]}), encoding="utf-8")
            with self.assertRaises(StoryError):
                load_options(path)

    def test_default_options_are_inside_the_client(self):
        self.assertEqual(len(DEFAULT_OPTIONS), 4)
        for x, y in DEFAULT_OPTIONS:
            self.assertTrue(0 < x < 1 and 0 < y < 1)


class StoryRunnerTests(unittest.TestCase):
    def test_dry_run_walks_every_step_without_input(self):
        script = {"name": "unit", "steps": [
            {"note": "start"}, {"advance": 2}, {"option": 1}, {"walk": {"keys": ["W"], "ms": 400}},
            {"look": 200}, {"jump": True}, {"wait": 0.01},
        ]}
        report = run_script(WindowRef(1, 2), script, dry_run=True)
        self.assertEqual(report["stop_reason"], "completed")
        self.assertEqual(len(report["steps"]), 7)
        self.assertEqual([row.get("kind") for row in report["steps"]],
                         [None, "advance", "option", "walk", "look", "jump", "wait"])

    def test_option_index_is_bounded_by_the_calibration(self):
        script = {"name": "unit", "steps": [{"option": 5}]}
        with self.assertRaises(StoryError):
            run_script(WindowRef(1, 2), script, dry_run=True)

    def test_unknown_action_is_rejected(self):
        with self.assertRaises(StoryError):
            run_script(WindowRef(1, 2), {"name": "u", "steps": [{"teleport": True}]}, dry_run=True)

    def test_walk_duration_is_bounded(self):
        with self.assertRaises(StoryError):
            run_script(WindowRef(1, 2), {"name": "u", "steps": [{"walk": {"ms": 9000}}]}, dry_run=True)


if __name__ == "__main__":
    unittest.main()
