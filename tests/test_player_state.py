"""Unit tests for uga.player_state (BGI-style climbing/gliding/ground/map/UI recognition)."""
from __future__ import annotations

from pathlib import Path
import unittest

from PIL import Image

from uga.player_state import detect_player_state
from uga.qwen4_agent import _is_stalled

GROUND_FRAMES = [
    Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-nb6gvkic\010-tp-07-arrived.jpg"),
    Path(r"F:\UGA\artifacts\live-check\live-053-after-reset.jpg"),
    Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-qlcf7ts9\068-before.jpg"),
]
CLIMBING_FRAMES = [
    Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-nb6gvkic\026-before.jpg"),
    Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-nb6gvkic\028-before.jpg"),
    Path(r"F:\UGA\artifacts\live-check\live-055-after-f8.jpg"),
]
GLIDING_FRAME = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-xnokcs_p\001-glide-01.jpg")
MAP_FRAME = Path(r"F:\UGA\artifacts\live-check\live-056-pre-tool-launch.jpg")
REVIVE_POPUP_FRAME = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-nb6gvkic\021-before.jpg")


class PlayerStateTests(unittest.TestCase):
    def test_ground_climbing_gliding_map_popup_classification(self):
        for p in GROUND_FRAMES:
            if p.is_file():
                res = detect_player_state(Image.open(p))
                self.assertEqual(res["state"], "on_ground", f"Expected on_ground for {p.name}: {res}")
                self.assertIn("地面正常", res["guidance"])
                self.assertIsNone(res["party_health"])
                self.assertNotIn("队伍健康告警", res["guidance"])

        for p in CLIMBING_FRAMES:
            if p.is_file():
                res = detect_player_state(Image.open(p))
                self.assertEqual(res["state"], "climbing", f"Expected climbing for {p.name}: {res}")
                self.assertIn("攀爬中", res["guidance"])
                self.assertIn("严禁误判为滑翔", res["guidance"])

        if GLIDING_FRAME.is_file():
            res = detect_player_state(Image.open(GLIDING_FRAME))
            self.assertEqual(res["state"], "gliding", f"Expected gliding: {res}")

        if MAP_FRAME.is_file():
            res = detect_player_state(Image.open(MAP_FRAME))
            self.assertEqual(res["state"], "map", f"Expected map: {res}")

        if REVIVE_POPUP_FRAME.is_file():
            res = detect_player_state(Image.open(REVIVE_POPUP_FRAME))
            self.assertEqual(res["state"], "ui_or_cutscene", f"Expected ui_or_cutscene: {res}")

    def test_critical_low_red_hp_bar_stays_world_gameplay_and_on_ground(self):
        from uga.observation import inspect_hud
        from uga.teleport_tool import is_map_open

        run_dir = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-s1xqymvu")
        for name in ("072-after.jpg", "073-before.jpg", "076-after.jpg", "080-after.jpg"):
            p = run_dir / name
            if not p.is_file():
                continue
            im = Image.open(p)
            hud = inspect_hud(im)
            self.assertEqual(hud["ui_mode"], "world_gameplay", f"{name}: {hud}")
            self.assertTrue(hud["hp_bar_present"], f"{name}: {hud}")
            self.assertTrue(hud["low_hp"], f"{name}: {hud}")
            self.assertLess(hud["hp_ratio"], 0.25, f"{name}: {hud}")
            ps = detect_player_state(im, hud=hud)
            self.assertEqual(ps["state"], "on_ground", f"{name}: {ps}")
            self.assertFalse(is_map_open(im, hud=hud)["open"], f"{name} must not look like map")

    def test_stall_resets_after_teleport(self):
        stalled_hist = [
            {"state": "glide", "distance_m": 75, "delta": 0.02, "action": {"kind": "glide_steer"}}
            for _ in range(9)
        ]
        self.assertEqual(_is_stalled(stalled_hist), (True, True))
        # Immediately after a teleport_waypoint step, stall must reset to (False, False)
        post_tp = stalled_hist + [
            {"state": "world", "distance_m": 79, "delta": 0.25, "action": {"kind": "teleport_waypoint", "target": "nearest_quest"}},
            {"state": "world", "distance_m": 79, "delta": 0.03, "action": {"kind": "look"}},
        ]
        self.assertEqual(_is_stalled(post_tp), (False, False))


if __name__ == "__main__":
    unittest.main()
