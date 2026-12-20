"""Unit tests for uga.teleport_tool and DSH/Codex-style teleport tool actions."""
from __future__ import annotations

from pathlib import Path
import unittest

from PIL import Image

from uga.qwen4_agent import format_action_brief, validate_action
from uga.teleport_tool import (
    detect_party_health,
    detect_popup_waypoint_rows,
    detect_quest_circle,
    detect_transfer_button,
    detect_waypoints,
    is_map_open,
    load_waypoint_profiles,
    select_best_waypoint,
)

MAP_WITH_SIDEBAR = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-v6ss6iyl\065-before.jpg")
MAP_CLEAN = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-qlcf7ts9\088-before.jpg")
WORLD_ALL_ALIVE = Path(r"F:\UGA\artifacts\live-check\live-053-after-reset.jpg")
WORLD_KAZUHA_DEAD = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-qlcf7ts9\068-before.jpg")
TRANSFER_PANEL = Path(r"F:\GenshinStandaloneTeleport\fixtures\target-panel-transfer.png")
STACKED_POPUP_FRAME = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-4qazzc7b\001-tp-05-selected.jpg")
STACKED_POPUP_BG_CONFLICT = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-909hoifs\039-tp-05-selected-1.jpg")
STEP39_OPENED_MAP = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-909hoifs\039-tp-02-opened.jpg")
TP03_ZOOM_NORMALIZED = Path(r"F:\UGA\artifacts\tp_debug\dbg-tp-03-zoom-normalized.jpg")
TP04_QUEST_LAYER_JUMP = Path(r"F:\UGA\artifacts\tp_debug\dbg-tp-04-quest-layer-jump.jpg")
STAIR_GLOW = Path(__file__).parent / 'fixtures/stair_safety/stone_stairs_glowing_player.png'
ROUTE_SAFETY = Path(__file__).parent / 'fixtures/route_safety'


class TeleportToolTests(unittest.TestCase):
    def test_validate_and_format_teleport_tools(self):
        tp = validate_action({"k": "teleport_waypoint", "target": "ruins_upper_bridge"})
        self.assertEqual(tp, {"kind": "teleport_waypoint", "target": "ruins_upper_bridge"})
        self.assertIn("自动传送", format_action_brief(tp))

        heal = validate_action({"k": "teleport_statue_heal"})
        self.assertEqual(heal, {"kind": "teleport_statue_heal"})
        self.assertIn("七天神像", format_action_brief(heal))

        profiles = load_waypoint_profiles()
        self.assertIn("nearest_quest", profiles)
        self.assertIn("nearest_statue_heal", profiles)

    def test_map_and_waypoint_detection_on_live_frames(self):
        if MAP_WITH_SIDEBAR.is_file():
            im = Image.open(MAP_WITH_SIDEBAR)
            m = is_map_open(im)
            self.assertTrue(m["open"])
            self.assertTrue(m["has_sidebar"])
            self.assertFalse(detect_transfer_button(im)["visible"])
            qc = detect_quest_circle(im)
            self.assertIsNotNone(qc)
            sel = select_best_waypoint(im, "nearest_quest")
            self.assertTrue(sel["ok"])
            self.assertGreater(len(detect_waypoints(im)), 0)

        if MAP_CLEAN.is_file():
            im = Image.open(MAP_CLEAN)
            self.assertTrue(is_map_open(im)["open"])
            self.assertTrue(select_best_waypoint(im, "nearest_quest")["ok"])

        if TRANSFER_PANEL.is_file():
            im = Image.open(TRANSFER_PANEL)
            self.assertTrue(is_map_open(im)["open"])
            self.assertTrue(detect_transfer_button(im)["visible"])

        if STACKED_POPUP_FRAME.is_file():
            im = Image.open(STACKED_POPUP_FRAME)
            hits = detect_popup_waypoint_rows(im)
            self.assertEqual(len(hits), 1)
            self.assertAlmostEqual(hits[0]["y"], 0.689, delta=0.02)

        if STACKED_POPUP_BG_CONFLICT.is_file():
            # Regression for step #39: background map waypoint at y=0.616 must NOT fool popup detection!
            im = Image.open(STACKED_POPUP_BG_CONFLICT)
            hits = detect_popup_waypoint_rows(im)
            self.assertEqual(len(hits), 1)
            self.assertAlmostEqual(hits[0]["y"], 0.689, delta=0.02)

        if STEP39_OPENED_MAP.is_file():
            # Regression for step #39: must reject custom pin and 236m far-away waypoint (>0.065 from quest/center)
            im = Image.open(STEP39_OPENED_MAP)
            sel = select_best_waypoint(im, "nearest_quest")
            self.assertTrue(sel["ok"])
            self.assertEqual(len(sel["ranked"]), 1)
            self.assertAlmostEqual(sel["chosen"]["x"], 0.5448, delta=0.015)
            self.assertAlmostEqual(sel["chosen"]["y"], 0.5046, delta=0.015)

    @unittest.skipUnless(TP03_ZOOM_NORMALIZED.is_file(), "TP03 debug frame unavailable")
    def test_dashed_quest_circle_on_zoom_normalized_frame(self):
        with Image.open(TP03_ZOOM_NORMALIZED) as image:
            center = detect_quest_circle(image)
        self.assertIsNotNone(center)
        self.assertAlmostEqual(center[0], 0.474, delta=0.006)
        self.assertAlmostEqual(center[1], 0.506, delta=0.006)

    @unittest.skipUnless(TP04_QUEST_LAYER_JUMP.is_file(), "TP04 debug frame unavailable")
    def test_existing_pin_delete_track_panel_is_not_transfer(self):
        with Image.open(TP04_QUEST_LAYER_JUMP) as image:
            button = detect_transfer_button(image)
        self.assertTrue(button["is_pin_editor"], button)
        self.assertFalse(button["visible"], button)

    def test_yellow_terrain_without_quest_diamond_is_rejected(self):
        from PIL import ImageDraw

        image = Image.new("RGB", (1540, 876), "#28403e")
        draw = ImageDraw.Draw(image)
        draw.ellipse((690, 405, 766, 481), fill="#c6a232")
        self.assertIsNone(detect_quest_circle(image))

    def test_offscreen_quest_badge_rejects_right_rail_ui(self):
        from PIL import ImageDraw
        from uga.teleport_tool import detect_offscreen_quest_badge

        image = Image.new("RGB", (1280, 720), "#141419")
        draw = ImageDraw.Draw(image)
        draw.ellipse((1184, 80, 1264, 160), fill="#141419")
        draw.polygon([(1200, 98), (1226, 110), (1200, 122)], fill="#ffd700")
        draw.polygon([(1232, 106), (1248, 122), (1232, 138), (1216, 122)], fill="#5096f5")

        self.assertIsNone(detect_offscreen_quest_badge(image))

    def test_path_safety_detects_target_cliff_frame(self):
        from uga.teleport_tool import assess_path_safety
        target = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-ffwazqx4\001-before.jpg")
        if target.is_file():
            result = assess_path_safety(Image.open(target))
            self.assertFalse(result["walkable"], result)
            self.assertEqual(result["risk_level"], "danger")
            self.assertEqual(result["hazard"], "cliff_drop")

    def test_wood_to_grass_is_walkable_but_chasm_is_danger(self):
        from uga.teleport_tool import assess_path_safety

        live = Path(r"F:\\UGA\\artifacts\\live_precheck.jpg")
        chasm = Path(r"F:\\UGA\\artifacts\\qwen4-quest-runs\\qwen4-ffwazqx4\\001-before.jpg")
        if live.is_file():
            result = assess_path_safety(Image.open(live))
            self.assertTrue(result["walkable"], result)
        if chasm.is_file():
            result = assess_path_safety(Image.open(chasm))
            self.assertFalse(result["walkable"], result)
            self.assertEqual(result["risk_level"], "danger")
            self.assertEqual(result["hazard"], "cliff_drop")
        flat_bridge = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-qo2t5pp6\030-before.jpg")
        if flat_bridge.is_file():
            result = assess_path_safety(Image.open(flat_bridge))
            self.assertTrue(result["walkable"], result)
            self.assertNotEqual(result["hazard"], "cliff_drop")
        kazuha_cliff = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-wnxaxsf_\045-before.jpg")
        if kazuha_cliff.is_file():
            result = assess_path_safety(Image.open(kazuha_cliff))
            self.assertFalse(result["walkable"], result)
            self.assertEqual(result["risk_level"], "danger")
            self.assertEqual(result["hazard"], "cliff_drop")
        qiqi_cliff = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-kw2ti1h8\071-before.jpg")
        if qiqi_cliff.is_file():
            result = assess_path_safety(Image.open(qiqi_cliff))
            self.assertFalse(result["walkable"], result)
            self.assertEqual(result["risk_level"], "danger")
            self.assertEqual(result["hazard"], "cliff_drop")
        r14_edge = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-s1xqymvu\071-before.jpg")
        if r14_edge.is_file():
            result = assess_path_safety(Image.open(r14_edge))
            self.assertEqual(result["safe_side"], "left", result)
            self.assertLess(result["right_sim"], 0.45, result)
            self.assertGreater(result["left_sim"], 0.55, result)

    def test_ledge_views_do_not_prefer_broken_side_or_long_steps(self):
        from PIL import ImageEnhance
        from uga.teleport_tool import assess_path_safety

        for name in ('ledge_spawn_79m', 'ledge_spawn_pfy', 'ledge_reference_041'):
            with Image.open(ROUTE_SAFETY / f'{name}.jpg') as source:
                for size, factor in ((source.size, 1.), ((864, 486), .95), ((1280, 720), 1.05)):
                    with self.subTest(frame=name, size=size, brightness=factor):
                        frame = ImageEnhance.Brightness(source.resize(size)).enhance(factor)
                        result = assess_path_safety(frame)
                        self.assertIn(result['near_ground']['front'], ('unknown', 'gap'), result)
                        self.assertIn(result['near_ground']['right'], ('unknown', 'gap'), result)
                        self.assertNotEqual(result['safe_side'], 'right', result)
                        self.assertFalse(result['safe_for_long'], result)

    def test_uncertain_downward_ledge_view_does_not_recommend_marginal_side(self):
        from PIL import ImageEnhance
        from uga.teleport_tool import assess_path_safety

        for name in ('ledge_qoder_v4_look', 'ledge_qoder_v5_glow', 'ledge_qoder_v5_still'):
            with Image.open(ROUTE_SAFETY / f'{name}.jpg') as source:
                for size, factor in ((source.size, 1.), ((864, 486), .95), ((1280, 720), 1.05)):
                    with self.subTest(frame=name, size=size, brightness=factor):
                        result = assess_path_safety(ImageEnhance.Brightness(source.resize(size)).enhance(factor))
                        self.assertEqual(result['near_ground']['front'], 'unknown', result)
                        if name.endswith('glow'):
                            self.assertEqual(result['hazard'], 'ground_occluded', result)
                            self.assertEqual(result['safe_side'], 'none', result)
                        self.assertEqual(result['risk_level'], 'caution', result)
                        self.assertLess(result['right_sim'], .60, result)
                        self.assertEqual(result['near_ground']['right'], 'unknown', result)
                        self.assertNotEqual(result['safe_side'], 'right', result)
                        self.assertFalse(result['safe_for_long'], result)

    def test_bridge_gap_veto_is_independent_of_unchanged_minimap_anchor(self):
        from PIL import ImageDraw
        from uga.guide_tracker import extract_minimap_features
        from uga.guide_trajectory import match_path_anchor
        from uga.teleport_tool import assess_path_safety

        with Image.open(ROUTE_SAFETY / 'main_bridge_068.jpg') as bridge:
            w, h = bridge.size
            baseline = assess_path_safety(bridge)
            self.assertEqual(baseline['near_ground'], dict(front='clear', left='clear', right='clear'))
            self.assertTrue(baseline['safe_for_long'], baseline)
            anchors = [(8, {'path_hint': 'bridge'}, extract_minimap_features(bridge))]
            for color in ((5, 5, 5), (160, 170, 180)):
                with self.subTest(band=color):
                    frame = bridge.copy()
                    ImageDraw.Draw(frame).rectangle((int(.35*w), int(.66*h), int(.65*w), int(.715*h)),
                                                    fill=color)
                    match = match_path_anchor(extract_minimap_features(frame), anchors)
                    self.assertEqual(match['reference_index'], 8)
                    self.assertGreater(match['ncc'], .99)
                    result = assess_path_safety(frame)
                    self.assertEqual(result['near_ground']['front'], 'gap', result)
                    self.assertEqual(result['risk_level'], 'danger', result)
                    self.assertFalse(result['walkable'], result)
                    self.assertFalse(result['safe_for_long'], result)

    def test_local_bands_flag_only_the_affected_side(self):
        from PIL import ImageDraw
        from uga.teleport_tool import assess_path_safety

        for w, h in ((480, 270), (1280, 720)):
            for side, other, x0, x1 in (('left', 'right', .18, .32), ('right', 'left', .68, .82)):
                for value, expected in ((5, 'gap'), (180, 'gap'), (115, 'unknown')):
                    with self.subTest(side=side, band=value, size=(w, h)):
                        frame = Image.new('RGB', (w, h), (80,) * 3)
                        ImageDraw.Draw(frame).rectangle((int(w*x0), int(h*.62), int(w*x1), int(h*.67)),
                                                        fill=(value,) * 3)
                        result = assess_path_safety(frame)
                        self.assertEqual(result['near_ground'], {side: expected, other: 'clear', 'front': 'clear'})
                        self.assertNotEqual(result['safe_side'], side)
                        self.assertFalse(result['safe_for_long'])

    def test_small_input_and_one_obscured_flank_are_inconclusive(self):
        from PIL import ImageDraw
        from uga.teleport_tool import assess_path_safety

        tiny = assess_path_safety(Image.new('RGB', (128, 72), (80,) * 3))
        self.assertEqual(tiny['near_ground'], dict(front='unknown', left='unknown', right='unknown'))
        self.assertFalse(tiny['safe_for_long'])
        frame = Image.new('RGB', (800, 450), (80,) * 3)
        ImageDraw.Draw(frame).rectangle((272, 280, 336, 300), fill=(5,) * 3)
        result = assess_path_safety(frame)
        self.assertEqual(result['near_ground']['front'], 'unknown', result)
        self.assertFalse(result['safe_for_long'])

    def test_far_material_seam_vs_near_occlusion_and_extreme_band(self):
        from PIL import ImageDraw
        from uga.teleport_tool import assess_path_safety

        # A one-sided patch of vegetation can border a continuous stone road.
        # Retain the veto when the same patch reaches the feet, or is a void.
        for y, color, expected in ((.56, (28, 102, 55), 'clear'),
                                   (.67, (28, 102, 55), 'unknown'),
                                   (.56, (5, 5, 5), 'unknown')):
            with self.subTest(y=y, color=color):
                frame = Image.new('RGB', (800, 450), (80, 80, 80))
                ImageDraw.Draw(frame).rectangle((272, int(450*y), 336, int(450*(y+.055))), fill=color)
                result = assess_path_safety(frame)
                self.assertEqual(result['near_ground']['front'], expected, result)

    def test_bright_avatar_over_grass_stone_seam_allows_only_short_steps(self):
        from uga.teleport_tool import assess_path_safety

        root = Path(__file__).resolve().parents[1] / 'artifacts/qwen4-quest-runs/mcp'
        samples = [root / 'stdio-17ysr2qh/11-observe_game.jpg',
                   root / 'stdio-15yo7hqh/11-observe_game.jpg',
                   root / 'session-0w4hzkzz/lumine2-delegations/movement-bs2v0cqk/action-001.jpg']
        if not all(path.is_file() for path in samples):
            self.skipTest('local bridge captures not present')
        for path in samples:
            with self.subTest(image=path.name), Image.open(path) as frame:
                result = assess_path_safety(frame)
                self.assertEqual(result['risk_level'], 'caution', result)
                self.assertFalse(result['safe_for_long'])

    def test_glowing_avatar_at_textured_stairs_allows_only_short_steps(self):
        from PIL import ImageEnhance
        from uga.teleport_tool import assess_path_safety

        # This redacted frame previously triggered cliff_drop before any input.
        with Image.open(STAIR_GLOW) as source:
            for size in (source.size, (864, 486), (1280, 720), (1728, 972)):
                frame = source.resize(size, Image.Resampling.BILINEAR)
                for factor in (.95, 1.0, 1.05):
                    with self.subTest(size=size, brightness=factor):
                        result = assess_path_safety(ImageEnhance.Brightness(frame).enhance(factor))
                        self.assertEqual(result['near_ground']['front'], 'clear', result)
                        self.assertEqual(result['risk_level'], 'caution', result)
                        self.assertTrue(result['walkable'], result)
                        self.assertFalse(result['safe_for_long'], result)

    def test_distant_stairs_cannot_clear_a_near_drop(self):
        from PIL import ImageDraw
        from uga.teleport_tool import assess_path_safety

        with Image.open(STAIR_GLOW) as source:
            w, h = source.size
            for kind, top, bottom, value in [('dark gap', .59, .63, 10),
                                              ('bright lip', .59, .60, 180),
                                              ('haze', .55, .78, 180),
                                              ('void', .55, .78, 5)]:
                with self.subTest(kind=kind):
                    frame = source.copy()
                    ImageDraw.Draw(frame).rectangle((0, int(h*top), w-1, int(h*bottom)-1),
                                                    fill=(value,) * 3)
                    result = assess_path_safety(frame)
                    self.assertEqual(result['risk_level'], 'danger', result)
                    self.assertEqual(result['hazard'], 'cliff_drop', result)
                    self.assertFalse(result['walkable'], result)

    def test_repeated_lines_without_tread_texture_do_not_clear_a_lip(self):
        from PIL import ImageDraw
        from uga.teleport_tool import assess_path_safety

        # Preserve the same foreground, avatar and single strongest lip. A distant
        # smooth wall with horizontal stripes supplies no evidence of solid treads.
        with Image.open(STAIR_GLOW) as source:
            w, h = source.size
            for stripe_count in (0, 7):
                with self.subTest(stripes=stripe_count):
                    frame = source.copy()
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, int(h*.20), w-1, int(h*.45)-1), fill=(50,) * 3)
                    for i in range(stripe_count):
                        y = int(h * (.22 + .03*i))
                        draw.rectangle((0, y, w-1, y+1), fill=(160,) * 3)
                    result = assess_path_safety(frame)
                    self.assertEqual(result['risk_level'], 'danger', result)
                    self.assertFalse(result['walkable'], result)

    def test_path_safety_synthetic_void_haze_and_material_seam(self):
        import numpy as np
        from uga.teleport_tool import assess_path_safety

        # Broad floor seam without any brightness collapse must remain walkable.
        rgb = np.full((432, 768, 3), (80, 65, 45), dtype=np.uint8)
        rgb[:int(432 * .70)] = (45, 80, 45)
        result = assess_path_safety(Image.fromarray(rgb))
        self.assertEqual(result['near_ground']['front'], 'clear', result)
        self.assertTrue(result["walkable"], result)
        for color in ((5, 5, 5), (160, 170, 180), (40, 40, 40)):
            with self.subTest(ahead_color=color):
                rgb = np.full((432, 768, 3), (110, 100, 90), dtype=np.uint8)
                rgb[:int(432 * .76)] = color
                result = assess_path_safety(Image.fromarray(rgb))
                self.assertFalse(result["walkable"], result)
                self.assertEqual(result["risk_level"], "danger")

    def test_party_health_detection(self):
        if WORLD_ALL_ALIVE.is_file():
            hp = detect_party_health(Image.open(WORLD_ALL_ALIVE))
            self.assertTrue(hp["in_world"])
            self.assertEqual(hp["dead_slots"], [])
            self.assertFalse(hp["needs_heal"])

        if WORLD_KAZUHA_DEAD.is_file():
            hp = detect_party_health(Image.open(WORLD_KAZUHA_DEAD))
            self.assertTrue(hp["in_world"])
            self.assertEqual(hp["dead_slots"], [2])
            self.assertTrue(hp["needs_heal"])

    def test_live_failure_regressions(self):
        from uga.map_vision import find_quest_region_in_drawer, read_zoom_slider
        from uga.teleport_tool import detect_offscreen_quest_badge

        # Regression 1: Pin-editor panel ("标记 / [F] 确认") must NEVER trigger detect_transfer_button
        pin_panel = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-brz9h0ns\003-tp-05-selected-1.jpg")
        if pin_panel.is_file():
            tb = detect_transfer_button(Image.open(pin_panel))
            self.assertFalse(tb["visible"])
            self.assertTrue(tb["is_pin_editor"])

        # Regression 2: Snowy map zoom slider must read cleanly (ok=True, diamond near y≈0.47, NOT snow at y≈0.57)
        snow_map = Path(r"F:\UGA\artifacts\live-check\live-058-pre-tp-test.jpg")
        if snow_map.is_file():
            zr = read_zoom_slider(Image.open(snow_map))
            self.assertTrue(zr["ok"], f"Snowy map zoom read failed: {zr}")
            self.assertLess(zr["diamond_y"], 0.51)

        # Regression 3: Region drawer blue quest diamond locates 至冬 button directly
        drawer = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-qu__bxd4\002-tp-02-region-drawer.jpg")
        if drawer.is_file():
            qr = find_quest_region_in_drawer(Image.open(drawer))
            self.assertTrue(qr["found"], f"Quest diamond in drawer missed: {qr}")
            self.assertGreater(qr["click_xy"][0], 0.85)
            self.assertAlmostEqual(qr["click_xy"][1], 0.414, delta=0.04)

        # Regression 4: Off-screen quest badge detected on distant region map (10537m away) and NOT on on-screen quest
        far_map = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-qu__bxd4\003-tp-01-map-opened.jpg")
        if far_map.is_file():
            badge = detect_offscreen_quest_badge(Image.open(far_map))
            self.assertIsNotNone(badge)
            # Regression 5: detect_statues finds BOTH real circular cyan Statues of The Seven on 003-tp-01-map-opened.jpg
            from uga.teleport_tool import detect_statues
            statues = detect_statues(Image.open(far_map))
            self.assertEqual(len(statues), 2, f"Expected 2 real statues, got: {statues}")
            self.assertTrue(all(s["kind"] == "statue" for s in statues))
        if STEP39_OPENED_MAP.is_file():
            self.assertIsNone(detect_offscreen_quest_badge(Image.open(STEP39_OPENED_MAP)))

        # Regression 6 (manual-walk report): wrong-nation Sumeru map must detect offscreen quest badge
        # (top-left ~0.199, 0.104) and reject false yellow-grass quest circles; overlapped arrow frame
        # must detect BOTH real quest circle AND player arrow at ~0.50, 0.50 for +0.012 right-offset click.
        sumeru_map = Path(r"F:\UGA\artifacts\qwen4-quest-runs\act-82dmki9u\before.jpg")
        if sumeru_map.is_file():
            im_s = Image.open(sumeru_map)
            self.assertIsNone(detect_quest_circle(im_s))
            s_badge = detect_offscreen_quest_badge(im_s)
            self.assertIsNotNone(s_badge)
            self.assertAlmostEqual(s_badge[0], 0.199, delta=0.03)
        overlap_map = Path(r"F:\UGA\artifacts\qwen4-quest-runs\qwen4-d5noiobp\022-tp-01-map-opened.jpg")
        if overlap_map.is_file():
            from uga.teleport_tool import detect_map_player_arrow
            im_o = Image.open(overlap_map)
            self.assertIsNotNone(detect_quest_circle(im_o))
            arrow = detect_map_player_arrow(im_o)
            self.assertIsNotNone(arrow)
            self.assertAlmostEqual(arrow[0], 0.5, delta=0.03)

    def test_bgi_statue_heal_config_and_approach_fallback(self):
        from unittest.mock import patch
        from uga import teleport_tool

        cfg = teleport_tool.load_heal_statue_config()
        self.assertEqual(cfg["point_id"], "sumeru_dendro_statue")
        self.assertEqual(cfg["region"], "须弥")
        self.assertEqual(cfg["bgi_id"], 471)
        self.assertAlmostEqual(float(cfg["hp_restore_duration_s"]), 5.0)

        # Simulate landing with 2 dead slots, remaining unhealed during initial wait, then healing after 1 walk approach!
        walk_actions: list[dict] = []
        health_seq = [
            {"in_world": True, "active_hp": 0.51, "dead_slots": [1, 3], "needs_heal": True},  # before
            {"in_world": True, "active_hp": 0.51, "dead_slots": [1, 3], "needs_heal": True},  # initial poll
            {"in_world": True, "active_hp": 1.0, "dead_slots": [], "needs_heal": False},      # after approach walk!
        ]
        idx = {"i": 0}

        def fake_health(_img):
            cur = health_seq[min(idx["i"], len(health_seq) - 1)]
            idx["i"] += 1
            return cur

        class _Act:
            def execute(self, act):
                walk_actions.append(act)
                return {"ok": True}

            def _sleep_guarded(self, _s):
                pass

        # 1. Default tool mode (check_health=False): teleports to BGI statue id 471 and waits 5s without HP polling
        slept: list[float] = []

        class _WaitAct:
            def execute(self, act):
                walk_actions.append(act)
                return {"ok": True}

            def _sleep_guarded(self, s):
                slept.append(s)

        with patch.object(teleport_tool, "execute_teleport", return_value={"ok": True, "arrived_world": True}) as mock_tp, \
             patch.object(teleport_tool, "detect_party_health", side_effect=AssertionError("must not poll HP by default")):
            res_default = teleport_tool.execute_statue_heal(_WaitAct(), None)

        self.assertTrue(res_default["ok"])
        self.assertEqual(res_default["bgi_id"], 471)
        self.assertEqual(res_default["statue_name"], "七天神像-草")
        self.assertEqual(res_default["heal_region"], "须弥")
        self.assertAlmostEqual(res_default["waited_s"], 5.0)
        self.assertEqual(slept, [5.0])
        _, kwargs = mock_tp.call_args
        self.assertEqual(kwargs["target_name"], "sumeru_dendro_statue")
        self.assertEqual(kwargs["region"], "须弥")
        self.assertEqual(kwargs["kind"], "statue")
        self.assertEqual(kwargs["expected_area"], "化城郭")

        # 2. Explicit check_health=True mode still supports pre/post HP polling and approach fallback
        with patch.object(teleport_tool, "execute_teleport", return_value={"ok": True, "arrived_world": True}), \
             patch.object(teleport_tool, "capture_window", return_value=Image.new("RGB", (64, 64))), \
             patch.object(teleport_tool, "detect_party_health", side_effect=fake_health), \
             patch.object(teleport_tool, "load_heal_statue_config", return_value={**cfg, "hp_restore_duration_s": 0.01, "approach_extra_wait_s": 0.01}):
            res = teleport_tool.execute_statue_heal(_Act(), None, check_health=True)

        self.assertTrue(res["ok"])
        self.assertTrue(res["healed"])
        self.assertEqual(res["approach_attempts"], 1)
        self.assertEqual(len(walk_actions), 1)
        self.assertEqual(walk_actions[0]["kind"], "walk")

    def test_coordinate_teleport_and_drag_action_integration(self):
        import tempfile
        from uga.map_coords import WaypointRegistry
        from uga.map_navigator import CoordinateTeleportNavigator
        from uga.map_vision import BigMapLocalizer, RegionDrawerOCR

        # 1. Validate Qwen4 action schema for coordinate teleport & drag_client
        drag = validate_action({"k": "drag_client", "x1": 0.6, "y1": 0.5, "x2": 0.3, "y2": 0.5, "ms": 400})
        self.assertEqual(drag["kind"], "drag_client")
        self.assertEqual(drag["duration_ms"], 400)
        self.assertIn("drag", format_action_brief(drag))

        tp = validate_action({"k": "teleport_waypoint", "target": "new_kijie_city", "x": 2297.8, "y": -824.4, "region": "挪德卡莱"})
        self.assertEqual(tp["x"], 2297.8)
        self.assertEqual(tp["y"], -824.4)
        self.assertEqual(tp["region"], "挪德卡莱")
        self.assertIn("坐标传送", format_action_brief(tp))

        heal = validate_action({"k": "teleport_statue_heal", "region": "蒙德"})
        self.assertEqual(heal["region"], "蒙德")

        # 2. End-to-end integration using REAL WaypointRegistry + REAL BigMapLocalizer (on real map capture) + REAL RegionDrawerOCR + REAL CoordinateTeleportNavigator
        if not STEP39_OPENED_MAP.is_file():
            return

        real_map = Image.open(STEP39_OPENED_MAP).convert("RGB")
        with tempfile.TemporaryDirectory() as tmp:
            loc = BigMapLocalizer(atlas_dir=Path(tmp))
            loc.register_atlas_tile(
                real_map,
                "Teyvat",
                center_game_xy=(2297.8, -824.4),
                px_per_game_unit=1.0,
                save=True,
            )
            self.assertTrue(loc.has_atlas("Teyvat"))

            ocr = RegionDrawerOCR(
                ocr_fn=lambda _im: [
                    {"text": "每日委托：挪德卡莱", "x": 0.85, "y": 0.25, "bbox": [0.76, 0.23, 0.94, 0.27]},
                    {"text": "挪德卡莱", "x": 0.85, "y": 0.72, "bbox": [0.78, 0.70, 0.92, 0.74]},
                ]
            )
            reg = WaypointRegistry.load()

            actions_log: list[dict] = []
            state = {"stage": "map_open"}

            class _FakeActuator:
                def execute(self, act):
                    actions_log.append(act)
                    if act["kind"] == "click_client":
                        if abs(act["x"] - 0.960) < 0.03 and abs(act["y"] - 0.942) < 0.03:
                            state["stage"] = "drawer_open"
                        elif abs(act["x"] - 0.85) < 0.05 and abs(act["y"] - 0.72) < 0.05:
                            state["stage"] = "region_switched"
                        elif abs(act["x"] - 0.875) < 0.05 and abs(act["y"] - 0.935) < 0.05:
                            state["stage"] = "arrived"
                        elif state["stage"] in {"region_switched", "map_open"}:
                            state["stage"] = "transfer_panel"
                    return {"ok": True}

                def _sleep_guarded(self, _s):
                    pass

            nav = CoordinateTeleportNavigator(
                registry=reg,
                localizer=loc,
                region_ocr=ocr,
                detector_overrides={
                    "is_map_open": lambda _im: {"open": state["stage"] != "arrived", "has_sidebar": False},
                    "detect_region_drawer_open": lambda _im: {"open": state["stage"] == "drawer_open", "panel_dark": 0.8, "text_ratio": 0.06},
                    "detect_transfer_button": lambda _im: {"visible": state["stage"] == "transfer_panel", "click_xy": [0.875, 0.935]},
                    "inspect_hud": lambda _im: {"minimap_present": state["stage"] == "arrived", "hp_bar_present": state["stage"] == "arrived"},
                },
            )
            res = nav.execute(
                _FakeActuator(),
                lambda: real_map,
                target_name="nodkrai_new_kijie_city",
                x=2297.8,
                y=-824.4,
                region="挪德卡莱",
                arrival_timeout_s=2.0,
            )
            self.assertTrue(res["ok"], f"End-to-end integration failed: {res}")
            self.assertEqual(res["mode"], "coordinate")
            self.assertTrue(res["arrived_world"])
            # Confirm bottom-right region switcher star & bottom-up OCR region row (y=0.72, NOT 每日委托 y=0.25) were clicked!
            clicked_ys = [round(a["y"], 2) for a in actions_log if a["kind"] == "click_client"]
            self.assertIn(0.94, clicked_ys)
            self.assertIn(0.72, clicked_ys)
            self.assertNotIn(0.25, clicked_ys)


if __name__ == "__main__":
    unittest.main()
