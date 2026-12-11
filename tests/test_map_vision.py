"""Tests for uga.map_vision (zoom slider, SIFT localizer/VO, region drawer OCR)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from uga.map_vision import (
    BigMapLocalizer,
    DEFAULT_ATLAS_DIR,
    RegionDrawerOCR,
    build_map_hud_mask,
    detect_region_drawer_open,
    read_zoom_slider,
    zoom_clicks_needed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAME_UNDERGROUND_CLEAN = REPO_ROOT / "artifacts" / "qwen4-quest-runs" / "qwen4-909hoifs" / "039-tp-02-opened.jpg"
FRAME_DIMMED_CLEAN = REPO_ROOT / "artifacts" / "qwen4-quest-runs" / "qwen4-qlcf7ts9" / "088-before.jpg"
FRAME_YELLOW_SIDEBAR = REPO_ROOT / "artifacts" / "qwen4-quest-runs" / "qwen4-v6ss6iyl" / "065-before.jpg"
FRAME_LIVE_BANNER = REPO_ROOT / "artifacts" / "live-check" / "live-056-pre-tool-launch.jpg"
FRAME_OVERWORLD_CLEAN = REPO_ROOT / "artifacts" / "qwen4-quest-runs" / "qwen4-iz7tk2zn" / "006-tp-02-opened.jpg"
FRAME_NON_MAP = REPO_ROOT / "artifacts" / "qwen4-quest-runs" / "qwen4-909hoifs" / "039-tp-07-arrived.jpg"


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class TestZoomSlider(unittest.TestCase):
    @unittest.skipUnless(FRAME_UNDERGROUND_CLEAN.is_file(), "real map frame missing")
    def test_read_zoom_slider_on_real_map_frames(self) -> None:
        for frame_path in (FRAME_UNDERGROUND_CLEAN, FRAME_DIMMED_CLEAN, FRAME_LIVE_BANNER, FRAME_YELLOW_SIDEBAR):
            if not frame_path.is_file():
                continue
            with self.subTest(frame=frame_path.name):
                res = read_zoom_slider(_load_rgb(frame_path))
                self.assertTrue(res["ok"], f"failed on {frame_path.name}: {res}")
                self.assertGreaterEqual(res["slider_pos"], 0.0)
                self.assertLessEqual(res["slider_pos"], 1.0)
                self.assertGreaterEqual(res["zoom_level"], 1.0)
                self.assertLessEqual(res["zoom_level"], 6.0)
                # Known captures sit near mid-zoom (y ~ 0.487 -> slider_pos ~ 0.59, zoom ~ 3.94).
                self.assertAlmostEqual(res["diamond_y"], 0.487, delta=0.015)
                self.assertGreater(res["peak_score"], 0.25)

    @unittest.skipUnless(FRAME_OVERWORLD_CLEAN.is_file(), "real overworld map frame missing")
    def test_read_zoom_slider_detects_higher_zoom_position(self) -> None:
        res_mid = read_zoom_slider(_load_rgb(FRAME_UNDERGROUND_CLEAN))
        res_hi = read_zoom_slider(_load_rgb(FRAME_OVERWORLD_CLEAN))
        self.assertTrue(res_hi["ok"], f"failed on overworld frame: {res_hi}")
        # 006-tp-02-opened has its diamond higher on the rail (more zoomed in).
        self.assertLess(res_hi["diamond_y"], res_mid["diamond_y"])
        self.assertGreater(res_hi["slider_pos"], res_mid["slider_pos"])
        self.assertGreater(res_hi["zoom_level"], res_mid["zoom_level"])

    @unittest.skipUnless(FRAME_NON_MAP.is_file(), "real non-map frame missing")
    def test_read_zoom_slider_rejects_non_map_frame(self) -> None:
        res = read_zoom_slider(_load_rgb(FRAME_NON_MAP))
        self.assertFalse(res["ok"])

    def test_read_zoom_slider_synthetic_extremes(self) -> None:
        w, h = 1280, 720
        for expected_pos, expected_zoom, y_frac in (
            (1.0, 6.0, 0.425),
            (0.5, 3.5, 0.500),
            (0.0, 1.0, 0.575),
        ):
            with self.subTest(expected_zoom=expected_zoom):
                im = Image.new("RGB", (w, h), (40, 48, 56))
                draw = ImageDraw.Draw(im)
                cx = int(round(0.025 * w))
                cy = int(round(y_frac * h))
                # Draw diamond handle centered on the vertical rail.
                r = 8
                draw.polygon(
                    [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)],
                    fill=(242, 242, 242),
                )
                res = read_zoom_slider(im)
                self.assertTrue(res["ok"], f"failed on synthetic diamond y={y_frac}: {res}")
                self.assertAlmostEqual(res["slider_pos"], expected_pos, delta=0.05)
                self.assertAlmostEqual(res["zoom_level"], expected_zoom, delta=0.25)

    def test_zoom_clicks_needed_signed_and_clamped(self) -> None:
        self.assertEqual(zoom_clicks_needed(3.5, 3.7), 0)
        self.assertEqual(zoom_clicks_needed(3.5, 3.2), 0)
        self.assertEqual(zoom_clicks_needed(2.0, 4.0), 3)
        self.assertEqual(zoom_clicks_needed(4.5, 2.0), -4)
        # Just outside tolerance (0.40 > 0.35) must still emit at least +/-1 click.
        self.assertEqual(zoom_clicks_needed(3.0, 3.4, step_per_click=1.0, tolerance=0.35), 1)
        self.assertEqual(zoom_clicks_needed(3.0, 2.6, step_per_click=1.0, tolerance=0.35), -1)
        # Clamped to max_clicks.
        self.assertEqual(zoom_clicks_needed(1.0, 6.0, step_per_click=0.2, max_clicks=5), 5)
        self.assertEqual(zoom_clicks_needed(6.0, 1.0, step_per_click=0.2, max_clicks=5), -5)


class TestBigMapLocalizer(unittest.TestCase):
    def test_default_atlas_dir_and_missing_atlas(self) -> None:
        self.assertEqual(DEFAULT_ATLAS_DIR, REPO_ROOT / "data" / "map_atlas")
        with tempfile.TemporaryDirectory() as tmp:
            loc = BigMapLocalizer(atlas_dir=Path(tmp))
            self.assertFalse(loc.has_atlas("NonExistentMap"))
            blank = Image.new("RGB", (320, 180), (30, 40, 50))
            res = loc.localize_big_map(blank, map_name="NonExistentMap")
            self.assertFalse(res["ok"])
            self.assertEqual(res["reason"], "atlas_not_found")
            self.assertIsNone(res["center_game_xy"])
            self.assertIsNone(res["center_atlas_px"])

    @unittest.skipUnless(FRAME_UNDERGROUND_CLEAN.is_file(), "real map frame missing")
    def test_register_localize_shifted_and_scaled_subview(self) -> None:
        atlas_img = _load_rgb(FRAME_UNDERGROUND_CLEAN)
        w, h = atlas_img.size

        center_game_xy = (1200.0, -450.0)
        px_per_game_unit = 2.0
        axis_sign = (-1.0, -1.0)

        with tempfile.TemporaryDirectory() as tmp:
            loc = BigMapLocalizer(atlas_dir=Path(tmp))
            reg = loc.register_atlas_tile(
                atlas_img,
                "Teyvat",
                center_game_xy=center_game_xy,
                px_per_game_unit=px_per_game_unit,
                axis_sign=axis_sign,
                save=True,
            )
            self.assertTrue(reg["ok"])
            self.assertTrue(loc.has_atlas("Teyvat"))
            self.assertGreater(reg["keypoints"], 100)

            # Crop a shifted 60%x60% sub-view centered at (0.58*w, 0.54*h) and scale 1.25x.
            cx, cy = int(0.58 * w), int(0.54 * h)
            cw, ch = int(0.60 * w), int(0.60 * h)
            left, top = cx - cw // 2, cy - ch // 2
            crop = atlas_img.crop((left, top, left + cw, top + ch))
            scale = 1.25
            live = crop.resize((int(round(cw * scale)), int(round(ch * scale))), Image.Resampling.BILINEAR)

            # Reload into a fresh localizer instance to verify disk persistence.
            loc2 = BigMapLocalizer(atlas_dir=Path(tmp))
            self.assertTrue(loc2.has_atlas("Teyvat"))
            res = loc2.localize_big_map(live, map_name="Teyvat")

            self.assertTrue(res["ok"], f"localization failed: {res}")
            self.assertGreaterEqual(res["inliers"], 50)
            self.assertGreater(res["confidence"], 0.6)
            self.assertAlmostEqual(res["estimated_scale"], scale, delta=0.05)

            true_atlas_cx = left + cw / 2.0
            true_atlas_cy = top + ch / 2.0
            est_px, est_py = res["center_atlas_px"]
            px_err = float(np.hypot(est_px - true_atlas_cx, est_py - true_atlas_cy))
            self.assertLess(px_err, 3.0, f"atlas center error too high: {px_err:.2f}px")

            expected_gx = center_game_xy[0] + (true_atlas_cx - w / 2.0) / (px_per_game_unit * axis_sign[0])
            expected_gy = center_game_xy[1] + (true_atlas_cy - h / 2.0) / (px_per_game_unit * axis_sign[1])
            est_gx, est_gy = res["center_game_xy"]
            self.assertAlmostEqual(est_gx, expected_gx, delta=2.0)
            self.assertAlmostEqual(est_gy, expected_gy, delta=2.0)

    @unittest.skipUnless(FRAME_UNDERGROUND_CLEAN.is_file(), "real map frame missing")
    def test_estimate_pan_delta_on_shifted_crops(self) -> None:
        base = _load_rgb(FRAME_UNDERGROUND_CLEAN)
        w, h = base.size
        cw, ch = int(0.75 * w), int(0.75 * h)

        # Before crop at (x0, y0); after crop shifted +70px right and +40px down in base
        # => terrain appears shifted (-70px, -40px) on screen.
        x0, y0 = int(0.10 * w), int(0.10 * h)
        shift_x, shift_y = 70, 40
        before = base.crop((x0, y0, x0 + cw, y0 + ch))
        after = base.crop((x0 + shift_x, y0 + shift_y, x0 + shift_x + cw, y0 + shift_y + ch))

        loc = BigMapLocalizer()
        vo = loc.estimate_pan_delta(before, after)
        self.assertTrue(vo["ok"], f"visual odometry failed: {vo}")
        self.assertGreaterEqual(vo["inliers"], 50)
        self.assertAlmostEqual(vo["scale_ratio"], 1.0, delta=0.03)
        self.assertAlmostEqual(vo["dx_norm"], -shift_x / cw, delta=0.006)
        self.assertAlmostEqual(vo["dy_norm"], -shift_y / ch, delta=0.006)

    @unittest.skipUnless(FRAME_YELLOW_SIDEBAR.is_file(), "real sidebar frame missing")
    def test_hud_mask_excludes_hud_and_yellow_sidebar(self) -> None:
        im_sidebar = _load_rgb(FRAME_YELLOW_SIDEBAR)
        mask = build_map_hud_mask(im_sidebar)
        h, w = mask.shape
        self.assertEqual(int(mask[0, w // 2]), 0)  # top bar
        self.assertEqual(int(mask[int(0.25 * h), int(0.10 * w)]), 0)  # top-left notification list
        self.assertEqual(int(mask[h // 2, int(0.02 * w)]), 0)  # left zoom bar
        self.assertEqual(int(mask[int(0.95 * h), int(0.50 * w)]), 0)  # bottom-center HUD pill
        self.assertEqual(int(mask[int(0.92 * h), int(0.92 * w)]), 0)  # bottom-right star
        self.assertEqual(int(mask[h // 2, int(0.85 * w)]), 0)  # yellow quest sidebar masked
        self.assertEqual(int(mask[h // 2, w // 2]), 255)  # center map preserved

    @unittest.skipUnless(
        FRAME_UNDERGROUND_CLEAN.is_file()
        and FRAME_YELLOW_SIDEBAR.is_file()
        and FRAME_LIVE_BANNER.is_file()
        and FRAME_OVERWORLD_CLEAN.is_file(),
        "real map frames missing",
    )
    def test_cross_frame_localization_and_different_region_rejection(self) -> None:
        atlas_img = _load_rgb(FRAME_UNDERGROUND_CLEAN)
        loc = BigMapLocalizer()
        loc.register_atlas_tile(
            atlas_img,
            "UndergroundTest",
            center_game_xy=(1000.0, 2000.0),
            px_per_game_unit=1.0,
            save=False,
        )

        # Same region with yellow sidebar or top-left event banner must match cleanly.
        for frame_path in (FRAME_YELLOW_SIDEBAR, FRAME_LIVE_BANNER):
            res = loc.localize_big_map(_load_rgb(frame_path), map_name="UndergroundTest")
            self.assertTrue(res["ok"], f"expected match for {frame_path.name}: {res}")
            self.assertGreater(res["inliers"], 200)
            self.assertGreater(res["confidence"], 0.8)

        # Completely different region sharing identical static HUD widgets must NOT match.
        diff_res = loc.localize_big_map(_load_rgb(FRAME_OVERWORLD_CLEAN), map_name="UndergroundTest")
        self.assertFalse(diff_res["ok"], f"false cross-region HUD match: {diff_res}")
        diff_vo = loc.estimate_pan_delta(atlas_img, _load_rgb(FRAME_OVERWORLD_CLEAN))
        self.assertFalse(diff_vo["ok"], f"false cross-region VO match: {diff_vo}")


class TestRegionDrawerAndOCR(unittest.TestCase):
    @unittest.skipUnless(FRAME_UNDERGROUND_CLEAN.is_file() and FRAME_YELLOW_SIDEBAR.is_file(), "real frames missing")
    def test_detect_region_drawer_open_distinguishes_clean_sidebar_and_drawer(self) -> None:
        clean_res = detect_region_drawer_open(_load_rgb(FRAME_UNDERGROUND_CLEAN))
        self.assertFalse(clean_res["open"], f"false positive on clean map: {clean_res}")

        sidebar_res = detect_region_drawer_open(_load_rgb(FRAME_YELLOW_SIDEBAR))
        self.assertFalse(sidebar_res["open"], f"false positive on yellow sidebar: {sidebar_res}")

        # Synthesize a dark translucent Genshin region drawer on the right side.
        synth = _load_rgb(FRAME_UNDERGROUND_CLEAN).copy()
        w, h = synth.size
        draw = ImageDraw.Draw(synth)
        draw.rectangle([int(0.73 * w), 0, w, h], fill=(32, 38, 48))
        # Draw 6 bright neutral region list rows across vertical bands.
        for idx in range(6):
            y = int((0.18 + idx * 0.10) * h)
            draw.rectangle([int(0.77 * w), y, int(0.90 * w), y + 18], fill=(235, 232, 225))
        drawer_res = detect_region_drawer_open(synth)
        self.assertTrue(drawer_res["open"], f"missed synthetic drawer: {drawer_res}")
        self.assertGreaterEqual(drawer_res["panel_dark"], 0.55)
        self.assertGreaterEqual(drawer_res["text_ratio"], 0.015)

    def test_region_drawer_ocr_bottom_up_and_interference_exclusion(self) -> None:
        mock_lines = [
            {"text": "每日委托：挪德卡莱", "x": 0.84, "y": 0.18, "bbox": [0.76, 0.16, 0.92, 0.20]},
            {"text": "游逸旅闻：蒙德", "x": 0.84, "y": 0.26, "bbox": [0.76, 0.24, 0.92, 0.28]},
            {"text": "探索度 88% 蒙德", "x": 0.84, "y": 0.34, "bbox": [0.76, 0.32, 0.92, 0.36]},
            {"text": "蒙德", "x": 0.84, "y": 0.42, "bbox": [0.80, 0.40, 0.88, 0.44]},
            {"text": "璃月", "x": 0.84, "y": 0.50, "bbox": [0.80, 0.48, 0.88, 0.52]},
            {"text": "挪 德 卡 莱", "x": 0.85, "y": 0.78, "bbox": [0.79, 0.76, 0.91, 0.80]},
            # Second lower occurrence of 蒙德 to verify bottom-up selection.
            {"text": "蒙德", "x": 0.84, "y": 0.86, "bbox": [0.80, 0.84, 0.88, 0.88]},
            # Interference line even lower than the real target must still be skipped.
            {"text": "每日委托：挪德卡莱", "x": 0.85, "y": 0.90, "bbox": [0.76, 0.88, 0.94, 0.92]},
        ]
        dummy = Image.new("RGB", (100, 100), (0, 0, 0))
        ocr = RegionDrawerOCR(ocr_fn=lambda _img: list(mock_lines))

        # Rejects both top and bottom '每日委托：挪德卡莱' and normalizes WinRT CJK spacing.
        nod = ocr.find_region_click_xy(dummy, "挪德卡莱")
        self.assertTrue(nod["found"])
        self.assertEqual(nod["click_xy"], [0.85, 0.78])
        self.assertEqual(nod["matched_text"], "挪德卡莱")

        # Picks bottom-most valid '蒙德' (y=0.86), ignoring '游逸旅闻：蒙德' and '探索度'.
        mond = ocr.find_region_click_xy(dummy, "Mondstadt", aliases=("蒙德",))
        self.assertTrue(mond["found"])
        self.assertEqual(mond["click_xy"], [0.84, 0.86])
        self.assertEqual(mond["matched_text"], "蒙德")
        # Candidates list is sorted bottom-to-top.
        ys = [c["y"] for c in mond["candidates"]]
        self.assertEqual(ys, sorted(ys, reverse=True))

        # Missing region returns found=False cleanly.
        miss = ocr.find_region_click_xy(dummy, "枫丹")
        self.assertFalse(miss["found"])
        self.assertIsNone(miss["click_xy"])
        self.assertEqual(miss["matched_text"], "")


if __name__ == "__main__":
    unittest.main()
