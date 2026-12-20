"""Synthetic-frame tests: never invoke the real desktop capture API."""

import ctypes
import json
import sys
from contextlib import nullcontext
from ctypes import wintypes
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from uga import observation
from uga.observation import (CaptureError, annotate_for_model, capture_window, crop_zoom,
                             describe_frame, inspect_hud, inspect_spatial)
from uga.windows import WindowRef

_HAS_PILLOW = find_spec("PIL") is not None
if _HAS_PILLOW:
    from PIL import Image


class _FakeWin32:
    """Mimic just the target-window and offscreen DIB calls."""

    def __init__(self):
        self.pid = 42
        self.size = (2, 2)
        self.visible = True
        self.iconic = False
        self.calls = []
        self.print_results = [True]
        self.after_print = lambda: None
        # Top row: red, green; bottom: blue, white. Fourth byte is ignored.
        self.bgrx = bytes([0, 0, 255, 0, 0, 255, 0, 5, 255, 0, 0, 100, 255, 255, 255, 255])
        self.fail_selection = False

    def GetWindowThreadProcessId(self, hwnd, out):
        ctypes.cast(out, ctypes.POINTER(wintypes.DWORD)).contents.value = self.pid
        return 123 if self.pid and hwnd == 10 else 0

    def IsWindowVisible(self, _hwnd):
        return self.visible

    def IsIconic(self, _hwnd):
        return self.iconic

    def GetClientRect(self, _hwnd, out):
        rect = ctypes.cast(out, ctypes.POINTER(wintypes.RECT)).contents
        rect.left, rect.top, rect.right, rect.bottom = 0, 0, *self.size
        return True

    def CreateCompatibleDC(self, reference_dc):
        self.calls.append(("create_dc", reference_dc))
        return 1

    def CreateDIBSection(self, dc, bitmap_info, usage, out, section, offset):
        header = bitmap_info._obj.header
        self.calls.append(("create_bitmap", dc, header.size, header.width, header.height,
                           header.planes, header.bit_count, header.compression, usage, section, offset))
        self.buffer = ctypes.create_string_buffer(header.size_image)
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p)).contents.value = ctypes.addressof(self.buffer)
        return 2

    def SelectObject(self, dc, obj):
        self.calls.append(("select", dc, obj))
        return observation._HGDI_ERROR if self.fail_selection else 3

    def PrintWindow(self, hwnd, dc, flags):
        self.calls.append(("print", hwnd, dc, flags))
        self.calls.append(("buffer_before_render", bytes(self.buffer)))
        ctypes.memmove(self.buffer, self.bgrx, len(self.bgrx))
        self.after_print()
        return self.print_results.pop(0)

    def GdiFlush(self):
        self.calls.append(("flush",))
        return True

    def DeleteDC(self, dc):
        self.calls.append(("delete_dc", dc))
        return True

    def DeleteObject(self, handle):
        self.calls.append(("delete_bitmap", handle))
        return True


@skipUnless(_HAS_PILLOW, "optional Pillow dependency absent")
class CaptureTests(TestCase):
    def setUp(self):
        self.api = _FakeWin32()
        self.enterContext(patch.object(observation, "_Win32", return_value=self.api))
        self.enterContext(patch.object(observation, "physical_pixels", nullcontext))
        self.enterContext(patch.object(observation.sys, "platform", "win32"))
        self.target = WindowRef(42, 10)

    def test_client_only_top_down_rgb_and_detaches_from_bitmap(self):
        image = capture_window(self.target)
        self.assertIsInstance(image, Image.Image)
        self.assertEqual((image.mode, image.size), ("RGB", (2, 2)))
        self.assertEqual(image.tobytes(), bytes((255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255)))
        ctypes.memset(self.api.buffer, 0, 16)
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(self.api.calls[:4], [
            ("create_dc", None), ("create_bitmap", 1, 40, 2, -2, 1, 32, 0, 0, None, 0),
            ("select", 1, 2), ("print", 10, 1, 3),
        ])
        self.assertEqual(self.api.calls[-3:], [("select", 1, 3), ("delete_dc", 1), ("delete_bitmap", 2)])

    def test_retry_stays_client_only_and_clears_buffer(self):
        self.api.print_results = [False, True]
        capture_window(self.target)
        self.assertEqual([row for row in self.api.calls if row[0] == "print"],
                         [("print", 10, 1, 3), ("print", 10, 1, 1)])
        self.assertEqual([row[1] for row in self.api.calls if row[0] == "buffer_before_render"], [bytes(16)] * 2)

    def test_rejects_wrong_target_and_invalid_sizes_before_allocating(self):
        with self.assertRaisesRegex(CaptureError, "requested PID"):
            capture_window(WindowRef(99, 10))
        with self.assertRaisesRegex(CaptureError, "requested PID"):
            capture_window(WindowRef(42, 11))
        for size, error in (((0, 2), "empty"), ((12000, 1), "limit"), ((4096, 2161), "limit")):
            with self.subTest(size=size):
                self.api.size = size
                with self.assertRaisesRegex(CaptureError, error):
                    capture_window(self.target)
        self.assertEqual(self.api.calls, [])

    def test_rejects_hidden_or_minimized_window_before_allocating(self):
        self.api.visible = False
        with self.assertRaisesRegex(CaptureError, "hidden or minimized"):
            capture_window(self.target)
        self.api.visible = True
        self.api.iconic = True
        with self.assertRaisesRegex(CaptureError, "hidden or minimized"):
            capture_window(self.target)
        self.assertEqual(self.api.calls, [])

    def test_failure_or_resize_cleans_up_without_returning_frame(self):
        self.api.print_results = [False, False]
        with self.assertRaisesRegex(CaptureError, "PrintWindow"):
            capture_window(self.target)
        self.assertEqual(self.api.calls[-3:], [("select", 1, 3), ("delete_dc", 1), ("delete_bitmap", 2)])
        self.api.print_results = [True]
        self.api.after_print = lambda: setattr(self.api, "size", (1, 1))
        with self.assertRaisesRegex(CaptureError, "changed size"):
            capture_window(self.target)
        self.assertEqual(self.api.calls[-3:], [("select", 1, 3), ("delete_dc", 1), ("delete_bitmap", 2)])

    def test_pid_change_during_capture_drops_frame(self):
        self.api.after_print = lambda: setattr(self.api, "pid", 100)
        with self.assertRaisesRegex(CaptureError, "requested PID"):
            capture_window(self.target)
        self.assertEqual(self.api.calls[-3:], [("select", 1, 3), ("delete_dc", 1), ("delete_bitmap", 2)])

    def test_selection_error_does_not_try_to_restore_invalid_handle(self):
        self.api.fail_selection = True
        with self.assertRaisesRegex(CaptureError, "SelectObject"):
            capture_window(self.target)
        self.assertEqual(self.api.calls[-3:], [("select", 1, 2), ("delete_dc", 1), ("delete_bitmap", 2)])


@skipUnless(_HAS_PILLOW, "optional Pillow dependency absent")
class SignatureTests(TestCase):
    def test_quality_marks_black_uniform_and_empty_as_unusable(self):
        for color, expected in (((0, 0, 0), "black"), ((4, 5, 3), "black"), ((0, 0, 255), "flat"),
                                ((255, 255, 255), "flat")):
            with self.subTest(color=color):
                result = describe_frame(Image.new("RGB", (64, 64), color))
                self.assertEqual(result["quality"], expected)
        result = describe_frame(Image.new("RGB", (0, 0)))
        self.assertEqual(result["quality"], "empty")
        self.assertIsNone(result["signature"])

    def test_comparable_signature_is_deterministic_and_json_friendly(self):
        scene = Image.new("RGB", (128, 96), "black")
        scene.paste("white", (2, 2, 40, 40))
        first = describe_frame(scene)
        self.assertEqual(first, describe_frame(scene.copy()))
        self.assertEqual(first["quality"], "usable")
        self.assertGreater(first["luma_stddev"], 0)
        self.assertEqual(len(first["signature"]), 64)
        self.assertEqual(first, json.loads(json.dumps(first, allow_nan=False)))
        scene.paste("red", (60, 50, 110, 70))
        self.assertNotEqual(first["signature"], describe_frame(scene)["signature"])


class NoDependencyTests(TestCase):
    def test_missing_pillow_is_reported_only_when_observing(self):
        with patch.dict(sys.modules, {"PIL": None}):
            with self.assertRaisesRegex(CaptureError, "requires Pillow"):
                describe_frame(None)

    def test_non_windows_refused_before_initializing_native_api(self):
        with patch.object(observation.sys, "platform", "linux"), patch.object(observation, "_Win32") as native:
            with self.assertRaisesRegex(CaptureError, "requires Windows"):
                capture_window(WindowRef(42, 10))
            native.assert_not_called()


@skipUnless(_HAS_PILLOW, "optional Pillow dependency absent")
class HudInspectionTests(TestCase):
    @staticmethod
    def _world_frame(*, background=(25, 30, 35), slot_color=(40, 45, 50),
                     bar_color=(145, 225, 55), fill_ratio=0.32, hp_background=None):
        import numpy as np

        width, height = 1280, 720
        yy, xx = np.mgrid[:height, :width]
        # Textured terrain disk centered at the detector's expected minimap point.
        cx, cy = 0.0881 * width, 0.1134 * height
        radius = 0.046 * width
        radial = np.hypot(xx - cx, yy - cy)
        terrain = (np.sin(xx * 0.11) + np.cos(yy * 0.13) + np.sin((xx + yy) * 0.07)) * 18 + 105
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[:] = background
        disk = radial <= radius
        rgb[disk] = np.clip(terrain[disk, None], 0, 255).astype(np.uint8)
        # Cyan player arrow at the minimap center.
        rgb[int(cy) - 4:int(cy) + 5, int(cx) - 2:int(cx) + 3] = (80, 220, 245)
        # Bright scene (e.g. water) directly behind the HP bar.
        if hp_background is not None:
            rgb[int(height * 0.90):int(height * 0.97),
                int(width * 0.40):int(width * 0.60)] = hp_background
        # HP fill with a slot at the bottom center.
        x0, x1 = int(width * 0.424), int(width * 0.576)
        y0, y1 = int(height * 0.933), int(height * 0.939)
        rgb[y0:y1, x0:x1] = slot_color
        rgb[y0:y1, x0:x0 + int((x1 - x0) * fill_ratio)] = bar_color
        return Image.fromarray(rgb, "RGB")

    def test_inspect_hud_recognizes_world_hp_menu_and_interaction_prompt(self):
        small = inspect_hud(Image.new("RGB", (320, 180), "black"))
        self.assertEqual(small["ui_mode"], "unknown")

        world = self._world_frame()
        result = inspect_hud(world)
        self.assertEqual(result["ui_mode"], "world_gameplay")
        self.assertTrue(result["low_hp"])
        self.assertGreaterEqual(result["hp_ratio"], 0.28)
        self.assertLessEqual(result["hp_ratio"], 0.36)

        menu = Image.new("RGB", (1280, 720), (32, 36, 42))
        from PIL import ImageDraw
        menu_draw = ImageDraw.Draw(menu)
        menu_draw.line((1219, 27, 1248, 56), fill="white", width=4)
        menu_draw.line((1248, 27, 1219, 56), fill="white", width=4)
        self.assertEqual(inspect_hud(menu)["ui_mode"], "menu_or_overlay")

        prompt = Image.new("RGB", (1280, 720), (32, 36, 42))
        draw = ImageDraw.Draw(prompt)
        draw.rectangle((750, 340, 767, 357), fill="white")
        draw.line((756, 344, 764, 344), fill=(25, 25, 25), width=2)
        draw.line((756, 344, 756, 353), fill=(25, 25, 25), width=2)
        draw.line((756, 349, 762, 349), fill=(25, 25, 25), width=2)
        draw.rectangle((810, 344, 890, 360), fill=(25, 25, 25))
        draw.rectangle((820, 346, 829, 354), fill="white")
        self.assertTrue(inspect_hud(prompt)["f_prompt_visible"])

    def test_inspect_hud_hp_bar_survives_bright_scene_and_yellow_fill(self):
        # Bright teal scene bleeding through a saturated empty slot must not
        # hide the HP bar (regression: live water frames returned "unknown").
        world = self._world_frame(hp_background=(30, 120, 135), slot_color=(28, 108, 120))
        result = inspect_hud(world)
        self.assertEqual(result["ui_mode"], "world_gameplay")
        self.assertTrue(result["hp_bar_present"])
        self.assertGreaterEqual(result["hp_ratio"], 0.28)
        self.assertLessEqual(result["hp_ratio"], 0.36)

        # High-HP bars render yellow-green; the old mask rejected r > 195.
        world = self._world_frame(background=(30, 38, 44), slot_color=(55, 120, 140),
                                  bar_color=(215, 220, 40), fill_ratio=0.82)
        result = inspect_hud(world)
        self.assertEqual(result["ui_mode"], "world_gameplay")
        self.assertGreaterEqual(result["hp_ratio"], 0.78)
        self.assertFalse(result["low_hp"])

    def test_annotation_preserves_source_and_minimap_pixels(self):
        source = self._world_frame()
        before = source.copy()
        annotated = annotate_for_model(source, label="synthetic")
        self.assertEqual(source.tobytes(), before.tobytes())
        boundary = int(source.width * 0.20)
        self.assertEqual(annotated.crop((0, 0, boundary, source.height)).tobytes(),
                         source.crop((0, 0, boundary, source.height)).tobytes())

    def test_crop_zoom_validates_bounds_and_auto_enhances_dark_caves(self):
        from PIL import ImageDraw, ImageStat

        dark = self._world_frame(background=(16, 20, 26))
        draw = ImageDraw.Draw(dark)
        draw.rectangle((480, 170, 520, 210), fill=(42, 68, 96), outline=(88, 130, 175))
        before = dark.tobytes()

        zoomed, meta = crop_zoom(dark, (0.39, 0.26), scale=3.2, enhance=True, label="distant_star")
        self.assertEqual(dark.tobytes(), before)
        self.assertTrue(meta["enhanced"])
        self.assertEqual(meta["at"], [0.39, 0.26])
        self.assertGreaterEqual(max(zoomed.size), 512)
        self.assertLessEqual(max(zoomed.size), 960)
        raw_crop = dark.crop((300, 90, 700, 315)).convert("L")
        self.assertGreater(ImageStat.Stat(zoomed.convert("L")).mean[0],
                           ImageStat.Stat(raw_crop).mean[0] + 10.0)

        for bad_at in ((-0.1, 0.5), (0.5, 1.2), (0.5,), (True, 0.5)):
            with self.assertRaises(ValueError):
                crop_zoom(dark, bad_at)
        for bad_scale in (1.2, 6.5, False):
            with self.assertRaises(ValueError):
                crop_zoom(dark, (0.5, 0.5), scale=bad_scale)

    def test_marker_with_white_arrow_has_no_aim_point(self):
        from pathlib import Path
        from PIL import ImageOps

        with Image.open(Path(__file__).resolve().parents[1] / 'uga/assets/badges/sample_plain.png') as sample:
            badge = sample.convert('RGB').resize((93, 77))
        frame = self._world_frame(background=(15, 24, 33)).resize((1536, 864))
        frame.paste(badge, (255, 320))
        for scene, side, sign in [(frame, 'front_left', -1), (ImageOps.mirror(frame), 'front_right', 1)]:
            with self.subTest(side=side):
                marker = inspect_spatial(scene)['quest_marker']
                self.assertEqual(marker['screen_bearing'], side)
                self.assertTrue(marker['direction_only'])
                self.assertGreater(marker['arrow_dx_dy'][0] * sign, 0)
                self.assertIsNone(marker['aim_dx_px'])
                self.assertEqual(marker['elevation'], 'unknown')
        frame.paste(badge, (965, 320))
        self.assertIsNone(inspect_spatial(frame)['quest_marker'])

    def test_replay_enlarged_and_backlit_arrows_and_clothing(self):
        from pathlib import Path

        # HUD-only patches from api-209lgf6a frames 152, 85 and 189.
        root = Path(__file__).parent / 'fixtures/quest_navigation'
        for name, x, y, downward in [('arrow_over_blue_water', 381, 503, True),
                                     ('arrow_against_bright_window', 243, 330, False),
                                     ('lookalike_clothing_noise', 723, 551, None)]:
            frame = Image.new('RGB', (1280, 720), (15, 24, 33))
            with Image.open(root / (name + '.png')) as crop:
                frame.paste(crop, (x-48, y-48))
                for width in (1152, 1280, 1920):
                    with self.subTest(name=name, width=width):
                        marker = observation.inspect_quest_marker(frame.resize((width, width*9//16)))
                        if downward is None:
                            self.assertIsNone(marker)
                            continue
                        self.assertTrue(marker['direction_only'])
                        self.assertIsNone(marker['aim_dx_px'])
                        self.assertLess(marker['arrow_dx_dy'][0], -10)
                        self.assertEqual(marker['arrow_dx_dy'][1] > 10, downward)
                        self.assertAlmostEqual(marker['at'][0], x/1280, delta=.005)
                        self.assertAlmostEqual(marker['at'][1], y/720, delta=.005)
                frame.paste(crop, (900, 400))
                self.assertIsNone(observation.inspect_quest_marker(frame), name)

    def test_beam_crossing_below_marker_does_not_hide_arrow(self):
        import numpy as np
        from uga.observation import _marker_arrow

        patch = np.zeros((69, 69, 3), dtype=np.uint8)
        patch[31:37, 8:13] = 235
        patch[53:58, :] = 215
        arrow, label = _marker_arrow(patch, 34, 34)
        self.assertLess(arrow[0], -20)
        self.assertFalse(label)

    def test_hint_uses_arrow_vector_instead_of_badge_position(self):
        from uga.observation import quest_marker_hint
        marker = {'visible': True, 'direction_only': True, 'screen_bearing': 'front_right'}
        for vector, side in [([-23, -10], '左上'), ([1, 25], '下'), ([19, 3], '右')]:
            hint = quest_marker_hint(dict(marker, arrow_dx_dy=vector), camera_only=True)
            self.assertIn('任务箭头偏' + side, hint)
            self.assertIn('不移动', hint)
            self.assertNotIn('靠近', hint)
        marker.update(direction_only=False, distance_m=7, kind='main')
        self.assertIn('任务徽标偏右，约7米', quest_marker_hint(marker))
        self.assertIn('不移动', quest_marker_hint(marker, camera_only=True))
        self.assertIn('忽略旧方向', quest_marker_hint(None))

    def test_metres_under_the_diamond_are_not_an_arrow(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / 'artifacts/qwen4-quest-runs/mcp/stdio-3r2pqoh4'
        if not root.is_dir():
            self.skipTest('local distance replay unavailable')
        for name in ['09-execute_uga_action', '11-execute_uga_action', '12-observe_game']:
            with self.subTest(name=name), Image.open(root / (name + '.jpg')) as image:
                marker = inspect_spatial(image)['quest_marker']
                self.assertFalse(marker['direction_only'])
                self.assertTrue(marker['distance_label'])
                self.assertIsNotNone(marker['aim_dx_px'])
                self.assertNotEqual(marker['elevation'], 'below')

    def test_bridge_marker_without_distance_and_character_only(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / 'artifacts/qwen4-quest-runs/mcp'
        cases = [('8gm8yobc', 13, .313, .219), ('hukm7kif', 13, .333, .206),
                 ('jqicedy3', 13, .194, .424), ('vn_rv2v1', 11, .193, .501),
                 ('08r8g6ie', 11, .211, .576), ('s7sthotg', 7, .202, .383)]
        for run, step, x, y in cases:
            path = root / f'stdio-{run}/{step:02}-observe_game.jpg'
            if not path.is_file():
                self.skipTest('local bridge replay unavailable')
            with Image.open(path) as frame:
                for w in (1152, 1280, 1920, 2560):
                    with self.subTest(run=run, width=w):
                        marker = inspect_spatial(frame.resize((w, w*9//16)))['quest_marker']
                        self.assertTrue(marker['direction_only'])
                        self.assertEqual(marker['screen_bearing'], 'front_left')
                        self.assertAlmostEqual(marker['at'][0], x, delta=.005)
                        self.assertAlmostEqual(marker['at'][1], y, delta=.005)
                cx, cy = round(x*frame.width), round(y*frame.height)
                frame.paste((15, 24, 33), (cx-30, cy-30, cx+30, cy+30))
                self.assertIsNone(inspect_spatial(frame)['quest_marker'], run)

    def test_inspect_spatial_detects_world_diamond_and_ignores_large_crystal(self):
        from pathlib import Path
        from PIL import ImageDraw

        frame = self._world_frame(background=(24, 28, 36))
        draw = ImageDraw.Draw(frame)
        # Large glowing blue crystal / star mirror that must NOT be mistaken for a quest glyph.
        draw.ellipse((460, 280, 560, 380), fill=(65, 150, 240), outline=(210, 235, 255), width=3)
        # Compact blue quest diamond with white diagonal rim, dark moat, and upward elevation arrow.
        mx, my = 500, 140
        draw.polygon([(mx, my - 15), (mx + 15, my), (mx, my + 15), (mx - 15, my)], fill=(18, 22, 28))
        draw.polygon([(mx, my - 9), (mx + 9, my), (mx, my + 9), (mx - 9, my)], fill=(235, 242, 250))
        draw.polygon([(mx, my - 5), (mx + 5, my), (mx, my + 5), (mx - 5, my)], fill=(70, 145, 235))
        draw.polygon([(mx, my - 19), (mx + 3, my - 14), (mx - 3, my - 14)], fill=(238, 244, 250))
        # Warm quest-area ring inside the minimap.
        draw.ellipse((74, 46, 152, 120), outline=(215, 175, 70), width=8)

        spatial = inspect_spatial(frame)
        self.assertTrue(spatial["in_quest_area"])
        marker = spatial["quest_marker"]
        self.assertIsNotNone(marker)
        self.assertEqual(marker["kind"], "world")
        self.assertAlmostEqual(marker["at"][0], 500 / 1280, delta=0.015)
        self.assertAlmostEqual(marker["at"][1], 140 / 720, delta=0.015)
        self.assertEqual(marker["screen_bearing"], "center")
        self.assertEqual(marker["elevation"], "above")

        root = Path(__file__).resolve().parents[1]
        saved = (root / "artifacts" / "director-20261209" / "dev-unrestricted"
                 / "gameplay-cjfayfis" / "frame-001.jpg")
        if saved.is_file():
            with Image.open(saved) as real_frame:
                real_spatial = inspect_spatial(real_frame)
            self.assertIsNotNone(real_spatial["quest_marker"])
            self.assertEqual(real_spatial["quest_marker"]["kind"], "world")
            self.assertTrue(real_spatial["in_quest_area"])
