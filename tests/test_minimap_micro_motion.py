"""Offline tests for conservative micro-motion confirmation under foreground parallax."""

from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless

_HAS_IMAGE_DEPS = find_spec("PIL") is not None and find_spec("numpy") is not None
if _HAS_IMAGE_DEPS:
    import numpy as np
    from PIL import Image, ImageDraw

from uga.session import _compare, minimap_displacement

ROOT = Path(__file__).resolve().parents[1]
DELEGATIONS = ROOT / "artifacts/qwen4-quest-runs/mcp/session-edus9w80/lumine2-delegations"
UVY = DELEGATIONS / "movement-uvy0364d"
XRB = DELEGATIONS / "movement-xrbesxt_"
PG5 = DELEGATIONS / "movement-5pg88mzi"
CAM_ONLY = DELEGATIONS / "movement-j5k9gye3"


@skipUnless(_HAS_IMAGE_DEPS, "optional Pillow/numpy dependencies absent")
class MinimapMicroMotionTests(TestCase):
    @staticmethod
    def _world_frame(
        *,
        shift=(0, 0),
        turned=False,
        include_arrow=True,
        include_minimap=True,
        flat_minimap=False,
        background=(28, 34, 42),
        side_pillars=None,
        fov_cone_sector=None,
        single_quadrant_shift=None,
    ):
        width, height = 1280, 720
        cx, cy = round(0.0881 * width), round(0.1134 * height)
        radius = round(0.046 * width)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        rgb[:] = background

        if side_pillars is not None:
            # Large foreground doorway/pillar parallax in the side strips checked by camera_whip.
            left_x0, left_x1, right_x0, right_x1, pillar_color = side_pillars
            rgb[80:660, left_x0:left_x1] = pillar_color
            rgb[80:660, right_x0:right_x1] = pillar_color

        if include_minimap:
            rng = np.random.default_rng(472)
            if flat_minimap:
                terrain = np.full((256, 256), 110, dtype=np.uint8)
            else:
                base = Image.fromarray(rng.integers(35, 210, (64, 64), dtype=np.uint8))
                terrain = np.asarray(base.resize((256, 256), Image.Resampling.BICUBIC))
            yy, xx = np.mgrid[:height, :width]
            disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
            dx, dy = shift
            values = terrain[yy[disk] - cy + 128 - dy, xx[disk] - cx + 128 - dx]
            rgb[disk] = values[:, None]

            if single_quadrant_shift is not None:
                qdx, qdy = single_quadrant_shift
                qmask = disk & (xx >= cx) & (yy < cy)
                qvals = terrain[yy[qmask] - cy + 128 - qdy, xx[qmask] - cx + 128 - qdx]
                rgb[qmask] = qvals[:, None]

            if fov_cone_sector is not None:
                # Simulate a bright translucent camera FOV cone sweeping over part of the minimap ring.
                ang = np.degrees(np.arctan2(yy - cy, xx - cx))
                a0, a1 = fov_cone_sector
                cone = disk & (((xx - cx) ** 2 + (yy - cy) ** 2) >= (radius * 0.25) ** 2) & (ang >= a0) & (ang <= a1)
                rgb[cone] = np.clip(rgb[cone].astype(np.int16) + 75, 0, 255).astype(np.uint8)

        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        if include_minimap and include_arrow:
            arrow = (
                [(cx + 8, cy), (cx - 5, cy - 5), (cx - 2, cy), (cx - 5, cy + 5)]
                if turned
                else [(cx, cy - 8), (cx - 5, cy + 5), (cx, cy + 2), (cx + 5, cy + 5)]
            )
            draw.polygon(arrow, fill=(80, 220, 245))
        x0, x1 = int(width * 0.424), int(width * 0.576)
        y0, y1 = int(height * 0.933), int(height * 0.939)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(40, 45, 50))
        draw.rectangle((x0, y0, x0 + int((x1 - x0) * 0.32) - 1, y1 - 1), fill=(145, 225, 55))
        return image

    def test_true_short_translation_with_doorway_parallax_is_confirmed(self):
        before = self._world_frame(side_pillars=(260, 390, 960, 1090, (70, 80, 95)))
        for shift in ((1, 0), (0, -1)):
            with self.subTest(shift=shift):
                after = self._world_frame(
                    shift=shift,
                    side_pillars=(180, 430, 910, 1160, (175, 185, 195)),
                )
                delta = _compare(before, after)
                self.assertFalse(delta["player_translated"])
                self.assertTrue(delta["camera_whip"])
                self.assertEqual(delta["minimap_match_shift_px"], [float(shift[0]), float(shift[1])])

                # Single frame or mismatched previous frame must stay conservative.
                self.assertIsNone(minimap_displacement(before, after))
                self.assertIsNone(minimap_displacement(before, after, previous=before))
                opposite = self._world_frame(
                    shift=(-shift[0], -shift[1]),
                    side_pillars=(180, 430, 910, 1160, (175, 185, 195)),
                )
                self.assertIsNone(minimap_displacement(before, after, previous=opposite))

                evidence = minimap_displacement(before, after, previous=after.copy())
                self.assertIsNotNone(evidence)
                self.assertEqual(evidence["mode"], "confirmed_micro_shift")
                self.assertEqual(evidence["shift_px"], [float(shift[0]), float(shift[1])])
                self.assertGreaterEqual(evidence["min_ncc"], 0.9)

    def test_stationary_with_large_scene_parallax_is_rejected(self):
        before = self._world_frame(side_pillars=(260, 390, 960, 1090, (70, 80, 95)))
        after = self._world_frame(shift=(0, 0), side_pillars=(180, 430, 910, 1160, (190, 195, 205)))
        self.assertTrue(_compare(before, after)["camera_whip"])
        self.assertIsNone(minimap_displacement(before, after, previous=after.copy()))

    def test_localized_single_quadrant_minimap_motion_is_rejected(self):
        before = self._world_frame(side_pillars=(260, 390, 960, 1090, (70, 80, 95)))
        after = self._world_frame(
            shift=(0, 0),
            single_quadrant_shift=(2, 0),
            side_pillars=(180, 430, 910, 1160, (190, 195, 205)),
        )
        self.assertTrue(_compare(before, after)["camera_whip"])
        self.assertIsNone(minimap_displacement(before, after, previous=after.copy()))

    def test_camera_rotation_and_fov_cone_sweep_are_rejected(self):
        before = self._world_frame(fov_cone_sector=(-120, -60))
        turned_only = self._world_frame(turned=True, background=(200, 205, 210), fov_cone_sector=(-30, 30))
        self.assertIsNone(minimap_displacement(before, turned_only, previous=turned_only.copy()))

        turned_with_shift = self._world_frame(
            turned=True, shift=(1, -1), background=(200, 205, 210), fov_cone_sector=(-120, -60)
        )
        self.assertTrue(_compare(before, turned_with_shift)["camera_whip"])
        self.assertIsNone(minimap_displacement(before, turned_with_shift, previous=turned_with_shift.copy()))

        cone_swept_with_shift = self._world_frame(
            shift=(1, 0), background=(200, 205, 210), fov_cone_sector=(30, 120)
        )
        self.assertTrue(_compare(before, cone_swept_with_shift)["camera_whip"])
        self.assertIsNone(minimap_displacement(before, cone_swept_with_shift, previous=cone_swept_with_shift.copy()))

    def test_invalid_flat_or_arrowless_minimaps_stay_rejected(self):
        for kwargs in (
            {"include_minimap": False},
            {"flat_minimap": True},
            {"include_arrow": False},
        ):
            with self.subTest(kwargs=kwargs):
                before = self._world_frame(**kwargs)
                after = self._world_frame(shift=(1, 0), background=(200, 205, 210), **kwargs)
                self.assertIsNone(minimap_displacement(before, after, previous=after.copy()))


@skipUnless(
    _HAS_IMAGE_DEPS and UVY.is_dir() and XRB.is_dir() and PG5.is_dir() and CAM_ONLY.is_dir(),
    "recorded delegation artifacts absent",
)
class RecordedMicroMotionEvidenceTests(TestCase):
    def test_recorded_door_threshold_and_stair_captures(self):
        # Door-threshold crossing (previously false negative due to pillar parallax camera_whip).
        uvy0 = Image.open(UVY / "frame-001.jpg").convert("RGB")
        uvy3 = Image.open(UVY / "action-003.jpg").convert("RGB")
        uvyf = Image.open(UVY / "final.jpg").convert("RGB")
        uvy_evidence = minimap_displacement(uvy0, uvyf, previous=uvy3)
        self.assertIsNotNone(uvy_evidence)
        self.assertEqual(uvy_evidence["mode"], "confirmed_micro_shift")
        self.assertEqual(uvy_evidence["shift_px"], [1.0, 0.0])
        self.assertGreaterEqual(uvy_evidence["min_ncc"], 0.95)

        # 7-batch stair climb: confirmed early at batch 4 and settled at final.
        xrb0 = Image.open(XRB / "frame-001.jpg").convert("RGB")
        xrb3 = Image.open(XRB / "action-003.jpg").convert("RGB")
        xrb4 = Image.open(XRB / "action-004.jpg").convert("RGB")
        xrbf = Image.open(XRB / "final.jpg").convert("RGB")
        xrb7 = Image.open(XRB / "action-007.jpg").convert("RGB")
        xrb_early = minimap_displacement(xrb0, xrb4, previous=xrb3)
        self.assertIsNotNone(xrb_early)
        self.assertEqual(xrb_early["mode"], "confirmed_micro_shift")
        self.assertEqual(xrb_early["shift_px"], [1.0, 0.0])
        xrb_final = minimap_displacement(xrb0, xrbf, previous=xrb7)
        self.assertIsNotNone(xrb_final)
        self.assertEqual(xrb_final["mode"], "settled_minimap_match")

        # Positive control: already recognized 2px settled match remains recognized.
        pg0 = Image.open(PG5 / "frame-001.jpg").convert("RGB")
        pg3 = Image.open(PG5 / "action-003.jpg").convert("RGB")
        pgf = Image.open(PG5 / "final.jpg").convert("RGB")
        pg_evidence = minimap_displacement(pg0, pgf, previous=pg3)
        self.assertIsNotNone(pg_evidence)
        self.assertEqual(pg_evidence["mode"], "settled_minimap_match")

        # Negative control: camera-only delegation stays None.
        cam0 = Image.open(CAM_ONLY / "frame-001.jpg").convert("RGB")
        cam2 = Image.open(CAM_ONLY / "action-002.jpg").convert("RGB")
        cam3 = Image.open(CAM_ONLY / "action-003.jpg").convert("RGB")
        self.assertIsNone(minimap_displacement(cam0, cam3, previous=cam2))
