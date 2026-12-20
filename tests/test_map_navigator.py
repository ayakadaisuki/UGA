"""Offline behavior tests: real PIL frames, fake game input, no live window/OCR."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from uga.map_navigator import (
    CoordinateTeleportNavigator,
    MAX_VISUAL_PAN_STEPS,
    REGION_SWITCH_BTN_XY,
    SURFACE_LAYER_BTN_XY,
    _Run,
)
from uga.teleport_tool import CLOSE_SIDEBAR_XY, TRANSFER_BTN_XY, ZOOM_IN_XY, ZOOM_OUT_XY


@dataclass
class Target:
    mode: str = "coordinate"
    target_name: str = "liyue_fixture"
    x: float | None = 1000.0
    y: float | None = 200.0
    region: str | None = "璃月"
    map_name: str = "Teyvat"
    kind: str = "waypoint"
    layer: str | None = None
    target_zoom: float | None = 3.5
    profile: dict = field(default_factory=dict)
    point: object | None = None
    region_entry: object | None = field(default_factory=lambda: SimpleNamespace(name="璃月", aliases=("Liyue", "璃月地区")))


class FakeRegistry:
    def __init__(self, target):
        self.target = target
        self.calls = []

    def resolve_target(self, **kwargs):
        self.calls.append(kwargs)
        return self.target


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now


class FakeGame:
    """The actuator mutates this game; captures freeze independent frame snapshots."""
    region_row_xy = (0.87, 0.81)  # bottom region label, below a same-name city token
    snapped_xy = (0.694, 0.494)
    popup_xy = (0.73, 0.69)

    def __init__(self):
        self.map_open = False
        self.sidebar = True
        self.drawer = False
        self.layer = "underground"
        self.zoom = 2.2
        self.center = [100.0, 200.0]
        self.pan_count = 0
        self.stalled = False
        self.can_open = True
        self.esc_closes_drawer = True
        self.center_closes_drawer = True
        self.popup_required = True
        self.popup_rows_kind = "waypoint"
        self.popup_open = False
        self.button_visible = False
        self.fallback_required = False
        self.teleport_started = False
        self.arrival_captures = 0
        self.world_after_captures = 3
        self.never_arrive = False
        self.quest_xy = (0.52, 0.5)
        self.visual_only = False
        self.visible_after_pan = 0
        self.custom_hits = None
        self.no_coordinate_icon = False
        self.captures = 0
        self.actions_while_drawer_open = []

    @staticmethod
    def same(a, b):
        return abs(a[0] - b[0]) < 1e-8 and abs(a[1] - b[1]) < 1e-8

    def execute(self, action):
        kind = action["kind"]
        if kind == "key_tap":
            if action["key"] == "m" and self.can_open:
                self.map_open = True
            elif action["key"] == "esc" and self.esc_closes_drawer:
                self.drawer = False
            elif action["key"] == "f" and self.button_visible:
                self.begin_transfer()
            return
        if kind == "drag_client":
            if self.drawer:
                self.actions_while_drawer_open.append(action)
            self.pan_count += 1
            if not self.stalled:
                self.center[0] += 360.0
            return
        xy = (action["x"], action["y"])
        if self.same(xy, CLOSE_SIDEBAR_XY):
            self.sidebar = False
        elif self.same(xy, REGION_SWITCH_BTN_XY):
            self.drawer = True
        elif self.same(xy, self.region_row_xy):
            self.drawer = False
        elif self.same(xy, (0.5, 0.5)) and self.drawer:
            if self.center_closes_drawer:
                self.drawer = False
        elif self.same(xy, SURFACE_LAYER_BTN_XY):
            self.layer = "surface"
        elif self.same(xy, ZOOM_IN_XY):
            self.zoom += 0.65
        elif self.same(xy, ZOOM_OUT_XY):
            self.zoom -= 0.65
        elif self.same(xy, TRANSFER_BTN_XY):
            if self.button_visible and not self.fallback_required:
                self.begin_transfer()
        elif self.same(xy, self.popup_xy) and self.popup_open:
            self.popup_open = False
            self.button_visible = True
        elif 0.1 <= xy[0] <= 0.8 and 0.1 <= xy[1] <= 0.85:
            if self.drawer:
                self.actions_while_drawer_open.append(action)
            self.popup_open = self.popup_required
            self.button_visible = not self.popup_required

    def begin_transfer(self):
        self.teleport_started = True
        self.map_open = False
        self.button_visible = False

    def hits(self):
        if self.custom_hits is not None:
            return list(self.custom_hits(self) if callable(self.custom_hits) else self.custom_hits)
        if self.visual_only:
            hits = [{"x": 0.85, "y": 0.80, "kind": "waypoint", "score": 1.0}]
            if self.pan_count >= self.visible_after_pan:
                hits.append({"x": 0.55, "y": 0.5, "kind": "waypoint", "score": 0.8})
            return hits
        hits = [{"x": 0.83, "y": 0.72, "kind": "waypoint", "score": 1.0}]
        if not self.no_coordinate_icon:
            hits.append({"x": self.snapped_xy[0], "y": self.snapped_xy[1], "kind": "waypoint", "score": 0.9})
        if self.layer == "surface":
            hits.append({"x": 0.681, "y": 0.501, "kind": "statue", "score": 1.0})
        return hits

    def capture(self):
        self.captures += 1
        if self.teleport_started:
            self.arrival_captures += 1
        world = (self.teleport_started and not self.never_arrive
                 and self.arrival_captures >= self.world_after_captures)
        # Synthetic rendered frames support normal PIL consumers and preserve
        # their capture-time state even after subsequent actuator actions.
        frame = Image.new("RGB", (960, 540), "#28403e" if self.map_open else "#242631")
        draw = ImageDraw.Draw(frame)
        for hit in self.hits():
            x, y = int(hit["x"] * 960), int(hit["y"] * 540)
            draw.ellipse((x - 5, y - 8, x + 5, y + 8), fill="white")
        frame.info["state"] = {
            "map_open": self.map_open, "sidebar": self.sidebar, "drawer": self.drawer,
            "center": list(self.center), "zoom": self.zoom, "hits": self.hits(),
            "quest": self.quest_xy, "popup_open": self.popup_open,
            "popup_rows_kind": self.popup_rows_kind, "button_visible": self.button_visible,
            "world": world,
        }
        return frame


class FakeActuator:
    def __init__(self, game, clock):
        self.game, self.clock = game, clock
        self.actions, self.waits = [], []

    def execute(self, action):
        self.actions.append(dict(action))
        self.game.execute(action)
        return {"ok": True}

    def _sleep_guarded(self, seconds):
        self.waits.append(seconds)
        self.clock.now += seconds


class FakeCoordSpace:
    def __init__(self):
        self.projections, self.plans = [], []

    def game_point_to_screen_xy(self, target_xy, center_xy, zoom_level, viewport_wh=(1920, 1080), map_name="Teyvat"):
        self.projections.append((target_xy, tuple(center_xy), zoom_level, viewport_wh, map_name))
        return 0.5 + (target_xy[0] - center_xy[0]) / 1000, 0.5 + (target_xy[1] - center_xy[1]) / 1000

    def is_inside_safe_click_box(self, sx, sy, box=(0.18, 0.16, 0.74, 0.84)):
        return box[0] <= sx <= box[2] and box[1] <= sy <= box[3]

    def game_delta_to_screen_drag(self, target_xy, center_xy, zoom_level, viewport_wh=(1920, 1080), max_drag_frac=0.36, map_name="Teyvat"):
        self.plans.append((target_xy, tuple(center_xy), zoom_level, viewport_wh, map_name))
        current_x = 0.5 + (target_xy[0] - center_xy[0]) / 1000
        return {"start_xy": [0.68, 0.5], "end_xy": [0.32, 0.5],
                "predicted_screen_xy": [current_x - 0.36, 0.5], "needs_more_drags": current_x > 0.74}


class FakeLocalizer:
    def __init__(self, atlas=True):
        self.atlas = atlas
        self.map_names, self.localizations, self.odometry = [], [], []
        self.localization_ok = True

    def has_atlas(self, map_name):
        self.map_names.append(map_name)
        return self.atlas

    def localize_big_map(self, image, map_name="Teyvat"):
        center = image.info["state"]["center"]
        self.localizations.append((tuple(center), map_name))
        return {"ok": self.localization_ok, "center_game_xy": center if self.localization_ok else None,
                "estimated_scale": 1.0, "inliers": 40, "confidence": 0.95, "reason": "synthetic_atlas"}

    def estimate_pan_delta(self, before_img, after_img):
        self.odometry.append((before_img, after_img))
        before, after = before_img.info["state"]["center"], after_img.info["state"]["center"]
        return {"ok": True, "dx_norm": (before[0] - after[0]) / 1000,
                "dy_norm": (before[1] - after[1]) / 1000, "scale_ratio": 1.0, "inliers": 32}


class FakeRegionOCR:
    def __init__(self, found=True):
        self.found, self.calls = found, []
        self.error = None

    def find_region_click_xy(self, image, target_region, aliases=()):
        self.calls.append((image.info["state"]["drawer"], target_region, aliases))
        if self.error:
            raise self.error
        return {"found": self.found, "click_xy": list(FakeGame.region_row_xy) if self.found else None,
                "matched_text": "璃月", "candidates": [
                    {"text": "璃月港", "click_xy": [0.87, 0.50]},
                    {"text": "璃月", "click_xy": list(FakeGame.region_row_xy)},
                ]}


class NavigatorTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        patcher = patch("uga.map_navigator.time.monotonic", side_effect=self.clock.monotonic)
        patcher.start()
        self.addCleanup(patcher.stop)

    def build(self, target=None, *, atlas=True):
        game = FakeGame()
        registry = FakeRegistry(target or Target())
        localizer, space, ocr = FakeLocalizer(atlas), FakeCoordSpace(), FakeRegionOCR()
        zoom_reader = Mock(side_effect=lambda im: {"ok": True, "slider_pos": 0.5,
                                                   "zoom_level": im.info["state"]["zoom"], "diamond_y": 0.5})
        zoom_clicks = Mock(return_value=2)

        def popup(im):
            state = im.info["state"]
            return ([{"x": 0.68, "y": 0.69, "kind": state["popup_rows_kind"], "score": 0.95,
                      "popup_dark_bg": 0.8, "popup_white_txt": 0.2}]
                    if state["popup_open"] else [])

        detectors = {
            "is_map_open": lambda im: {"open": im.info["state"]["map_open"], "has_sidebar": im.info["state"]["sidebar"]},
            "detect_waypoints": lambda im: im.info["state"]["hits"],
            "detect_quest_circle": lambda im: im.info["state"]["quest"],
            "detect_popup_waypoint_rows": popup,
            "detect_transfer_button": lambda im: {"visible": im.info["state"]["button_visible"]},
            "read_zoom_slider": zoom_reader,
            "zoom_clicks_needed": zoom_clicks,
            "detect_region_drawer_open": lambda im: {"open": im.info["state"]["drawer"], "panel_dark": 0.8, "text_ratio": 0.2},
            "inspect_hud": lambda im: {"minimap_present": im.info["state"]["world"], "hp_bar_present": im.info["state"]["world"]},
        }
        nav = CoordinateTeleportNavigator(registry=registry, localizer=localizer, region_ocr=ocr,
                                           coord_space=space, detector_overrides=detectors)
        actuator = FakeActuator(game, self.clock)
        return SimpleNamespace(nav=nav, game=game, actuator=actuator, registry=registry,
                               localizer=localizer, space=space, ocr=ocr, zoom_reader=zoom_reader,
                               zoom_clicks=zoom_clicks)

    def run_nav(self, fixture, **kwargs):
        return fixture.nav.execute(fixture.actuator, fixture.game.capture, **kwargs)

    def test_registry_profile_and_point_id_follow_fresh_badges_then_select_right_anchor(self):
        from uga.map_coords import WaypointRegistry

        for name in ('ruins_upper_bridge', 'nodkrai_ruins_upper_bridge', 'new_kijie_city'):
            with self.subTest(name=name):
                f = self.build(atlas=False)
                f.nav.registry = WaypointRegistry.load(WaypointRegistry.DEFAULT_WAYPOINTS_PATH)
                f.game.sidebar = False
                f.game.popup_required = False
                f.game.custom_hits = [{'x': .496, 'y': .5}, {'x': .55, 'y': .5}]
                f.game.quest_xy = None
                steps = [(0.46, .48), (.91, .15), (.71, .23)]
                clicks = []
                def capture():
                    im = f.game.capture()
                    im.info['step'] = len(clicks)
                    return im

                def act(action):
                    if action['kind'] == 'click_client':
                        clicks.append((action['x'], action['y']))
                        if len(clicks) <= len(steps):
                            if len(clicks) == len(steps):
                                f.game.quest_xy = (.5, .5)
                            return
                    f.game.execute(action)

                f.actuator.execute = act
                f.nav.detectors.update(detect_quest_badges=lambda im: [],
                    detect_map_player_arrow=lambda im: steps[0],
                    detect_offscreen_quest_badge=lambda im: None,
                    detect_quest_layer_badge=lambda im: steps[im.info['step']] if im.info['step'] in (1, 2) else None,
                    quest_direction=lambda im: {'world_frame': im.info['state']['world']})
                result = f.nav.execute(f.actuator, capture, target_name=name)
                self.assertTrue(result['ok'], result)
                self.assertEqual(clicks[:3], steps)
                self.assertEqual(result['clicked_xy'], [.496 if name == 'new_kijie_city' else .55, .5])
                self.assertEqual(result['landing_direction'], {'world_frame': True})
                self.assertFalse(result['destination_verified'])
                self.assertEqual(f.ocr.calls, [])

    def test_quest_detail_dismisses_once_rescans_then_picks_anchor(self):
        from uga.map_coords import WaypointRegistry

        f = self.build(atlas=False)
        f.nav.registry = WaypointRegistry.load()
        f.game.sidebar = False
        f.game.popup_required = False
        f.game.quest_xy = (.467, .506)
        f.game.custom_hits = [{"x": .562, "y": .495}, {"x": .496, "y": .495}]
        f.zoom_clicks.return_value = 0
        badge = (.468, .507)
        f.nav.detectors.update(detect_quest_layer_badge=lambda im: badge,
            detect_quest_badges=lambda im: [], quest_direction=lambda im: {"area": False})
        def act(action):
            f.actuator.actions.append(action)
            if (action.get('x'), action.get('y')) == badge:
                f.game.sidebar = True
            else:
                f.game.execute(action)
        f.actuator.execute = act
        result = self.run_nav(f, target_name="nodkrai_ruins_upper_bridge")
        self.assertTrue(result["ok"], result)
        f.zoom_clicks.assert_called_once_with(2.2, 4.0)
        self.assertEqual(result["clicked_xy"], [.496, .495])
        self.assertEqual(len(self.clicks(f, badge)), 1)
        self.assertEqual(len(self.clicks(f, CLOSE_SIDEBAR_XY)), 1)
        self.assertFalse(self.clicks(f, REGION_SWITCH_BTN_XY))
        rescan = next(r for r in result["trace"] if r["stage"] == "quest_detail_rescan")
        self.assertEqual(rescan["quest_xy"], f.game.quest_xy)

    def test_persistent_quest_detail_is_not_a_region_control(self):
        f = self.build(atlas=False)
        f.game.map_open = True
        f.game.quest_xy = None
        run = _Run(f.actuator, f.game.capture, frame=f.game.capture())
        self.assertFalse(f.nav._try_switch_to_quest_region_drawer(run))
        self.assertFalse(f.nav._switch_region_and_layer(run, f.registry.target, {}))
        self.assertFalse(f.actuator.actions)
        self.assertTrue(all(not row.get('open') or row['has_sidebar'] for row in run.trace))

    def test_named_guide_overlap_does_not_select_farther_east_hall(self):
        from uga.map_coords import WaypointRegistry

        f = self.build(atlas=False)
        f.game.quest_xy = (.47, .505)
        f.game.custom_hits = [{"x": .547, "y": .496}]
        f.nav.detectors['detect_map_player_arrow'] = lambda im: (.5, .5)
        profile = WaypointRegistry.load().profiles['ruins_upper_bridge']
        run = _Run(f.actuator, f.game.capture, frame=f.game.capture(), quest_map_ready=True)
        result = f.nav._visual_pan(run, 'ruins_upper_bridge', 'waypoint', profile, 0)
        self.assertFalse(result.ok)
        self.assertFalse(f.actuator.actions)

    def test_saved_map_before_and_after_tracking_loss(self):
        from uga.map_coords import WaypointRegistry

        folder = Path(__file__).resolve().parents[1] / 'artifacts/lumine2-live/api-uqjx93mr'
        if not folder.is_dir():
            self.skipTest('local map replay unavailable')
        nav = CoordinateTeleportNavigator()
        profile = WaypointRegistry.load().profiles['ruins_upper_bridge']
        def load(tag):
            with Image.open(folder / f'1-tp-{tag}.jpg') as im:
                return im.convert('RGB')
        before = load('01-map-opened')
        side = load('pre_region_quest_layer_badge-jump-1')
        self.assertTrue(nav.detectors['is_map_open'](side)['has_sidebar'])
        self.assertFalse(nav.detectors['detect_transfer_button'](side)['visible'])
        states = iter([side, side, before])
        f = self.build()
        run = _Run(f.actuator, lambda: next(states), frame=before)
        self.assertTrue(nav._track_map_badge(run, 'replay'))
        self.assertEqual(len(f.actuator.actions), 2)
        self.assertTrue(self.clicks(f, CLOSE_SIDEBAR_XY))
        pool, circle = nav._rank_visual_candidates(run.frame, 'ruins_upper_bridge', 'waypoint', profile)
        self.assertAlmostEqual(circle[0], .467, delta=.006)
        self.assertEqual([hit['source'] for hit in pool], ['waypoint_rim_by_arrow'])
        self.assertAlmostEqual(pool[0]['x'], .49, delta=.005)
        zoomed = load('03-zoom-normalized')
        self.assertAlmostEqual(nav.detectors['detect_quest_circle'](zoomed)[0], .475, delta=.004)
        self.assertIsNone(nav.detectors['detect_quest_circle'](load('04-quest-region-drawer')))

    def test_arrow_covers_middle_of_waypoint_after_turn(self):
        from uga.map_coords import WaypointRegistry

        folder = Path(__file__).resolve().parents[1] / 'artifacts/lumine2-live/api-sb8if21b'
        if not folder.is_dir():
            self.skipTest('second live arrow heading unavailable')
        nav = CoordinateTeleportNavigator()
        target = WaypointRegistry.load().resolve_target('nodkrai_ruins_upper_bridge')
        for tag in ('2-tp-03-zoom-normalized', '4-tp-pre_region_quest_layer_badge-sidebar-closed',
                    '6-tp-pre_region_quest_layer_badge-sidebar-closed'):
            with self.subTest(tag=tag), Image.open(folder / (tag + '.jpg')) as im:
                pool, _ = nav._rank_visual_candidates(im, target.target_name, target.kind, target.profile)
                self.assertEqual([hit['source'] for hit in pool], ['waypoint_rim_by_arrow'])
                self.assertAlmostEqual(pool[0]['x'], .49, delta=.006)

    def test_same_badge_tracks_changed_map_then_reports_repeated_frame(self):
        f = self.build()
        f.game.map_open = True
        f.nav.detectors.update(detect_quest_badges=lambda im: [], detect_quest_layer_badge=lambda im: (.85, .1),
                               detect_map_player_arrow=Mock(side_effect=AssertionError))
        run = _Run(f.actuator, lambda: Image.new('RGB', (120, 90), 'white'))
        run.frame = Image.new('RGB', (120, 90), 'black')
        for im in (run.frame,):
            im.info['state'] = f.game.capture().info['state']
        f.nav.detectors.update(is_map_open=lambda im: {'open': True}, detect_quest_circle=lambda im: None,
                               detect_transfer_button=lambda im: {})
        self.assertTrue(f.nav._track_map_badge(run, 'scan'))
        self.assertEqual(len(f.actuator.actions), 2)
        self.assertEqual(run.trace[-1]['stage'], 'quest_map_repeated')

    def test_missing_badge_recenters_player_then_reads_fresh_badge(self):
        f = self.build()
        f.game.map_open = True
        run = _Run(f.actuator, f.game.capture)
        run.frame = f.game.capture()
        player = (.49, .51)
        f.nav.detectors.update(detect_quest_badges=lambda im: [], detect_quest_layer_badge=lambda im: None,
            detect_quest_circle=lambda im: None, detect_offscreen_quest_badge=lambda im: None,
            detect_map_player_arrow=lambda im: player,
            is_map_open=lambda im: {'open': True},
            detect_transfer_button=lambda im: {})
        badge = (.73, .19)
        scans = iter([None, badge, badge])
        f.nav._quest_layer_badge_xy = lambda r: next(scans)
        self.assertTrue(f.nav._track_map_badge(run, 'scan'))
        self.assertEqual([tuple(action[k] for k in ('x', 'y')) for action in f.actuator.actions],
                         [player, badge])
        self.assertEqual(run.trace[0]['stage'], 'quest_badge_missing')
        self.assertEqual(run.trace[1]['stage'], 'quest_player_recenter')

    def test_plain_and_low_score_badges_are_not_clicked_as_layer_jumps(self):
        for hit in (
            {"x": 0.48, "y": 0.5, "variant": "plain", "score": 0.99},
            {"x": 0.48, "y": 0.5, "variant": "layers", "score": 0.649},
        ):
            with self.subTest(hit=hit):
                f = self.build(Target(mode="visual", target_name="nearest_quest", x=None, y=None,
                                      region=None, profile={"strategy": "nearest_to_quest_circle"}))
                f.game.map_open = True
                f.game.visual_only = True
                f.game.quest_xy = None
                f.nav.detectors["detect_quest_circle"] = lambda _im: None
                f.nav.detectors["detect_quest_badges"] = lambda _im, h=hit: [h]
                f.nav.detectors["detect_quest_layer_badge"] = lambda _im: None
                f.nav.detectors["detect_offscreen_quest_badge"] = lambda _im: None
                run = _Run(f.actuator, f.game.capture)
                run.frame = f.game.capture()
                f.nav._visual_pan(run, "nearest_quest", "waypoint", f.registry.target.profile, 1)
                self.assertNotIn(hit["x"], [a.get("x") for a in f.actuator.actions
                                             if a["kind"] == "click_client"])
                self.assertNotIn("quest_layer_badge_jump", [t.get("stage") for t in run.trace])

    def test_mid_score_layers_arrow_badge_jumps_to_the_tracked_quest_layer(self):
        f = self.build(Target(mode="visual", target_name="nearest_quest", x=None, y=None,
                              region=None, profile={"strategy": "nearest_to_quest_circle"}))
        f.game.map_open = True
        f.game.quest_xy = None
        badge = {"x": 0.30, "y": 0.1111, "variant": "layers_arrow",
                 "score": 0.534, "arrow_above": True}
        f.nav.detectors["detect_quest_circle"] = lambda _im: None
        f.nav.detectors["detect_quest_badges"] = lambda _im: [badge]
        f.nav.detectors["detect_quest_layer_badge"] = lambda _im: None
        f.nav.detectors["detect_offscreen_quest_badge"] = lambda _im: None
        f.nav._rank_visual_candidates = Mock(return_value=([{"x": 0.5, "y": 0.5}], (0.5, 0.5)))
        run = _Run(f.actuator, f.game.capture)
        run.frame = f.game.capture()

        result = f.nav._visual_pan(run, "nearest_quest", "waypoint",
                                   f.registry.target.profile, 0)

        self.assertTrue(result.ok)
        self.assertEqual(result.candidates, [{"x": 0.5, "y": 0.5}])
        self.assertEqual(f.actuator.actions[0], {
            "kind": "click_client", "x": badge["x"], "y": badge["y"], "button": "left"})
        self.assertIn("quest_layer_badge_jump", [row["stage"] for row in run.trace])

    def test_underground_profile_jumps_to_quest_layer_before_region_switch(self):
        target = Target(mode="coordinate", target_name="ruins_upper_bridge", x=100.0, y=200.0,
                        region="至冬", map_name="NodKraiUnderground", layer="underground",
                        target_zoom=4.0,
                        profile={"strategy": "nearest_to_quest_circle", "region": "至冬",
                                 "layer": "underground"})
        f = self.build(target)
        f.game.map_open = True
        f.game.quest_xy = None
        f.nav.detectors["detect_quest_layer_badge"] = lambda _im: (0.30, 0.11)
        run = _Run(f.actuator, f.game.capture)
        run.frame = f.game.capture()

        self.assertTrue(f.nav._jump_to_quest_layer_before_region(run, target, target.profile))
        self.assertTrue(run.quest_map_ready)
        self.assertTrue(f.nav._switch_region_and_layer(run, target, target.profile))

        self.assertEqual(f.actuator.actions[0], {
            "kind": "click_client", "x": 0.30, "y": 0.11, "button": "left"})
        self.assertFalse(self.clicks(f, REGION_SWITCH_BTN_XY))
        self.assertEqual(f.ocr.calls, [])
        self.assertIn("region_switch_skipped", [row["stage"] for row in run.trace])

    def test_underground_layer_badge_takes_precedence_over_visible_quest_circle(self):
        target = Target(mode="coordinate", target_name="ruins_upper_bridge", x=100.0, y=200.0,
                        region="至冬", map_name="NodKraiUnderground", layer="underground",
                        target_zoom=4.0,
                        profile={"strategy": "nearest_to_quest_circle", "region": "至冬",
                                 "layer": "underground"})
        f = self.build(target)
        f.game.map_open = True
        f.game.quest_xy = (0.4734, 0.4556)
        f.nav.detectors["detect_quest_layer_badge"] = lambda _im: (0.2957, 0.1132)
        f.nav.detectors["detect_quest_badges"] = lambda _im: []
        run = _Run(f.actuator, f.game.capture)
        run.frame = f.game.capture()

        self.assertTrue(f.nav._jump_to_quest_layer_before_region(run, target, target.profile))
        self.assertTrue(run.quest_map_ready)
        self.assertTrue(f.nav._switch_region_and_layer(run, target, target.profile))

        self.assertEqual(f.actuator.actions[0], {
            "kind": "click_client", "x": 0.2957, "y": 0.1132, "button": "left"})
        self.assertFalse(self.clicks(f, REGION_SWITCH_BTN_XY))
        self.assertIn("pre_region_quest_layer_badge", [row["stage"] for row in run.trace])

    def test_visible_underground_quest_circle_avoids_layer_and_region_clicks(self):
        target = Target(mode="coordinate", target_name="ruins_upper_bridge", x=100.0, y=200.0,
                        region="至冬", map_name="NodKraiUnderground", layer="underground",
                        target_zoom=4.0,
                        profile={"strategy": "nearest_to_quest_circle", "region": "至冬",
                                 "layer": "underground",
                                 "search_region": [0.35, 0.30, 0.72, 0.75]})
        f = self.build(target, atlas=False)
        f.game.map_open = True
        f.game.quest_xy = (0.5, 0.5007)
        f.game.custom_hits = [{"x": 0.5316, "y": 0.4948, "kind": "waypoint", "score": 0.824}]
        f.nav.detectors["detect_quest_layer_badge"] = lambda _im: None
        f.nav.detectors["detect_quest_badges"] = lambda _im: []
        f.nav.detectors["detect_offscreen_quest_badge"] = lambda _im: (0.9633, 0.1576)
        run = _Run(f.actuator, f.game.capture)
        run.frame = f.game.capture()

        self.assertTrue(f.nav._jump_to_quest_layer_before_region(run, target, target.profile))
        self.assertTrue(f.nav._switch_region_and_layer(run, target, target.profile))
        navigation = f.nav._visual_pan(run, "ruins_upper_bridge", "waypoint", target.profile, 0)

        self.assertTrue(navigation.ok)
        self.assertEqual(navigation.candidates[0]["x"], 0.5316)
        self.assertTrue(run.quest_map_ready)
        self.assertFalse(any(action["kind"] == "click_client" for action in f.actuator.actions))
        self.assertIn("tracked_quest_visible_before_region", [row["stage"] for row in run.trace])

    def test_arrow_overlap_clicks_only_a_detected_nearby_waypoint(self):
        f = self.build(Target(mode="visual", target_name="nearest_quest", x=None, y=None,
                              region=None, profile={"strategy": "nearest_to_quest_circle",
                                                    "search_region": [0.35, 0.30, 0.72, 0.75]}),
                       atlas=False)
        f.game.map_open = True
        f.game.sidebar = False
        f.game.quest_xy = (0.4754, 0.4542)
        f.game.custom_hits = [{"x": 0.5316, "y": 0.4948, "kind": "waypoint", "score": 0.824}]
        f.nav.detectors["detect_map_player_arrow"] = lambda _im: (0.498, 0.5035)
        run = _Run(f.actuator, f.game.capture)
        run.frame = f.game.capture()
        navigation = f.nav._visual_pan(run, "nearest_quest", "waypoint",
                                       f.registry.target.profile, 0)

        self.assertTrue(navigation.ok)
        self.assertEqual(navigation.candidates[0]["source"], "quest_circle_overlap")
        self.assertTrue(f.nav._select_and_confirm_transfer(
            run, navigation, "nearest_quest", "waypoint", f.registry.target.profile))
        self.assertEqual(f.actuator.actions[0], {
            "kind": "click_client", "x": 0.5316, "y": 0.4948, "button": "left"})

    def test_arrow_overlap_without_detected_waypoint_fails_closed(self):
        f = self.build(Target(mode="visual", target_name="nearest_quest", x=None, y=None,
                              region=None, profile={"strategy": "nearest_to_quest_circle"}),
                       atlas=False)
        f.game.map_open = True
        f.game.sidebar = False
        f.game.quest_xy = (0.4754, 0.4542)
        f.game.custom_hits = []
        f.nav.detectors["detect_map_player_arrow"] = lambda _im: (0.498, 0.5035)
        run = _Run(f.actuator, f.game.capture)
        run.frame = f.game.capture()
        navigation = f.nav._visual_pan(run, "nearest_quest", "waypoint",
                                       f.registry.target.profile, 0)

        self.assertFalse(navigation.ok)
        self.assertEqual(navigation.reason, "no_matching_nearby_waypoint")
        self.assertFalse(any(action["kind"] == "click_client" for action in f.actuator.actions))

    def clicks(self, fixture, xy):
        return [action for action in fixture.actuator.actions if action["kind"] == "click_client"
                and fixture.game.same((action["x"], action["y"]), xy)]

    def test_full_coordinate_closed_loop_all_six_stages(self):
        f = self.build()
        with patch("uga.map_navigator.importlib.import_module", side_effect=AssertionError("fully injected execution imported a service")):
            result = self.run_nav(f, target_name="liyue_fixture", x=1000, y=200, region="璃月")
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["arrived_world"])
        self.assertEqual(result["mode"], "coordinate")
        self.assertEqual(result["pan_steps"], 2)
        self.assertEqual(result["clicked_xy"], list(FakeGame.snapped_xy))
        self.assertEqual(len(f.localizer.localizations), 3)
        self.assertEqual(len(f.localizer.odometry), 2)
        self.assertTrue(all(before is not after for before, after in f.localizer.odometry))
        self.assertEqual(f.ocr.calls, [(True, "璃月", ("Liyue", "璃月地区"))])
        f.zoom_clicks.assert_called_once_with(2.2, 3.5)
        self.assertEqual(f.zoom_reader.call_count, 2)
        self.assertTrue(all(abs(call[2] - 3.5) < 1e-8 for call in f.space.projections))
        self.assertTrue(all(call[3] == (960, 540) for call in f.space.plans))
        actions = f.actuator.actions
        self.assertEqual(actions[0], {"kind": "key_tap", "key": "m", "hold_ms": 120})
        expected = [CLOSE_SIDEBAR_XY, REGION_SWITCH_BTN_XY, FakeGame.region_row_xy,
                    ZOOM_IN_XY, ZOOM_IN_XY, FakeGame.snapped_xy, FakeGame.popup_xy, TRANSFER_BTN_XY]
        actual = [(a["x"], a["y"]) for a in actions if a["kind"] == "click_client"]
        self.assertEqual(len(actual), len(expected))
        for got, want in zip(actual, expected):
            self.assertTrue(FakeGame.same(got, want), (got, want))
        stages = [entry["stage"] for entry in result["trace"]]
        for stage in ("ensure_map_open", "switch_region_and_layer", "normalize_zoom", "coordinate_localize", "select_waypoint", "arrival"):
            self.assertIn(stage, stages)
        self.assertIn(0.55, f.actuator.waits)
        self.assertIn(0.75, f.actuator.waits)
        self.assertGreaterEqual(f.game.arrival_captures, 3)
        self.assertFalse(f.game.actions_while_drawer_open)

    def test_f_hotkey_confirms_when_transfer_click_leaves_button_visible(self):
        f = self.build()
        f.game.fallback_required = True
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertEqual([a for a in f.actuator.actions if a.get("key") == "f"],
                         [{"kind": "key_tap", "key": "f", "hold_ms": 120}])
        self.assertTrue(any(t["stage"] == "transfer_confirm_f_fallback" for t in result["trace"]))

    def test_no_atlas_spiral_finds_initially_offscreen_quest_waypoint(self):
        target = Target(mode="profile", target_name="nearest_quest", x=None, y=None,
                        region=None, region_entry=None, target_zoom=None)
        f = self.build(target, atlas=False)
        f.game.visual_only = True
        f.game.visible_after_pan = 2
        result = self.run_nav(f, max_pan_steps=8)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pan_steps"], 2)
        self.assertEqual(result["clicked_xy"], [0.55, 0.5])
        self.assertEqual([t["direction"] for t in result["trace"] if t["stage"] == "spiral_pan"], ["right", "down"])
        drags = [a for a in f.actuator.actions if a["kind"] == "drag_client"]
        self.assertAlmostEqual(drags[0]["x2"] - drags[0]["x1"], 0.30)
        self.assertAlmostEqual(drags[1]["y2"] - drags[1]["y1"], 0.30)
        self.assertFalse(f.localizer.localizations)

    def test_two_stalled_drags_fail_without_clicking_stale_prediction(self):
        f = self.build()
        f.game.stalled = True
        result = self.run_nav(f, max_pan_steps=8)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "map_drag_stalled")
        self.assertEqual(result["pan_steps"], 2)
        self.assertEqual(len(f.localizer.odometry), 2)
        self.assertIsNone(result["clicked_xy"])
        self.assertFalse(self.clicks(f, TRANSFER_BTN_XY))

    def test_region_ocr_miss_dismisses_drawer_before_pan(self):
        f = self.build()
        f.ocr.found = False
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertFalse(f.game.drawer)
        self.assertFalse(f.game.actions_while_drawer_open)
        self.assertTrue(any(a.get("key") == "esc" for a in f.actuator.actions))
        self.assertTrue(any(t["stage"] == "region_drawer_cleanup" and t["closed"] for t in result["trace"]))

    def test_region_ocr_error_uses_center_dismiss_when_escape_does_not_close(self):
        f = self.build()
        f.ocr.error = RuntimeError("OCR process unavailable")
        f.game.esc_closes_drawer = False
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertTrue(self.clicks(f, (0.5, 0.5)))
        self.assertFalse(f.game.drawer)
        self.assertFalse(f.game.actions_while_drawer_open)

    def test_drawer_that_cannot_be_closed_aborts_before_map_operations(self):
        f = self.build()
        f.ocr.found = False
        f.game.esc_closes_drawer = f.game.center_closes_drawer = False
        result = self.run_nav(f)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "region_drawer_failed_to_close")
        self.assertFalse(f.localizer.localizations)
        self.assertFalse(self.clicks(f, ZOOM_IN_XY))

    def test_surface_statue_request_toggles_once_and_filters_stacked_rows(self):
        target = Target(mode="statue", target_name="nearest_statue_heal", x=None, y=None,
                        layer="surface", kind="statue", target_zoom=None)
        f = self.build(target, atlas=False)
        f.game.popup_rows_kind = "statue"
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(self.clicks(f, SURFACE_LAYER_BTN_XY)), 1)
        self.assertEqual(result["clicked_xy"], [0.681, 0.501])
        self.assertTrue(any(t["stage"] == "surface_layer" and t["statue_visible"] for t in result["trace"]))
        self.assertTrue(any(t["stage"] == "popup_waypoint_selected" and t["kind"] == "statue" for t in result["trace"]))

    def test_surface_statue_visible_does_not_toggle_and_wrong_popup_kind_is_rejected(self):
        target = Target(mode="statue", kind="statue", x=None, y=None, target_zoom=None, layer="surface")
        f = self.build(target, atlas=False)
        f.game.layer = "surface"
        f.game.popup_rows_kind = "waypoint"
        result = self.run_nav(f)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "transfer_button_not_visible")
        self.assertFalse(self.clicks(f, SURFACE_LAYER_BTN_XY))
        self.assertFalse(self.clicks(f, FakeGame.popup_xy))
        self.assertFalse(self.clicks(f, TRANSFER_BTN_XY))

    def test_failed_slider_read_uses_profile_zoom_clicks_and_rechecks_once(self):
        target = Target(x=None, y=None, region=None, region_entry=None, target_zoom=None,
                        profile={"zoom_clicks": -2}, mode="profile")
        f = self.build(target, atlas=False)
        f.game.popup_required = False
        f.nav.detectors["read_zoom_slider"] = Mock(return_value={"ok": False})
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(self.clicks(f, ZOOM_OUT_XY)), 2)
        self.assertEqual(f.nav.detectors["read_zoom_slider"].call_count, 2)
        f.zoom_clicks.assert_not_called()

    def test_coordinate_click_is_direct_when_no_matching_icon_is_close(self):
        f = self.build()
        f.game.no_coordinate_icon = True
        f.game.layer = "surface"  # an even closer statue must not snap a waypoint target
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(result["clicked_xy"][0], 0.68)
        self.assertAlmostEqual(result["clicked_xy"][1], 0.5)
        self.assertTrue(any(t["stage"] == "select_waypoint" and t["source"] == "coordinate" for t in result["trace"]))

    def test_nearest_quest_never_accepts_far_candidates_and_spiral_is_bounded(self):
        for quest in ((0.52, 0.5), None):
            with self.subTest(quest=quest):
                target = Target(mode="profile", target_name="nearest_quest", x=None, y=None,
                                region=None, region_entry=None, target_zoom=None)
                f = self.build(target, atlas=False)
                f.game.visual_only = True
                f.game.visible_after_pan = 99
                f.game.quest_xy = quest
                result = self.run_nav(f, max_pan_steps=99)
                self.assertFalse(result["ok"])
                self.assertEqual(result["pan_steps"], MAX_VISUAL_PAN_STEPS)
                self.assertIsNone(result["clicked_xy"])
                self.assertFalse(self.clicks(f, TRANSFER_BTN_XY))

    def test_visual_candidates_are_ranked_by_quest_instead_of_screen_center(self):
        target = Target(mode="profile", target_name="nearest_quest", x=None, y=None,
                        region=None, region_entry=None, target_zoom=None)
        f = self.build(target, atlas=False)
        f.game.quest_xy = (0.65, 0.5)
        f.game.custom_hits = [{"x": 0.59, "y": 0.5, "kind": "waypoint", "score": 1.0},
                              {"x": 0.67, "y": 0.5, "kind": "waypoint", "score": 0.8}]
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["clicked_xy"], [0.67, 0.5])
        self.assertEqual(result["pan_steps"], 0)

    def test_pan_budget_exhaustion_never_clicks_future_drag_prediction(self):
        f = self.build()
        result = self.run_nav(f, max_pan_steps=1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "max_pan_steps_reached")
        self.assertEqual(result["pan_steps"], 1)
        self.assertIsNone(result["clicked_xy"])
        # On this frame, the next drag predicts 0.68 (safe), while the current
        # target is still 1.04. Stopping on the future prediction is incorrect.
        self.assertEqual(len(f.localizer.localizations), 2)

    def test_zero_pan_budget_still_selects_already_visible_coordinate(self):
        f = self.build()
        f.game.center = [820.0, 200.0]
        result = self.run_nav(f, max_pan_steps=0)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pan_steps"], 0)
        self.assertEqual(len(f.localizer.localizations), 1)

    def test_map_open_failure_has_complete_failure_result_and_no_clicks(self):
        f = self.build()
        f.game.can_open = False
        result = self.run_nav(f)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "map_failed_to_open")
        for key in ("tool", "mode", "target", "region", "clicked_xy", "pan_steps", "arrived_world", "elapsed_s", "trace"):
            self.assertIn(key, result)
        self.assertEqual(len(f.actuator.actions), 1)

    def test_arrival_requires_full_world_hud_and_stops_at_deadline(self):
        f = self.build()
        f.game.never_arrive = True
        f.nav.detectors["inspect_hud"] = lambda im: {"minimap_present": True, "hp_bar_present": False}
        result = self.run_nav(f, arrival_timeout_s=1.2)
        self.assertFalse(result["ok"])
        self.assertFalse(result["arrived_world"])
        self.assertEqual(result["reason"], "arrival_timeout")
        self.assertLessEqual(sum(t["stage"] == "arrival_poll" for t in result["trace"]), 3)

    def test_resolved_map_name_and_region_entry_are_used_when_args_omitted(self):
        target = Target(region=None, map_name="Enkanomiya")
        f = self.build(target)
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertIsNone(f.registry.calls[0]["map_name"])
        self.assertEqual(result["map_name"], "Enkanomiya")
        self.assertEqual(result["region"], "璃月")
        self.assertEqual(f.localizer.map_names, ["Enkanomiya"])
        self.assertTrue(all(call[4] == "Enkanomiya" for call in f.space.plans))

    def test_injected_services_work_before_map_modules_exist(self):
        f = self.build()
        del f.nav.detectors["zoom_clicks_needed"]
        with patch("uga.map_navigator.importlib.import_module", side_effect=ModuleNotFoundError("in-progress optional map modules")):
            result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(self.clicks(f, ZOOM_IN_XY)), 2)

    def test_coordinate_without_atlas_still_uses_bounded_visual_search(self):
        f = self.build(atlas=False)
        f.game.custom_hits = lambda game: ([] if game.pan_count == 0 else [
            {"x": 0.6, "y": 0.5, "kind": "waypoint", "score": 0.9}])
        result = self.run_nav(f, max_pan_steps=4)
        self.assertTrue(result["ok"], result)
        self.assertEqual(f.localizer.map_names, ["Teyvat"])
        self.assertFalse(f.localizer.localizations)
        self.assertEqual(result["pan_steps"], 1)
        self.assertEqual(result["clicked_xy"], [0.6, 0.5])

    def test_registry_coordinate_calibration_is_used_by_default(self):
        f = self.build()
        f.registry.coord_space = f.space
        f.nav.coord_space = None
        with patch("uga.map_navigator.importlib.import_module", side_effect=AssertionError("discarded registry calibration")):
            result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertIs(f.nav.coord_space, f.registry.coord_space)
        self.assertEqual(len(f.space.plans), 3)

    def test_failed_coordinate_localization_does_not_click_an_unrelated_icon(self):
        f = self.build()
        f.localizer.localization_ok = False
        result = self.run_nav(f)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "map_localization_failed")
        self.assertEqual(result["pan_steps"], 0)
        self.assertIsNone(result["clicked_xy"])
        self.assertFalse(self.clicks(f, TRANSFER_BTN_XY))

    def test_already_open_map_is_preserved_without_pressing_m(self):
        f = self.build()
        f.game.map_open = True
        f.game.sidebar = False
        result = self.run_nav(f)
        self.assertTrue(result["ok"], result)
        self.assertFalse(any(a.get("key") == "m" for a in f.actuator.actions))
        self.assertFalse(self.clicks(f, CLOSE_SIDEBAR_XY))

    def test_target_resolution_failure_occurs_before_capture_or_input(self):
        f = self.build()
        f.registry.resolve_target = Mock(side_effect=ValueError("coordinate pair is incomplete"))
        result = self.run_nav(f, x=5)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "target_resolution_failed")
        self.assertEqual(f.game.captures, 0)
        self.assertEqual(f.actuator.actions, [])


if __name__ == "__main__":
    unittest.main()
