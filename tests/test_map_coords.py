"""Geometry, physical drag, registry and v1 compatibility regressions."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from uga.map_coords import (
    DEFAULT_WAYPOINTS_PATH,
    MapCoordinateSpace,
    RegionEntry,
    ResolvedTarget,
    WaypointEntry,
    WaypointRegistry,
)
from uga.teleport_tool import load_waypoint_profiles


class CoordinateSpaceTests(unittest.TestCase):
    def assertPairAlmostEqual(self, actual, expected, places=8):
        self.assertEqual(len(actual), 2)
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=places)

    @staticmethod
    def calibrated_space():
        # At zoom 1 on this 200x100 viewport, one game unit is one screen pixel.
        return MapCoordinateSpace(screen_px_per_game_unit_at_zoom1=1.0, reference_viewport_height=100)

    def test_default_game_axes_and_dataclass_defaults(self):
        self.assertEqual(MapCoordinateSpace().game_to_atlas_px(20, -30), (-20, 30))
        point = WaypointEntry("test", "Test", 1, 2, "蒙德")
        self.assertEqual((point.map_name, point.kind, point.layer, point.tran_x, point.tran_y),
                         ("Teyvat", "waypoint", "surface", 0.0, 0.0))
        with self.assertRaises(FrozenInstanceError):
            point.x = 3
        region = RegionEntry("test", "Test", (), "Teyvat", (0, 0))
        self.assertEqual((region.is_underground, region.default_zoom, region.atlas_file), (False, 3.5, None))

    def test_game_atlas_round_trip_with_independent_map_calibrations(self):
        configs = {
            "Teyvat": {"px_per_game_unit": 2.5, "origin_px": (1024, -512), "axis_sign": (-1, -1)},
            "Enkanomiya": {"px_per_game_unit": 0.4, "origin_px": (100, 200), "axis_sign": (1, -1)},
            "ChasmUnderground": {"px_per_game_unit": 3.75, "origin_px": (-80, 10), "axis_sign": (-1, 1)},
            "SeaOfBygoneEras": {"px_per_game_unit": 0.125, "origin_px": (3000, 4000), "axis_sign": (1, 1)},
            "NodKraiUnderground": {"px_per_game_unit": 1.75, "origin_px": (15, 25)},
        }
        space = MapCoordinateSpace(configs)
        rng = random.Random(2026)
        samples = [(0, 0), (2297.8, -824.4), (-12000.5, 9700.75)]
        samples += [(rng.uniform(-20000, 20000), rng.uniform(-20000, 20000)) for _ in range(50)]
        for map_name in configs:
            for x, y in samples:
                with self.subTest(map_name=map_name, xy=(x, y)):
                    px, py = space.game_to_atlas_px(x, y, map_name)
                    self.assertPairAlmostEqual(space.atlas_px_to_game(px, py, map_name), (x, y))
                    gx, gy = space.atlas_px_to_game(x, y, map_name)
                    self.assertPairAlmostEqual(space.game_to_atlas_px(gx, gy, map_name), (x, y))
        self.assertEqual(space.game_to_atlas_px(10, 20, "Teyvat"), (999, -562))
        self.assertEqual(space.game_to_atlas_px(10, 20, "Enkanomiya"), (104, 192))

    def test_configure_retains_defaults_and_does_not_change_other_maps(self):
        space = MapCoordinateSpace(px_per_game_unit=2, origin_px=(10, 20))
        space.configure("custom", origin_px=(100, 200))
        self.assertEqual(space.game_to_atlas_px(3, 4, "custom"), (94, 192))
        self.assertEqual(space.game_to_atlas_px(3, 4, "unregistered"), (4, 12))
        self.assertEqual(space.game_to_atlas_px(3, 4, "Teyvat"), (4, 12))
        space.configure("custom", axis_sign=(1, 1))
        self.assertEqual(space.game_to_atlas_px(3, 4, "custom"), (106, 208))

    def test_exact_screen_projection_zoom_and_aspect_ratio(self):
        space = self.calibrated_space()
        self.assertPairAlmostEqual(space.game_point_to_screen_xy((-20, -10), (0, 0), 1, (200, 100)), (0.6, 0.6))
        self.assertPairAlmostEqual(space.game_point_to_screen_xy((-20, -10), (0, 0), 2, (200, 100)), (0.7, 0.7))
        self.assertPairAlmostEqual(space.game_point_to_screen_xy((-20, -10), (0, 0), 1, (100, 50)), (0.6, 0.6))
        self.assertPairAlmostEqual(space.game_point_to_screen_xy((-20, -10), (0, 0), 1, (400, 100)), (0.55, 0.6))
        sx, sy = space.game_point_to_screen_xy((-20, -10), (0, 0), 3.5, (200, 100))
        self.assertPairAlmostEqual((sx, sy), (0.5 + 0.1 * 2 ** 2.5, 0.5 + 0.1 * 2 ** 2.5))
        # Atlas resizing/rebasing must never rescale the same physical game view.
        space.configure("Teyvat", px_per_game_unit=7.5, origin_px=(900, 300))
        self.assertPairAlmostEqual(space.game_point_to_screen_xy((-20, -10), (0, 0), 1, (200, 100)), (0.6, 0.6))

    def test_center_screen_and_screen_inverse_across_zooms(self):
        space = MapCoordinateSpace({"custom": {"axis_sign": (1, -1), "px_per_game_unit": 2.25, "origin_px": (500, 700)}})
        for name in ("Teyvat", "custom"):
            for zoom in (1, 3.5, 6):
                for viewport in ((1920, 1080), (1280, 720), (2560, 1080)):
                    with self.subTest(map_name=name, zoom=zoom, viewport=viewport):
                        center = (123.5, -456.75)
                        self.assertEqual(space.game_point_to_screen_xy(center, center, zoom, viewport, name), (0.5, 0.5))
                        target = (10000, -20000)
                        screen = space.game_point_to_screen_xy(target, center, zoom, viewport, name)
                        self.assertPairAlmostEqual(space.screen_xy_to_game_point(screen, center, zoom, viewport, name), target)

    def test_physical_drag_direction_and_post_drag_pixel_position_all_quadrants(self):
        space = self.calibrated_space()
        for game_x, game_y in ((-40, -15), (40, -15), (-40, 15), (40, 15)):
            with self.subTest(target=(game_x, game_y)):
                # Independent pixel model: axes -1,-1, exactly 1 pixel/game unit.
                old_px, old_py = 100 - game_x, 50 - game_y
                plan = space.game_delta_to_screen_drag((game_x, game_y), (0, 0), 1, (200, 100))
                start_x, start_y = plan["start_xy"]
                end_x, end_y = plan["end_xy"]
                self.assertLess((old_px - 100) * (end_x - start_x), 0)
                self.assertLess((old_py - 50) * (end_y - start_y), 0)
                if old_px > 100:
                    self.assertLess(end_x, start_x, "right-side target must be pulled LEFT")
                if old_py > 50:
                    self.assertLess(end_y, start_y, "bottom target must be pulled UP")
                actual_px = old_px + (end_x - start_x) * 200
                actual_py = old_py + (end_y - start_y) * 100
                self.assertPairAlmostEqual((actual_px, actual_py), (100, 50))
                self.assertPairAlmostEqual(plan["predicted_screen_xy"], (actual_px / 200, actual_py / 100))
                self.assertAlmostEqual(plan["drag_distance_norm"], 0.25)
                self.assertFalse(plan["needs_more_drags"])

    def test_long_drag_is_bounded_and_predicted_target_moves_closer(self):
        space = self.calibrated_space()
        for target in ((-1000, -600), (1000, -600), (-1000, 600), (1000, 600)):
            with self.subTest(target=target):
                before = space.game_point_to_screen_xy(target, (0, 0), 1, (200, 100))
                plan = space.game_delta_to_screen_drag(target, (0, 0), 1, (200, 100), max_drag_frac=0.36)
                delta = [b - a for a, b in zip(plan["start_xy"], plan["end_xy"])]
                for value in plan["start_xy"] + plan["end_xy"]:
                    self.assertGreaterEqual(value, 0.22)
                    self.assertLessEqual(value, 0.78)
                self.assertAlmostEqual(math.hypot(*delta), 0.36)
                self.assertAlmostEqual((before[0] - 0.5) * delta[1], (before[1] - 0.5) * delta[0])
                self.assertPairAlmostEqual(plan["predicted_screen_xy"], (before[0] + delta[0], before[1] + delta[1]))
                self.assertLess(math.dist(plan["predicted_screen_xy"], (0.5, 0.5)), math.dist(before, (0.5, 0.5)))
                self.assertTrue(plan["needs_more_drags"])

    def test_drag_safe_endpoints_even_with_large_requested_limit(self):
        plan = self.calibrated_space().game_delta_to_screen_drag((-10000, 0), (0, 0), 1, (200, 100), max_drag_frac=1.0)
        self.assertPairAlmostEqual(plan["start_xy"], (0.78, 0.5))
        self.assertPairAlmostEqual(plan["end_xy"], (0.22, 0.5))
        self.assertAlmostEqual(plan["drag_distance_norm"], 0.56)
        self.assertTrue(plan["needs_more_drags"])

    def test_repeated_physical_drags_converge_without_sign_oscillation(self):
        space = self.calibrated_space()
        target, center = (-300, 100), (0, 0)
        for _ in range(30):
            plan = space.game_delta_to_screen_drag(target, center, 1, (200, 100), max_drag_frac=0.2)
            dx = plan["end_xy"][0] - plan["start_xy"][0]
            dy = plan["end_xy"][1] - plan["start_xy"][1]
            # Fixed landmarks follow the mouse; the game position under center
            # shifts by -mouse_px / axis_sign at one pixel per game unit.
            center = (center[0] + dx * 200, center[1] + dy * 100)
            if not plan["needs_more_drags"]:
                break
        else:
            self.fail("bounded drags did not converge")
        self.assertPairAlmostEqual(center, target)

    def test_centered_target_returns_zero_drag(self):
        plan = MapCoordinateSpace().game_delta_to_screen_drag((20, 30), (20, 30), 3.5)
        self.assertEqual(plan["start_xy"], [0.5, 0.5])
        self.assertEqual(plan["end_xy"], [0.5, 0.5])
        self.assertEqual(plan["predicted_screen_xy"], [0.5, 0.5])
        self.assertEqual(plan["drag_distance_norm"], 0)
        self.assertFalse(plan["needs_more_drags"])

    def test_safe_click_box_is_inclusive_and_rejects_outside(self):
        space = MapCoordinateSpace()
        for xy in ((0.18, 0.16), (0.74, 0.84), (0.5, 0.5)):
            self.assertTrue(space.is_inside_safe_click_box(*xy))
        for xy in ((0.179, 0.5), (0.741, 0.5), (0.5, 0.159), (0.5, 0.841), (float("nan"), 0.5)):
            self.assertFalse(space.is_inside_safe_click_box(*xy))
        self.assertTrue(space.is_inside_safe_click_box(0.1, 0.1, (0, 0, 0.2, 0.2)))
        with self.assertRaises(ValueError):
            space.is_inside_safe_click_box(0.5, 0.5, (1, 0, 0, 1))

    def test_invalid_calibration_coordinates_zoom_viewport_and_limits(self):
        for config in ({"px_per_game_unit": 0}, {"px_per_game_unit": -1}, {"px_per_game_unit": float("nan")},
                       {"origin_px": (0,)}, {"axis_sign": (0, -1)}, {"axis_sign": (1, 0.5)},
                       {"screen_px_per_game_unit_at_zoom1": 0}, {"zoom_factor_per_level": 1},
                       {"reference_viewport_height": float("inf")}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                MapCoordinateSpace(**config)
        space = MapCoordinateSpace()
        for zoom in (0, 6.1, float("nan")):
            with self.subTest(zoom=zoom), self.assertRaises(ValueError):
                space.game_point_to_screen_xy((1, 2), (0, 0), zoom)
        for viewport in ((0, 100), (100, -1)):
            with self.subTest(viewport=viewport), self.assertRaises(ValueError):
                space.game_point_to_screen_xy((1, 2), (0, 0), 3.5, viewport)
        for limit in (0, -0.1, float("inf")):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                space.game_delta_to_screen_drag((1, 2), (0, 0), 3.5, max_drag_frac=limit)
        with self.assertRaises(ValueError):
            space.game_to_atlas_px(float("nan"), 0)
        with self.assertRaises(ValueError):
            space.atlas_px_to_game(0, float("inf"))


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = WaypointRegistry.load()

    @staticmethod
    def small_registry():
        return WaypointRegistry(
            regions={
                "west": RegionEntry("west", "西区", ("West Region",), "Teyvat", (0, 0)),
                "east": RegionEntry("east", "东区", (), "Teyvat", (1000, 1000), default_zoom=4),
                "cave": RegionEntry("cave", "洞穴", (), "ChasmUnderground", (0, 0), True, 4.5),
            },
            points={
                "a": WaypointEntry("a", "西锚点", 0, 0, "西区", aliases=("West Waypoint",)),
                "b": WaypointEntry("b", "西神像", 30, 40, "西区", kind="statue"),
                "c": WaypointEntry("c", "洞穴锚点", 0, 0, "洞穴", "ChasmUnderground", layer="underground"),
                "d": WaypointEntry("d", "地下锚点", 5, 0, "西区", layer="underground"),
            },
        )

    def test_v2_contains_required_regions_maps_and_points(self):
        data = json.loads(DEFAULT_WAYPOINTS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], 2)
        for name in ("蒙德", "璃月", "稻妻", "须弥", "枫丹", "纳塔", "挪德卡莱", "层岩巨渊·地下矿区", "渊下宫", "旧日之海"):
            with self.subTest(region=name):
                self.assertIsNotNone(self.registry.find_region(name))
        for point_id in ("mondstadt_city", "mondstadt_windrise_statue", "liyue_harbor", "inazuma_city", "sumeru_city",
                         "fontaine_court", "natlan_stadium", "nodkrai_new_kijie_city", "nodkrai_new_kijie_statue", "nodkrai_ruins_upper_bridge"):
            with self.subTest(point=point_id):
                self.assertIsNotNone(self.registry.find_point(point_id))
        self.assertEqual(self.registry.find_region("Nod-Krai").center_xy, (2297.8, -824.4))
        self.assertEqual(self.registry.find_region("ChasmUnderground").map_name, "ChasmUnderground")
        self.assertTrue(self.registry.find_region("渊下宫").is_underground)
        for point in self.registry.points.values():
            self.assertIsNotNone(self.registry.find_region(point.region))
            self.assertIn(point.map_name, self.registry.coord_space.spaces)
            self.assertIn(point.kind, ("waypoint", "statue"))
            self.assertIn(point.layer, ("surface", "underground"))

    def test_alias_name_id_and_case_insensitive_lookup(self):
        r = self.registry.find_region("nodkrai")
        for alias in ("挪德卡莱", "Nod-Krai", "nOd-kRaI", "那夏镇", "  NOD KRAI  "):
            self.assertEqual(self.registry.find_region(alias), r)
        s = self.registry.find_region("snezhnaya")
        for alias in ("至冬", "Snezhnaya", "新基捷城", "古兽冰原"):
            self.assertEqual(self.registry.find_region(alias), s)
        p = self.registry.find_point("nodkrai_new_kijie_city")
        for alias in ("新基捷城传送锚点", "新基捷城", "new kijie city", "NODKRAI_NEW_KIJIE_CITY"):
            self.assertEqual(self.registry.find_point(alias), p)
        self.assertIsNone(self.registry.find_region("unknown"))
        self.assertIsNone(self.registry.find_point("unknown"))
        self.assertIsNone(self.registry.find_region(""))
        self.assertIsNone(self.registry.find_point(""))

    def test_nearest_point_distance_kind_layer_and_map_isolation(self):
        registry = self.small_registry()
        point, distance = registry.find_nearest_point(3, 4, layer="surface")
        self.assertEqual(point.id, "a")
        self.assertEqual(distance, 5)
        point, distance = registry.find_nearest_point(0, 0, kind="statue")
        self.assertEqual(point.id, "b")
        self.assertEqual(distance, 50)
        self.assertEqual(registry.find_nearest_point(0, 0, layer="underground")[0].id, "d")
        self.assertEqual(registry.find_nearest_point(0, 0, map_name="ChasmUnderground")[0].id, "c")
        self.assertIsNone(registry.find_nearest_point(0, 0, map_name="missing"))
        self.assertIsNone(registry.find_nearest_point(0, 0, map_name="ChasmUnderground", kind="statue"))
        self.assertIsNone(registry.find_nearest_point(0, 0, layer="missing"))

    def test_nearest_region_filters_submaps(self):
        registry = self.small_registry()
        self.assertEqual(registry.find_nearest_region(2, 3).id, "west")
        self.assertEqual(registry.find_nearest_region(900, 850).id, "east")
        self.assertEqual(registry.find_nearest_region(0, 0, map_name="ChasmUnderground").id, "cave")
        self.assertIsNone(registry.find_nearest_region(0, 0, map_name="missing"))

    def test_explicit_coordinates_keep_position_and_infer_point_and_country(self):
        result = self.registry.resolve_target(x=3211.0, y=2608.0)
        self.assertIsInstance(result, ResolvedTarget)
        self.assertEqual(result.mode, "coordinate")
        self.assertEqual((result.x, result.y), (3211.0, 2608.0), "metadata must never snap the requested coordinate")
        self.assertEqual(result.point.id, "nodkrai_new_kijie_city")
        self.assertEqual(result.region, "至冬")
        self.assertEqual(result.region_entry.id, "snezhnaya")
        self.assertEqual((result.map_name, result.kind, result.layer), ("Teyvat", "waypoint", "surface"))

    def test_explicit_far_coordinates_still_infer_region_without_point(self):
        result = self.small_registry().resolve_target(x=1200, y=1300)
        self.assertIsNone(result.point)
        self.assertEqual(result.region, "东区")
        self.assertEqual(result.region_entry.id, "east")
        self.assertEqual(result.target_zoom, 4)

    def test_explicit_coordinates_use_nearest_region_even_if_point_is_across_boundary(self):
        registry = WaypointRegistry(
            regions={
                "a": RegionEntry("a", "A", (), "Teyvat", (0, 0)),
                "b": RegionEntry("b", "B", (), "Teyvat", (100, 0)),
            },
            points={"p": WaypointEntry("p", "P", 60, 0, "A")},
        )
        result = registry.resolve_target(x=70, y=0)
        self.assertEqual(result.point.id, "p")
        self.assertEqual(result.region, "B")
        self.assertEqual(registry.resolve_target("P").region, "A", "named points retain their registered country hint")

    def test_nearby_point_threshold_is_inclusive_150_units(self):
        registry = WaypointRegistry(points={"a": WaypointEntry("a", "A", 0, 0, "蒙德")})
        self.assertEqual(registry.resolve_target(x=150, y=0).point.id, "a")
        self.assertIsNone(registry.resolve_target(x=150.001, y=0).point)

    def test_explicit_region_sets_default_submap_and_layer(self):
        registry = self.small_registry()
        result = registry.resolve_target(x=500, y=500, region="洞穴")
        self.assertEqual((result.map_name, result.region, result.layer), ("ChasmUnderground", "洞穴", "underground"))
        self.assertEqual(result.target_zoom, 4.5)
        result = registry.resolve_target(x=1000, y=1000, region="west")
        self.assertEqual(result.region, "西区", "explicit region must override proximity")

    def test_explicit_map_never_borrows_another_maps_points_or_regions(self):
        registry = self.small_registry()
        result = registry.resolve_target(x=0, y=0, map_name="chasmunderground")
        self.assertEqual((result.map_name, result.point.id, result.region), ("ChasmUnderground", "c", "洞穴"))
        result = registry.resolve_target(x=0, y=0, map_name="custom_map")
        self.assertIsNone(result.point)
        self.assertIsNone(result.region_entry)
        self.assertEqual(result.map_name, "custom_map")

    def test_coordinate_string_parsing_whitespace_signs_and_exponents(self):
        for query in ("2297.8,-824.4", "  +2297.8, -824.4  ", "(2297.8, -824.4)", "2.2978e3,-8.244e2", "２２９７.８，－８２４.４"):
            with self.subTest(query=query):
                result = self.registry.resolve_target(query)
                self.assertEqual(result.mode, "coordinate")
                self.assertAlmostEqual(result.x, 2297.8)
                self.assertAlmostEqual(result.y, -824.4)
                self.assertEqual(result.region, "挪德卡莱")
        self.assertEqual(self.small_registry().resolve_target("-.5,+.25").x, -0.5)

    def test_named_point_and_chinese_alias_resolve_coordinates(self):
        for query in ("mondstadt_city", "Mondstadt City", "蒙德城"):
            with self.subTest(query=query):
                result = self.registry.resolve_target(query)
                point = self.registry.find_point("mondstadt_city")
                self.assertEqual((result.mode, result.x, result.y), ("coordinate", point.x, point.y))
                self.assertEqual(result.region, "蒙德")
        statue = self.registry.resolve_target("Windrise Statue")
        self.assertEqual((statue.mode, statue.kind), ("coordinate", "statue"))

    def test_legacy_coordinate_profile_hints_retain_visual_fallback(self):
        city = self.registry.resolve_target("new_kijie_city")
        self.assertEqual(city.mode, "coordinate")
        self.assertEqual(city.point.id, "nodkrai_new_kijie_city")
        self.assertEqual(city.profile["strategy"], "nearest_to_quest_circle")
        self.assertEqual(city.profile["zoom_clicks"], -2)
        ruins = self.registry.resolve_target("ruins_upper_bridge")
        self.assertEqual((ruins.mode, ruins.map_name, ruins.region, ruins.layer),
                         ("coordinate", "NodKraiUnderground", "至冬", "underground"))
        self.assertEqual(ruins.target_zoom, 4.0)
        self.assertEqual(ruins.profile["prefer_direction"], "right")
        for alias in ('nodkrai_ruins_upper_bridge', '遗迹高台锚点'):
            target = self.registry.resolve_target(alias)
            self.assertEqual(target.profile, ruins.profile)
            self.assertEqual(target.target_zoom, ruins.target_zoom)
        direct = self.registry.resolve_target(x=ruins.x, y=ruins.y, map_name=ruins.map_name)
        self.assertNotIn('quest_offset_xy', direct.profile)
        # Dynamic/unregistered region string is preserved when allow_unregistered_region=True
        dyn = self.registry.resolve_target("nearest_quest", region="未知新地图", allow_unregistered_region=True)
        self.assertEqual((dyn.mode, dyn.region), ("profile", "未知新地图"))

    def test_visual_profile_and_statue_modes_have_no_fixed_coordinates(self):
        quest = self.registry.resolve_target("nearest_quest")
        self.assertEqual((quest.mode, quest.x, quest.y, quest.point), ("profile", None, None, None))
        statue = self.registry.resolve_target("nearest_statue_heal")
        self.assertEqual((statue.mode, statue.kind, statue.x, statue.y), ("statue", "statue", None, None))
        self.assertEqual(self.registry.resolve_target().mode, "profile")
        self.assertEqual(self.registry.resolve_target(kind="statue").mode, "statue")
        self.assertEqual(self.registry.resolve_target("NEAREST_QUEST").mode, "profile")
        self.assertEqual(self.registry.resolve_target("最近七天神像（回血复活）").mode, "statue")

    def test_profile_result_does_not_mutate_registry(self):
        result = self.registry.resolve_target("nearest_quest")
        result.profile["search_region"][0] = -99
        self.assertEqual(self.registry.profiles["nearest_quest"]["search_region"][0], 0.06)

    def test_explicit_kind_controls_nearest_point_selection(self):
        result = self.registry.resolve_target(x=3210.0, y=2610.0, kind="statue")
        self.assertEqual(result.point.id, "nodkrai_new_kijie_statue")
        self.assertEqual(result.kind, "statue")
        self.assertEqual((result.x, result.y), (3210.0, 2610.0))

        # BGI-equivalent Sumeru Dendro Statue resolves cleanly by name OR numeric bgi_id (471)
        dendro = self.registry.resolve_target("七天神像-草")
        self.assertEqual(dendro.point.id, "sumeru_dendro_statue")
        self.assertEqual(dendro.region, "须弥")
        self.assertEqual(dendro.kind, "statue")
        self.assertEqual(dendro.point.bgi_id, 471)
        self.assertEqual(dendro.profile.get("expected_area"), "化城郭")
        self.assertEqual(dendro.profile.get("preferred_screen_xy"), [0.703, 0.775])

        by_id = self.registry.resolve_target(471)
        self.assertEqual(by_id.point.id, "sumeru_dendro_statue")
        self.assertEqual(by_id.profile.get("expected_area"), "化城郭")

    def test_loading_v1_profiles_and_optional_none_path(self):
        v1 = {"version": 1, "waypoints": {"old_profile": {"kind": "waypoint", "zoom_clicks": -1}}}
        with patch.object(Path, "read_text", return_value=json.dumps(v1)):
            registry = WaypointRegistry.load(Path("legacy.json"))
        self.assertEqual(registry.points, {})
        self.assertEqual(registry.regions, {})
        self.assertEqual(registry.resolve_target("old_profile").mode, "profile")
        self.assertEqual(registry.profiles, v1["waypoints"])
        self.assertEqual(WaypointRegistry.load(None).points, self.registry.points)

    def test_loading_point_transfer_offsets_aliases_and_atlas_path(self):
        payload = {
            "regions": {"r": {"name": "R", "center_xy": [1, 2], "atlas_file": "local-atlas.png", "aliases": ["Region"]}},
            "points": {"p": {"name": "P", "x": 3, "y": 4, "region": "R", "tran_x": 1.5, "tran_y": -2.5, "aliases": ["Point"]}},
            "coordinate_spaces": {"Teyvat": {"px_per_game_unit": 2, "origin_px": [10, 20]}},
        }
        with patch.object(Path, "read_text", return_value=json.dumps(payload)):
            registry = WaypointRegistry.load(Path("fixture.json"))
        self.assertEqual(registry.find_region("Region").atlas_file, "local-atlas.png")
        point = registry.find_point("Point")
        self.assertEqual((point.tran_x, point.tran_y, point.aliases), (1.5, -2.5, ("Point",)))
        self.assertEqual(registry.coord_space.game_to_atlas_px(3, 4), (4, 12))
        self.assertEqual((registry.resolve_target("Point").x, registry.resolve_target("Point").y), (3, 4))

    def test_inline_coordinate_profiles_resolve_coordinate_mode(self):
        registry = WaypointRegistry(profiles={"inline": {"x": 5, "y": 6, "target_zoom": 4}})
        result = registry.resolve_target("inline")
        self.assertEqual((result.mode, result.x, result.y, result.target_zoom), ("coordinate", 5, 6, 4))

    def test_invalid_requests_fail_clearly(self):
        for kwargs in ({"x": 1}, {"y": 2}, {"x": float("inf"), "y": 2},
                       {"x": 1, "y": float("nan")}, {"target_name": "missing"},
                       {"target_name": "1,2,3"}, {"target_name": "1e999,2"},
                       {"x": 1, "y": 2, "region": "missing"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.registry.resolve_target(**kwargs)
        self.assertIsNone(WaypointRegistry().find_nearest_point(0, 0))
        self.assertIsNone(WaypointRegistry().find_nearest_region(0, 0))

    def test_old_profile_loader_preserves_all_v1_settings(self):
        profiles = load_waypoint_profiles()
        expected = {
            "nearest_quest": {
                "label": "任务附近最近传送锚点", "kind": "waypoint", "strategy": "nearest_to_quest_circle", "zoom_clicks": 0,
                "search_region": [0.06, 0.10, 0.73, 0.90],
                "notes": "Detects the yellow quest circle on the map and selects the closest white teardrop teleport waypoint.",
            },
            "ruins_upper_bridge": {
                "label": "地下遗迹高台传送锚点", "kind": "waypoint", "strategy": "nearest_to_quest_circle", "prefer_direction": "right", "zoom_clicks": 0,
                "search_region": [0.35, 0.30, 0.72, 0.75],
                "notes": "Upper bridge waypoint immediately to the right of the yellow quest circle in the underground ruins.",
            },
            "new_kijie_city": {
                "label": "新基捷城传送锚点", "kind": "waypoint", "strategy": "nearest_to_quest_circle", "zoom_clicks": -2,
                "search_region": [0.06, 0.10, 0.73, 0.90],
                "notes": "Zooms out if needed to locate the waypoint near the 新基捷城 quest marker.",
            },
            "nearest_statue_heal": {
                "label": "最近七天神像（回血复活）", "kind": "statue", "strategy": "nearest_statue_or_waypoint", "zoom_clicks": -3,
                "search_region": [0.06, 0.10, 0.73, 0.90],
                "notes": "Finds a Statue of The Seven icon (or nearest major landmark statue) to heal/revive party members.",
            },
        }
        for key, values in expected.items():
            for field, value in values.items():
                with self.subTest(profile=key, field=field):
                    self.assertEqual(profiles[key][field], value)
        self.assertEqual(profiles, self.registry.profiles)


if __name__ == "__main__":
    unittest.main()
