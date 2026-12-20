"""Standalone game <-> atlas <-> screen geometry and named teleport targets.

Atlas calibration is affine: ``pixel = origin + game * scale * axis_sign``.
The default signs are (-1, -1), matching the game-coordinate convention used
by this registry. Screen projection uses a configurable exponential zoom
curve, independently of atlas resolution, and scales with viewport height.
Seed coordinates and zoom calibration are approximate until measured in game;
all geometry is exact for the supplied calibration. No BGI modules are used.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping
import unicodedata


DEFAULT_WAYPOINTS_PATH = Path(__file__).resolve().parents[1] / "guides" / "waypoints.json"
_MAP_NAMES = ("Teyvat", "Enkanomiya", "ChasmUnderground", "SeaOfBygoneEras", "NodKraiUnderground")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_COORDINATES = re.compile(rf"\s*({_NUMBER})\s*,\s*({_NUMBER})\s*")


def _number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _pair(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError(f"{label} must contain two numbers")
    return _number(value[0], label), _number(value[1], label)


def _normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().casefold().split())


def _zoom(value: Any) -> float:
    result = _number(value, "zoom_level")
    if not 1.0 <= result <= 6.0:
        raise ValueError("zoom_level must be between 1.0 and 6.0")
    return result


@dataclass(frozen=True)
class RegionEntry:
    id: str
    name: str
    aliases: tuple[str, ...]
    map_name: str
    center_xy: tuple[float, float]
    is_underground: bool = False
    default_zoom: float = 3.5
    atlas_file: str | None = None


@dataclass(frozen=True)
class WaypointEntry:
    id: str
    name: str
    x: float
    y: float
    region: str
    map_name: str = "Teyvat"
    kind: str = "waypoint"
    layer: str = "surface"
    tran_x: float = 0.0
    tran_y: float = 0.0
    aliases: tuple[str, ...] = ()
    notes: str = ""
    bgi_id: int | None = None
    area: str | None = None
    preferred_screen_xy: tuple[float, float] | None = None


@dataclass(frozen=True)
class ResolvedTarget:
    mode: str
    target_name: str
    x: float | None
    y: float | None
    region: str | None
    map_name: str
    kind: str
    layer: str
    target_zoom: float
    profile: dict[str, Any]
    point: WaypointEntry | None = None
    region_entry: RegionEntry | None = None


class MapCoordinateSpace:
    """Per-map affine atlas calibration and invertible screen projection.

    ``screen_px_per_game_unit_at_zoom1`` is measured at a 1080-pixel viewport
    height by default. Each zoom level multiplies it by ``zoom_factor_per_level``.
    Atlas resolution and origin never change the physical game-to-screen scale.
    Unregistered map names inherit the constructor defaults.
    """

    def __init__(
        self, spaces: Mapping[str, Mapping[str, Any]] | None = None, *,
        px_per_game_unit: float = 1.0,
        origin_px: tuple[float, float] = (0.0, 0.0),
        axis_sign: tuple[float, float] = (-1.0, -1.0),
        screen_px_per_game_unit_at_zoom1: float = 0.25,
        zoom_factor_per_level: float = 2.0,
        reference_viewport_height: float = 1080.0,
    ) -> None:
        self._defaults = self._calibration(
            px_per_game_unit, origin_px, axis_sign, screen_px_per_game_unit_at_zoom1,
            zoom_factor_per_level, reference_viewport_height,
        )
        self.spaces: dict[str, dict[str, Any]] = {name: dict(self._defaults) for name in _MAP_NAMES}
        for name, config in (spaces or {}).items():
            self.configure(name, **dict(config))

    @staticmethod
    def _calibration(
        px_per_game_unit: float, origin_px: tuple[float, float], axis_sign: tuple[float, float],
        screen_px_per_game_unit_at_zoom1: float, zoom_factor_per_level: float,
        reference_viewport_height: float,
    ) -> dict[str, Any]:
        scale = _number(px_per_game_unit, "px_per_game_unit")
        screen_scale = _number(screen_px_per_game_unit_at_zoom1, "screen_px_per_game_unit_at_zoom1")
        factor = _number(zoom_factor_per_level, "zoom_factor_per_level")
        height = _number(reference_viewport_height, "reference_viewport_height")
        if min(scale, screen_scale, height) <= 0 or factor <= 1:
            raise ValueError("scales and viewport height must be positive; zoom factor must exceed 1")
        signs = _pair(axis_sign, "axis_sign")
        if any(sign not in (-1.0, 1.0) for sign in signs):
            raise ValueError("axis_sign entries must be -1.0 or 1.0")
        return {
            "px_per_game_unit": scale, "origin_px": _pair(origin_px, "origin_px"),
            "axis_sign": signs, "screen_px_per_game_unit_at_zoom1": screen_scale,
            "zoom_factor_per_level": factor, "reference_viewport_height": height,
        }

    def configure(self, map_name: str, **calibration: Any) -> None:
        """Update one map while retaining unspecified constructor defaults."""
        values = dict(self.spaces.get(map_name, self._defaults))
        values.update(calibration)
        self.spaces[map_name] = self._calibration(**values)

    def _space(self, map_name: str) -> dict[str, Any]:
        return self.spaces.get(map_name, self._defaults)

    def game_to_atlas_px(self, x: float, y: float, map_name: str = "Teyvat") -> tuple[float, float]:
        x, y = _pair((x, y), "game coordinates")
        config = self._space(map_name)
        scale = config["px_per_game_unit"]
        ox, oy = config["origin_px"]
        ax, ay = config["axis_sign"]
        return ox + x * scale * ax, oy + y * scale * ay

    def atlas_px_to_game(self, px: float, py: float, map_name: str = "Teyvat") -> tuple[float, float]:
        px, py = _pair((px, py), "atlas pixels")
        config = self._space(map_name)
        scale = config["px_per_game_unit"]
        ox, oy = config["origin_px"]
        ax, ay = config["axis_sign"]
        return (px - ox) / (scale * ax), (py - oy) / (scale * ay)

    def _screen_scale(self, zoom_level: float, viewport_wh: tuple[int, int], map_name: str) -> tuple[float, float, float]:
        width, height = _pair(viewport_wh, "viewport_wh")
        if min(width, height) <= 0:
            raise ValueError("viewport dimensions must be positive")
        config = self._space(map_name)
        scale = (config["screen_px_per_game_unit_at_zoom1"]
                 * config["zoom_factor_per_level"] ** (_zoom(zoom_level) - 1.0)
                 * height / config["reference_viewport_height"])
        return width, height, scale

    def game_point_to_screen_xy(
        self, target_xy: tuple[float, float], center_xy: tuple[float, float], zoom_level: float,
        viewport_wh: tuple[int, int] = (1920, 1080), map_name: str = "Teyvat",
    ) -> tuple[float, float]:
        """Project a game point to normalized screen coordinates, without clipping."""
        tx, ty = self.game_to_atlas_px(*_pair(target_xy, "target_xy"), map_name)
        cx, cy = self.game_to_atlas_px(*_pair(center_xy, "center_xy"), map_name)
        width, height, scale = self._screen_scale(zoom_level, viewport_wh, map_name)
        atlas_scale = self._space(map_name)["px_per_game_unit"]
        return 0.5 + (tx - cx) / atlas_scale * scale / width, 0.5 + (ty - cy) / atlas_scale * scale / height

    def screen_xy_to_game_point(
        self, screen_xy: tuple[float, float], center_xy: tuple[float, float], zoom_level: float,
        viewport_wh: tuple[int, int] = (1920, 1080), map_name: str = "Teyvat",
    ) -> tuple[float, float]:
        """Inverse of game_point_to_screen_xy, including off-screen points."""
        sx, sy = _pair(screen_xy, "screen_xy")
        cx, cy = self.game_to_atlas_px(*_pair(center_xy, "center_xy"), map_name)
        width, height, scale = self._screen_scale(zoom_level, viewport_wh, map_name)
        atlas_scale = self._space(map_name)["px_per_game_unit"]
        return self.atlas_px_to_game(
            cx + (sx - 0.5) * width / scale * atlas_scale,
            cy + (sy - 0.5) * height / scale * atlas_scale, map_name,
        )

    @staticmethod
    def is_inside_safe_click_box(
        sx: float, sy: float, box: tuple[float, float, float, float] = (0.18, 0.16, 0.74, 0.84),
    ) -> bool:
        x1, y1, x2, y2 = (_number(value, "click box") for value in box)
        if x1 > x2 or y1 > y2:
            raise ValueError("click box bounds must be ordered")
        return x1 <= sx <= x2 and y1 <= sy <= y2

    def game_delta_to_screen_drag(
        self, target_xy: tuple[float, float], center_xy: tuple[float, float], zoom_level: float,
        viewport_wh: tuple[int, int] = (1920, 1080), max_drag_frac: float = 0.36,
        map_name: str = "Teyvat",
    ) -> dict[str, Any]:
        """Pull the target toward screen center with bounded, normalized mouse input.

        Map content follows the mouse: a target to the right needs a leftward
        drag. The predicted point therefore equals the old point PLUS the
        actual mouse displacement. Endpoints straddle the viewport center and
        remain inside [0.22, 0.78] on both axes.
        """
        limit = _number(max_drag_frac, "max_drag_frac")
        if limit <= 0:
            raise ValueError("max_drag_frac must be positive")
        sx, sy = self.game_point_to_screen_xy(target_xy, center_xy, zoom_level, viewport_wh, map_name)
        dx, dy = 0.5 - sx, 0.5 - sy
        distance = math.hypot(dx, dy)
        fraction = min(1.0, limit / distance, 0.56 / max(abs(dx), abs(dy))) if distance else 1.0
        dx, dy = dx * fraction, dy * fraction
        start = [min(0.78, max(0.22, 0.5 - dx / 2)), min(0.78, max(0.22, 0.5 - dy / 2))]
        end = [min(0.78, max(0.22, 0.5 + dx / 2)), min(0.78, max(0.22, 0.5 + dy / 2))]
        actual_dx, actual_dy = end[0] - start[0], end[1] - start[1]
        predicted = [sx + actual_dx, sy + actual_dy]
        return {
            "start_xy": start, "end_xy": end,
            "needs_more_drags": math.hypot(predicted[0] - 0.5, predicted[1] - 0.5) > 1e-9,
            "predicted_screen_xy": predicted, "drag_distance_norm": math.hypot(actual_dx, actual_dy),
        }


class WaypointRegistry:
    """Load legacy visual profiles plus v2 regions, points and map calibration."""

    DEFAULT_WAYPOINTS_PATH = DEFAULT_WAYPOINTS_PATH

    def __init__(
        self, regions: Mapping[str, RegionEntry] | None = None,
        points: Mapping[str, WaypointEntry] | None = None,
        profiles: Mapping[str, dict[str, Any]] | None = None,
        coord_space: MapCoordinateSpace | None = None,
    ) -> None:
        self.regions = dict(regions or {})
        self.points = dict(points or {})
        self.profiles = deepcopy(dict(profiles or {}))
        self.coord_space = coord_space or MapCoordinateSpace()

    @classmethod
    def load(cls, path: Path | None = DEFAULT_WAYPOINTS_PATH) -> "WaypointRegistry":
        data = json.loads(Path(path if path is not None else cls.DEFAULT_WAYPOINTS_PATH).read_text(encoding="utf-8"))
        regions = {
            key: RegionEntry(
                id=key, name=value.get("name", key), aliases=tuple(value.get("aliases", ())),
                map_name=value.get("map_name", "Teyvat"), center_xy=_pair(value["center_xy"], f"{key}.center_xy"),
                is_underground=bool(value.get("is_underground", False)), default_zoom=_zoom(value.get("default_zoom", 3.5)),
                atlas_file=value.get("atlas_file"),
            ) for key, value in (data.get("regions") or {}).items()
        }
        points = {
            key: WaypointEntry(
                id=key, name=value.get("name", key), x=_number(value["x"], f"{key}.x"),
                y=_number(value["y"], f"{key}.y"), region=value.get("region", ""),
                map_name=value.get("map_name", "Teyvat"), kind=value.get("kind", "waypoint"),
                layer=value.get("layer", "surface"), tran_x=_number(value.get("tran_x", 0), f"{key}.tran_x"),
                tran_y=_number(value.get("tran_y", 0), f"{key}.tran_y"), aliases=tuple(value.get("aliases", ())),
                notes=value.get("notes", ""),
                bgi_id=int(value["bgi_id"]) if value.get("bgi_id") is not None else None,
                area=str(value["area"]).strip() if value.get("area") else None,
                preferred_screen_xy=_pair(value["preferred_screen_xy"], f"{key}.preferred_screen_xy")
                if value.get("preferred_screen_xy") is not None else None,
            ) for key, value in (data.get("points") or {}).items()
        }
        return cls(regions, points, data.get("waypoints"), MapCoordinateSpace(data.get("coordinate_spaces")))

    def find_region(self, query: str) -> RegionEntry | None:
        q = _normalized(query)
        return next((r for r in self.regions.values()
                     if q and any(q == _normalized(v) for v in (r.id, r.name, *r.aliases))), None)

    def find_point(self, query: str | int) -> WaypointEntry | None:
        q = _normalized(str(query))
        if not q:
            return None
        for p in self.points.values():
            keys = [p.id, p.name, *p.aliases]
            if p.bgi_id is not None:
                keys.append(str(p.bgi_id))
            if any(q == _normalized(v) for v in keys):
                return p
        return None

    def find_nearest_point(
        self, x: float, y: float, *, map_name: str = "Teyvat", kind: str | None = None,
        layer: str | None = None,
    ) -> tuple[WaypointEntry, float] | None:
        x, y = _pair((x, y), "game coordinates")
        candidates = ((p, math.hypot(x - p.x, y - p.y)) for p in self.points.values()
                      if _normalized(p.map_name) == _normalized(map_name)
                      and (kind is None or _normalized(p.kind) == _normalized(kind))
                      and (layer is None or _normalized(p.layer) == _normalized(layer)))
        return min(candidates, key=lambda item: item[1], default=None)

    def find_nearest_region(self, x: float, y: float, *, map_name: str = "Teyvat") -> RegionEntry | None:
        x, y = _pair((x, y), "game coordinates")
        candidates = (r for r in self.regions.values() if _normalized(r.map_name) == _normalized(map_name))
        return min(candidates, key=lambda r: math.hypot(x - r.center_xy[0], y - r.center_xy[1]), default=None)

    def _profile(self, query: str) -> dict[str, Any]:
        q = _normalized(query)
        return next((value for key, value in self.profiles.items()
                     if q and any(q == _normalized(v) for v in (key, value.get("label", ""), *value.get("aliases", ())))), {})

    def _map_name(self, query: str) -> str:
        names = [*self.coord_space.spaces, *(r.map_name for r in self.regions.values()), *(p.map_name for p in self.points.values())]
        return next((name for name in names if _normalized(query) == _normalized(name)), query)

    def resolve_target(
        self, target_name: str | None = None, *, x: float | None = None, y: float | None = None,
        region: str | None = None, map_name: str | None = None, kind: str | None = None,
        allow_unregistered_region: bool = False,
    ) -> ResolvedTarget:
        """Resolve coordinates, named points, or legacy visual profiles.

        Explicit coordinates are never snapped. A point within 150 game units
        contributes metadata, and the nearest map-specific region supplies the
        country/menu hint even when no registered point is nearby.
        When ``allow_unregistered_region`` is True, an unregistered region string
        is preserved as a raw OCR drawer hint instead of raising ValueError.
        """
        if (x is None) != (y is None):
            raise ValueError("x and y must be supplied together")
        explicit_coordinates = x is not None
        raw_region = region.strip() if isinstance(region, str) and region.strip() else None
        explicit_region = self.find_region(raw_region) if raw_region else None
        if raw_region and explicit_region is None and not allow_unregistered_region:
            raise ValueError(f"Unknown map region: {region}")
        name = str(target_name).strip() if target_name is not None else ""
        if x is None and name:
            coordinate_text = unicodedata.normalize("NFKC", name)
            if coordinate_text.startswith("(") and coordinate_text.endswith(")"):
                coordinate_text = coordinate_text[1:-1]
            match = _COORDINATES.fullmatch(coordinate_text)
            if match:
                x, y = float(match[1]), float(match[2])
                explicit_coordinates = True
        if not name and x is None:
            name = "nearest_statue_heal" if kind == "statue" else "nearest_quest"
        profile = deepcopy(self._profile(name))
        point = None
        if x is None:
            point = self.find_point(profile.get("point_id", "")) if profile.get("point_id") else self.find_point(name)
            if point:
                # A guide name, point ID and point alias share one visual profile.
                # Resolve it before computing layer and zoom defaults.
                if not profile:
                    profile = deepcopy(next((p for p in self.profiles.values()
                                             if p.get("point_id") == point.id), {}))
                x, y = point.x, point.y
            elif "x" in profile or "y" in profile:
                if profile.get("x") is None or profile.get("y") is None:
                    raise ValueError(f"Profile {name} must supply both x and y")
                x, y = profile["x"], profile["y"]
            elif not profile:
                raise ValueError(f"Unknown map target: {name}")
        profile_region = self.find_region(profile.get("region", ""))
        resolved_region = explicit_region or (self.find_region(point.region) if point else None) or profile_region
        selected_map = self._map_name(map_name or (point.map_name if point else profile.get("map_name"))
                                      or (resolved_region.map_name if resolved_region else "Teyvat"))
        if x is not None:
            x, y = _pair((x, y), "game coordinates")
            if point is None:
                nearest = self.find_nearest_point(x, y, map_name=selected_map, kind=kind)
                point = nearest[0] if nearest and nearest[1] <= 150.0 else None
            inferred_region = self.find_nearest_region(x, y, map_name=selected_map)
            resolved_region = explicit_region or (inferred_region if explicit_coordinates else resolved_region) or inferred_region
        else:
            y = None
        default_layer = "underground" if resolved_region and resolved_region.is_underground else "surface"
        resolved_kind = kind or (point.kind if point else profile.get("kind", "waypoint"))
        if point is not None:
            if point.area and not profile.get("expected_area"):
                profile["expected_area"] = point.area
            if point.preferred_screen_xy is not None and not profile.get("preferred_screen_xy"):
                profile["preferred_screen_xy"] = list(point.preferred_screen_xy)
            if point.bgi_id is not None:
                profile["bgi_id"] = point.bgi_id
        return ResolvedTarget(
            mode="coordinate" if x is not None else ("statue" if resolved_kind == "statue" else "profile"),
            target_name=name or (point.name if point else f"{x:g},{y:g}"), x=x, y=y,
            region=(
                resolved_region.name
                if resolved_region
                else (raw_region or (point.region if point else profile.get("region")))
            ),
            map_name=selected_map, kind=resolved_kind,
            layer=profile.get("layer", point.layer if point else default_layer),
            target_zoom=_zoom(profile.get("target_zoom", resolved_region.default_zoom if resolved_region else 3.5)),
            profile=profile, point=point, region_entry=resolved_region,
        )
