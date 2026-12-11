"""Standalone, six-stage coordinate teleport navigation.

Only the actuator performs input. Captures, detectors, coordinate transforms and
OCR/localization services can all be injected for offline use. The coordinate and
vision modules are loaded lazily, so importing this module never initializes OCR
or requires a map atlas (and has no BGI runtime dependency).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import importlib
import math
from pathlib import Path
import time
from typing import Any

from .observation import inspect_hud
from .teleport_tool import (
    CLOSE_SIDEBAR_XY,
    DEFAULT_WAYPOINTS_PATH,
    TRANSFER_BTN_XY,
    ZOOM_IN_XY,
    ZOOM_OUT_XY,
    detect_offscreen_quest_badge,
    detect_popup_waypoint_rows,
    detect_quest_badges,
    detect_quest_circle,
    detect_quest_layer_badge,
    detect_transfer_button,
    detect_waypoints,
    is_map_open,
)

REGION_SWITCH_BTN_XY = (0.960, 0.942)
SURFACE_LAYER_BTN_XY = (0.958, 0.435)
QUEST_PROXIMITY_RADIUS = 0.065
ICON_SNAP_RADIUS = 0.055


def _value(obj: Any, name: str, default=None):
    """Support both the shared dataclasses and small dict-based test doubles."""
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _xy(value, *, normalized=False):
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if normalized and not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    return x, y


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class _Run:
    actuator: Any
    capture_fn: Any
    out_dir: Any = None
    prefix: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)
    frame: Any = None
    pan_steps: int = 0
    clicked_xy: list[float] | None = None
    quest_layer_clicked: bool = False

    def capture(self, tag):
        self.frame = self.capture_fn()
        self.save(tag)
        return self.frame

    def save(self, tag):
        if self.out_dir is None:
            return
        # Optional diagnostic artifacts must not interrupt a teleport or arrival check.
        try:
            directory = Path(self.out_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self.frame.save(directory / f"{self.prefix}tp-{tag}.jpg", quality=86)
        except (OSError, ValueError, AttributeError):
            pass

    def sleep(self, seconds):
        sleeper = getattr(self.actuator, "_sleep_guarded", None)
        (sleeper if callable(sleeper) else time.sleep)(seconds)

    def click(self, xy):
        self.actuator.execute({"kind": "click_client", "x": float(xy[0]),
                               "y": float(xy[1]), "button": "left"})

    def key(self, key, hold_ms=120):
        self.actuator.execute({"kind": "key_tap", "key": key, "hold_ms": hold_ms})

    def drag(self, start, end):
        self.actuator.execute({"kind": "drag_client", "x1": float(start[0]),
                               "y1": float(start[1]), "x2": float(end[0]),
                               "y2": float(end[1]), "duration_ms": 380})
        self.pan_steps += 1
        self.sleep(0.45)


@dataclass
class _Navigation:
    ok: bool
    source: str
    predicted_screen_xy: tuple[float, float] | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""


class CoordinateTeleportNavigator:
    """Resolve a target, pan with visual feedback, and verify arrival in the world.

    ``capture_fn`` is a zero-argument callable returning a PIL-compatible image.
    Detector overrides receive that image, exactly like the existing teleport
    helpers. ``zoom_clicks_needed`` may also be overridden for calibrated clients.
    Normalized coordinates are passed unchanged to ``click_client``/``drag_client``.
    """

    def __init__(self, *, registry=None, localizer=None, region_ocr=None, coord_space=None,
                 profiles_path=None, detector_overrides: dict | None = None):
        self.registry = registry
        self.localizer = localizer
        self.region_ocr = region_ocr
        self.coord_space = coord_space
        self.profiles_path = profiles_path
        self.detectors = {
            "is_map_open": is_map_open,
            "detect_waypoints": detect_waypoints,
            "detect_popup_waypoint_rows": detect_popup_waypoint_rows,
            "detect_transfer_button": detect_transfer_button,
            "detect_quest_circle": detect_quest_circle,
            "detect_offscreen_quest_badge": detect_offscreen_quest_badge,
            "detect_quest_layer_badge": detect_quest_layer_badge,
            "detect_quest_badges": lambda frame: detect_quest_badges(frame, screen="map"),
            "inspect_hud": inspect_hud,
        }
        self._detector_defaults = dict(self.detectors)
        self.detectors.update(detector_overrides or {})
        self._modules: dict[str, Any] = {}

    def _module(self, name):
        if name not in self._modules:
            try:
                self._modules[name] = importlib.import_module(f"uga.{name}")
            except ImportError:
                self._modules[name] = None
        return self._modules[name]

    def _component(self, name):
        existing = getattr(self, name)
        if existing is not None:
            return existing
        if name == "coord_space":
            # Registries may carry per-map screen/atlas calibration loaded from
            # the profiles file; creating a fresh space would discard it.
            calibrated = _value(self.registry, "coord_space")
            if calibrated is not None:
                self.coord_space = calibrated
                return calibrated
        module_name, class_name = {
            "registry": ("map_coords", "WaypointRegistry"),
            "coord_space": ("map_coords", "MapCoordinateSpace"),
            "localizer": ("map_vision", "BigMapLocalizer"),
            "region_ocr": ("map_vision", "RegionDrawerOCR"),
        }[name]
        module = self._module(module_name)
        if module is None:
            return None
        factory = getattr(module, class_name)
        component = (factory.load(self.profiles_path or DEFAULT_WAYPOINTS_PATH)
                     if name == "registry" else factory())
        setattr(self, name, component)
        return component

    def _vision_detector(self, name, frame):
        detector = self.detectors.get(name)
        if detector is None:
            module = self._module("map_vision")
            detector = getattr(module, name, None) if module is not None else None
        if detector is not None:
            return detector(frame)
        return {"ok": False, "open": False, "reason": f"{name}_unavailable"}

    def _read_panel_text(self, frame) -> str:
        fn = self.detectors.get("read_right_panel_text")
        if fn is None:
            module = self._module("map_vision")
            fn = getattr(module, "read_right_panel_text", None) if module is not None else None
        if fn is None:
            return ""
        try:
            return str(fn(frame) or "")
        except Exception:
            return ""

    def _zoom_clicks(self, current_zoom, target_zoom):
        fn = self.detectors.get("zoom_clicks_needed")
        if fn is None:
            module = self._module("map_vision")
            fn = getattr(module, "zoom_clicks_needed", None) if module is not None else None
        if fn is not None:
            return int(fn(current_zoom, target_zoom))
        # Match the public map_vision convention when that optional module is not
        # installed yet: levels 1..6, 0.65 per click, tolerance 0.35, at most 8 clicks.
        difference = float(target_zoom) - float(current_zoom)
        if abs(difference) <= 0.35:
            return 0
        clicks = max(1, round(abs(difference) / 0.65))
        return min(8, clicks) * (1 if difference > 0 else -1)

    def _ensure_map_open(self, run):
        state = self.detectors["is_map_open"](run.frame)
        run.trace.append({"stage": "ensure_map_open", **state})
        if not state.get("open"):
            run.key("m")
            run.sleep(0.85)
            run.capture("01-map-opened")
            state = self.detectors["is_map_open"](run.frame)
            run.trace.append({"stage": "map_open_check", **state})
        if not state.get("open"):
            return False
        if state.get("has_sidebar"):
            run.click(CLOSE_SIDEBAR_XY)
            run.sleep(0.45)
            run.capture("01-sidebar-closed")
            state = self.detectors["is_map_open"](run.frame)
            run.trace.append({"stage": "sidebar_closed", **state})
        return bool(state.get("open"))

    @staticmethod
    def _region_details(resolved, profile):
        entry = _value(resolved, "region_entry")
        name = (_value(resolved, "region") or profile.get("region")
                or _value(entry, "name") or _value(entry, "region") or _value(entry, "id"))
        aliases = []
        for values in (_value(entry, "aliases", ()), profile.get("region_aliases", ())):
            aliases.extend([values] if isinstance(values, str) else (values or ()))
        return name, tuple(dict.fromkeys(str(alias) for alias in aliases))

    def _close_region_drawer(self, run):
        run.key("esc", hold_ms=80)
        run.sleep(0.2)
        run.capture("02-drawer-closed")
        still_open = self._vision_detector("detect_region_drawer_open", run.frame).get("open")
        if still_open:
            run.click((0.5, 0.5))
            run.sleep(0.2)
            run.capture("02-drawer-center-dismissed")
            still_open = self._vision_detector("detect_region_drawer_open", run.frame).get("open")
        run.trace.append({"stage": "region_drawer_cleanup", "closed": not bool(still_open)})
        return not bool(still_open)

    def _switch_region_and_layer(self, run, resolved, profile):
        name, aliases = self._region_details(resolved, profile)
        mode = _value(resolved, "mode", "profile")
        explicit_region = bool(_value(resolved, "region"))
        switch = bool(name) and (
            explicit_region
            or mode in ("coordinate", "statue")
            or profile.get("switch_region")
            or profile.get("region")
        )
        if switch:
            run.click(REGION_SWITCH_BTN_XY)
            run.sleep(0.55)
            run.capture("02-region-drawer")
            drawer = self._vision_detector("detect_region_drawer_open", run.frame)
            run.trace.append({"stage": "region_drawer", "region": name, **drawer})
            if drawer.get("open"):
                ocr = self._component("region_ocr")
                hit = {"found": False, "reason": "region_ocr_unavailable"}
                if ocr is not None:
                    try:
                        hit = ocr.find_region_click_xy(run.frame, name, aliases=aliases)
                    except Exception as exc:
                        # OCR is optional; its failure must still dismiss the drawer.
                        hit = {"found": False, "reason": f"ocr_failed: {exc}"}
                click_xy = _xy(hit.get("click_xy"), normalized=True)
                if hit.get("found") and click_xy is not None:
                    run.click(click_xy)
                    run.sleep(0.75)
                    run.capture("02-region-selected")
                    self._wait_map_settled(run)
                    run.trace.append({"stage": "region_selected", "region": name,
                                      "matched_text": hit.get("matched_text", ""), "click_xy": list(click_xy)})
                    if self._vision_detector("detect_region_drawer_open", run.frame).get("open"):
                        if not self._close_region_drawer(run):
                            return False
                else:
                    run.trace.append({"stage": "region_not_found", "region": name,
                                      "reason": hit.get("reason", "region_not_in_drawer"),
                                      "candidates": hit.get("candidates", [])})
                    if not self._close_region_drawer(run):
                        return False
        layer = _value(resolved, "layer") or profile.get("layer")
        kind = _value(resolved, "kind") or profile.get("kind", "waypoint")
        # Only toggle the surface-layer mountain button when specifically searching for a Statue of The Seven
        # (or explicitly requested by profile); never randomly toggle layers during nearest_quest!
        if layer == "surface" and (kind == "statue" or profile.get("force_surface_layer")):
            visible = any(hit.get("kind") == "statue" for hit in self.detectors["detect_waypoints"](run.frame))
            if not visible:
                run.click(SURFACE_LAYER_BTN_XY)
                run.sleep(0.55)
                run.capture("02-surface-layer")
                visible = any(hit.get("kind") == "statue" for hit in self.detectors["detect_waypoints"](run.frame))
                run.trace.append({"stage": "surface_layer", "statue_visible": visible})
        run.trace.append({"stage": "switch_region_and_layer", "region": name, "layer": layer})
        return True

    def _normalize_zoom(self, run, resolved, profile):
        target = _value(resolved, "target_zoom")
        if target is None:
            target = profile.get("target_zoom")
        before = self._vision_detector("read_zoom_slider", run.frame)
        valid_before = bool(before.get("ok") and before.get("zoom_level") is not None)
        clicks = (self._zoom_clicks(before["zoom_level"], target) if valid_before and target is not None
                  else int(profile.get("zoom_clicks", 0)) if not valid_before else 0)
        run.trace.append({"stage": "normalize_zoom", "before": before, "target_zoom": target,
                          "clicks": clicks, "profile_fallback": not valid_before})
        for _ in range(abs(clicks)):
            run.click(ZOOM_IN_XY if clicks > 0 else ZOOM_OUT_XY)
            run.sleep(0.25)
        after = before
        if clicks:
            run.capture("03-zoom-normalized")
            self._wait_map_settled(run)
            after = self._vision_detector("read_zoom_slider", run.frame)
            run.trace.append({"stage": "zoom_verified", **after})
        if after.get("ok") and after.get("zoom_level") is not None:
            return float(after["zoom_level"])
        if valid_before and target is not None and clicks:
            return float(target)
        return float(profile.get("zoom_level", target if target is not None else 1.0))

    def _waypoint_hits(self, frame, kind=None, *, popup=False):
        name = "detect_popup_waypoint_rows" if popup else "detect_waypoints"
        hits = []
        for hit in self.detectors[name](frame):
            xy = _xy((hit.get("x"), hit.get("y")), normalized=True)
            if xy is None or (kind and hit.get("kind", "waypoint") != kind):
                continue
            hits.append({**hit, "x": xy[0], "y": xy[1]})
        return hits

    def _rank_visual_candidates(self, frame, target_name, kind, profile, *, proximity_radius=QUEST_PROXIMITY_RADIUS):
        # Never let yellow terrain / quest circles hijack Statue of The Seven selection!
        quest = None if kind == "statue" else _xy(self.detectors["detect_quest_circle"](frame), normalized=True)
        near_quest = (target_name == "nearest_quest" or profile.get("strategy") == "nearest_to_quest_circle")
        # Never blindly pick a random waypoint near screen center when targeting nearest_quest
        # and no quest circle is visible on screen (prevents teleporting to wrong nations!).
        if near_quest and kind != "statue" and quest is None:
            return [], None
        pref_xy = _xy(profile.get("preferred_screen_xy"), normalized=True)
        reference = pref_xy if (kind == "statue" and pref_xy is not None) else (quest or (0.5, 0.5))
        pool = self._waypoint_hits(frame, kind)
        region = profile.get("search_region")
        if region and len(region) == 4:
            pool = [hit for hit in pool if region[0] <= hit["x"] <= region[2]
                    and region[1] <= hit["y"] <= region[3]]
        if near_quest and kind != "statue":
            pool = [hit for hit in pool if _distance((hit["x"], hit["y"]), reference) <= proximity_radius]
        prefer = profile.get("prefer_direction")

        def rank(hit):
            penalty = 0.08 if ((prefer == "right" and hit["x"] < reference[0])
                               or (prefer == "left" and hit["x"] > reference[0])) else 0
            return (_distance((hit["x"], hit["y"]), reference) + penalty, -hit.get("score", 0))

        return sorted(pool, key=rank), quest

    def _try_switch_to_quest_region_drawer(self, run) -> bool:
        """Open the bottom-right region drawer and click whichever region button bears Genshin's blue quest diamond."""
        run.click(REGION_SWITCH_BTN_XY)
        run.sleep(0.55)
        run.capture("04-quest-region-drawer")
        drawer = self._vision_detector("detect_region_drawer_open", run.frame)
        if not drawer.get("open"):
            run.trace.append({"stage": "quest_region_drawer", "open": False})
            return False
        hit = self._vision_detector("find_quest_region_in_drawer", run.frame)
        click_xy = _xy(hit.get("click_xy"), normalized=True)
        run.trace.append({"stage": "quest_region_drawer", "open": True, **hit})
        if hit.get("found") and click_xy is not None:
            run.click(click_xy)
            run.sleep(0.85)
            run.capture("04-quest-region-selected")
            if self._vision_detector("detect_region_drawer_open", run.frame).get("open"):
                self._close_region_drawer(run)
            return True
        self._close_region_drawer(run)
        return False

    def _visual_pan(self, run, target_name, kind, profile, max_pan_steps):
        # A stray map click can open the 标记 pin editor; close it before judging the map.
        if self._pin_editor_open(run):
            self._dismiss_pin_editor(run)
        # Genshin ONLY draws the perimeter quest-compass badge when the tracked quest is OFF-SCREEN!
        # Check it FIRST so false yellow-terrain patches in other nations never block jumping to the quest!
        is_quest_mode = (target_name == "nearest_quest" or profile.get("strategy") == "nearest_to_quest_circle")
        if is_quest_mode and not run.quest_layer_clicked:
            # Tracked quest on another map layer: the top-right dark circle with a blue
            # double-diamond + gold arrow jumps straight to the quest's layer/page.
            quest_now = _xy(self.detectors["detect_quest_circle"](run.frame), normalized=True)
            layer_fn = self.detectors.get("detect_quest_layer_badge")
            layer_xy = _xy(layer_fn(run.frame), normalized=True) if callable(layer_fn) else None
            badges_fn = self.detectors.get("detect_quest_badges")
            if callable(badges_fn):
                try:
                    hits = badges_fn(run.frame) or []
                except Exception:
                    hits = []
                run.trace.append({"stage": "quest_badge_scan",
                                  "hits": [(h.get("x"), h.get("y"), h.get("variant"), h.get("score"))
                                           for h in hits[:4]]})
                layer_hits = [h for h in hits
                              if h.get("variant") == "layers" and float(h.get("score") or 0.0) >= 0.65]
                if layer_hits:
                    layer_xy = _xy((layer_hits[0]["x"], layer_hits[0]["y"]), normalized=True)
            if quest_now is None and layer_xy is not None:
                run.click(layer_xy)
                run.sleep(1.15)
                run.capture("04-quest-layer-jump")
                if self._pin_editor_open(run):
                    self._dismiss_pin_editor(run)
                self._wait_map_settled(run)
                run.quest_layer_clicked = True
                run.trace.append({"stage": "quest_layer_badge_jump", "badge_xy": list(layer_xy)})
                pool, quest = self._rank_visual_candidates(run.frame, target_name, kind, profile)
                run.trace.append({"stage": "visual_after_layer_jump",
                                  "quest_xy": list(quest) if quest else None, "candidates": pool[:5]})
                if pool:
                    return _Navigation(True, "visual", candidates=pool)

        if is_quest_mode:
            quest_visible = _xy(self.detectors["detect_quest_circle"](run.frame), normalized=True) is not None
            badge_fn = self.detectors.get("detect_offscreen_quest_badge")
            badge_xy = None if quest_visible else (
                _xy(badge_fn(run.frame), normalized=True) if callable(badge_fn) else None)
            if badge_xy is not None:
                run.click(badge_xy)
                run.sleep(0.95)
                run.capture("04-quest-badge-jump")
                if self._pin_editor_open(run):
                    self._dismiss_pin_editor(run)
                self._wait_map_settled(run)
                run.trace.append({"stage": "offscreen_quest_badge_jump", "badge_xy": list(badge_xy)})

        pool, quest = self._rank_visual_candidates(run.frame, target_name, kind, profile)
        run.trace.append({"stage": "visual_pan_fallback", "quest_xy": list(quest) if quest else None,
                          "candidates": pool[:5]})
        if pool:
            return _Navigation(True, "visual", candidates=pool)

        # When the quest circle IS visible on screen yet no waypoint passed the tight 0.065 radius,
        # check whether the player's own bright-cyan arrow sits right next to the quest circle
        # (occluding the anchor's white teardrop body, e.g. NodKraiUnderground!). If so, click
        # +0.012 to the RIGHT of the player arrow to avoid the arrow and open the exact anchor!
        if is_quest_mode and quest is not None:
            arrow_xy = None
            try:
                arrow_fn = self.detectors.get("detect_map_player_arrow")
                if arrow_fn is None:
                    tt = self._module("teleport_tool")
                    arrow_fn = getattr(tt, "detect_map_player_arrow", None) if tt is not None else None
                if arrow_fn is not None:
                    arrow_xy = _xy(arrow_fn(run.frame), normalized=True)
            except Exception:
                arrow_xy = None
            if arrow_xy is not None and _distance(arrow_xy, quest) <= 0.065:
                wider, _ = self._rank_visual_candidates(run.frame, target_name, kind, profile, proximity_radius=0.095)
                offset_probe = {
                    "x": round(min(0.73, arrow_xy[0] + 0.012), 4),
                    "y": round(arrow_xy[1], 4),
                    "kind": kind,
                    "score": 0.9,
                    "source": "arrow_right_offset",
                }
                merged = [offset_probe, *wider[:2]]
                run.trace.append({"stage": "quest_arrow_overlap_offset", "quest_xy": list(quest),
                                  "arrow_xy": list(arrow_xy), "candidates": merged[:3]})
                return _Navigation(True, "visual", candidates=merged)

        # If targeting nearest_quest and quest is still not visible on screen, check the region drawer
        # for the nation/sub-map marked with Genshin's glowing tracked-quest diamond!
        if is_quest_mode and quest is None and self._try_switch_to_quest_region_drawer(run):
            badge_fn = self.detectors.get("detect_offscreen_quest_badge")
            badge_xy = _xy(badge_fn(run.frame), normalized=True) if callable(badge_fn) else None
            if badge_xy is not None:
                run.click(badge_xy)
                run.sleep(0.95)
                run.capture("04-quest-badge-jump-post-drawer")
                run.trace.append({"stage": "offscreen_quest_badge_jump", "badge_xy": list(badge_xy)})
            pool, quest = self._rank_visual_candidates(run.frame, target_name, kind, profile)
            run.trace.append({"stage": "visual_after_quest_region", "quest_xy": list(quest) if quest else None,
                              "candidates": pool[:5]})
            if pool:
                return _Navigation(True, "visual", candidates=pool)
        # A bounded four-direction sweep; each drag has normalized span 0.30.
        directions = (("right", (0.35, 0.5), (0.65, 0.5)),
                      ("down", (0.5, 0.35), (0.5, 0.65)),
                      ("left", (0.65, 0.5), (0.35, 0.5)),
                      ("up", (0.5, 0.65), (0.5, 0.35)))
        for direction, start, end in directions[:min(max_pan_steps, 4)]:
            run.drag(start, end)
            run.capture(f"04-spiral-{direction}")
            self._wait_map_settled(run)
            pool, quest = self._rank_visual_candidates(run.frame, target_name, kind, profile)
            run.trace.append({"stage": "spiral_pan", "step": run.pan_steps, "direction": direction,
                              "quest_xy": list(quest) if quest else None, "candidates": pool[:5]})
            if pool:
                return _Navigation(True, "visual", candidates=pool)
        return _Navigation(False, "visual", reason="no_matching_nearby_waypoint")

    def _pan_to_target(self, run, resolved, target_name, kind, profile, map_name, zoom, max_pan_steps):
        target = _xy((_value(resolved, "x"), _value(resolved, "y")))
        localizer = self._component("localizer") if target is not None else None
        atlas = bool(localizer is not None and localizer.has_atlas(map_name))
        if not atlas:
            return self._visual_pan(run, target_name, kind, profile, max_pan_steps)
        space = self._component("coord_space")
        if space is None:
            return _Navigation(False, "coordinate", reason="coordinate_space_unavailable")
        stalls = 0
        # The budget counts physical drags. Localize the final captured frame too,
        # so a target arriving on the very last permitted pan is still selectable.
        while True:
            loc = localizer.localize_big_map(run.frame, map_name=map_name)
            run.trace.append({"stage": "coordinate_localize", "pan_steps": run.pan_steps, **loc})
            center = _xy(loc.get("center_game_xy"))
            if not loc.get("ok") or center is None:
                return _Navigation(False, "coordinate", reason="map_localization_failed")
            plan = space.game_delta_to_screen_drag(target, center, zoom, run.frame.size, map_name=map_name)
            current = _xy(space.game_point_to_screen_xy(target, center, zoom, run.frame.size, map_name=map_name))
            # predicted_screen_xy describes AFTER the proposed drag. Check the
            # current projection before stopping; otherwise the final drag is lost.
            if current is not None and space.is_inside_safe_click_box(*current):
                run.trace.append({"stage": "pan_target_in_safe_box", "predicted_screen_xy": list(current)})
                return _Navigation(True, "coordinate", predicted_screen_xy=current)
            if run.pan_steps >= max_pan_steps:
                return _Navigation(False, "coordinate", reason="max_pan_steps_reached")
            start = _xy(plan.get("start_xy"), normalized=True)
            end = _xy(plan.get("end_xy"), normalized=True)
            if start is None or end is None:
                return _Navigation(False, "coordinate", reason="invalid_drag_plan")
            before = run.frame
            run.drag(start, end)
            run.capture(f"04-pan-{run.pan_steps}")
            odometry = localizer.estimate_pan_delta(before, run.frame)
            run.trace.append({"stage": "pan_odometry", "step": run.pan_steps, **odometry})
            delta = _xy((odometry.get("dx_norm"), odometry.get("dy_norm")))
            stalled = bool(odometry.get("ok") and delta is not None and math.hypot(*delta) <= 0.001)
            stalls = stalls + 1 if stalled else 0
            if stalls >= 2:
                run.trace.append({"stage": "pan_stall_guard", "consecutive_stalls": stalls})
                return _Navigation(False, "coordinate", reason="map_drag_stalled")

    def _pin_editor_open(self, run) -> bool:
        return bool(self.detectors["detect_transfer_button"](run.frame).get("is_pin_editor"))

    def _dismiss_pin_editor(self, run) -> bool:
        """Esc out of the 标记 pin editor. Its 确定 sits exactly on TRANSFER_BTN_XY."""
        run.key("esc", hold_ms=80)
        run.sleep(0.35)
        run.capture("05-pin-dismissed")
        still = self._pin_editor_open(run)
        run.trace.append({"stage": "pin_editor_dismissed", "still_open": still})
        return not still

    def _transfer_ready(self, run) -> bool:
        """Require a visible transfer control and reject custom-pin editor text."""
        run.capture("05-transfer-precheck")
        btn = self.detectors["detect_transfer_button"](run.frame)
        if btn.get("is_pin_editor"):
            self._dismiss_pin_editor(run)
            return False
        if not btn.get("visible"):
            return False
        checker = self.detectors.get("transfer_ocr")
        text = ""
        if callable(checker):
            result = checker(run.frame)
            text = str(result or "") if not isinstance(result, list) else "".join(str(i.get("text") or "") for i in result)
        elif ("detect_transfer_button" not in self._detector_defaults or
              self.detectors["detect_transfer_button"] is not self._detector_defaults["detect_transfer_button"]):
            text = ""
        elif not getattr(self, "_ocr_disabled", False):
            try:
                from .map_vision import windows_native_ocr
                w, h = run.frame.size
                items = windows_native_ocr(run.frame.crop((int(w*.80), int(h*.91), int(w*.96), int(h*.96))), timeout_s=8.0)
                text = "".join(str(it.get("text") or "") for it in items)
            except Exception:
                text = ""
        accepted = "确认" not in text and "标记" not in text and ("传送" in text or not text)
        run.trace.append({"stage": "transfer_precheck", "ocr": text[:40], "recognized": accepted})
        return accepted

    def _wait_map_settled(self, run, *, max_wait=0.75, poll=0.15):
        """Bounded frame-difference check; fake no-sleep actuators remain deterministic."""
        import numpy as np
        previous = np.asarray(run.frame.convert("L").resize((192, 108)), dtype=np.float32)
        for _ in range(max(1, math.ceil(max_wait / poll))):
            run.sleep(poll)
            run.capture("map-settle")
            current = np.asarray(run.frame.convert("L").resize((192, 108)), dtype=np.float32)
            difference = float(np.abs(current - previous).mean())
            if difference < 2.5:
                return run.frame
            previous = current
        return run.frame

    def _select_and_confirm_transfer(self, run, navigation, target_name, kind, profile):
        self._wait_map_settled(run)
        if navigation.source == "coordinate":
            predicted = navigation.predicted_screen_xy
            near = [hit for hit in self._waypoint_hits(run.frame, kind)
                    if _distance((hit["x"], hit["y"]), predicted) <= ICON_SNAP_RADIUS]
            near.sort(key=lambda hit: _distance((hit["x"], hit["y"]), predicted))
            candidates = near[:1] or [{"x": predicted[0], "y": predicted[1], "kind": kind}]
            selection = "icon_snap" if near else "coordinate"
        else:
            candidates, _ = self._rank_visual_candidates(run.frame, target_name, kind, profile)
            if not candidates:
                # The player arrow can occlude an icon; only retain a verified arrow probe.
                candidates = [c for c in navigation.candidates if c.get("source") == "arrow_right_offset"]
            selection = "visual"
        if not candidates:
            return False
        expected_area = str(profile.get("expected_area") or "").strip()
        max_try = 4 if (expected_area and kind == "statue") else 2
        fallback_candidate = None
        for index, candidate in enumerate(candidates[:max_try], 1):
            run.clicked_xy = [candidate["x"], candidate["y"]]
            run.click(run.clicked_xy)
            run.sleep(0.55)
            run.capture(f"05-selected-{index}")
            pin_opened = self._pin_editor_open(run)
            ready = False
            if pin_opened:
                for offset in (-0.006, 0.006):
                    if not self._dismiss_pin_editor(run):
                        break
                    self._wait_map_settled(run)
                    fresh = self._waypoint_hits(run.frame, kind)
                    fresh = [c for c in fresh if _distance((c["x"], c["y"]), (candidate["x"], candidate["y"])) <= .028]
                    if not fresh:
                        break
                    icon = min(fresh, key=lambda c: _distance((c["x"], c["y"]), (candidate["x"], candidate["y"])))
                    run.clicked_xy = [icon["x"], max(0.0, min(1.0, icon["y"] + offset))]
                    run.click(run.clicked_xy)
                    run.sleep(.35)
                    run.capture("05-micro-offset")
                    if not self._pin_editor_open(run):
                        ready = self._transfer_ready(run)
                        break
                if self._pin_editor_open(run):
                    self._dismiss_pin_editor(run)
            else:
                ready = self._transfer_ready(run)
            run.trace.append({"stage": "select_waypoint", "source": selection,
                              "clicked_xy": run.clicked_xy, "transfer_ready": ready})
            if not ready and not self._pin_editor_open(run):
                rows = self._waypoint_hits(run.frame, kind, popup=True)
                if rows:
                    row = rows[0]
                    popup_xy = [min(0.82, row["x"] + 0.05), row["y"]]
                    run.click(popup_xy)
                    run.sleep(0.55)
                    run.capture(f"05-popup-{index}")
                    ready = self._transfer_ready(run)
                    run.trace.append({"stage": "popup_waypoint_selected", "popup_xy": popup_xy,
                                      "kind": row.get("kind"), "transfer_ready": ready})
            if ready:
                if expected_area and len(candidates) > 1:
                    panel_txt = self._read_panel_text(run.frame)
                    run.trace.append({"stage": "panel_area_check", "expected": expected_area, "text": panel_txt})
                    if panel_txt and expected_area not in panel_txt:
                        if fallback_candidate is None:
                            fallback_candidate = candidate
                        # Dismiss the right-side detail panel so east-side candidates (x >= 0.70) aren't covered
                        run.key("esc", hold_ms=80)
                        run.sleep(0.35)
                        continue
                run.click(TRANSFER_BTN_XY)
                run.sleep(0.75)
                run.capture("05-transfer-clicked")
                if self.detectors["is_map_open"](run.frame).get("open") and self._transfer_ready(run):
                    run.key("f")
                    run.trace.append({"stage": "transfer_confirm_f_fallback", "triggered": True})
                return True
        if fallback_candidate is not None:
            run.clicked_xy = [fallback_candidate["x"], fallback_candidate["y"]]
            run.click(run.clicked_xy)
            run.sleep(0.55)
            run.capture("05-fallback-selected")
            if self._transfer_ready(run):
                run.click(TRANSFER_BTN_XY)
                run.sleep(0.75)
                run.capture("05-fallback-transfer-clicked")
                return True
        return False

    def _wait_for_arrival(self, run, timeout):
        deadline = time.monotonic() + timeout
        # A poll-count bound also keeps a no-sleep injected actuator deterministic.
        for attempt in range(math.ceil(timeout / 0.6) + 1):
            hud = self.detectors["inspect_hud"](run.frame)
            map_open = bool(self.detectors["is_map_open"](run.frame).get("open"))
            arrived = bool(hud.get("minimap_present") and hud.get("hp_bar_present") and not map_open)
            run.trace.append({"stage": "arrival_poll", "attempt": attempt,
                              "minimap_present": bool(hud.get("minimap_present")),
                              "hp_bar_present": bool(hud.get("hp_bar_present")), "map_open": map_open})
            if arrived:
                run.save("06-arrived")
                run.trace.append({"stage": "arrival", "arrived_world": True})
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            run.sleep(min(0.6, remaining))
            run.capture(f"06-arrival-{attempt+1}")
        run.trace.append({"stage": "arrival", "arrived_world": False})
        return False

    def execute(self, actuator, capture_fn, *, target_name="nearest_quest", x=None, y=None,
                region=None, map_name=None, kind=None, preferred_screen_xy=None, expected_area=None,
                out_dir=None, step_prefix="", max_pan_steps=8, arrival_timeout_s=15.0,
                close_map_on_fail=True) -> dict[str, Any]:
        """Run the six stages and return a JSON-friendly trace, including failures.

        Actuator/capture exceptions intentionally propagate so foreground guards
        and emergency cancellation retain the caller's normal semantics.
        """
        started = time.monotonic()
        run = _Run(actuator, capture_fn, out_dir, step_prefix)
        mode = "coordinate" if x is not None or y is not None else "profile"
        result_region = region
        map_was_opened = False

        def finish(ok=False, reason=None):
            if (not ok) and close_map_on_fail and map_was_opened and run.frame is not None:
                # Never leave the agent stranded inside the map UI after a failed teleport:
                # press Esc up to twice (in case a sub-panel/drawer consumes the first Esc).
                try:
                    for _esc_try in range(2):
                        if not self.detectors["is_map_open"](run.frame).get("open"):
                            break
                        run.key("esc", hold_ms=80)
                        run.sleep(0.45)
                        run.capture(f"99-fail-map-closed-{_esc_try}")
                    still_open = bool(self.detectors["is_map_open"](run.frame).get("open"))
                    run.trace.append({"stage": "fail_close_map", "closed": not still_open})
                except Exception:
                    pass
            result = {"ok": bool(ok), "tool": "teleport_waypoint", "mode": mode,
                      "target": target_name, "region": result_region, "map_name": map_name or "Teyvat",
                      "clicked_xy": run.clicked_xy, "pan_steps": run.pan_steps,
                      "arrived_world": bool(ok), "elapsed_s": round(time.monotonic() - started, 3),
                      "trace": run.trace}
            if reason:
                result["reason"] = reason
            return result

        try:
            max_pan_steps = max(0, int(max_pan_steps))
            timeout = float(arrival_timeout_s)
            if not math.isfinite(timeout):
                raise ValueError("arrival_timeout_s must be finite")
            timeout = max(0.0, timeout)
            registry = self._component("registry")
            if registry is None:
                raise ValueError("waypoint registry unavailable")
            try:
                resolved = registry.resolve_target(
                    target_name=target_name, x=x, y=y, region=region,
                    map_name=map_name, kind=kind, allow_unregistered_region=True,
                )
            except TypeError:
                resolved = registry.resolve_target(
                    target_name=target_name, x=x, y=y, region=region,
                    map_name=map_name, kind=kind,
                )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            run.trace.append({"stage": "resolve_target", "ok": False, "error": str(exc)})
            return finish(reason="target_resolution_failed")
        profile = dict(_value(resolved, "profile", {}) or {})
        if preferred_screen_xy is not None:
            profile["preferred_screen_xy"] = list(preferred_screen_xy)
        if expected_area:
            profile["expected_area"] = str(expected_area)
        target_name = _value(resolved, "target_name") or target_name
        mode = _value(resolved, "mode") or mode
        map_name = _value(resolved, "map_name") or map_name or "Teyvat"
        kind = _value(resolved, "kind") or kind or profile.get("kind", "waypoint")
        result_region, _ = self._region_details(resolved, profile)
        run.trace.append({"stage": "resolve_target", "ok": True, "mode": mode, "target": target_name,
                          "map_name": map_name, "region": result_region, "kind": kind,
                          "game_xy": [_value(resolved, "x"), _value(resolved, "y")]})
        run.capture("00-start")
        if not self._ensure_map_open(run):
            return finish(reason="map_failed_to_open")
        map_was_opened = True
        if not self._switch_region_and_layer(run, resolved, profile):
            return finish(reason="region_drawer_failed_to_close")
        zoom = self._normalize_zoom(run, resolved, profile)
        navigation = self._pan_to_target(run, resolved, target_name, kind, profile, map_name, zoom, max_pan_steps)
        if not navigation.ok:
            return finish(reason=navigation.reason)
        if not self._select_and_confirm_transfer(run, navigation, target_name, kind, profile):
            return finish(reason="transfer_button_not_visible")
        arrived = self._wait_for_arrival(run, timeout)
        return finish(arrived, None if arrived else "arrival_timeout")
