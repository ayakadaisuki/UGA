"""Programmatic player posture and world-state recognition.

``state`` preserves the V1 vocabulary; ``physical_state`` carries the newer
physical/UI substate for consumers that need to distinguish flight modes.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .observation import inspect_hud
from .teleport_tool import is_map_open


def _white_ratio(rgb: np.ndarray, box: tuple[float, float, float, float]) -> float:
    h, w, _ = rgb.shape
    x1, y1 = int(w * box[0]), int(h * box[1])
    x2, y2 = int(w * box[2]), int(h * box[3])
    roi = rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    return float(((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 45)).mean())


def _with_state(result: dict[str, Any], physical: str, *, forced: bool = False) -> dict[str, Any]:
    result.update(
        physical_state=physical,
        is_gliding=physical in {"gliding_voluntary", "gliding_forced"},
        is_grounded=physical == "on_ground",
        is_airborne=physical in {"airborne_rising", "falling", "gliding_voluntary", "gliding_forced"},
        forced_launch=forced,
        glide_origin="environmental_mechanism" if forced else None,
    )
    result.setdefault("stamina_level", result.get("signals", {}).get("stamina_level", "unknown"))
    result.setdefault("stamina_ratio", result.get("signals", {}).get("stamina_ratio"))
    result.setdefault("stamina_visible", result.get("signals", {}).get("stamina_visible", False))
    return result


@lru_cache(maxsize=1)
def _flight_refs() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "artifacts/follow-validation-20261210/flight-reference/hud.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _flight_signals(image: Image.Image, rgb: np.ndarray, *, fast_mode: bool) -> dict[str, Any]:
    if not fast_mode:
        return {}
    from .follow_flight import flight_hud
    refs = _flight_refs()
    # flight_hud performs the three bounded HUD matches once and shares its scores.
    stamina = _stamina_status(rgb)
    flight = flight_hud(image, refs, stamina_visible=stamina["visible"] )
    scores = {key: flight[key] for key in ("person", "space", "climb_x")}
    return {
        "flight_scores": scores,
        "flight_gliding": bool(flight["gliding"]),
        "flight_climbing": bool(flight["climbing"]),
        "stamina_visible": bool(stamina["visible"] or flight["stamina_visible"]),
        "stamina_level": stamina["level"],
        "stamina_ratio": stamina["ratio"],
    }


def _stamina_status(rgb: np.ndarray) -> dict[str, Any]:
    """Estimate the colored stamina arc fraction; unknown when no arc is visible."""
    h, w = rgb.shape[:2]
    roi = rgb[int(h * .34):int(h * .81), int(w * .523):int(w * .617)]
    if roi.size == 0:
        return {"visible": False, "ratio": None, "level": "unknown"}
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, np.array([12, 135, 155], np.uint8), np.array([42, 255, 255], np.uint8))
    red = cv2.inRange(hsv, np.array([0, 120, 100], np.uint8), np.array([10, 255, 255], np.uint8))
    red |= cv2.inRange(hsv, np.array([170, 120, 100], np.uint8), np.array([179, 255, 255], np.uint8))
    yellow_count, red_count = int(cv2.countNonZero(yellow)), int(cv2.countNonZero(red))
    # The existing yellow arc detector is a visibility cue, not a calibrated ratio.
    # Keep level unknown unless a visible arc is sufficiently populated to support a
    # conservative low/critical estimate; never infer depletion from an absent arc.
    red_visible = red_count >= max(12, roi.shape[0] // 24)
    visible = yellow_count >= max(8, roi.size // 1400) or red_visible
    ratio = None
    level = "unknown"
    if red_visible and yellow_count < roi.size * .008:
        level = "critical"
        ratio = 0.0
    elif visible and yellow_count:
        ratio = min(1.0, yellow_count / max(1.0, roi.size * .035))
        level = "low" if ratio < .20 else "normal"
    return {"visible": visible, "ratio": round(ratio, 3) if ratio is not None else None, "level": level}


@dataclass
class PlayerStateContext:
    """Temporal evidence shared between consecutive frame classifications."""
    previous_thumbnail: np.ndarray | None = None
    previous_time: float | None = None
    last_active_jump_time: float | None = None
    last_active_space_time: float | None = None
    previous_physical_state: str | None = None
    rising_since: float | None = None
    falling_frames: int = 0

    def mark_active(self, kind: str = "space", timestamp: float | None = None) -> None:
        timestamp = time.monotonic() if timestamp is None else timestamp
        if kind in {"jump", "jump_glide"}:
            self.last_active_jump_time = timestamp
        if kind in {"space", "jump", "jump_glide"}:
            self.last_active_space_time = timestamp


def get_physical_state(pstate: dict[str, Any] | Any) -> str | None:
    if isinstance(pstate, dict):
        return pstate.get("physical_state") or ("gliding_voluntary" if pstate.get("state") == "gliding" else pstate.get("state"))
    return getattr(pstate, "physical_state", None) or getattr(pstate, "state", None)


def is_gliding_state(pstate: dict[str, Any] | Any) -> bool:
    return get_physical_state(pstate) in {"gliding", "gliding_voluntary", "gliding_forced"} or (
        isinstance(pstate, dict) and bool(pstate.get("is_gliding")))


def _temporal_state(image: Image.Image, rgb: np.ndarray, physical: str,
                    context: PlayerStateContext | None) -> tuple[str, bool]:
    if context is None:
        return physical, False
    timestamp = time.monotonic()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tiny = cv2.resize(gray, (80, 45), interpolation=cv2.INTER_AREA)
    prior = context.previous_thumbnail
    delta = 0.0
    vertical = 0.0
    if prior is not None and prior.shape == tiny.shape:
        delta = float(cv2.absdiff(prior, tiny).mean())
        # Coarse phase correlation is a cheap vertical motion cue, deliberately
        # ignored below a conservative threshold to avoid scene/camera noise.
        shift, response = cv2.phaseCorrelate(prior.astype(np.float32), tiny.astype(np.float32))
        vertical = float(shift[1]) if response > .12 else 0.0
    previous, previous_time = context.previous_physical_state, context.previous_time
    if physical == "on_ground" and prior is not None and delta > 9.0:
        if vertical < -0.7:
            physical = "airborne_rising"
        elif vertical > 0.7:
            physical = "falling"
    if physical == "airborne_rising" and context.rising_since is None:
        context.rising_since = timestamp
    if physical == "falling":
        context.falling_frames += 1
    else:
        context.falling_frames = 0
    forced = False
    recent_active = any(t is not None and 0 <= timestamp - t <= .4
                        for t in (context.last_active_jump_time, context.last_active_space_time))
    if previous == "on_ground" and timestamp - (previous_time or timestamp) <= .4 and not recent_active \
            and physical == "airborne_rising":
        forced = True
    elif previous == "on_ground" and timestamp - (previous_time or timestamp) <= .4 and not recent_active \
            and physical == "gliding_voluntary":
        physical, forced = "gliding_forced", True
    elif (previous == "airborne_rising" and physical == "gliding_voluntary" and not recent_active):
        physical, forced = "gliding_forced", True
    elif physical == "gliding_voluntary" and previous in {"airborne_rising", "falling", "on_ground"} and not recent_active:
        forced = True
        physical = "gliding_forced"
    if physical not in {"airborne_rising", "falling"}:
        context.rising_since = None
    context.previous_thumbnail = tiny
    context.previous_time = timestamp
    context.previous_physical_state = physical
    return physical, forced


def _build_mode_signal(rgb: np.ndarray) -> bool:
    """Construction-mode witness combining HUD tray + absent E-skill + central preview."""
    h, w = rgb.shape[:2]
    # In normal overworld gameplay the E-skill keycap is present at bottom-right
    # and the top-right construction blueprint tray is absent.
    e_cap = rgb[int(.942*h):int(.978*h), int(.868*w):int(.898*w)]
    if e_cap.size > 0:
        e_white = float(((e_cap[..., 0] > 200) & (e_cap[..., 1] > 200) & (e_cap[..., 2] > 200)).mean())
        if e_white >= .08:
            return False
    tray = rgb[int(.13*h):int(.22*h), int(.72*w):int(.98*w)]
    if tray.size == 0 or float((tray.mean(axis=2) > 155).mean()) < .30:
        return False
    roi = rgb[int(.16*h):int(.72*h), int(.25*w):int(.75*w)]
    if roi.size == 0:
        return False
    roi = cv2.resize(roi, (320, 200), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    saturated = (hsv[..., 1] > 110) & (hsv[..., 2] > 115)
    cyan = saturated & (hsv[..., 0] >= 78) & (hsv[..., 0] <= 110)
    red = saturated & ((hsv[..., 0] <= 8) | (hsv[..., 0] >= 172))
    colored_fraction = float((cyan | red).mean())
    center = cv2.resize(rgb[int(.20*h):int(.75*h), int(.35*w):int(.65*w)], (240, 180),
                        interpolation=cv2.INTER_AREA)
    center_hsv = cv2.cvtColor(center, cv2.COLOR_RGB2HSV)
    center_red = ((center_hsv[..., 1] > 100) & (center_hsv[..., 2] > 100)
                  & ((center_hsv[..., 0] < 10) | (center_hsv[..., 0] > 170)))
    red_preview = float(center_red.mean()) > .003 and float(cyan.mean()) > .05
    return (colored_fraction > .20 and float(cyan.mean()) > .10) or red_preview


def _combat_signal(rgb: np.ndarray) -> bool:
    """Require a long, continuous red enemy health bar at the top-center."""
    h, w = rgb.shape[:2]
    roi = rgb[int(.045*h):int(.12*h), int(.30*w):int(.70*w)]
    if roi.size == 0:
        return False
    r, g, b = (roi[..., i].astype(np.int16) for i in range(3))
    red = (r > 165) & (r - g > 75) & (r - b > 60)
    columns = red.mean(axis=0)
    active = columns > .055
    padded = np.pad(active.astype(np.int8), (1, 1))
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    longest = int((ends - starts).max()) if len(starts) else 0
    return longest >= roi.shape[1] * .38 and int(active.sum()) >= roi.shape[1] * .42


def _base_state(image: Image.Image, *, hud: dict, rgb: np.ndarray, fast_mode: bool = False) -> dict[str, Any]:
    combat = _combat_signal(rgb)
    if not hud.get("hp_bar_present"): 
        h, w, _ = rgb.shape
        roi = rgb[int(h * .945):int(h * .99), int(w * .925):int(w * .985)]
        pill = 0.0
        if roi.size:
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
            pill = float(((hsv_roi[:, :, 2] >= 200) & (hsv_roi[:, :, 1] <= 45)).mean())
        if pill >= .22 and not combat:
            return _with_state({"state": "device_aim", "label_zh": "机关瞄准视角", "map_info": {"open": False},
                "party_health": {"in_world": False, "dead_slots": [], "needs_heal": False},
                "signals": {"space_pill": round(pill, 3)}, "guidance": "当前为机关瞄准视角。"}, "device_aim")

    m_info = ({"open": False} if fast_mode and (hud.get("hp_bar_present") or combat)
              else is_map_open(image, hud=hud, rgb=rgb))
    if m_info.get("open") and not combat:
        return _with_state({"state": "map", "label_zh": "地图界面", "map_info": m_info,
            "party_health": {"in_world": False, "dead_slots": [], "needs_heal": False}, "signals": {}, "guidance": "当前为地图界面。"}, "map")
    if not hud.get("hp_bar_present") and combat:
        return _with_state({"state": "combat_active", "label_zh": "战斗中", "map_info": m_info,
            "party_health": None, "signals": {"enemy_health_bar": True},
            "guidance": "检测到持续敌方红色生命条，处于战斗状态。"}, "combat_active")
    if not hud.get("hp_bar_present"):
        h, w = rgb.shape[:2]
        dialog_roi = rgb[int(.68*h):int(.90*h), int(.20*w):int(.80*w)]
        dialog_white = float((dialog_roi.min(axis=2) >= 195).mean()) if dialog_roi.size else 0.0
        dialog = not fast_mode and (bool(hud.get("f_prompt_visible")) or dialog_white > .035)
        physical = "dialog_or_confirm" if dialog else "ui_or_cutscene"
        return _with_state({"state": "ui_or_cutscene", "label_zh": "弹窗/菜单/过场", "map_info": m_info,
            "party_health": {"in_world": False, "dead_slots": [], "needs_heal": False}, "signals": {},
            "guidance": "当前非大世界操控画面，请先识别界面状态。"}, physical)

    x_cap = _white_ratio(rgb, (.828, .948, .850, .978))
    x_icon = _white_ratio(rgb, (.822, .892, .854, .945))
    space_cap_r = _white_ratio(rgb, (.903, .948, .912, .978))
    q_cap = _white_ratio(rgb, (.936, .948, .956, .978))
    signals = {"x_cap": round(x_cap, 3), "x_icon": round(x_icon, 3),
               "space_cap_r": round(space_cap_r, 3), "q_cap": round(q_cap, 3)}
    flight = _flight_signals(image, rgb, fast_mode=fast_mode)
    signals.update(flight)
    if _build_mode_signal(rgb) and not flight.get("flight_gliding") and not (space_cap_r >= .25 and q_cap < .15):
        state, label, guidance, physical = "build_mode", "建造模式", "建造模式已确认；仅执行受限建造动作。", "build_mode"
    elif flight.get("flight_climbing") or (x_cap >= .25 and space_cap_r >= .25 and q_cap < .15):
        state, label, guidance, physical = "climbing", "攀爬中(贴墙)", (
            "程序精确识别角色当前为「攀爬中(贴墙)」！严禁误判为滑翔、严禁输出 glide_steer 或 jump_glide！"
            "若需脱离墙面，请先 key_tap(key=\"x\",ms=80) 松手落地，再 look(dx=550,dy=0) 转视角环顾找路！"
        ), "climbing"
    elif flight.get("flight_gliding") or (x_cap < .15 and space_cap_r >= .25 and q_cap < .15):
        state, label, guidance, physical = "gliding", "滑翔中(空中)", "程序精确识别角色当前为「滑翔中(空中)」，可用 glide_steer 调整方向，或按一次 space 落地。", "gliding_voluntary"
    elif combat:
        state, label, guidance, physical = "combat_active", "战斗中", "识别到敌方生命条，处于战斗状态。", "combat_active"
    elif q_cap >= .15 and x_cap < .15:
        state, label, guidance, physical = "on_ground", "地面正常", "程序识别为地面正常（非攀爬、非滑翔），严禁在地面输出 glide_steer！请使用 walk / look / jump_glide 移动。", "on_ground"
    else:
        state, label, guidance, physical = "on_ground", "大世界操控", "当前处于大世界操控状态。", "on_ground"
    physical = "climbing" if physical == "climbing" else ("gliding_voluntary" if physical == "gliding_voluntary" else physical)
    return _with_state({"state": state, "label_zh": label, "map_info": m_info,
        "party_health": None, "signals": signals, "guidance": guidance,
        "stamina_level": flight.get("stamina_level", "unknown"),
        "stamina_ratio": flight.get("stamina_ratio"),
        "stamina_visible": flight.get("stamina_visible", False)}, physical)


def detect_player_state(image: Image.Image, *, hud: dict | None = None, rgb: np.ndarray | None = None,
                        prev_rgb: np.ndarray | None = None, context: PlayerStateContext | None = None,
                        fast_mode: bool = False) -> dict[str, Any]:
    """Classify posture and UI; preserve the V1 ``state`` field exactly.

    Fast mode deliberately skips OCR-capable HUD inspection when HUD is supplied;
    without supplied HUD it only uses pixel-only inspection fields and never reads
    the ``[F]`` interaction text.
    """
    rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
    if hud is None:
        hud = inspect_hud(image, fast_mode=fast_mode)
        if fast_mode:
            hud = dict(hud)
            hud.pop("f_prompt_text", None)
    result = _base_state(image, hud=hud, rgb=rgb, fast_mode=fast_mode)
    if context is not None and result.get("party_health") is None:
        physical, forced = _temporal_state(image, rgb, get_physical_state(result) or "on_ground", context)
        _with_state(result, physical, forced=forced)
        if physical in {"airborne_rising", "falling"}:
            result["state"] = physical
            result["label_zh"] = "上升滞空" if physical == "airborne_rising" else "自由下坠"
        if physical in {"gliding_voluntary", "gliding_forced"}:
            result["state"] = "gliding"
    return result
