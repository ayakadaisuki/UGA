"""Read-only geometry checks for the optical-device placement preview.

This module measures pixels only.  It never sends input or registers an action.
``geometry_confirmed`` means only that the 2-D alignment is inside the supplied
pixel tolerance, the visual cue is a blue preview, and both estimates pass a
modest confidence floor; it is never 3-D proof or authorization to confirm.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class _Target:
    center_px: tuple[float, float]
    box_px: tuple[float, float, float, float]
    confidence: float
    source: str


@dataclass(frozen=True)
class _Beam:
    line_px: tuple[float, float, float, float]
    confidence: float
    source: str


def _rgb_array(image: Any) -> np.ndarray:
    """Convert a supplied image to RGB without reading paths or the desktop."""
    if isinstance(image, Image.Image):
        if min(image.size) < 16:
            raise ValueError("image must be at least 16 pixels per side")
        return np.asarray(image.convert("RGB"))
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) < 16:
            raise ValueError("image must be an RGB/RGBA array at least 16 pixels per side")
        if not np.isfinite(image).all():
            raise ValueError("image pixels must be finite")
        arr = image[..., :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr * 255 if arr.max(initial=0) <= 1 else arr, 0, 255)
            else:
                arr = np.clip(arr, 0, 255)
            arr = arr.astype(np.uint8)
        return arr
    raise TypeError("image must be a PIL image or RGB array")



def _finite_pair(value: Any) -> tuple[float, float] | None:
    if isinstance(value, dict):
        value = (value.get("x"), value.get("y"))
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return None
    if any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in value):
        return None
    return float(value[0]), float(value[1])


def _normalize_point(point: tuple[float, float], width: int, height: int) -> tuple[float, float]:
    x, y = point
    # Hints may be normalized or pixel coordinates.  Ambiguous values in [0,1]
    # are intentionally treated as normalized coordinates.
    if 0 <= x <= 1 and 0 <= y <= 1:
        return x * width, y * height
    return x, y


def _box_from_hint(hint: Any, width: int, height: int) -> tuple[float, float, float, float] | None:
    if isinstance(hint, dict):
        hint = hint.get("box") or hint.get("box_px")
    if not isinstance(hint, (tuple, list)) or len(hint) != 4:
        return None
    try:
        vals = tuple(float(x) for x in hint)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in vals):
        return None
    if all(0 <= x <= 1 for x in vals):
        vals = (vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height)
    l, t, r, b = vals
    if not (0 <= l < r <= width and 0 <= t < b <= height):
        return None
    return l, t, r, b


def _target_from_hint(hint: Any, width: int, height: int) -> _Target | None:
    if hint is None:
        return None
    point = _finite_pair(hint)
    if isinstance(hint, dict):
        point = _finite_pair(hint.get("center") or hint.get("center_px") or hint.get("point"))
    box = _box_from_hint(hint, width, height)
    if point is None and box is not None:
        point = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    if point is None:
        return None
    point = _normalize_point(point, width, height)
    if not (0 <= point[0] <= width and 0 <= point[1] <= height):
        return None
    box = box or (max(0, point[0] - .08 * width), max(0, point[1] - .08 * height),
                  min(width, point[0] + .08 * width), min(height, point[1] + .08 * height))
    score = 1.0
    if isinstance(hint, dict) and type(hint.get("confidence")) in (int, float):
        score = max(0.0, min(1.0, float(hint["confidence"])))
    return _Target((float(point[0]), float(point[1])),
                   tuple(float(v) for v in box), float(score), "hint")


def _detect_target(rgb: np.ndarray, blue: np.ndarray,
                   roi: tuple[float, float, float, float]) -> _Target | None:
    """Match the central heart from the archived same-device frame, then fall back.

    The calibrated anchor is a small crop around the crystalline heart, not the
    whole blue machine.  Its matched center is reported directly: no unverified
    socket offset is added.  A weak match is discarded rather than treated as a target.
    """
    height, width = rgb.shape[:2]
    l, t, r, b = (round(roi[0] * width), round(roi[1] * height),
                  round(roi[2] * width), round(roi[3] * height))
    try:
        reference_path = (Path(__file__).resolve().parents[1] /
                          "artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/current_0993000.jpg")
        with Image.open(reference_path) as ref:
            template = np.asarray(ref.convert("L").crop((853, 202, 1005, 349)))
        scene = cv2.cvtColor(rgb[t:b, l:r], cv2.COLOR_RGB2GRAY)
        best = (0.0, None, None)
        for scale in np.geomspace(.30, 1.50, 40):
            tw, th = round(template.shape[1] * scale), round(template.shape[0] * scale)
            if tw < 12 or th < 12 or tw > scene.shape[1] or th > scene.shape[0]:
                continue
            small = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(scene, small, cv2.TM_CCOEFF_NORMED))
            if score > best[0]:
                best = (float(score), (l + loc[0], t + loc[1], tw, th), scale)
        score, match, _ = best
        if match is not None and score >= .48:
            x, y, tw, th = match
            center = (x + tw / 2, y + th / 2)
            conf = max(0.0, min(1.0, (score - .35) / .50))
            return _Target(center, (x, y, x + tw, y + th), conf, "reference_heart_match")
    except (OSError, ValueError, cv2.error):
        pass

    crop = blue[t:b, l:r].astype("uint8")
    n, labels, stats, centers = cv2.connectedComponentsWithStats(crop, 8)
    best_target: _Target | None = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < max(80, width * height * .00008) or w < 8 or h < 8:
            continue
        fill = area / max(1, w * h)
        gx, gy = l + centers[i][0], t + centers[i][1]
        if w / max(1, h) > 8 or h / max(1, w) > 8:
            continue
        proximity = max(0.0, 1.0 - math.hypot((gx - width * .5) / width,
                                               (gy - height * .36) / height) / .55)
        shape = min(1.0, fill / .45) * min(1.0, area / (width * height * .035))
        score = max(0.0, min(.44, .42 * proximity + .58 * shape))
        candidate = _Target((gx, gy), (l + x, t + y, l + x + w, t + y + h), score, "blue_component")
        if best_target is None or candidate.confidence > best_target.confidence:
            best_target = candidate
    return best_target


def _detect_beam(rgb: np.ndarray, target: _Target, roi: tuple[float, float, float, float]) -> _Beam | None:
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # White/cyan beam core: bright, with either cold colour or low saturation.
    cold = ((hsv[..., 0] >= 78) & (hsv[..., 0] <= 125) & (hsv[..., 1] >= 35) & (hsv[..., 2] >= 155))
    white = (hsv[..., 1] <= 75) & (hsv[..., 2] >= 205)
    mask = (cold | white).astype("uint8") * 255
    l, t, r, b = (round(roi[0] * width), round(roi[1] * height),
                  round(roi[2] * width), round(roi[3] * height))
    crop = mask[t:b, l:r]
    edges = cv2.Canny(crop, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=max(20, round(width * .035)),
                            minLineLength=max(50, round(width * .16)), maxLineGap=26)
    if lines is None:
        return None
    tx, ty = target.center_px
    candidates: list[tuple[float, _Beam]] = []
    for row in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in row)
        x1, x2, y1, y2 = x1 + l, x2 + l, y1 + t, y2 + t
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < width * .14:
            continue
        # Normalize orientation to make the endpoint closest to the target useful.
        if math.hypot(x1 - tx, y1 - ty) > math.hypot(x2 - tx, y2 - ty):
            x1, x2, y1, y2 = x2, x1, y2, y1
        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        angle = min(angle, 180 - angle)
        # Reject chassis/architecture edges and remote lines whose extrapolation
        # could manufacture a convincing intersection at the crystal.
        if angle > 25 or min(x1, x2) - tx > width * .20 or tx - max(x1, x2) > width * .20:
            continue
        # Prefer long, near-horizontal rays whose near endpoint is near the crystal.
        endpoint = math.hypot(x1 - tx, y1 - ty)
        horizontal = max(0.0, 1.0 - angle / 42.0)
        near = max(0.0, 1.0 - endpoint / (width * .42))
        length_score = min(1.0, length / (width * .65))
        score = max(0.0, min(1.0, .38 * horizontal + .34 * near + .28 * length_score))
        beam = _Beam((x1, y1, x2, y2), score, "hough_cold_line")
        candidates.append((score, beam))
    return max(candidates, key=lambda x: x[0])[1] if candidates else None


def _beam_from_hint(hint: Any, width: int, height: int) -> _Beam | None:
    score = 1.0
    if isinstance(hint, dict):
        if type(hint.get("confidence")) in (int, float):
            score = max(0.0, min(1.0, float(hint["confidence"])))
        hint = hint.get("line") or hint.get("line_px")
    if not isinstance(hint, (tuple, list)) or len(hint) != 4:
        return None
    try:
        vals = tuple(float(x) for x in hint)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in vals):
        return None
    if all(0 <= x <= 1 for x in vals):
        vals = (vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height)
    x1, y1, x2, y2 = vals
    if not (0 <= x1 <= width and 0 <= x2 <= width and 0 <= y1 <= height and 0 <= y2 <= height):
        return None
    if math.hypot(x2 - x1, y2 - y1) < 1:
        return None
    return _Beam(vals, score, "hint")



def _public_point(point: tuple[float, float], width: int, height: int) -> dict[str, Any]:
    return {"px": [round(point[0], 2), round(point[1], 2)],
            "norm": [round(point[0] / width, 5), round(point[1] / height, 5)]}


def placement_geometry(image: Any, *, target: Any = None, beam: Any = None,
                       roi: tuple[float, float, float, float] = (.10, .07, .92, .78),
                       tolerance_px: float = 24.0) -> dict[str, Any]:
    """Measure 2-D target/beam alignment and report a conservative public result.

    ``target`` and ``beam`` are optional hints (pixel or normalized coordinates),
    useful when a caller has an independently measured local feature.  Automatic
    estimates are deliberately labelled as such.  ``confirmed`` is never a 3-D
    connection claim; an operator must separately witness the device's post-state.
    """
    if type(tolerance_px) not in (int, float) or not math.isfinite(float(tolerance_px)) or tolerance_px <= 0:
        raise ValueError("tolerance_px must be finite and positive")
    if (not isinstance(roi, (tuple, list)) or len(roi) != 4 or
            not all(type(v) in (int, float) and math.isfinite(float(v)) for v in roi) or
            not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
        raise ValueError("roi must be a normalized rectangle")
    rgb = _rgb_array(image)
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = ((hsv[..., 0] >= 78) & (hsv[..., 0] <= 125) & (hsv[..., 1] >= 65) & (hsv[..., 2] >= 90))
    red = ((((hsv[..., 0] <= 10) | (hsv[..., 0] >= 150)) & (hsv[..., 1] >= 85) & (hsv[..., 2] >= 90)))
    l, t, r, b = (round(roi[0] * width), round(roi[1] * height),
                  round(roi[2] * width), round(roi[3] * height))
    if r <= l or b <= t:
        raise ValueError("roi must cover at least one image pixel")
    blue_ratio = float(blue[t:b, l:r].mean())
    red_ratio = float(red[t:b, l:r].mean())
    target_roi = (.30, .08, .70, .62)
    target_obj = _target_from_hint(target, width, height) or _detect_target(rgb, blue, target_roi)
    beam_obj = _beam_from_hint(beam, width, height)
    if beam_obj is None and target_obj is not None:
        beam_obj = _detect_beam(rgb, target_obj, tuple(float(x) for x in roi))

    device_l, device_t = round(.30 * width), round(.08 * height)
    device_r, device_b = round(.70 * width), round(.62 * height)
    device_blue_ratio = float(blue[device_t:device_b, device_l:device_r].mean())
    device_red_ratio = float(red[device_t:device_b, device_l:device_r].mean())
    # The temporary-blueprint palette carries a small yellow "临时" tag in its
    # upper-right card. The ordinary HUD after placement removes that card; blue
    # crystal pixels alone must not be mistaken for a temporary preview.
    card_y0, card_y1 = round(.10 * height), round(.25 * height)
    card_x0 = round(.70 * width)
    yellow = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 40) &
              (hsv[..., 1] > 100) & (hsv[..., 2] > 150))
    preview_tag_ratio = float(yellow[card_y0:card_y1, card_x0:].mean())
    if device_red_ratio >= .012:
        visual_state, state_conf = "red_invalid", min(1.0, .62 + device_red_ratio * 6)
    elif device_blue_ratio >= .018 and preview_tag_ratio >= .002:
        visual_state, state_conf = "blue_preview", min(1.0, .64 + device_blue_ratio * 1.8)
    elif device_blue_ratio >= .018:
        visual_state, state_conf = "placed_unverified", min(1.0, .58 + device_blue_ratio * 1.8)
    else:
        visual_state, state_conf = "unclassified", 0.0

    offset_x = offset_y = None
    error_px = None
    within = False
    beam_point = None
    if target_obj is not None and beam_obj is not None:
        x1, y1, x2, y2 = beam_obj.line_px
        if abs(x2 - x1) >= 1:
            bx = target_obj.center_px[0]
            by = y1 + (y2 - y1) * (bx - x1) / (x2 - x1)
        else:
            bx, by = x1, (y1 + y2) / 2
        beam_point = (bx, by)
        offset_x = bx - target_obj.center_px[0]
        offset_y = by - target_obj.center_px[1]
        error_px = math.hypot(offset_x, offset_y)
        within = error_px <= float(tolerance_px)

    geometry_conf = min(target_obj.confidence if target_obj else 0.0,
                        beam_obj.confidence if beam_obj else 0.0)
    advice = "remeasure_visual_state"
    if visual_state == "red_invalid":
        advice = "red_invalid_do_not_confirm"
    elif visual_state == "placed_unverified":
        advice = "placed_unverified_reobserve_downstream_evidence"
    elif visual_state == "blue_preview" and offset_y is not None:
        if abs(offset_y) <= tolerance_px:
            advice = "2d_alignment_candidate_remeasure_not_3d_proof"
        elif offset_y > 0:
            advice = "beam_below_target_remeasure_after_small_trial"
        else:
            advice = "beam_above_target_remeasure_after_small_trial"
    elif visual_state == "blue_preview":
        advice = "blue_preview_geometry_unknown_remeasure"
    return {
        "schema_version": 1,
        "visual_state": visual_state,
        "state_confidence": round(float(state_conf), 4),
        "target": ({"center": _public_point(target_obj.center_px, width, height),
                     "box_px": [round(v, 2) for v in target_obj.box_px],
                     "confidence": round(target_obj.confidence, 4), "source": target_obj.source}
                    if target_obj else None),
        "beam": ({"line_px": [round(v, 2) for v in beam_obj.line_px],
                   "confidence": round(beam_obj.confidence, 4), "source": beam_obj.source,
                   "at_target": _public_point(beam_point, width, height) if beam_point else None}
                  if beam_obj else None),
        "offset_px": ([round(offset_x, 2), round(offset_y, 2)] if offset_x is not None else None),
        "vertical_error_px": round(offset_y, 2) if offset_y is not None else None,
        "error_px": round(error_px, 2) if error_px is not None else None,
        "tolerance_px": float(tolerance_px),
        "within_tolerance": bool(within),
        "geometry_confidence": round(float(geometry_conf), 4),
        "geometry_confirmed": bool(within and geometry_conf >= .45 and visual_state == "blue_preview"),
        "confirmed_3d": False,
        "placement_authorized": False,
        "requires_post_state_evidence": True,
        "advice": advice,
        "blue_ratio": round(blue_ratio, 5),
        "red_ratio": round(red_ratio, 5),
    }


__all__ = ["placement_geometry"]


def _self_check() -> None:
    """Keep accidental dataclass/typing changes visible to local developers."""
    assert callable(placement_geometry)


if __name__ == "__main__":
    _self_check()
