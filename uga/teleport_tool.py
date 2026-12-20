"""Standalone vision-driven auto-teleport tool for UGA (BGI-inspired, zero BGI runtime dependency).

Implements a tool-first map teleport pipeline that Qwen4 can call directly:
- ``teleport_waypoint(target="nearest_quest" | "<profile_id>")``
- ``teleport_statue_heal()``

Pipeline:
1. Detect if the map is already open; if not, press ``M`` and wait for map UI.
2. Optionally zoom in/out using the left-side zoom slider controls.
3. Detect the yellow quest circle and white teardrop teleport waypoints (or Statue of The Seven icons)
   via OpenCV HSV/contour analysis + local guide feature rules (``guides/waypoints.json``).
4. Click the selected waypoint, handle stacked selection popups if present, detect & click
   the bottom-right ``传送`` button, and wait cleanly until world HUD returns.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .observation import capture_window, inspect_hud
from .windows import WindowRef, WindowsDesktop

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WAYPOINTS_PATH = ROOT / "guides" / "waypoints.json"

# Normalized UI coordinates on 16:9 Genshin Impact map screen
ZOOM_IN_XY = (0.025, 0.405)
ZOOM_OUT_XY = (0.025, 0.590)
TRANSFER_BTN_XY = (0.875, 0.935)
CLOSE_SIDEBAR_XY = (0.976, 0.036)


def load_waypoint_profiles(path: Path = DEFAULT_WAYPOINTS_PATH) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("waypoints") or {})


def is_map_open(image: Image.Image, *, hud: dict | None = None, rgb: np.ndarray | None = None) -> dict[str, Any]:
    """Detect whether the Genshin Impact full-screen map is currently open."""
    hud = hud if hud is not None else inspect_hud(image)
    if hud.get("minimap_present") and hud.get("hp_bar_present"):
        return {"open": False, "reason": "world_hud_visible"}

    rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Left-side vertical zoom bar (x=0.014..0.038, y=0.39..0.61) has +/- icons & diamond (can be dimmer on underground maps)
    zx1, zx2 = int(w * 0.014), int(w * 0.038)
    zy1, zy2 = int(h * 0.39), int(h * 0.61)
    zoom_roi = gray[zy1:zy2, zx1:zx2]
    zoom_bright = float((zoom_roi > 145).mean()) if zoom_roi.size else 0.0

    # Top-right area (resin / close X or yellow quest sidebar header)
    tr_roi = rgb[int(h * 0.01):int(h * 0.07), int(w * 0.74):int(w * 0.99)]
    hsv_tr = cv2.cvtColor(tr_roi, cv2.COLOR_RGB2HSV) if tr_roi.size else np.zeros((1, 1, 3), dtype=np.uint8)
    yellow_sidebar = float(((hsv_tr[:, :, 0] >= 16) & (hsv_tr[:, :, 0] <= 32) & (hsv_tr[:, :, 1] >= 120) & (hsv_tr[:, :, 2] >= 140)).mean())

    # On clean dark underground maps, also confirm via detected waypoint icons when HP bar is absent
    wp_count = 0
    if not hud.get("hp_bar_present"):
        wp_count = len(detect_waypoints(image, hud=hud, rgb=rgb))

    open_flag = (not hud.get("hp_bar_present")) and (zoom_bright >= 0.012 or yellow_sidebar >= 0.25 or wp_count >= 2)
    return {
        "open": bool(open_flag),
        "zoom_bright": round(zoom_bright, 4),
        "yellow_sidebar": round(yellow_sidebar, 4),
        "wp_count": wp_count,
        "has_sidebar": bool(yellow_sidebar >= 0.25),
    }


def detect_quest_circle(image: Image.Image, search_region: tuple[float, float, float, float] = (0.06, 0.08, 0.73, 0.90)) -> tuple[float, float] | None:
    """Locate the normalized (x, y) center of the yellow/gold tracked quest circle on the map."""
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    x1, y1, x2, y2 = int(w * search_region[0]), int(h * search_region[1]), int(w * search_region[2]), int(h * search_region[3])
    roi = rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    # Yellow-gold quest ring (H: 18..36, S >= 95, V >= 130)
    mask = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 130)).astype(np.uint8) * 255
    # The tracked circle is dashed; bridge the larger gaps between yellow arc segments.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_center = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 180 or area > 45000:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1, bh)
        if not (0.65 <= aspect <= 1.55):
            continue
        # Require Genshin's blue/periwinkle quest diamond inside the yellow ring center
        # (rejects yellow/golden grass or desert terrain on wrong-nation pages like 须弥/纳塔!).
        scale_ref = (min(w, h) / 876.0) ** 2
        cx_roi = int(round(bx + bw * 0.5))
        cy_roi = int(round(by + bh * 0.5))
        pad = max(14, int(round(24 * (min(w, h) / 876.0))))
        patch = hsv[max(0, cy_roi - pad):min(hsv.shape[0], cy_roi + pad),
                    max(0, cx_roi - pad):min(hsv.shape[1], cx_roi + pad)]
        blue_px = int((
            (patch[:, :, 0] >= 98)
            & (patch[:, :, 0] <= 132)
            & (patch[:, :, 1] >= 70)
            & (patch[:, :, 2] >= 130)
        ).sum()) if patch.size else 0
        if blue_px < max(45, int(110 * scale_ref)):
            continue
        # Prefer compact circular quest ring
        score = area * (1.0 - abs(1.0 - aspect))
        if score > best_score:
            best_score = score
            cx = (x1 + bx + bw * 0.5) / w
            cy = (y1 + by + bh * 0.5) / h
            best_center = (round(float(cx), 4), round(float(cy), 4))
    if best_center is not None:
        return best_center

    # At smaller zoom levels the dashed ring can fade to cream, or disappear
    # behind the arrow on one side. Look for arcs around a blue diamond.
    scale = min(w, h) / 720.0
    blue = cv2.inRange(hsv, (98, 70, 130), (132, 255, 255))
    gold = cv2.inRange(hsv, (14, 40, 130), (39, 255, 255))
    for cnt in cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (18 * scale <= bw <= 42 * scale and .76 <= bw / bh <= 1.28):
            continue
        if not .30 <= cv2.contourArea(cnt) / (bw * bh) <= .76:
            continue
        cx, cy = bx + bw / 2, by + bh / 2
        if hsv[int(cy), int(cx), 2] < 205:
            continue
        pad = round(38 * scale)
        left, top = max(0, int(cx) - pad), max(0, int(cy) - pad)
        yy, xx = np.nonzero(gold[top:int(cy) + pad, left:int(cx) + pad])
        dx, dy = xx + left - cx, yy + top - cy
        radii = np.hypot(dx, dy) / scale
        for radius in (22, 30):
            band = np.abs(radii - radius) <= 3
            # Gold terrain extends beyond a perimeter badge. A real ring has
            # a narrow rim with much less gold immediately outside it.
            if 2 * np.count_nonzero((radii > radius + 3) & (radii <= radius + 8)) >= band.sum():
                continue
            arcs = np.histogram(np.arctan2(dy[band], dx[band]), bins=8, range=(-np.pi, np.pi))[0]
            if np.count_nonzero(arcs >= max(2, 5 * scale**2)) >= 5 and band.sum() > best_score:
                best_score = int(band.sum())
                best_center = (round((x1 + cx) / w, 4), round((y1 + cy) / h, 4))
    return best_center


def detect_map_player_arrow(
    image: Image.Image,
    *,
    search_region: tuple[float, float, float, float] = (0.06, 0.08, 0.78, 0.90),
) -> tuple[float, float] | None:
    """Detect the player's hyper-saturated bright-cyan directional arrow on the big map.

    Unlike soft sky-cyan Statues of The Seven (S ≈ 95..110), the player's own map arrow
    renders in intense neon cyan (H: 86..106, S >= 180, V >= 190).
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    x1, y1 = int(w * search_region[0]), int(h * search_region[1])
    x2, y2 = int(w * search_region[2]), int(h * search_region[3])
    roi = rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask = (
        (hsv[:, :, 0] >= 86)
        & (hsv[:, :, 0] <= 106)
        & (hsv[:, :, 1] >= 180)
        & (hsv[:, :, 2] >= 190)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_dim = min(w, h)
    scale_ref = (min_dim / 876.0) ** 2
    best_xy: tuple[float, float] | None = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 90 * scale_ref or area > 1600 * scale_ref:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (0.55 <= (bw / max(1, bh)) <= 1.80):
            continue
        if area > best_area:
            best_area = area
            best_xy = (round((x1 + bx + bw * 0.5) / w, 4), round((y1 + by + bh * 0.5) / h, 4))
    return best_xy


def detect_occluded_waypoint(image: Image.Image, anchor: tuple[float, float]) -> dict[str, Any] | None:
    """Find a teardrop edge exposed beside the cyan player arrow near a guide anchor."""
    w, h = image.size
    scale = min(w, h) / 720.0
    x0, y0 = round(anchor[0] * w), round(anchor[1] * h)
    pad = round(25 * scale)
    if pad < 5 or not (pad <= x0 < w - pad and pad <= y0 < h - pad):
        return None
    crop = image.crop((x0 - pad, y0 - pad, x0 + pad, y0 + pad)).convert("RGB")
    hsv = cv2.cvtColor(np.asarray(crop.resize((50, 50))), cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, (0, 0, 200), (179, 60, 255))
    cyan = cv2.inRange(hsv, (85, 85, 145), (115, 255, 255))
    # Follow each side from the top down to the bottom tip. Depending on
    # heading, the arrow hides the waist or the entire lower half.
    # Match the curved outline and the adjacent coloured interior separately.
    edge = np.array([0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 8, 8, 8, 7, 7,
                     6, 6, 5, 4, 4, 3, 2, 2, 1, 0])
    ys = np.arange(len(edge)) - 12
    centers_y, centers_x = np.mgrid[17:34, 17:34]
    yy = centers_y[..., None] + ys
    best = None
    for side in (-1, 1):
        xx = centers_x[..., None] + side * edge
        outline = white[yy, xx] > 0
        inner = cyan[yy, xx - side * 3] > 0
        rim_count, cyan_count = outline.sum(axis=2), inner.sum(axis=2)
        matches = np.where((rim_count >= 10) & (cyan_count >= 7), rim_count + cyan_count, 0)
        index = np.unravel_index(matches.argmax(), matches.shape)
        score = int(matches[index])
        if not score or (best and score <= best[0]):
            continue
        i = np.flatnonzero(outline[index])
        mid = i[np.argmin(np.abs(i - 8))]
        best = (score, int(centers_x[index]) + side * int(edge[mid]), int(centers_y[index]) + int(ys[mid]))
    if best is None:
        return None
    score, px, py = best
    return {"x": round((x0 + (px - 25) * pad / 25) / w, 4),
            "y": round((y0 + (py - 25) * pad / 25) / h, 4),
            "kind": "waypoint", "source": "waypoint_rim_by_arrow", "score": score / (2 * len(edge))}


def detect_statues(
    image: Image.Image,
    *,
    search_region: tuple[float, float, float, float] = (0.06, 0.08, 0.94, 0.90),
) -> list[dict[str, Any]]:
    """Detect Genshin's circular cyan-glowing Statue of The Seven icons on the big map.

    Unlike white teardrop waypoints, Statues of The Seven render as a saturated sky-cyan orb
    (H: 85..108, 68 <= S <= 168, V >= 155) encircled by a bright white halo ring.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    x1, y1 = int(w * search_region[0]), int(h * search_region[1])
    x2, y2 = int(w * search_region[2]), int(h * search_region[3])
    roi = rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

    # Soft sky-cyan orb (68 <= S <= 168, V >= 155) catches shadowed statues (e.g. 道成林 V≈174)
    # while rejecting the hyper-saturated player arrow (S ≈ 200+)!
    cmask = (
        (hsv[:, :, 0] >= 85)
        & (hsv[:, :, 0] <= 108)
        & (hsv[:, :, 1] >= 68)
        & (hsv[:, :, 1] <= 168)
        & (hsv[:, :, 2] >= 155)
    ).astype(np.uint8) * 255
    cmask = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_dim = min(w, h)
    scale_ref = (min_dim / 876.0) ** 2
    statues: list[dict[str, Any]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 180 * scale_ref or area > 2600 * scale_ref:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1, bh)
        if not (0.72 <= aspect <= 1.38):
            continue
        perim = max(1.0, cv2.arcLength(cnt, True))
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.50:
            continue
        nx = (x1 + bx + bw * 0.5) / w
        ny = (y1 + by + bh * 0.5) / h
        # Exclude top-left event banner and bottom-right region-switcher HUD
        if (nx < 0.22 and ny < 0.16) or (nx > 0.85 and ny > 0.84):
            continue
        # Require bright white halo ring around the cyan orb (V >= 170 catches edge-vignetted statues like 道成林!)
        hx1, hy1 = max(0, bx - 5), max(0, by - 5)
        hx2, hy2 = min(roi.shape[1], bx + bw + 5), min(roi.shape[0], by + bh + 5)
        halo = hsv[hy1:hy2, hx1:hx2]
        white_ring = float(((halo[:, :, 2] >= 170) & (halo[:, :, 1] <= 65)).mean()) if halo.size else 0.0
        if white_ring < 0.08:
            continue
        score = round(min(1.0, 0.55 + circ * 0.25 + min(0.20, white_ring)), 3)
        statues.append({
            "x": round(float(nx), 4),
            "y": round(float(ny), 4),
            "kind": "statue",
            "score": score,
            "bbox_px": [int(x1 + bx), int(y1 + by), int(bw), int(bh)],
            "cyan_ratio": round(float(area / max(1.0, bw * bh)), 3),
            "white_ring": round(white_ring, 3),
        })
    statues.sort(key=lambda c: (-c["score"], c["y"], c["x"]))
    return statues


def detect_waypoints(
    image: Image.Image,
    *,
    search_region: tuple[float, float, float, float] = (0.06, 0.08, 0.73, 0.90),
    hud: dict | None = None,
    rgb: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Detect bright white teardrop teleport waypoints and cyan-white statues on the map."""
    rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    x1, y1, x2, y2 = int(w * search_region[0]), int(h * search_region[1]), int(w * search_region[2]), int(h * search_region[3])
    roi = rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

    # White teardrop waypoint body: high V (>= 215), low saturation (<= 45)
    white_mask = ((hsv[:, :, 2] >= 215) & (hsv[:, :, 1] <= 48)).astype(np.uint8) * 255
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Cyan inner core of teleport waypoints / statues (S >= 85 rejects pale snow/ice terrain like 古兽冰原!)
    cyan_mask = ((hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 115) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 115)).astype(np.uint8) * 255

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_dim = min(w, h)
    candidates: list[dict[str, Any]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Scale-aware teardrop icon area (at 1540x876, a waypoint is ~16x26 px -> area ~140..900)
        scale_ref = (min_dim / 876.0) ** 2
        if area < 70 * scale_ref or area > 1800 * scale_ref:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1, bh)
        # Waypoint teardrop is taller than wide (~0.45..1.05)
        if not (0.42 <= aspect <= 1.15):
            continue
        if bh < 12 * (min_dim / 876.0) or bh > 62 * (min_dim / 876.0):
            continue

        # Check for cyan core strictly INSIDE the white teardrop body (excludes white custom/monster pins "标记"
        # whose background terrain may be blue/cyan outside the bbox!).
        ix1 = bx + int(bw * 0.22)
        ix2 = bx + max(int(bw * 0.78), int(bw * 0.22) + 2)
        iy1 = by + int(bh * 0.16)
        iy2 = by + max(int(bh * 0.72), int(bh * 0.16) + 2)
        inner_cyan = float((cyan_mask[iy1:iy2, ix1:ix2] > 0).mean()) if (iy2 > iy1 and ix2 > ix1) else 0.0
        if inner_cyan < 0.08:
            continue

        # Also reject hollow white custom/monster pins (which have a dark hollow interior gap right in the center)
        center_v = float(hsv[iy1:iy2, ix1:ix2, 2].mean()) if (iy2 > iy1 and ix2 > ix1) else 0.0
        if center_v < 155:
            continue

        # Statues of The Seven are slightly larger and have higher cyan core area
        kind = "statue" if (bh >= 30 * (min_dim / 876.0) and inner_cyan >= 0.18) else "waypoint"
        # Restrict the core to the filled contour: cyan terrain/glow outside is not clickable.
        body = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(body, [cnt - np.array([[[bx, by]]])], -1, 255, -1)
        core_y, core_x = np.where((cyan_mask[by:by + bh, bx:bx + bw] > 0) & (body > 0))
        cx, cy = bx + bw * 0.5, by + bh * 0.46
        if len(core_x) >= 3:
            cx = 0.85 * (bx + float(core_x.mean())) + 0.15 * cx
            cy = 0.85 * (by + float(core_y.mean())) + 0.15 * cy
        nx, ny = (x1 + cx) / w, (y1 + cy) / h
        score = round(min(1.0, 0.5 + inner_cyan * 1.8 + (0.2 if 0.52 <= aspect <= 0.88 else 0.0)), 3)
        candidates.append({
            "x": round(float(nx), 4),
            "y": round(float(ny), 4),
            "kind": kind,
            "score": score,
            "bbox_px": [int(x1 + bx), int(y1 + by), int(bw), int(bh)],
            "cyan_ratio": round(inner_cyan, 3),
        })

    # Merge dedicated circular-orb Statue of The Seven detections (preferring kind="statue" on overlap).
    # Use wide map bounds (x <= 0.94) on the default search region so east-side statues like 道成林/化城郭 aren't clipped.
    statue_region = (0.06, 0.08, 0.94, 0.90) if search_region == (0.06, 0.08, 0.73, 0.90) else search_region
    for st in detect_statues(image, search_region=statue_region):
        replaced = False
        for i, existing in enumerate(candidates):
            if math.hypot(existing["x"] - st["x"], existing["y"] - st["y"]) <= 0.028:
                candidates[i] = st
                replaced = True
                break
        if not replaced:
            candidates.append(st)

    candidates.sort(key=lambda c: (-c["score"], c["y"], c["x"]))
    return candidates


def detect_transfer_button(image: Image.Image) -> dict[str, Any]:
    """Detect whether the bottom-right dark-slate ``传送`` button with gold diamond icon is visible."""
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    # Right-side panel bottom button region
    btn = rgb[int(h * 0.90):int(h * 0.97), int(w * 0.74):int(w * 0.985)]
    if btn.size == 0:
        return {"visible": False, "score": 0.0}
    hsv = cv2.cvtColor(btn, cv2.COLOR_RGB2HSV)
    # Dark blue-gray pill button background (V: 40..105, S: 15..95) + gold diamond on left + white text
    dark_pill = float(((hsv[:, :, 2] >= 35) & (hsv[:, :, 2] <= 115) & (hsv[:, :, 1] <= 110)).mean())
    white_txt = float(((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 50)).mean())
    gold_icon = float(((hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 150)).mean())

    # Distinguish "停止追踪" (yellow quest sidebar) from waypoint panel (beige/white sidebar header + transfer button)
    header = rgb[int(h * 0.01):int(h * 0.07), int(w * 0.74):int(w * 0.99)]
    hsv_h = cv2.cvtColor(header, cv2.COLOR_RGB2HSV)
    yellow_quest_hdr = float(((hsv_h[:, :, 0] >= 16) & (hsv_h[:, :, 0] <= 32) & (hsv_h[:, :, 1] >= 120) & (hsv_h[:, :, 2] >= 140)).mean())

    # Reject the custom-pin editor panel ("标记(点击更改标记名称)" / "[F] 确认"):
    # below its header (x=0.75..0.98, y=0.09..0.24) sits a 2-row grid of 7 dark-slate pin icon tiles
    # (dark pixels >= 0.22), whereas real "传送锚点" / "七天神像" panels have a clean light cream body!
    pin_grid = rgb[int(h * 0.09):int(h * 0.24), int(w * 0.75):int(w * 0.98)]
    pin_grid_dark = float((cv2.cvtColor(pin_grid, cv2.COLOR_RGB2HSV)[:, :, 2] <= 115).mean()) if pin_grid.size else 0.0
    # The editor's cream panel body must dominate the right column; dark map terrain alone
    # (underground pages) must NOT count as the pin editor.
    pin_body = rgb[int(h * 0.30):int(h * 0.86), int(w * 0.76):int(w * 0.99)]
    pin_body_cream = 0.0
    if pin_body.size:
        hsv_body = cv2.cvtColor(pin_body, cv2.COLOR_RGB2HSV)
        pin_body_cream = float((
            (hsv_body[:, :, 0] >= 8) & (hsv_body[:, :, 0] <= 40)
            & (hsv_body[:, :, 1] <= 80) & (hsv_body[:, :, 2] >= 170)
        ).mean())
    is_pin_editor = pin_grid_dark >= 0.22 and pin_body_cream >= 0.45

    # Waypoint info panel has a non-yellow header, non-pin-editor body, and bottom-right pill button
    visible = (yellow_quest_hdr < 0.22) and (not is_pin_editor) and (dark_pill >= 0.45) and (white_txt >= 0.015) and (gold_icon >= 0.003)
    return {
        "visible": bool(visible),
        "dark_pill": round(dark_pill, 3),
        "white_txt": round(white_txt, 3),
        "gold_icon": round(gold_icon, 3),
        "yellow_quest_hdr": round(yellow_quest_hdr, 3),
        "pin_grid_dark": round(pin_grid_dark, 3),
        "is_pin_editor": bool(is_pin_editor),
        "click_xy": list(TRANSFER_BTN_XY),
    }


def detect_offscreen_quest_badge(image: Image.Image) -> tuple[float, float] | None:
    """Return the clickable center of the tracked-quest layer badge, not its arrow."""
    return detect_quest_layer_badge(image)


def _glare_over_stairs(vertical_gradient: np.ndarray, edges: np.ndarray,
                       value: np.ndarray, floor_v: float) -> bool:
    """Require central glare, intact near ground and repeated textured steps."""
    h, w = value.shape
    if h < 120 or w < 160:
        return False

    # A distant staircase cannot clear a nearer lip or gap. Check the two strips
    # just outside the avatar, including the area between the feet and the steps.
    near = slice(int(h * .55), int(h * .76))
    center = value[near, int(w * .45):int(w * .55)].mean()
    for x0, x1 in ((.35, .41), (.59, .65)):
        flank = slice(int(w * x0), int(w * x1))
        rows = value[near, flank].mean(axis=1)
        if (center < rows.mean() + 25 or rows.min() < max(28, floor_v - 22)
                or rows.max() > floor_v + 25
                or (vertical_gradient[near, flank] > 60).mean(axis=1).max() > .35):
            return False

    y0, y1 = int(h * .20), int(h * .60)
    flanks = [slice(int(w * x0), int(w * x1)) for x0, x1 in ((.38, .43), (.57, .62))]
    profiles = []
    for flank in flanks:
        strip = vertical_gradient[y0:y1, flank]
        profile = (strip > 60).mean(axis=1)
        profiles.append(np.convolve(profile, np.ones(3, dtype=np.float32) / 3, mode="same"))

    # Require each candidate riser to span both flanks of the forward corridor;
    # this rejects isolated character/particle edges near the centerline.
    profile = np.minimum(profiles[0], profiles[1])
    peaks: list[tuple[int, float]] = []
    min_separation = max(2, int(round(h * .018)))
    for i in range(2, len(profile) - 2):
        strength = float(profile[i])
        if (strength < .32 or strength < max(profile[i - 2:i])
                or strength < max(profile[i + 1:i + 3])):
            continue
        if not peaks or i - peaks[-1][0] >= min_separation:
            peaks.append((i, strength))
        elif strength > peaks[-1][1]:
            peaks[-1] = (i, strength)

    if len(peaks) < 4:
        return False

    rows = np.array([y0 + i for i, _ in peaks])
    for run in np.split(rows, np.flatnonzero(np.diff(rows) > h * .065) + 1):
        if len(run) < 4 or run[-1] - run[0] < h * .07:
            continue

        # Horizontal lines alone also occur on walls. Require tread texture in at
        # least two inter-riser gaps, independently on both sides of the avatar.
        textured_treads = 0
        for upper, lower in zip(run, run[1:]):
            if lower - upper <= 6:
                continue
            if all((edges[upper + 3:lower - 3, flank] > 0).mean() >= .008 for flank in flanks):
                textured_treads += 1
        if textured_treads >= 2:
            return True
    return False


def _ground_bands(hsv: np.ndarray) -> tuple[dict[str, str], dict[str, str]]:
    """Flag near-field discontinuities in camera space. 'clear' only means no veto.

    Sample the two flanks of the avatar separately. A large patch average can
    hide a narrow gap between similar floors. Neither the minimap nor a route
    reference provides evidence about the current surface. The second result
    only describes the nearest rows for the director's visual review.
    """
    h, w = hsv.shape[:2]
    if h < 200 or w < 320:
        unknown = dict.fromkeys(('front', 'left', 'right'), 'unknown')
        return unknown, unknown.copy()

    # One row covers 0.5% of the frame height. Compare the strip from 56% to
    # 80% with its own baseline at 80-86%, above the health bar. Only use S/V
    # so a change of hue (e.g. wood to grass) is insufficient to flag a gap.
    band = cv2.resize(hsv[int(.56*h):int(.86*h), :, 1:], (320, 60), interpolation=cv2.INTER_AREA)

    def strip(x0: float, x1: float) -> tuple[np.ndarray, np.ndarray]:
        lane = band[:, round(x0*320):round(x1*320)]
        floor_s, floor_v = np.median(lane[48:], axis=(0, 1))
        s, v = np.median(lane[:48], axis=1).T
        delta = np.abs(v - floor_v)
        changed = (delta > max(28, .35 * floor_v)) | ((delta >= 10) & (np.abs(s - floor_s) >= 42))
        # A strong loss of light or a bright wash must span most of the strip.
        values = lane[:48, :, 1]
        dark = (values < .45 * floor_v).mean(axis=1) >= .75
        bright = (values > floor_v + max(48, .5 * floor_v)).mean(axis=1) >= .75
        # A near-black baseline cannot reliably distinguish shadow from void.
        return changed | (floor_v < 28), dark | bright

    def classify(first, second, *, front=False, start=0) -> str:
        extreme_a, extreme_b = first[1], second[1]
        # Require a simultaneous break on both sides for a frontal gap. A
        # single flank can be a wall, railing or effect obscuring the floor.
        broken = extreme_a & extreme_b if front else extreme_a | extreme_b
        if np.convolve(broken[start:], np.ones(4), mode='valid').max() == 4:
            return 'gap'
        # A far, one-sided material seam often flanks an intact walkway. For
        # moderate changes above 63% height seek evidence on both flanks. Keep
        # the single-flank veto near the feet and for extremes at any distance.
        changed_flanks = 0
        for changed, extreme in (first, second):
            persistent = np.convolve(changed[start:], np.ones(10), mode='valid')
            if (persistent[max(0, 14-start):].max() >= 7 or
                    np.convolve(extreme[start:], np.ones(4), mode='valid').max() >= 3):
                return 'unknown'
            changed_flanks += int(persistent.max() >= 6)
        if changed_flanks >= (2 if front else 1):
            return 'unknown'
        return 'clear'

    lanes = {
        'front': (strip(.34, .42), strip(.58, .66)),
        'left': (strip(.24, .32), strip(.33, .40)),
        'right': (strip(.68, .76), strip(.60, .67)),
    }

    def classify_from(row):
        return {side: classify(*pair, front=side == 'front', start=row) for side, pair in lanes.items()}

    # Frame heights 56–80% and 72–80%. A consistent patch at the feet
    # cannot establish a continuous route across the wider band.
    return classify_from(0), classify_from(32)


def assess_path_safety(image: Image.Image, *, rgb: np.ndarray | None = None) -> dict[str, Any]:
    """Return broad floor evidence and independent camera-relative near_ground vetoes."""
    rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 130)
    def box(xa, ya, xb, yb):
        return (int(w*xa), int(h*ya), int(w*xb), int(h*yb))
    def patch(rect):
        x1,y1,x2,y2=rect
        return hsv[y1:y2,x1:x2], gray[y1:y2,x1:x2], edges[y1:y2,x1:x2]
    feet_rects=[box(.28,.78,.43,.93),box(.57,.78,.72,.93)]
    ahead_rect=box(.35,.58,.65,.76); mid_rect=box(.36,.45,.64,.60)
    feet=np.concatenate([patch(r)[0].reshape(-1,3) for r in feet_rects])
    ahead, ag, ae=patch(ahead_rect); mid, mg, me=patch(mid_rect)
    v_mean=float(ahead[:,:,2].mean()) if ahead.size else 0.0
    edge_ratio=float((ae>0).mean()) if ae.size else 0.0
    floor_v=float(feet[:,2].mean()) if len(feet) else 0.0
    # Compare brightness, hue, and normalized hue histograms robustly across texture.
    hist_a=cv2.calcHist([ahead],[0,1],None,[24,8],[0,180,0,256]) if ahead.size else np.zeros((24,8),np.float32)
    hist_f=cv2.calcHist([feet.reshape(-1,1,3)],[0,1],None,[24,8],[0,180,0,256]) if len(feet) else np.zeros((24,8),np.float32)
    cv2.normalize(hist_a,hist_a); cv2.normalize(hist_f,hist_f)
    corr=float(cv2.compareHist(hist_f,hist_a,cv2.HISTCMP_CORREL)) if ahead.size and len(feet) else 0.0
    hue_delta=abs(float(np.mean(feet[:,0]))-float(ahead[:,:,0].mean())) if ahead.size and len(feet) else 180.0
    lum_delta=abs(floor_v-v_mean)
    floor_sim=max(0.0,min(1.0,0.55*max(0.0,corr)+0.25*np.exp(-lum_delta/45)-0.20*min(1.0,hue_delta/45)))
    vertical_gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    gy = vertical_gradient[int(h*.66):int(h*.78),int(w*.25):int(w*.75)]
    horiz=float(np.percentile(gy,85)) if gy.size else 0.0
    # Corridors: score side patches with the same hue/histogram+luma similarity as floor_sim
    # so bright chasm mist cannot outscore solid bridge stone on gray mean alone.
    feet_h_mean = float(np.mean(feet[:, 0])) if len(feet) else 0.0
    sides = []
    side_sims: dict[str, float] = {}
    for name, r in (("left", box(.14, .58, .38, .78)), ("right", box(.62, .58, .86, .78))):
        sh, sg, se = patch(r)
        if sh.size and len(feet):
            hs = cv2.calcHist([sh], [0, 1], None, [24, 8], [0, 180, 0, 256])
            cv2.normalize(hs, hs)
            scorr = float(cv2.compareHist(hist_f, hs, cv2.HISTCMP_CORREL))
            sv = float(sh[:, :, 2].mean())
            shue = abs(feet_h_mean - float(sh[:, :, 0].mean()))
            sim = max(0.0, min(1.0, 0.55 * max(0.0, scorr) + 0.25 * np.exp(-abs(floor_v - sv) / 45) - 0.20 * min(1.0, shue / 45)))
        else:
            sim = 0.0
        side_sims[name] = round(float(sim), 3)
        sides.append((sim, name))
    mid_v = float(mid[:, :, 2].mean()) if mid.size else 0.0
    # The visible lip may project above the immediate band when the camera looks down.
    ridge = vertical_gradient[
        int(h * .45):int(h * .78), int(w * .35):int(w * .65)]
    mid_edge_ratio = float((me > 0).mean()) if me.size else 0.0
    # Color mismatch alone can be wood -> grass. Require a broad cliff lip
    # (not a character/object edge), or texture loss into distant smooth haze.
    ridge_continuity = float((ridge > 60).mean(axis=1).max()) if ridge.size else 0.0
    smooth_haze = edge_ratio < .015 and mid_edge_ratio < .04
    # A bright avatar can lift the central band above the drop threshold on a dark path.
    center_glare = False
    if floor_sim < .40 and min(side_sims.values()) >= .60 and not smooth_haze and ahead.shape[1] >= 3:
        left, center, right = (band.mean() for band in np.array_split(ahead[:, :, 2], 3, axis=1))
        brighter_side = max(left, right)
        center_glare = brighter_side < floor_v + 25 and center > brighter_side + 25
    # Only the weak lip branch can be explained by stairs and an overexposed
    # avatar. Its floor_sim < .40 guarantees caution and safe_for_long=False.
    strong_drop = (
        (v_mean > floor_v + 25 and mid_v > floor_v + 42 and (ridge_continuity > .42 or smooth_haze))
        or (floor_sim < .22 and v_mean > floor_v + 30 and mid_v > floor_v + 45 and ridge_continuity > .28)
    )
    weak_drop = (floor_sim < .40 and v_mean > floor_v + 22 and mid_v > floor_v + 28
                 and (ridge_continuity > .35 or smooth_haze) and not center_glare)
    stair_glare = bool(weak_drop and not strong_drop and not smooth_haze and
                       _glare_over_stairs(vertical_gradient, edges, hsv[:, :, 2], floor_v))
    bright_drop = strong_drop or (weak_drop and not stair_glare)
    dark_drop=(v_mean<28 and edge_ratio<.035)
    depth_collapse = v_mean < floor_v * .45 and edge_ratio < .02 and ridge_continuity > .35
    # Small ledges and high-contrast material seams remain caution, not cliffs,
    # unless brightness/texture also supplies evidence of missing ground.
    near_ground, foot_band = _ground_bands(hsv)
    cliff = bool(bright_drop or dark_drop or depth_collapse or near_ground['front'] == 'gap')
    if cliff:
        near_ground['front'] = 'gap'
    occluded = False
    occlusion_ratio = 0.0
    if not cliff and not stair_glare:
        # Test foreground occlusion independently from floor_sim/caution:
        # a bright idle effect can falsely raise floor similarity.
        foreground = patch(box(.39, .69, .61, .79))[0][:, :, 2]
        floor_patch = patch(box(.30, .80, .43, .86))[0][:, :, 2]
        if foreground.size and floor_patch.size:
            occlusion_ratio = float((foreground > np.median(floor_patch) + 80).mean())
            occluded = occlusion_ratio > 1/3
        if occluded:
            near_ground = {k: 'unknown' if v == 'clear' else v for k, v in near_ground.items()}
    caution = (occluded or floor_sim < .48 or horiz > 110 or
               near_ground['front'] == 'unknown')
    if not cliff and caution:
        # A marginal side-vs-feet similarity in an already uncertain scene is
        # not enough to designate a safe lateral corridor (e.g. camera turned
        # down toward a high ledge or a bright idle effect lifts one strip).
        # Keep the side unknown until stronger visual support evidence exists.
        for side in ('left', 'right'):
            if near_ground[side] == 'clear' and side_sims[side] < .60:
                near_ground[side] = 'unknown'
    best_sim, best_side = max(((sim, name) for sim, name in sides if near_ground[name] == 'clear'),
                              default=(0., 'none'))
    center = 'center' if floor_sim >= .48 and near_ground['front'] == 'clear' else 'none'
    safe_side = best_side if best_sim > .48 else center
    # Legacy callers may only inspect this broad flag. A hidden path cannot
    # support their forward step, even when no drop was positively detected.
    walkable = not cliff and not occluded
    risk = 'danger' if cliff else ('caution' if caution else 'safe')
    hazard = ("cliff_drop" if cliff else "stair_glare" if stair_glare else
              "ground_occluded" if occluded else
              "uneven_floor" if risk == "caution" else "none")
    safe_for_long = (risk == 'safe' and all(status == 'clear' for status in near_ground.values())
                     and float(mg.mean()) >= floor_v - 38)
    return {"walkable": walkable, "v_mean": round(v_mean, 1), "edge": round(edge_ratio, 3),
            "drop": round((floor_v - v_mean) / max(1, floor_v), 2), "safe_for_long": safe_for_long,
            "risk_level": risk, "hazard": hazard, "safe_side": safe_side, "near_ground": near_ground,
            "foot_band": foot_band, "ground_occlusion_ratio": round(occlusion_ratio, 3),
            "left_sim": side_sims["left"], "right_sim": side_sims["right"],
            "floor_sim": round(float(floor_sim), 3), "horiz_edge": round(horiz, 1)}


def walkable_ahead(image: Image.Image, *, rgb: np.ndarray | None = None) -> dict[str, Any]:
    """Return the path-safety assessment for the immediate route."""
    return assess_path_safety(image, rgb=rgb)


_BADGE_SAMPLE_PATH = Path(__file__).resolve().parent / "assets" / "badges" / "sample_layers.png"
_BADGE_PLAIN_PATH = Path(__file__).resolve().parent / "assets" / "badges" / "sample_plain.png"
_BADGE_TPL_CACHE: dict[str, Any] = {}
_BADGE_SCALES = tuple(np.linspace(0.45, 1.20, 9))


def _badge_diamond_template(screen: str = "map") -> np.ndarray | None:
    """Grayscale diamond crop: layered map badge for the map, bare 3D marker for world."""
    key = "tpl_" + screen
    if key in _BADGE_TPL_CACHE:
        return _BADGE_TPL_CACHE[key]
    tpl = None
    try:
        if screen == "world":
            rgb = np.asarray(Image.open(_BADGE_PLAIN_PATH).convert("RGB"))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            tpl = gray[25:53, 32:60].copy()
        else:
            rgb = np.asarray(Image.open(_BADGE_SAMPLE_PATH).convert("RGB"))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            tpl = gray[11:44, 18:51].copy()
        if tpl.size == 0:
            tpl = None
    except Exception:
        tpl = None
    _BADGE_TPL_CACHE[key] = tpl
    return tpl


def _badge_ring_loop(hsv: np.ndarray, cx: int, cy: int, size: int) -> tuple[float, float, int] | None:
    """Find the closed lavender ring around (cx, cy) and return (x_norm, y_norm, size_px).

    The world quest diamond is the only satur-blue closed loop in this palette range;
    sparks, lantern ornaments, arches and lace have no hole and are rejected.
    """
    h, w, _ = hsv.shape
    half = int(max(26, size * 1.6))
    x0, x1 = max(0, cx - half), min(w, cx + half)
    y0, y1 = max(0, cy - half), min(h, cy + half)
    roi_h, roi_s, roi_v = hsv[y0:y1, x0:x1, 0], hsv[y0:y1, x0:x1, 1], hsv[y0:y1, x0:x1, 2]
    ring = ((roi_h >= 95) & (roi_h <= 135) & (roi_s >= 120) & (roi_v >= 160)).astype(np.uint8)
    ring = cv2.morphologyEx(ring, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    cnts, hier = cv2.findContours(ring, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    hier = hier[0]
    best: tuple[float, float, int] | None = None
    best_area = 0.0
    for i, _cnt in enumerate(cnts):
        if hier[i][3] == -1:
            continue
        par = hier[i][3]
        bx, by, bw, bh = cv2.boundingRect(cnts[par])
        hole = cv2.contourArea(cnts[i])
        par_area = cv2.contourArea(cnts[par])
        if par_area < 30 or hole < 18:
            continue
        if not (8 <= bw <= 70 and 8 <= bh <= 70):
            continue
        if not 0.6 <= bw / float(bh) <= 1.7:
            continue
        if hole / float(bw * bh) < 0.10:
            continue
        lx, ly = x0 + bx + bw / 2.0, y0 + by + bh / 2.0
        if abs(lx - cx) > half * 0.9 or abs(ly - cy) > half * 0.9:
            continue
        if par_area > best_area:
            best_area = par_area
            best = (round(lx / w, 4), round(ly / h, 4), max(bw, bh))
    return best


def detect_quest_badges(
    image: Image.Image,
    *,
    screen: str = "map",
    threshold: float = 0.47,
) -> list[dict[str, Any]]:
    """Find tracked-quest diamond badges anywhere via multi-scale edge template matching.

    Variants (classified per match):
      - "layers":      diamond + small dark layers tag at its lower-right (map screen);
      - "layers_arrow": same + gold direction arrow nearby (destination off-screen);
      - "plain":       bare diamond (world gameplay 3D marker).
    Fixed HUD zones (minimap, quest-tracker widget, top bar, compass/gear corner,
    right rail, party list) are skipped so only actionable markers survive.

    World mode uses the bare-diamond template and requires a bright cyan core plus
    a closed lavender ring with a hollow center around that core (glowing props,
    sparks, arches and lace trims match the bare silhouette but have no hole).
    The returned x/y are the ring centroid, which is more precise than the hit.
    """
    tpl = _badge_diamond_template(screen)
    if tpl is None:
        return []
    world_mode = screen == "world"
    if world_mode:
        threshold = min(threshold, 0.34)
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    half_rgb = cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    half_gray = cv2.cvtColor(half_rgb, cv2.COLOR_RGB2GRAY)
    search_edges = cv2.Canny(half_gray, 60, 150)
    if world_mode:
        left, right = int(w * .06), int(w * .94)
        top, bottom = int(h * .10), int(h * .80)
        search_edges = search_edges[top//2:bottom//2, left//2:right//2]
    # World verification uses only local full-resolution crops below.
    hsv = cv2.cvtColor(rgb if not world_mode else rgb[:1, :1], cv2.COLOR_RGB2HSV)
    same_hue = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 130) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 150)
    cyan_mask = (hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 115) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 210)
    gold_mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 45) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 170)
    core_h = (hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 115)
    core_s = (hsv[:, :, 1] >= 40) & (hsv[:, :, 1] <= 205)
    core_v = hsv[:, :, 2] >= 215
    core_mask = core_h & core_s & core_v

    th, tw = tpl.shape
    hits: list[tuple[float, float, float, int]] = []
    for scale in _BADGE_SCALES:
        nw, nh = int(round(tw * scale * .5)), int(round(th * scale * .5))
        if nw < 6 or nh < 6 or nw >= search_edges.shape[1] or nh >= search_edges.shape[0]:
            continue
        cache_key = (screen, round(float(scale), 3))
        Te = _BADGE_TPL_CACHE.get(cache_key)
        if Te is None:
            T = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA)
            Te = cv2.Canny(T, 60, 150)
            _BADGE_TPL_CACHE[cache_key] = Te
        R = cv2.matchTemplate(search_edges, Te, cv2.TM_CCOEFF_NORMED)
        while True:
            _, mx, _, loc = cv2.minMaxLoc(R)
            if mx < threshold:
                break
            cx = (loc[0] + nw / 2.0 + (left//2 if world_mode else 0)) * 2
            cy = (loc[1] + nh / 2.0 + (top//2 if world_mode else 0)) * 2
            hits.append((float(mx), cx / w, cy / h, max(nw, nh) * 2))
            x0, y0 = max(0, loc[0] - nw // 2), max(0, loc[1] - nh // 2)
            R[y0:loc[1] + nh, x0:loc[0] + nw] = -1.0  # suppress neighbourhood before re-max
            if len(hits) > 60:
                break
    hits.sort(reverse=True)

    results: list[dict[str, Any]] = []
    for score, nx, ny, size in hits:
        if any(abs(nx - r["x"]) < 0.025 and abs(ny - r["y"]) < 0.045 for r in results):
            continue
        # Fixed HUD zones that are never the actionable map/world badge.
        if ny < 0.075 or ny > 0.88:
            continue
        if nx < 0.185 and ny > 0.80:
            continue
        if nx < 0.16 and ny < 0.42:
            continue
        if nx > 0.935 and ny < 0.80:
            continue
        if screen == "world" and nx > 0.86 and 0.18 < ny < 0.55:
            continue
        half = int(size * 0.6)
        cx, cy = int(nx * w), int(ny * h)
        x0, x1 = max(0, cx - half), min(w, cx + half)
        y0, y1 = max(0, cy - half), min(h, cy + half)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        if world_mode:
            local = rgb[max(0, cy-int(size*1.8)):min(h, cy+int(size*1.8)),
                        max(0, cx-int(size*1.8)):min(w, cx+int(size*1.8))]
            local_hsv = cv2.cvtColor(local, cv2.COLOR_RGB2HSV)
            q = max(2, int(size * 0.3))
            core = ((local_hsv[:, :, 0] >= 85) & (local_hsv[:, :, 0] <= 115)
                    & (local_hsv[:, :, 1] >= 40) & (local_hsv[:, :, 1] <= 205)
                    & (local_hsv[:, :, 2] >= 215)).sum()
            if core < 6:
                continue
            loop = _badge_ring_loop(local_hsv, local_hsv.shape[1]//2, local_hsv.shape[0]//2, size)
            if loop is None:
                continue
            lx, ly, lsize = loop
            lx = round((max(0, cx-int(size*1.8)) + lx*local.shape[1])/w, 4)
            ly = round((max(0, cy-int(size*1.8)) + ly*local.shape[0])/h, 4)
            if any(abs(lx - r["x"]) < 0.02 and abs(ly - r["y"]) < 0.035 for r in results):
                continue
            results.append({"x": lx, "y": ly, "size_px": int(lsize),
                            "score": round(score, 3), "variant": "plain",
                            "arrow_above": False})
            if len(results) >= 4:
                break
            continue
        blue_ratio = float(same_hue[y0:y1, x0:x1].mean())
        cyan_ratio = float(cyan_mask[y0:y1, x0:x1].mean())
        # Color sanity: a real quest diamond has a blue body and a bright cyan core.
        if blue_ratio < 0.10 or cyan_ratio < 0.030:
            continue
        # Layers tag sits at the diamond's lower-right quadrant.
        lx0, ly0 = int(cx + size * 0.15), int(cy + size * 0.10)
        lx1, ly1 = min(w, int(cx + size * 0.95)), min(h, int(cy + size * 0.95))
        layers_icon = False
        if lx1 - lx0 >= 4 and ly1 - ly0 >= 4:
            icon = hsv[ly0:ly1, lx0:lx1]
            dark_icon = float((icon[:, :, 2] <= 120).mean())
            white_icon = float(((icon[:, :, 2] >= 200) & (icon[:, :, 1] <= 60)).mean())
            layers_icon = dark_icon >= 0.25 and white_icon >= 0.04
        # Gold arrow may sit anywhere around the badge (it points toward the destination).
        ax0, ax1 = max(0, cx - size), min(w, cx + size)
        ay0, ay1 = max(0, cy - int(size * 1.6)), min(h, cy - int(size * 0.45))
        arrow = False
        if ax1 - ax0 >= 4 and ay1 - ay0 >= 4:
            arrow = float(gold_mask[ay0:ay1, ax0:ax1].mean()) >= 0.010
        variant = "layers_arrow" if (layers_icon and arrow) else ("layers" if layers_icon else "plain")
        results.append({"x": round(nx, 4), "y": round(ny, 4), "size_px": int(size),
                        "score": round(score, 3), "variant": variant,
                        "arrow_above": bool(arrow)})
        if len(results) >= 6:
            break
    return results


def detect_quest_layer_badge(image: Image.Image) -> tuple[float, float] | None:
    """Detect a clickable tracked-quest badge on the map that jumps/points to the quest.

    Known variants on this client:
      - top-right dark round button: blue double-diamond + gold arrow at its UPPER-RIGHT;
      - plain badge on the map or along the map border: blue diamond, bright cyan core,
        dark plaque behind it, no arrow.
    The whole frame is scanned because the position varies. Compass globe / terrain
    buttons in the bottom-left HUD corner and the minimap circle are excluded.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 130)
        & (hsv[:, :, 1] >= 110)
        & (hsv[:, :, 2] >= 170)
    ).astype(np.uint8) * 255
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    min_dim = min(w, h)
    scale_ref = (min_dim / 876.0) ** 2
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, float] | None = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 40 * scale_ref or area > 420 * scale_ref:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (0.55 <= bw / max(1, bh) <= 1.70):
            continue
        if bw > w * 0.045 or bh > h * 0.055:
            continue
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        nx, ny = cx / w, cy / h
        # Fixed HUD zones that mimic the badge (compass globe / terrain buttons / minimap).
        if ny < 0.075:
            continue
        if nx < 0.185 and ny > 0.80:
            continue
        if nx < 0.16 and ny < 0.19:
            continue
        if nx > 0.935 and 0.03 < ny < 0.80:
            continue
        # Dark plaque behind the diamond.
        px1, py1 = max(0, int(cx - w * 0.03)), max(0, int(cy - h * 0.05))
        px2, py2 = min(w, int(cx + w * 0.03)), min(h, int(cy + h * 0.05))
        patch = hsv[py1:py2, px1:px2]
        if patch.size == 0:
            continue
        dark = float((patch[:, :, 2] <= 100).mean())
        if dark < 0.22:
            continue
        # Bright cyan core inside the diamond.
        core = hsv[by:by + bh, bx:bx + bw]
        cyan_core = float((
            (core[:, :, 0] >= 85) & (core[:, :, 0] <= 115)
            & (core[:, :, 1] >= 140) & (core[:, :, 2] >= 210)
        ).mean()) if core.size else 0.0
        # Variant ②③ "layers" badge: small dark rounded tag with white stacked-sheet glyph
        # tucked at the diamond's lower-right (destination is on another map layer).
        lx1, ly1 = int(bx + bw * 0.55), int(by + bh * 0.55)
        lx2, ly2 = int(bx + bw * 1.95), int(by + bh * 1.95)
        layers_icon = False
        if lx1 >= 0 and ly1 >= 0 and lx2 <= w and ly2 <= h and lx2 > lx1 and ly2 > ly1:
            icon = hsv[ly1:ly2, lx1:lx2]
            dark_icon = float((icon[:, :, 2] <= 120).mean())
            white_icon = float(((icon[:, :, 2] >= 200) & (icon[:, :, 1] <= 60)).mean())
            layers_icon = dark_icon >= 0.25 and white_icon >= 0.04
        # Only the layers-tag variants ②③ live on the map screen (plain variant ① is the
        # in-world 3D marker, handled by detect_world_quest_marker instead).
        if not layers_icon:
            continue
        score = area * dark * 3.0
        if score > best_score:
            best_score = score
            best = (round(nx, 4), round(ny, 4))
    return best


def detect_world_quest_marker(image: Image.Image) -> tuple[float, float] | None:
    """Detect the in-world tracked-quest diamond (normal gameplay, plain diamond + metres text).

    Excludes the fixed quest-tracker HUD widget under the minimap, the minimap itself,
    the top bar and the party list, so only the 3D projected world marker is returned.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = (
        (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 130)
        & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 170)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_dim = min(w, h)
    scale_ref = (min_dim / 876.0) ** 2
    best: tuple[float, float] | None = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 50 * scale_ref or area > 520 * scale_ref:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (0.6 <= bw / max(1, bh) <= 1.6):
            continue
        cx, cy = (bx + bw * 0.5) / w, (by + bh * 0.5) / h
        # Fixed HUD zones: minimap, quest-tracker widget under it, top bar, party list.
        if cx < 0.16 and cy < 0.19:
            continue
        if cx < 0.16 and 0.19 <= cy < 0.42:
            continue
        if cy < 0.07 or cx > 0.86:
            continue
        core = hsv[by:by + bh, bx:bx + bw]
        cyan = float((
            (core[:, :, 0] >= 85) & (core[:, :, 0] <= 115)
            & (core[:, :, 1] >= 140) & (core[:, :, 2] >= 215)
        ).mean()) if core.size else 0.0
        if cyan < 0.10:
            continue
        # Gold/orange "xxm" distance text to the right of the diamond confirms the quest marker.
        gx1, gy1 = int(bx + bw), max(0, by - int(bh * 0.6))
        gx2, gy2 = min(w, int(bx + bw + w * 0.10)), min(h, by + int(bh * 1.6))
        gold = 0.0
        if gx2 > gx1 and gy2 > gy1:
            gp = hsv[gy1:gy2, gx1:gx2]
            gold = float(((gp[:, :, 0] >= 15) & (gp[:, :, 0] <= 45)
                          & (gp[:, :, 1] >= 90) & (gp[:, :, 2] >= 150)).mean())
        # Mandatory: the metres text next to it — without it we'd match floating blue crystals.
        if gold < 0.012:
            continue
        score = area + 400.0 * scale_ref
        if score > best_score:
            best_score = score
            best = (round(cx, 4), round(cy, 4))
    return best


def select_best_waypoint(
    image: Image.Image,
    target_name: str = "nearest_quest",
    *,
    profiles_path: Path = DEFAULT_WAYPOINTS_PATH,
) -> dict[str, Any]:
    """Choose the best waypoint candidate on the map frame using local guide features."""
    profiles = load_waypoint_profiles(profiles_path)
    profile = profiles.get(target_name) or profiles.get("nearest_quest") or {
        "kind": "waypoint",
        "strategy": "nearest_to_quest_circle",
        "search_region": [0.06, 0.08, 0.73, 0.90],
    }
    region = tuple(profile.get("search_region") or (0.06, 0.08, 0.73, 0.90))
    quest_xy = detect_quest_circle(image, search_region=region)
    candidates = detect_waypoints(image, search_region=region)
    if not candidates:
        return {"ok": False, "reason": "no_waypoints_detected", "quest_xy": list(quest_xy) if quest_xy else None, "candidates": []}

    want_kind = profile.get("kind", "waypoint")
    prefer_dir = profile.get("prefer_direction")
    if want_kind == "statue":
        pool = [c for c in candidates if c["kind"] == "statue"]
        if not pool:
            return {
                "ok": False,
                "reason": "no_statue_detected",
                "quest_xy": list(quest_xy) if quest_xy else None,
                "candidates": candidates[:5],
            }
    else:
        pool = list(candidates)

    ref_xy = quest_xy or (0.5, 0.5)
    def _rank_key(c: dict[str, Any]) -> float:
        dist = math.hypot(c["x"] - ref_xy[0], c["y"] - ref_xy[1])
        # Slight penalty if waypoint is literally covered by the quest diamond center (<0.012)
        if dist < 0.012:
            dist += 0.05
        if prefer_dir == "right" and c["x"] < ref_xy[0]:
            dist += 0.08
        elif prefer_dir == "left" and c["x"] > ref_xy[0]:
            dist += 0.08
        return dist - 0.04 * c["score"]

    pool.sort(key=_rank_key)
    # Hard proximity guard: when targeting nearest_quest / ruins_upper_bridge,
    # NEVER fall back to a far-away waypoint (> 0.065 normalized map distance from quest_xy / map center)!
    if profile.get("strategy") == "nearest_to_quest_circle" and want_kind != "statue":
        near_pool = [c for c in pool if math.hypot(c["x"] - ref_xy[0], c["y"] - ref_xy[1]) <= 0.065]
        if near_pool:
            pool = near_pool
    chosen = pool[0]
    return {
        "ok": True,
        "target": target_name,
        "profile_label": profile.get("label", target_name),
        "quest_xy": list(quest_xy) if quest_xy else None,
        "chosen": chosen,
        "ranked": pool[:2],
        "candidate_count": len(candidates),
    }


def detect_popup_waypoint_rows(image: Image.Image) -> list[dict[str, Any]]:
    """Detect ``传送锚点`` / ``七天神像`` rows inside the right-side stacked-icon popup list.

    Strictly restricts to the popup icon column (x=0.664..0.696, y=0.50..0.86) AND verifies
    that a dark translucent pill bar with white Chinese text sits immediately to the right
    (x=0.700..0.810), preventing background map waypoints behind the popup from being mispicked!
    """
    raw_hits = detect_waypoints(image, search_region=(0.664, 0.50, 0.696, 0.86))
    if not raw_hits:
        return []
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    verified: list[dict[str, Any]] = []
    for hit in raw_hits:
        cy = hit["y"]
        y1, y2 = max(0, int(h * (cy - 0.018))), min(h, int(h * (cy + 0.018)))
        x1, x2 = int(w * 0.698), int(w * 0.815)
        bar = hsv[y1:y2, x1:x2]
        if bar.size == 0:
            continue
        dark_bg = float((bar[:, :, 2] <= 110).mean())
        white_txt = float(((bar[:, :, 2] >= 200) & (bar[:, :, 1] <= 55)).mean())
        if dark_bg >= 0.45 and white_txt >= 0.025:
            verified.append({**hit, "popup_dark_bg": round(dark_bg, 3), "popup_white_txt": round(white_txt, 3)})
    verified.sort(key=lambda r: (-r["score"], r["y"]))
    return verified


def execute_teleport(
    actuator,
    target_ref: WindowRef,
    *,
    target_name: str = "nearest_quest",
    x: float | None = None,
    y: float | None = None,
    region: str | None = None,
    map_name: str | None = None,
    kind: str | None = None,
    preferred_screen_xy: tuple[float, float] | list[float] | None = None,
    expected_area: str | None = None,
    profiles_path: Path = DEFAULT_WAYPOINTS_PATH,
    out_dir: Path | None = None,
    step_prefix: str = "",
    use_coordinate_navigator: bool = True,
) -> dict[str, Any]:
    """Run deterministic auto-teleport via the 6-stage CoordinateTeleportNavigator (BGI-style).

    Supports:
    - Legacy visual profiles (``nearest_quest``, ``ruins_upper_bridge``, ``new_kijie_city``, ``nearest_statue_heal``)
    - Named coordinate waypoints / aliases in ``guides/waypoints.json`` v2
    - Explicit world coordinates (``x``, ``y``, optional ``region`` / ``map_name`` / ``kind``)
    """
    if use_coordinate_navigator:
        from .map_navigator import CoordinateTeleportNavigator

        nav = CoordinateTeleportNavigator(profiles_path=profiles_path)
        return nav.execute(
            actuator,
            lambda: capture_window(target_ref),
            target_name=target_name,
            x=x,
            y=y,
            region=region,
            map_name=map_name,
            kind=kind,
            preferred_screen_xy=preferred_screen_xy,
            expected_area=expected_area,
            out_dir=out_dir,
            step_prefix=step_prefix,
        )

    # Legacy single-viewport fallback path (retained when use_coordinate_navigator=False)
    t0 = time.monotonic()
    profiles = load_waypoint_profiles(profiles_path)
    profile = profiles.get(target_name) or profiles.get("nearest_quest") or {}
    trace: list[dict[str, Any]] = []

    def _snap(tag: str) -> Image.Image:
        im = capture_window(target_ref)
        if out_dir is not None:
            try:
                im.save(out_dir / f"{step_prefix}tp-{tag}.jpg", quality=86)
            except Exception:
                pass
        return im

    # 1. Open map only if not already open
    frame = _snap("01-start")
    mstate = is_map_open(frame)
    trace.append({"stage": "check_map", **mstate})
    if not mstate["open"]:
        actuator.execute({"kind": "key_tap", "key": "m", "hold_ms": 120})
        actuator._sleep_guarded(0.85)
        frame = _snap("02-opened")
        mstate = is_map_open(frame)
        trace.append({"stage": "after_m", **mstate})
        if not mstate["open"]:
            return {"ok": False, "tool": "teleport_waypoint", "reason": "map_failed_to_open", "trace": trace}

    # 2. If yellow quest sidebar is covering the right side, close it cleanly so waypoints aren't occluded
    if mstate.get("has_sidebar"):
        actuator.execute({"kind": "click_client", "x": CLOSE_SIDEBAR_XY[0], "y": CLOSE_SIDEBAR_XY[1], "button": "left"})
        actuator._sleep_guarded(0.45)
        frame = _snap("03-sidebar-closed")

    # 3. Optional zoom adjustment from local guide profile
    zoom_clicks = int(profile.get("zoom_clicks", 0))
    if zoom_clicks != 0:
        zx, zy = ZOOM_IN_XY if zoom_clicks > 0 else ZOOM_OUT_XY
        for _ in range(min(5, abs(zoom_clicks))):
            actuator.execute({"kind": "click_client", "x": zx, "y": zy, "button": "left"})
            actuator._sleep_guarded(0.25)
        frame = _snap("04-zoomed")

    # 4. Detect & select best waypoint (zoom out up to 2 times if none visible; for statue also try surface toggle)
    sel = select_best_waypoint(frame, target_name=target_name, profiles_path=profiles_path)
    if not sel["ok"] and profile.get("kind") == "statue":
        # If on an underground sub-map, try switching to the surface layer (mountain icon at x=0.958, y=0.435)
        actuator.execute({"kind": "click_client", "x": 0.958, "y": 0.435, "button": "left"})
        actuator._sleep_guarded(0.55)
        frame = _snap("04-surface-layer")
        sel = select_best_waypoint(frame, target_name=target_name, profiles_path=profiles_path)
    if not sel["ok"]:
        for z_try in range(2):
            actuator.execute({"kind": "click_client", "x": ZOOM_OUT_XY[0], "y": ZOOM_OUT_XY[1], "button": "left"})
            actuator._sleep_guarded(0.35)
            frame = _snap(f"04-zoomout-{z_try+1}")
            sel = select_best_waypoint(frame, target_name=target_name, profiles_path=profiles_path)
            if sel["ok"]:
                break
    trace.append({"stage": "select_waypoint", **sel})
    if not sel["ok"]:
        return {"ok": False, "tool": "teleport_waypoint", "reason": sel.get("reason", "no_waypoint"), "trace": trace}

    # Try up to 2 proximity-filtered waypoint candidates until the bottom-right "传送" panel reliably opens
    ranked_candidates = sel.get("ranked") or [sel["chosen"]]
    chosen = ranked_candidates[0]
    btn: dict[str, Any] = {"visible": False}
    for cand_idx, cand in enumerate(ranked_candidates[:2], 1):
        chosen = cand
        actuator.execute({"kind": "click_client", "x": cand["x"], "y": cand["y"], "button": "left"})
        actuator._sleep_guarded(0.55)
        frame = _snap(f"05-selected-{cand_idx}")
        btn = detect_transfer_button(frame)
        trace.append({"stage": f"check_transfer_btn_{cand_idx}", "xy": [cand["x"], cand["y"]], **btn})
        if btn["visible"]:
            break

        # Check right-side stacked-icon popup list (e.g., 传送锚点 / 标记) with dark-pill+text verification!
        popup_hits = detect_popup_waypoint_rows(frame)
        if profile.get("kind") == "statue":
            popup_hits = [p for p in popup_hits if p["kind"] == "statue"] or popup_hits
        if popup_hits:
            row_hit = popup_hits[0]
            popup_x = min(0.82, row_hit["x"] + 0.05)
            popup_y = row_hit["y"]
            actuator.execute({"kind": "click_client", "x": popup_x, "y": popup_y, "button": "left"})
            actuator._sleep_guarded(0.55)
            frame = _snap(f"06-popup-picked-{cand_idx}")
            btn = detect_transfer_button(frame)
            trace.append({
                "stage": f"check_transfer_btn_after_popup_{cand_idx}",
                "popup_xy": [round(popup_x, 4), round(popup_y, 4)],
                "popup_hits": len(popup_hits),
                **btn,
            })
            if btn["visible"]:
                break

    # A stray map click may have opened the 标记 pin editor, whose 确定 shares TRANSFER_BTN_XY.
    # Esc it first; never click the bottom-right slot while the pin editor is open.
    if btn.get("is_pin_editor"):
        actuator.execute({"kind": "key_tap", "key": "esc", "hold_ms": 80})
        actuator._sleep_guarded(0.35)
        frame = _snap("05-pin-dismissed")
        btn = detect_transfer_button(frame)
        trace.append({"stage": "pin_editor_dismissed", "still_open": bool(btn.get("is_pin_editor"))})
        if btn.get("is_pin_editor"):
            return {"ok": False, "tool": "teleport_waypoint", "reason": "pin_editor_stuck", "trace": trace}

    # Hard gate: the button must read "传送" via OCR before any click is sent
    # (its icon/style may differ between UI versions, so appearance is not required).
    transfer_text = ""
    try:
        from .map_vision import windows_native_ocr
        crop = frame.crop((int(frame.width * 0.70), int(frame.height * 0.88), frame.width, frame.height))
        transfer_text = "".join(str(it.get("text") or "") for it in windows_native_ocr(crop, timeout_s=8.0))
    except Exception:
        transfer_text = ""
    trace.append({"stage": "transfer_text_check", "ocr": transfer_text[:40], "recognized": "传送" in transfer_text})
    if "传送" not in transfer_text:
        return {"ok": False, "tool": "teleport_waypoint", "reason": "transfer_text_not_recognized", "trace": trace}

    # 5. Click bottom-right "传送" button + fallback [F] hotkey if map stays open, then wait until world HUD returns
    actuator.execute({"kind": "click_client", "x": TRANSFER_BTN_XY[0], "y": TRANSFER_BTN_XY[1], "button": "left"})
    actuator._sleep_guarded(0.75)
    check_after_click = capture_window(target_ref)
    if is_map_open(check_after_click).get("open") and detect_transfer_button(check_after_click).get("visible"):
        # Genshin displays [F] hotkey on the "传送" button — use F as deterministic confirmation fallback
        actuator.execute({"kind": "key_tap", "key": "f", "hold_ms": 120})
        trace.append({"stage": "transfer_confirm_f_fallback", "triggered": True})

    arrived = False
    deadline = time.monotonic() + 14.0
    while time.monotonic() < deadline:
        actuator._sleep_guarded(0.60)
        cur = capture_window(target_ref)
        hud = inspect_hud(cur)
        if hud.get("minimap_present") and hud.get("hp_bar_present") and not is_map_open(cur).get("open"):
            arrived = True
            if out_dir is not None:
                try:
                    cur.save(out_dir / f"{step_prefix}tp-07-arrived.jpg", quality=88)
                except Exception:
                    pass
            break

    return {
        "ok": arrived,
        "tool": "teleport_waypoint",
        "target": target_name,
        "clicked_xy": [chosen["x"], chosen["y"]],
        "arrived_world": arrived,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "trace": trace,
    }


def detect_party_health(image: Image.Image) -> dict[str, Any]:
    """Check active character HP and right-side party slots for dead/low-HP members."""
    hud = inspect_hud(image)
    if not hud.get("minimap_present") or not hud.get("hp_bar_present"):
        return {"in_world": False, "active_hp": None, "dead_slots": [], "needs_heal": False}

    active_hp = hud.get("hp_ratio")
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # Right-side 4 party slots: exact HP-bar y-centers at 16:9 are 0.275, 0.360, 0.445, 0.530.
    # The active character's key badge (x=0.967..0.980) is dark/translucent (lowest mean brightness),
    # while inactive slots have bright solid white number badges.
    slot_ys = (0.275, 0.360, 0.445, 0.530)
    badge_ys = (0.262, 0.348, 0.435, 0.520)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    badge_means = [
        float(gray[int(h * (by - 0.012)):int(h * (by + 0.012)), int(w * 0.967):int(w * 0.980)].mean())
        for by in badge_ys
    ]
    active_slot_idx = int(np.argmin(badge_means)) + 1 if badge_means else 1

    dead_slots: list[int] = []
    for idx, ry in enumerate(slot_ys, 1):
        if idx == active_slot_idx:
            continue
        y1, y2 = int(h * (ry - 0.012)), int(h * (ry + 0.012))
        x1, x2 = int(w * 0.862), int(w * 0.918)
        bar = hsv[y1:y2, x1:x2]
        if bar.size == 0:
            continue
        # Bright neon-lime / red HP bar (V >= 155 rejects dark green tree leaves behind party slots!)
        alive_px = (
            ((bar[:, :, 0] >= 35) & (bar[:, :, 0] <= 75) & (bar[:, :, 1] >= 80) & (bar[:, :, 2] >= 155))
            | (((bar[:, :, 0] <= 18) | (bar[:, :, 0] >= 165)) & (bar[:, :, 1] >= 110) & (bar[:, :, 2] >= 150))
        ).mean()
        p_roi = rgb[int(h * (ry - 0.03)):int(h * (ry + 0.015)), int(w * 0.92):int(w * 0.96)]
        slot_present = float(p_roi.std()) > 18.0 if p_roi.size else False
        if slot_present and alive_px < 0.02:
            dead_slots.append(idx)

    low_active = (active_hp is not None and active_hp < 0.35)
    return {
        "in_world": True,
        "active_slot": active_slot_idx,
        "active_hp": round(float(active_hp), 3) if active_hp is not None else None,
        "dead_slots": dead_slots,
        "needs_heal": bool(low_active or dead_slots),
    }


def load_heal_statue_config(path: Path = DEFAULT_WAYPOINTS_PATH) -> dict[str, Any]:
    """Load the dedicated BGI-equivalent Statue of The Seven heal config from guides/waypoints.json."""
    default_cfg: dict[str, Any] = {
        "point_id": "sumeru_dendro_statue",
        "name": "七天神像-草",
        "region": "须弥",
        "area": "道成林",
        "bgi_id": 471,
        "map_name": "Teyvat",
        "teleport_xy": [2297.883, -823.918],
        "statue_xy": [2294.501, -826.339],
        "target_zoom": 3.5,
        "hp_restore_duration_s": 5.0,
        "approach_fallback_walk_ms": 950,
        "approach_extra_wait_s": 3.0,
    }
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cfg = raw.get("heal_statue")
        if isinstance(cfg, dict):
            return {**default_cfg, **cfg}
    except Exception:
        pass
    return default_cfg


def detect_minimap_statue_offset(image: Image.Image) -> tuple[float, float] | None:
    """Return normalized (dx, dy) from minimap center to the nearest cyan Statue icon on the minimap.

    Positive dx = statue is to the EAST (right); negative dy = statue is to the NORTH (up).
    Returns None when no statue orb is visible on the minimap.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    cx, cy = int(w * 0.0875), int(h * 0.1145)
    rad = int(min(w, h) * 0.095)
    x1, y1 = max(0, cx - rad), max(0, cy - rad)
    x2, y2 = min(w, cx + rad), min(h, cy + rad)
    roi = rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    # Soft sky-cyan statue orb (excluding hyper-saturated player arrow at center)
    mask = (
        (hsv[:, :, 0] >= 84)
        & (hsv[:, :, 0] <= 110)
        & (hsv[:, :, 1] >= 65)
        & (hsv[:, :, 1] <= 172)
        & (hsv[:, :, 2] >= 160)
    ).astype(np.uint8) * 255
    # Mask out center player arrow (radius ~14px)
    rcx, rcy = cx - x1, cy - y1
    cv2.circle(mask, (rcx, rcy), max(10, int(rad * 0.19)), 0, -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_offset: tuple[float, float] | None = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 24 or area > 700:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (0.55 <= (bw / max(1, bh)) <= 1.75):
            continue
        sx = bx + bw * 0.5
        sy = by + bh * 0.5
        if math.hypot(sx - rcx, sy - rcy) > rad * 0.92:
            continue
        if area > best_area:
            best_area = area
            best_offset = (round((sx - rcx) / max(1, rad), 3), round((sy - rcy) / max(1, rad), 3))
    return best_offset


def _is_party_healed(health: dict[str, Any]) -> bool:
    if not health.get("in_world"):
        return False
    if health.get("dead_slots"):
        return False
    active_hp = health.get("active_hp")
    if active_hp is not None and active_hp < 0.90:
        return False
    return True


def execute_statue_heal(
    actuator,
    target_ref: WindowRef,
    *,
    region: str | None = None,
    statue_target: str | None = None,
    profiles_path: Path = DEFAULT_WAYPOINTS_PATH,
    out_dir: Path | None = None,
    step_prefix: str = "",
    check_health: bool = False,
) -> dict[str, Any]:
    """On-demand tool: teleport to the dedicated BGI-equivalent Statue of The Seven (须弥·化城郭 七天神像-草, id 471).

    By default (``check_health=False``), avoids continuous HP scanning: it teleports to the
    configured statue and waits ``hp_restore_duration_s`` (5.0s, matching BGI) for automatic
    revive & HP restoration. Set ``check_health=True`` to enable pre/post health polling and
    minimap-guided approach fallback.
    """
    cfg = load_heal_statue_config(profiles_path)
    heal_region = region or cfg.get("region") or "须弥"
    heal_target = statue_target or cfg.get("point_id") or "sumeru_dendro_statue"
    restore_wait_s = max(0.0, float(cfg.get("hp_restore_duration_s", 5.0)))
    approach_walk_ms = max(300, int(cfg.get("approach_fallback_walk_ms", 650)))
    approach_wait_s = max(0.0, float(cfg.get("approach_extra_wait_s", 3.0)))

    health_before = None
    if check_health:
        try:
            health_before = detect_party_health(capture_window(target_ref))
        except Exception:
            health_before = {"in_world": False, "active_hp": None, "dead_slots": [], "needs_heal": False}

    res = execute_teleport(
        actuator,
        target_ref,
        target_name=heal_target,
        region=heal_region,
        kind="statue",
        profiles_path=profiles_path,
        out_dir=out_dir,
        step_prefix=step_prefix,
        preferred_screen_xy=cfg.get("preferred_screen_xy") if statue_target is None else None,
        expected_area=cfg.get("area") if (region is None and statue_target is None) else None,
    )
    res["tool"] = "teleport_statue_heal"
    res["statue_name"] = cfg.get("name", "七天神像-草")
    res["bgi_id"] = cfg.get("bgi_id", 471)
    res["heal_region"] = heal_region
    res["waited_s"] = 0.0

    if not res.get("ok"):
        return res

    if not check_health:
        if restore_wait_s > 0:
            actuator._sleep_guarded(restore_wait_s)
            res["waited_s"] = round(restore_wait_s, 2)
        return res

    res["health_before"] = health_before
    res["approach_attempts"] = 0
    res["healed"] = False

    def _poll_heal(duration_s: float) -> dict[str, Any]:
        polls = max(1, int(math.ceil(duration_s)))
        step_s = duration_s / polls if polls > 0 else 0.0
        latest: dict[str, Any] = {"in_world": False, "active_hp": None, "dead_slots": [], "needs_heal": True}
        for _ in range(polls):
            if step_s > 0:
                actuator._sleep_guarded(step_s)
            latest = detect_party_health(capture_window(target_ref))
            if _is_party_healed(latest):
                return latest
        return latest

    health_after = _poll_heal(restore_wait_s)

    # Approach-statue fallback: if spawning slightly outside the statue aura, step gently toward
    # the statue (using minimap statue icon offset if visible) and re-poll instead of running blindly.
    for attempt in range(2):
        if _is_party_healed(health_after):
            break
        res["approach_attempts"] += 1
        try:
            cur_im = capture_window(target_ref)
            offset = detect_minimap_statue_offset(cur_im)
            if offset is not None:
                dx, dy = offset
                keys: list[str] = []
                if dy < -0.15:
                    keys.append("w")
                elif dy > 0.15:
                    keys.append("s")
                if dx < -0.15:
                    keys.append("a")
                elif dx > 0.15:
                    keys.append("d")
                if not keys:
                    keys = ["w"]
            else:
                keys = ["w"] if attempt == 0 else ["a"]
            actuator.execute({"kind": "walk", "keys": keys, "duration_ms": approach_walk_ms, "sprint": False})
        except Exception:
            break
        health_after = _poll_heal(approach_wait_s)

    res["health_after"] = health_after
    res["healed"] = _is_party_healed(health_after)
    return res
