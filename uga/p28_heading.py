"""Conservative heading readers for the P28 mini-map.

``measure_heading`` deliberately does not guess a camera yaw from the blue
player marker or from motion: the available screenshots do not provide a
calibrated single-frame camera-cone truth.  It therefore returns ``deg=None``
until a camera-cone estimator is independently validated.

``measure_avatar`` is a separate visual measurement of the cyan avatar marker.
Its result is explicitly *not* the camera heading.  The marker can be read
when its tip is clear, and its direction is reported in the route convention:
0 degrees is up/north, increasing clockwise.

This module is offline-only; it never captures a screen or sends input.
"""

from __future__ import annotations

from pathlib import Path
import math

import numpy as np
from PIL import Image


# Geometry for the current 1920x1080 P28 live HUD, scaled with the frame.
_LIVE_CENTER = (167 / 1920, 126 / 1080)
_LIVE_RADIUS = 107 / 1920
# The recorded P28 reference video (f043) uses a different crop/UI layout.
_REF_CENTER = (113 / 768, 105 / 432)
_REF_RADIUS = 112 / 768

# Canonical Genshin minimap player arrow in units of mini-map radius (0 deg = up/north):
# front tip, slightly concave swallow-tail wings, and protruding central tail diamond.
_ARROW_POLY = np.array([
    [0.000, -0.118],
    [0.100, 0.066],
    [0.088, 0.072],
    [0.045, 0.056],
    [0.000, 0.092],
    [-0.045, 0.056],
    [-0.088, 0.072],
    [-0.100, 0.066],
], dtype=np.float32)
_TAIL_POLY = np.array([
    [0.000, 0.025],
    [0.048, 0.062],
    [0.000, 0.092],
    [-0.048, 0.062],
], dtype=np.float32)
_PATCH_SIZE = 49
_TMPL_SIZE = 31
_SEARCH_HALF_R = 0.24
_R_NORM = (_PATCH_SIZE - 1) / (2.0 * _SEARCH_HALF_R)
_COARSE_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _render_arrow_templates(cv2, angles_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t_size = _TMPL_SIZE
    c = (t_size - 1) / 2.0
    body_t = np.zeros((len(angles_deg), t_size, t_size), dtype=np.float32)
    tail_t = np.zeros((len(angles_deg), t_size, t_size), dtype=np.float32)
    yy, xx = np.ogrid[:t_size, :t_size]
    ring = (xx - c) ** 2 + (yy - c) ** 2 <= (0.140 * _R_NORM) ** 2
    for i, ang in enumerate(angles_deg):
        rad = math.radians(float(ang))
        ca, sa = math.cos(rad), math.sin(rad)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
        bpts = np.round((_ARROW_POLY @ rot.T) * _R_NORM + c).astype(np.int32)
        tpts = np.round((_TAIL_POLY @ rot.T) * _R_NORM + c).astype(np.int32)
        bm = np.zeros((t_size, t_size), dtype=np.uint8)
        tm = np.zeros((t_size, t_size), dtype=np.uint8)
        cv2.fillPoly(bm, [bpts], 1)
        cv2.fillPoly(tm, [tpts], 1)
        signed = np.where(bm > 0, 1.0, np.where(ring, -0.90, 0.0)).astype(np.float32)
        body_t[i] = signed / max(1.0, float(bm.sum()))
        tail_t[i] = tm.astype(np.float32) / max(1.0, float(tm.sum()))
    return body_t, tail_t


def _rgb(frame) -> np.ndarray:
    """Return an 8-bit RGB array from a PIL image, path, or RGB ndarray."""
    if isinstance(frame, (str, Path)):
        with Image.open(frame) as image:
            return np.asarray(image.convert('RGB'))
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert('RGB'))
    array = np.asarray(frame)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError('frame must be an RGB image, PIL image, or image path')
    array = array[:, :, :3]
    if np.issubdtype(array.dtype, np.floating):
        finite = array[np.isfinite(array)]
        if finite.size and finite.max() <= 1.0:
            array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8, copy=False)


def _geometry(width: int, height: int) -> tuple[float, float, float]:
    """Return player-marker center and mini-map radius for known P28 layouts."""
    if width <= 900 and height <= 600 and abs(width / height - 16 / 9) < 0.03:
        # The f043 reference is a 768x432 video frame with its own HUD crop.
        return width * _REF_CENTER[0], height * _REF_CENTER[1], width * _REF_RADIUS
    return width * _LIVE_CENTER[0], height * _LIVE_CENTER[1], width * _LIVE_RADIUS


def _unknown_avatar(reason: str, rotation_deg: float | None = None) -> dict:
    return {
        'deg': None,
        'source': 'avatar_arrow_unavailable',
        'confidence': 0.0,
        'reason': reason,
        'rotation_deg': rotation_deg,
    }


def measure_avatar(frame, rotation_deg: float = 0.0) -> dict:
    """Measure the cyan avatar arrow, not the camera, in the route angle frame.

    ``rotation_deg`` is the known clockwise screen/map rotation from the live
    image into the f043 route frame.  The returned ``deg`` is the image-space
    arrow bearing plus this correction, normalized to [0, 360).

    The detector thresholds only the cyan mini-map icon near the calibrated
    mini-map center, then finds the sharpest vertex of its convex hull as the
    arrow tip.  It abstains if that component, tip, or angular margin is weak.
    Confidence describes arrow-shape readability only; it is not evidence that
    the avatar arrow equals camera yaw.
    """
    try:
        correction = float(rotation_deg)
        if not math.isfinite(correction):
            return _unknown_avatar('rotation_deg must be finite', None)
        rgb = _rgb(frame)
    except (TypeError, ValueError, OSError) as exc:
        return _unknown_avatar(f'invalid frame or rotation: {exc}', None)

    height, width = rgb.shape[:2]
    if width < 32 or height < 32:
        return _unknown_avatar('frame is too small to contain the P28 mini-map', correction)

    try:
        import cv2
    except ImportError:
        return _unknown_avatar('OpenCV is unavailable; cannot isolate the avatar marker', correction)

    cx, cy, radius = _geometry(width, height)
    if radius < 8:
        return _unknown_avatar('mini-map geometry is too small', correction)

    global _COARSE_CACHE
    half = _SEARCH_HALF_R * radius
    pad = int(math.ceil(half)) + 2
    x0 = max(0, int(math.floor(cx)) - pad)
    y0 = max(0, int(math.floor(cy)) - pad)
    x1 = min(width, int(math.ceil(cx)) + pad + 1)
    y1 = min(height, int(math.ceil(cy)) + pad + 1)
    roi_rgb = rgb[y0:y1, x0:x1]
    roi_hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    rcx, rcy = cx - x0, cy - y0
    src_pts = np.array(
        [[rcx - half, rcy - half], [rcx + half, rcy - half], [rcx - half, rcy + half]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [[0, 0], [_PATCH_SIZE - 1, 0], [0, _PATCH_SIZE - 1]],
        dtype=np.float32,
    )
    affine = cv2.getAffineTransform(src_pts, dst_pts)
    rgb_patch = cv2.warpAffine(roi_rgb, affine, (_PATCH_SIZE, _PATCH_SIZE), flags=cv2.INTER_LINEAR)
    hsv_patch = cv2.warpAffine(roi_hsv, affine, (_PATCH_SIZE, _PATCH_SIZE), flags=cv2.INTER_LINEAR)

    cyan = (cv2.inRange(hsv_patch, (84, 130, 115), (103, 255, 255)) > 0).astype(np.float32)
    cyan_area = int(cyan.sum())
    if cyan_area < 35:
        return _unknown_avatar('no cyan player arrow near the calibrated mini-map center', correction)

    # Central tail diamond highlight breaks the 3-way +-120 deg triangle symmetry.
    bright = (
        (hsv_patch[:, :, 0] >= 80)
        & (hsv_patch[:, :, 0] <= 106)
        & (rgb_patch[:, :, 1] >= 205)
        & (rgb_patch[:, :, 2] >= 210)
        & (rgb_patch[:, :, 0] >= 40)
    ).astype(np.float32)

    if _COARSE_CACHE is None:
        coarse_angles = np.arange(0.0, 360.0, 4.0)
        _COARSE_CACHE = (coarse_angles, *_render_arrow_templates(cv2, coarse_angles))
    coarse_angles, body_t, tail_t = _COARSE_CACHE

    s_dim = _PATCH_SIZE - _TMPL_SIZE + 1
    sc_center = (s_dim - 1) / 2.0
    sy, sx = np.ogrid[:s_dim, :s_dim]
    shift_mask = (sx - sc_center) ** 2 + (sy - sc_center) ** 2 <= 7.5 ** 2

    scores = np.empty(len(coarse_angles), dtype=np.float32)
    for i in range(len(coarse_angles)):
        resp = cv2.matchTemplate(cyan, body_t[i], cv2.TM_CCORR) + 0.35 * cv2.matchTemplate(bright, tail_t[i], cv2.TM_CCORR)
        scores[i] = float(np.where(shift_mask, resp, -1e9).max())

    best_i = int(np.argmax(scores))
    best_coarse = float(coarse_angles[best_i])
    ang_dist = np.abs(((coarse_angles - best_coarse + 180.0) % 360.0) - 180.0)
    wing_margin = float(scores[best_i] - scores[ang_dist >= 60.0].max())

    fine_angles = (best_coarse + np.arange(-4.0, 4.5, 0.5)) % 360.0
    fine_bt, fine_tt = _render_arrow_templates(cv2, fine_angles)
    best_score = -1e9
    best_ang = best_coarse
    best_shift = (0.0, 0.0)
    for i in range(len(fine_angles)):
        resp = cv2.matchTemplate(cyan, fine_bt[i], cv2.TM_CCORR) + 0.35 * cv2.matchTemplate(bright, fine_tt[i], cv2.TM_CCORR)
        masked = np.where(shift_mask, resp, -1e9)
        idx = int(np.argmax(masked))
        val = float(masked.flat[idx])
        if val > best_score:
            best_score = val
            best_ang = float(fine_angles[i])
            best_shift = (float(idx % s_dim) - sc_center, float(idx // s_dim) - sc_center)

    if best_score < 0.45 or wing_margin < 0.035:
        return _unknown_avatar('arrow orientation is ambiguous; refusing an orientation guess', correction)

    image_deg = best_ang % 360.0
    deg = (image_deg + correction) % 360.0
    score_term = min(1.0, max(0.0, (best_score - 0.35) / 0.55))
    margin_term = min(1.0, max(0.0, wing_margin / 0.14))
    confidence = 0.55 * score_term + 0.45 * margin_term

    scale_px = (2.0 * half) / (_PATCH_SIZE - 1)
    acx = cx + best_shift[0] * scale_px
    acy = cy + best_shift[1] * scale_px
    rad = math.radians(image_deg)
    tip_px = [round(float(acx + math.sin(rad) * 0.118 * radius), 2),
              round(float(acy - math.cos(rad) * 0.118 * radius), 2)]

    return {
        'deg': round(deg, 2),
        'image_deg': round(image_deg, 2),
        'source': 'avatar_arrow',
        'role': 'avatar_not_camera',
        'confidence': round(float(confidence), 3),
        'rotation_deg': correction,
        'center_px': [round(float(cx), 2), round(float(cy), 2)],
        'tip_px': tip_px,
        'arrow_area_px': cyan_area,
        'match_score': round(float(best_score), 3),
        'wing_margin': round(float(wing_margin), 3),
    }


def measure_heading(frame, rotation_deg: float = 0.0) -> dict:
    """Return a calibrated camera heading, or explicitly abstain.

    The available P28 evidence shows that the cyan player arrow can remain
    fixed while the camera is turned, and the camera-cone overlay has no
    independent single-frame angular ground truth yet.  Consequently this
    implementation does *not* substitute the arrow, a motion vector, or a
    guessed cone center.  It provides the requested stable API and reports an
    unknown camera heading until an independently calibrated cone estimator is
    added.
    """
    try:
        correction = float(rotation_deg)
        if not math.isfinite(correction):
            correction = None
        else:
            correction = correction % 360.0
        # Validate the image surface without deriving any camera angle.
        rgb = _rgb(frame)
        dimensions = [int(rgb.shape[1]), int(rgb.shape[0])]
    except (TypeError, ValueError, OSError) as exc:
        correction = None
        dimensions = None
        reason = f'camera heading unknown: invalid frame or rotation ({exc})'
    else:
        reason = ('camera cone has no independently calibrated single-frame angle; '
                  'avatar arrow and displacement are not camera-heading substitutes')
    return {
        'deg': None,
        'source': 'camera_cone_unverified',
        'confidence': 0.0,
        'rotation_deg': correction,
        'frame_size': dimensions,
        'reason': reason,
    }
