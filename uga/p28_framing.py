"""Single-frame, lamp-only camera-framing suggestions for P28.

This is a view cue, not an arrival detector. It only fits the cap/upper-body
features from the native masked lamp template; it does not use a pet, map,
player pose, movement, or historical state. Returned dx/dy are small relative
mouse-look deltas (positive right/down), not target coordinates.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_ASSETS = Path(__file__).resolve().parents[1] / 'data/ui/p28-witness'
_FRAME_WIDTH = 960
_CAP_BOTTOM = 130  # canonicalized alpha template: cap and upper lamp body
_MIN_INLIERS = 7
_MIN_SPAN = (26.0, 35.0)
_LOOK_GAIN = 0.24


def _rgb(frame) -> np.ndarray:
    """Convert an image path, PIL image, or RGB(A) array to uint8 RGB."""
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


@lru_cache(maxsize=1)
def _template():
    """Load only the foreground cap/upper-body region of the native template."""
    with Image.open(_ASSETS / 'lamp-alpha.png') as image:
        patch = np.asarray(image.convert('RGBA').resize((110, 175), Image.Resampling.LANCZOS))
    rgb = patch[:_CAP_BOTTOM, :, :3]
    mask = np.uint8(patch[:_CAP_BOTTOM, :, 3] > 235) * 255
    sift = cv2.SIFT_create(contrastThreshold=.016)
    keys, desc = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask)
    return sift, keys, desc


def _scene_mask(height: int, width: int) -> np.ndarray:
    """Keep the gameplay image and exclude fixed HUD regions."""
    mask = np.zeros((height, width), np.uint8)
    mask[int(height * .10):int(height * .995), int(width * .04):int(width * .96)] = 255
    mask[:int(height * .30), :int(width * .24)] = 0  # minimap / quest HUD
    mask[:int(height * .64), int(width * .80):] = 0  # party list
    mask[int(height * .78):, int(width * .78):] = 0  # lower-right controls
    mask[int(height * .91):, int(width * .29):int(width * .63)] = 0  # status bars
    return mask


def suggest(frame) -> dict | None:
    """Suggest a small camera-look direction from one frame, or abstain.

    ``dx``/``dy`` are relative mouse-look deltas intended to bring the fitted
    lamp cap closer to the image center. Positive values mean right/down.
    This function never reports lamp visibility or arrival.
    """
    if frame is None:
        return None
    try:
        rgb0 = _rgb(frame)
    except (TypeError, ValueError, OSError):
        return None
    height, width = rgb0.shape[:2]
    if width < 160 or height < 90:
        return None

    scale = width / _FRAME_WIDTH
    scene_width = _FRAME_WIDTH
    scene_height = max(1, int(round(height / scale)))
    rgb = np.asarray(Image.fromarray(rgb0).resize((scene_width, scene_height), Image.Resampling.BILINEAR))
    mask = _scene_mask(scene_height, scene_width)
    sift, template_keys, template_desc = _template()
    if template_desc is None or len(template_keys) < _MIN_INLIERS:
        return None
    scene_keys, scene_desc = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask)
    if scene_desc is None or len(scene_keys) < 2:
        return None

    matches = cv2.BFMatcher().knnMatch(template_desc, scene_desc, k=2)
    good = [match for match, second in matches if match.distance < .76 * second.distance]
    # One scene feature must not vote twice for a repeated lamp detail.
    unique = {}
    for match in sorted(good, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match)
    pairs = list(unique.values())
    if len(pairs) < _MIN_INLIERS:
        return None

    src = np.float32([template_keys[item.queryIdx].pt for item in pairs])
    dst = np.float32([scene_keys[item.trainIdx].pt for item in pairs])
    transform, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if transform is None or inlier_mask is None:
        return None
    inliers = inlier_mask.ravel().astype(bool)
    count = int(inliers.sum())
    span = np.ptp(src[inliers], axis=0) if count else np.zeros(2)
    ratio = count / len(pairs)
    scale_fit = float(np.linalg.norm(transform[:, 0]))
    angle = float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
    if (count < _MIN_INLIERS or ratio < .52 or span[0] < _MIN_SPAN[0]
            or span[1] < _MIN_SPAN[1] or not .24 <= scale_fit <= 3.0
            or abs(angle) > 27):
        return None

    # The target is the center of the matched template cap/upper-body cue.
    target = transform @ np.array([55.0, _CAP_BOTTOM / 2, 1.0])
    target_x, target_y = float(target[0] * scale), float(target[1] * scale)
    center_x, center_y = width / 2.0, height / 2.0
    error_x, error_y = target_x - center_x, target_y - center_y
    if abs(error_x) < 30 and abs(error_y) < 30:
        return None

    confidence = (0.40 * ratio + 0.20 * min(count / 12.0, 1.0)
                  + 0.20 * min(float(span[0]) / 45.0, 1.0)
                  + 0.20 * min(float(span[1]) / 60.0, 1.0))
    if confidence < .64:
        return None
    dx = int(np.clip(round(error_x * _LOOK_GAIN), -400, 400))
    dy = int(np.clip(round(error_y * _LOOK_GAIN), -350, 350))
    if dx == 0 and dy == 0:
        return None
    return {
        'dx': dx,
        'dy': dy,
        'source': 'native_lamp_cap_local_features',
        'cue': 'lamp_cap_and_upper_body',
        'confidence': round(float(confidence), 3),
        'target_px': [round(target_x, 1), round(target_y, 1)],
    }
