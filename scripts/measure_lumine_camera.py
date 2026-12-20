"""Offline yaw estimate from two 1280x720 world HUD screenshots.

Use settled frames of a stationary character with the same north-up minimap.
The bright HUD fan uncovers one radial strip and covers another. While the
two fans overlap, each strip spans the heading change. Their centre spacing
is the displayed fan aperture (about a quadrant here), independent of scene
FOV. Positive yaw is clockwise. No pitch, full turns or mechanism views.

Example: python scripts/measure_lumine_camera.py before.jpg after.jpg
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _strip(profile: np.ndarray) -> tuple[float, float]:
    """Circular contiguous width at half maximum and strip centre in degrees."""
    peak = int(profile.argmax())
    if profile[peak] < 8:
        raise ValueError('weak strip')
    middle = len(profile) // 2
    above = np.roll(profile, middle - peak) >= profile[peak] / 2
    outside = np.flatnonzero(~above)
    if not len(outside) or outside[0] > middle or outside[-1] < middle:
        raise ValueError('no isolated strip')
    lo = outside[outside < middle][-1] + 1
    hi = outside[outside > middle][0]
    if above.sum() - (hi - lo) > 30:
        raise ValueError('multiple strips')
    centre = (peak + (lo + hi - 1) / 2 - middle) / 10
    return float(hi - lo) / 10, float(centre % 360)


def measure_yaw(before: np.ndarray, after: np.ndarray) -> dict:
    """Input grayscale frames. Return diagnostics even if yaw is unresolved."""
    if before.shape != (720, 1280) or before.shape != after.shape:
        raise ValueError('Expected two 1280x720 grayscale frames')
    # Pixel centres in the archived HUD. Avoid the player arrow and outer icons.
    r = np.arange(16, 43)[:, None]
    angles = np.deg2rad(np.arange(3600) / 10)
    polar = cv2.remap(
        after.astype(np.float32) - before.astype(np.float32),
        (111.5 + r * np.sin(angles)).astype(np.float32),
        (83.5 - r * np.cos(angles)).astype(np.float32), cv2.INTER_LINEAR,
    )
    result = {'yaw_deg': None, 'bands': []}
    if np.max(np.abs(polar.mean(axis=0))) < 8:
        return dict(result, status='no_resolved_change')
    widths = []
    for band in (polar[:13], polar[13:]):
        profile = band.mean(axis=0)
        try:
            bright, entering = _strip(profile)
            dark, leaving = _strip(-profile)
        except ValueError as exc:
            return dict(result, status=str(exc))
        spacing = (entering - leaving + 180) % 360 - 180
        result['bands'].append(dict(bright_deg=bright, dark_deg=dark,
                                    spacing_deg=round(spacing, 2)))
        # The observed HUD has ~90 degrees between the two difference lobes.
        # Disjoint fans saturate the strip width, losing magnitude information.
        if not 82 <= abs(spacing) <= 98 or max(bright, dark) >= 82:
            return dict(result, status='ambiguous_fan_geometry')
        widths.extend([np.copysign(w, spacing) for w in (bright, dark)])
    if min(map(abs, widths)) < 3:
        return dict(result, status='below_resolution')
    if np.ptp(widths) > max(2, abs(np.mean(widths)) * 0.12):
        return dict(result, status='inconsistent_strips')
    return dict(result, status='estimated', yaw_deg=round(float(np.mean(widths)), 2))


def _load(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    return image


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    args = parser.parse_args()
    print(json.dumps(measure_yaw(_load(args.before), _load(args.after))))
