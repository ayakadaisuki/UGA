"""Pure image registration for bounded device-aim suggestions; never sends input.

Anchor boxes identify stable architecture in a reference image, not HUD, rays,
markers or a foreground device. The caller owns their semantic selection and
provides a measured signed gain in current pixels per input unit. No result is
an assertion of receiver activation or quest completion.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _grey(image, width):
    rgb = np.asarray(image.convert('RGB'))
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(grey, (width, round(grey.shape[0] * width / grey.shape[1])), interpolation=cv2.INTER_AREA)


def _unit_point(value):
    return len(value) == 2 and all(math.isfinite(float(v)) and 0 <= v <= 1 for v in value)


def suggest_correction(current, reference, *, anchors, target, sight, gain,
                       limit=430, deadband=10):
    """Register >=2 independent architectural crops and suggest a bounded delta.

    All points/boxes are normalized to their own image. Gain is signed *current*
    pixels per mouse unit; positive gain maps a right/down error to positive
    input. ``deadband`` is measured in current pixels. Unknown/ambiguous imagery
    returns ``ok=False`` with no ``dx`` or ``dy``. The point is an inferred image
    target only, never a live-coordinate permission or an activation verdict.
    """
    fail = lambda reason, **details: dict(ok=False, reason=reason, **details)
    try:
        if len(anchors) < 2 or not _unit_point(target) or not _unit_point(sight):
            return fail('invalid_geometry')
        if len(gain) != 2 or any(not math.isfinite(float(g)) or abs(g) < 1e-6 for g in gain):
            return fail('invalid_gain')
        if not math.isfinite(limit) or limit <= 0 or not math.isfinite(deadband) or deadband < 0:
            return fail('invalid_bounds')
        if min(*current.size, *reference.size) < 64:
            return fail('image_too_small')
        if abs(current.width/current.height - reference.width/reference.height) > .08:
            return fail('aspect_mismatch')
        boxes = [tuple(float(x) for x in box) for box in anchors]
        if any(len(b) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in b)
               or b[0] >= b[2] or b[1] >= b[3] for b in boxes):
            return fail('invalid_anchor')
    except (TypeError, ValueError, AttributeError, OverflowError):
        return fail('invalid_arguments')

    # Normalize independently to a bounded working raster. The returned gain
    # calculation is converted back to the actual current image dimensions.
    width = min(800, current.width, reference.width)
    cur, ref = _grey(current, width), _grey(reference, width)
    rh, rw = ref.shape
    sources, destinations, matches = [], [], []
    for box in boxes:
        x1, y1, x2, y2 = (round(box[0]*rw), round(box[1]*rh), round(box[2]*rw), round(box[3]*rh))
        crop = ref[y1:y2, x1:x2]
        if min(crop.shape, default=0) < 12 or float(crop.std()) < 5:
            return fail('uninformative_anchor')
        candidates = []
        for scale in np.linspace(.88, 1.12, 13):
            tw, th = round(crop.shape[1]*scale), round(crop.shape[0]*scale)
            if tw >= cur.shape[1] or th >= cur.shape[0]:
                continue
            template = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
            response = cv2.matchTemplate(cur, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(response)
            candidates.append((score, loc, tw, th, scale, response))
        if not candidates:
            return fail('no_anchor_match')
        score, (x, y), tw, th, scale, response = max(candidates, key=lambda item: item[0])
        # A second distinct high peak makes the architectural crop ambiguous.
        response = response.copy()
        response[max(0,y-th//2):y+th//2+1, max(0,x-tw//2):x+tw//2+1] = -1
        runner_up = float(response.max())
        if score < .74 or score-runner_up < .045:
            return fail('weak_or_ambiguous_anchor', score=round(score,4), margin=round(score-runner_up,4))
        sources.append(((x1+x2)/2, (y1+y2)/2))
        destinations.append((x+tw/2, y+th/2))
        matches.append(dict(score=round(score,4), scale=round(float(scale),3),
                            center=[round((x+tw/2)/cur.shape[1],6), round((y+th/2)/cur.shape[0],6)]))

    src, dst = np.asarray(sources), np.asarray(destinations)
    a, b = src-src.mean(axis=0), dst-dst.mean(axis=0)
    if max(np.linalg.norm(a[i]-a[j]) for i in range(len(a)) for j in range(i)) < 35:
        return fail('anchors_too_close')
    scale = float((a*b).sum()/(a*a).sum())
    offset = dst.mean(axis=0)-scale*src.mean(axis=0)
    residual = float(np.linalg.norm(scale*src+offset-dst,axis=1).max())
    if not .88 <= scale <= 1.12 or residual > 5 or any(abs(m['scale']-scale) > .09 for m in matches):
        return fail('inconsistent_anchor_geometry', residual=round(residual,3), scale=round(scale,4))
    # Require pair directions as well as lengths to agree, disallowing flips,
    # independent lookalikes and a rotated/unrelated camera context.
    for i in range(len(src)):
        for j in range(i):
            expected = scale*(src[i]-src[j])
            observed = dst[i]-dst[j]
            if np.linalg.norm(expected-observed) > max(5, .055*np.linalg.norm(expected)):
                return fail('inconsistent_anchor_pose')
    pixel = scale*np.array([target[0]*rw,target[1]*rh])+offset
    point = pixel/np.array([cur.shape[1],cur.shape[0]])
    if not all(0 <= x <= 1 for x in point):
        return fail('target_outside_image')
    error = (point-np.asarray(sight))*[current.width,current.height]
    raw = [0. if abs(e) <= deadband else float(e/g) for e,g in zip(error,gain)]
    delta = [max(-limit,min(limit,v)) for v in raw]
    return dict(ok=True, point=[round(float(v),6) for v in point],
                dx=round(delta[0],2), dy=round(delta[1],2),
                error_px=[round(float(v),2) for v in error],
                clamped=any(abs(v)>limit for v in raw),
                scale=round(scale,5), residual_px=round(residual*current.width/width,3),
                anchors=matches, scope='image-only-suggestion')
