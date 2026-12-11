"""Read a tracked gold quest diamond relative to the *camera* on the minimap.

PIL client screenshots only; no capture, IO, OCR, input, or assumed north-up
mode. All angles are clockwise in the displayed map raster, not world yaw.
Subtracting angles in the same raster also works when the map rotates. The
cyan arrow is the avatar, NOT the camera. The two fading edges of the camera
fan must independently be visible. None means do not steer on this reading.
A bearing is not proof of walkability, progress, range, or reachable altitude.
"""
from __future__ import annotations

import math
from PIL import Image


def _angle(x, y):
    return math.degrees(math.atan2(x, -y)) % 360


def _wrap(a):
    return (a + 180.) % 360. - 180.


def _groups(points):
    while points:
        part = [points.pop()]
        for x, y in part:
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    q = (x + i, y + j)
                    if q in points:
                        points.remove(q)
                        part.append(q)
        yield part


def _mean(points):
    return tuple(sum(c) / len(points) for c in zip(*points))


def _player(px):
    # Only the upper-left, height-scaled compact client HUD layout is supported.
    blue = {(x, y) for y in range(54, 90) for x in range(77, 115)
            for r, g, b in [px[x, y]] if r < 95 and g > 177 and b > 222}
    groups = [p for p in _groups(blue) if len(p) >= 30]
    if len(groups) != 1 or not 48 <= len(groups[0]) <= 110:
        return None
    p = groups[0]
    cx, cy = _mean(p)
    if math.hypot(cx - 96, cy - 72) > 7:
        return None
    # This triangular glyph has three corners; its brighter turquoise *rear*
    # identifies the tip. The silhouette alone admits 120-degree aliases.
    tail = [(x, y) for x, y in p if px[x, y][1] >= 249 and px[x, y][2] >= 248]
    if not 3 <= len(tail) <= len(p) * .32:
        return None
    tx, ty = _mean(tail)
    d = math.hypot(cx - tx, cy - ty)
    if not 2 <= d <= 5.5:
        return None
    dx, dy = (cx-tx)/d, (cy-ty)/d
    proj = [(x-cx)*dx + (y-cy)*dy for x, y in p]
    if max(proj) < 5 or max(proj) + min(proj) < .8:
        return None
    return cx, cy, _angle(dx, dy)


def _marker(px, cx, cy):
    # Seed only the bright inner gold, not the large pulsing outer diamond.
    gold = {(x, y) for x in range(round(cx)-58, round(cx)+59)
            for y in range(round(cy)-58, round(cy)+59)
            if (x-cx)**2 + (y-cy)**2 < 58**2
            for r, g, b in [px[x, y]] if r > 199 and g > 135 and b < 33 and r-g > 20}
    matches = []
    for p in _groups(gold):
        if not 2 <= len(p) <= 14:
            continue
        xs, ys = zip(*p)
        if max(xs)-min(xs) > 4 or max(ys)-min(ys) > 4:
            continue
        x, y = _mean(p)
        if math.hypot(x-cx, y-cy) < 11:
            continue  # overlapping the player / indeterminate bearing
        # Gold core is encircled by a dark brown moat and a second ochre
        # diamond. Require each diagonal side, not merely a yellow pixel.
        sides = 0
        for sx, sy in ((1,1), (1,-1), (-1,1), (-1,-1)):
            samples = [px[round(x + sx*t), round(y + sy*t)] for t in (1.5, 2., 2.5, 3.)]
            if any(52 <= r <= 185 and .48*r < g < .85*r and b < .48*g
                   for r, g, b in samples):
                sides += 1
        if sides == 4:
            matches.append((x, y, len(p)))
    return matches[0] if len(matches) == 1 else None


_RADII = tuple(range(14, 40, 2))
_RAYS = [(math.sin(math.radians(a)), -math.cos(math.radians(a))) for a in range(0,360,2)]


def _fan(px, cx, cy):
    # Across a fan edge, inside ~= outside + alpha(radius)*(white-outside).
    # In the bridge captures alpha is about .24 at r=20, .07 at r=40.
    # Terrain lines frequently give higher raw contrast than the fan; require
    # polarity, all RGB channels and radial falloff on BOTH boundaries.
    rays = [[px[round(cx + dx*r), round(cy + dy*r)] for r in _RADII] for dx, dy in _RAYS]
    def support(outside, inside):
        wins = 0
        for radius, out, inn in zip(_RADII, outside, inside):
            alpha = .405 - .0086 * radius
            if all(abs((b-a) - alpha*(255-a)) <= 5 + .32*alpha*(255-a)
                   for a, b in zip(out, inn)) and sum(inn)-sum(out) > 15:
                wins += 1
        return wins / len(_RADII)
    left, right = [], []
    for i in range(180):
        lo, hi = rays[(i-2) % 180], rays[(i+2) % 180]
        left.append(support(lo, hi))
        right.append(support(hi, lo))
    candidates = []
    for i, ls in enumerate(left):
        for width in range(42, 48):  # display footprint ~90 degrees
            rs = right[(i + width) % 180]
            if min(ls, rs) >= .30:
                score = .65*min(ls, rs) + .35*max(ls, rs)
                candidates.append((score, (2*i+width) % 360, ls, rs))
    if not candidates:
        return None
    score, angle, ls, rs = max(candidates)
    other = max((c[0] for c in candidates if abs(_wrap(angle-c[1])) > 12), default=0.)
    if score < .43 or other > score - .12:
        return None
    return angle, score, ls, rs, other


def read_compass(image: Image.Image) -> dict | None:
    """Return camera-relative error [-180,180), right positive, or None.

    center_px / target_px are [x,y] in the original client screenshot. Scores
    are observed support fractions, NOT calibrated probabilities. heading_deg,
    target_deg and player_deg are in map-display coordinates (up=0, right=90).
    Never substitute player_deg for a missing camera heading. During a pure
    camera turn, validate that error changes oppositely to the turn and does
    not merely remain locked to the arrow; stop if the response is inconsistent.
    """
    if not isinstance(image, Image.Image) or image.height < 460 or not 1.50 <= image.width/image.height <= 2.65:
        return None
    # Fullscreen can preserve the window's render aspect with symmetric black
    # bars. HUD coordinates scale with the active render height, not the HWND.
    # Accept only near-uniform, nearly symmetric bars; ordinary dark terrain
    # must not silently shift the minimap. Keep output points in HWND pixels.
    rgb = image.convert('RGB')
    # The serializer masks chat at left and UID at right, including bar pixels.
    # The untouched central half must independently show symmetric black bars.
    samples = range(round(rgb.width * .32), round(rgb.width * .82), max(1, rgb.width // 128))
    def black_row(y):
        return all(max(rgb.getpixel((x, y))) <= 5 for x in samples)
    top = bottom = 0
    limit = image.height // 16
    while top < limit and black_row(top):
        top += 1
    while bottom < limit and black_row(image.height - 1 - bottom):
        bottom += 1
    if top == limit or bottom == limit or abs(top - bottom) > 2:
        top = bottom = 0
    s = (image.height - top - bottom) / 622
    # Analyze only this small ROI and normalize both axes by the same factor.
    box = (0, top, round(164*s), top + round(140*s))
    crop = image.crop(box).convert('RGB').resize((164,140), Image.Resampling.BICUBIC)
    px = crop.load()
    player = _player(px)
    if player is None:
        return None
    cx, cy, arrow = player
    marker = _marker(px, cx, cy)
    if marker is None:
        return None
    fan = _fan(px, cx, cy)
    if fan is None:
        return None
    x, y, core = marker
    heading, score, left, right, runner = fan
    target = _angle(x-cx, y-cy)
    def source_xy(x, y):
        return [round((x+.5)*box[2]/164-.5,2), round(top + (y+.5)*(box[3]-top)/140-.5,2)]
    return {'error_deg': round(_wrap(target-heading), 2), 'heading_deg': float(heading),
            'target_deg': round(target,2), 'player_deg': round(arrow,2),
            'center_px': source_xy(cx,cy), 'target_px': source_xy(x,y),
            'heading_source': 'camera_fan', 'fan_score': round(score,3),
            'fan_edge_scores': [round(left,3), round(right,3)],
            'fan_runner_up': round(runner,3), 'marker_core_pixels': core}
