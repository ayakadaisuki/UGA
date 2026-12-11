"""Read a coherent gold sparkle trail from a redacted RGB client frame.

No capture, model, input, or game state. A trail is not proof that the ground
under it is walkable, that it leads to the selected quest, or that any part
outside the frame continues in a particular direction.
"""
from __future__ import annotations

from math import hypot
from typing import NamedTuple

from PIL import Image, ImageChops


class _Point(NamedTuple):
    x: float
    y: float
    strong: bool
    flare: bool


def _threshold(channel, level):
    return channel.point([0] * level + [255] * (256 - level))


def _components(points, width):
    while points:
        group = [points.pop()]
        for i in group:
            for shift in (-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1):
                j = i + shift
                if j in points:
                    points.remove(j)
                    group.append(j)
        yield group


def _points(image):
    w, h = image.size
    # Exclude the top HUD and bottom character/skill bars. Keep the full road
    # width except for a narrow margin, and the side HUD out of the search.
    y0 = round(.32 * h)
    scene = image.crop((0, y0, w, round(.92 * h)))
    r, g, b = scene.split()
    lightness = ImageChops.darker(r, g)
    yellow = ImageChops.subtract(lightness, b)
    mask = ImageChops.darker(_threshold(lightness, 192), _threshold(yellow, 93))
    # A flare core is lemon yellow (R and G rise together), not a saturated
    # orange HUD diamond or pale warm light like the hovering companion.
    mask = ImageChops.darker(mask, ImageChops.difference(r, g).point([255] * 26 + [0] * 230))
    if mask.histogram()[255] > .02 * scene.width * scene.height:
        return []  # broad saturated fog, UI, etc.; do not search its fragments

    coords = set()
    for i, hit in enumerate(mask.tobytes()):
        if hit:
            y, x = divmod(i, w)
            if 2 <= x < w - 2 and not (x > .81 * w and y + y0 < .56 * h):
                coords.add(i)

    gold = yellow.load()
    light = lightness.load()
    result = []
    size_scale = h / 540
    for group in _components(coords, w):
        if len(group) > 200 * size_scale ** 2:
            continue
        core = [divmod(i, w) for i in group]
        ys, xs = zip(*core)
        gw, gh = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
        if max(gw, gh) > .055 * h or max(gw, gh) > 4 * min(gw, gh):
            continue
        # Use the center of the bright core, not the entire yellow bloom.
        x, y = sum(xs) / len(xs), sum(ys) / len(ys)
        cx, cy = round(x), round(y)
        radius = max(round(h / 100), (max(gw, gh) + 1) // 2 + 2)
        if not (radius <= cx < w - radius and radius <= cy < scene.height - radius):
            continue
        diag = max(1, round(radius * .707))
        surround = [(cx+dx, cy+dy) for dx, dy in ((radius, 0), (-radius, 0), (0, radius),
                    (0, -radius), (diag, diag), (diag, -diag), (-diag, diag), (-diag, -diag))]
        peak = max(gold[a, d] for d, a in core)
        contrast = peak - sum(gold[p] for p in surround) / len(surround)
        if peak < 126 or contrast < 49:
            continue
        bright = max(light[a, d] for d, a in core)
        strong = bright >= 230 and peak >= 146 and contrast >= 70
        # A resolved flare has thin arms (unlike a filled globe, strip or glyph).
        # Tiny distant points may contribute to a chain but cannot anchor one.
        flare = False
        if (strong and bright >= 248 and min(gw, gh) >= max(3, round(4 * size_scale))
                and len(group) <= .72 * gw * gh):
            # Resolve a bright center on both axes. A broken edge of a yellow
            # flower or painted glyph can have the same box and fill fraction.
            step = max(1, min(round(h / 135), round(min(gw, gh) / 4)))
            flare = (gold[cx, cy] >= peak - .38 * contrast
                     and min(gold[cx-step, cy], gold[cx+step, cy],
                             gold[cx, cy-step], gold[cx, cy+step]) >= peak - .62 * contrast)
        result.append(_Point(x, y + y0, strong, flare))
    return result


def _chain(points, h):
    # Each directed edge points up the image. Retain the best chain ending in
    # that edge (instead of simply linking components / averaging a light blob).
    # This admits smooth bends with relatively sparse near stars, but does not
    # walk across gaps or collect a zigzag of unrelated bright objects.
    if not 6 <= len(points) <= 160:
        return []
    points = sorted(points, key=lambda p: (-p.y, p.x))
    incoming = [[] for _ in points]
    matches = []
    for i, a in enumerate(points):
        max_gap = h * (.119 + .14 * max(0., a.y / h - .43))
        for j in range(i + 1, len(points)):
            b = points[j]
            dx, dy = b.x - a.x, a.y - b.y
            if dy > max_gap:
                break
            dist = hypot(dx, dy)
            if not .008 * h <= dist <= max_gap or dy < .07 * dist:
                continue
            ux, uy = dx / dist, dy / dist
            value = (1.0 if b.strong else .63) + 1.7 * dy / h - .75 * (dist / max_gap) ** 2
            best = ((1.0 if a.strong else .63) + value, (i, j))
            for score, path, vx, vy in incoming[i]:
                alignment = ux*vx + uy*vy
                if alignment < .12:
                    continue
                weight = score + value - .70 * (1 - alignment)
                if weight > best[0]:
                    best = weight, path + (j,)
            score, path = best
            incoming[j].append((score, path, ux, uy))
            if len(path) >= 6 and points[path[0]].y - b.y >= .10 * h:
                if (sum(points[k].strong for k in path) >= max(4, (len(path) + 1) // 2)
                        and sum(points[k].flare for k in path) >= 2):
                    matches.append((score, path))
    if not matches:
        return []
    score, best = max(matches)
    support = set(best)
    for rival_score, rival in matches:
        if rival_score >= .88 * score and len(support.intersection(rival)) * 2 < min(len(best), len(rival)):
            return []  # comparable but different chain; no unique evidence
    return [points[k] for k in best]


def _band(x):
    return 'left' if x < .4 else 'right' if x > .6 else 'center'


def trail_hint(image: Image.Image) -> dict | None:
    """Return lower/upper image evidence, or None if no coherent trail is visible.

    ``near_x`` and ``far_x`` locate the lower and upper supported sparkles,
    normalized to client width, not distance, world coordinates or destinations.
    ``near_band``/``far_band`` are their screen-width bands; ``point_count`` is
    the number of distinct bright cores in the selected chain.
    """
    if (not isinstance(image, Image.Image) or image.mode != 'RGB' or image.height < 320
            or not 1.3 <= image.width / image.height <= 2.65):
        return None
    if image.height > 540:
        image = image.resize((round(image.width * 540 / image.height), 540), Image.Resampling.LANCZOS)
    chain = _chain(_points(image), image.height)
    if not chain:
        return None
    near, far = (round((p.x + .5) / image.width, 4) for p in (chain[0], chain[-1]))
    return dict(near_x=near, far_x=far, near_band=_band(near), far_band=_band(far),
                point_count=len(chain))
