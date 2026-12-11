"""Match a live mini-map against recorded walkthrough frames.

The mini-map is the one part of the screen that says where the character is *on
the walkthrough's own map*, so it is the cheapest way to answer "am I at the lamp
yet" without world coordinates. Everything here is in reference-video pixels,
normalized so the mini-map radius is 112 px: a fix means "this frame sits 4.1 px
from reference frame 46", which is enough to ask "at the lamp?" and never enough
to claim metres.

Both sides are matched, not assumed: a similarity transform is estimated from
mutual SIFT correspondences restricted to an annulus, so the rotating player
arrow, the compass ring and the HUD text cannot vote. A fit is reported only
when it has enough inliers, enough spatial spread (a transform from one cluster
of identical rocks is luck, not localization) and a high inlier ratio.

Nothing in this module captures a screen or sends input.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

MID = 112.0
PATCH = 225
RING = (24.0, 86.0)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Measured on a 1152x648 client capture; the HUD scales with the client, so the
# fallback is a ratio, not a pixel count. Used only when circle detection fails.
HUD_CENTER = (0.0881, 0.1134)
HUD_RADIUS = 0.0487


class LocateError(ValueError):
    """The locator was configured or fed something it cannot use."""


@dataclass(frozen=True, slots=True)
class Fix:
    """Where one live frame sits in the reference video's mini-map."""

    index: int
    offset: tuple[float, float]
    inliers: int
    mutual: int
    residual_px: float
    scale: float
    span_px: tuple[float, float]
    age_s: float = 0.0
    raw: tuple[float, float] | None = None
    local_offset: tuple[float, float] | None = None
    rotation_deg: float = 0.0  # live -> route, clockwise on a y-down image

    @property
    def confidence(self) -> float:
        return self.inliers / self.mutual if self.mutual else 0.0

    def as_dict(self) -> dict:
        out = {'index': self.index, 'offset': [round(v, 2) for v in self.offset],
               'inliers': self.inliers, 'mutual': self.mutual,
               'residual_px': round(self.residual_px, 3),
               'scale': round(self.scale, 4),
               'span_px': [round(v, 1) for v in self.span_px],
               'confidence': round(self.confidence, 3),
               'age_s': round(self.age_s, 2), 'rotation_deg': round(self.rotation_deg, 3)}
        if self.local_offset is not None:
            out['local_offset'] = [round(v, 2) for v in self.local_offset]
        if self.raw is not None and self.raw != self.offset:
            out['raw_offset'] = [round(v, 2) for v in self.raw]
        return out

    def with_age(self, age_s: float) -> 'Fix':
        return replace(self, age_s=age_s)

    def shifted(self, origin: tuple[float, float]) -> 'Fix':
        """Subtract the landing bias in the common route chart, not in tile space."""
        if not any(origin):
            return self
        corrected = (self.offset[0] - origin[0], self.offset[1] - origin[1])
        return replace(self, offset=corrected, raw=self.raw or self.offset)


def _cv():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - exercised by a missing extra
        raise LocateError(
            'mini-map matching needs OpenCV: pip install opencv-python-headless') from exc
    return cv2


def _sift():
    cv2 = _cv()
    # A low contrast threshold keeps faint snow terrain; the annulus mask and the
    # reciprocal check do the noise rejection instead.
    return cv2.SIFT_create(contrastThreshold=0.02)


def annulus() -> np.ndarray:
    """Mask that keeps terrain and drops the arrow, the rim and the quest pips."""
    yy, xx = np.mgrid[:PATCH, :PATCH]
    radius = np.hypot(xx - MID, yy - MID)
    return ((radius > RING[0]) & (radius < RING[1])).astype('uint8') * 255


def hud_circle(frame) -> tuple[float, float, float]:
    """Locate the mini-map circle; fall back to the measured HUD ratios.

    A wrong circle is worse than a missing one, so the result is checked against
    where the HUD draws it and rejected when it is nowhere near.
    """
    cv2 = _cv()
    width, height = frame.size
    gray = np.asarray(frame.convert('L'))
    box = (int(width * 0.24), int(height * 0.32))
    patch = gray[:box[1], :box[0]]
    blur = cv2.GaussianBlur(patch, (5, 5), 1.2)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=80,
                               param1=90, param2=25, minRadius=int(width * 0.03),
                               maxRadius=int(width * 0.075))
    want = (width * HUD_CENTER[0], height * HUD_CENTER[1], width * HUD_RADIUS)
    if circles is not None:
        cx, cy, radius = (float(v) for v in circles[0][0])
        if (abs(cx - want[0]) < width * 0.02 and abs(cy - want[1]) < height * 0.03
                and width * 0.03 < radius < width * 0.075):
            return cx, cy, radius
    return want


def patch(frame, *, center=None, radius=None) -> tuple[np.ndarray, np.ndarray]:
    """Warp the mini-map into a 225 px patch with radius 112; returns gray, colour."""
    cv2 = _cv()
    if center is None or radius is None:
        cx, cy, r = hud_circle(frame)
        center = center or (cx, cy)
        radius = radius or r
    if radius <= 0:
        raise LocateError('mini-map radius must be positive')
    scale = MID / radius
    matrix = np.c_[np.eye(2) * scale, np.array([MID, MID]) - scale * np.asarray(center)]
    gray = np.asarray(frame.convert('L'))
    colour = np.asarray(frame.convert('RGB'))[:, :, ::-1]
    return (cv2.warpAffine(gray, matrix, (PATCH, PATCH)),
            cv2.warpAffine(colour, matrix, (PATCH, PATCH)))


def _transform(src, dst) -> dict | None:
    """Estimate the similarity between two keypoint sets, or refuse."""
    cv2 = _cv()
    keys_a, desc_a = src
    keys_b, desc_b = dst
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = {m.queryIdx: m.trainIdx
               for m, n in matcher.knnMatch(desc_a, desc_b, k=2) if m.distance < .72 * n.distance}
    if not forward:
        return None
    backward = {m.queryIdx: m.trainIdx
                for m, n in matcher.knnMatch(desc_b, desc_a, k=2) if m.distance < .72 * n.distance}
    pairs = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    if len(pairs) < 6:
        return None
    left = np.float32([keys_a[a].pt for a, _ in pairs])
    right = np.float32([keys_b[b].pt for _, b in pairs])
    matrix, mask = cv2.estimateAffinePartial2D(left, right, method=cv2.RANSAC,
                                               ransacReprojThreshold=2.0)
    if matrix is None:
        return None
    used = mask.ravel().astype(bool)
    error = np.linalg.norm(left[used] @ matrix[:, :2].T + matrix[:, 2] - right[used], axis=1)
    centre = matrix[:, :2] @ np.array([MID, MID]) + matrix[:, 2] - np.array([MID, MID])
    return {'linear': matrix[:, :2], 'mutual': len(pairs), 'inliers': int(used.sum()),
            'residual_px': float(np.median(error)),
            'offset': (float(centre[0]), float(centre[1])),
            'scale': float(np.sqrt(abs(np.linalg.det(matrix[:, :2])))),
            'span_px': (float(np.ptp(left[used, 0])), float(np.ptp(left[used, 1])))}


class Locator:
    """Reference frames plus the rules for accepting a match.

    ``fix`` tries frames near the previous answer first, because two frames a
    second apart share almost the whole mini-map and a full scan would happily
    jump to a look-alike ridge on the other side of the valley. The full scan is
    only a recovery path, and its result still has to clear the same bar.
    """

    def __init__(self, frames: Sequence[Path], *, min_inliers: int = 18,
                 min_span: float = 40.0, min_ratio: float = 0.55, geometry=None):
        if not frames:
            raise LocateError('no reference frames')
        self.frames = [Path(p) for p in frames]
        self.min_inliers = min_inliers
        self.min_span = min_span
        self.min_ratio = min_ratio
        # Reference frames are cropped with the geometry recorded for them. A
        # Hough guess here would silently search a different part of the map.
        self.geometry = tuple(float(v) for v in geometry) if geometry else None
        self.poses = None  # indexed tile -> (tile-local to atlas linear map, center in atlas)
        self.live_geometry = None
        self._sift = _sift()
        self._mask = annulus()
        self._cache: list[tuple] = []
        for path in self.frames:
            self._cache.append(self._read(path))

    # -- construction --------------------------------------------------------
    @classmethod
    def from_dir(cls, folder, *, first: int = 1, last: int | None = None,
                 pattern: str = 'f{:03d}.jpg', geometry=None, **kwargs) -> 'Locator':
        folder = Path(folder)
        if not folder.is_dir():
            raise LocateError(f'no reference frame folder: {folder}')
        indices = range(first, (last if last is not None else 10_000) + 1)
        frames = [folder / pattern.format(i) for i in indices]
        frames = [p for p in frames if p.exists()]
        if not frames:
            raise LocateError(f'no frames named {pattern} in {folder}')
        locator = cls(frames, geometry=geometry, **kwargs)
        locator.indices = [first + i for i in range(len(frames))]
        return locator

    def _read(self, path: Path):
        from PIL import Image

        with Image.open(path) as image:
            gain = self.geometry
            gray, _ = patch(image.convert('RGB'),
                            center=gain[:2] if gain else None,
                            radius=gain[2] if gain else None)
        keys, desc = self._sift.detectAndCompute(gray, self._mask)
        return keys, desc

    # -- matching ------------------------------------------------------------
    def _accept(self, row: dict | None) -> bool:
        if row is None:
            return False
        if row['inliers'] < self.min_inliers:
            return False
        if min(row['span_px']) < self.min_span:
            return False
        return row['inliers'] / row['mutual'] >= self.min_ratio

    def _fit(self, source, targets: Iterable[int]) -> tuple[int, dict] | None:
        best = None
        for index in targets:
            row = _transform(source, self._cache[index])
            if not self._accept(row):
                continue
            if best is None or (row['inliers'], -row['residual_px']) > (best[1]['inliers'],
                                                                       -best[1]['residual_px']):
                best = (index, row)
        return best

    def fix(self, frame, *, prior: int | None = None, window: int = 4,
            scan: bool = True, geometry=None, targets=None) -> Fix | None:
        """Match one live frame. ``prior`` is a reference *position*, 0-based."""
        if geometry is None and self.live_geometry:
            # Fixed HUD: a Hough circle wandering onto terrain is false motion.
            w, h = frame.size
            if abs(w / h - 16 / 9) > 0.025:
                return None
            x, y, r = self.live_geometry
            geometry = (x*w, y*h, r*w)
        gray, _ = patch(frame, center=geometry[:2] if geometry else None,
                        radius=geometry[2] if geometry else None)
        source = self._sift.detectAndCompute(gray, self._mask)
        order = list(range(len(self._cache))) if targets is None else list(targets)
        if prior is not None and 0 <= prior < len(self._cache):
            near = [i for i in order if abs(i - prior) <= window]
            hit = self._fit(source, near)
            if hit is not None or not scan:
                return self._fix(*hit) if hit else None
        hit = self._fit(source, order)
        return self._fix(*hit) if hit else None

    def _fix(self, index: int, row: dict) -> Fix:
        offsets = getattr(self, 'indices', None)
        number = offsets[index] if offsets else index + 1
        local = row['offset']
        linear = row['linear']
        position = local
        if self.poses is not None:
            axes, center = self.poses[index]
            position = tuple(map(float, center + axes @ local))
            linear = axes @ linear
        return Fix(index=number, offset=position, inliers=row['inliers'],
                   mutual=row['mutual'], residual_px=row['residual_px'],
                   scale=float(np.hypot(linear[0, 0], linear[1, 0])), span_px=row['span_px'],
                   local_offset=local, rotation_deg=float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))))

    def position(self, fix: Fix) -> int:
        """0-based cache slot for a fix, so it can seed the next ``prior``."""
        offsets = getattr(self, 'indices', None)
        if offsets:
            return offsets.index(fix.index) if fix.index in offsets else 0
        return fix.index - 1


@dataclass(frozen=True, slots=True)
class Track:
    """Landmarks and the reference polyline, all in reference mini-map pixels."""

    route_id: str
    frames: dict[int, tuple[float, float]]
    landmarks: dict[str, tuple[float, float]]
    references: dict[str, int]
    reference: dict = None

    @classmethod
    def load(cls, path) -> 'Track':
        path = Path(path)
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('schema_version') != 1:
            raise LocateError(f'{path}: missing "schema_version": 1')
        frames = {int(k): (float(v[0]), float(v[1]))
                  for k, v in (data.get('frames') or {}).items()}
        landmarks, references = {}, {}
        for name, row in (data.get('landmarks') or {}).items():
            if not isinstance(row, dict) or 'offset' not in row:
                raise LocateError(f'{path}: landmark {name} needs an offset')
            landmarks[name] = (float(row['offset'][0]), float(row['offset'][1]))
            references[name] = int(row.get('frame') or 0)
        if not frames or not landmarks:
            raise LocateError(f'{path}: a track needs frames and landmarks')
        return cls(str(data.get('route_id') or path.stem), frames, landmarks, references,
                   dict(data.get('reference') or {}))

    def locator(self, *, root=None, **kwargs) -> 'Locator':
        """Build the matcher from the reference block this track was measured on."""
        block = self.reference or {}
        folder = block.get('frames')
        if not folder:
            raise LocateError('track has no reference.frames folder')
        folder = Path(root or PROJECT_ROOT) / folder
        centre = block.get('center') or []
        radius = block.get('radius')
        geometry = (float(centre[0]), float(centre[1]), float(radius)) if len(centre) == 2 and radius else None
        indices = sorted(self.frames)
        matcher = Locator([folder / (block.get('pattern') or 'f{:03d}.jpg').format(i)
                           for i in indices], geometry=geometry, **kwargs)
        matcher.indices = indices
        matcher.live_geometry = block.get('live_geometry_ratios')
        # Centered coordinates. Compose translation, zoom and rotation, not just
        # the frame number; e.g. a self-hit at the lamp has local offset zero.
        axes, center = np.eye(2), np.array(self.frames[indices[0]])
        poses = [(axes, center)]
        for i in range(1, len(indices)):
            edge = _transform(matcher._cache[i], matcher._cache[i-1])
            if not matcher._accept(edge):
                raise LocateError(f'unregistered route tiles {indices[i-1:i+1]}')
            center = center + axes @ edge['offset']
            axes = axes @ edge['linear']
            if np.linalg.norm(center-self.frames[indices[i]]) > 2.0:
                raise LocateError(f'tile {indices[i]} disagrees with declared route geometry')
            poses.append((axes, center))
        matcher.poses = poses
        return matcher

    def distance(self, fix: Fix, landmark: str) -> float:
        if landmark not in self.landmarks:
            raise LocateError(f'unknown landmark: {landmark}')
        target = np.array(self.landmarks[landmark])
        return float(np.linalg.norm(np.array(fix.offset) - target))

    def nearest(self, fix: Fix) -> tuple[int, float]:
        """Closest reference frame on the polyline, plus its pixel distance."""
        order = sorted(self.frames)
        point = np.array(fix.offset)
        best = min(order, key=lambda i: float(np.linalg.norm(np.array(self.frames[i]) - point)))
        return best, float(np.linalg.norm(np.array(self.frames[best]) - point))

    def progress(self, fix: Fix) -> dict:
        """Along-route fraction, the landmark behind and the one ahead."""
        order = sorted(self.frames)
        points = np.array([self.frames[i] for i in order])
        point = np.array(fix.offset)
        segment, along, total = 0, 0.0, 0.0
        best = (float('inf'), 0.0)
        for n in range(len(points) - 1):
            a, b = points[n], points[n + 1]
            span = float(np.linalg.norm(b - a))
            if span == 0:
                continue
            raw = float(np.dot(point - a, b - a) / (span * span))
            t = min(1.0, max(0.0, raw))
            dist = float(np.linalg.norm(a + (b - a) * t - point))
            if dist < best[0]:
                best = (dist, total + t * span)
                segment = n
            total += span
        travelled = best[1]
        behind = ahead = None
        for name, position in self.landmarks.items():
            near = min(range(len(points)),
                       key=lambda i: float(np.linalg.norm(points[i] - np.array(position))))
            mark = sum(float(np.linalg.norm(points[i + 1] - points[i]))
                       for i in range(near))
            if mark <= travelled + 1e-6:
                behind = name
            elif ahead is None:
                ahead = name
        return {'segment': segment, 'travelled_px': round(travelled, 2),
                'length_px': round(total, 2),
                'fraction': round(travelled / total, 3) if total else 0.0,
                'nearest_frame': self.nearest(fix)[0],
                'nearest_px': round(best[0], 2),
                'behind': behind, 'ahead': ahead}


class Tracker:
    """Stateful matcher: previous fix as a prior, reading age, start-anchored origin.

    The origin exists because the live HUD and the video mini-map are cropped
    with different geometry. That leaves a systematic few-pixel bias, which would
    otherwise read as "already 8 px along the route" while standing still at the
    statue -- fatal to a 9 px arrival radius. Anchoring uses the one place both
    sides agree on, the teleport landing, and subtracts it, so later readings are
    displacements from that landing rather than absolute estimates.

    ``age_s`` is carried on every fix so a controller can refuse to act on a
    stale reading: a fix is only valid for the frame it was computed from.
    """

    def __init__(self, locator: 'Locator', track: 'Track | None' = None, *,
                 grab=None, clock=None):
        import time as _time

        self.locator = locator
        self.track = track
        self.grab = grab
        self.clock = clock or _time.monotonic
        self.reset()

    def reset(self) -> None:
        self.prior: int | None = None
        self.origin = (0.0, 0.0)
        self.lost = 0
        self.last: Fix | None = None
        self.last_at = 0.0
        self.fixes = 0

    # -- track surface, so an executor can hold this instead of a Track ------
    @property
    def landmarks(self) -> dict:
        return self.track.landmarks if self.track else {}

    def distance(self, fix: Fix, landmark: str) -> float:
        return self.track.distance(fix, landmark)

    def progress(self, fix: Fix) -> dict:
        return self.track.progress(fix)

    # -- matching ------------------------------------------------------------
    def fix(self, frame) -> Fix | None:
        found = self.locator.fix(frame, prior=self.prior)
        return self._accept_fix(found)

    def recover(self, frame) -> Fix | None:
        # Widen the tile search, not the motion envelope. No hidden re-capture
        # that would pair the new fix with an older main view or camera heading.
        return self._accept_fix(self.locator.fix(frame, prior=None))

    def _accept_fix(self, found) -> Fix | None:
        if found is None:
            self.lost += 1
            return None
        corrected = found.shifted(self.origin)
        if self.last is not None and np.linalg.norm(np.subtract(corrected.offset, self.last.offset)) > 8:
            self.lost += 1
            return None
        self.prior = self.locator.position(found)
        self.last, self.last_at = corrected, self.clock()
        self.lost = 0
        self.fixes += 1
        return corrected

    def fresh(self, fix: Fix | None, *, max_age_s: float = 1.5) -> bool:
        if fix is None:
            return False
        return (self.clock() - self.last_at) <= max_age_s

    def anchor(self, samples: int = 3, *, landmark: str = 'statue',
               limit_px: float | None = None) -> dict:
        """Measure the origin at the start point and check we are really there.

        Returns a receipt; ``anchor(limit_px=...)`` refuses a start that is not
        near the landmark, which is the difference between "the run failed" and
        "the run started in the wrong place".
        """
        if self.grab is None:
            raise LocateError('anchoring needs a grab() that returns a frame')
        offsets, rows = [], []
        for _ in range(max(1, samples)):
            found = self.locator.fix(self.grab(), prior=self.prior)
            if found is None:
                continue
            self.prior = self.locator.position(found)
            offsets.append(found.offset)
            rows.append(found.as_dict())
        if not offsets:
            return {'ok': False, 'reason': 'no fix at the start point', 'samples': rows}
        array = np.array(offsets)
        self.origin = (float(np.median(array[:, 0])), float(np.median(array[:, 1])))
        receipt = {'ok': True, 'origin': [round(v, 2) for v in self.origin],
                   'samples': rows, 'spread_px': float(np.ptp(array, axis=0).max())}
        if landmark and self.track is not None:
            distance = float(np.linalg.norm(np.array(self.origin)
                                            - np.array(self.track.landmarks[landmark])))
            receipt['distance_to'] = {landmark: round(distance, 2)}
            if limit_px is not None:
                receipt['ok'] = distance <= limit_px
                receipt['reason'] = None if receipt['ok'] else (
                    f'start is {distance:.1f} px from {landmark}, limit {limit_px:g}')
        if len(rows) < min(2, samples) or receipt['spread_px'] > 1.5:
            receipt.update(ok=False, reason='missing or unstable landing samples')
        # A prior measured before anchoring is still valid: the anchor only
        # shifts the reported offset, never which reference frame matched.
        self.lost = 0
        return receipt


def describe(fix: Fix | None, track: Track | None = None) -> str:
    """One line for a trace or a model brief."""
    if fix is None:
        return 'mini-map fix: none (position unknown)'
    line = (f'mini-map fix: reference frame {fix.index}, {fix.inliers}/{fix.mutual} inliers, '
            f'offset ({fix.offset[0]:+.1f}, {fix.offset[1]:+.1f}) ref px')
    if track is not None:
        row = track.progress(fix)
        line += (f'; {row["fraction"] * 100:.0f}% along the reference walk, '
                 f'next landmark {row["ahead"] or "end"}')
        for name in track.landmarks:
            line += f'; {name} {track.distance(fix, name):.1f} px'
    return line
