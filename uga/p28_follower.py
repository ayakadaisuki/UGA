"""Route geometry and the experimental measured-camera follower.

A camera heading is an external observation, never deduced from displacement.
This mode refuses unknown yaw. The default response controller reuses Path but
does not require yaw. Neither pure policy can issue input or declare success.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

Point = tuple[float, float]


def wrap(angle: float) -> float:
    """Shortest signed difference, on (-180, 180]."""
    return (angle + 180.0) % 360.0 - 180.0


def bearing(vector: Sequence[float]) -> float:
    """Bearing of a route-frame vector: 0 = north, 90 = east, clockwise.

    ``offset`` is x east and y south (screen/mini-map axes), so north is -y.
    Raises on a zero vector: a zero vector has no bearing, and silently calling
    it 0 would point the character north.
    """
    east, south = float(vector[0]), float(vector[1])
    if not east and not south:
        raise ValueError('a zero vector has no bearing')
    return math.degrees(math.atan2(east, -south)) % 360.0


def _finite(value, what: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{what} must be a number, got {value!r}') from exc
    if not math.isfinite(out):
        raise ValueError(f'{what} must be finite, got {value!r}')
    return out


def _r(value, digits: int = 2):
    return None if value is None else round(float(value), digits)


@dataclass(frozen=True, slots=True)
class Path:
    """A polyline in reference mini-map pixels, with arc length on every vertex."""

    points: tuple[Point, ...]
    cumulative: tuple[float, ...]

    @classmethod
    def build(cls, points: Iterable[Sequence[float]]) -> 'Path':
        cleaned: list[Point] = []
        for raw in points:
            try:
                x, y = _finite(raw[0], 'waypoint x'), _finite(raw[1], 'waypoint y')
            except (IndexError, TypeError) as exc:
                raise ValueError(f'waypoint {raw!r} is not an (x, y) pair') from exc
            if cleaned and math.dist((x, y), cleaned[-1]) < 1e-9:
                continue                      # duplicate vertex, no length, no corner
            cleaned.append((x, y))
        if len(cleaned) < 2:
            raise ValueError('a route needs at least two distinct waypoints')
        cumulative = [0.0]
        for first, second in zip(cleaned, cleaned[1:]):
            cumulative.append(cumulative[-1] + math.dist(first, second))
        return cls(tuple(cleaned), tuple(cumulative))

    @property
    def length(self) -> float:
        return self.cumulative[-1]

    def point_at(self, distance: float) -> Point:
        """The point ``distance`` along the polyline, clamped to both ends."""
        distance = min(max(0.0, float(distance)), self.length)
        for index in range(len(self.points) - 1):
            if distance <= self.cumulative[index + 1] or index == len(self.points) - 2:
                span = self.cumulative[index + 1] - self.cumulative[index]
                fraction = 0.0 if span <= 0 else (distance - self.cumulative[index]) / span
                start, end = self.points[index], self.points[index + 1]
                return (start[0] + (end[0] - start[0]) * fraction,
                        start[1] + (end[1] - start[1]) * fraction)
        return self.points[-1]

    def segment_at(self, distance: float) -> int:
        distance = min(max(0.0, float(distance)), self.length)
        for index in range(len(self.points) - 1):
            if distance <= self.cumulative[index + 1] + 1e-12:
                return index
        return len(self.points) - 2

    def project(self, point: Sequence[float]) -> dict:
        """Nearest point on the polyline: along, signed cross, and which segment.

        ``cross`` is positive to the right of the travel direction, so a
        positive value means "off the line to the right" in the same axes the
        mini-map uses. Ties at a shared vertex resolve to the earlier segment,
        which keeps the reported segment from jumping at a corner.
        """
        px, py = _finite(point[0], 'offset x'), _finite(point[1], 'offset y')
        best: dict | None = None
        for index in range(len(self.points) - 1):
            ax, ay = self.points[index]
            bx, by = self.points[index + 1]
            ux, uy = bx - ax, by - ay
            squared = ux * ux + uy * uy
            fraction = 0.0 if squared <= 0 else max(
                0.0, min(1.0, ((px - ax) * ux + (py - ay) * uy) / squared))
            foot_x, foot_y = ax + ux * fraction, ay + uy * fraction
            gap = math.hypot(px - foot_x, py - foot_y)
            if best is None or gap < best['nearest_px'] - 1e-12:
                span = math.sqrt(squared)
                cross = 0.0 if span <= 0 else (ux * (py - ay) - uy * (px - ax)) / span
                best = {'segment': index, 't': fraction,
                        'along': self.cumulative[index] + span * fraction,
                        'cross': cross, 'nearest_px': gap,
                        'nearest': (foot_x, foot_y), 'vertex': index + 1}
        return best

    def past(self, point: Sequence[float]) -> float:
        """How far beyond the endpoint the point sits, along the last leg."""
        ax, ay = self.points[-2]
        bx, by = self.points[-1]
        ux, uy = bx - ax, by - ay
        span = math.hypot(ux, uy)
        if span <= 0:
            return 0.0
        px, py = _finite(point[0], 'offset x'), _finite(point[1], 'offset y')
        return max(0.0, ((px - bx) * ux + (py - by) * uy) / span)

    def behind(self, point: Sequence[float]) -> float:
        """How far before the start point the point sits, along the first leg."""
        ax, ay = self.points[0]
        bx, by = self.points[1]
        ux, uy = bx - ax, by - ay
        span = math.hypot(ux, uy)
        if span <= 0:
            return 0.0
        px, py = _finite(point[0], 'offset x'), _finite(point[1], 'offset y')
        return max(0.0, ((ax - px) * ux + (ay - py) * uy) / span)


class Follower:
    """One fresh camera observation -> one bounded turn, W pulse or stop."""
    needs_heading = True

    def __init__(self, track):
        self.path = Path.build(track.reference['approach_path'])
        self.vertex = 1
        self.pending = None
        self.gain = .12  # initial steering proposal only, checked after each turn
        self.misses = 0
        self.max_speed = 5.0

    def step(self, offset, heading_deg=None):
        def stop(reason, **extra):
            return dict(kind='stop', reason=reason, dx=0, walk_ms=0, **extra)
        if offset is None or not all(math.isfinite(v) for v in offset):
            return stop('unknown_position')
        p = tuple(offset)
        if heading_deg is None or not math.isfinite(heading_deg):
            self.pending = None
            return stop('unknown_heading')
        geo = self.path.project(p)
        if geo['nearest_px'] > 5:
            return stop('off_route')
        if self.pending:
            kind, old, angle, amount = self.pending
            self.pending = None
            moved = math.dist(old, p)
            if kind == 'turn':
                if moved > 1.2: return stop('unknown_turn_drift')
                measured = wrap(heading_deg-angle)/amount
                if .012 <= abs(measured) <= .8:
                    self.gain = measured
                else:
                    return stop('unknown_turn_response')
            else:
                if moved > 7: return stop('unexpected_motion')
                self.misses = self.misses+1 if moved < .22 else 0
                if self.misses >= 2: return stop('blocked')
                self.max_speed = max(5., min(10., moved*1000/amount*1.3))
        while self.vertex < len(self.path.points)-1 and math.dist(p,self.path.points[self.vertex]) <= 1.15:
            self.vertex += 1
        target = self.path.points[self.vertex]
        dist = math.dist(p,target)
        if self.vertex == len(self.path.points)-1 and dist <= 2.0:
            return stop('verify_arrival', inspect=True)
        desired = bearing([target[0]-p[0],target[1]-p[1]])
        error = wrap(desired-heading_deg)
        common = dict(segment=self.vertex-1, waypoint=list(target), cross=round(geo['cross'],2),
                      progress_px=round(geo['along'],2), desired_heading=round(desired,1),
                      error_deg=round(error,1))
        if abs(error) > 12.:
            dx = int(max(-900,min(900,round(max(-40.,min(40.,error))/self.gain))))
            self.pending = ('turn',p,heading_deg,dx)
            return dict(common, kind='turn', reason='align_with_segment', dx=dx, walk_ms=0)
        ms = int(min(650,max(120,(dist-.35)/self.max_speed*1000)))
        self.pending = ('walk',p,heading_deg,ms)
        return dict(common, kind='walk', reason='follow_segment', dx=0, walk_ms=ms)
