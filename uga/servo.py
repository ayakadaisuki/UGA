"""Walk a recorded route with the keyboard, steering on the measured distance.

The client's 9B holds a key for 200 ms out of every five seconds -- its training
protocol is a 200 ms block and our decision loop is 20x slower -- so it twitches
instead of walking. That is a policy-rate problem and no amount of localisation
fixes it. So walking is done here.

The first attempt at this steered on the *direction* of the measured
displacement, and failed on this terrain: near a cliff or a rail the character
slides, so the displacement points somewhere other than the camera, and the
heading estimate jumped by 100 degrees a cycle. The distance to the landmark,
by contrast, is a scalar that does not care why the character moved. So this
version steers on that scalar only: walk, measure, and if the distance stopped
falling, turn and try again. It needs no knowledge of mouse sensitivity, no
camera yaw, and no world coordinates -- just "closer" and "not closer".

It decides nothing about success: the caller owns "am I at the lamp".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .native import LOOK_LIMIT


def bearing(vector) -> float:
    """Compass bearing in degrees: 0 = north, 90 = east (mini-map is north-up)."""
    east, south = float(vector[0]), float(vector[1])
    return math.degrees(math.atan2(east, -south)) % 360.0


def wrap(angle: float) -> float:
    """Shortest signed difference, in (-180, 180]."""
    return (angle + 180.0) % 360.0 - 180.0


@dataclass
class Gait:
    """How hard to walk, how hard to turn, and when to call it blocked."""

    pulse_ms: int = 1000
    near_pulse_ms: int = 380
    near_px: float = 10.0
    turn_deg: float = 45.0
    turn_grow_deg: float = 15.0
    turn_max_deg: float = 60.0
    tol_deg: float = 20.0
    gain_prior: float = 0.12          # degrees per mouse pixel, refined online
    gain_bounds: tuple[float, float] = (0.02, 0.9)
    improved_px: float = 0.25
    moved_px: float = 1.0
    blocked_px: float = 0.45
    heading_px: float = 5.0
    back_off_ms: int = 500


@dataclass
class Walker:
    """Hold a bearing measured from the mini-map; nothing here is world space."""

    track: object
    driver: object
    landmark: str = 'lamp'
    gait: Gait = field(default_factory=Gait)
    sleeper: object = None

    last_pos: tuple[float, float] | None = None
    anchor_pos: tuple[float, float] | None = None
    heading: float | None = None
    swept: float = 0.0
    best_px: float | None = None
    prev_px: float | None = None
    turn_deg: float = 0.0
    side: int = 1
    fails: int = 0
    blocked: int = 0
    walks: int = 0
    turns: int = 0
    gain: float | None = None
    sign: int = 1
    pending: dict | None = None
    history: list[dict] = field(default_factory=list)

    def reset(self) -> None:
        self.last_pos = None
        self.heading = None
        self.best_px = None
        self.prev_px = None
        self.anchor_pos = None
        self.fails = 0
        self.blocked = 0
        self.pending = None

    # -- one control cycle ---------------------------------------------------
    def act(self, fix) -> dict:
        pos = tuple(fix.offset)
        offset = np.array(self.track.landmarks[self.landmark]) - np.array(pos)
        distance = float(np.linalg.norm(offset))
        moved = 0.0 if self.last_pos is None else float(
            np.linalg.norm(np.array(pos) - np.array(self.last_pos)))
        self.last_pos = pos
        # One map pixel of displacement is worth tens of degrees of bearing error,
        # so the heading is read from an accumulated 5 px of travel, not from the
        # last few frames. Short hops are recorded but do not update it.
        if self.anchor_pos is None:
            self.anchor_pos = pos
        travel = np.array(pos) - np.array(self.anchor_pos)
        if float(np.linalg.norm(travel)) >= self.gait.heading_px:
            self._measure(bearing(travel))
            self.anchor_pos = pos
        self.best_px = distance if self.best_px is None else min(self.best_px, distance)

        out = {'kind': 'walk', 'fix': fix.as_dict(), 'remaining_px': round(distance, 2),
               'moved_px': round(moved, 2),
               'heading': None if self.heading is None else round(self.heading, 1),
               'want_bearing': round(bearing(offset), 1), 'best_px': round(self.best_px, 2),
               'sign': self.sign, 'gain': None if self.gain is None else round(self.gain, 4)}

        # Two cycles without displacement while walking: something is in the way.
        if moved < self.gait.blocked_px and self.walks:
            self.blocked += 1
            if self.blocked >= 2:
                self.blocked = 0
                self._back_off()
                step = self.gait.turn_max_deg * self.side
                self._turn(step)
                out.update(kind='blocked', turn_deg=round(step, 1),
                           dx=self.pending['dx'] if self.pending else 0)
                return out
        else:
            self.blocked = 0

        if self.heading is None:
            pulse = self._pulse(distance)
            self._hold(pulse)
            self.walks += 1
            out.update(kind='probe', pulse_ms=pulse)
            return out

        error = wrap(bearing(offset) - self.heading)
        out['error_deg'] = round(error, 1)
        if abs(error) > self.gait.tol_deg:
            step = max(-self.gait.turn_max_deg, min(self.gait.turn_max_deg, error))
            self._turn(step)
            out.update(kind='turn', turn_deg=round(step, 1),
                       dx=self.pending['dx'] if self.pending else 0)
            return out

        pulse = self._pulse(distance)
        self._hold(pulse)
        self.walks += 1
        out.update(kind='walk', pulse_ms=pulse)
        return out

    def _measure(self, observed: float) -> None:
        """Fold a displacement bearing into the heading, and learn from turns.

        The mouse-to-degrees gain and the sign of the axis are not documented and
        differ per client and per DPI setting, so they are read off the result of
        the last deliberate turn. A client whose horizontal axis is inverted would
        otherwise turn away from the route forever.
        """
        if self.pending is not None and self.heading is not None:
            actual = wrap(observed - self.heading)
            if abs(actual) >= 3.0:
                wanted = self.pending['deg']
                if actual * wanted < 0:
                    self.sign *= -1
                pixels = abs(self.pending['dx'])
                if pixels:
                    gain = abs(actual) / pixels
                    low, high = self.gait.gain_bounds
                    if low <= gain <= high:
                        self.gain = gain if self.gain is None else (
                            0.7 * self.gain + 0.3 * gain)
                self.pending = None
                self.heading = observed
                return
        if self.heading is None or abs(wrap(observed - self.heading)) < 100.0:
            self.heading = observed

    # -- primitives ----------------------------------------------------------
    def _pulse(self, distance: float) -> int:
        return self.gait.near_pulse_ms if distance <= self.gait.near_px else self.gait.pulse_ms

    def _turn(self, degrees: float) -> None:
        gain = self.gain or self.gait.gain_prior
        pixels = int(round(abs(degrees) / gain)) * (1 if degrees > 0 else -1) * self.sign
        pixels = max(-LOOK_LIMIT, min(LOOK_LIMIT, pixels)) or self.sign
        self.driver.apply_look(pixels, 0)
        self.pending = {'deg': degrees, 'dx': pixels}
        self.turns += 1
        # A turn is only observable through a following displacement, so walk a
        # little as part of the same cycle.
        self._hold(min(self.gait.pulse_ms, 500))

    def _back_off(self) -> None:
        """Step back before turning: rotating in place against a rock keeps the
        same rock in front, which is how three trials in a row stayed wedged."""
        import time

        sleeper = self.sleeper or time.sleep
        self.driver.press('S')
        try:
            sleeper(self.gait.back_off_ms / 1000.0)
        finally:
            self.driver.release('S')
        self.anchor_pos = None

    def _hold(self, ms: int) -> None:
        import time

        sleeper = self.sleeper or time.sleep
        self.driver.press('W')
        try:
            sleeper(ms / 1000.0)
        finally:
            self.driver.release('W')

    def detour(self) -> dict:
        """Fixed side-step used when the policy has nothing better to say."""
        self.side *= -1
        step = self.gait.turn_max_deg * self.side
        self._turn(step)
        return {'kind': 'detour', 'deg': round(step, 1),
                'dx': self.pending['dx'] if self.pending else 0}
