"""The walking servo, checked against a simulated character before it drives one.

The simulation is deliberately simple and deliberately not shared with the
walker: a position, a heading, and a speed. If the controller only works when it
knows the same numbers the simulation knows, it is not a controller.
"""

from unittest import TestCase
import math

import numpy as np

from uga.minimap import Fix
from uga.servo import Gait, Walker, bearing, wrap


class World:
    """A character on a north-up map: W moves along the heading, look turns it."""

    def __init__(self, *, deg_per_px=0.10, speed=6.0, start=(0.0, 0.0), heading=0.0):
        self.pos = np.array(start, dtype=float)
        self.heading = heading
        self.deg_per_px = deg_per_px
        self.speed = speed
        self.pressed = False
        self.looks = []
        self.held_ms = 0.0

    # driver surface
    @property
    def held(self):
        return ('W',) if self.pressed else ()

    def press(self, key):
        self.pressed = True

    def release(self, key):
        self.pressed = False

    def release_all(self):
        self.pressed = False

    def apply_look(self, dx, dy=0):
        self.looks.append(dx)
        self.heading = (self.heading + dx * self.deg_per_px) % 360.0

    def sleep(self, seconds):
        if not self.pressed:
            return
        self.held_ms += seconds * 1000
        radians = math.radians(self.heading)
        self.pos += np.array([math.sin(radians), -math.cos(radians)]) * self.speed * seconds

    def fix(self):
        return Fix(43, (float(self.pos[0]), float(self.pos[1])), 160, 161, 0.2, 1.0,
                   (150.0, 140.0))


class FakeTrack:
    def __init__(self, landmark):
        self.landmarks = {'lamp': landmark}


def drive(world, landmark, *, cycles=80, gait=None, arrived_px=3.0):
    walker = Walker(FakeTrack(landmark), world, landmark='lamp',
                    gait=gait or Gait(), sleeper=world.sleep)
    trail = []
    for _ in range(cycles):
        out = walker.act(world.fix())
        trail.append(out)
        if out['remaining_px'] <= arrived_px:
            return trail, walker
    return trail, walker


class BearingTests(TestCase):
    def test_compass_convention(self):
        self.assertAlmostEqual(bearing((0, -1)), 0.0)        # north
        self.assertAlmostEqual(bearing((1, 0)), 90.0)        # east
        self.assertAlmostEqual(bearing((0, 1)), 180.0)       # south
        self.assertAlmostEqual(bearing((-1, 0)), 270.0)      # west

    def test_wrap_takes_the_short_way(self):
        self.assertAlmostEqual(wrap(350.0), -10.0)
        self.assertAlmostEqual(wrap(-350.0), 10.0)


class ControlTests(TestCase):
    """The route this project actually walks: 28 west and 33 south of the statue."""

    landmark = (-28.0, 33.0)

    def test_reaches_a_landmark_behind_the_character(self):
        world = World(heading=0.0)               # facing north, route is south-west
        trail, walker = drive(world, self.landmark)
        self.assertLessEqual(trail[-1]['remaining_px'], 3.0)
        self.assertLess(len(trail), 45, f'took {len(trail)} cycles')

    def test_reaches_the_landmark_from_any_start_heading(self):
        for heading in (0, 90, 180, 270):
            world = World(heading=heading)
            trail, _ = drive(world, self.landmark, cycles=90)
            self.assertLessEqual(trail[-1]['remaining_px'], 3.0,
                                 f'stalled at heading {heading}')

    def test_a_reversed_mouse_axis_still_converges(self):
        world = World(heading=0.0, deg_per_px=-0.09)
        trail, _ = drive(world, self.landmark, cycles=90)
        self.assertLessEqual(trail[-1]['remaining_px'], 3.0)

    def test_no_movement_is_reported_as_blocked_once_twice_seen(self):
        world = World(heading=0.0)
        walker = Walker(FakeTrack(self.landmark), world, landmark='lamp',
                        sleeper=lambda seconds: None)
        walker.last_pos = (0.0, 0.0)
        walker.best_px = 43.4
        walker.walks = 1
        kinds = [walker.act(world.fix())['kind'] for _ in range(3)]
        self.assertIn('blocked', kinds)

    def test_detour_alternates_sides(self):
        world = World()
        walker = Walker(FakeTrack(self.landmark), world, landmark='lamp',
                        sleeper=lambda seconds: None)
        first = walker.detour()
        second = walker.detour()
        self.assertAlmostEqual(first['deg'], -second['deg'])
        self.assertGreater(abs(first['deg']), 30)
