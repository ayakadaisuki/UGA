"""Quest steering servo. Angles come from the visible minimap, never from game state.

The cyan arrow may stay still during a camera-only turn. Observe again after a
short, terrain-approved forward probe; don't integrate commanded pixels as yaw.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def wrap(degrees):
    return (degrees + 180) % 360 - 180


@dataclass(frozen=True)
class Command:
    kind: str
    value: int = 0  # signed relative mouse pixels for turn, milliseconds for walk
    why: str = ''


class Steering:
    def __init__(self):
        self.gain = 3.2  # initial mouse counts per degree, refined by measured yaw
        self.turn = None
        self.probed = False
        self.last_walk = None
        self.stalls = self.unresponsive = self.consecutive_turns = 0
        self.previous_distance = None

    def plan(self, distance, compass, error, *, waypoint=False):
        if distance is None or not 0 <= distance <= 350:
            return Command('wait', why='marker_distance_unavailable')
        if self.previous_distance is not None and abs(distance-self.previous_distance)>13:
            return Command('wait', why='distance_discontinuity')
        self.previous_distance = distance
        if distance <= 1:
            return Command('wait', why='near_marker_without_npc')
        if not compass or error is None or not isfinite(error):
            return Command('wait', why='no_unique_compass')
        heading = compass['heading_deg']
        if not isfinite(heading):
            return Command('wait', why='no_unique_compass')
        if self.last_walk is not None:
            last, local = self.last_walk
            # A bridge exit can initially run perpendicular to the quest. This
            # is not a licence for indefinite movement along a bad route.
            self.stalls = self.stalls+1 if distance >= last else 0
            self.last_walk = None
            if self.stalls >= (6 if local else 3):
                return Command('stop', why='no_distance_progress')
        if self.turn:
            before, dx = self.turn
            delta = wrap(heading-before)
            if abs(delta)<7 and not self.probed:
                return Command('walk', 240, 'sample_character_heading')
            if abs(delta)>=5 and dx*delta>0:
                observed = abs(dx/delta)
                self.gain = min(12., max(.6, .25*self.gain+.75*observed))
                self.unresponsive = 0
            else:
                self.unresponsive += 1
            self.turn = None
            self.probed = False
            if self.unresponsive >= 2:
                return Command('stop', why='camera_heading_unresponsive')
        if abs(error)>17:
            if self.consecutive_turns>=7:
                return Command('stop', why='alignment_not_converging')
            dx = round(max(-520, min(520, self.gain * error * .88)))
            return Command('turn', dx, 'align_to_walkway' if waypoint else 'align_to_tracker')
        return Command('walk', 390 if distance<10 else 990, 'follow_walkway' if waypoint else 'follow_tracker')

    def sent(self, command, distance, heading, *, waypoint=False):
        if command.kind=='turn':
            self.turn = heading, command.value
            self.consecutive_turns += 1
        elif command.kind=='walk' and command.why=='sample_character_heading':
            self.probed = True
        elif command.kind in ('walk','strafe'):
            self.consecutive_turns = 0
            self.last_walk = distance, (waypoint or command.kind=='strafe')
