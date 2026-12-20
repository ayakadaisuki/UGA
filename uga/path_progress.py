"""Compare consecutive video landmarks within one bounded walking leg."""
from __future__ import annotations

import math
import re


def parse_video_timestamp(value: object) -> float | None:
    """Parse mm:ss or hh:mm:ss without accepting overflowed clock fields."""
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]+(?::[0-5][0-9]){1,2}(?:\.[0-9]+)?', value):
        return None
    try:
        total = 0.0
        for part in value.split(':'):
            total = total * 60 + float(part)
    except (ValueError, OverflowError):
        return None
    return total if math.isfinite(total) else None


class PathProgress:
    """Only consecutive, confident, post-walk matches may request a review.

    Reference indices are display IDs, often out of chronological order. A
    review returns control to the director. It never advances the guide.
    """

    def __init__(self):
        self._stable = None
        self._previous = None
        self._turn_evidence = None

    def observe(self, match: dict | None, *, walked: bool, forward: bool) -> str | None:
        if not walked:
            self._stable = self._previous = self._turn_evidence = None
            return None
        if not match or not 0.90 <= match.get('ncc', 0) <= 1:
            self._previous = self._turn_evidence = None
            return None

        timestamp = parse_video_timestamp(match.get('timestamp'))
        current = (timestamp, match.get('reference_index'), match.get('arrival_candidate') is True)
        repeated = current == self._previous and current[1] is not None
        self._previous = current
        turn = match.get('turn_error_deg')
        key = (timestamp, current[1])
        divergence = (forward and turn is not None and 35 < abs(turn) <= 180)
        evidence = (key, turn > 0) if divergence else None
        off_course = evidence is not None and evidence == self._turn_evidence
        self._turn_evidence = evidence
        if repeated:
            if current[2]:
                return 'arrival_candidate'
            if timestamp is not None:
                if self._stable is not None and self._stable - timestamp >= 1.0:
                    return 'video_backtrack'
                self._stable = timestamp
        if off_course:
            return 'heading_diverged'
        return None
