"""Validate a main-agent-approved rollback from fresh, stopped scene evidence.

Normal resume limits remain unchanged. This path is only for an explicitly
observed backward battle displacement on the same registered route corridor.
It never changes the global landing origin or sends input.
"""
import math
from datetime import datetime


def authorize_backtrack(path, state, evidence, current, *, now=None):
    now = datetime.now().astimezone().timestamp() if now is None else now
    if math.dist(evidence['origin'], state['origin']) > 1e-6:
        raise ValueError('recovery evidence has a different global origin')
    frames = evidence.get('frames', [])
    if len(frames) != 3:
        raise ValueError('three stopped recovery frames required')
    positions = []
    for frame in frames:
        age = now - datetime.fromisoformat(frame['time']).timestamp()
        fix = frame.get('fix')
        hud = frame.get('hud', {})
        if not 0 <= age <= 600 or not fix or fix.get('confidence', 0) < .8:
            raise ValueError('stale or unreliable recovery evidence')
        if hud.get('threat') is not False or hud.get('hp_fraction', 0) < .5:
            raise ValueError('recovery scene is not cleared')
        p = fix['offset']
        if len(p) != 2 or not all(math.isfinite(v) for v in p):
            raise ValueError('unknown recovery position')
        positions.append(p)
    if max(math.dist(p, positions[0]) for p in positions) > 1:
        raise ValueError('unstable stopped recovery position')
    if math.dist(current, positions[-1]) > 1:
        raise ValueError('current position differs from inspected recovery scene')
    geom = path.project(current)
    old = state['progress_px']
    if geom['nearest_px'] > 4 or not 8 < old - geom['along'] <= 50:
        raise ValueError('not a bounded backward recovery on the route')
    return {'previous_progress_px': old, 'recovered_progress_px': geom['along'],
            'rollback_px': old - geom['along'], 'corridor_error_px': geom['nearest_px'],
            'inspected_position': positions[-1], 'global_origin_preserved': True}
