"""Image-based control with a fixed camera; does not estimate camera yaw.

At the verified landing only, measure four bounded, paired W/S/D/A responses.
Reject inconsistent or collinear probes. Follow successive recorded waypoints
using the key chord whose *measured screen-map response* best reduces waypoint
error. Re-observe after every pulse; reject large errors rather than relearning
an axis from a fall or a blocked character. No camera input during the walk.
"""
import math
import numpy as np
from .p28_follower import Path


class ResponseFollower:
    needs_heading = False
    probes = ('W','S','D','A')
    chords = ('W','A','S','D','WA','WD','SA','SD')

    def __init__(self, track, *, profile='standard', path_key='approach_path'):
        if profile not in ('standard','tight','framing'): raise ValueError('unknown parking profile')
        if path_key not in ('approach_path', 'shrine_path'): raise ValueError('unknown route path')
        self.park_px = .75 if profile == 'tight' else 2.0
        self.path = Path.build(track.reference[path_key])
        self.i = 1
        self.measured = {}
        self.basis = None
        self.pending = None
        self.misses = 0
        self.speed = 4.0
        self.origin = np.asarray(self.path.points[0])
        self.feedback = None
        self.setup_turns = list(track.reference.get('landing_view_dx', ()))
        if len(self.setup_turns)>4 or any(type(x) is not int or not 0 < abs(x) <= 900 for x in self.setup_turns):
            raise ValueError('invalid bounded landing view turns')
        self.observed = {}
        self.last_setup_pos = None

    def resume_at(self, offset, *, previous_progress, safe_to_probe=False):
        """Invalidate camera-dependent responses after a verified control handoff.

        The caller must verify stable global fixes, cleared enemies and an open
        probe area. This changes the local calibration anchor, never map origin.
        """
        self.pending = None
        self.measured = {}
        self.basis = None
        self.observed = {}
        self.misses = 0
        self.feedback = None
        self.speed = 3.0
        self.setup_turns = []
        self.last_setup_pos = None
        p = np.asarray(offset, float)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError('unknown resume position')
        geom = self.path.project(p)
        if not safe_to_probe:
            raise ValueError('resume requires verified safe probe area')
        if geom['nearest_px'] > 4 or geom['along'] < previous_progress - 8:
            raise ValueError('resume outside permitted route corridor')
        if abs(geom['along'] - previous_progress) > 22:
            raise ValueError('unverified battle displacement')
        self.i = min(len(self.path.points)-1, geom['segment']+1)
        if geom['t'] > .96 and self.i < len(self.path.points)-1:
            self.i += 1
        self.origin = p.copy()
        return {'segment': self.i-1, 'progress_px': geom['along'],
                'probe_anchor': p.tolist(), 'old_responses_discarded': True}

    @staticmethod
    def coeff(keys):
        v=np.array([int('W' in keys)-int('S' in keys), int('D' in keys)-int('A' in keys)],float)
        return v / np.linalg.norm(v)

    def step(self, offset, heading_deg=None):
        p=np.asarray(offset,float); self.feedback=None
        if p.shape!=(2,) or not np.isfinite(p).all():
            return {'kind':'stop','reason':'unknown_position','dx':0,'walk_ms':0}
        common={'segment':self.i-1,'position':list(p),'waypoint':list(self.path.points[self.i]),'source':'measured_key_response'}
        def stop(why, **extra):
            return dict(common,kind='stop',reason=why,feedback=self.feedback,**extra)
        def pulse(keys,ms,why,expected=None):
            self.pending=(p,keys,ms,expected)
            return dict(common, kind='walk', reason=why, keys=list(keys), dx=0,walk_ms=int(ms),
                        feedback=self.feedback, basis=self.basis.tolist() if self.basis is not None else None)
        if self.last_setup_pos is not None and np.linalg.norm(p-self.last_setup_pos)>.9:
            return stop('unknown_landing_drift')
        self.last_setup_pos=None
        if self.setup_turns:
            if np.linalg.norm(p-self.origin)>1.5: return stop('unknown_setup_zone')
            self.last_setup_pos=p.copy()
            return dict(common,kind='turn',reason='compose_landing_view',dx=self.setup_turns.pop(0),walk_ms=0)
        if self.pending is not None:
            before,keys,ms,expected=self.pending; self.pending=None
            delta=p-before; n=float(np.linalg.norm(delta))
            self.feedback={'keys':keys,'delta':delta.round(3).tolist(),'travel_px':round(n,3)}
            if expected is None:
                if not .32<=n<=4.2 or np.linalg.norm(p-self.origin)>6: return stop('unknown_calibration')
                self.measured[keys]=delta/(ms/1000)
            else:
                cos=float(delta @ expected/n) if n>.05 else 0.
                self.feedback['response_cos']=round(cos,3)
                if n>6 or (n>1.25 and cos<-.25): return stop('unexpected_motion')
                self.misses=self.misses+1 if (n<.24 or cos<.42) else 0
                if self.misses>=2:
                    if self.park_px < 1.0 and self.i == len(self.path.points)-1 and np.linalg.norm(p-self.path.points[-1]) <= 2.0:
                        return stop('inspect_from_last_safe_fix', inspect=True)
                    return stop('blocked_or_response_changed')
                if n>.5 and cos>.50:
                    # Learn only the tested chord's response. Do not rotate the
                    # other axes or interpret a slope slide as camera rotation.
                    old=self.observed.get(keys,expected)
                    updated=.55*old+.45*(delta/n)
                    self.observed[keys]=updated/np.linalg.norm(updated)
                if n>.5 and cos>.70:
                    # Scale only. The two axes remain independent of motion on slopes.
                    self.speed=.72*self.speed+.28*float(np.clip(n/(ms/1000),1.5,8.))
        if self.basis is None:
            if np.linalg.norm(p-self.origin)>6: return stop('unknown_calibration_zone')
            for k in self.probes:
                if k not in self.measured: return pulse(k,460,'probe_at_landing')
            m=self.measured
            def unit(v): return v/np.linalg.norm(v)
            forward=unit(m['W']-m['S']); right=unit(m['D']-m['A'])
            if (unit(m['W'])@unit(m['S'])>-.62 or unit(m['D'])@unit(m['A'])>-.62 or
                    abs(forward@right)>.50 or np.linalg.det(np.column_stack([forward,right]))<.7):
                return stop('unknown_control_axes', probes={k:v.tolist() for k,v in m.items()})
            self.basis=np.column_stack([forward,right]); self.speed=float(np.clip(np.median([np.linalg.norm(v) for v in m.values()]),2,7))
        geom=self.path.project(p)
        if geom['nearest_px']>5: return stop('off_route')
        target=np.asarray(self.path.points[self.i]); distance=float(np.linalg.norm(target-p))
        if self.i==len(self.path.points)-1 and distance<=self.park_px: return stop('verify_arrival',inspect=True)
        if self.i<len(self.path.points)-1 and distance<=1.25:
            self.i+=1; target=np.asarray(self.path.points[self.i]); distance=float(np.linalg.norm(target-p))
        common.update(segment=self.i-1,waypoint=target.tolist(),cross=round(geom['cross'],2),progress_px=round(geom['along'],2))
        a=np.asarray(self.path.points[self.i-1]); v=target-a
        along=np.clip((p-a)@v/(v@v),0.,1.); aim=a+min(1.,along+4.5/np.linalg.norm(v))*v
        desired=aim-p; gap=float(np.linalg.norm(desired))
        if gap<.01: return stop('indeterminate_waypoint')
        desired/=gap
        def response(keys):
            if keys in self.observed: return self.observed[keys]
            direction=self.basis@self.coeff(keys); return direction/np.linalg.norm(direction)
        keys=max(self.chords, key=lambda k:float(response(k)@desired))
        ms=int(np.clip(min(distance*.76,2.65)/self.speed*1000,155,650))
        return pulse(keys,ms,'follow_local_segment',response(keys))
