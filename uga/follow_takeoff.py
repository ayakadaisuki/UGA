"""One reviewed launch. Ground, observed ascent, deployed wings and landing are different states."""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

from . import follow_witness as vision
from .follow_flight import flight_hud, jump_transition
from .observation import inspect_hud


def load_profile(path):
    p=json.loads(Path(path).read_text(encoding='utf8'))
    if (not isinstance(p,dict) or p.get('schema')!='uga.takeoff/v1'
        or not re.fullmatch(r'[a-z0-9-]{1,80}',p.get('block',''))
        or len(p.get('review','').strip())<30):raise ValueError('invalid takeoff review')
    im=vision.reference({'image':p['image']})
    for role in ('ledge','landing','ground_control'):
        box=p[role]
        if not isinstance(box,list) or len(box)!=4 or any(type(n) not in (float,int) or not math.isfinite(n) or not 0<=n<=1 for n in box):raise ValueError('invalid launch ROI')
        a,b,c,d=vision.rect(im,box)
        if (c-a)<18 or (d-b)<12:raise ValueError('launch ROI too small')
    l,t,r,b=p['landing'];x,y,x2,y2=p['ledge']
    if r-l<.042 or b-t<.031:raise ValueError('landing must include a physical surface, not a small marker')
    if max(0,min(r,x2)-max(l,x))*max(0,min(b,y2)-max(t,y))>.18*(r-l)*(b-t):raise ValueError('landing and takeoff ledge must be separate surface witnesses')
    if not .05<=l<r<=.85 or not .07<=t<b<=.89:raise ValueError('landing may not be a HUD item')
    if set(p['flight_hud'])!={'person','space','climb_x'}:raise ValueError('flight HUD references are required')
    for ref in p['flight_hud'].values():vision.reference(ref)
    return p,im


class LaunchOnce:
    """No input until two positive native ground checks, no second Space without actual ascent.

    All controls are injected, including the release path. The bounded local servo may only
    advance toward the same freshly reacquired landing surface while wings remain deployed.
    It never folds wings, attacks, rebuilds, or equates loss of glide HUD with a landing.
    """
    def __init__(self,*,capture,ground,ascent,wings,landing,jump,unfold,walk,look,guard,release,
                 save=lambda *a:None,clock=time.monotonic,pause=time.sleep):
        self.capture=capture;self.ground=ground;self.ascent=ascent;self.wings=wings;self.landing=landing
        self.jump=jump;self.unfold=unfold;self.walk=walk;self.look=look;self.guard=guard;self.release=release
        self.save=save;self.clock=clock;self.pause=pause;self.consumed=False

    def run(self,frame,point,*,execute=False,deadline=None):
        report={'state':'not_started','input_sent':False,'inputs_released':None,'jump_count':0,
                'deploy_count':0,'wings_verified':False,'landing_verified':False,'steps':[]}
        end=min(self.clock()+12.,float('inf') if deadline is None else deadline)
        def finish(state):report['state']=state;return report
        def snap(tag):
            self.guard();im=self.capture();self.guard();self.save(tag,im);return im
        try:
            if self.consumed:return finish('already_attempted')
            if self.clock()-frame.captured>1.25 or self.clock()<frame.captured:return finish('stale_frame')
            if not self.ground(frame.image,point):return finish('not_reviewed_ground_and_landing')
            before=snap('launch-ground');
            if not self.ground(before,point):return finish('ground_changed')
            if not execute:return finish('proposed')
            if end-self.clock()<1.35:return finish('insufficient_budget')
            self.guard();self.consumed=True;report.update(input_sent=True,jump_count=1)
            start=self.clock();self.jump();self.pause(.09)
            for i in range(5):
                self.pause(.055);im=snap(f'ascent-{i}');transition=self.ascent(before,im)
                report['steps'].append({'phase':'ascent','evidence':transition})
                if transition.get('airborne') is True and self.clock()-start<=.74:break
                if self.clock()-start>.64:return finish('ascent_unconfirmed')
            else:return finish('ascent_unconfirmed')
            self.guard();report['deploy_count']=1;self.unfold();self.pause(.10);consecutive=0
            for i in range(6):
                im=snap(f'wing-{i}');wing=self.wings(im);report['steps'].append({'phase':'unfold','evidence':wing})
                if wing.get('climbing'):return finish('climbing_not_gliding')
                consecutive=consecutive+1 if wing.get('gliding') is True else 0
                if consecutive>=2:break
                self.pause(.08)
            else:return finish('deployment_unconfirmed')
            report['wings_verified']=True;previous=point
            for i in range(22):
                if self.clock()+.45>end:return finish('flight_budget')
                im=snap(f'flight-{i}');wing=self.wings(im)
                if not wing.get('gliding') or wing.get('climbing'):return finish('glide_ended_reobserve_ground')
                if wing.get('stamina_visible') is not True:return finish('stamina_arc_not_visible')
                lock=self.landing(im);row={'phase':'track','landing_match':lock};report['steps'].append(row)
                if not lock or not lock.get('ok'):return finish('landing_surface_lost')
                center=lock['point'];dist=math.hypot(center[0]-previous[0],center[1]-previous[1]);previous=center
                if dist>.24:return finish('landing_surface_jumped')
                dx=round(max(-110,min(110,(center[0]-.5)*im.width*.65)))
                self.guard()
                if abs(dx)>16:self.look(dx,0);row['look_dx']=dx
                else:self.walk('W',240);row['forward_ms']=240
            return finish('flight_budget')
        finally:report['inputs_released']=self.release() is True


def make_takeoff(io,path,out):
    profile,anchor=load_profile(path);out=Path(out);refs=profile['flight_hud'];idx=[0]
    def save(tag,im):
        idx[0]+=1;im.save(out/f'flight-{idx[0]:03d}-{tag}.jpg',quality=94)
    def ground(im,point):
        if not point or not vision.framing_witness(anchor,im)['ok']:return False
        world=inspect_hud(im);air=flight_hud(im,refs)
        if world['ui_mode']!='world_gameplay' or not world['hp_bar_present'] or world['low_hp'] or air['climbing'] or air['gliding'] or vision.device(im)['ok']:return False
        for role in ('ledge','landing','ground_control'):
            box=profile[role];l,t,r,b=box;rect=(max(0,l-.012),max(0,t-.012),min(1,r+.012),min(1,b+.012))
            m=vision._bandref(im,{'image':profile['image'],'roi_norm':box},rect)
            if m.score<.9 or (role=='landing' and not m.contains(point,.007)):return False
        return True
    def landing(im):
        m=vision.landmark(im,[{'role':'arrival','image':profile['image'],'roi_norm':profile['landing']}],roles=('arrival',))
        if profile.get('optical_marker'):
            from .follow_flight import beacon
            ray=beacon(im,profile['optical_marker']);ok=bool(m.score>=.84 and ray.get('found') and m.contains(ray['terminal'],.025))
            return {'ok':ok,'point':ray['terminal'] if ok else m.center,'surface_score':m.score,'ray_candidate':ray}
        return {'ok':m.score>=.89,'point':m.center,'score':m.score}
    def hold(keys,ms):
        result=io.executor.macro([{'op':'hold','keys':keys,'ms':ms}]);io._result(result)
    controller=LaunchOnce(capture=io.capture,guard=io.guard,release=io.release,save=save,ground=ground,
        ascent=lambda a,b:jump_transition(a,b,refs),wings=lambda im:flight_hud(im,refs),landing=landing,
        jump=lambda:hold(['W','Space'],125),unfold=lambda:hold(['Space'],55),walk=io.walk,look=io.look)
    def dispatch(frame,point,block,deadline):
        if block!=profile['block']:raise ValueError('takeoff permit block mismatch')
        r=controller.run(frame,point,execute=True,deadline=deadline)
        (out/'takeoff-receipt.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8');return r
    return dispatch
