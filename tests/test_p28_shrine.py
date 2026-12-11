import math
from pathlib import Path
from unittest import TestCase
import numpy as np
from PIL import Image
from uga.minimap import Track, PROJECT_ROOT
from uga.p28_response import ResponseFollower
from uga.p28_safety import inspect, Sentry
from uga.p28_recovery import authorize_backtrack
from copy import deepcopy

class ShrineTests(TestCase):
    def track(self):
        t=Track.load(PROJECT_ROOT/'data/routes/snezhnaya-shrine-04.track.json')
        t.reference.pop('landing_view_dx',None)
        return t

    def test_full_path_includes_lamp_and_ends_at_shrine(self):
        t=self.track();f=ResponseFollower(t,path_key='shrine_path');p=np.zeros(2)
        angle=math.radians(72);basis=np.array([[math.sin(angle),math.cos(angle)],[-math.cos(angle),math.sin(angle)]])
        best_lamp=100
        for _ in range(230):
            cmd=f.step(p.copy())
            best_lamp=min(best_lamp,math.dist(p,t.landmarks['lamp']))
            if cmd['kind']=='stop':break
            p+=basis@f.coeff(''.join(cmd['keys']))*4.5*cmd['walk_ms']/1000
        self.assertEqual(cmd['reason'],'verify_arrival')
        self.assertLessEqual(math.dist(p,t.landmarks['shrine']),2)
        self.assertLess(best_lamp,1.5)

    def test_resume_discards_camera_pending_and_retains_route_progress(self):
        t=self.track();f=ResponseFollower(t,path_key='shrine_path')
        p=np.array(t.frames[48]);along=f.path.project(p)['along']
        f.pending=(np.zeros(2),'W',650,np.array([1.,0.]))
        f.basis=np.eye(2);f.observed={'W':np.array([1.,0.])}
        receipt=f.resume_at(p,previous_progress=along,safe_to_probe=True)
        self.assertTrue(receipt['old_responses_discarded'])
        self.assertIsNone(f.pending);self.assertIsNone(f.basis);self.assertEqual(f.observed,{})
        self.assertGreater(f.i,5);self.assertEqual(f.setup_turns,[])
        basis=np.array([[0.,1.],[-1.,0.]])
        keys=[]
        for _ in range(5):
            cmd=f.step(p.copy());keys.append(''.join(cmd.get('keys',[])))
            if cmd['kind']=='walk':p+=basis@f.coeff(''.join(cmd['keys']))*4.5*cmd['walk_ms']/1000
        self.assertEqual(keys[:4],list('WSDA'));self.assertIsNotNone(f.basis)

    def test_resume_requires_verified_probe_area_and_corridor(self):
        f=ResponseFollower(self.track(),path_key='shrine_path')
        with self.assertRaises(ValueError):f.resume_at([-27.85,36.19],previous_progress=44)
        with self.assertRaises(ValueError):f.resume_at([100,100],previous_progress=44,safe_to_probe=True)

    def test_explicit_backtrack_requires_fresh_stable_same_origin_evidence(self):
        f=ResponseFollower(self.track(),path_key='shrine_path')
        point=[-8.88,2.88];state={'origin':[1.,2.],'progress_px':46.65}
        evidence={'origin':[1.,2.],'frames':[{'time':'2026-12-06T21:00:00+08:00',
            'fix':{'offset':point[:],'confidence':1.},'hud':{'threat':False,'hp_fraction':1.}}
            for _ in range(3)]}
        from datetime import datetime
        now=datetime.fromisoformat('2026-12-06T21:01:00+08:00').timestamp()
        with self.assertRaises(ValueError):f.resume_at(point,previous_progress=46.65,safe_to_probe=True)
        receipt=authorize_backtrack(f.path,state,evidence,point,now=now)
        self.assertGreater(receipt['rollback_px'],30)
        f.resume_at(point,previous_progress=receipt['recovered_progress_px'],safe_to_probe=True)
        for kind in ('origin','stale','motion','threat','current','corridor'):
            bad=deepcopy(evidence);current=point[:];at=now
            if kind=='origin':bad['origin']=[0,0]
            if kind=='stale':at+=601
            if kind=='motion':bad['frames'][1]['fix']['offset']=[0,0]
            if kind=='threat':bad['frames'][0]['hud']['threat']=True
            if kind=='current':current=[-25,30]
            if kind=='corridor':
                current=[40,40]
                for frame in bad['frames']:frame['fix']['offset']=current
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                authorize_backtrack(f.path,state,bad,current,now=at)

    def test_live_orange_buff_does_not_trigger_handoff(self):
        for stage in ('stage-01','stage-02'):
            frame=PROJECT_ROOT/f'artifacts/p28-shrine-20261206/{stage}/combat-trigger.png'
            if not frame.exists():self.skipTest('local live evidence absent')
            result=inspect(Image.open(frame))
            self.assertFalse(result['threat'],result)
            self.assertGreater(result['hp_fraction'],.98)

    def test_enemy_health_bars_park_before_directional_marker(self):
        frame=PROJECT_ROOT/'artifacts/p28-shrine-20261206/stage-03/lamp-intermediate.png'
        if not frame.exists():self.skipTest('local live evidence absent')
        result=inspect(Image.open(frame))
        self.assertTrue(result['threat'])
        self.assertTrue(any(x.get('kind')=='enemy_hp_bar_candidate' for x in result['red_candidates']))

    def test_left_edge_enemy_bar_requests_review_but_shrine_does_not(self):
        folder=PROJECT_ROOT/'artifacts/p28-shrine-20261206'
        enemy=folder/'inspection-214900/scene-2.png'
        clear=folder/'inspection-221924/scene-2.png'
        if not enemy.exists() or not clear.exists():self.skipTest('local live evidence absent')
        row=inspect(Image.open(enemy))
        self.assertTrue(row['threat'],row)
        self.assertTrue(any(c.get('kind')=='enemy_hp_bar_candidate' and c['box'][0]<240
                            for c in row['red_candidates']),row)
        self.assertFalse(inspect(Image.open(clear))['threat'])

    def test_prior_missed_threat_frames_trigger_handoff(self):
        folder=PROJECT_ROOT/'artifacts/p28-follow-20261206'
        if not folder.exists():self.skipTest('local evaluation evidence absent')
        for name in ['lamp/candidate-1-39.png','012-look.before.png','013-tap.before.png']:
            self.assertTrue(inspect(Image.open(folder/name))['threat'],name)
        safe=Image.open(folder/'020-observe.after.png')
        self.assertFalse(inspect(safe)['threat']);self.assertGreater(inspect(safe)['hp_fraction'],.98)
        s=Sentry();s.observe(safe)
        self.assertTrue(s.observe(Image.open(folder/'012-look.before.png'))['handoff'])
