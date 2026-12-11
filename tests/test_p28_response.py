import math
from unittest import TestCase
import numpy as np
from uga.minimap import Track, PROJECT_ROOT
from uga.p28_response import ResponseFollower

class ResponseTests(TestCase):
    def setUp(self):
        self.track = Track.load(PROJECT_ROOT/'data/routes/snezhnaya-shrine-04.track.json')
        self.track.reference.pop('landing_view_dx', None)  # synthetic camera starts in its nominated pose

    def test_unknown_yaw_can_walk_without_guessing_it(self):
        for degrees in (20,90,173,265):
            a=math.radians(degrees); basis=np.array([[math.sin(a),math.cos(a)],[-math.cos(a),math.sin(a)]])
            f=ResponseFollower(self.track); pos=np.zeros(2); walked=[]
            for _ in range(100):
                cmd=f.step(pos.copy(),None)
                if cmd['kind']=='stop': break
                self.assertEqual(cmd['kind'],'walk'); self.assertLessEqual(cmd['walk_ms'],650)
                keys=''.join(cmd['keys']); walked.append(keys)
                pos+=basis@f.coeff(keys)*4.5*(cmd['walk_ms']/1000)
            self.assertEqual(cmd['reason'],'verify_arrival'); self.assertEqual(walked[:4],list('WSDA'))
            self.assertLessEqual(math.dist(pos,self.track.landmarks['lamp']),2)

    def test_blocked_or_collinear_probes_do_not_authorize_walking(self):
        f=ResponseFollower(self.track); self.assertEqual(f.step([0,0])['keys'],['W'])
        self.assertEqual(f.step([0,0])['kind'],'stop')
        f=ResponseFollower(self.track)
        for p in ([0,0],[0,-1],[0,0],[0,-1]): self.assertEqual(f.step(p)['kind'],'walk')
        self.assertEqual(f.step([0,0])['reason'],'unknown_control_axes')
