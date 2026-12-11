from pathlib import Path
import math
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image
from uga.guide import load_guide
from uga.executor import Executor, PolicyReply
from uga.minimap import Fix, Track, Tracker
from uga.p28_run import run, dispatch, Halt

ROOT = Path(__file__).resolve().parents[1]
TRACK = ROOT/'data/routes/snezhnaya-shrine-04.track.json'
GUIDE = ROOT/'data/guides/snezhnaya-shrine-04.json'

def fix(x=0,y=0): return Fix(43,(x,y),60,64,.3,1,(100,100))

class ChartTests(TestCase):
    def test_frame_switch_is_not_motion(self):
        track=Track.load(TRACK); atlas=track.locator()
        for i in (0,1,2,3,8):
            with Image.open(atlas.frames[i]) as frame:
                same=atlas.fix(frame,geometry=atlas.geometry,targets=[i]); other=atlas.fix(frame,geometry=atlas.geometry,targets=[i+1 if i<8 else i-1]);
            self.assertLess(math.dist(same.offset,other.offset),.5)
            self.assertLess(math.dist(same.offset,track.frames[atlas.indices[i]]),.5)
            self.assertLess(sum(abs(v) for v in same.local_offset),.1)
        self.assertEqual(track.progress(fix(-4,1))['segment'],0)

    def test_recovery_cannot_launder_a_jump_or_lose_anchor_frame(self):
        loc=Mock(); loc.position.return_value=0; loc.fix.side_effect=[fix(5,5),fix(20,20),fix(20,20),fix(6,5)]
        tr=Tracker(loc); tr.origin=(5,5)
        self.assertEqual(tr.fix(None).offset,(0,0)); self.assertIsNone(tr.fix(None)); self.assertIsNone(tr.recover(None)); self.assertEqual(tr.recover(None).offset,(1,0))

    def test_guide_needs_specific_visual_and_done_cannot_override_unknown(self):
        guide=load_guide(GUIDE); block=guide.block(3); frame=Image.new('RGB',(768,432),'orange'); ex=Executor(track=Track.load(TRACK),locate=lambda _:None,policy=lambda *_:PolicyReply(done=True),capture=lambda:frame)
        self.assertFalse(ex.proof(block,frame=frame,fix=fix(-28.13,33.08)).satisfied)
        self.assertFalse(ex.advance(guide,3).ok)

class LoopTests(TestCase):
    def make(self, readings, visual):
        tr=Mock(); tr.anchor.return_value={'ok':True}; tr.fix.side_effect=readings; tr.distance.return_value=3.0
        d=Mock(); d.held=(); d.journal=[]; d.is_target_active.return_value=True; d.stop_requested.return_value=False
        setup=SimpleNamespace(driver=d,tracker=tr,capture=lambda:Image.new('RGB',(80,45)),seconds=5,start_px=8,stop_px=9)
        follower=Mock(); follower.step.return_value={'kind':'stop','reason':'verify_lamp'}
        with TemporaryDirectory() as tmp:
            result=run(setup,1,Path(tmp),follower_factory=lambda t:follower,heading=lambda *a,**k:{'deg':90},lamp=lambda f:{'visible':next(visual)},sleep=lambda s:None)
        return result,d

    def test_two_fresh_stopped_frames(self):
        result,d=self.make([fix(),fix()],iter([True,True])); self.assertTrue(result['arrived']); self.assertEqual(len(result['proof_frames']),2); d.press.assert_not_called()

    def test_one_visual_or_wrong_floor_is_not_success(self):
        result,d=self.make([fix(),fix()],iter([True,False])); self.assertFalse(result['arrived']); self.assertEqual(result['stop'],'verify_lamp'); d.press.assert_not_called()

    def test_missing_stops_and_never_walks(self):
        result,d=self.make([None]*3,iter([])); self.assertEqual(result['stop'],'unknown_position'); self.assertEqual(result['lost_releases'],3); d.press.assert_not_called()

    def test_dispatch_cannot_send_interact_or_unbounded_pulse(self):
        for action in ({'kind':'interact'}, {'kind':'walk','walk_ms':801}, {'kind':'turn','dx':901}):
            d=Mock()
            with self.assertRaises(Halt): dispatch(d,action,lambda:None)
            d.press.assert_not_called(); d.apply_look.assert_not_called()

    def test_interrupt_mid_pulse_releases(self):
        d=Mock(); guard=Mock(side_effect=[None,Halt('f8')]);
        with self.assertRaises(Halt): dispatch(d,{'kind':'walk','walk_ms':400},guard)
        d.press.assert_called_once_with('W'); d.release_all.assert_called_once()
