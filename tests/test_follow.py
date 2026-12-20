"""Session invariants with saved frames and fake I/O only (no game dependency)."""
import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from PIL import Image
from uga.follow import Runner,ProviderConfig,DEFAULT_MODEL,DEFAULT_GUIDE,ReadOnly
from uga.follow_guide import load_follow_guide
from uga.follow_brain import FollowDecision
from uga import follow_witness as w

HERE=Path(__file__).resolve().parents[1]
NEAR='artifacts/director-20261207/video-collector-01/plan/external-result-evidence/'
V='artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/'
def image(name):
    with Image.open(HERE/name) as im: return im.convert('RGB')
class IO(ReadOnly):
    def __init__(self,frame,after=None): super().__init__(lambda:self.frame.copy());self.frame=frame;self.after=after;self.calls=[]
    def key(self,key,ms): self.calls.append((key,ms));self.frame=self.after or self.frame;return {'sent':True}
    def walk(self,d,ms): self.calls.append((d,ms));return {'sent':True}
    def look(self,dx,dy):self.calls.append(('look',dx,dy));return {'sent':True}
class Brain:
    def __init__(self,kind='interact',p=(.285,.49),stale=False):
        self.kind,self.p,self.stale=kind,p,stale;self.config=ProviderConfig('http://127.0.0.1:3425/v1',DEFAULT_MODEL);self.last_metadata={}
    def decide(self,current_frame,**kw):
        act={'kind':self.kind}
        if self.kind=='interact': act['key']='F'
        if self.kind=='move': act.update(direction='W',duration_ms=200,speed='normal')
        return FollowDecision('old' if self.stale else current_frame.frame_id,{'label':'object','point':{'x':self.p[0],'y':self.p[1]}},({'x':.48,'y':.7},),act,{'completion_cue':'I completed everything!'})
class RunnerTests(unittest.TestCase):
    def trial(self,io,brain,action,*,live=True,guide=None):
        guide=guide or load_follow_guide(DEFAULT_GUIDE)
        with tempfile.TemporaryDirectory() as temp:
            runner=Runner(guide,brain,io,temp,execute=live,backend='direct',max_steps=4,pause=lambda _:None)
            return runner.run(action,action)
    def test_startup_focus_refusal_writes_zero_input_checkpoint(self):
        import argparse,json
        from contextlib import redirect_stdout
        from io import StringIO
        from uga.follow import command,ForegroundUnavailable
        from uga.follow_cli import add_arguments
        parser=argparse.ArgumentParser();add_arguments(parser)
        with tempfile.TemporaryDirectory() as td,patch('uga.follow.live_io',side_effect=ForegroundUnavailable('game_not_foreground')),redirect_stdout(StringIO()):
            args=parser.parse_args(['--target','11:0x42','--execute','--output-dir',td]);self.assertEqual(command(args,parser),1);r=json.loads(next(Path(td).glob('*/report.json')).read_text(encoding='utf8'));self.assertEqual(r['stop_reason'],'game_not_foreground');self.assertFalse(r['input_sent']);self.assertFalse(r['controller_started']);self.assertFalse(r['success_verified'])
    def test_no_execution_or_success_from_offline_frame(self):
        io=IO(image(NEAR+'before.png'));r=self.trial(io,Brain(),'river-first-use',live=False);self.assertEqual(r['stop_reason'],'observation_only');self.assertFalse(r['success_verified']);self.assertEqual(io.calls,[])
    def test_airborne_arrival_view_never_advances_a_glide_block(self):
        io=IO(image(V+'current_1013000.jpg'));r=self.trial(io,Brain('stop'),'river-copy-two-land');self.assertFalse(r['milestones']);self.assertFalse(io.calls);self.assertEqual(r['steps'][0]['pre']['kind'],'physical-landing')
    def test_standard_existing_copy_uses_once_on_recorded_before_and_after(self):
        b='artifacts/follow-validation-20261210/far-relay-run/follow-9xew6oud/';io=IO(image(b+'003-current.jpg'),image(b+'006-after.jpg'));r=self.trial(io,Brain('interact',p=(.62,.25)),'river-copy-one-use');self.assertEqual(io.calls,[('F',60)]);self.assertEqual(r['stop_reason'],'through_block_verified');self.assertFalse(r['success_verified'])
    def test_79m_entry_is_runnable_and_stale_frames_never_send(self):
        guide=load_follow_guide(DEFAULT_GUIDE);self.assertTrue(guide.runnable('river-upper-79m-start'))
        io=IO(image(NEAR+'before.png'));r=self.trial(io,Brain(stale=True),'river-first-use');self.assertIn('stale_decision',r['error']);self.assertEqual(io.calls,[])
    def test_word_without_object_is_not_permission(self):
        io=IO(image(NEAR+'before.png'));r=self.trial(io,Brain(p=(.74,.6)),'river-first-use');self.assertEqual(io.calls,[]);self.assertFalse(r['milestones']);self.assertFalse(r['success_verified'])
    def test_arrival_never_sends_f_and_does_not_finish_quest(self):
        io=IO(image(NEAR+'before.png'));r=self.trial(io,Brain('stop'),'river-first-mirror');self.assertEqual(io.calls,[]);self.assertEqual(r['stop_reason'],'through_block_verified');self.assertFalse(r['success_verified']);self.assertEqual(r['milestones'][0]['proof']['kind'],'prompt+object')
    def test_single_interaction_and_after_evidence(self):
        io=IO(image(NEAR+'before.png'),image(NEAR+'after.png'));r=self.trial(io,Brain(),'river-first-use');self.assertEqual([x for x in io.calls if x[0]=='F'],[('F',60)]);self.assertEqual(r['stop_reason'],'through_block_verified');self.assertEqual(r['milestones'][0]['proof']['kind'],'device');self.assertFalse(r['success_verified'])
    def test_single_interaction_stays_consumed_on_refusal(self):
        io=IO(image(NEAR+'before.png'));r=self.trial(io,Brain(),'river-first-use');self.assertEqual([x for x in io.calls if x[0]=='F'],[('F',60)]);self.assertEqual(r['stop_reason'],'single_interaction_unconfirmed');self.assertFalse(r['milestones'])
    def test_registered_device_adjustment_requires_model_agreement_and_a_separate_response(self):
        from uga.follow import _aim_registration
        guide=load_follow_guide(DEFAULT_GUIDE);block=guide.block('river-copy-one-beam');b='artifacts/follow-validation-20261210/'
        before=image(b+'far-window-aim/follow-i6w9pbx4/026-after.jpg');after=image(b+'surveys/scan-nh0ekw72/burst-1.jpg');cal=_aim_registration(before,block);self.assertTrue(cal['ok']);point=cal['point']
        class LookBrain(Brain):
            def decide(self,current_frame,**kw):
                return FollowDecision(current_frame.frame_id,{'label':'window crystal','point':{'x':self.p[0],'y':self.p[1]}},(),{'kind':'look','dx':0,'dy':180},{})
        class DeviceIO(IO):
            def look(self,dx,dy):self.frame=self.after;return super().look(dx,dy)
        for p,send in [(point,True),((.21,.25),False)]:
            io=DeviceIO(before,after);brain=LookBrain(p=p)
            with tempfile.TemporaryDirectory() as d:r=Runner(guide,brain,io,d,execute=True,backend='servo',max_steps=2,pause=lambda _:None).run(block.id,block.id)
            self.assertFalse(r['success_verified']);self.assertEqual(bool(io.calls),send)
            if send:self.assertEqual(io.calls,[('look',0,round(cal['dy']))]);self.assertEqual(r['stop_reason'],'through_block_verified')
    def test_architecture_tool_uses_only_a_visible_registered_anchor_and_no_blind_loop(self):
        from uga.follow import _aim_registration
        guide=load_follow_guide(DEFAULT_GUIDE);block=guide.block('river-copy-one-beam');im=image('artifacts/follow-validation-20261210/far-window-aim/follow-i6w9pbx4/026-after.jpg');a=_aim_registration(im,block)['anchors'][0]['center']
        class Aim(Brain):
            def decide(self,cur,**kwargs):return FollowDecision(cur.frame_id,{'label':'visible tower','point':{'x':self.p[0],'y':self.p[1]}},(),{'kind':'align_camera','direction':'registered_receiver'},{})
        for p,expected in [(a,[('look',0,210)]),((.14,.31),[])]:
            io=IO(im)
            with tempfile.TemporaryDirectory() as d:r=Runner(guide,Aim(p=p),io,d,execute=True,backend='servo',max_steps=3,pause=lambda _:None).run(block.id,block.id)
            self.assertEqual(io.calls,expected);self.assertEqual(r['milestones'],[]);self.assertFalse(r['success_verified'])
    def test_scene_change_after_inference_blocks_key(self):
        io=IO(image(NEAR+'before.png'));r=None
        with patch('uga.follow.vision.same_scene',return_value=False):r=self.trial(io,Brain(),'river-first-use')
        self.assertEqual(io.calls,[]);self.assertEqual(r['stop_reason'],'scene_changed_during_inference')
