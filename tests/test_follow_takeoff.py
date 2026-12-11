from types import SimpleNamespace
import unittest
from uga.follow_takeoff import LaunchOnce

class Image:
    def __init__(self,tag):self.tag=tag;self.width=1540

def rig(tags,*,fail_look=False):
    actions=[];timer=[100.];seq=iter(tags);ground=Image('ground')
    def pause(s):timer[0]+=s
    def look(*a):
        actions.append('look')
        if fail_look:raise RuntimeError('focus lost')
    tool=LaunchOnce(capture=lambda:Image(next(seq,'missing')),ground=lambda im,p:im.tag=='ground' and p==(.5,.5),
        ascent=lambda a,b:{'airborne':a.tag=='ground' and b.tag=='air'},wings=lambda im:{'gliding':im.tag.startswith('wing'),'climbing':im.tag=='climb','stamina_visible':im.tag!='wing-no-arc'},
        landing=lambda im:{'ok':im.tag!='wing-lost','point':(.58,.5) if im.tag=='wing-side' else (.5,.5)},
        jump=lambda:actions.append('jump'),unfold=lambda:actions.append('unfold'),walk=lambda *a:actions.append('walk'),look=look,
        guard=lambda:None,release=lambda:actions.append('release') is None,clock=lambda:timer[0],pause=pause)
    return tool,SimpleNamespace(image=ground,captured=100.),actions

class TakeoffTests(unittest.TestCase):
    def test_no_jump_on_stale_changed_or_unreviewed_destination(self):
        for tags,point,ts in [(['ground'],(.5,.5),1),(['changed'],(.5,.5),100),(['ground'],(.3,.5),100)]:
            with self.subTest(point=point,ts=ts):
                t,f,a=rig(tags);f.captured=ts;r=t.run(f,point,execute=True);self.assertFalse(r['input_sent']);self.assertNotIn('jump',a)
    def test_jump_does_not_imply_airborne_and_does_not_replay(self):
        t,f,a=rig(['ground']*7);r=t.run(f,(.5,.5),execute=True);self.assertEqual(r['state'],'ascent_unconfirmed');self.assertEqual(a,['jump','release']);self.assertEqual(t.run(f,(.5,.5),execute=True)['state'],'already_attempted');self.assertEqual(a.count('jump'),1)
    def test_climb_or_unseen_deployment_no_glide_move(self):
        for state in ['climb','no_wings']:
            t,f,a=rig(['ground','air',state]);r=t.run(f,(.5,.5),execute=True);self.assertEqual(a,['jump','unfold','release']);self.assertFalse(r['wings_verified']);self.assertFalse(r['landing_verified'])
    def test_visible_wings_and_surface_track_and_release(self):
        t,f,a=rig(['ground','air','wing','wing','wing-side','wing','ground']);r=t.run(f,(.5,.5),execute=True);self.assertEqual(a,['jump','unfold','look','walk','release']);self.assertEqual(r['state'],'glide_ended_reobserve_ground');self.assertTrue(r['wings_verified']);self.assertFalse(r['landing_verified'])
    def test_surface_lost_does_not_send_w_or_collapse_wings(self):
        t,f,a=rig(['ground','air','wing','wing','wing-lost']);r=t.run(f,(.5,.5),execute=True);self.assertEqual(a,['jump','unfold','release']);self.assertEqual(r['state'],'landing_surface_lost')
    def test_missing_stamina_arc_stops_flight_steering(self):
        t,f,a=rig(['ground','air','wing','wing','wing-no-arc']);r=t.run(f,(.5,.5),execute=True);self.assertEqual(r['state'],'stamina_arc_not_visible');self.assertEqual(a,['jump','unfold','release'])
    def test_exception_releases_all_controls(self):
        t,f,a=rig(['ground','air','wing','wing','wing-side'],fail_look=True)
        with self.assertRaisesRegex(RuntimeError,'focus lost'):t.run(f,(.5,.5),execute=True)
        self.assertEqual(a[-1],'release')
    def test_preview_only(self):
        t,f,a=rig(['ground']);r=t.run(f,(.5,.5));self.assertEqual(r['state'],'proposed');self.assertFalse(r['input_sent']);self.assertNotIn('jump',a)
