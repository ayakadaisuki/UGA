"""Quest loop contract. Simulated observations/input, never a live window."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from PIL import Image, ImageDraw
from uga.gs_client import Decision
from uga.quest import GUIDE, WAIT, missing, read_stream_capture, run, tap
from uga.quest_vision import Scene, Label
from uga.quest_terrain import decode
from uga.travel import free_menu

DATA=json.loads(GUIDE.read_text(encoding='utf8'))
NAMES=tuple(e['name'] for e in DATA['endings'])
NPC=Scene('world','与凯亚对话',npc='凯亚')
MORE=Scene('dialogue','凯亚|很高兴见到你')

def choice(s,y):return Label(s,(.59,y,.85,y+.04))

def replay(seq, keys, ending=3, execute=True):
    route=DATA['endings'][ending]; driver=Mock(); driver.is_target_active.return_value=True; driver.stop_requested.return_value=False
    client=Mock(); client.act.side_effect=[Decision(tap(k),None,'stop',21,50) for k in keys]
    img=Image.new('RGB',(320,180),'white'); ImageDraw.Draw(img).rectangle((0,0,160,140), fill='gray')
    observe=Mock(side_effect=seq)
    with tempfile.TemporaryDirectory() as tmp:
        report=run(None,route,DATA,Path(tmp),model='fake',base_url='',steps=10,seconds=30,execute=execute,
            client=client,driver=driver,capture=lambda _:img,observe=observe,pause=lambda _:None)
        assert json.loads((Path(tmp)/'report.json').read_text(encoding='utf8'))['inputs']==report['inputs']
    return report,driver,client

class QuestLoop(unittest.TestCase):
    def test_two_endings_replayed_with_wrong_option_above_target(self):
        for idx,other,target in [(3,'明天去吧','后天去吧'),(4,'不可以为了一己私欲花费公款','我带凯亚去没去过的地方玩吧')]:
            opts=(choice(other,.46),choice(target,.55)); branch=Scene('dialogue','凯亚|商量一下',opts)
            album=Scene('album',album=NAMES[:3]+(NAMES[idx],),count=4)
            r,driver,client=replay([NPC,NPC,MORE,MORE,branch,branch,album,album],['F','Space','two'],idx)
            self.assertTrue(r['confirmed_ending']); self.assertEqual(r['inputs'],3)
            self.assertEqual(driver.execute.call_count,2);driver.click_at.assert_called_once_with(*opts[1].center)
            self.assertIn(target,client.act.call_args.kwargs['context']); driver.release_all.assert_called_once()

    def test_model_wrong_branch_not_dispatched(self):
        opts=(choice('明天去吧',.46),choice('后天去吧',.55)); scene=Scene('dialogue','凯亚|选择日期',opts)
        r,d,_=replay([scene,scene],['one']); self.assertEqual(r['stop_reason'],'model_chose_wrong_branch'); d.click_at.assert_not_called()

    def test_option_moved_during_inference(self):
        a=Scene('dialogue','a',(choice('后天去吧',.45),)); b=Scene('dialogue','a',(choice('后天去吧',.60),))
        r,d,_=replay([a,b,b],['one']); self.assertEqual(r['stop_reason'],'stale_observation');d.click_at.assert_not_called()

    def test_no_input_on_ambiguous_or_unrecognized_dialogue(self):
        for s in (Scene('options_unreadable'),Scene('dialogue','a',(choice('其他',.6),)),
                  Scene('dialogue','a',(choice('后天去吧',.6),choice('后天去吧',.7)))):
            r,d,_=replay([s,s],[]); self.assertEqual(r['inputs'],0); self.assertFalse(r['confirmed_ending']); d.click_at.assert_not_called()

    def test_no_unobserved_effect_or_double_interaction(self):
        r,d,c=replay([NPC]*6,['F']);self.assertEqual(r['stop_reason'],'no_observed_transition');self.assertEqual(r['inputs'],1);self.assertFalse(r['confirmed_ending'])
        self.assertEqual(c.act.call_count,1); self.assertEqual(d.execute.call_count,1)

    def test_delayed_transition_is_observed_without_repeating_input(self):
        album=Scene('album',album=NAMES[:4],count=4)
        r,d,c=replay([NPC,NPC,NPC,MORE,MORE,album,album],['F','Space'])
        self.assertTrue(r['confirmed_ending']); self.assertEqual(r['inputs'],2)
        self.assertEqual(c.act.call_count,2); self.assertEqual(d.execute.call_count,2)
        self.assertEqual(r['steps'][1]['status'],'awaiting_transition')

    def test_final_album_requires_complete_consistent_evidence(self):
        scene=Scene('dialogue','凯亚|选择日期',(choice('后天去吧',.55),))
        bad=Scene('album',album=(NAMES[3],),count=4)
        # Unknown observation stops the loop; the final independent view must not
        # turn an incomplete album into a successful ending.
        r,_,_=replay([scene,scene,Scene('unknown'),bad],['one'])
        self.assertFalse(r['confirmed_ending'])
        self.assertIn('incomplete evidence',r['stop_reason'])

    def test_branch_report_discloses_rule_admission(self):
        scene=Scene('dialogue','凯亚|选择日期',(choice('后天去吧',.55),))
        r,_,_=replay([scene],['one'],execute=False)
        row=r['steps'][0]
        self.assertEqual(row['selection_authority'],'route_keyword_gate')
        self.assertEqual(len(row['admitted_actions']),2)

    def test_evidence_not_count_only(self):
        self.assertRaises(ValueError,missing,Scene('album',count=3),DATA)
        self.assertEqual([e['id'] for e in missing(Scene('album',count=3,album=NAMES[:3]),DATA)],['kaeya-4','kaeya-5'])

    def test_terrain_backend_override_is_explicit(self):
        route=DATA['endings'][4]; obs=Scene('world','与凯亚对话',distance=179)
        client=Mock(); client.act.return_value=Decision(WAIT,None,'stop',21,50)
        img=Image.new('RGB',(320,180),'white'); ImageDraw.Draw(img).rectangle((0,0,160,140), fill='gray')
        ground=dict(mode='ground',stamina=None,safe_directions=('forward',),landing_direction=None,glide_requested=False)
        for extra, want in (({},{'model':'small','base_url':'http://a/v1'}),
                            ({'terrain_model':'big','terrain_url':'http://b/v1'},{'model':'big','base_url':'http://b/v1'})):
            with patch('uga.quest.observe_terrain',return_value=ground) as terrain:
                with tempfile.TemporaryDirectory() as tmp:
                    run(None,route,DATA,Path(tmp),model='small',base_url='http://a/v1',steps=1,seconds=30,
                        execute=False,client=client,capture=lambda _:img,observe=lambda _:obs,pause=lambda _:None,**extra)
            terrain.assert_called_once()
            self.assertEqual(terrain.call_args.kwargs['model'],want['model'])
            self.assertEqual(terrain.call_args.kwargs['base_url'],want['base_url'])

    def test_free_mode_model_decides_travel(self):
        route=DATA['endings'][4]; driver=Mock(); driver.is_target_active.return_value=True
        driver.stop_requested.return_value=False
        client=Mock(); client.act.side_effect=[Decision(free_menu()[0],None,'stop',21,50),
                                               Decision(WAIT,None,'stop',21,50)]
        img=Image.new('RGB',(320,180),'white'); ImageDraw.Draw(img).rectangle((0,0,160,140), fill='gray')
        seq=[Scene('world','与凯亚对话',distance=179),Scene('world','与凯亚对话',distance=178),
             Scene('world','与凯亚对话',distance=176),Scene('world','与凯亚对话',distance=176)]
        ground=dict(mode='ground',stamina=None,safe_directions=('forward',),landing_direction=None,glide_requested=False)
        with patch('uga.quest.observe_terrain',return_value=ground) as terrain:
            with tempfile.TemporaryDirectory() as tmp:
                report=run(None,route,DATA,Path(tmp),model='fake',base_url='',steps=2,seconds=30,execute=True,
                    free=True,client=client,driver=driver,capture=lambda _:img,observe=Mock(side_effect=seq),
                    pause=lambda _:None)
        self.assertEqual(report['decision_authority'],'model_free'); self.assertEqual(report['inputs'],1)
        self.assertTrue(terrain.call_args.kwargs['bold'])
        self.assertEqual(report['steps'][0]['selection_authority'],'model_free_choice')
        self.assertEqual(driver.execute.call_count,1)
        self.assertIn('move_left',report['steps'][0]['candidates'])
        self.assertIn('recent tracked distances: 179 → 176',client.act.call_args.kwargs['context'])

    def test_free_mode_rechecks_transient_unknown(self):
        route=DATA['endings'][4]; driver=Mock(); driver.is_target_active.return_value=True
        driver.stop_requested.return_value=False
        client=Mock(); client.act.side_effect=[Decision(free_menu()[0],None,'stop',21,50),
                                               Decision(WAIT,None,'stop',21,50)]
        img=Image.new('RGB',(320,180),'white'); ImageDraw.Draw(img).rectangle((0,0,160,140), fill='gray')
        seq=[Scene('world','与凯亚对话',distance=179),Scene('world','与凯亚对话',distance=179),
             Scene('unknown'),Scene('world','与凯亚对话',distance=179),Scene('world','与凯亚对话',distance=179)]
        ground=dict(mode='ground',stamina=None,safe_directions=('forward',),landing_direction=None,glide_requested=False)
        with patch('uga.quest.observe_terrain',return_value=ground):
            with tempfile.TemporaryDirectory() as tmp:
                report=run(None,route,DATA,Path(tmp),model='fake',base_url='',steps=3,seconds=30,execute=True,
                    free=True,client=client,driver=driver,capture=lambda _:img,observe=Mock(side_effect=seq),
                    pause=lambda _:None)
        self.assertEqual(report['stop_reason'],'step_budget'); self.assertEqual(report['inputs'],1)
        self.assertEqual(report['steps'][1]['status'],'unknown_recheck')
        self.assertEqual(client.act.call_count,2)

    def test_free_option_choice_is_not_keyword_gated(self):
        route=DATA['endings'][3]
        opts=(choice('其他选项',.46),choice('后天去吧',.55)); branch=Scene('dialogue','凯亚|选择日期',opts)
        more=Scene('dialogue','凯亚|继续')
        driver=Mock(); driver.is_target_active.return_value=True; driver.stop_requested.return_value=False
        client=Mock(); client.act.side_effect=[Decision(tap('one'),None,'stop',21,50),
                                               Decision(tap('Space'),None,'stop',21,50)]
        img=Image.new('RGB',(320,180),'white'); ImageDraw.Draw(img).rectangle((0,0,160,140), fill='gray')
        seq=[branch,branch,more,more,more]
        with tempfile.TemporaryDirectory() as tmp:
            report=run(None,route,DATA,Path(tmp),model='fake',base_url='',steps=2,seconds=30,execute=True,
                free=True,client=client,driver=driver,capture=lambda _:img,observe=Mock(side_effect=seq),
                pause=lambda _:None)
        row=report['steps'][0]
        self.assertEqual(row['selection_authority'],'model_free_choice')
        self.assertEqual(row['selected_text'],'其他选项'); self.assertFalse(row['route_keyword_match'])
        self.assertNotEqual(report['stop_reason'],'model_chose_wrong_branch')
        driver.click_at.assert_called_with(*opts[0].center)

    def test_stream_capture_freshness(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); (d/'frames').mkdir()
            Image.new('RGB',(60,40),'gray').save(d/'frames'/'frame0.png')
            meta=json.dumps({'file':'frames/frame0.png','ts':1_000_000.0})
            # workDir layout (latest.json beside frames/, path relative to workDir)
            (d/'latest.json').write_text(meta,encoding='utf-8')
            self.assertEqual(read_stream_capture(d,now=lambda:1000.05).size,(60,40))
            (d/'latest.json').unlink()
            # frames-folder layout (latest.json inside frames/, bare file name)
            (d/'frames'/'latest.json').write_text(
                json.dumps({'file':'frame0.png','ts':1_000_000.0}),encoding='utf-8')
            self.assertEqual(read_stream_capture(d,now=lambda:1000.05).size,(60,40))
            self.assertEqual(read_stream_capture(d/'frames',now=lambda:1000.05).size,(60,40))
            with self.assertRaises(RuntimeError) as ctx: read_stream_capture(d,now=lambda:1004.0)
            self.assertEqual(str(ctx.exception),'frame_stream_stale')
            (d/'frames'/'latest.json').write_text('{}',encoding='utf-8')
            with self.assertRaises(RuntimeError) as ctx: read_stream_capture(d,now=lambda:1000.05)
            self.assertEqual(str(ctx.exception),'frame_stream_unavailable')

    def test_terrain_contract_and_hidden_bar(self):
        self.assertEqual(decode('injected invalid output')['mode'],'unknown')
        self.assertEqual(decode('ground/forward/hidden')['safe_directions'],('forward',));self.assertIsNone(decode('ground/forward/hidden')['stamina'])
        self.assertFalse(decode('gliding/left/high',True)['glide_requested']);self.assertFalse(decode('falling/left/high')['glide_requested'])
        self.assertTrue(decode('falling/left/high',True)['glide_requested']);self.assertFalse(decode('falling/none/high',True)['glide_requested'])
