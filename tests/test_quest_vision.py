"""No desktop, game, or external service. WinRT fixture checks are opt-in."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
from uga.quest_vision import Label, inspect, labels_from_words, privacy_frame, read_labels

ROOT = Path(__file__).resolve().parents[1]
GUIDE = json.loads((ROOT / 'data/kaeya_hangout.json').read_text(encoding='utf8'))


def lab(text, x, y, width=.07, height=.024):
    return Label(text, (x-width/2, y-height/2, x+width/2, y+height/2))


def fill(frame, box, color):
    limits = tuple(round(v*n) for v,n in zip(box, (*frame.size,*frame.size)))
    ImageDraw.Draw(frame).rectangle(limits, fill=color)


class QuestVisionTests(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new('RGB', (1280,720), (26,26,26))
        self.task = lab('与凯亚对话', .080,.240)
        self.hp = lab('Lv.81', .42,.935)
        self.distance = lab('179m', .057,.267,.027)
        self.speaker = lab('凯亚', .50,.804,.038,.026)
        self.sub = lab('这一次我们去哪里？',.5,.885,.33)
        self.album = [lab('旅程记录',.51,.20), lab('搜集进度：3/5', .702,.783)]
        self.names = [lab(n,x,.44) for n,x in zip(('问题','不系之舟','温暖的葡萄'),(.28,.46,.63))]

    def classify(self, *labels):
        return inspect(self.frame, labels, GUIDE)

    def test_world_requires_known_tracker_and_hud_or_hp_bar(self):
        self.assertEqual(self.classify(self.task, self.distance).kind, 'unknown')
        fill(self.frame, (.425,.929,.49,.936), (150,215,34))
        scene = self.classify(self.task, self.distance)
        self.assertEqual((scene.kind, scene.text, scene.distance,scene.npc),
                         ('world','与凯亚对话',179,''))
        # A one-glyph OCR dropout ('凯') keeps the canonical tracker text.
        scene = self.classify(lab('与亚对话', .080,.240), self.distance)
        self.assertEqual((scene.kind, scene.text, scene.distance), ('world','与凯亚对话',179))
        self.assertEqual(self.classify(lab('凯亚', .080,.24)).kind, 'unknown')
        self.assertEqual(self.classify(lab('与凯亚对话', .63,.53)).kind, 'unknown')
        self.assertEqual(self.classify(self.hp,lab('去商场找其他人',.080,.24)).kind,'unknown')

    def test_distance_needs_unit_and_task_geometry_and_agreement(self):
        for bad in ['1790','179','1.79m','179mm','179km','120m?']:
            with self.subTest(bad=bad):
                self.assertIsNone(self.classify(self.task,self.hp,lab(bad,.057,.267,.027)).distance)
        self.assertIsNone(self.classify(self.task,self.hp,lab('6m',.24,.27)).distance)
        self.assertIsNone(self.classify(self.task,self.hp,self.distance,
                                        lab('17m',.057,.267,.027)).distance)
        self.assertEqual(self.classify(self.task,self.hp,lab('28m',.057,.267,.027)).distance,28)

    def test_vertical_qualifier_is_only_reported_from_agreeing_tracker_labels(self):
        common = (self.task, self.hp)
        above = lab('高处 12m', .062,.267,.04)
        self.assertEqual((self.classify(*common, above).distance,self.classify(*common, above).vertical),
                         (12,'higher'))
        self.assertEqual(self.classify(*common,lab('下方 12m', .062,.267,.04)).vertical,'lower')
        self.assertIsNone(self.classify(*common,above,lab('12m',.065,.265,.035),
                                        lab('低处 12m',.062,.267,.04)).vertical)
        self.assertIsNone(self.classify(*common,above,lab('10m',.065,.266,.04)).vertical)

    def test_npc_requires_same_row_interaction_prompt(self):
        common = (self.task,self.hp)
        self.assertEqual(self.classify(*common, lab('凯亚',.62,.57)).npc, '')
        self.assertEqual(self.classify(*common, lab('F',.57,.39),lab('凯亚',.62,.57)).npc, '')
        self.assertEqual(self.classify(*common,lab('F',.57,.565),lab('凯亚',.62,.57)).npc, '凯亚')
        self.assertEqual(self.classify(*common,lab('F凯亚',.61,.53)).npc, '凯亚')

    def test_menu_blocks_both_tracker_and_dialogue(self):
        fill(self.frame, self.speaker.box, (250,195,46))
        for text in ('任务总览','邀约事件·凯亚','联机申请','祈愿','商店'):
            with self.subTest(text=text):
                s = self.classify(lab(text,.10,.051), self.task, self.hp, self.speaker, self.sub)
                self.assertEqual((s.kind,s.options,s.npc), ('menu',(),''))

    def test_dialogue_requires_gold_and_separate_subtitle_and_scopes_choices(self):
        choice = lab('后天去吧。', .69,.58,.19)
        outside = lab('明天去吧。', .25,.33,.15)
        self.assertEqual(self.classify(self.speaker,self.sub,choice).kind,'unknown')
        fill(self.frame, self.speaker.box, (250,194,51))
        self.assertEqual(self.classify(self.speaker,choice).kind,'unknown')
        s = self.classify(self.speaker,self.sub,choice,outside)
        self.assertEqual((s.kind,s.options,s.text),('dialogue',(choice,),'凯亚|这一次我们去哪里'))
        self.assertNotEqual(self.classify(self.speaker,self.sub,choice,self.hp).kind,'dialogue')

    def test_unreadable_buttons_do_not_permit_advance(self):
        fill(self.frame,self.speaker.box,(255,194,40))
        common = (self.speaker,self.sub)
        self.assertEqual(self.classify(*common).kind,'options_unreadable')
        self.assertEqual(self.classify(*common,lab('?',.70,.60)).kind,'options_unreadable')
        nxt = lab('点击空白处继续',.49,.945,.14)
        self.assertEqual(self.classify(*common,nxt).kind,'dialogue')
        fill(self.frame,(.56,.522,.86,.583),(147,147,147))
        self.assertEqual(self.classify(*common,nxt).kind,'options_unreadable')

    def test_dialogue_crop_rereads_keep_original_choice_boxes_and_reading_order(self):
        fill(self.frame, self.speaker.box, (250,194,51))
        top = lab('今天去吧。', .69,.50,.19)
        bottom = lab('后天去吧。', .69,.60,.19)
        duplicate = lab('今天去吧。', .692,.501,.19)
        second_line = lab('顺便去看看朋友。', .50,.918,.33)
        scene = self.classify(self.speaker, second_line, self.sub, bottom, top, duplicate, self.sub)
        self.assertEqual(scene.kind, 'dialogue')
        self.assertEqual(scene.options, (top, bottom))
        self.assertEqual(scene.text, '凯亚|这一次我们去哪里顺便去看看朋友')
        self.assertEqual(scene.options[0].box, top.box)  # no guessed button rectangle

    def test_conflicting_option_rereads_and_invalid_boxes_fail_closed(self):
        fill(self.frame, self.speaker.box, (250,194,51))
        common = (self.speaker, self.sub)
        first = lab('今天去吧。', .69,.58,.19)
        conflict = lab('明天去吧。', .692,.581,.19)
        self.assertEqual(self.classify(*common, first, conflict).kind, 'options_unreadable')
        for box in [(.60,.55,1.02,.58), (.75,.55,.60,.58), (.60,.55,.80,.81)]:
            with self.subTest(box=box):
                scene = self.classify(*common, Label('今天去吧。', box))
                self.assertEqual((scene.kind, scene.options), ('options_unreadable', ()))

    def test_subtitle_and_choice_menu_words_are_not_menu_chrome(self):
        fill(self.frame, self.speaker.box, (250,194,51))
        subtitle = lab('我们到商店购买东西吧。', .50,.885,.36)
        choice = lab('领取以后再走吧。', .69,.58,.21)
        scene = self.classify(self.speaker, subtitle, choice)
        self.assertEqual((scene.kind, scene.options), ('dialogue', (choice,)))
        self.assertEqual(self.classify(self.speaker, subtitle, choice,
                                      lab('任务总览',.10,.051)).kind, 'menu')

    def test_continue_prompt_is_not_part_of_subtitle_or_inferred_from_a_diamond(self):
        fill(self.frame, self.speaker.box, (250,194,51))
        common = (self.speaker, self.sub)
        scene = self.classify(*common, lab('点击继续', .50,.925,.14))
        self.assertEqual((scene.kind,scene.text), ('dialogue','凯亚|这一次我们去哪里'))
        # No real dialogue frame has established this icon's shape/location yet.
        # A plausible scene highlight must not turn missing option OCR into advance.
        w,h = self.frame.size
        ImageDraw.Draw(self.frame).polygon([(w//2,round(.947*h)),
            (w//2+6,round(.957*h)),(w//2,round(.967*h)),(w//2-6,round(.957*h))],
            fill='white')
        self.assertEqual(self.classify(*common).kind, 'options_unreadable')
        self.assertEqual(self.classify(self.speaker).kind, 'unknown')

    def test_conflicting_speakers_do_not_create_dialogue(self):
        fill(self.frame, self.speaker.box, (250,194,51))
        other = lab('派蒙', .50,.804,.038,.026)
        choice = lab('今天去吧。', .69,.58,.19)
        self.assertEqual(self.classify(self.speaker,other,self.sub,choice).kind, 'unknown')

    def test_task_substitution_and_duplicate_hud_are_not_task_evidence(self):
        for bad in ('与凯亚对活', '前往晨曦洒庄'):
            with self.subTest(task=bad):
                self.assertEqual(self.classify(lab(bad,.08,.24),self.hp,self.hp).kind, 'unknown')
        self.assertEqual(self.classify(self.task,lab('寻找凯亚',.08,.24),self.hp).kind, 'unknown')
        self.assertEqual(self.classify(self.hp,self.hp).kind, 'unknown')
        self.assertEqual(self.classify(self.task,self.task,self.hp,self.distance).distance, 179)

    def test_conflicting_npc_interactions_do_not_pick_a_name(self):
        scene = self.classify(self.task,self.hp,lab('F凯亚',.61,.53),lab('F迪卢克',.61,.60))
        self.assertEqual(scene.npc, '')

    def test_album_needs_title_footer_and_all_collected_names(self):
        ok = self.classify(*self.album,*self.names)
        self.assertEqual((ok.kind,ok.count,ok.album),('album',3,('问题','不系之舟','温暖的葡萄')))
        for labels in [self.album+self.names[:2], [self.album[0]]+self.names,
                       [self.album[0],lab('搜集进度：3/5',.83,.04)]+self.names,
                       [self.album[0],lab('搜集进度：3/4',.70,.783)]+self.names,
                       [lab('旅程记录',.91,.04),self.album[1]]+self.names]:
            s = self.classify(*labels)
            self.assertIsNone(s.count)
            self.assertEqual(s.album, ())
        zero = self.classify(self.album[0],lab('搜集进度：0/5', .702,.783))
        self.assertEqual((zero.count,zero.album),(0,()))

    def test_crop_remapping_and_column_splitting(self):
        lines=[{'words':[{'b':[4,2,7,8],'t':'后'},{'b':[12,2,8,8],'t':'天'},
                         {'b':[85,1,9,6],'t':'另'}]}]
        self.assertEqual([l.text for l in labels_from_words(lines,(100,20))], ['后天','另'])
        with patch('uga.quest_vision._run_ocr',return_value={'tracker.png':lines}):
            labels=read_labels(self.frame)
        self.assertEqual([l.text for l in labels], ['后天','另'])
        self.assertTrue(all(l.within(.0364,.221,.174,.291) for l in labels))

    def test_isolated_white_title_can_anchor_tracker_on_textured_background(self):
        frame = Image.new('RGB',(1920,1080),(26,26,26))
        words = [{'words':[{'b':[15,8,100,24],'t':'与凯亚对话'}]}]
        with patch('uga.quest_vision._run_ocr', return_value={'quest_title_white.png':words}):
            labels = read_labels(frame)
        self.assertEqual([l.text for l in labels],['与凯亚对话'])
        self.assertTrue(labels[0].within(.039,.227,.174,.261))
        self.assertEqual(inspect(frame,[*labels,self.hp,self.distance],GUIDE).kind,'world')
        self.assertEqual(inspect(frame,labels,GUIDE).kind,'unknown')

    def test_isolated_gold_distance_resolves_partial_raw_crop_only_in_tracker_lane(self):
        raw = [{'words': [{'b': [15, 125, 20, 12], 't': '8m'}]}]
        gold = [{'words': [{'b': [8, 18, 42, 16], 't': '118m'}]}]
        with patch('uga.quest_vision._run_ocr', return_value={
                'tracker.png': raw, 'tracker_gold.png': gold}):
            labels = read_labels(self.frame)
        self.assertEqual([l.text for l in labels], ['118m'])
        with patch('uga.quest_vision._run_ocr', return_value={
                'tracker.png': raw, 'tracker_gold.png': []}):
            self.assertEqual([l.text for l in read_labels(self.frame)], ['8m'])

    def test_native_1080p_gold_punctuation_does_not_erase_correct_125m(self):
        # Exact WinRT word rows from artifacts/current-world-20261130.png.
        raw = [{'words': [{'b': [30,98,95,31], 't': '125m'}]}]
        gold = [{'words': [{'b': [37,105,14,28], 't': '、'},
                           {'b': [50,90,82,40], 't': '25m'}]}]
        frame = Image.new('RGB',(1920,1080),(26,26,26))
        with patch('uga.quest_vision._run_ocr',return_value={
                'tracker.png': raw, 'tracker_gold.png': gold}):
            labels = read_labels(frame)
        self.assertEqual([l.text for l in labels], ['125m'])
        scene = inspect(frame, [self.task,self.hp,*labels], GUIDE)
        self.assertEqual((scene.kind,scene.distance), ('world',125))
        self.assertIsNone(self.classify(self.task,self.hp,lab('、25m',.057,.267,.027)).distance)

    def test_native_1080p_partial_gold_9m_cannot_overrule_raw_119m(self):
        # Exact rows from kaeya-round4/visual-first/pilot-13cmywo_/frame-025.png.
        raw = [{'words': [{'b': [30,99,83,31], 't': '119m'}]}]
        gold = [{'words': [{'b': [65,30,55,30], 't': '9m'}]}]
        frame = Image.new('RGB',(1920,1080),(26,26,26))
        with patch('uga.quest_vision._run_ocr',return_value={
                'tracker.png': raw, 'tracker_gold.png': gold}):
            labels = read_labels(frame)
        self.assertEqual([l.text for l in labels], ['119m'])
        self.assertEqual(inspect(frame,[self.task,self.hp,*labels],GUIDE).distance,119)

    def test_gold_disagreement_remains_unknown_without_shared_suffix_and_geometry(self):
        raw = [{'words': [{'b': [30,99,83,31], 't': '119m'}]}]
        for box,text in [([65,30,55,30],'8m'), ([165,30,55,30],'9m'),
                         ([65,110,55,30],'9m')]:
            with self.subTest(box=box,text=text):
                with patch('uga.quest_vision._run_ocr',return_value={
                        'tracker.png':raw,'tracker_gold.png':[{'words':[{'b':box,'t':text}]}]}):
                    labels = read_labels(Image.new('RGB',(1920,1080)))
                self.assertEqual(len(labels),2)
                # The unrelated crop cannot destroy either OCR observation.
                if box == [65,30,55,30]:
                    self.assertIsNone(inspect(self.frame,[self.task,self.hp,*labels],GUIDE).distance)

    def test_option_and_controls_roi_boxes_remap_to_client_at_both_resolutions(self):
        rows = [{'words':[{'b':[80,70,90,25],'t':'今天去吧。'}]}]
        controls = [{'words':[{'b':[25,90,35,20],'t':'Space'}]}]
        for size in [(1280,720),(1920,1080)]:
            with self.subTest(size=size):
                frame = Image.new('RGB',size)
                with patch('uga.quest_vision._run_ocr',return_value={
                        'options.png':rows,'controls.png':controls}):
                    labels = read_labels(frame)
                option, control = labels
                fw,fh = size
                rect = (.512,.27,.956,.80)
                left,top,right,bottom = [round(v*n) for v,n in zip(rect,(fw,fh,fw,fh))]
                factor = min(2*622/fh,2304/max(right-left,bottom-top))
                cw,ch = round((right-left)*factor),round((bottom-top)*factor)
                expected = ((left+80/cw*(right-left))/fw,(top+70/ch*(bottom-top))/fh,
                            (left+170/cw*(right-left))/fw,(top+95/ch*(bottom-top))/fh)
                for actual,wanted in zip(option.box,expected):
                    self.assertAlmostEqual(actual,wanted)
                self.assertTrue(control.within(.76,.83,.995,.96))
                self.assertEqual((option.text,control.text),('今天去吧。','Space'))
                self.assertTrue(all(0<=v<=1 for l in labels for v in l.box))

    def test_redaction_does_not_modify_source(self):
        white = Image.new('RGB',(100,100),'white')
        result = privacy_frame(white)
        self.assertEqual(white.getpixel((99,99)),(255,255,255))
        self.assertNotEqual(result.getpixel((99,99)),(255,255,255))
        self.assertNotEqual(result.getpixel((1,99)),(255,255,255))
        self.assertEqual(result.getpixel((50,50)),(255,255,255))


@unittest.skipUnless(os.name == 'nt' and os.environ.get('UGA_TEST_WINRT_OCR')=='1',
                     'opt-in: installed Simplified Chinese OCR + redacted saved smoke frames')
class RealSnapshotOCRTests(unittest.TestCase):
    def test_native_resolution_distance_counterexamples(self):
        fixtures = [
            ('current-world-20261130.png',125),
            ('kaeya-round4/visual-first/pilot-13cmywo_/frame-025.png',119),
            ('kaeya-round4/visual-first/pilot-13cmywo_/last-view.png',118),
        ]
        for filename,distance in fixtures:
            with self.subTest(snapshot=filename):
                path = ROOT/'artifacts'/filename
                if not path.exists():
                    self.skipTest('local native-resolution smoke frame not installed')
                with Image.open(path) as img:
                    labels = read_labels(img)
                    scene = inspect(img,labels,GUIDE)
                self.assertEqual((scene.kind,scene.text,scene.distance),('world','与凯亚对话',distance))
                self.assertTrue(all(0<=v<=1 for l in labels for v in l.box))

    def test_saved_snapshots(self):
        for filename, kind in [('world.png','world'),('world-recaptured.png','world'),('album-before.png','album')]:
            with self.subTest(snapshot=filename):
                with Image.open(ROOT/'artifacts'/'kaeya-smoke'/filename) as img:
                    scene = inspect(img,read_labels(img),GUIDE)
                self.assertEqual(scene.kind,kind)
                if kind == 'world':
                    self.assertEqual((scene.text,scene.distance), ('与凯亚对话',179))
                else:
                    self.assertEqual((scene.count,scene.album),(3,('问题','不系之舟','温暖的葡萄')))


if __name__ == '__main__':
    unittest.main()
