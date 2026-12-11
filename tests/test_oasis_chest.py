from pathlib import Path
from unittest import TestCase
from PIL import Image
from uga.guide import load_guide
from uga.oasis_chest import ROOT,text_prompt,marker,rear_view,sealed_view,feature_fit
from uga.oasis_reset import scan

SURVEY=ROOT/'artifacts/oasis-chests/runs/survey-c87fw39d'
CLOSE=ROOT/'artifacts/oasis-chests/calibration/near-3a7pe8t5'
CONFIG=load_guide(ROOT/'data/guides/oasis-rear-chest-dry.json').source['runtime']
class OasisTests(TestCase):
    def test_right_is_distractor_even_with_chest_hud(self):
        with Image.open(SURVEY/'02.jpg') as im:
            self.assertTrue(marker(im));self.assertTrue(sealed_view(im,CONFIG));self.assertFalse(rear_view(im,CONFIG)['matched']);self.assertIsNone(text_prompt(im)[0])
    def test_rear_mark_not_completion(self):
        with Image.open(SURVEY/'10.jpg') as im:
            self.assertTrue(rear_view(im,CONFIG)['matched']);self.assertFalse(sealed_view(im,CONFIG));self.assertIsNone(text_prompt(im)[0])
    def test_prompt_and_body_are_independent(self):
        with Image.open(CLOSE/'09.png') as im:
            self.assertEqual(text_prompt(im)[0],'精致的宝箱');self.assertTrue(feature_fit(im,'closed-body.png',(70,95)))
            edited=im.copy();edited.paste((37,42,47),(1215,519,1372,559));self.assertIsNone(text_prompt(edited)[0]);self.assertTrue(feature_fit(edited,'closed-body.png',(70,95)))
    def test_other_ice_statue_rejected(self):
        with Image.open(ROOT/'artifacts/p28-navigation/reset-panel.png') as im:
            self.assertGreater(scan(im,'oasis-panel.png',(1400,0,1800,190))[0],.95)  # why broad matching alone fails
            self.assertLess(scan(im,'oasis-region.png',(1516,93,1700,145))[0],.94)
        with Image.open(ROOT/'artifacts/oasis-chests/resets/verify-nnhefaj6/panel.jpg') as im:
            self.assertGreater(scan(im,'oasis-region.png',(1516,93,1700,145))[0],.94)
    def test_guide_cannot_open(self):
        g=load_guide(ROOT/'data/guides/oasis-rear-chest-dry.json');self.assertIs(g.source['runtime']['allow_interact'],False);self.assertNotIn('interact',[b.kind for b in g.blocks]);self.assertIsNone(g.source['video'])
