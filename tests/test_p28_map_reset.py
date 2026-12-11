from pathlib import Path
from unittest import TestCase, skipUnless

from PIL import Image
from uga.p28_map_reset import match

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT/'artifacts/p28-navigation'


@skipUnless((REF/'reset-map.png').is_file(), 'local map capture not available')
class ResetEvidenceTests(TestCase):
    def test_stack_and_panel_are_different_stages(self):
        with Image.open(REF/'reset-options.png') as choices, Image.open(REF/'reset-panel.png') as panel:
            search = (1400, 0, 1750, 178)
            self.assertLess(match(choices, 'panel', search)[0], .92)
            self.assertGreater(match(panel, 'panel', search)[0], .99)
            score, pos = match(choices, 'choice',(650,140,1920,1035))
            self.assertGreater(score,.99); self.assertEqual(pos,(1281,708))

    def test_terrain_not_present_in_world_hud(self):
        with Image.open(REF/'forward-probe/0-before.png') as world:
            self.assertLess(match(world, 'gorge',(340,80,1570,1000))[0],.9)
