from pathlib import Path
from unittest import TestCase, skipUnless
from PIL import Image
from uga.p28_witness import inspect_native

ROOT = Path(__file__).resolve().parents[1] / 'artifacts'
PILOT = ROOT/'p28-navigation/pilot/move-erscumat'

@skipUnless(PILOT.is_dir(), 'optional native acquisition')
class NativeLampTests(TestCase):
    def test_masked_lamp_and_warm_pet_are_separate(self):
        for path, expected in [(PILOT/'inspection-9.jpg', True),
                              (PILOT/'inspection-1.jpg', False),
                              (ROOT/'lamp-9b/lamp-w4qay6wl/stop-2.png', False)]:
            with Image.open(path) as im:
                row = inspect_native(im)
            self.assertIs(row['visible'], expected)
            self.assertEqual(row['bbox'] is not None, expected)

    def test_flat_yellow_cannot_be_a_lamp(self):
        self.assertFalse(inspect_native(Image.new('RGB',(480,270),'gold'))['visible'])
