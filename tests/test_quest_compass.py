from pathlib import Path
from unittest import TestCase
from PIL import Image, ImageDraw
from uga.quest_compass import read_compass


class CompassTests(TestCase):
    def test_unsupported_frame_and_absent_evidence(self):
        for image in (None, Image.new('RGB', (1152, 400)), Image.new('RGB', (620, 620)),
                      Image.new('RGB', (1152, 622), (55, 65, 75))):
            self.assertIsNone(read_compass(image))

    def test_reference_frame_measures_camera_fan_and_requires_marker(self):
        path = Path(__file__).resolve().parents[1] / 'artifacts/kaeya-yi38uwam/after.png'
        if not path.is_file():
            self.skipTest('optional redacted local bridge capture absent')
        with Image.open(path) as src:
            img = src.convert('RGB')
        img.thumbnail((1152, 720))
        c = read_compass(img)
        self.assertIsNotNone(c)
        self.assertEqual(c['heading_source'], 'camera_fan')
        self.assertAlmostEqual(c['heading_deg'], 73, delta=3)
        self.assertAlmostEqual(c['target_deg'], 193, delta=3)
        self.assertAlmostEqual(c['error_deg'], 120, delta=4)
        padded = Image.new('RGB', (img.width, img.height + 60))
        padded.paste(img, (0, 30))
        letterbox = read_compass(padded)
        self.assertIsNotNone(letterbox)
        self.assertAlmostEqual(letterbox['error_deg'], c['error_deg'], delta=1)
        self.assertAlmostEqual(letterbox['target_px'][1], c['target_px'][1] + 30, delta=1)
        from uga.quest_vision import privacy_frame
        masked = read_compass(privacy_frame(padded))
        self.assertIsNotNone(masked)
        self.assertAlmostEqual(masked['error_deg'], c['error_deg'], delta=1)
        x, y = c['target_px']
        ImageDraw.Draw(img).rectangle((int(x)-8, int(y)-8, int(x)+8, int(y)+8), fill=(60, 65, 68))
        self.assertIsNone(read_compass(img))
