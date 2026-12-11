import json
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from uga.quest_hud import climb_controls


ROOT = Path(__file__).resolve().parents[1]


def synthetic_climbing_frame(*, matching_icons=2, size=(1920, 1080)):
    data = json.loads((ROOT / 'data/climb-icons.json').read_text(encoding='utf-8'))
    image = Image.new('RGB', size, '#101820')
    draw = ImageDraw.Draw(image)
    rw, rh = data['reference_size']
    sx, sy = size[0] / rw, size[1] / rh
    for box, mask in zip(data['boxes'][:matching_icons], data['masks'][:matching_icons]):
        for x, y in mask:
            px = round((box[0] + x) * sx)
            py = round((box[1] + y) * sy)
            draw.point((px, py), fill='white')
    return image


class QuestHudTests(unittest.TestCase):
    def test_paired_template_matches_and_one_icon_is_not_enough(self):
        paired = climb_controls(synthetic_climbing_frame())
        single = climb_controls(synthetic_climbing_frame(matching_icons=1))

        self.assertTrue(paired['supported'])
        self.assertTrue(paired['climbing'])
        self.assertGreaterEqual(min(paired['scores']), paired['threshold'])
        self.assertFalse(single['climbing'])
        self.assertGreater(single['scores'][0], single['scores'][1])

    def test_empty_controls_do_not_claim_ground_or_climbing(self):
        result = climb_controls(Image.new('RGB', (1920, 1080), '#101820'))

        self.assertTrue(result['supported'])
        self.assertFalse(result['climbing'])
        self.assertEqual(result['scores'], [0.0, 0.0])

    def test_small_and_non_16_by_9_images_are_explicitly_unsupported(self):
        for size in ((960, 540), (1920, 1200)):
            with self.subTest(size=size):
                result = climb_controls(Image.new('RGB', size, 'white'))
                self.assertFalse(result['supported'])
                self.assertFalse(result['climbing'])
                self.assertEqual(result['scores'], [])


if __name__ == '__main__':
    unittest.main()
