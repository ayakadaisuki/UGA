import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image, ImageDraw

from uga.actions import Controls
from uga.inspection import UiProfile


class UiProfileTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.image = Image.new('RGB', (640, 360), (40, 30, 20))
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((11, 16, 42, 44), fill='white')
        draw.ellipse((95, 22, 134, 62), fill='white')
        draw.polygon([(273, 130), (308, 151), (276, 171)], fill='white')
        self.image.save(root / 'scene.png')
        manifest = root / 'ui.json'
        manifest.write_text(json.dumps({'size': [640, 360], 'scenes': {'menu': {
            'reference': 'scene.png', 'anchors': [[0, 8, 53, 55, .85], [82, 12, 145, 72, .85]],
            'buttons': {'click_events': [280, 150, [265, 125, 318, 177, .9]]}}}}), encoding='utf-8')
        self.profile = UiProfile(manifest)

    def test_model_cannot_supply_coordinates_or_unlisted_actions(self):
        self.assertEqual(self.profile.state(self.image), 'menu')
        ids = {c['id'] for c in self.profile.candidates(self.image)}
        self.assertEqual(ids, {'wait', 'click_events', 'close_panel'})
        backend = Mock()
        with self.assertRaises(ValueError):
            self.profile.execute('type_text', self.image, Controls(), backend, Event())
        backend.backend.click_client.assert_not_called()
        self.profile.execute('click_events', self.image, Controls(), backend, Event())
        backend.backend.click_client.assert_called_once_with(280 / 639, 150 / 359)

    def test_action_goes_away_when_button_or_scene_no_longer_matches(self):
        self.image.paste('black', (265, 125, 318, 177))
        self.assertNotIn('click_events', [c['id'] for c in self.profile.candidates(self.image)])
        self.image.paste('black', (0, 8, 53, 55))
        self.assertEqual([c['id'] for c in self.profile.candidates(self.image)], ['wait'])
