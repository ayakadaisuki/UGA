from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import inspect
import json

from PIL import Image, ImageDraw
from uga import story_course as sc


class StoryCourseTests(TestCase):
    def test_controller_has_only_detached_pixels_no_env_or_seed(self):
        # No env instance exists while deciding. Recreate a raster from raw
        # bytes (no metadata or reference to a Course), and deny state access.
        src = sc.Course(sc.build_layout(21), seed=21).frame()
        image = Image.frombytes(src.mode, src.size, src.tobytes())
        self.assertEqual(list(inspect.signature(sc.Controller.decide).parameters), ['self', 'frame'])
        with patch.object(sc, 'Course', side_effect=AssertionError('must not instantiate env')), \
             patch.object(sc, 'build_layout', side_effect=AssertionError('must not inspect route')):
            action = sc.Controller().decide(image)
        self.assertIn(action['kind'], ('walk', 'turn'))
        self.assertEqual(set(action), {'kind', 'value', 'why'})

    def test_overlap_does_not_mask_world_marker(self):
        env = sc.Course()
        env.x, env.y = env.layout.npc[0], env.layout.npc[1]+100
        env.yaw = 0
        with patch.object(sc, 'read_minimap', return_value=None):
            self.assertEqual(sc.Controller().decide(env.frame())['kind'], 'walk')

    def test_dialogue_panel_survives_translucent_backgrounds_from_detached_pixels(self):
        env = sc.Course(sc.build_layout(2), seed=2)
        for background in (sc.GRASS, sc.PATH, (255, 255, 255)):
            for line in range(len(env.lines)):
                with self.subTest(background=background, line=line):
                    image = Image.new('RGB', (sc.W, sc.H), background)
                    env.line = line
                    env._dialogue(ImageDraw.Draw(image, 'RGBA'))
                    image = Image.frombytes(image.mode, image.size, image.tobytes())
                    self.assertTrue(sc.dialogue_box(image))
                    self.assertEqual(sc.sees_chevron(image), line == len(env.lines) - 1)
                    with patch.object(sc, 'Course', side_effect=AssertionError('no env access')), \
                         patch.object(sc, 'build_layout', side_effect=AssertionError('no route access')):
                        decision = sc.Controller().decide(image)
                    self.assertEqual(decision, {'kind': 'advance', 'why':
                                     'continue_chevron' if line == len(env.lines) - 1 else 'dialogue_line'})

    def test_dialogue_requires_both_panel_rim_and_dark_lane(self):
        env = sc.Course()
        dark = Image.new('RGB', (sc.W, sc.H), (12, 13, 15))
        env._chevron(ImageDraw.Draw(dark, 'RGBA'))
        rim_only = Image.new('RGB', (sc.W, sc.H), sc.PATH)
        ImageDraw.Draw(rim_only).rectangle((150, 496, 1130, 500), fill=(196, 168, 96))
        for image in (dark, rim_only):
            with self.subTest(pixel=image.getpixel((640, 520))):
                self.assertFalse(sc.dialogue_box(image))
                self.assertFalse(sc.sees_chevron(image))
                self.assertNotEqual(sc.Controller().decide(image)['kind'], 'advance')
        for phase in ('world', 'options', 'album', 'failed'):
            with self.subTest(phase=phase):
                env.phase = phase
                image = env.frame()
                self.assertFalse(sc.dialogue_box(image))
                self.assertFalse(sc.sees_chevron(image))

    def test_reversed_seals_and_wrong_option_are_not_a_success(self):
        for seed in (7, 8):
            env = sc.Course(sc.build_layout(seed), seed=seed)
            env.phase = 'options'
            image = env.frame()
            image = Image.frombytes(image.mode, image.size, image.tobytes())
            with patch.object(sc, 'Course', side_effect=AssertionError('no env access')), \
                 patch.object(sc, 'build_layout', side_effect=AssertionError('no route access')):
                decision = sc.Controller().decide(image)
            self.assertEqual(decision['index'], seed % 2)
            draw = ImageDraw.Draw(image)
            for y in (476,580):
                draw.rectangle((198,y,230,y+33),fill='#141618')
            self.assertEqual(sc.Controller().decide(image)['kind'], 'wait')
            env.act({'kind':'choose', 'index':1-decision['index']})
            self.assertEqual(env.phase, 'failed')
            self.assertFalse(sc.sees_badge(env.frame()))

    def test_cancel_budget_and_outputs(self):
        for cancelled, why, steps in ((True, 'cancelled', 0), (False, 'step_budget', 1)):
            with self.subTest(why=why), TemporaryDirectory() as tmp:
                r = sc.run_course(tmp, max_steps=1, cancelled=lambda: cancelled)
                self.assertEqual((r['success'],r['stop_reason'],r['step_count']), (False,why,steps))
                for key in ('report_path','gif_path','final_frame'):
                    self.assertTrue(Path(r[key]).is_file())
                self.assertFalse(r['real_game'])

    def test_default_and_failed_seed_verify_all_transitions_and_badge(self):
        for seed in (7, 2):
            with self.subTest(seed=seed), TemporaryDirectory() as tmp:
                r = sc.run_course(tmp, seed=seed, gif_every=8)
                self.assertTrue(r['success'], r['stop_reason'])
                self.assertEqual(r['final_phase'], 'album')
                self.assertLessEqual(r['step_count'], 260)
                self.assertEqual(r['chosen_option'], seed % 2)
                self.assertEqual([t['kind'] for t in r['transitions']], ['npc_to_dialogue','line','line','dialogue_to_options','option'])
                self.assertIs(r['transitions'][-1]['correct'], True)
                with Image.open(r['keyframes'][-1]) as im:
                    self.assertTrue(sc.sees_badge(im))
                with Image.open(r['keyframes'][-2]) as im:
                    self.assertEqual(sc.Controller().decide(im)['kind'], 'choose')
                trace = Path(r['report_path']).with_name('trace.jsonl').read_text(encoding='utf-8')
                rows = [json.loads(line) for line in trace.splitlines()]
                self.assertEqual(len(rows), r['step_count'])
                self.assertEqual([row['decision']['why'] for row in rows[-4:]],
                                 ['dialogue_line', 'dialogue_line', 'continue_chevron', 'gold_seal'])
