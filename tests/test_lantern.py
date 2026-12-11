"""Pixel-policy and independent verdict tests. Never send desktop input."""
import ast
import inspect
from pathlib import Path
from unittest import TestCase
from PIL import Image, ImageDraw
from uga.lantern_game import Town
from uga.lantern_policy import Policy
from uga.lantern_runner import verified
from uga import lantern_policy


class LanternTests(TestCase):
    def test_visual_policy_completes_varied_maps_and_remembers_seal(self):
        orders=set();seals=set()
        for seed in (0,1,2,3,7,8,13,21,42,99):
            with self.subTest(seed=seed):
                env=Town(seed); policy=Policy();states=[]
                for n in range(280):
                    d=policy.decide(env.frame());states.append(d['state'])
                    if 'key' in d:env.key(d['key'].lower())
                    elif 'click' in d:
                        self.assertIn('dialogue',states)
                        self.assertEqual(policy.memory,env.signal)
                        env.choose(d['click'])
                    else:break
                self.assertEqual(d['state'],'ending')
                self.assertTrue(env.witness()['success'])
                self.assertEqual(env.collisions,0)
                self.assertIn('interact',states)
                self.assertIn('choice',states)
                self.assertLess(n,279)
                orders.add(tuple(env.options));seals.add(env.signal)
        self.assertGreater(len(orders),2)
        self.assertEqual(seals,{'tide','ember','iris'})

    def test_policy_only_imports_public_hud_geometry(self):
        tree=ast.parse(inspect.getsource(lantern_policy))
        names=[x.module or '' for x in ast.walk(tree) if isinstance(x,ast.ImportFrom)]
        self.assertEqual(set(names),{'collections','dataclasses',''})
        self.assertNotIn('game',inspect.signature(Policy.decide).parameters)
        self.assertEqual(set(vars(Policy())),{'memory'})

    def test_choice_needs_clue_from_earlier_frame(self):
        env=Town(7);env.phase='choice';env.stage=1
        self.assertEqual(Policy().decide(env.frame())['state'],'unknown')
        p=Policy(memory=env.signal)
        d=p.decide(env.frame());self.assertEqual(env.options[d['click']],env.signal)
        env.choose(1-env.options.index(env.signal))
        self.assertEqual(p.decide(env.frame())['state'],'failed')
        self.assertFalse(env.witness()['success'])

    def test_wrong_size_and_blank_frames_never_admit_input(self):
        for size in ((960,540),(480,270),(1280,720)):
            for color in ('black','white'):
                d=Policy().decide(Image.new('RGB',size,color))
                self.assertEqual(d['state'],'unknown')
                self.assertNotIn('key',d);self.assertNotIn('click',d)

    def test_ending_requires_pixels_and_game_witness_agree(self):
        r=dict(stop_reason='ending_card_visible',observed_memory='tide',inputs={'w':42})
        w=dict(success=True,events=['pilot_met','seal_received','keeper_met','seal_matched','beacon_lit'],
               signal='tide',inputs={'w':42})
        self.assertTrue(verified(r,w))
        for field,bad in [('success',False),('events',[]),('signal','ember'),('inputs',{'w':41})]:
            with self.subTest(field=field):self.assertFalse(verified(r,{**w,field:bad}))
        self.assertFalse(verified({**r,'stop_reason':'deadline'},w))
        self.assertFalse(verified({**r,'observed_memory':None},w))

    def test_wall_collision_and_interaction_are_engine_decisions(self):
        t=Town(7);start=t.pos;t.yaw=0;t.key('w')
        self.assertEqual(t.pos,start);self.assertEqual(t.collisions,1)
        t.key('f');self.assertEqual(t.phase,'world');self.assertEqual(t.events,[])
