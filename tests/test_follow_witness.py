"""Independent tests: old positive pixels, wrong wording/object, device/beam, completion."""
import unittest
from PIL import Image,ImageEnhance
from uga import follow_witness as w
from uga.observation import crop_zoom

E='artifacts/director-20261207/video-collector-01/plan/external-result-evidence/'
V='artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/'

def img(path):
    with Image.open(w.ROOT/path) as im:return im.convert('RGB')

class WitnessTests(unittest.TestCase):
    def test_prompt_rejects_missing_or_wrong_same_row(self):
        im=img(E+'before.png'); self.assertTrue(w.prompt(im)['ok']); self.assertTrue(w.prompt(im.resize((1540,876)))['ok'])
        self.assertFalse(w.prompt(im,'调查')['ok']); bad=im.copy(); bad.paste((20,20,20),(812,346,862,377)); self.assertFalse(w.prompt(bad)['ok'])
        bad.paste(im.crop((812,346,862,377)),(812,395)); self.assertFalse(w.prompt(bad)['ok']); self.assertFalse(w.prompt(img(E+'after.png'))['ok'])
    def test_native_keycap_does_not_require_a_private_guide_variant(self):
        b='artifacts/follow-validation-20261210/';p=w.prompt(img(b+'far-relay-run/follow-9xew6oud/003-current.jpg'));self.assertTrue(p['ok']);self.assertGreaterEqual(p['key'],.90);self.assertGreaterEqual(p['label'],.82)
        self.assertFalse(w.prompt(img(b+'setup/pose-bmr7x4br/after.jpg'))['ok']);self.assertFalse(w.prompt(img(b+'far-relay-run/follow-9xew6oud/031-current.jpg'))['ok'])
    def test_window_receiver_requires_specific_live_dialogue_and_socket(self):
        from uga.follow_guide import load_follow_guide
        b='artifacts/follow-validation-20261210/';refs=load_follow_guide(w.ROOT/(b+'far-relay-fixture-v3/relay.json')).block('copy-one-window').references
        self.assertFalse(w.relay_response(img(b+'surveys/scan-v9a3_8jv/06.jpg'),refs)['ok'])
        self.assertTrue(w.relay_response(img(b+'surveys/scan-nh0ekw72/burst-1.jpg'),refs)['ok'])
    def test_two_device_glyphs_work_on_variable_stone_background(self):
        b='artifacts/follow-validation-20261210/'
        for p in ('far-relay-run/follow-9xew6oud/031-current.jpg','surveys/scan-s1ii1ahg/07.jpg'):
            self.assertTrue(w.device(img(b+p))['ok'])
        self.assertFalse(w.device(img(b+'far-relay-run/follow-c62fjgi9/005-current.jpg'))['ok'])
    def test_ray_proposal_is_not_a_pet_or_city_prompt(self):
        m=w.ray_socket(img('artifacts/follow-validation-20261210/servo/follow-00zye2dt/012-preflight.jpg'));self.assertTrue(m.contains((.56,.44)));self.assertFalse(m.contains((.402,.34)));self.assertTrue(all(type(n) is float for n in m.box));self.assertFalse(w.ray_socket(img(V+'city_0355000.jpg')).score)
    def test_reflector_is_not_the_pet(self):
        ref={'image':E+'before.png','role':'object','roi_norm':[.21,.32,.368,.721]}; im=img(E+'before.png'); m=w.landmark(im,[ref]); self.assertGreater(m.score,.93); self.assertTrue(m.contains((.28,.5))); self.assertFalse(m.contains((.42,.35)))
    def test_device_and_reflection_are_separate(self):
        pre=img(E+'before.png'); aim=img(E+'after.png'); hit=img('artifacts/director-20261207/video-beam-main-03/native-direct/after.png')
        self.assertFalse(w.device(pre)['ok']); self.assertTrue(w.device(aim)['ok']); self.assertFalse(w.reflected_beam(aim)['ok']); self.assertTrue(w.reflected_beam(hit)['ok']); self.assertFalse(w.reflected_beam(hit,(.2,.3))['ok'])
    def test_green_quest_requires_name_and_same_green_phrase(self):
        ref={'role':'quest-title','image':V+'finale_1198000.jpg','text':'不可使一切江河干涸','roi_norm':[82/1920,248/1080,300/1920,278/1080]};im=img(ref['image']);title=ref['text']
        self.assertTrue(w.completion(im,title,[ref])['ok']); self.assertFalse(w.completion(im,'other',[ref])['ok']); self.assertFalse(w.completion(ImageEnhance.Color(im).enhance(0),title,[ref])['ok']); self.assertFalse(w.completion(img(V+'finale_1195000.jpg'),title,[ref])['ok']); im.paste((20,20,20),(70,242,307,282));self.assertFalse(w.completion(im,title,[ref])['ok'])
    def test_ground_requires_contact_destination_and_bright_controls(self):
        p='artifacts/follow-validation-20261210/setup/pose-bmr7x4br/after.jpg';im=img(p)
        refs=[{'image':p,'role':role,'roi_norm':box} for role,box in [('arrival',(.308,.502,.435,.637)),('landing-contact',(.463,.758,.503,.845)),('ground-control',(.918,.845,.978,.952))]]
        self.assertTrue(w.grounded_arrival(im,refs)['ok']);self.assertFalse(w.grounded_arrival(im,refs[:1])['ok']);dim=im.copy();box=w.rect(im,refs[-1]['roi_norm']);dim.paste(ImageEnhance.Brightness(im.crop(box)).enhance(.4),box);self.assertFalse(w.grounded_arrival(dim,refs)['ok']);self.assertFalse(w.grounded_arrival(img(V+'current_1013000.jpg'),refs)['ok'])
    def test_zoom_keeps_source_and_optional_no_ink(self):
        im=Image.new('RGB',(640,360),(117,118,119)); raw=im.tobytes(); zoom,meta=crop_zoom(im,[.3,.6],scale=3,enhance=False,annotate=False);self.assertEqual(zoom.getextrema(),im.getextrema());self.assertEqual(im.tobytes(),raw);self.assertLess(meta['crop_box_norm'][0],.3)
    def test_idle_is_not_camera_turn(self):
        base='artifacts/follow-validation-20261210/'; a=img(base+'surveys/scan-z1ywx1t_/03.jpg')
        self.assertTrue(w.framing_witness(a,img(base+'build-inspection/toggle-aai1c96q/before.jpg'))['ok'])
        self.assertFalse(w.framing_witness(a,img(base+'surveys/scan-z1ywx1t_/02.jpg'))['ok'])
    def test_stuck_motion_differs_from_an_open_gallery(self):
        p='artifacts/follow-validation-20261210/upper-run/follow-418quqyo/'
        self.assertLess(w.travel_delta(img(p+'052-current.jpg'),img(p+'054-after.jpg'))['minimap_mad'],.65)
        self.assertGreater(w.travel_delta(img(p+'001-current.jpg'),img(p+'003-after.jpg'))['minimap_mad'],10)
    def test_invalid_asset_not_loaded(self):
        for p in ('../outside.jpg','https://invalid.example/x.jpg','uga/follow_witness.py'):
            with self.assertRaises(ValueError): w.reference({'image':p})
