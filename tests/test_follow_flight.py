import json,unittest
from pathlib import Path
from PIL import Image
from uga.follow_flight import flight_hud,jump_transition,beacon
ROOT=Path(__file__).resolve().parents[1];B=ROOT/'artifacts/follow-validation-20261210';V=ROOT/'artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis';R=json.loads((B/'flight-reference/hud.json').read_text())
def pic(p):
 with Image.open(p) as im:return im.convert('RGB')
class FlightTests(unittest.TestCase):
 def test_gliding_is_not_climbing(self):
  self.assertTrue(flight_hud(pic(V/'current_1017000.jpg'),R)['gliding']);h=flight_hud(pic(B/'recoveries/climb-h6j9c9c7/before.jpg'),R);self.assertTrue(h['climbing']);self.assertFalse(h['gliding']);self.assertFalse(flight_hud(pic(B/'flight-start/ledge-l_s3hmkx/current.jpg'),R)['gliding'])
 def test_stamina_arc_is_not_inferred_from_an_empty_standstill_hud(self):
  self.assertTrue(flight_hud(pic(V/'current_1013000.jpg'),R)['stamina_visible']);self.assertFalse(flight_hud(pic(B/'setup/pose-bmr7x4br/after.jpg'),R)['stamina_visible'])
 def test_airborne_requires_transition(self):
  g=pic(B/'setup/pose-7ts7dhh7/after.jpg');a=pic(B/'setup/pose-fex374cu/after.jpg');self.assertTrue(jump_transition(g,a,R)['airborne']);self.assertFalse(jump_transition(g,g,R)['airborne'])
 def test_beacon_is_not_a_landing(self):
  ref={'image':str(V/'current_1013000.jpg'),'roi_norm':[994/1920,348/1080,1024/1920,378/1080]};p=beacon(pic(V/'current_1017000.jpg'),ref);self.assertTrue(p['found']);self.assertLess(abs(p['marker'][0]-.43),.02);self.assertFalse(p['physical_landing_proved']);far=beacon(pic(V/'current_1013000.jpg'),ref);self.assertTrue(far['found']);self.assertLess(abs(far['terminal'][1]-.398),.02)
