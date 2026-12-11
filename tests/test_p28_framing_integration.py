from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
from PIL import Image
from uga.p28_run import run
from uga.minimap import Fix

class HintIsolationTests(TestCase):
    def test_even_a_malicious_hint_cannot_declare_arrival_or_move(self):
        tracker=Mock();tracker.anchor.return_value={'ok':True};tracker.fix.return_value=Fix(1,(0,0),90,95,.2,1,(90,90));tracker.distance.return_value=1.
        driver=Mock();driver.held=();driver.journal=[];driver.stop_requested.return_value=False;driver.is_target_active.return_value=True
        follower=Mock();follower.needs_heading=False;follower.step.return_value={'kind':'stop','inspect':True}
        setup=SimpleNamespace(tracker=tracker,driver=driver,capture=lambda:Image.new('RGB',(80,45)),start_px=8,stop_px=3,seconds=8,profile='framing')
        with TemporaryDirectory() as tmp:
            r=run(setup,1,Path(tmp),follower_factory=lambda _:follower,lamp=lambda _: {'visible':False},framing=lambda _:{'dx':100,'dy':80,'visible':True,'keys':['F']},sleep=lambda _:None)
        self.assertFalse(r['arrived']);self.assertEqual(r['stop'],'lamp_unverified');driver.press.assert_not_called()
        self.assertEqual(sum(c.args==(100,80) for c in driver.apply_look.call_args_list),6)
