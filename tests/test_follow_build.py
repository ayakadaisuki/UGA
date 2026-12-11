import unittest,json,tempfile,shutil
from pathlib import Path
from PIL import Image
from uga import follow_build as b
from uga.follow_tools import CurrentFrame
from uga.follow_witness import ROOT
BASE=ROOT/'artifacts/follow-validation-20261210'
PERMIT=BASE/'copy-one-still-permit.json'

class BuildGateTests(unittest.TestCase):
    def dispatch(self,path):
        with Image.open(BASE/path) as f:im=f.convert('RGB')
        with tempfile.TemporaryDirectory() as out:
            d,kw=b.make_builder(None,PERMIT,out,clock=lambda:10.)
            r=d.dispatch({'frame_id':'p','action':{'kind':'construction','mode':'confirm'}},CurrentFrame('p',im,9.),execute=False,**kw)
            self.assertFalse(r.input_sent);return r.state
    def test_stable_claim_is_not_rearmed_by_a_changed_review(self):
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as tmp:
            def claim(i):return b.claim_build_once(tmp,block='same-stage',permit_sha=f'different-{i}',frame_id=f'f{i}',episode='fake')
            with ThreadPoolExecutor(2) as pool:results=list(pool.map(claim,range(2)))
            self.assertEqual(sum(results),1);self.assertFalse(claim(3));self.assertEqual(len(list(Path(tmp).glob('*.json'))),1)
    def test_old_or_partial_ledger_blocks_replay(self):
        for saved in ('{"block":"same-stage"}','{'):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/'old-permit-digest.json').write_text(saved,encoding='utf8');self.assertFalse(b.claim_build_once(tmp,block='same-stage',permit_sha='changed',frame_id='f1',episode='fake'))
    def test_six_compatible_current_patches_can_only_propose(self):
        self.assertEqual(self.dispatch('placement-still/still-qa4v32l4/4.jpg'),'proposed')
    def test_red_preview_rejected_even_with_correct_type_and_remaining_room(self):
        self.assertEqual(self.dispatch('surveys/scan-4hbhnv5w/02.jpg'),'evidence_missing')
    def test_blue_with_wrong_depth_and_bare_world_both_rejected(self):
        for p in ('surveys/scan-l6v9liy4/05.jpg','placements/river-copy-one-build-blhn8371/after.jpg'):
            with self.subTest(p=p):self.assertEqual(self.dispatch(p),'evidence_missing')
    def test_missing_receiver_or_zero_capacity_rejected(self):
        data=json.loads(PERMIT.read_text(encoding='utf8'))
        for mutation in ('count','receiver'):
            bad=json.loads(json.dumps(data));
            if mutation=='count':bad['remaining']=0
            else:del bad['patches'][mutation]
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'permit.json';p.write_text(json.dumps(bad),encoding='utf8')
                with self.assertRaises(ValueError):b.load_permit(p)
