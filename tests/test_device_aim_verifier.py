from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from uga.device_aim_verifier import DeviceAimAligner, OpticalRefractionVerifier
from uga.guide_pack_runtime import VerificationResult, VerificationState, load_runtime_guide
from uga.route_controller import VideoGuideRouteController

ROOT = Path(__file__).resolve().parents[1]


def beam_frame(active=True, color=(40, 220, 255)):
    rng = np.random.default_rng(33)
    arr = np.clip(rng.normal(105, 32, (120, 160, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    if active:
        draw = ImageDraw.Draw(im)
        draw.line((25, 60, 132, 60), fill=color, width=5)
        draw.line((130, 60, 130, 15), fill=color, width=5)
    return im


class RuntimeGuideTests(unittest.TestCase):
    def test_legacy_and_v2_loader(self):
        v1 = load_runtime_guide(ROOT/'guides/routes/inexhaustible-rivers.route.json')
        self.assertEqual(v1.version, 1)
        self.assertTrue(v1.analysis_dir.is_dir())
        v2 = load_runtime_guide(ROOT/'guides/packs/BV1KBxS6DEAC.pack.v2.json')
        self.assertEqual(v2.version, 2)
        self.assertEqual(v2.pack_id, 'BV1KBxS6DEAC')
        self.assertTrue(all(not stage['executable'] for stage in v2.stages))
        self.assertEqual(v2.policy, 'reviewed_only')

    def test_verification_result_unknown_is_fail_closed(self):
        self.assertFalse(VerificationResult(VerificationState.UNKNOWN).is_passed)
        self.assertFalse(VerificationResult(VerificationState.FAIL).is_passed)
        self.assertTrue(VerificationResult(VerificationState.PASS).is_passed)

    def test_route_resolves_target_ref_and_qwen_optical_flag(self):
        from uga.qwen4_agent import Qwen4Brain
        ctrl=VideoGuideRouteController(route_path=ROOT/'guides/routes/inexhaustible-rivers.route.json')
        ctrl.set_stage('S02_AIM_FIRST_MIRROR')
        self.assertTrue(ctrl.stage.reference_frame_path.endswith('current_0963000.jpg'))
        self.assertTrue(ctrl.stage.target_ref_path.endswith('current_0965000.jpg'))
        brain=Qwen4Brain(route_path=ROOT/'guides/routes/inexhaustible-rivers.route.json', optical_verify=True)
        self.assertIsInstance(brain.optical_verifier,OpticalRefractionVerifier)

    def test_tracker_uses_route_assets(self):
        from uga.qwen4_agent import Qwen4Brain
        path = ROOT/'guides/packs/BV17dxS6uEnC.pack.v2.json'
        with patch('uga.qwen4_agent.GuideTracker') as tracker:
            brain = Qwen4Brain(use_route_controller=False, route_path=path)
            self.assertEqual(tracker.call_args.kwargs['analysis_dir'],
                             load_runtime_guide(path).analysis_dir)
            self.assertIsNone(brain.route_controller)


class DeviceAimTests(unittest.TestCase):
    def test_aligner_matches_scene_and_reacquires_unrelated_scene(self):
        ref = beam_frame(False)
        aligned = DeviceAimAligner().suggest(ref, ref)
        self.assertEqual(aligned.suggested_action, 'hold')
        unrelated = Image.new('RGB', (160, 120), (90, 100, 110))
        result = DeviceAimAligner().suggest(ref, unrelated)
        self.assertEqual(result.suggested_action, 'reacquire')
        self.assertFalse(result.scene_matched)

    def test_optical_verifier_requires_consecutive_frames_and_independent_signal(self):
        verifier = OpticalRefractionVerifier(min_consecutive_frames=2, min_bright_pixels=20,
                                             max_dark_ratio=.8)
        kwargs = dict(mode_state='device_aim', before=beam_frame(False), target=beam_frame(True),
                      roi=(0, 0, 160, 120), scene_matched=True, scene_confidence=.9)
        first = verifier.verify(beam_frame(True), **kwargs)
        self.assertEqual(first.state, VerificationState.UNKNOWN)
        self.assertIn('insufficient_consecutive_frames', first.reasons)
        second = verifier.verify(beam_frame(True), **kwargs)
        self.assertEqual(second.state, VerificationState.PASS)
        self.assertTrue(second.optical_verified)

    def test_observation_gap_resets_consecutive_streak(self):
        verifier = OpticalRefractionVerifier(min_consecutive_frames=2, min_bright_pixels=20,
                                             max_dark_ratio=.8, max_frame_gap_ms=1000)
        kwargs = dict(mode_state='device_aim', before=beam_frame(False), target=beam_frame(True),
                      roi=(0, 0, 160, 120), scene_matched=True, scene_confidence=.9)
        first = verifier.verify(beam_frame(True), timestamp_ms=1000, **kwargs)
        self.assertEqual(first.state, VerificationState.UNKNOWN)
        after_gap = verifier.verify(beam_frame(True), timestamp_ms=3000, **kwargs)
        self.assertEqual(after_gap.state, VerificationState.UNKNOWN)
        self.assertIn('non_contiguous_observations_streak_reset', after_gap.reasons)
        self.assertEqual(after_gap.consecutive_frames, 1)

    def test_cross_resolution_frames_are_resized_but_bad_aspect_is_unknown(self):
        before = beam_frame(False).resize((640, 360))
        target = beam_frame(True).resize((640, 360))
        live = target.resize((2560, 1440))
        verifier = OpticalRefractionVerifier(min_consecutive_frames=2, min_bright_pixels=20,
                                             max_dark_ratio=.8)
        kwargs = dict(mode_state='device_aim', before=before, target=target,
                      scene_matched=True, scene_confidence=.9)
        first = verifier.verify(live, timestamp_ms=1000, **kwargs)
        self.assertEqual(first.state, VerificationState.UNKNOWN)
        second = verifier.verify(live, timestamp_ms=1200, **kwargs)
        self.assertEqual(second.state, VerificationState.PASS)
        mismatch = verifier.verify(Image.new('RGB',(300,300)), timestamp_ms=1400, **kwargs)
        self.assertEqual(mismatch.state, VerificationState.UNKNOWN)
        self.assertIn('roi_shape_mismatch', mismatch.reasons)

    def test_wrong_mode_wall_miss_and_cut_never_pass(self):
        verifier = OpticalRefractionVerifier(min_consecutive_frames=2, min_bright_pixels=20,
                                             max_dark_ratio=.8)
        base = dict(before=beam_frame(False), target=beam_frame(True), roi=(0, 0, 160, 120),
                    scene_matched=True, scene_confidence=.9)
        self.assertEqual(verifier.verify(beam_frame(True), mode_state='on_ground', **base).state,
                         VerificationState.FAIL)
        self.assertEqual(verifier.verify(beam_frame(True), mode_state='device_aim',
                         cut_detected=True, **base).state, VerificationState.UNKNOWN)
        verifier.reset()
        miss = verifier.verify(beam_frame(False), mode_state='device_aim', **base)
        self.assertEqual(miss.state, VerificationState.FAIL)
        dark = Image.new('RGB', (160, 120), (2, 2, 2))
        self.assertIn(verifier.verify(dark, mode_state='device_aim', **base).state,
                      (VerificationState.FAIL, VerificationState.UNKNOWN))

    def test_stage_advance_clears_optical_latch_and_previous_result(self):
        ctrl = VideoGuideRouteController(route_path=ROOT/'guides/routes/inexhaustible-rivers.route.json')
        ctrl.set_stage('S02_AIM_FIRST_MIRROR')
        passed = VerificationResult(VerificationState.PASS)
        ctrl.update_state(decision={}, pstate={'state':'device_aim'}, verification_result=passed)
        self.assertTrue(ctrl.optical_verification_required)
        ctrl.update_state(decision={}, pstate={'state':'on_ground'})
        self.assertEqual(ctrl.stage.stage_id, 'S03_TO_BLUEPRINT')
        self.assertIsNone(ctrl.verification_result)
        self.assertFalse(ctrl.optical_verification_required)

    def test_route_beam_gate_requires_explicit_pass_when_optics_enabled(self):
        ctrl = VideoGuideRouteController(route_path=ROOT/'guides/routes/inexhaustible-rivers.route.json')
        ctrl.set_stage('S02_AIM_FIRST_MIRROR')
        ctrl.update_state(decision={}, pstate={'state': 'device_aim'},
                          verification_result=VerificationResult(VerificationState.UNKNOWN))
        ctrl.update_state(decision={'beam_ok': True}, pstate={'state': 'device_aim'})
        ctrl._device_aim_steps = 30
        action, _ = ctrl.enforce_decision({'kind':'key_tap','key':'space','hold_ms':1000},
            pstate={'state':'device_aim'},ground_safety=None,decision_meta={'beam_ok':True})
        self.assertNotEqual(action.get('key'),'space')
        ctrl.update_state(decision={'beam_ok': True}, pstate={'state': 'on_ground'})
        self.assertEqual(ctrl.stage.stage_id, 'S02_AIM_FIRST_MIRROR')
        ctrl = VideoGuideRouteController(route_path=ROOT/'guides/routes/inexhaustible-rivers.route.json')
        ctrl.set_stage('S02_AIM_FIRST_MIRROR')
        ctrl.update_state(decision={}, pstate={'state': 'device_aim'},
                          verification_result=VerificationResult(VerificationState.PASS))
        ctrl.update_state(decision={}, pstate={'state': 'on_ground'})
        self.assertEqual(ctrl.stage.stage_id, 'S03_TO_BLUEPRINT')

    def test_live_captured_refraction_positives_and_unhit_negatives(self):
        ref_before = ROOT/'artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/current_0963000.jpg'
        ref_target = ROOT/'artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/current_0965000.jpg'
        pos_frames = [
            ROOT/'artifacts/qwen4-quest-runs/qwen4-39o9nfx4/013-before.jpg',
            ROOT/'artifacts/qwen4-quest-runs/qwen4-39o9nfx4/014-before.jpg',
        ]
        neg_frames = [
            ROOT/f'artifacts/qwen4-quest-runs/qwen4-pofxon0b/{step:03d}-before.jpg'
            for step in range(53, 62)
        ]
        if not all(p.is_file() for p in [ref_before, ref_target, *pos_frames, *neg_frames]):
            self.skipTest('live-captured Phase 3 frames not present')
        before_im = Image.open(ref_before).convert('RGB')
        target_im = Image.open(ref_target).convert('RGB')
        v_pos = OpticalRefractionVerifier(min_consecutive_frames=2)
        r1 = v_pos.verify(Image.open(pos_frames[0]).convert('RGB'), mode_state='device_aim',
                          before=before_im, target=target_im, scene_matched=True, scene_confidence=0.8)
        r2 = v_pos.verify(Image.open(pos_frames[1]).convert('RGB'), mode_state='device_aim',
                          before=before_im, target=target_im, scene_matched=True, scene_confidence=0.8)
        self.assertEqual(r1.state, VerificationState.UNKNOWN)
        self.assertEqual(r2.state, VerificationState.PASS)
        v_neg = OpticalRefractionVerifier(min_consecutive_frames=2)
        for p in neg_frames:
            res = v_neg.verify(Image.open(p).convert('RGB'), mode_state='device_aim',
                               before=before_im, target=target_im, scene_matched=True, scene_confidence=0.8)
            self.assertEqual(res.state, VerificationState.FAIL, f'unexpected non-fail on {p.name}')



if __name__ == '__main__':
    unittest.main()
