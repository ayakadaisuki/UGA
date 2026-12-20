from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from uga.guide_pack_v2 import GuidePackValidationError, validate_guide_pack
from uga.video_guide_compiler import (UNKNOWN, detect_edits, layout_regions,
    reference_candidates, smooth_avatar)


def write_frame(root: Path, name: str, ms: int, color: tuple[int, int, int]):
    path = root / name
    Image.new('RGB', (32, 32), color).save(path)
    return {'path': name, 'time_ms': ms, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'source': 'video_pts'}


def fixture(root: Path):
    before = write_frame(root, 'before.jpg', 100, (10, 10, 10))
    target = write_frame(root, 'target.jpg', 200, (80, 80, 80))
    after = write_frame(root, 'after.jpg', 300, (150, 150, 150))
    unknown_ref = 'unknown'
    kinds = ['main_view', 'native_minimap', 'zoomed_minimap', 'subtitle', 'chapter_bar']
    regions = [{'type': kind, 'box_px': [0, 0, 20, 20] if kind in ('main_view', 'subtitle', 'chapter_bar') else unknown_ref,
                'status': 'candidate' if kind in ('main_view', 'subtitle', 'chapter_bar') else 'unknown',
                'role': f'{kind} candidate'} for kind in kinds]
    refs = {'before': before, 'target': target, 'after': after, 'continuity': 'no_cut_detected',
            'basis': 'operator_supplied_candidate', 'before_observation': 'before state',
            'target_observation': 'target state', 'after_observation': 'after state'}
    execution = {'primitive': 'device_aim', 'preconditions': ['target in view'], 'recovery_anchor': 'anchor',
                 'recovery_level': 'same platform', 'enter_mode': 'F use', 'exit_mode': 'Space',
                 'target': 'crystal', 'max_step_ms': 100, 'timeout_ms': 500,
                 'on_failure': 'stop'}
    acceptance = {'status': 'unknown', 'fail_closed': True, 'pass_rule': 'observable target state persists',
                  'fail_rule': 'contradictory state', 'unknown_rule': 'no advance', 'roi': 'main_view',
                  'references': refs, 'min_consecutive_frames': 2, 'min_duration_ms': 100,
                  'failure_reason': 'none'}
    node = {'id': 'n1', 'chapter_id': 'c1', 'support': 'supported', 'support_reason': 'reviewed',
            'time': {'start_ms': 0, 'end_ms': 400}, 'evidence_frames': [before, target, after],
            'auto_extracted': {'regions_at': before, 'regions': regions,
                'navigation': {'heading_samples': [], 'startup_avatar_heading': 'unknown',
                               'safe_start_heading': 'unknown', 'trajectory': 'unknown'},
                'speech': 'unknown', 'subtitle': 'unknown', 'interact_keywords': ['使用'],
                'interact_ocr': 'unknown', 'instruction': 'unknown'},
            'human_review': {'status': 'confirmed', 'reviewer': 'tester', 'reviewed_at': '2026-12-12',
                             'note': 'shape fixture only'}, 'execution': execution, 'acceptance': acceptance}
    return {'schema_version': 2,
            'video': {'id': 'fixture', 'source_file': 'fixture.mp4', 'sha256': 'a'*64,
                      'time': {'start_ms': 0, 'end_ms': 400}, 'width': 32, 'height': 32,
                      'fps': 30, 'scan_interval_ms': 1000, 'source_link': 'unknown'},
            'cuts': [], 'focus': {'time': {'start_ms': 0, 'end_ms': 400}, 'sampling_ms': 100,
                                  'frames': [before, target, after], 'continuity': 'no_cut_detected'},
            'chapters': [{'id': 'c1', 'time': {'start_ms': 0, 'end_ms': 400}, 'title': 'chapter',
                          'previous': [], 'next': [], 'author_bar': {'raw_text': 'unknown', 'state': 'unknown',
                          'source': 'unknown', 'is_completion_evidence': False, 'frame': 'unknown'}}],
            'nodes': [node]}


class GuidePackValidationTests(unittest.TestCase):
    def test_valid_pack_and_missing_required_field(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = fixture(root)
            validate_guide_pack(pack, base_dir=root)
            invalid = copy.deepcopy(pack)
            del invalid['nodes'][0]['acceptance']['unknown_rule']
            with self.assertRaisesRegex(GuidePackValidationError, 'missing required'):
                validate_guide_pack(invalid, base_dir=root)

    def test_implicit_unknown_and_bad_timestamp_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = fixture(root)
            del pack['nodes'][0]['auto_extracted']['subtitle']
            with self.assertRaises(GuidePackValidationError):
                validate_guide_pack(pack, base_dir=root)
            pack = fixture(root)
            pack['nodes'][0]['time']['start_ms'] = -1
            with self.assertRaises(GuidePackValidationError):
                validate_guide_pack(pack, base_dir=root)

    def test_missing_and_tampered_files_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = fixture(root)
            (root / 'target.jpg').unlink()
            with self.assertRaisesRegex(GuidePackValidationError, 'missing frame'):
                validate_guide_pack(pack, base_dir=root)
            pack = fixture(root)
            (root / 'target.jpg').write_bytes(b'wrong')
            with self.assertRaisesRegex(GuidePackValidationError, 'digest mismatch'):
                validate_guide_pack(pack, base_dir=root)

    def test_unsupported_node_cannot_have_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = fixture(root)
            node = pack['nodes'][0]
            node['support'] = 'unsupported'
            node['execution'] = {'primitive': 'navigate'}
            with self.assertRaises(GuidePackValidationError):
                validate_guide_pack(pack, base_dir=root)

    def test_pass_requires_reviewed_continuous_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = fixture(root)
            pack['nodes'][0]['acceptance']['status'] = 'pass'
            pack['nodes'][0]['human_review']['status'] = 'unknown'
            with self.assertRaises(GuidePackValidationError):
                validate_guide_pack(pack, base_dir=root)

    def test_emitted_real_packs_validate_when_available(self):
        root = Path(__file__).resolve().parents[1]
        for video_id in ('BV1KBxS6DEAC', 'BV17dxS6uEnC'):
            path = root / 'guides' / 'packs' / f'{video_id}.pack.v2.json'
            if path.is_file():
                validate_guide_pack(json.loads(path.read_text(encoding='utf-8')), base_dir=path.parent)


class CompilerCoreTests(unittest.TestCase):
    def test_cut_candidate(self):
        a = np.zeros((16, 16), np.float32)
        b = np.ones((16, 16), np.float32)
        ha = np.zeros((2, 2), np.float32); ha[0] = 1
        hb = np.zeros((2, 2), np.float32); hb[1] = 1
        events = list(detect_edits([(0, (a, ha, 0.1, 0.0), 1000),
                                    (1000, (b, hb, .9, 0.0), 1000)]))
        self.assertEqual(events[0][2], 'hard_cut_candidate')

    def test_layout_is_complete_and_full_frame_is_unmodified(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        regions = layout_regions(image)
        self.assertEqual({r['type'] for r in regions},
                         {'main_view', 'native_minimap', 'zoomed_minimap', 'subtitle', 'chapter_bar'})
        self.assertEqual(image.shape, (1080, 1920, 3))

    def test_smooth_heading_uses_multiple_samples_and_abstains_on_wrap_noise(self):
        samples = [{'deg': d, 'confidence': .9, 'frame': {'time_ms': i*200}}
                   for i, d in enumerate((358, 0, 2))]
        result = smooth_avatar(samples)
        self.assertLess(min(result['deg'], 360-result['deg']), 2)
        samples[1]['deg'] = 160
        self.assertEqual(smooth_avatar(samples), UNKNOWN)

    def test_reference_candidates_allow_sampling_and_frame_tolerance(self):
        frames = [{'time_ms': t, 'path': str(t)} for t in (176017, 180017, 187517)]
        focus = {'time': {'start_ms': 176000, 'end_ms': 188000}, 'sampling_ms': 500, 'frames': frames}
        refs = reference_candidates(frames, [], focus, (176000, 180000, 187817), fps=30)
        self.assertEqual(refs['continuity'], 'no_cut_detected')
        self.assertEqual([refs[k]['time_ms'] for k in ('before', 'target', 'after')],
                         [176017, 180017, 187517])

    def test_reference_candidates_reject_cut_and_require_dense_evidence(self):
        frames = [{'time_ms': t, 'path': str(t)} for t in (100, 200, 300)]
        pack_focus = {'time': {'start_ms': 100, 'end_ms': 300}, 'frames': frames}
        candidates = reference_candidates(frames, [], pack_focus)
        self.assertEqual(candidates['continuity'], 'no_cut_detected')
        cut = [{'type': 'hard_cut_candidate', 'time': {'start_ms': 199, 'end_ms': 201}}]
        self.assertEqual(reference_candidates(frames, cut, pack_focus)['before'], UNKNOWN)
        self.assertEqual(reference_candidates(frames, [], UNKNOWN)['continuity'], UNKNOWN)


if __name__ == '__main__':
    unittest.main()
