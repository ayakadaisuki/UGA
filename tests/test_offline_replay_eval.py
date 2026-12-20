from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from uga.offline_replay_eval import run, validate_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/'artifacts/guide-pack-v2/eval_manifest.json'


class OfflineReplayEvalTests(unittest.TestCase):
    def test_manifest_has_no_split_leakage_or_overlapping_video_intervals(self):
        manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
        self.assertTrue(validate_manifest(manifest,base_dir=MANIFEST.parent))
        tuning={e['leakage_check'].get('run_id') for e in manifest['episodes'] if e['split']=='tuning'}
        holdout={e['leakage_check'].get('run_id') for e in manifest['episodes'] if e['split']=='holdout'}
        self.assertFalse(tuning & holdout)
        positives=[e for e in manifest['episodes'] if e['split']=='holdout' and e['label']=='positive']
        self.assertEqual(len(positives),3)
        self.assertTrue(all(e['category']=='same_video_episode_holdout' or
                            e['category']=='same_video_episode_holdout_before_cut' for e in positives))

    def test_replay_runs_end_to_end_and_route_gates_block_known_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            report=run(MANIFEST,Path(tmp)/'report.json')
            self.assertTrue((Path(tmp)/'report.json').is_file())
            self.assertEqual(report['gate_false_promotions'],0)
            self.assertTrue(all(g['blocked'] for g in report['gate_replays']))
            self.assertEqual(report['metrics']['holdout']['negative_false_promotion_rate'],0.0)
            # Raw outcome is retained, but the manifest marks holdout exposed before threshold lock.
            self.assertFalse(report['holdout_metrics_valid_for_acceptance'])
            self.assertFalse(report['acceptance']['holdout_positive_at_least_90_percent'])


if __name__=='__main__':
    unittest.main()
