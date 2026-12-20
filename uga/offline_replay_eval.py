"""Offline replay of episode-isolated optical and route-gate evidence.

Consumes only manifest-listed frames. It never opens game windows or services.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

from .device_aim_verifier import DeviceAimAligner, OpticalRefractionVerifier
from .guide_pack_runtime import VerificationState
from .route_controller import VideoGuideRouteController

ROOT = Path(__file__).resolve().parents[1]


def _image(path: Path):
    with Image.open(path) as image:
        return image.convert('RGB')


def validate_manifest(manifest: dict[str, Any], *, base_dir: Path):
    episodes = manifest.get('episodes')
    if not isinstance(episodes, list) or not episodes:
        raise ValueError('manifest episodes must be a non-empty list')
    ids, split_runs, video_ranges = set(), {'tuning': set(), 'holdout': set()}, {'tuning': [], 'holdout': []}
    for e in episodes:
        required = {'episode_id','split','label','category','source_video_or_run','before_ref','target_ref',
                    'sequence','time_range_ms','leakage_check','mode_state'}
        missing = required - e.keys()
        if missing:
            raise ValueError(f'{e.get("episode_id", "episode")}: missing {sorted(missing)}')
        eid = e['episode_id']
        if eid in ids:
            raise ValueError(f'duplicate episode_id: {eid}')
        ids.add(eid)
        if e['split'] not in split_runs or e['label'] not in {'positive','negative'}:
            raise ValueError(f'{eid}: invalid split or label')
        source, interval = e['source_video_or_run'], e['time_range_ms']
        lo, hi = interval
        if not (type(lo) is int and type(hi) is int and 0 <= lo <= hi):
            raise ValueError(f'{eid}: invalid interval')
        if e['leakage_check'].get('run_id') in split_runs[e['split']]:
            raise ValueError(f'{eid}: duplicate run within split; consolidate into one run episode')
        run_id = e['leakage_check'].get('run_id')
        if run_id:
            split_runs[e['split']].add(run_id)
        if source == 'BV1KBxS6DEAC':
            video_ranges[e['split']].append((eid, lo, hi))
            if e['split'] == 'holdout' and e['leakage_check'].get('holdout_kind') != 'same_video_episode_holdout':
                raise ValueError(f'{eid}: same-video footage holdout must be explicitly marked')
        elif e['leakage_check'].get('run_id'):
            for split, runs in split_runs.items():
                if split != e['split'] and run_id in runs:
                    raise ValueError(f'{eid}: shared source run across splits: {run_id}')
        refs = [e['before_ref'], e['target_ref'], *e['sequence']]
        timestamps = []
        for ref in refs:
            path = (base_dir/ref['path']).resolve()
            if not path.is_file():
                raise ValueError(f'{eid}: missing frame {path}')
            if type(ref.get('time_ms')) is not int:
                raise ValueError(f'{eid}: frame needs integer timestamp')
            timestamps.append(ref['time_ms'])
        seq_times = [r['time_ms'] for r in e['sequence']]
        if seq_times != sorted(set(seq_times)):
            raise ValueError(f'{eid}: sequence timestamps must be strictly increasing')
        if any(t < lo or t > hi for t in seq_times):
            raise ValueError(f'{eid}: sequence timestamp falls outside episode')
    tuning = sorted(video_ranges['tuning'], key=lambda r:r[1])
    holdout = sorted(video_ranges['holdout'], key=lambda r:r[1])
    for a, b in zip(tuning, tuning[1:]):
        if a[2] > b[1]:
            raise ValueError(f'tuning video episodes overlap: {a[0]}, {b[0]}')
    for a, b in zip(holdout, holdout[1:]):
        if a[2] > b[1]:
            raise ValueError(f'holdout video episodes overlap: {a[0]}, {b[0]}')
    for a in tuning:
        for b in holdout:
            if a[1] < b[2] and b[1] < a[2]:
                raise ValueError(f'cross-split video overlap: {a[0]}, {b[0]}')
    return True


def _replay_episode(e, base_dir, config):
    before, target = _image((base_dir/e['before_ref']['path']).resolve()), _image((base_dir/e['target_ref']['path']).resolve())
    verifier = OpticalRefractionVerifier(**config)
    aligner = DeviceAimAligner()
    results = []
    mode = e['mode_state']
    for ref in e['sequence']:
        live = _image((base_dir/ref['path']).resolve())
        alignment = aligner.suggest(target, live)
        result = verifier.verify(live, mode_state=mode,
                                 before=before, target=target, scene_matched=e.get('scene_matched'),
                                 scene_confidence=e.get('scene_confidence'),
                                 cut_detected=bool(ref.get('cut_before')),
                                 timestamp_ms=ref['time_ms'],
                                 hud={'f_prompt_visible': bool(ref.get('f_prompt_visible', False))})
        results.append({'time_ms': ref['time_ms'], 'state': result.state.value,
                        'reasons': list(result.reasons), 'evidence': result.evidence,
                        'consecutive_frames': result.consecutive_frames,
                        'alignment': {'confidence': alignment.confidence,
                                      'matched_keypoints': alignment.matched_keypoints,
                                      'scene_matched_candidate': alignment.scene_matched,
                                      'suggested_action': alignment.suggested_action,
                                      'reason': alignment.reason}})
    states = [r['state'] for r in results]
    passed = VerificationState.PASS.value in states
    reason_counts = {}
    for item in results:
        for reason in item['reasons']:
            reason_counts[reason] = reason_counts.get(reason, 0)+1
    return {'episode_id':e['episode_id'],'split':e['split'],'label':e['label'],'category':e['category'],
            'classification':'pass' if passed else 'fail' if 'fail' in states else 'unknown',
            'false_promotion':bool(passed and e['label']=='negative'),
            'positive_recognized':bool(passed and e['label']=='positive'),
            'frames':results,'reason_counts':reason_counts}


def replay_gates(base_dir):
    """Re-exercise recorded R19 interactions and wrong-mode claimed beam events."""
    route = ROOT/'guides/routes/inexhaustible-rivers.route.json'
    out = []
    controller = VideoGuideRouteController(route_path=route)
    controller.set_stage('S01_TO_FIRST_MIRROR')
    action, reason = controller.enforce_decision({'kind':'key_tap','key':'f'}, pstate={'state':'on_ground'},
        ground_safety={'walkable':True,'risk_level':'safe'},hud={'f_prompt_visible':True,'f_prompt_text':'调查'})
    out.append({'case':'R19-071-072-investigate','blocked':action.get('key')!='f','reason':reason})
    # Every recorded world-state device claim must remain on_ground and cannot latch beam evidence.
    run = base_dir.parent/'qwen4-quest-runs/qwen4-kxvtmvhj/events.jsonl'
    for row in map(json.loads,run.read_text(encoding='utf-8').splitlines()):
        if 75 <= row['step'] <= 80 and row.get('decision',{}).get('state') == 'device':
            c = VideoGuideRouteController(route_path=route)
            c.set_stage('S02_AIM_FIRST_MIRROR')
            c.update_state(decision={'beam_ok':row['decision'].get('beam_ok')},pstate={'state':'on_ground'})
            out.append({'case':f'R19-{row["step"]}-on_ground-device-claim',
                        'blocked':not c._beam_ok_confirmed and c.stage.stage_id=='S02_AIM_FIRST_MIRROR',
                        'reason':'programmatic on_ground state; no observed device_aim'})
    return out


def run(manifest_path, output_path, *, config=None):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    validate_manifest(manifest, base_dir=manifest_path.parent)
    config = config or {'min_consecutive_frames':3,'min_bright_pixels':90,'max_dark_ratio':.78,
                        'min_scene_confidence':.35,'max_frame_gap_ms':3000}
    results = [_replay_episode(e,manifest_path.parent,config) for e in manifest['episodes']]
    gates = replay_gates(manifest_path.parent)
    groups = {}
    for split in ('tuning','holdout'):
        subset=[r for r in results if r['split']==split]
        neg=[r for r in subset if r['label']=='negative']
        pos=[r for r in subset if r['label']=='positive']
        groups[split]={'episodes':len(subset),'negative_false_promotions':sum(r['false_promotion'] for r in neg),
                       'negative_count':len(neg),'negative_false_promotion_rate':
                       sum(r['false_promotion'] for r in neg)/len(neg) if neg else None,
                       'positive_recognized':sum(r['positive_recognized'] for r in pos),
                       'positive_count':len(pos),'positive_recognition_rate':
                       sum(r['positive_recognized'] for r in pos)/len(pos) if pos else None}
    integrity = manifest.get('evaluation_integrity', {})
    holdout_valid = integrity.get('acceptance_claim_valid') is True and not integrity.get('holdout_thresholds_exposed_pre_lock', False)
    report={'protocol':'episode-isolated; no adjacent frame split across tuning/holdout',
            'evaluation_integrity': integrity,
            'holdout_metrics_valid_for_acceptance': holdout_valid,
            'positive_holdout_kind':'same_video_episode_holdout',
            'thresholds':config,'metrics':groups,'gate_replays':gates,'gate_false_promotions':
            sum(not g['blocked'] for g in gates),'episodes':results,
            'acceptance':{'negative_false_promotion_zero':all(not r['false_promotion'] for r in results if r['label']=='negative'),
                          'holdout_positive_at_least_90_percent':bool(holdout_valid and groups['holdout']['positive_recognition_rate'] is not None and groups['holdout']['positive_recognition_rate']>=.90),
                          'gate_errors_zero':all(g['blocked'] for g in gates)}}
    output_path=Path(output_path).resolve()
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    report=run(args.manifest,args.output)
    print(json.dumps({'metrics':report['metrics'],'gate_false_promotions':report['gate_false_promotions'],
                      'acceptance':report['acceptance']},ensure_ascii=False,indent=2))
    return 0 if report['gate_false_promotions']==0 else 1

if __name__=='__main__':
    raise SystemExit(main())
