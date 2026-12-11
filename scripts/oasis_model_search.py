"""Random-view chest search: model-only decisions, hidden oasis referee, no F.

Default is a read-only single-proposal preview. --execute --reset runs independent
teleports followed by camera randomization; setup actions never enter model memory.
A frozen generic motor palette and raw GameScaling blocks are separate arms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import time

from PIL import Image

from uga.chest_search import (ACTIONS, RULES, TASK, ChestNavigationPolicy, GameScalingSearchPolicy,
                              JsonSearchPolicy, search, _MAX_EXPLORATION_STEP_MS,
                              _EXPLORATION_BEARING_TOLERANCE_DEG,
                              _MAX_CONSECUTIVE_EXPLORATION_STEPS)
from uga.chest_navigation import ChestNavigationClient
from uga.file_policy import FilePlanner
from uga.gs_client import GameScalingClient, build_system_prompt
from uga.guide import load_guide
from uga.keylog import summarise
from uga.minimap import Locator
from uga.model_service import LocalVisionService
from uga.native import NativeInput
from uga.oasis_chest import ASSETS, ROOT
from uga.oasis_reset import reset
from uga.oasis_search_witness import OasisSearchWitness
from uga.session import new_run, read_frame
from uga.windows import WindowRef, WindowsDesktop

BASE = ROOT / 'artifacts/oasis-model-search'
ARENA = ROOT / 'data/guides/oasis-rear-chest-dry.json'


def fingerprints():
    paths = [Path(__file__), ROOT / 'uga/chest_search.py', ROOT / 'uga/chest_navigation.py',
             ROOT / 'uga/oasis_search_witness.py',
             ROOT / 'uga/oasis_chest.py', ROOT / 'uga/oasis_reset.py', ROOT / 'uga/native.py',
             ROOT / 'uga/planner.py', ROOT / 'uga/gs_client.py', ROOT / 'uga/file_policy.py', ARENA,
             ROOT / 'artifacts/oasis-chests/survey/default.png', MAP_REFERENCE, *sorted(ASSETS.glob('*.png'))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


MAP_REFERENCE = ROOT / 'data/ui/oasis-chests/oasis-map-reference.json'


def known_route_context(guide, *, limit=1024):
    """Return only route instruction text; never forward cue/runtime metadata."""
    if type(limit) is not int or not 1 <= limit <= 1024:
        raise ValueError('route context limit must be in 1..1024')
    route_blocks = [block for block in guide.blocks
                    if getattr(block, 'kind', None) not in {'teleport', 'interact'}]
    parts = []
    for block in route_blocks:
        text = getattr(block, 'text', None)
        if type(text) is not str or not text.strip():
            raise ValueError('known route block must contain text')
        parts.append(text.strip())
    context = '\n'.join(parts)
    if not context or len(context) > limit:
        raise ValueError('known route instruction text must be non-empty and at most 1024 characters')
    return context


def canonical_capture(target):
    """Normalize supported 16:9 native captures to the calibrated 1080p canvas.

    Oasis HUD templates, minimap geometry and desktop click coordinates are
    authored in 1920x1080 coordinates. Keep the native frame only as large as
    the game client provides, then scale all perception paths onto that shared
    coordinate plane before any matcher or witness sees it.
    """
    frame = read_frame(target, native=True)
    width, height = frame.size
    if (width < 640 or height < 360 or width > 2560 or height > 1440
            or abs(width / height - 16 / 9) > .025):
        raise RuntimeError('unsupported native game capture dimensions')
    if frame.size == (1920, 1080):
        return frame
    return frame.resize((1920, 1080), Image.Resampling.LANCZOS)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', required=True, type=WindowRef.parse)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--reset', action='store_true', help='verified oasis teleport before each trial')
    parser.add_argument('--trials', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--seed', type=int, help='reproducible blind setup; omitted = random 63-bit seed')
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--seconds', type=int, default=420)
    parser.add_argument('--backend', choices=('json', 'gamescaling', 'file', 'navigation'), default='json')
    parser.add_argument('--views', choices=('full', 'concentric'), help='JSON/file current-frame views; default concentric')
    parser.add_argument('--base-url')
    parser.add_argument('--model')
    parser.add_argument('--known-route', action='store_true',
                        help='provide route instruction text from Oasis guide blocks to navigation backend')
    parser.add_argument('--max-walk-ms', type=int, default=5000,
                        help='cumulative W-input budget in milliseconds (default: 5000)')
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--start-local-vision', action='store_true', help='start installed Bonsai service and own its lifecycle')
    return parser


def parse_args(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.trials > 1 and not (args.execute and args.reset):
        parser.error('multiple trials require --execute --reset')
    if args.reset and not args.execute:
        parser.error('--reset requires --execute')
    timeout_limit = 120 if args.backend == 'file' else 60
    if (not 1 <= args.steps <= 180 or not 1 <= args.seconds <= 1800
            or not 0 < args.timeout <= timeout_limit or not 1 <= args.max_walk_ms <= 60000):
        parser.error(f'steps 1..180, seconds 1..1800, walk-ms 1..60000, timeout 0..{timeout_limit}')
    if args.start_local_vision and args.backend != 'json':
        parser.error('--start-local-vision is only for the json arm')
    if args.backend == 'file' and args.base_url:
        parser.error('the file arm has no network endpoint')
    if args.backend == 'gamescaling' and args.views == 'concentric':
        parser.error('the gamescaling arm only supports full views')
    if args.known_route and args.backend != 'navigation':
        parser.error('--known-route is supported only by the navigation backend')
    return args


def policy_disclosure(route_context, *, forward_gate_admission=False):
    """Manifest route text, the optional one-bit gate, and excluded referee data."""
    policy_inputs = ['current_game_frame_with_native_HUD', 'generic_task_and_controls', 'own_recent_actions']
    if route_context:
        policy_inputs.append('known_route_guide_block_text')
    if forward_gate_admission:
        policy_inputs.append('independent_one_bit_forward_admission')
    return {
        'policy_inputs': policy_inputs,
        'route_or_reference_to_policy': bool(route_context),
        'forward_gate_admission_bit_to_policy': bool(forward_gate_admission),
        'known_route_context': route_context,
        'not_policy_inputs': ['reference_images', 'coordinates', 'witness_feedback', 'setup_turns']
                            + ([] if route_context else ['route_document']),
    }


def search_options(args):
    """Return the safety overrides for the selected Oasis search backend."""
    return {
        'max_walk_ms': args.max_walk_ms,
        'require_forward_gate': args.backend == 'navigation',
        'allowed_keys': {'W'} if args.backend == 'navigation' else None,
        'replan_on_stale': args.backend == 'navigation',
        'max_stale_replans': 4,
        'setup_look_override': () if args.known_route else None,
    }


def main(argv=None):
    args = parse_args(argv)
    view_mode = args.views or ('full' if args.backend in ('gamescaling', 'navigation') else 'concentric')
    desktop = WindowsDesktop()
    if not any(w.ref == args.target and w.title.strip() in ('原神', 'Genshin Impact') for w in desktop.windows()):
        raise RuntimeError('expected the exact current game PID:HWND')
    base_url = args.base_url or ({'json': 'http://127.0.0.1:6657/v1',
                                  'gamescaling': 'http://127.0.0.1:18081/v1',
                                  'navigation': 'http://127.0.0.1:3425/v1'}.get(args.backend))
    model = args.model or {'json': 'bonsai-2-27b', 'gamescaling': 'GameScaling-9B-S3',
                           'file': 'isolated_client_visual_agent',
                           'navigation': 'GameScaling-9B-S3'}[args.backend]
    guide = load_guide(ARENA)
    config = guide.source['runtime']  # ENVIRONMENT ONLY; only block text can enter route_context.
    route_context = known_route_context(guide) if args.known_route else None
    locator = Locator([ROOT / 'artifacts/oasis-chests/survey/default.png'], geometry=config['reference_geometry'])
    out = new_run(BASE, 'known-route' if route_context else 'random-view')
    service = LocalVisionService(ROOT)
    driver = None
    rows = []
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    policy_rules = (RULES.replace('选择finish停车', '输出全空按键和零鼠标位移停车').replace(
        '选择abort', '输出全空按键和零鼠标位移等待停止') if args.backend == 'gamescaling' else RULES)
    manifest = {'task': TASK, 'rules': policy_rules, 'backend': args.backend, 'model': model, 'base_url': base_url,
                'seed': seed, 'requested_trials': args.trials, 'requested_steps': args.steps,
                'trial_seconds': args.seconds, 'timeout_s': args.timeout, 'reset': args.reset,
                'arena': 'oasis_local_witness_only', 'decision_authority': 'model_only',
                 **policy_disclosure(route_context, forward_gate_admission=args.backend == 'navigation'),
                                 
                 
                 
                 'max_walk_ms': args.max_walk_ms,
                 'explore_before_acquisition': bool(args.backend == 'navigation' and route_context),
                 'exploration_qualification': {
                     'requires_model_path_clear': True,
                     'requires_target_not_visible': True,
                     'minimum_confidence': 0.30,
                     'max_single_w_ms': _MAX_EXPLORATION_STEP_MS,
                     'straight_ahead_tolerance_deg': _EXPLORATION_BEARING_TOLERANCE_DEG,
                     'max_consecutive_exploration_steps': _MAX_CONSECUTIVE_EXPLORATION_STEPS,
                     'keys': ['W'], 'camera_motion_mixed_with_walk': False,
                 },
                                  'stale_proposal_policy': {'enabled': args.backend == 'navigation',
                                           'max_replans': 4},
                 'capture_coordinate_frame': {'canvas': [1920, 1080],
                                              'source_policy': 'native 16:9 resized with Lanczos'},
                
                'view_mode': view_mode,
                 'policy_views': ['full_1280x720', 'fixed_center_1280x720', 'fixed_center_640x360']
                                if view_mode == 'concentric' else ['full_1280x720'],
                
                                    
                'motor_palette': ('model-selected camera turns plus bounded W-only exploration; centered-marker gate for target approach'
                                  if args.backend == 'navigation' else [{'id': a.id, 'dx': a.dx, 'dy': a.dy, 'keys': a.keys, 'ms': a.ms} for a in ACTIONS]
                                  if args.backend != 'gamescaling' else 'raw_6x33ms_WASD_and_bounded_look'),
                'files': fingerprints()}
    (out / 'frozen.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'run_dir': str(out), 'seed': seed, 'backend': args.backend}, ensure_ascii=False), flush=True)
    try:
        if args.start_local_vision:
            print(service.ensure(out, base_url=base_url, model=model, status=lambda msg: print(msg, flush=True)), flush=True)
        elif args.backend != 'file' and not service.ready(base_url, model):
            raise RuntimeError('configured local vision service/model is not ready')
        if args.backend == 'file':
            def bridge_guard():
                if driver is not None:
                    if driver.stop_requested():
                        raise RuntimeError('f8')
                    if not driver.is_target_active():
                        raise RuntimeError('target_inactive')
            planner = FilePlanner(out / 'policy', timeout_s=args.timeout, cancelled=bridge_guard,
                                  on_request=lambda row: print(json.dumps(
                                      {'kind': 'policy_request', **row}, ensure_ascii=False), flush=True))
            policy = JsonSearchPolicy(base_url=None, model=model, timeout_s=args.timeout, planner=planner,
                                      view_mode=view_mode)
        elif args.backend == 'json':
            policy = JsonSearchPolicy(base_url=base_url, model=model, timeout_s=args.timeout, view_mode=view_mode)
        elif args.backend == 'navigation':
            client = ChestNavigationClient(base_url=base_url, model=model, timeout_s=args.timeout)
            policy = ChestNavigationPolicy(client, route_context=route_context, align_before_walk=True,
                                           explore_before_acquisition=bool(route_context))
        else:
            prompt = build_system_prompt('Genshin Impact', rules=TASK + '\n' + policy_rules,
                                         key_bindings={'W': 'walk forward', 'S': 'walk backward',
                                                       'A': 'strafe left', 'D': 'strafe right'})
            client = GameScalingClient(prompt, base_url=base_url, model=model, image_size=(1280, 720),
                                       history_len=0, reasoning=True, keep_thought=False,
                                       max_tokens=512, timeout_s=args.timeout)
            policy = GameScalingSearchPolicy(client)
        if args.execute:
            driver = NativeInput(args.target, desktop)
            if not desktop.activate(args.target):
                raise RuntimeError('target_activation_failed')
            time.sleep(.4)
        capture = lambda: canonical_capture(args.target)
        for index in range(1, args.trials + 1):
            folder = out / f'trial-{index}'
            folder.mkdir()
            if args.reset:
                receipt = reset(driver, capture, locator, config, folder, recover_map_scale=True)
                (folder / 'reset.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
                if not receipt['ok']:
                    rows.append({'trial': index, 'arrived': False, 'stop': 'reset_failed', 'reason': receipt.get('reason')})
                    break
            elif args.execute:
                # Independent starts only. Arbitrary camera is allowed, arbitrary
                # world location is outside this first arena's acceptance scope.
                fix = locator.fix(capture(), geometry=config['reference_geometry'])
                import math
                if fix is None or math.hypot(*fix.offset) > config['start_tolerance_px']:
                    raise RuntimeError('not_at_arena_start; use --reset from oasis world HUD')
            journal_start = len(driver.journal) if driver else 0
            result = search(policy, capture, OasisSearchWitness(locator, config), folder,
                            driver=driver, execute=args.execute, seed=seed + index - 1,
                            max_steps=args.steps, seconds=args.seconds,
                                                          **search_options(args),
                             
                             
                             
                            on_step=lambda row: print(json.dumps({k: row[k] for k in
                                ('kind', 'index', 'proposal', 'reason', 't_s') if k in row}, ensure_ascii=False), flush=True)
                                if row['kind'] in ('decision', 'stop') else None)
            if driver:
                audit = summarise(driver.journal[journal_start:])
                (folder / 'keys.json').write_text(json.dumps({'summary': audit, 'journal': driver.journal[journal_start:]},
                                                            ensure_ascii=False, indent=2), encoding='utf-8')
            row = {k: result[k] for k in ('arrived', 'stop', 'model_calls', 'decisions', 'model_actions_dispatched',
                                        'model_actions_attempted', 'model_actions_interrupted', 'model_actions_uncertain',
                                        'walk_requested_ms', 'elapsed_s', 'held_after', 'proof') if k in result}
            row.update(trial=index, seed=seed + index - 1)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if result['stop'] in ('f8', 'target_inactive', 'cancelled'):
                break
    except Exception as exc:
        rows.append({'arrived': False, 'stop': 'runner_error', 'reason': str(exc)})
        print(str(exc), flush=True)
    finally:
        if driver:
            driver.release_all()
        service.close()  # closes only a service this instance started
        summary = {'requested': args.trials, 'attempted': len([r for r in rows if 'trial' in r]),
                   'search_attempted': sum('decisions' in r for r in rows),
                   'setup_failures': sum(r.get('stop') == 'reset_failed' for r in rows),
                   'rows': rows, 'arrived': sum(bool(r['arrived']) for r in rows), 'opened': 0,
                   'held_after': list(driver.held) if driver else [], 'backend': args.backend,
                   'model': model, 'run_dir': str(out)}
        (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if len(rows) == args.trials and all(r['arrived'] for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
