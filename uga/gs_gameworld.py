"""Small Windows-compatible rollout on the real GameScaling GameWorld #18 asset.

Custom walk/HUD objectives, not a scored official benchmark run. The policy
gets frames; public gameAPI/DOM evidence is kept on the verification side.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import platform
import statistics
import time
from pathlib import Path

from PIL import Image

from .gameworld_env import GAME, ROOT, SIZE, check_policy, open_episode, scene, verify
from .session import new_run

GOALS = {
    'walk': ('Explore the open world on foot. Choose an open route based on the image. Walk around obstacles; '
             'vary direction if blocked. Do not mine, place, open menus or click.',
             {'W':'Move forward', 'S':'Move backward', 'A':'Strafe left', 'D':'Strafe right', 'Space':'Jump'}),
    'hotbar': ('Inspect the bottom hotbar by selecting a DIFFERENT occupied slot than the currently highlighted one. '
               'Choose a single slot from the visible bar. Look at the held item; do not use or place it.',
               {key:f'Select slot {i}' for i,key in enumerate(('one','two','three','four','five'),1)}),
    'inventory': ('Inspect the inventory without modifying items. When it is closed, open it. When it is open, close it.',
                  {'E':'Toggle inventory. No other key, mouse click or movement.'}),
}


def dump(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def summarize(report):
    rows = report['steps']
    checked = [r for r in rows if 'verification' in r]
    verified_walks = [r for r in checked if r['verification']['movement'] == 'confirmed']
    latencies = [r['latency_ms'] for r in rows if 'latency_ms' in r]
    a, b = report.get('initial', {}).get('position'), report.get('last', {}).get('position')
    return {'requests': len(rows), 'parsed': sum('action' in r for r in rows),
            'admitted': sum(r.get('admitted', False) for r in rows),
            'input_blocks': sum(r.get('dispatch') == 'sent' for r in rows),
            'confirmed_walks': len(verified_walks),
            'confirmed_walk_distance': round(sum(r['verification']['horizontal_distance'] for r in verified_walks), 3),
            'net_horizontal_distance': round(math.hypot(b[0]-a[0], b[2]-a[2]), 3) if a and b else None,
            'confirmed_looks': sum(r['verification']['look'] == 'confirmed' for r in checked),
            'confirmed_ui_changes': [r['verification']['ui'] for r in checked if r['verification']['ui'] != 'unknown'],
            'median_model_ms': round(statistics.median(latencies), 1) if latencies else None}


def unvisited_slots(state, known):
    """Use only a witnessed selection; proposals never count as explored slots."""
    from .gameworld_env import SLOTS
    i = state['highlighted']
    if type(i) is not int or not 0 <= i < len(SLOTS) or i != state['slot']:
        raise ValueError('hotbar_selection_unverified')
    return tuple(key for n,key in enumerate(SLOTS) if n != i and n not in known)


def run(args, out):
    from .gs_client import GameScalingClient, build_system_prompt
    started = time.monotonic()
    goals = dict(GOALS)
    if args.walk_goal:
        goals['walk'] = (args.walk_goal, GOALS['walk'][1])
    max_tokens = 700 if args.reasoning else 160
    report = {'environment': GAME, 'objectives': goals, 'clock': 'upstream pause while thinking, speed=1',
              'model': args.model, 'base_url': args.base_url, 'seed': args.seed, 'mode': 'local_gguf_custom_smoke',
              'python': platform.python_version(), 'viewport': SIZE, 'desktop_input': False,
              'policy_settings': {'history_len':2,'reasoning':args.reasoning,'temperature':args.temperature,'max_tokens':max_tokens,
                                  'constrained_ui':args.constrained_ui, 'filter_verified_slots':args.inspect_new_slots, 'transport':'local chat completions, explicit action boundaries'},
              'expected_game_asset_revision':'e5ddb16df85b91a1d17bb0577621cc7c5e65d738',
              'expected_upstream_reference_revision':'8eb4789638f595dbb229a27055c7b38a67050c0f',
              'output': str(out), 'steps': [], 'stop_reason': 'incomplete'}
    try:
        with open_episode(args.seed, args.browser) as (env, browser):
            report.update(browser_version=browser, initial=env.witness())
            idx = 0
            for phase, count in [('walk', args.walk_steps), ('hotbar', args.hotbar_steps), ('inventory', args.inventory_steps)]:
                if not count:
                    continue
                goal, controls = goals[phase]
                limited = args.constrained_ui and phase != 'walk'
                client, previous_options = None, None
                known = set()
                for _ in range(count):
                    if time.monotonic() - started >= args.seconds:
                        report['stop_reason'] = 'deadline'; return report
                    before = env.witness()
                    if scene(before) not in ({'world', 'inventory'} if phase == 'inventory' else {'world'}):
                        report['stop_reason'] = 'unknown_scene'; return report
                    options = tuple(controls)
                    if args.inspect_new_slots and phase == 'hotbar':
                        options = unvisited_slots(before, known)
                        known.add(before['highlighted'])  # game and visible HUD agree
                        if not options:
                            report['hotbar_stop'] = 'all_five_starting_slots_observed'; break
                    if options != previous_options:
                        recipe = build_system_prompt('GameWorld Minecraft Clone', rules=goal,
                                                     key_bindings={k:controls[k] for k in options}, mouse_aim=phase=='walk')
                        extra = {}
                        if limited:
                            from .gs_protocol import Chunk
                            extra['action_choices'] = (Chunk(0,0,0,((),)*6),) + tuple(
                                Chunk(0,0,0,((k,),)*6) for k in options)
                        client = GameScalingClient(recipe, base_url=args.base_url, model=args.model, history_len=2,
                                                   reasoning=args.reasoning and not limited, temperature=args.temperature,
                                                   max_tokens=max_tokens, timeout_s=20, **extra)
                        previous_options = options
                    idx += 1
                    name = f'{idx:02}-before.png'
                    png = env.page.screenshot(path=str(out / name))
                    frame = Image.open(io.BytesIO(png)).convert('RGB')
                    row = {'n': idx, 'phase': phase, 'before': before, 'frame': name, 'admitted': False, 'dispatch': 'none'}
                    if limited:
                        row['decoding_options'] = ['wait', *options]
                    report['steps'].append(row)
                    reply = client.act(frame)
                    row.update(latency_ms=round(reply.latency_ms, 1), finish_reason=reply.finish_reason,
                               completion_tokens=reply.completion_tokens)
                    try:
                        if reply.chunk is None:
                            raise ValueError(reply.error or 'no_complete_action')
                        chunk = reply.chunk
                        row['action'] = chunk.history_text
                        check_policy(phase, before, chunk)
                    except ValueError as exc:
                        row['rejection'] = str(exc)
                        dump(out/'report.json', report)
                        continue
                    if time.monotonic() - started + .25 >= args.seconds:
                        report['stop_reason'] = 'deadline'; return report
                    if env.witness() != before:
                        row['rejection'] = 'stale_frame'
                        continue
                    row['admitted'] = True
                    row['dispatch'] = 'attempted'
                    # Any driver/cleanup error after this point aborts the episode.
                    row['chunk_ms'] = env.apply(phase, before, chunk)
                    row['dispatch'] = 'sent' if any(chunk.steps) or any(chunk.mouse) else 'noop'
                    after = env.witness()
                    row['after'] = report['last'] = after
                    row['verification'] = verify(phase, before, after, chunk)
                    row['result_frame'] = f'{idx:02}-after.png'
                    env.page.screenshot(path=str(out / row['result_frame']))
                    client.remember(reply)
                    dump(out/'report.json', report)
            report['stop_reason'] = 'step_limit'
    except KeyboardInterrupt:
        report['stop_reason'] = 'interrupted'
        raise
    except Exception as exc:
        report.update(stop_reason='error', error_type=type(exc).__name__)
        raise
    finally:
        report.update(elapsed_s=round(time.monotonic()-started, 3), summary=summarize(report))
        dump(out/'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', help='Optional Chromium/Edge binary; otherwise use the Playwright browser')
    parser.add_argument('--base-url', default='http://127.0.0.1:18080/v1')
    parser.add_argument('--model', default='GameScaling-2B-S3')
    parser.add_argument('--constrained-ui', action='store_true', help='Local ablation: constrain UI decode to legal read-only options including wait; walking remains unconstrained')
    parser.add_argument('--reasoning', action='store_true', help='Allow the model to reason on unconstrained phases; the trace is never saved')
    parser.add_argument('--inspect-new-slots', action='store_true', help='Assisted UI exploration: constrain to wait or a not-yet-witnessed hotbar slot')
    parser.add_argument('--temperature', type=float, default=.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--walk-goal', help='Optional natural-language walk objective (cannot widen input policy)')
    parser.add_argument('--walk-steps', type=int, default=8)
    parser.add_argument('--hotbar-steps', type=int, default=3)
    parser.add_argument('--inventory-steps', type=int, default=1)
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'artifacts')
    args = parser.parse_args()
    if args.inspect_new_slots:
        args.constrained_ui = True
    if not 0 <= args.temperature <= 2:
        parser.error('--temperature must be in [0, 2]')
    counts = [args.walk_steps, args.hotbar_steps, args.inventory_steps]
    if min(counts)<0 or not 1 <= sum(counts) <= 30 or not 1 <= args.seconds <= 300 or not 0 <= args.seed < 2**32:
        parser.error('Need 1–30 total steps, 1–300 seconds, and an unsigned 32-bit seed.')
    out = new_run(args.output_dir, 'gs-gameworld')
    print(out, flush=True)
    result = run(args, out)
    print(json.dumps(result['summary']), flush=True)
    return 0 if result['stop_reason'] == 'step_limit' else 1


if __name__ == '__main__':
    raise SystemExit(main())
