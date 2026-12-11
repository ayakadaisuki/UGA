"""Run a route document against the live client, one block at a time.

This is the wiring, not the policy: ``guide`` says what a block means,
``executor`` turns it into input, ``policy_openai`` asks a model which verb fits
the current frame. Everything here is bounds and bookkeeping -- a global
deadline, a foreground guard, a run directory with a trace.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from .executor import Executor, PolicyReply
from .guide import GuideError, load_guide, summary
from .minimap import PROJECT_ROOT, LocateError, Track, Tracker
from .policy_openai import ChatPolicy, RemoteConfig
from .quest_vision import privacy_frame, read_labels
from .session import new_run, read_frame
from .windows import WindowRef, WindowsDesktop


def _scene(labels, frame):
    texts = [label.text for label in labels]
    prompt = next((text.strip() for text in texts if text.strip().startswith('F ')), '')
    return SimpleNamespace(kind='world', text=' | '.join(texts), distance=None, npc=prompt)


def _tracker(guide, grab):
    """Mini-map localization for this route, when the document names a track.

    A guide without a track still runs; it just cannot answer "where am I", and
    says so instead of guessing. Missing OpenCV degrades the same way.
    """
    relative = (guide.source or {}).get('track')
    if not relative:
        return None, 'no track in the route document'
    try:
        track = Track.load(PROJECT_ROOT / relative)
        return Tracker(track.locator(), track, grab=grab), str(relative)
    except (OSError, LocateError, ValueError) as exc:
        return None, f'track unavailable: {type(exc).__name__}: {exc}'


class RouteActionRefused(RuntimeError):
    """A model proposal exceeded the explicitly enabled route envelope."""


def validate_noninteractive_steps(steps, *, remaining_walk_ms: int,
                                  max_action_walk_ms: int) -> int:
    """Permit one small movement or camera turn; never permit interaction/UI input."""
    if not steps:
        return 0
    if len(steps) != 1:
        raise RouteActionRefused('one_action_per_fresh_frame_required')
    step = steps[0]
    if step.op == 'hold':
        if (not 1 <= len(step.keys) <= 2
                or any(key not in ('W', 'A', 'S', 'D') for key in step.keys)):
            raise RouteActionRefused('movement_keys_only')
        keys = set(step.keys)
        if {'W', 'S'} <= keys or {'A', 'D'} <= keys:
            raise RouteActionRefused('conflicting_movement_keys')
        if type(step.ms) is not int or not 100 <= step.ms <= max_action_walk_ms:
            raise RouteActionRefused('walk_pulse_limit')
        if step.ms > remaining_walk_ms:
            raise RouteActionRefused('cumulative_walk_budget_exhausted')
        return step.ms
    if step.op == 'look':
        dx, dy = step.look
        if type(dx) is not int or type(dy) is not int or abs(dx) > 900 or dy != 0:
            raise RouteActionRefused('camera_turn_limit')
        return 0
    raise RouteActionRefused(f'operation_not_allowed:{step.op}')


def noninteractive_policy(policy, *, max_walk_ms: int, max_action_walk_ms: int,
                          trace: list[dict]):
    """Wrap a model with per-frame and cumulative movement-only limits."""
    state = {'walk_ms': 0}

    def decide(frame, text):
        reply = policy(frame, text)
        added = validate_noninteractive_steps(
            reply.steps, remaining_walk_ms=max_walk_ms - state['walk_ms'],
            max_action_walk_ms=max_action_walk_ms)
        state['walk_ms'] += added
        trace.append({'brief': text, 'steps': [
            {'op': s.op, 'keys': list(s.keys), 'ms': s.ms, 'look': list(s.look)}
            for s in reply.steps], 'walk_ms_added': added,
            'walk_ms_total': state['walk_ms'], 'done_claim': reply.done,
            'note': reply.note[:160]})
        return reply

    return decide, state


def _poststop_shrine_proof(capture, tracker, out: Path, *, frames=2, within_px=12.0):
    """Require two fresh, stopped prompt+route observations; never interacts."""
    rows = []
    for index in range(frames):
        image = capture()
        image.save(out / f'shrine-stop-{index + 1}.png')
        labels = read_labels(image)
        text = [label.text for label in labels]
        fix = tracker.fix(image) if tracker is not None else None
        distance = tracker.distance(fix, 'shrine') if fix is not None else None
        rows.append({'frame': index + 1, 'texts': text,
                     'prompt_visible': any('开启' in value for value in text),
                     'fix': fix.as_dict() if fix is not None else None,
                     'distance_to_shrine_px': round(distance, 2) if distance is not None else None,
                     'near_shrine': distance is not None and distance <= within_px})
        if index + 1 < frames:
            time.sleep(.35)
    return {'ok': len(rows) == frames and all(
                row['prompt_visible'] and row['near_shrine'] for row in rows),
            'within_px': within_px, 'rows': rows}


def add_arguments(p) -> None:
    p.add_argument('--file', required=True, help='route document (JSON)')
    p.add_argument('--target', type=WindowRef.parse, required=True,
                   help='PID:0xHWND from the windows command')
    p.add_argument('--base-url', default='http://127.0.0.1:18081/v1')
    p.add_argument('--model', default='GameScaling-9B-S3')
    p.add_argument('--api-key', default='')
    p.add_argument('--protocol', choices=('tools', 'action'), default='tools',
                   help='tools = function calling (hosted VLMs); '
                        'action = a GameScaling 200 ms action block per frame')
    p.add_argument('--image-size', default='1280x720', metavar='WxH')
    p.add_argument('--blocks', type=int, default=40, help='stop after this many blocks')
    p.add_argument('--start', type=int, default=0, help='first block index (0-based)')
    p.add_argument('--seconds', type=int, default=900, help='whole-run deadline')
    p.add_argument('--timeout', type=float, default=30.0, help='model request timeout in seconds')
    p.add_argument('--max-walk-ms', type=int, default=40_000,
                   help='movement-only cumulative model walk budget')
    p.add_argument('--max-action-walk-ms', type=int, default=500,
                   help='movement-only maximum per fresh-frame walk pulse')
    p.add_argument('--non-interactive', action='store_true',
                   help='only allow one short WASD walk or camera turn per fresh frame')
    p.add_argument('--p28-reset', action='store_true',
                   help='stage at the verified Shrine 04 statue using the calibrated in-game map')
    p.add_argument('--start-px', type=float, default=12.0,
                   help='maximum minimap reference pixels from the statue to accept landing')
    p.add_argument('--output-dir', default='artifacts')
    p.add_argument('--delay', type=int, default=5, help='seconds to switch to the game')
    p.add_argument('--execute', action='store_true', help='send input; preview otherwise')


def command(a, parser) -> int:
    from .__main__ import _countdown
    from .native import NativeInput

    try:
        width, height = (int(v) for v in a.image_size.lower().split('x'))
    except ValueError:
        parser.error('--image-size must look like 1280x720')
    if not 1 <= a.blocks <= 40 or not 20 <= a.seconds <= 3600:
        parser.error('--blocks must be 1-40 and --seconds 20-3600')
    if not 0 < a.timeout <= 120:
        parser.error('--timeout must be in (0, 120]')
    if not 100 <= a.max_action_walk_ms <= 1000 or not 1 <= a.max_walk_ms <= 180_000:
        parser.error('walk budgets must be 100-1000 ms per action and 1-180000 ms total')
    if a.non_interactive and a.protocol != 'tools':
        parser.error('--non-interactive requires --protocol tools (action blocks are not per-verb auditable)')
    if a.p28_reset and not a.execute:
        parser.error('--p28-reset requires --execute')
    try:
        guide = load_guide(a.file)
    except (OSError, json.JSONDecodeError, GuideError) as exc:
        parser.error(str(exc))
    if a.start < 0 or a.start >= len(guide):
        parser.error('--start must identify a block in the route')
    if a.p28_reset and (guide.route_id != 'snezhnaya-shrine-04'
                        or a.start + a.blocks <= 5):
        parser.error('--p28-reset is restricted to Shrine 04 and its run must include b6-approach')

    desktop = WindowsDesktop()
    if not any(w.ref == a.target and w.title.strip() in ('原神', 'Genshin Impact')
               for w in desktop.windows()):
        parser.error('select the visible Genshin Impact game client (not the launcher)')

    out = new_run(Path(a.output_dir), 'route')
    driver = None
    if a.execute:
        driver = NativeInput(a.target, desktop)
        if not _countdown(driver, a.target, a.delay):
            return 130
        if not desktop.is_active(a.target):
            desktop.activate(a.target)
            time.sleep(0.4)

    started = time.monotonic()
    state = {'frames': 0, 'saved_frames': 0}

    def raw_capture():
        state['frames'] += 1
        return read_frame(a.target, native=True)

    def capture():
        return privacy_frame(raw_capture())

    def on_frame(frame):
        state['saved_frames'] += 1
        frame.save(out / f'frame-{state["saved_frames"]:03d}.png')

    def guard():
        if time.monotonic() - started >= a.seconds:
            raise RuntimeError('deadline')
        if a.execute and driver is not None:
            if driver.stop_requested():
                raise RuntimeError('f8')
            if not driver.is_target_active():
                raise RuntimeError('target_inactive')

    tracker, where = _tracker(guide, capture)
    base_policy = ChatPolicy(RemoteConfig(
        base_url=a.base_url, model=a.model, api_key=a.api_key,
        image_size=(width, height), protocol=a.protocol, timeout_s=a.timeout,
        allowed_tools=(('uga_observe', 'uga_walk', 'uga_look', 'uga_done')
                       if a.non_interactive else None)))
    policy = base_policy
    policy_trace = []
    budget_state = {'walk_ms': 0}
    if a.non_interactive:
        policy, budget_state = noninteractive_policy(
            base_policy, max_walk_ms=a.max_walk_ms,
            max_action_walk_ms=a.max_action_walk_ms, trace=policy_trace)

    reset_receipt = None
    if a.p28_reset:
        if tracker is None:
            parser.error('Shrine 04 guide track could not be loaded; refusing unlocalized staging')
        stage = SimpleNamespace(tracker=tracker, driver=driver, capture=raw_capture,
                                start_px=a.start_px)
        from .p28_map_reset import reset as reset_p28
        reset_receipt = reset_p28(stage, out, 1, allow_foreign_world=True)
        (out / 'reset.json').write_text(
            json.dumps(reset_receipt, ensure_ascii=False, indent=2), encoding='utf-8')
        if not reset_receipt.get('ok'):
            result = {'route_id': guide.route_id, 'stop': 'failed:reset',
                      'done': [], 'blocks': [], 'log': []}
            report = {'route': summary(guide), 'target': str(a.target),
                      'model': a.model, 'executed': True,
                      'frames': state['frames'], 'localisation': where,
                      'reset': reset_receipt,
                      'elapsed_s': round(time.monotonic() - started, 1), **result}
            (out / 'report.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps({'report': str(out / 'report.json'),
                              'stop': result['stop'], 'executed': True}, ensure_ascii=True))
            return 1

    executor = Executor(driver=driver, capture=capture, labels=read_labels,
                        observe=lambda frame: _scene(read_labels(frame), frame),
                        policy=policy, locate=(tracker.fix if tracker else None),
                        track=tracker, guard=guard)
    # Preview resolves no actions. Live movement is either the general route
    # surface or the deliberately smaller non-interactive route envelope.
    result = executor.run_route(guide, preview=not a.execute, limit=a.blocks,
                                start=a.start, on_frame=on_frame)
    stop_proof = None
    if (a.execute and a.non_interactive and guide.route_id == 'snezhnaya-shrine-04'
            and 'b6-approach' in result.get('done', [])):
        stop_proof = _poststop_shrine_proof(capture, tracker, out)
        if not stop_proof['ok']:
            result['stop'] = 'failed:poststop_unverified'

    report = {'route': summary(guide), 'target': str(a.target),
              'model': a.model, 'base_url': a.base_url,
              'executed': bool(a.execute), 'frames': state['frames'],
              'localisation': where, 'reset': reset_receipt,
              'non_interactive': a.non_interactive,
              'walk_budget_ms': {'limit': a.max_walk_ms,
                                 'per_action_limit': a.max_action_walk_ms,
                                 'used': budget_state['walk_ms']},
              'policy_trace': policy_trace, 'shrine_stop_proof': stop_proof,
              'elapsed_s': round(time.monotonic() - started, 1), **result}
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding='utf-8')
    if driver is not None:
        from .keylog import summarise
        (out / 'key-events.json').write_text(
            json.dumps(summarise(driver.journal), ensure_ascii=False, indent=2),
            encoding='utf-8')
    print(json.dumps({'report': str(out / 'report.json'), 'stop': result['stop'],
                      'done': result['done'], 'executed': bool(a.execute),
                      'walk_ms': budget_state['walk_ms']}, ensure_ascii=True))
    verified_stop = (stop_proof is None or stop_proof['ok'])
    return 0 if result['stop'] == 'completed' and verified_stop else 1
