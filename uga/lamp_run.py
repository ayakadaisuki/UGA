"""Statue -> warming brazier: one short, repeatable acceptance run.

The block's real question is not "did the model say it arrived" but three
measurable ones: how long was the key physically down, where was the character
on the reference walk each round, and did a lost match release the keys instead
of walking blind. So this runner records exactly those, and stops on a *measured*
position AND a visible target lamp -- not on the policy's opinion. The default
path arm requires two fresh observations after releasing the keys.

It never presses F, never opens the shrine, and never reads the quest distance:
"与凯亚对话 12294 m" is a different target in a different region and cannot be
used to decide whether the brazier is near.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .executor import Executor
from .guide import brief, load_guide
from .keylog import summarise, walk_ms
from .minimap import LocateError, Track, Tracker
from .native import NativeInput, build_plan
from .policy_openai import ChatPolicy, RemoteConfig
from .session import new_run, read_frame
from .windows import WindowRef, WindowsDesktop

STOP_LANDMARK = 'lamp'
START_LANDMARK = 'statue'


class TrialStop(RuntimeError):
    """The run must end now; the reason is one of the stop codes."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def warm_fraction(frame) -> float:
    """Share of warm bright pixels; a brazier against snow is not subtle.

    Recorded, not used as a stop condition: it is evidence a human can check
    against the screenshot, not a measurement of distance.
    """
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy ships with the localiser extra
        return 0.0
    small = frame.convert('RGB').resize((160, 90))
    data = np.asarray(small).astype('int16')
    red, green, blue = data[..., 0], data[..., 1], data[..., 2]
    warm = (red > 150) & (red - blue > 45) & (green < red - 10)
    return round(float(warm.mean()), 4)


@dataclass
class Setup:
    """Everything one trial needs, resolved once by the CLI."""

    guide: object
    index: int
    tracker: Tracker
    policy: object = None
    driver: object = None
    desktop: object = None
    target: object = None
    capture: object = None
    seconds: float = 150.0
    stop_px: float = 3.0
    start_px: float = 12.0
    carry: bool = False
    resamples: int = 2
    walker: object = None
    max_consults: int = 6
    log: object = print
    position_text: object = None
    profile: str = 'standard'


NUDGE = ('\nYour previous answer was empty. The walk is not finished. '
         'Return one non-empty action block for this frame, holding the keys '
         'you want the character to press.')


def _guard(setup: Setup, deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TrialStop('budget')
    if setup.driver is not None and setup.driver.stop_requested():
        raise TrialStop('f8')
    if setup.desktop is not None and not setup.desktop.is_active(setup.target):
        if setup.driver is not None:
            setup.driver.release_all()
        raise TrialStop('inactive')


def _execute_chunk(setup: Setup, reply, deadline: float) -> dict:
    """Run one action block, leaving keys down when carry is on."""
    receipt = {'steps': len(reply.steps), 'chunks': 0, 'carried': []}
    for step in reply.steps:
        if step.op != 'chunk':
            receipt['skipped'] = step.op
            continue
        plan = build_plan(step.chunk, held_before=tuple(setup.driver.held))
        if set(plan.keys) - {'W', 'A', 'S', 'D'} or plan.wheel or plan.blocked:
            setup.driver.release_all()
            raise TrialStop('unsafe_policy_input')
        row = setup.driver.execute(plan, cancel_check=lambda: _guard(setup, deadline),
                                   carry=False)
        receipt['chunks'] += 1
        receipt['held_ms'] = row.get('held_ms')
        receipt['keys'] = row.get('keys')
        receipt['carried'] = row.get('carried') or []
    return receipt


def run_trial(setup: Setup, number: int, out: Path) -> dict:
    """One statue -> brazier attempt, with its own trace and screenshots."""
    tracker, log = setup.tracker, setup.log
    tracker.reset()
    out.mkdir(parents=True, exist_ok=True)
    trace_path = out / f'trace-{number}.jsonl'
    trace = trace_path.open('w', encoding='utf-8')
    started = time.monotonic()
    deadline = started + setup.seconds
    driver = setup.driver
    journal_start = len(driver.journal) if driver is not None else 0
    result = {'trial': number, 'stop': 'unknown', 'arrived': False,
              'start_ok': False, 'cycles': 0, 'best_lamp_px': None,
              'fixes': 0, 'fix_misses': 0, 'claims_ignored': 0, 'noop_cycles': 0,
              'lost_releases': 0, 'stall_releases': 0,
              'warm_at_stop': None, 'warm_at_start': None}

    def row(entry: dict) -> None:
        entry['t_s'] = round(time.monotonic() - started, 2)
        trace.write(json.dumps(entry, ensure_ascii=False) + '\n')
        trace.flush()

    try:
        # ---- start: the same point every time, and prove it ----------------
        anchor = tracker.anchor(samples=3, landmark=START_LANDMARK,
                                limit_px=setup.start_px)
        result['start'] = anchor
        if not anchor.get('ok'):
            result['stop'] = 'unknown_start'
            log(f'[{number}] start rejected: {anchor.get("reason")}')
            return result
        result['start_ok'] = True
        first = setup.capture()
        first.save(out / f'start-{number}.png')
        result['warm_at_start'] = warm_fraction(first)
        if setup.walker is not None:
            if hasattr(setup.walker, 'reset'):
                setup.walker.reset()
            setup.walker.last_pos = None
            setup.walker.heading = None
            setup.walker.blocked = 0
            setup.walker.pending = None
            seed = tracker.fix(first)
            if seed is not None:
                setup.walker.last_pos = tuple(seed.offset)
        log(f'[{number}] start ok, origin {anchor["origin"]}, '
            f'{anchor["distance_to"][START_LANDMARK]} px from the statue')

        carried: tuple[str, ...] = ()
        carried_since = 0.0
        stalled = 0
        lost = 0
        last_travelled = None
        # The block being resolved is a walk; the block before it says which way
        # the walk starts. Passing that as the opening note keeps the model from
        # having to guess a heading the guide already states.
        previous = (setup.guide.block(setup.index - 1)
                    if setup.index > 0 else None)
        last_hint = (f'route start ({previous.id}): {previous.text}'
                     if previous is not None else '')

        while True:
            _guard(setup, deadline)
            frame = setup.capture()
            fix = tracker.fix(frame)
            result['cycles'] += 1

            if fix is None:
                # A lost match is "unknown", never "did not move": stop walking
                # first, then look wider, and only then call it lost.
                if driver is not None:
                    driver.release_all()
                carried = ()
                lost += 1
                result['fix_misses'] += 1
                result['lost_releases'] += 1
                if lost >= 2:
                    fix = tracker.recover(frame)
                if fix is None and lost >= 4:
                    row({'op': 'lost', 'streak': lost})
                    result['stop'] = 'unknown'
                    break
                if fix is None:
                    row({'op': 'miss', 'streak': lost})
                    last_hint = 'position unknown: the mini-map did not match, so do not walk blind'
                    time.sleep(0.4)
                    continue
                row({'op': 'recovered', 'fix': fix.as_dict()})
            lost = 0

            result['fixes'] += 1
            place = tracker.progress(fix)
            lamp_px = tracker.distance(fix, STOP_LANDMARK)
            result['best_lamp_px'] = (round(lamp_px, 2) if result['best_lamp_px'] is None
                                      else round(min(result['best_lamp_px'], lamp_px), 2))
            hint = setup.position_text(fix) if setup.position_text else ''

            if lamp_px <= setup.stop_px:
                if driver: driver.release_all()
                from .p28_witness import inspect_native
                visual = inspect_native(frame)
                row({'op': 'lamp_check', 'fix': fix.as_dict(), 'visual': visual})
                if visual.get('visible') is not True:
                    result['stop'] = 'lamp_unverified'
                    break
                # Do not credit an image recorded while approaching. Recheck after
                # release, on a new image with its own position and object evidence.
                time.sleep(.15)
                _guard(setup, deadline)
                check_frame = setup.capture()
                check = tracker.fix(check_frame)
                if check is None:
                    result['stop'] = 'unknown'
                    break
                import math
                second_distance = tracker.distance(check, STOP_LANDMARK)
                second_visual = inspect_native(check_frame)
                if (second_distance > setup.stop_px or math.dist(fix.offset, check.offset) > 1
                        or second_visual.get('visible') is not True):
                    result['stop'] = 'lamp_unverified'
                    break
                result.update(stop='arrived' if driver else 'observed_only', arrived=driver is not None,
                              lamp_px=round(second_distance, 2), visual=second_visual,
                              fraction=place['fraction'], fix=check.as_dict())
                row({'op': 'arrive', 'fix': fix.as_dict(), 'lamp_px': round(lamp_px, 2)})
                break

            # Servo mode: the walker owns the keyboard, the policy is consulted
            # only when the character stops making progress.
            if setup.walker is not None:
                action = setup.walker.act(fix)
                row({'op': 'servo', **{k: v for k, v in action.items() if k != 'fix'}})
                if action['kind'] == 'blocked':
                    result['blocks'] = result.get('blocks', 0) + 1
                    reply = None
                    if setup.policy is not None and result['blocks'] <= setup.max_consults:
                        try:
                            reply = setup.policy(
                                frame, brief(setup.guide, setup.index, last=last_hint,
                                             hint=hint)
                                + '\nThe character cannot move forward: something is in '
                                  'the way. Return one action block that goes around it.')
                        except Exception as exc:
                            row({'op': 'policy_error', 'error': f'{type(exc).__name__}: {exc}'})
                    if reply is not None and reply.steps:
                        receipt = _execute_chunk(setup, reply, deadline)
                        row({'op': 'input', 'by': 'policy', **receipt})
                    else:
                        row({'op': 'detour', **setup.walker.detour()})
                last_travelled = place['travelled_px']
                continue

            # Did the last block actually move the character? Recorded every
            # round, not only when keys were carried: "I pressed W" and "I moved"
            # are separate questions and must stay separate in the trace.
            advance = (None if last_travelled is None
                       else round(place['travelled_px'] - last_travelled, 2))
            if carried:
                held = carried
                if advance is not None and advance < 0.4:
                    stalled += 1
                    driver.release_all()
                    carried = ()
                    result['stall_releases'] += 1
                    last_hint = (f'the last block held {",".join(held)} and the character '
                                 f'moved {advance:.2f} reference px: assume a wall or a rail '
                                 f'and go around it')
                elif time.monotonic() - carried_since > 6.0:
                    driver.release_all()
                    carried = ()
                    last_hint = 'held keys released after 6 s without a decision'
                else:
                    stalled = 0
            last_travelled = place['travelled_px']

            record = {'op': 'cycle', 'fix': fix.as_dict(), 'lamp_px': round(lamp_px, 2),
                      'fraction': place['fraction'], 'ahead': place['ahead'],
                      'advance_px': advance, 'stalled': stalled,
                      'held': list(driver.held) if driver else []}
            row(record)
            if setup.policy is None:
                log(f'[{number}] {place["fraction"] * 100:.0f}% lamp {lamp_px:.1f} px '
                    f'frame {fix.index}')
                time.sleep(0.8)
                continue

            try:
                text = brief(setup.guide, setup.index, last=last_hint, hint=hint)
                reply = None
                attempts = 0
                for attempt in range(setup.resamples + 1):
                    reply = setup.policy(frame, text if attempt == 0 else text + NUDGE)
                    attempts = attempt + 1
                    if reply.steps or reply.done:
                        break
                record_extra = {'attempts': attempts}
            except Exception as exc:            # transport, parse, timeout
                row({'op': 'policy_error', 'error': f'{type(exc).__name__}: {exc}'})
                result['stop'] = 'policy_error'
                break
            row({'op': 'policy', 'steps': len(reply.steps), 'done': reply.done,
                 **record_extra, 'note': reply.note[:200]})
            if reply.done:
                # A claim is not a measurement. Keep walking; three claims end it.
                result['claims_ignored'] += 1
                last_hint = (f'the model said it arrived, but the mini-map puts it '
                             f'{lamp_px:.1f} px from the brazier: not accepted')
                if result['claims_ignored'] >= 3:
                    result['stop'] = 'claimed_not_arrived'
                    break
                continue
            if not reply.steps:
                result['noop_cycles'] = result.get('noop_cycles', 0) + 1
                time.sleep(0.4)
                continue
            receipt = _execute_chunk(setup, reply, deadline)
            row({'op': 'input', **receipt})
            if driver is not None and driver.held:
                carried = tuple(driver.held)
                carried_since = time.monotonic()
    except TrialStop as stop:
        result['stop'] = stop.reason
    except Exception as exc:                     # never lose a trial to a crash
        result['stop'] = f'error:{type(exc).__name__}'
        result['error'] = str(exc)[:300]
    finally:
        if driver is not None:
            driver.release_all()
        ended = time.monotonic()
        try:
            frame = setup.capture()
            frame.save(out / f'stop-{number}.png')
            result['warm_at_stop'] = warm_fraction(frame)
            fix = tracker.fix(frame)
            if fix is not None:
                result['stop_fix'] = fix.as_dict()
                result['stop_lamp_px'] = round(tracker.distance(fix, STOP_LANDMARK), 2)
        except Exception as exc:
            result['stop_shot_error'] = f'{type(exc).__name__}: {exc}'
        if driver is not None:
            slice_ = driver.journal[journal_start:]
            keys = summarise(slice_, until=ended)
            # Relative windows, so a trace and a figure share one clock.
            for window in keys['windows']:
                window['t0'] = round(window['down'] - started, 2)
                window['t1'] = round((window['up'] if window['up'] is not None else ended)
                                     - started, 2)
            result['keys'] = keys
            result['walk_ms'] = walk_ms(slice_, until=ended)
        result['elapsed_s'] = round(ended - started, 1)
        result['trace'] = str(trace_path)
        if setup.walker is not None:
            result['turn_gain'] = (None if setup.walker.gain is None
                                   else round(setup.walker.gain, 4))
            result['turn_sign'] = setup.walker.sign
            result['turns'] = setup.walker.turns
            result['walks'] = setup.walker.walks
        row({'op': 'end', 'stop': result['stop'], 'elapsed_s': result['elapsed_s']})
        trace.close()
    return result


def summarise_trials(trials: list[dict]) -> dict:
    """The three numbers the acceptance asks for, plus what they rest on."""
    verdicts = {'arrived': 0, 'not_arrived': 0, 'unknown': 0}
    for trial in trials:
        stop = trial.get('stop', 'unknown')
        if stop == 'arrived':
            verdicts['arrived'] += 1
        elif stop in ('reset_failed', 'inactive', 'f8', 'preview', 'observed_only') or stop.startswith(('unknown', 'error')):
            verdicts['unknown'] += 1
        else:
            verdicts['not_arrived'] += 1
    walks = [t.get('walk_ms') or 0 for t in trials]
    motions = [t.get('movement_ms') for t in trials]
    return {'trials': len(trials), 'verdicts': verdicts,
            'movement_ms': motions,
            'movement_ms_total': round(sum(motions),1) if all(x is not None for x in motions) else None,
            'walk_ms': walks,
            'walk_ms_total': round(sum(walks), 1),
            'best_lamp_px': [t.get('best_lamp_px') for t in trials],
            'lost_releases': sum(t.get('lost_releases', 0) for t in trials),
            'stall_releases': sum(t.get('stall_releases', 0) for t in trials),
            'claims_ignored': sum(t.get('claims_ignored', 0) for t in trials),
            'stops': [t.get('stop') for t in trials]}


def add_arguments(p) -> None:
    p.add_argument('--target', type=WindowRef.parse, required=True,
                   help='PID:0xHWND from the windows command')
    p.add_argument('--route', type=Path,
                   default=Path('data/guides/snezhnaya-shrine-04.json'))
    p.add_argument('--track', type=Path,
                   default=Path('data/routes/snezhnaya-shrine-04.track.json'))
    p.add_argument('--block', default='b3-stairs', help='which block the policy is briefed on')
    p.add_argument('--trials', type=int, default=5)
    p.add_argument('--seconds', type=float, default=150.0, help='budget per trial')
    p.add_argument('--stop-px', type=float, default=3.0,
                   help='arrival radius around the brazier (default 3 reference px); visual proof also required')
    p.add_argument('--start-px', type=float, default=12.0,
                   help='how far from the statue a start may be and still count')
    p.add_argument('--base-url', default='http://127.0.0.1:18081/v1')
    p.add_argument('--model', default='GameScaling-9B-S3')
    p.add_argument('--api-key', default='')
    p.add_argument('--image-size', default='1280x720')
    p.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    p.add_argument('--delay', type=int, default=5, help='seconds to switch to the game')
    p.add_argument('--no-carry', action='store_true',
                   help='compatibility flag; lamp trials always release keys before observing')
    p.add_argument('--resamples', type=int, default=2,
                   help='re-ask the same frame this many times when the answer is empty')
    p.add_argument('--mode', choices=('response', 'path', 'model', 'servo'), default='response',
                   help='response = measured-key route follower (default); path = requires camera yaw; model = 9B picks every action block; servo = the walker holds the '
                        'keys and the 9B is consulted only when the character is blocked')
    p.add_argument('--profile', choices=('standard','tight','framing'), default='standard',
                   help='standard = first tested 2px parking plan; tight = 0.75px multi-view; framing = standard plus bounded part-guided camera inspection')
    p.add_argument('--reset', choices=('none', 'map', 'bgi'), default='none',
                   help='map = verify in-game ice statue panel and transfer; bgi = prepared BetterGI transfer')
    p.add_argument('--execute', action='store_true',
                   help='send input; without it this only localises and prints')


def _capture(target):
    return read_frame(target, native=True)


def command(a, parser) -> int:
    from .__main__ import _countdown

    if a.profile in ('tight','framing') and a.mode!='response':
        parser.error('nonstandard parking profiles require response mode')
    if a.reset != 'none' and not a.execute:
        parser.error('reset requires --execute; preview never sends input')
    if not (0 < a.stop_px <= 9 and 0 < a.start_px <= 12):
        parser.error('expected 0 < stop-px <= 9 and 0 < start-px <= 12')
    if a.execute and a.trials > 1 and a.reset == 'none' and a.mode in ('path','response'):
        parser.error('independent path trials require --reset map or --reset bgi (or use --trials 1)')
    if not 1 <= a.trials <= 20:
        parser.error('--trials must be 1-20')
    if not 10 <= a.seconds <= 600:
        parser.error('--seconds must be 10-600')
    try:
        width, height = (int(v) for v in a.image_size.lower().split('x'))
    except ValueError:
        parser.error('--image-size must look like 1280x720')
    try:
        guide = load_guide(a.route)
    except Exception as exc:
        parser.error(str(exc))
    try:
        track = Track.load(a.track)
        locator = track.locator()
    except (OSError, LocateError, ValueError) as exc:
        parser.error(f'cannot localise: {exc}')
    index = next((i for i, block in enumerate(guide.blocks) if block.id == a.block), None)
    if index is None:
        parser.error(f'no block {a.block} in {a.route}')

    desktop = WindowsDesktop()
    if not any(w.ref == a.target and w.title.strip() in ('原神', 'Genshin Impact')
               for w in desktop.windows()):
        parser.error('select the visible Genshin Impact game client (not the launcher)')

    driver = None
    if a.execute:
        driver = NativeInput(a.target, desktop)
        if not _countdown(driver, a.target, a.delay):
            return 130
        if not desktop.is_active(a.target):
            desktop.activate(a.target)
            time.sleep(0.4)

    tracker = Tracker(locator, track, grab=lambda: _capture(a.target))
    setup = Setup(guide=guide, index=index, tracker=tracker, driver=driver,
                  desktop=desktop if a.execute else None,
                  target=a.target if a.execute else None,
                  capture=lambda: _capture(a.target),
                  seconds=a.seconds, stop_px=a.stop_px, start_px=a.start_px,
                  carry=False, resamples=a.resamples, profile=a.profile,
                  position_text=Executor(track=tracker).position_text,
                  log=lambda line: print(line, flush=True))
    if a.execute and a.mode not in ('path','response'):
        setup.policy = ChatPolicy(RemoteConfig(base_url=a.base_url, model=a.model,
                                               api_key=a.api_key,
                                               image_size=(width, height),
                                               protocol='action'))
    if a.mode == 'servo' and a.execute:
        from .servo import Walker

        setup.walker = Walker(track, driver, landmark=STOP_LANDMARK)

    out = new_run(a.output_dir, 'lamp')
    trials = []
    started = time.monotonic()
    for number in range(1, a.trials + 1):
        print(f'--- trial {number}/{a.trials} ---', flush=True)
        if a.reset == 'map':
            from .p28_map_reset import reset as map_reset
            receipt = map_reset(setup, out, number)
            print(json.dumps({'reset': receipt}, ensure_ascii=True)[:600], flush=True)
            if not receipt['ok']:
                trials.append({'trial': number, 'stop': 'reset_failed', 'reset': receipt, 'arrived': False})
                break  # unverified UI: do not issue a second map-open/click
        if a.reset == 'bgi':
            from .bgi_reset import ResetError, reset as bgi_reset

            try:
                receipt = bgi_reset(desktop)
            except ResetError as exc:
                receipt = {'ok': False, 'reason': str(exc)}
            print(json.dumps({'reset': receipt}, ensure_ascii=False)[:400], flush=True)
            if not receipt.get('ok'):
                trials.append({'trial': number, 'stop': 'reset_failed',
                               'reset': receipt, 'arrived': False})
                break
            # The transfer script leaves the game in front; make sure of it and
            # let the load settle before the first mini-map reading.
            desktop.activate(a.target)
            time.sleep(1.2)
        if a.mode in ('path','response'):
            from .p28_run import run as run_path
            from .p28_response import ResponseFollower
            from functools import partial
            factory = partial(ResponseFollower, profile=a.profile) if a.mode=='response' else None
            trial = run_path(setup, number, out, follower_factory=factory)
        else:
            trial = run_trial(setup, number, out)
        if a.reset != 'none': trial['reset'] = receipt
        trials.append(trial)
        (out / f'trial-{number}.json').write_text(json.dumps(trial, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({k: trials[-1].get(k) for k in
                          ('trial', 'stop', 'arrived', 'best_lamp_px', 'walk_ms',
                           'cycles', 'elapsed_s')}, ensure_ascii=False), flush=True)
        if trial['stop'] in ('f8','inactive','unreleased_input') or trial['stop'].startswith('error:'):
            break
    report = {'route': guide.route_id, 'block': a.block, 'model': None if a.mode in ('path','response') else a.model,
              'mode': a.mode, 'profile': a.profile,
              'executed': bool(a.execute), 'carry': False,
              'stop_px': a.stop_px, 'seconds': a.seconds,
              'elapsed_s': round(time.monotonic() - started, 1),
              'summary': summarise_trials(trials), 'trials': trials}
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding='utf-8')
    summary = report['summary']
    print(json.dumps({'report': str(out / 'report.json'), 'verdicts': summary['verdicts'],
                      'walk_ms_total': summary['walk_ms_total']}, ensure_ascii=True))
    return 0 if not a.execute or (len(trials)==a.trials and summary['verdicts']['arrived']==a.trials) else 1
