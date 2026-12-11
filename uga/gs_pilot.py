"""Official GameScaling action-block pilot for the Kaeya opening (one model, no guide).

This is the quarantine entry described in the 9B handover: the checkpoint's own
``X Y Z ; six groups`` block is the only thing that may move the character. The
admission gate forwards W/A/S/D, a model-requested V and a bounded relative
camera turn; every other key, any scroll, any conflicting axis and any stale or
unverifiable frame is rejected as a whole. There is no fallback action, no
program-selected ``V`` refresh and no rule-based camera sweep.

No external route text is given to the model: only the tracked task, the basic
keys and the fact that the game's native guidance exists.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from time import monotonic, sleep

from .gs_protocol import Chunk, MAX_LOOK
from .native import LOOK_LIMIT, NativeInput, build_plan
from .observation import describe_frame
from .planner import PlannerError
from .quest import GUIDE
from .quest_vision import inspect, kaeya_port_opening_dialogue, norm, privacy_frame, read_labels
from .session import _compare, new_run, read_frame
from .story_pilot import PORT_TALK_TASKS, entered_npc_dialogue
from .windows import WindowRef, WindowsDesktop

ALLOWED_KEYS = frozenset(('W', 'A', 'S', 'D', 'V'))
_AXIS_A = frozenset(('W', 'S'))
_AXIS_B = frozenset(('A', 'D'))
# Handing these to the game would move focus to the operating system instead.
_OS_KEYS = frozenset(('Alt', 'Tab', 'Caps', 'Pause'))


def admitted(chunk, *, max_look: int = MAX_LOOK, free: bool = False) -> str | None:
    """Return a rejection reason, or ``None`` when the whole block may be sent.

    A block is never trimmed: one denied token denies the block. ``V`` is the
    game's own quest overlay and is only pressed when the model asks for it.

    ``free`` opens the checkpoint's whole training vocabulary (F, Space, mouse
    buttons, scroll) for a separately labelled arm. OS-level keys stay blocked
    even then, because they would hand control to Windows rather than the game.
    """
    if not isinstance(chunk, Chunk):
        return 'not_a_chunk'
    if type(max_look) is not int or not 0 <= max_look <= LOOK_LIMIT:
        return 'invalid_look_limit'
    if free:
        if abs(chunk.dz) > 5:
            return 'scroll_out_of_bounds'
        if abs(chunk.dx) > max_look or abs(chunk.dy) > max_look:
            return 'look_exceeds_limit'
        for index, group in enumerate(chunk.steps):
            blocked = _OS_KEYS.intersection(group)
            if blocked:
                return f'group {index + 1}: os key {sorted(blocked)[0]}'
        return None
    if chunk.dz:
        return 'scroll_denied'
    if abs(chunk.dx) > max_look or abs(chunk.dy) > max_look:
        return 'look_exceeds_limit'
    for index, group in enumerate(chunk.steps):
        if not set(group) <= ALLOWED_KEYS:
            extra = sorted(set(group) - ALLOWED_KEYS)
            return f'group {index + 1}: denied key {extra[0]}'
        if len(_AXIS_A & set(group)) > 1 or len(_AXIS_B & set(group)) > 1:
            return f'group {index + 1}: conflicting axis'
    return None


def is_no_op(chunk) -> bool:
    return (not chunk.dx and not chunk.dy and not chunk.dz
            and not any(chunk.steps))


def _percentile(values, q: float):
    if not values:
        return None
    ordered = sorted(values)
    position = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return round(ordered[position], 1)


def pilot(target, run_dir, *, client, execute=False, steps=80, seconds=420,
          capture=None, verify_capture=None, observe=None, driver=None,
          cancelled=lambda: False, on_step=lambda row: None, on_frame=lambda img: None,
          pause=sleep, clock=monotonic, max_look: int = MAX_LOOK,
          no_op_limit: int = 12, prompt_version: str = 'default', free_keys: bool = False,
          continuous: bool = False, samples: int = 1, reasoning: bool = False,
          focus_wait: float = 0, image_size=None, history_len: int = 5):
    """One bounded run. Preview never constructs the input driver."""
    if not 1 <= steps <= 180 or not 1 <= seconds <= 1800:
        raise ValueError('budget: 1–180 decisions / 1–1800 seconds')
    if not 1 <= samples <= 8:
        raise ValueError('samples must be 1–8')
    if not 1 <= no_op_limit <= 60:
        raise ValueError('no_op_limit must be 1–60')
    guide = json.loads(GUIDE.read_text(encoding='utf-8'))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    native_capture = lambda ref: read_frame(ref, native=True)
    capture = capture or native_capture
    verify_capture = verify_capture or capture
    observed_labels: list = []

    def default_observe(img):
        observed_labels[:] = read_labels(img)
        return inspect(img, observed_labels, guide)

    observe = observe or default_observe
    report = dict(
        mode='live' if execute else 'preview', target=str(target), goal='kaeya_dialogue',
        checkpoint_note='9B-S3 quantized compatibility run (Q5_K_M), not the BF16 checkpoint',
        external_guide=False, program_v_refresh=False, prompt_version=prompt_version,
        decision_authority='official_action_block_only',
        key_policy='all_training_keys' if free_keys else 'wasd_and_model_v',
        acceptance_arm='free_keys' if free_keys else 'auto_trigger_only',
        movement_mode='continuous_hold' if continuous else 'tap_200ms',
        samples_per_observation=samples,
        reasoning_prefill=bool(reasoning),
        model_image_size=list(image_size) if image_size else 'native',
        history_len=history_len, inputs=0, decisions=0,
        proposed=0, parse_failures=0, rejected=0, dispatched=0, no_ops=0,
        model_selected_movement_inputs=0, verified_npc_dialogue=False, reached_npc=False,
        confirmed_ending=False, arrival_evidence=None, stop_reason='decision_budget',
        steps=[], transitions=[], run_dir=str(run_dir.resolve()))
    trace = run_dir / 'trace.jsonl'
    start = clock()
    last_img = None
    misses = 0
    no_ops = 0
    latencies: list[float] = []
    recent_move = None
    distance_state = {'task': None, 'accepted': None, 'raw': None}

    def observe_scene(img):
        tick = clock()
        try:
            scene = observe(img)
            if scene.kind == 'unknown':
                scene = kaeya_port_opening_dialogue(img, observed_labels) or scene
            distance_state['raw'] = scene.distance
            if scene.kind != 'world' or scene.text != distance_state['task']:
                distance_state.update(task=scene.text if scene.kind == 'world' else None, accepted=None)
            previous = distance_state['accepted']
            if scene.kind == 'world' and scene.distance is not None:
                if previous is not None and abs(scene.distance - previous) > 12:
                    return replace(scene, distance=None, vertical=None)
                distance_state['accepted'] = scene.distance
            return scene
        finally:
            timing['ocr_ms'] = timing.get('ocr_ms', 0.0) + (clock() - tick) * 1000

    def guard():
        if cancelled():
            raise RuntimeError('cancelled')
        if clock() - start >= seconds:
            raise RuntimeError('deadline')
        if execute and driver.stop_requested():
            raise RuntimeError('f8')
        if execute and not driver.is_target_active():
            raise RuntimeError('target_inactive')

    timing: dict = {}

    def view(capture_fn, *, retries=False):
        for attempt in range(6 if retries else 1):
            if attempt:
                pause(.45)
                guard()
            tick = clock()
            shot = capture_fn(target)
            report.setdefault('frame_size', list(shot.size))
            img = privacy_frame(shot)
            img.thumbnail((2560, 1440))
            if describe_frame(img)['quality'] == 'usable':
                timing['capture_ms'] = timing.get('capture_ms', 0.0) + (clock() - tick) * 1000
                timing['frame_retries'] = attempt
                return img
            timing['rejected_frames'] = timing.get('rejected_frames', 0) + 1
        timing['capture_ms'] = timing.get('capture_ms', 0.0) + (clock() - tick) * 1000
        raise RuntimeError('unusable_frame')

    def wait_focus():
        """Tolerate the operator reading a message: release, then wait for the
        bound window to come back. Never sends anything while another window is
        in front; the whole-run abort still applies once the wait runs out."""
        if not (execute and focus_wait > 0 and driver is not None):
            return
        if driver.is_target_active():
            return
        if continuous:
            driver.release_all()
        waited = 0.0
        while not driver.is_target_active():
            if cancelled() or clock() - start >= seconds or driver.stop_requested():
                raise RuntimeError('target_inactive')
            if waited >= focus_wait:
                raise RuntimeError('target_inactive')
            pause(.2)
            waited += .2
        report['focus_waits'] = report.get('focus_waits', 0) + 1

    def record(row):
        # Wall-clock and phase timings: the run is a real-time trial, so the
        # timeline has to be readable without re-deriving it from latencies.
        row['t_s'] = round(clock() - start, 2)
        row['at'] = datetime.now().astimezone().isoformat(timespec='seconds')
        row['capture_ms'] = round(timing.get('capture_ms', 0.0), 1)
        row['ocr_ms'] = round(timing.get('ocr_ms', 0.0), 1)
        if timing.get('frame_retries'):
            row['frame_retries'] = timing['frame_retries']
        if timing.get('rejected_frames'):
            row['rejected_frames'] = timing['rejected_frames']
        with trace.open('a', encoding='utf-8') as out:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
        on_step(dict(row))

    def verified_dialogue(scene):
        if scene.kind == 'kaeya_opening_cutscene':
            return True
        speaker, sep, line = scene.text.partition('|')
        return entered_npc_dialogue(scene) and bool(sep) and (
            norm(speaker) == '凯亚' or '凯亚' in norm(line))

    def release_hold(why, row):
        """Continuous mode keeps keys down across capture and inference, so every
        path that abandons the model's last movement must release them first."""
        if execute and driver is not None and continuous:
            driver.release_all()
            row['released'] = why

    try:
        if execute and driver is None:
            driver = NativeInput(target, WindowsDesktop())
        for index in range(1, steps + 1):
            timing.clear()
            wait_focus()
            guard()
            img = last_img = view(capture, retries=bool(recent_move))
            sc = observe_scene(img)
            guard()
            probes = 0
            held_into_probe = None
            if continuous and sc.kind != 'world' and execute and driver is not None:
                # The camera or a cutscene arrived while a key was still down.
                # Stop walking first, then only read.
                driver.release_all()
                held_into_probe = f'scene_{sc.kind}'
            if recent_move and sc.kind == 'unknown':
                img.save(run_dir / f'trigger-wait-{index:03}.png')
                while (sc.kind == 'unknown' and probes < 12
                       and clock() - recent_move[-1] < 18):
                    pause(.5)
                    guard()
                    img = last_img = view(capture, retries=True)
                    sc = observe_scene(img)
                    guard()
                    probes += 1
            ui = img.copy()
            ui.thumbnail((480, 270))
            on_frame(ui)
            row = dict(index=index, scene=sc.kind, text=sc.text, distance_m=sc.distance,
                       raw_distance_m=distance_state['raw'], npc=sc.npc)
            if probes:
                row['post_move_read_only_probes'] = probes
            if held_into_probe:
                row['released'] = held_into_probe
            report['steps'].append(row)
            if index == 1:
                img.save(run_dir / 'before.png')
            if sc.kind in ('unknown', 'options_unreadable'):
                img.save(run_dir / f'frame-{index:03}.png')
                if observed_labels:
                    row['ocr_labels'] = [{'text': l.text, 'box': l.box} for l in observed_labels]
            try:
                if verified_dialogue(sc):
                    if recent_move:
                        move_index, task_text, move_kind, pre_move, move_at = recent_move
                        verified = index - move_index <= 5 and clock() - move_at <= 20
                        before_name = f'pre-trigger-{move_index:03}.png'
                        after_name = f'transition-{index:03}.png'
                        pre_move.save(run_dir / before_name)
                        img.save(run_dir / after_name)
                        report['arrival_evidence'] = dict(
                            trigger=f'after_model_{move_kind}', movement_step=move_index,
                            pre_move_frame=before_name, pre_move_task=task_text,
                            dialogue_frame=after_name,
                            attribution_window_ok=bool(verified))
                        report['transitions'].append(dict(after_input=move_kind, before=task_text,
                                                          after=sc.text, scene=sc.kind))
                        report['verified_npc_dialogue'] = bool(verified)
                        report['stop_reason'] = ('npc_dialogue_verified' if verified
                                                 else 'auto_dialogue_needs_review')
                    else:
                        img.save(run_dir / f'transition-{index:03}.png')
                        report['stop_reason'] = 'dialogue_without_recent_movement'
                        report['verified_npc_dialogue'] = False
                    report['last_observation'] = dict(scene=sc.kind, distance_m=sc.distance,
                                                      text=sc.text, npc=sc.npc)
                    break
                if sc.kind != 'world' or sc.text not in PORT_TALK_TASKS:
                    if sc.kind in ('dialogue', 'options_unreadable'):
                        # The model's own key or click opened something; record
                        # who spoke, but never send another key from here.
                        report['stop_reason'] = 'model_started_dialogue'
                    elif sc.kind == 'world':
                        report['stop_reason'] = 'task_not_kaeya:' + (sc.text or 'none')
                    else:
                        report['stop_reason'] = 'unsupported_scene:' + sc.kind
                    report['last_observation'] = dict(scene=sc.kind, distance_m=sc.distance,
                                                      text=sc.text, npc=sc.npc)
                    break
                if sc.npc and not free_keys:
                    # An F prompt is evidence of proximity only; this run never
                    # presses F, so it cannot count as arrival.
                    fresh = view(verify_capture)
                    latest = observe_scene(fresh)
                    guard()
                    name = f'kaeya-prompt-{index:03}.png'
                    fresh.save(run_dir / name)
                    report['reached_npc'] = True
                    report['arrival_evidence'] = dict(prompt_frame=name, prompt_npc=latest.npc,
                                                      prompt_task=latest.text, dialogue_frame=None)
                    report['last_observation'] = dict(scene=latest.kind, distance_m=latest.distance,
                                                      text=latest.text, npc=latest.npc)
                    report['stop_reason'] = 'saw_interaction_prompt_without_opening'
                    break

                # --- the only place a model decision is produced -------------
                report['decisions'] += 1
                picks = []
                thoughts = []
                chosen = None
                for _ in range(samples):
                    picked = client.act(img)
                    report['proposed'] += 1
                    latencies.append(picked.latency_ms)
                    picks.append(picked)
                    thoughts.append(getattr(client, 'last_thought', None))
                    if (picked.chunk is not None
                            and admitted(picked.chunk, max_look=max_look, free=free_keys) is None
                            and not is_no_op(picked.chunk)):
                        chosen = picked
                        break
                # Nothing usable came back: keep the first reply so the ordinary
                # rejection / no-op accounting still applies to it.
                decision = chosen if chosen is not None else picks[0]
                row['samples'] = len(picks)
                row['latency_ms'] = round(decision.latency_ms, 1)
                # The model's own words for this step: every sampled block and any
                # sparse reasoning it volunteered. Local evidence only.
                row['sampled'] = [(p.chunk.history_text if p.chunk is not None else p.error)
                                  for p in picks]
                said = next((t for t in thoughts if t), None)
                if said:
                    row['thought'] = said[:400]
                if decision.chunk is None:
                    report['parse_failures'] += 1
                    row['rejected'] = decision.error or 'unparsed'
                    release_hold('unparsed', row)
                    misses += 1
                    if misses >= 3:
                        report['stop_reason'] = 'unparsable_actions'
                        break
                    pause(.3)
                    continue
                reason = admitted(decision.chunk, max_look=max_look, free=free_keys)
                row['action'] = decision.chunk.history_text
                if reason is not None:
                    report['rejected'] += 1
                    row['rejected'] = reason
                    release_hold('denied', row)
                    misses += 1
                    if misses >= 3:
                        report['stop_reason'] = 'denied_actions'
                        break
                    pause(.3)
                    continue
                if is_no_op(decision.chunk):
                    report['no_ops'] += 1
                    no_ops += 1
                    row['command'] = 'no_op'
                    release_hold('no_op', row)
                    misses += 1
                    if no_ops >= no_op_limit:
                        report['stop_reason'] = 'stalled_no_ops'
                        break
                    pause(.30)
                    continue
                if not execute:
                    report['stop_reason'] = 'preview'
                    row['command'] = 'would_send'
                    break
                # A key is only sent on a fresh frame of the bound window whose
                # task, distance and luma still match what the model saw.
                wait_focus()
                guard()
                checked_at = clock()
                fresh = view(verify_capture)
                latest = observe_scene(fresh)
                guard()
                if latest.kind == 'unknown':
                    # One transient OCR dropout is not permission to reuse the
                    # model's older frame, and it is not evidence that the scene
                    # changed either. Read the live window once more.
                    pause(.16)
                    guard()
                    fresh = view(verify_capture)
                    latest = observe_scene(fresh)
                    guard()
                    row['verification_recheck'] = True
                if clock() - checked_at > 4.5:
                    raise RuntimeError('verification_timeout')
                luma = _compare(img, fresh).get('mean_luma_delta', float('inf'))
                row['fresh_anchor'] = dict(scene=latest.kind, text=latest.text,
                                           distance_m=latest.distance, npc=latest.npc,
                                           luma_delta=None if luma == float('inf') else luma)
                if continuous:
                    # Keys are still down, so the fresh frame is a *moving*
                    # frame: the distance and the pixels legitimately differ.
                    # Only the identifiers that decide safety are compared.
                    ok = (latest.kind == 'world' and latest.text == sc.text
                          and (free_keys or not latest.npc))
                else:
                    ok = (latest.kind == 'world' and latest.text == sc.text
                          and (free_keys or not latest.npc)
                          and (latest.distance is None or sc.distance is None
                               or abs(latest.distance - sc.distance) <= 4)
                          and luma <= 18)
                if not ok:
                    row['waiting'] = 'fresh_anchor_changed'
                    misses += 1
                    if misses >= 3:
                        report['stop_reason'] = 'unstable_fresh_anchor'
                        break
                    continue
                held_now = driver.held if isinstance(getattr(driver, 'held', None), tuple) else ()
                plan = build_plan(decision.chunk, held_before=held_now if continuous else ())
                row['plan'] = dict(look=list(plan.look), wheel=plan.wheel,
                                   segments=[list(s.held) for s in plan.segments],
                                   blocked=list(plan.blocked))
                # continuous: leave the last slot's keys down so the character
                # keeps moving through the next capture and inference.
                row['input'] = driver.execute(plan, cancel_check=guard, carry=continuous)
                report['inputs'] += 1
                report['dispatched'] += 1
                row['sent'] = True
                client.remember(decision)
                misses = 0
                no_ops = 0
                moving = any(k in plan.keys for k in ('W', 'A', 'S', 'D'))
                pressing = any(k in plan.keys for k in
                               ('F', 'LB', 'RB', 'MB', 'Space', 'Enter', 'Esc')) or bool(plan.buttons)
                if moving:
                    report['model_selected_movement_inputs'] += 1
                    kind = 'movement'
                elif pressing:
                    kind = 'interaction'
                else:
                    kind = 'camera'
                recent_move = (index, latest.text, kind, fresh, clock())
                if pressing:
                    row['model_interaction'] = sorted(set(plan.keys) | set(plan.buttons))
                # Continuous mode is already walking; a long settle would only
                # add dead time to the next decision.
                pause(.05 if continuous else .32)
            finally:
                record(row)
        if execute and report['stop_reason'] not in ('npc_dialogue_verified',
                                                    'auto_dialogue_needs_review',
                                                    'saw_interaction_prompt_without_opening'):
            guard()
            last_img = view(capture)
            last = observe_scene(last_img)
            report['last_observation'] = dict(scene=last.kind, distance_m=last.distance,
                                              text=last.text, npc=last.npc)
    except (RuntimeError, ValueError, OSError, PlannerError, KeyboardInterrupt) as exc:
        report['stop_reason'] = str(exc)[:240] or type(exc).__name__
    finally:
        if execute and driver is not None:
            driver.release_all()
        if last_img is not None:
            last_img.save(run_dir / 'last-view.png')
        report['elapsed_s'] = round(clock() - start, 2)
        report['latency_ms'] = dict(p50=_percentile(latencies, .5), p95=_percentile(latencies, .95),
                                    samples=len(latencies))
        (run_dir / 'report.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


RULES = """You are playing Genshin Impact, a third-person open-world game. The camera sits behind the character; W walks in the direction the camera faces and the mouse turns the camera.

## What you see on screen
- The tracked quest is listed at the top left with its name and its distance in metres.
- The golden quest marker in the world and the tracker distance both point at the quest area.
- The character stands in the middle of the screen; pavement, stairs, docks and water are visible around it.

## Rules
- Your objective is to reach the quest area for "与凯亚对话". Walking into it starts the story automatically; pressing F is not required.
- Walking is the only way to close the distance. Standing still never completes the quest.
- Turn the camera first when the route ahead is not visible, then walk a short distance and look again.
- If the ground ahead is water, a cliff or a wall, change direction instead of walking into it.
- Pressing V shows the game's own quest guidance overlay. It is optional.
- Do not open menus, use items, jump, glide or fight."""

KEYS = (("W", "move forward"), ("A", "move left"), ("S", "move back"),
        ("D", "move right"), ("V", "show the native quest guide"))

# Free-keys arm: the checkpoint's whole practical binding set is offered, and
# the "do not open menus" rule is dropped because pressing them is the point.
FREE_RULES = RULES.replace(
    "- Do not open menus, use items, jump, glide or fight.",
    "- You may also use F to interact or pick up, LB to click the left mouse button, "
    "Space to jump, Shift to sprint, M to open the map and Esc to open the menu. "
    "Use them when they help the objective; dialogue and menu screens are not the goal.")

FREE_KEYS = KEYS + (("F", "interact / pick up"), ("Space", "jump"), ("Shift", "sprint"),
                    ("M", "open the map"), ("Esc", "open the menu"),
                    ("LB", "left mouse click / attack"))


def add_arguments(p):
    from pathlib import Path as _Path
    p.add_argument('--target', type=WindowRef.parse, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--steps', type=int, default=80)
    p.add_argument('--seconds', type=int, default=420)
    p.add_argument('--delay', type=int, choices=range(16), default=3)
    p.add_argument('--focus-once', action='store_true',
                   help='request foreground once at startup, never refocus after loss')
    p.add_argument('--output-dir', type=_Path, default=_Path('artifacts'))
    p.add_argument('--model', default='GameScaling-9B-S3')
    p.add_argument('--base-url', default='http://127.0.0.1:18081/v1')
    p.add_argument('--no-op-limit', type=int, default=12)
    p.add_argument('--strict-keys', action='store_true',
                   help='quarantine arm: only W/A/S/D, a model-requested V and a small '
                        'camera turn; everything else is denied (default: whole key set)')
    p.add_argument('--tap-keys', action='store_true',
                   help='release the keys after each 200 ms block instead of holding them '
                        'through capture and inference (default: continuous hold)')
    p.add_argument('--free-keys', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--samples', type=int, default=1, metavar='N',
                   help='ask the same frame up to N times and keep the first admissible '
                        'non-no-op block (1 = the plain single-sample protocol)')
    p.add_argument('--reasoning', action='store_true',
                   help='prefill "<think>" so the checkpoint uses the sparse reasoning it was '
                        'SFT-trained for, instead of the empty think block (default)')
    p.add_argument('--focus-wait', type=float, default=0, metavar='SECONDS',
                   help='release and wait up to this long for the bound window to return to the '
                        'foreground instead of aborting the run (0 = abort immediately)')
    p.add_argument('--image-size', metavar='WxH',
                   help='downscale frames before they are sent (e.g. 1280x720); the native '
                        'size costs ~3x the vision prefill')
    p.add_argument('--history', type=int, default=5, metavar='N',
                   help='past frame/action pairs kept in context, 0–5 (default 5)')


def command(a, parser):
    from .__main__ import _countdown
    from .gs_client import GameScalingClient, build_system_prompt
    if a.focus_once and not a.execute:
        parser.error('--focus-once requires --execute')
    if not 1 <= a.steps <= 180 or not 1 <= a.seconds <= 1800:
        parser.error('invalid decision / time budget')
    if not 0 <= a.history <= 5:
        parser.error('--history must be 0–5')
    size = None
    if a.image_size:
        try:
            width, height = (int(v) for v in a.image_size.lower().split('x'))
        except ValueError:
            parser.error('--image-size must look like 1280x720')
        if not (256 <= width <= 3840 and 144 <= height <= 2160):
            parser.error('--image-size out of bounds')
        size = (width, height)
    desktop = WindowsDesktop()
    if not any(w.ref == a.target and w.title.strip() in ('原神', 'Genshin Impact')
               for w in desktop.windows()):
        parser.error('select the visible Genshin Impact game client (not launcher)')
    driver = None
    if a.execute:
        driver = NativeInput(a.target, desktop)
        if not _countdown(driver, a.target, a.delay):
            return 130
        if a.focus_once and not desktop.is_active(a.target):
            desktop.activate(a.target)
    out = new_run(a.output_dir, 'official9b')
    free_keys = not a.strict_keys
    continuous = not a.tap_keys
    if free_keys:
        prompt = build_system_prompt('Genshin Impact', rules=FREE_RULES,
                                     key_bindings=FREE_KEYS, mouse_aim=True)
        version = 'free-keys-v2'
    else:
        prompt = build_system_prompt('Genshin Impact', rules=RULES, key_bindings=KEYS,
                                     mouse_aim=True)
        version = 'wasd-v-only-v1'
    (out / 'system-prompt.txt').write_text(prompt, encoding='utf-8')
    client = GameScalingClient(prompt, base_url=a.base_url, model=a.model, history_len=a.history,
                               image_size=size, reasoning=a.reasoning, temperature=1.0,
                               max_tokens=1024 if a.reasoning else 256, timeout_s=120,
                               keep_thought=True)
    if a.reasoning:
        version += '+think'
    r = pilot(a.target, out, client=client, execute=a.execute, steps=a.steps,
              seconds=a.seconds, driver=driver, no_op_limit=a.no_op_limit,
              free_keys=free_keys, prompt_version=version, continuous=continuous,
              samples=a.samples, reasoning=a.reasoning, focus_wait=a.focus_wait,
              image_size=size, history_len=a.history,
              max_look=LOOK_LIMIT if free_keys else MAX_LOOK)
    print(json.dumps({'report': str(out / 'report.json'), 'decisions': r['decisions'],
                      'inputs': r['inputs'], 'stop_reason': r['stop_reason'],
                      'verified_npc_dialogue': r.get('verified_npc_dialogue', False)},
                     ensure_ascii=True))
    return 0 if r.get('verified_npc_dialogue') else 1
