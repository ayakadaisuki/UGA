"""Restricted controller for the P28 statue->lamp trial. No model chunks, no F.

An observation owns its image: map, camera and lamp are measured on that image.
No key is held while capturing or measuring. Two stopped observations, each
with a near fix AND a visible brazier, are required for a successful trial.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

from .keylog import summarise, walk_ms as union_ms


class Halt(RuntimeError):
    pass


def dispatch(driver, action, guard, *, clock=time.monotonic, sleep=time.sleep):
    """Last-line input allowlist: one short WASD chord or one horizontal turn. No carry."""
    try:
        guard()
        if action['kind'] == 'turn':
            dx = action.get('dx')
            if type(dx) is not int or not 0 < abs(dx) <= 900:
                raise Halt('invalid_command')
            driver.apply_look(dx, 0)
        elif action['kind'] == 'walk':
            ms = action.get('walk_ms')
            if type(ms) is not int or not 0 < ms <= 800 or action.get('dx', 0):
                raise Halt('invalid_command')
            keys = action.get('keys', ['W'])
            if (not isinstance(keys, list) or any(k not in ('W','A','S','D') for k in keys)
                    or ''.join(keys) not in ('W','A','S','D','WA','WD','SA','SD')):
                raise Halt('invalid_command')
            for key in keys:
                driver.press(key)
            end = clock() + ms/1000
            while (left := end-clock()) > 0:
                guard()
                sleep(min(left, .025))
        else:
            raise Halt('invalid_command')
    finally:
        driver.release_all()


def run(setup, number: int, out: Path, *, follower_factory=None, heading=None, lamp=None, framing=None,
        clock=time.monotonic, sleep=time.sleep, max_age_s=1.8):
    if follower_factory is None:
        from .p28_follower import Follower as follower_factory
    driver, tracker = setup.driver, setup.tracker
    started = clock(); journal_start = len(driver.journal) if driver else 0
    end = started + setup.seconds
    result = {'trial':number, 'executed':driver is not None, 'stop':'unknown', 'arrived':False,
              'start_ok':False, 'cycles':0, 'fix_misses':0, 'lost_releases':0, 'best_lamp_px':None}
    out.mkdir(parents=True, exist_ok=True)
    trace = out / f'trace-{number}.jsonl'
    last_frame = None
    def guard():
        if driver and driver.stop_requested(): raise Halt('f8')
        if driver and not driver.is_target_active(): raise Halt('inactive')
        if clock() >= end: raise Halt('budget')
    with trace.open('w', encoding='utf-8', buffering=1) as fp:
        def log(**row):
            fp.write(json.dumps({'t_s':round(clock()-started,3), **row}, ensure_ascii=False)+'\n')
        try:
            guard(); tracker.reset()
            anchor = tracker.anchor(samples=3, landmark='statue', limit_px=setup.start_px)
            result.update(start=anchor, start_ok=anchor['ok']); log(op='anchor', **anchor)
            if not anchor['ok']: raise Halt('unknown_start')
            follower = follower_factory(tracker.track)
            wants_heading = getattr(follower, 'needs_heading', True) is not False
            if heading is None and wants_heading:
                from .p28_heading import measure_heading as heading
            if heading is None:
                heading = lambda frame, **kwargs: {'deg':None,'source':'not_used_fixed_camera'}
            tight = getattr(setup, 'profile', 'standard') == 'tight'
            if lamp is None:
                from functools import partial
                from .p28_witness import inspect_native
                lamp = partial(inspect_native, multiview=tight)
            misses = 0; previous_candidate = None
            scan_steps = iter(([(0,250)] + [(500,0)]*15 + [(0,350)] + [(500,0)]*15) if tight else
                              ([(0,260),(-550,0)] + [(900,0)]*9 + [(0,400)] + [(700,0)]*8))
            inspecting = False
            guided_total = guided_streak = 0
            if getattr(setup,'profile','standard')=='framing' and framing is None:
                from .p28_framing import suggest as framing
            while True:
                guard()
                if driver and driver.held: raise Halt('unreleased_input')
                began = clock(); frame = last_frame = setup.capture(); fix = tracker.fix(frame)
                result['cycles'] += 1
                if result['cycles']==1: frame.save(out/f'start-{number}.png')
                guard()
                if fix is None or clock()-began > max_age_s:
                    if driver: driver.release_all()
                    previous_candidate = None; misses += 1
                    result['fix_misses'] += 1; result['lost_releases'] += int(driver is not None)
                    log(op='hold', reason='unknown_fix' if fix is None else 'stale_frame', age_s=round(clock()-began,3), held=[])
                    if misses>=3: raise Halt('unknown_position')
                    continue
                dist = tracker.distance(fix, 'lamp'); result['best_lamp_px'] = round(min(dist,result['best_lamp_px'] if result['best_lamp_px'] is not None else dist),2)
                head = heading(frame, rotation_deg=fix.rotation_deg)
                evidence = lamp(frame) if dist <= setup.stop_px else {'visible':False,'reason':'outside_radius'}
                seen = clock(); age = seen-began
                log(op='observe', fix=fix.with_age(age).as_dict(), heading=head, lamp_px=round(dist,2), lamp=evidence, held=[])
                if age > max_age_s:
                    previous_candidate = None; misses+=1
                    if driver: driver.release_all()
                    log(op='hold',reason='stale_vision',age_s=round(age,3))
                    if misses>=3: raise Halt('unknown_stale')
                    continue
                guard()
                if dist<=setup.stop_px and evidence.get('visible') is True:
                    if driver: driver.release_all()
                    path = out/f'candidate-{number}-{result["cycles"]}.png'; frame.save(path)
                    if previous_candidate is not None and math.dist(previous_candidate[0],fix.offset)<=1.0:
                        result.update(arrived=bool(driver), stop='arrived' if driver else 'observed_only',
                                      lamp_px=round(dist,2), visual=evidence, proof_frames=[previous_candidate[1],path.name]); break
                    previous_candidate = (fix.offset,path.name); log(op='hold',reason='confirm_stopped'); sleep(.15); continue
                previous_candidate = None
                if wants_heading and head.get('deg') is None:
                    misses+=1
                    if driver: driver.release_all()
                    log(op='hold',reason='unknown_heading',streak=misses)
                    if misses>=3: raise Halt('unknown_heading')
                    continue
                misses = 0
                action = follower.step(fix.offset, head['deg']); log(op='decision', **action)
                if action['kind']=='stop' or inspecting:
                    # Inspection may start inside the follower's 3px along / 2.5px
                    # cross corridor, even when Euclidean distance still exceeds
                    # the stricter success radius. In that case it cannot pass.
                    # Once the endpoint is reached, inspect in place; no more W.
                    if dist > setup.stop_px or not (inspecting or action.get('inspect')):
                        raise Halt(str(action.get('reason') or 'follower_stopped'))
                    inspecting = True
                    if not driver: raise Halt('lamp_unverified')
                    hint = None
                    if framing is not None and guided_total<6 and guided_streak<2:
                        hint = framing(frame)
                    orient = None
                    if isinstance(hint, dict):
                        dx, dy = hint.get('dx'), hint.get('dy')
                        if type(dx) is int and type(dy) is int and abs(dx)<=400 and abs(dy)<=350 and (dx or dy):
                            orient=(dx,dy); guided_total+=1; guided_streak+=1
                    if orient is None:
                        guided_streak=0; orient=next(scan_steps,None)
                    if orient is None: raise Halt('lamp_unverified')
                    if clock()-began>max_age_s: raise Halt('unknown_stale')
                    guard()
                    driver.apply_look(*orient)
                    log(op='inspect', source='partial_for_look_only' if guided_streak else 'scan', dx=orient[0],dy=orient[1],held_after=list(driver.held))
                    sleep(.25)
                    continue
                if not driver: raise Halt('preview')
                guard()
                if clock()-began>max_age_s: raise Halt('unknown_stale')
                dispatch(driver,action,guard,clock=clock,sleep=sleep)
                log(op='input',kind=action['kind'],keys=action.get('keys', ['W'] if action['kind']=='walk' else []),held_after=list(driver.held)); sleep(.18)
        except Halt as exc:
            result['stop']=str(exc)
        except Exception as exc:
            result.update(stop='error:'+type(exc).__name__, error=str(exc)[:400])
        finally:
            if driver: driver.release_all()
            if result['arrived'] and last_frame is not None:
                last_frame.save(out/f'stop-{number}.png')  # the second, stopped proof frame
            elif not driver or (driver.is_target_active() and not driver.stop_requested()):
                try:
                    stopped = setup.capture()  # not the pre-input frame from the preceding cycle
                    stopped.save(out/f'stop-{number}.png')
                    final_fix = tracker.fix(stopped)
                    if final_fix is not None:
                        result['stop_fix'] = final_fix.as_dict()
                        result['stop_lamp_px'] = round(tracker.distance(final_fix, 'lamp'), 2)
                except Exception as exc:
                    result['stop_capture_error'] = str(exc)[:180]
            elif last_frame is not None:
                last_frame.save(out/f'last-observation-{number}.png')
            events = driver.journal[journal_start:] if driver else []
            keys = summarise(events, until=clock())
            result.update(keys=keys, walk_ms=keys['walk_ms'],
                          movement_ms=union_ms(events, keys=('W','A','S','D'), until=clock()),
                          elapsed_s=round(clock()-started,2), trace=trace.name,
                          held_after=list(driver.held) if driver else [])
            log(op='end', stop=result['stop'],held_after=result['held_after'])
    return result
