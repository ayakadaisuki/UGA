"""GameScaling on a calibrated Windows game: preview by default; opt-in guarded execution.

This deliberately projects a single unambiguous intent to a stock UGA action,
not a six-bin native keyboard driver. Use gs_gameworld for six-bin rollouts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .gs_client import GameScalingClient, build_system_prompt
from .gs_protocol import check_movement
from .inspection import UiProfile
from .session import new_run, read_frame
from .windows import WindowRef

MOVE = {'W':'move_forward','S':'move_backward','A':'move_left','D':'move_right','Space':'jump'}
# These are selectors for calibrated button IDs, NOT raw number-key inputs.
INSPECT = {'Esc':('open_menu','close_panel'), 'one':('click_events',), 'two':('click_characters',),
           'three':('click_event_row',), 'four':('click_talents',)}


def choose(mode, chunk, candidates):
    allowed = {x['id'] for x in candidates}
    keys = {k for group in chunk.steps for k in group}
    if not keys and not any(chunk.mouse):
        return 'wait'
    if mode == 'walk':
        check_movement(chunk)
    if len(keys)>1 or any(chunk.mouse) and keys:
        raise ValueError('mixed_controls')
    if not keys:
        if mode != 'walk' or chunk.dy or chunk.dz:
            raise ValueError('unsupported_look')
        choices = ('look_left' if chunk.dx < 0 else 'look_right',)
    else:
        starts = sum(bool(g) and (i == 0 or not chunk.steps[i-1]) for i,g in enumerate(chunk.steps))
        if starts != 1 or any(chunk.mouse):
            raise ValueError('not_one_press')
        key = next(iter(keys))
        choices = (MOVE.get(key),) if mode == 'walk' else INSPECT.get(key, ())
    hits = [action for action in choices if action in allowed]
    if len(hits) != 1:
        raise ValueError('no_fresh_binding')
    return hits[0]


def bindings(mode, candidates):
    opts = {c['id']:c['description'] for c in candidates}
    mapping = {k:(v,) for k,v in MOVE.items()} if mode == 'walk' else INSPECT
    return {k:opts[a] for k,acts in mapping.items() for a in acts if a in opts}


def main():
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--frame', type=Path, help='offline replay of a saved client-area image')
    src.add_argument('--target',type=WindowRef.parse,help='specific PID:0xHWND from uga windows')
    p.add_argument('--profile',type=Path,required=True,help='trusted calibration manifest for the current game/version')
    p.add_argument('--mode',choices=['walk','inspect'],default='walk')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--seconds',type=int,default=30)
    p.add_argument('--delay',type=int,choices=range(31),default=5)
    p.add_argument('--base-url',default='http://127.0.0.1:18080/v1')
    p.add_argument('--model',default='GameScaling-2B-S3')
    p.add_argument('--output-dir',type=Path,default=Path('artifacts'))
    a=p.parse_args()
    if a.execute and not a.target: p.error('--execute requires --target; a saved frame can never drive input')
    from .explore import MAX_SECONDS, explore
    if not 1 <= a.seconds <= MAX_SECONDS: p.error(f'--seconds must be 1–{MAX_SECONDS}')
    profile=UiProfile(a.profile)
    run=new_run(a.output_dir,'gs-window')
    print(run, flush=True)
    goal = ('Walk on safe open ground. Choose one direction at a time. No sprint, combat or interaction.' if a.mode=='walk' else
            'Browse currently available read-only pages. Use the virtual selector bindings below, not mouse buttons. No purchases, rewards or configuration.')

    def propose(frame, options, timeout=8):
        # No speculative action history: at this boundary an OS delivery has not occurred.
        prompt=build_system_prompt('calibrated open-world game',rules=goal+' Only one control per block; wait if unclear.',
                                   key_bindings=bindings(a.mode,options),mouse_aim=a.mode=='walk' and any(o['id']=='look_left' for o in options))
        client=GameScalingClient(prompt,base_url=a.base_url,model=a.model,history_len=0,reasoning=False,
                                 image_size=(854,480),temperature=.2,max_tokens=160,timeout_s=min(timeout,8))
        reply=client.act(frame)
        trace={'latency_ms':round(reply.latency_ms,1),'finish_reason':reply.finish_reason,'proposal':None,'status':'rejected'}
        try:
            if reply.chunk is None: raise ValueError(reply.error or 'no_complete_action')
            trace['proposal']=reply.chunk.history_text
            selected=choose(a.mode,reply.chunk,options)
            trace.update(status='projected', action_id=selected)
            return {'action_id':selected}
        except ValueError as e:
            trace['reason']=str(e)
            # A refusal stops live exploration. Never substitute a different input.
            raise
        finally:
            with (run/'proposals.jsonl').open('a',encoding='utf-8') as log:
                log.write(json.dumps(trace)+'\n')

    if not a.execute:
        if a.frame:
            with Image.open(a.frame) as im: frame=im.convert('RGB')
        else: frame=read_frame(a.target)
        state=profile.state(frame); options=profile.candidates(frame)
        report={'mode':'preview','scene':state,'available':options,'sent':False,'confirmed':False}
        if state=='unknown': report['reason']='unrecognized_ui'
        else:
            try: report['proposal']=propose(profile.model_frame(frame),options)
            except ValueError as exc: report['rejection']=str(exc)
        (run/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report)); return 0
    from .__main__ import _countdown
    from .actions import Controls
    from .movement import MovementController
    from .windows import WindowsDesktop, WindowsKeyboard
    keyboard=WindowsKeyboard(a.target,WindowsDesktop())
    if not _countdown(keyboard,a.target,a.delay): return 130
    controls=Controls(move_ms=180)
    result=explore(a.target,run,controls,executor=MovementController(keyboard,controls.layout),planner=propose,
                   ui_profile=profile,seconds=a.seconds,max_frame_age_s=3,spread_requests=True)
    print(json.dumps({k:result[k] for k in ('inputs_sent','discarded','stop_reason')}))
    return 0 if result['stop_reason']=='deadline' else 1


if __name__ == '__main__':
    raise SystemExit(main())
