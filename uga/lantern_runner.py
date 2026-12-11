"""Independent-window local story harness. Only the newly spawned game may receive input.
Game verdict is read AFTER the visual loop and is never passed to the policy.
"""
from __future__ import annotations
from collections import Counter
from hashlib import blake2s
import json
import multiprocessing as mp
from pathlib import Path
from secrets import token_hex
from time import monotonic, sleep
from PIL import Image
from . import lantern_hud as h
from .lantern_policy import Policy
from .session import new_run


def capture_worker(ref, pipe):
    from .observation import capture_window
    try:
        while pipe.recv():
            im=capture_window(ref)
            if im.size!=h.SIZE: raise ValueError(f'unsupported_client_size:{im.size}')
            pipe.send_bytes(im.tobytes())
    except (EOFError, BrokenPipeError, OSError, RuntimeError, ValueError):
        pass
    finally:pipe.close()


def verified(report, witness):
    expected=['pilot_met','seal_received','keeper_met','seal_matched','beacon_lit']
    return (report['stop_reason']=='ending_card_visible' and witness.get('success') is True and
            witness.get('events')==expected and report['observed_memory'] is not None and
            report['observed_memory']==witness.get('signal') and witness.get('inputs')==report['inputs'])


def run(output_dir, seed=7, *, cancelled=lambda:False, on_step=lambda row:None,
        on_frame=lambda im:None, max_steps=280, seconds=120):
    from .lantern_window import play_window
    from .native import NativeInput
    from .windows import WindowsDesktop
    if not (1<=max_steps<=500 and 1<=seconds<=300): raise ValueError('invalid step/time budget')
    out=new_run(Path(output_dir),'lantern'); witness_path=out/'game-verdict.json'
    title='雾港来信 · UGA ['+token_hex(4)+']'; ctx=mp.get_context('spawn'); stop=ctx.Event()
    p=ctx.Process(target=play_window,args=(title,seed,str(witness_path),stop),daemon=True)
    report=dict(mode='owned_desktop_game',game='Lantern Post',commercial_game=False,seed=seed,
                policy='visible_minimap_bfs_and_remembered_dialogue_seal',capture='Win32 PrintWindow / client only',
                driver='Windows foreground keyboard and mouse',success=False,inputs={},steps=0,
                stop_reason='step_budget',observed_memory=None,report_path=str(out/'report.json'))
    desktop=WindowsDesktop(); ref=driver=reader=channel=peer=None;last=None;frames=[];counts=Counter();start=monotonic()
    def guard(require_focus=True):
        if cancelled(): raise RuntimeError('cancelled')
        if desktop.key_held(0x77): raise RuntimeError('f8')
        if monotonic()-start>=seconds: raise RuntimeError('deadline')
        if p.pid and not p.is_alive(): raise RuntimeError('game_closed')
        if require_focus and not desktop.is_active(ref): raise RuntimeError('target_inactive')
    def capture():
        channel.send(True)
        if not channel.poll(2): raise RuntimeError('capture_timeout')
        raw=channel.recv_bytes(h.SIZE[0]*h.SIZE[1]*3)
        img=Image.frombytes('RGB',h.SIZE,raw);return img,blake2s(raw,digest_size=12).hexdigest()
    try:
        p.start()
        while monotonic()-start<12:
            guard(False)
            found=[w.ref for w in desktop.windows() if w.ref.pid==p.pid and w.title==title]
            if len(found)==1: ref=found[0];break
            sleep(.05)
        if ref is None: raise RuntimeError('owned_window_not_found')
        report['target']=str(ref)
        if not desktop.is_active(ref): desktop.activate(ref)  # single initial focus, never re-acquire
        guard();driver=NativeInput(ref,desktop)
        channel,peer=ctx.Pipe();reader=ctx.Process(target=capture_worker,args=(ref,peer),daemon=True)
        reader.start();peer.close();peer=None
        policy=Policy(); previous=None
        with (out/'trace.jsonl').open('w',encoding='utf-8') as trace:
            for n in range(1,max_steps+1):
                guard();last,digest=capture()
                # A tap may arrive before the game repaints. Wait for a different
                # capture instead of blindly issuing the same input a second time.
                until=monotonic()+1.2
                while digest==previous and monotonic()<until:
                    guard();sleep(.035);last,digest=capture()
                if digest==previous: raise RuntimeError('no_visible_response')
                guard(); d=policy.decide(last); state=d['state']; report['steps']=n
                report['observed_memory']=policy.memory
                row={'step':n,'screen':digest,**d}; trace.write(json.dumps(row,ensure_ascii=False)+'\n');trace.flush();on_step(row)
                frame=last.resize((480,270),Image.Resampling.LANCZOS);on_frame(frame)
                if n%2 or state!='navigate':frames.append(frame)
                if n==1 or state!='navigate':last.save(out/f'{n:03}-{state}.png')
                if state in ('unknown','ending','failed'):report['stop_reason']=d['reason'];break
                guard()
                if any(desktop.key_held(v) for v in (0x10,0x11,0x12,0x5b,0x5c,0x01)):
                    raise RuntimeError('user_modifier_or_mouse_down')
                if 'click' in d:
                    l,t,r,b=h.OPTIONS[d['click']];driver.click_at((l+r)/2/(h.SIZE[0]-1),(t+b)/2/(h.SIZE[1]-1));counts['left_click']+=1
                else:
                    key=d['key']
                    if key not in ('W','A','D','F','Space'):raise RuntimeError('unsupported_input')
                    if desktop.key_held(32 if key=='Space' else ord(key)):raise RuntimeError('input_busy')
                    driver.press(key)
                    try:sleep(.035)
                    finally:driver.release(key)
                    counts[key.lower()]+=1
                previous=digest;sleep(.075)
    except (ValueError,OSError,EOFError,RuntimeError,KeyboardInterrupt) as exc:
        report['stop_reason']=str(exc)[:200] or type(exc).__name__
    finally:
        if driver is not None:driver.release_all()
        if channel is not None: channel.close()
        if peer is not None: peer.close()
        stop.set()
        for proc in (reader,p):
            if proc is not None and proc.pid is not None:
                proc.join(2)
                if proc.is_alive():proc.terminate();proc.join(2)
        report.update(inputs=dict(counts),elapsed_s=round(monotonic()-start,2))
        if witness_path.is_file():
            witness=json.loads(witness_path.read_text(encoding='utf-8'))
            report['success']=verified(report,witness); report['verified_events']=witness['events']
            if not report['success'] and report['stop_reason']=='ending_card_visible':report['stop_reason']='game_evidence_mismatch'
        if last is not None:last.save(out/'final.png')
        if frames:frames[0].save(out/'replay.gif',save_all=True,append_images=frames[1:],duration=220,loop=0)
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report
