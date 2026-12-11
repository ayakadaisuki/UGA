"""Opt-in integration check. Creates only UGA-owned windows and sends game controls.
Never run concurrently with another input loop. Cancel/focus tests must stop cleanly.
"""
import json
import multiprocessing as mp
from pathlib import Path
from threading import Event
from uga.lantern_runner import run
from uga.windows import WindowsDesktop


def main():
    output=Path('artifacts/desktop-safety'); results=[]
    desktop=WindowsDesktop()
    cancel=Event()
    def stop_at(row):
        if row['step']==4:cancel.set()
    r=run(output,7,cancelled=cancel.is_set,on_step=stop_at)
    released=not any(desktop.key_held(v) for v in (87,65,68,70,32,1))
    results.append(dict(case='cancel_after_three_inputs',reason=r['stop_reason'],inputs=sum(r['inputs'].values()),
                        keys_released=released,success=r['success'],report=r['report_path']))
    assert r['stop_reason']=='cancelled' and not r['success'] and sum(r['inputs'].values())==3 and released
    # Minimize the explicitly owned game at the fourth observation. The input
    # guard must refuse the fourth action and must never restore focus itself.
    def lose_focus(row):
        if row['step']==4:
            import ctypes
            candidates=[w for w in desktop.windows() if w.title.startswith('雾港来信 · UGA [')]
            assert len(candidates)==1
            ref=candidates[0].ref
            ctypes.windll.user32.ShowWindowAsync(ref.hwnd,6)
            from time import monotonic, sleep
            deadline=monotonic()+1
            while desktop.is_active(ref) and monotonic()<deadline:sleep(.01)
            assert not desktop.is_active(ref), 'test setup did not minimize the game'
    r=run(output,8,on_step=lose_focus)
    released=not any(desktop.key_held(v) for v in (87,65,68,70,32,1))
    results.append(dict(case='target_minimized',reason=r['stop_reason'],inputs=sum(r['inputs'].values()),
                        keys_released=released,success=r['success'],report=r['report_path']))
    assert r['stop_reason']=='target_inactive' and not r['success'] and sum(r['inputs'].values())==3 and released
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results))

if __name__=='__main__':
    mp.freeze_support()
    main()
