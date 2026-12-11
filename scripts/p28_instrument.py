"""Instrument-only P28 pilot: no arrival can be reported. Use the lamp CLI for acceptance."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from uga.session import new_run, read_frame
from uga.windows import WindowRef, WindowsDesktop
from uga.native import NativeInput
from uga.minimap import Track, Tracker
from uga.p28_map_reset import reset
from uga.p28_response import ResponseFollower
from uga.p28_run import run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', required=True, type=WindowRef.parse)
    p.add_argument('--execute', action='store_true', required=True)
    a=p.parse_args(); desk=WindowsDesktop(); r=a.target
    if not any(w.ref==r and w.title.strip() in ('原神','Genshin Impact') for w in desk.windows()):
        p.error('expected visible Genshin client')
    d=NativeInput(r,desk); desk.activate(r)
    tr=Track.load('data/routes/snezhnaya-shrine-04.track.json'); c=lambda:read_frame(r,native=True)
    s=SimpleNamespace(capture=c,tracker=Tracker(tr.locator(),tr,grab=c),driver=d,seconds=85,start_px=8,stop_px=3)
    out=new_run(Path('artifacts/p28-navigation/pilot'),'move'); print(out,flush=True)
    receipt=reset(s,out,1); print('reset',receipt['ok'],receipt.get('reason'),flush=True)
    if not receipt['ok']:
        (out/'pilot.json').write_text(json.dumps({'reset':receipt},indent=2),'utf8'); return 1
    count=0
    def no_verdict(im):
        nonlocal count
        count+=1; im.save(out/f'inspection-{count}.jpg',quality=94)
        return {'visible':False,'reason':'instrumentation_only_no_arrival_possible'}
    res=run(s,1,out,follower_factory=ResponseFollower,lamp=no_verdict); res['reset']=receipt
    print({k:res.get(k) for k in ('stop','error','best_lamp_px','cycles','held_after')},flush=True)
    (out/'pilot.json').write_text(json.dumps(res,indent=2),'utf8'); return 0


if __name__=='__main__':
    raise SystemExit(main())
