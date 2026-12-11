"""Fixed-profile, independently reset oasis dry runs. Never opens a chest."""
import argparse,json,hashlib,time
from pathlib import Path
from uga.session import new_run,read_frame
from uga.windows import WindowRef,WindowsDesktop
from uga.native import NativeInput
from uga.minimap import Locator
from uga.guide import load_guide
from uga.oasis_chest import ASSETS,ROOT
from uga.oasis_reset import reset
from scripts.oasis_chest_dry import BASE,GUIDE,trial


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',type=WindowRef.parse,required=True);p.add_argument('--trials',type=int,default=1,choices=range(1,6));p.add_argument('--execute',action='store_true',required=True);a=p.parse_args();r=a.target
    desk=WindowsDesktop()
    if not any(w.ref==r and w.title.strip() in ('原神','Genshin Impact') for w in desk.windows()):p.error('wrong window')
    d=NativeInput(r,desk);desk.activate(r);time.sleep(.35);cap=lambda:read_frame(r,native=True);g=load_guide(GUIDE);c=g.source['runtime']
    if c['allow_interact'] is not False or not 100<=c['walk_pulse_ms']<=650 or not 1<=c['max_walks']<=45:p.error('invalid movement budget')
    loc=Locator([BASE/'survey/default.png'],geometry=c['reference_geometry']);out=new_run(BASE/'batches','heldout');print(out,flush=True);rows=[]
    paths=[GUIDE,Path(__file__),ROOT/'scripts/oasis_chest_dry.py',ROOT/'uga/oasis_chest.py',ROOT/'uga/oasis_reset.py',BASE/'survey/default.png',*sorted(ASSETS.glob('*.png'))];(out/'frozen.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2),'utf8')
    try:
        for i in range(1,a.trials+1):
            folder=out/f'trial-{i}';folder.mkdir();rc=reset(d,cap,loc,c,folder);(folder/'reset.json').write_text(json.dumps(rc,indent=2),'utf8')
            if not rc['ok']: rows.append({'trial':i,'stop':'reset_failed','reason':rc.get('reason'),'arrived':False});break
            res=trial(r,d,cap,c,loc,folder);row={k:res.get(k) for k in ('arrived','stop','collected','sealed_rejected','rear_registered','walks','held_after','elapsed_s','proof_looks','prompt')};row['trial']=i;rows.append(row);print(row,flush=True)
            if 'focus' in row['stop'] or d.stop_requested() or not d.is_target_active():break
    finally:
        d.release_all();(out/'summary.json').write_text(json.dumps({'requested':a.trials,'rows':rows,'arrived':sum(bool(x['arrived']) for x in rows),'opened':0,'held_after':list(d.held)},ensure_ascii=False,indent=2),'utf8')
    return 0 if len(rows)==a.trials and all(row['arrived'] for row in rows) else 1

if __name__=='__main__':raise SystemExit(main())
