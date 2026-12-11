"""Local evidence acquisition. No F/combat. Movement only inside a map registered to the oasis landing."""
import argparse
import json
import math
import time
from pathlib import Path
from PIL import Image,ImageDraw
from uga.minimap import Locator
from uga.native import NativeInput
from uga.p28_run import dispatch
from uga.session import read_frame,new_run
from uga.windows import WindowRef,WindowsDesktop

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/oasis-chests'
GEO=(167,126,107)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',type=WindowRef.parse,required=True)
    p.add_argument('--record-origin',action='store_true');p.add_argument('--dx',type=int,default=0);p.add_argument('--dy',type=int,default=0)
    p.add_argument('--key',choices=('W','A','S','D'));p.add_argument('--ms',type=int,default=0);p.add_argument('--count',type=int,default=1)
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not (abs(a.dx)<=800 and abs(a.dy)<=400 and 1<=a.count<=26 and 0<=a.ms<=650):p.error('bounds')
    if a.key and (a.count>7 or not a.ms or a.dx or a.dy): p.error('walk batches max 7; cannot combine look and walk')
    if (a.key or a.dx or a.dy) and not a.execute:p.error('input requires --execute')
    desk=WindowsDesktop();r=a.target
    if not any(w.ref==r and w.title.strip() in ('原神','Genshin Impact') for w in desk.windows()):p.error('wrong window')
    d=NativeInput(r,desk);print('preflight active',d.is_target_active(),'f8',d.stop_requested(),flush=True)
    if d.stop_requested():p.error('F8')
    if a.execute:desk.activate(r);time.sleep(.30)
    out=new_run(BASE/'runs','survey');print(out,flush=True);state=[]; photos=[]; deadline=time.monotonic()+60
    def guard():
        if d.stop_requested() or not d.is_target_active() or time.monotonic()>deadline:raise RuntimeError('inactive/F8/timeout')
    def capture():return read_frame(r,native=True)
    try:
        if a.execute:guard()
        im=capture(); origin=BASE/'survey/default.png'
        if a.record_origin:
            if origin.exists() or a.key: raise ValueError('origin already exists or movement requested')
            im.save(origin)
        loc=Locator([origin],geometry=GEO)
        for i in range(a.count+1):
            if a.execute:guard()
            if i:im=capture()
            f=loc.fix(im,geometry=GEO);im.save(out/f'{i:02d}.jpg',quality=95); photos.append(im.resize((375,211)))
            state.append({'frame':i,'fix':f.as_dict() if f else None,'held':list(d.held)})
            if f is None or math.hypot(*f.offset)>66:raise RuntimeError('unconfirmed oasis or out of survey area')
            if i==a.count or not a.execute:break
            guard()
            if a.key:dispatch(d,{'kind':'walk','keys':[a.key],'walk_ms':a.ms},guard)
            elif a.dx or a.dy:d.apply_look(a.dx,a.dy)
            time.sleep(.35)
    finally:
        d.release_all();(out/'receipt.json').write_text(json.dumps({'target':str(r),'dx':a.dx,'dy':a.dy,'key':a.key,'ms':a.ms,'frames':state,'journal':d.journal,'held_after':list(d.held)},indent=2),'utf8')
        if photos:
            cols=min(4,len(photos));b=Image.new('RGB',(375*cols,232*math.ceil(len(photos)/cols)));dr=ImageDraw.Draw(b)
            for i,im in enumerate(photos):
                x=i%cols*375;y=i//cols*232;b.paste(im,(x,y));dr.text((x+2,y+212),f'{i:02d}',fill='white')
            b.save(out/'sheet.jpg',quality=95)
        print('last',state[-1] if state else None,flush=True)
if __name__=='__main__':main()
