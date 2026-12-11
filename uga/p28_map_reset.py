"""Reset the local P28 segment by the game map, without BetterGI triggers.

No blind retry: locate distinctive terrain, pick its ice-statue label (if
stacked), verify BOTH the titled regional panel and the transfer button, then
require world HUD localization back at the statue. No other destinations.
"""
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1]/'data/ui/p28-reset'


def match(frame, name, region):
    if abs(frame.width/frame.height-16/9)>.025:
        raise ValueError('reset: unsupported client aspect')
    gray=np.asarray(frame.convert('L').resize((1920,1080)))
    with Image.open(ASSETS/f'{name}.png') as image:
        template=np.asarray(image.convert('L'))
    x,y,r,b=region
    _,score,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(gray[y:b,x:r],template,cv2.TM_CCOEFF_NORMED))
    return score,(x+dx,y+dy)


def _origin_event(setup, frame, *, allow_foreign_world):
    found = setup.tracker.locator.fix(frame)
    if found is None and not allow_foreign_world:
        raise RuntimeError('expected P28 world before opening map')
    if found is not None:
        return {'label':'origin_fix', 'distance_to_statue':round(
            setup.tracker.distance(found, 'statue'), 2)}
    return {'label':'origin_fix', 'result':'not_on_reference_track',
            'allowed_by_explicit_staging':True}


def reset(setup, out, number, *, timeout_s=18, allow_foreign_world=False):
    driver=setup.driver; capture=setup.capture; locator=setup.tracker.locator
    events=[]; frame=None
    def guard():
        if driver.stop_requested(): raise RuntimeError('f8')
        if not driver.is_target_active(): raise RuntimeError('inactive')
    def click(point):
        guard(); driver.click_at(point[0]/1920,point[1]/1080); time.sleep(.65)
    def check(name,region):
        score,pos=match(frame,name,region)
        events.append({'label':name,'score':round(score,3),'xy':list(pos)})
        return score,pos
    try:
        guard(); frame=capture(); events.append(_origin_event(
            setup, frame, allow_foreign_world=allow_foreign_world))
        guard(); driver.press('M')
        try: time.sleep(.08)
        finally: driver.release_all()
        time.sleep(1); frame=capture()
        score,(x,y)=check('gorge',(340,80,1570,1000))
        if score<.90: raise RuntimeError('gorge terrain not identified at calibrated map zoom')
        click((x+163,y-73)); frame=capture()
        score,(x,y)=check('choice',(650,140,1920,1035))
        if score>=.89:
            click((x+105,y+27)); frame=capture()
        panel,_=check('panel',(1400,0,1750,178)); button,(x,y)=check('transfer',(1510,937,1840,1070))
        if min(panel,button)<.92: raise RuntimeError('ice statue/region panel or transfer button unverified')
        click((x+35,y+22)); end=time.monotonic()+timeout_s
        while time.monotonic()<end:
            guard(); frame=capture(); fix=locator.fix(frame)
            if fix and setup.tracker.distance(fix,'statue')<=setup.start_px:
                time.sleep(.5)
                return {'ok':True,'method':'game_map','ui':events,'landing':fix.as_dict()}
            time.sleep(.25)
        raise RuntimeError('no fresh statue landing')
    except Exception as exc:
        if frame is not None: frame.save(Path(out)/f'reset-failure-{number}.png')
        return {'ok':False,'method':'game_map','reason':str(exc),'ui':events}
    finally:
        driver.release_all()
