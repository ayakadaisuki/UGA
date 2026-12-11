"""Conservative P28 HUD sentry; pixel evidence is a handoff trigger, not enemy ID.

Designed for released-input frames. Ignores red menu badges and party portraits;
reports red directional threat candidates in the playfield and active HP width.
No inference from this module may declare combat finished or shrine arrival.
"""
import cv2
import numpy as np


def inspect(frame):
    a=np.asarray(frame.convert('RGB').resize((1280,720)))
    r,g,b=a.transpose(2,0,1).astype(float)
    red=((r>250)&(g>55)&(g<175)&(b>45)&(b<165)&(b>g-8)&(r>g*1.45)&(r>b*1.45)).astype('uint8')
    red[:100,:]=0;red[640:,:]=0;red[:,:70]=0;red[:,1080:]=0
    n,labels,stats,centres=cv2.connectedComponentsWithStats(red)
    threats=[]
    for x,y,w,h,area in stats[1:]:
        if 70<=area<=650 and 8<=w<=60 and 7<=h<=60 and .45<=w/h<=2.5:
            threats.append({'box':[int(x),int(y),int(w),int(h)],'pixels':int(area)})
    # Thin enemy HP bars can precede directional markers. Require a matching
    # green level-label region above each bar. This only requests visual review.
    bars=((r>220)&(g>40)&(g<140)&(b>40)&(b<170)&(r>g*1.5)&(r>b*1.4)).astype('uint8')
    bars[:100,:]=0;bars[640:,:]=0;bars[:,:70]=0;bars[:,1250:]=0
    for x,y,w,h,area in cv2.connectedComponentsWithStats(bars)[2][1:]:
        if 20<=w<=130 and 2<=h<=10 and w/h>=4 and area>=45:
            above=a[max(0,y-20):y,max(0,x-3):min(1280,x+w+3)].astype(float)
            rr,gg,bb=above.transpose(2,0,1)
            if ((gg>160)&(gg>rr*1.15)&(gg>bb*1.25)).sum()>=8:
                threats.append({'box':[int(x),int(y),int(w),int(h)],'pixels':int(area),'kind':'enemy_hp_bar_candidate'})
    v=a[671:677,539:742].astype(float);r,g,b=v.transpose(2,0,1)
    green=(g>110)&(g>r*1.15)&(g>b*1.3)
    columns=green.any(axis=0)
    hp=(int(np.flatnonzero(columns).max())+1)/203 if columns.sum()>=4 else None
    return {'threat':bool(threats),'red_candidates':threats,
            'hp_fraction':round(hp,3) if hp is not None else None,
            'source':'conservative_hud_pixels_v3_edges'}


class Sentry:
    def __init__(self):
        self.last_hp=None

    def observe(self, frame):
        row=inspect(frame);hp=row['hp_fraction']
        drop=(self.last_hp-hp) if hp is not None and self.last_hp is not None else 0
        row['hp_drop']=round(drop,3)
        row['handoff']=row['threat'] or drop>.045
        row['reason']='red_threat_candidate' if row['threat'] else ('active_hp_dropped' if drop>.045 else None)
        row['hp_unknown']=hp is None
        if hp is not None:self.last_hp=hp
        return row
