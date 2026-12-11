"""Read-only observations for the two distinct oasis chests. Native 1920×1080.

A floating icon is an aiming cue, never proof of an unopened/collected chest.
All boxes/points below are in the original client raster.
"""
from functools import lru_cache
from pathlib import Path
import math
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'data/ui/oasis-chests'
SIFT=cv2.SIFT_create(contrastThreshold=.022)

@lru_cache(maxsize=16)
def asset(name):
    if Path(name).name!=name: raise ValueError('expected asset basename')
    with Image.open(ASSETS/name) as im: return np.array(im.convert('L'))

@lru_cache(maxsize=8)
def ref_features(name): return SIFT.detectAndCompute(asset(name),None)


def marker(frame,name='marker.png'):
    if frame.size!=(1920,1080): return None
    gray=np.asarray(frame.convert('L')); t=np.uint8(asset(name)>207)*255
    x0,y0,x1,y1=(300,150,1620,841); scene=np.uint8(gray[y0:y1,x0:x1]>207)*255
    _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(scene,t,cv2.TM_CCOEFF_NORMED))
    if score<.76:return None
    return {'xy':[x0+x+t.shape[1]//2,y0+y+t.shape[0]//2],'score':round(score,3)}


def feature_fit(frame,name,point,*,n_min=10,region=(200,230,1690,682)):
    if frame.size!=(1920,1080):return None
    x0,y0,x1,y1=region;g=np.asarray(frame.convert('L'))[y0:y1,x0:x1]
    k,d=ref_features(name);q,e=SIFT.detectAndCompute(g,None)
    if e is None or d is None or min(len(e),len(d))<2:return None
    m=[a for a,b in cv2.BFMatcher().knnMatch(d,e,k=2) if a.distance<.74*b.distance]
    uq={};
    for a in sorted(m,key=lambda z:z.distance):uq.setdefault(a.trainIdx,a)
    m=list(uq.values());
    if len(m)<n_min:return None
    left=np.float32([k[a.queryIdx].pt for a in m]);right=np.float32([q[a.trainIdx].pt for a in m]);mat,used=cv2.estimateAffinePartial2D(left,right,method=cv2.RANSAC,ransacReprojThreshold=4)
    if mat is None:return None
    flags=used.ravel().astype(bool);n=int(flags.sum());span=np.ptp(left[flags],axis=0);h,w=asset(name).shape
    if n<n_min or n/len(m)<.5 or span[0]<w*.30 or span[1]<h*.17 or not .55<=np.linalg.norm(mat[:,0])<=2.8 or abs(math.atan2(mat[1,0],mat[0,0]))>.34:return None
    xy=(mat@np.r_[point,1.]+[x0,y0]).round().astype(int);corn=np.float32([[0,0],[w,0],[0,h],[w,h]])@mat[:,:2].T+mat[:,2]+[x0,y0]
    return {'xy':xy.tolist(),'bbox':np.r_[corn.min(axis=0),corn.max(axis=0)].round().astype(int).tolist(),'inliers':n,'pairs':len(m)}


def rear_view(frame,config):
    m=marker(frame,config['marker']);fit=feature_fit(frame,config['context'],(183,87)) if m else None
    return {'matched':bool(m and fit and math.dist(m['xy'],fit['xy'])<65),'marker':m,'context':fit}


def sealed_view(frame,config):
    fit=feature_fit(frame,config['sealed_context'],(364,100))
    if not fit:return None
    x,y=fit['xy'];roi=np.asarray(frame)[max(0,y-9):min(1080,y+9),max(0,x-45):min(1920,x+45)].astype(float)
    if roi.size==0:return None
    red,green,blue=roi.transpose(2,0,1); red_part=np.mean((red>172)&(red-green>30)&(red-blue>10))
    return dict(fit,seal_fraction=round(float(red_part),3)) if red_part>.05 else None


def text_prompt(frame):
    """Exact calibrated localized glyphs and their aligned F/box icons, not generic OCR."""
    if frame.size != (1920,1080): return None, {}
    ref=asset('exquisite-prompt.png'); ref=np.uint8(ref>202)*255
    roi=np.uint8(np.asarray(frame.convert('L'))[400:680,1070:1500]>202)*255
    # Locate the full Chinese name first. Verify the adjacent icons separately;
    # one white F cannot outweigh a mismatched chest name.
    text=ref[:,120:]; _,ts,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(roi,text,cv2.TM_CCOEFF_NORMED)); x-=120
    key_score=0.
    if 0<=x and x+119<=roi.shape[1]:
        key_score=float(cv2.matchTemplate(roi[y:y+40,x:x+119],ref[:,:119],cv2.TM_CCOEFF_NORMED)[0,0])
    return ('精致的宝箱' if ts>=.89 and key_score>=.85 else None),{'text_score':round(ts,3),'icon_score':round(key_score,3),'xy':[1070+x,400+y]}
