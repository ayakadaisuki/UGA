"""Recognise the lamp using masked object geometry and the projected lit core.

Calibrated on a native pilot and a separate stationary sweep, never on the
held-out v2 trials. No map, scene-wide similarity, capture or inputs here.
Bounding boxes are xyxy in the original input raster.
"""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / 'data/ui/p28-witness'


@lru_cache(maxsize=1)
def _objects():
    sift = cv2.SIFT_create(contrastThreshold=.016)
    views = [('lamp-alpha.png', (54,108))]
    views.extend((r['name'], r['canonical_core']) for r in json.loads((ASSETS/'views.json').read_text('utf8')))
    objects = []
    for name, core in views:
        with Image.open(ASSETS/name) as im:
            patch = np.array(im.convert('RGBA').resize((110,175), Image.Resampling.LANCZOS))
        alpha = cv2.erode(np.uint8(patch[:,:,3]>235)*255, np.ones((7,7), np.uint8))
        keys, desc = sift.detectAndCompute(cv2.cvtColor(patch[:,:,:3], cv2.COLOR_RGB2GRAY), alpha)
        objects.append((name, core, keys, desc))
    return sift, objects


def _fit(obj, scene_keys, scene_desc, rgb, mask, factor):
    name, core, k, d = obj
    bf = cv2.BFMatcher()
    good = [x for x,y in bf.knnMatch(d,scene_desc,k=2) if x.distance < .76*y.distance]
    # One physical observation must not vote twice for a repeated vent.
    unique = {}
    for m in sorted(good, key=lambda m:m.distance): unique.setdefault(m.trainIdx, m)
    pairs = list(unique.values())
    if len(pairs)<7: return None
    a = np.float32([k[m.queryIdx].pt for m in pairs]); b = np.float32([scene_keys[m.trainIdx].pt for m in pairs])
    mat, flag = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=3)
    if mat is None: return None
    used = flag.ravel().astype(bool); n = int(used.sum()); span = np.ptp(a[used],axis=0)
    if n<7 or n/len(pairs)<.52 or span[0]<28 or span[1]<54: return None
    scale = float(np.linalg.norm(mat[:,0])); angle = float(np.degrees(np.arctan2(mat[1,0],mat[0,0])))
    if not .24<=scale<=3.0 or abs(angle)>27: return None
    x,y = np.rint(mat @ np.r_[core,1.]).astype(int); h,w=mask.shape
    if not (4<=x<w-4 and 4<=y<h-4 and mask[y,x]): return None
    r,g,b = np.median(rgb[y-3:y+4,x-3:x+4].reshape(-1,3),axis=0)
    if not (r>150 and g>90 and r>b+35 and g>b+15): return None
    corners = np.float32([[0,0],[109,0],[109,174],[0,174]])@mat[:,:2].T+mat[:,2]
    lo = np.maximum(corners.min(axis=0),0)*factor; hi = np.minimum(corners.max(axis=0),[w,h])*factor
    return {'visible':True, 'source':'native_masked_lamp', 'reason':'masked_lantern_geometry_and_lit_core',
            'template':name, 'bbox':np.rint([*lo,*hi]).astype(int).tolist(), 'inliers':n,
            'pairs':len(pairs), 'span':[round(float(v),1) for v in span], 'core_rgb':[int(r),int(g),int(b)],
            'scale':round(scale,3)}


def inspect_native(frame, *, multiview=False):
    no = {'visible':False, 'source':'native_masked_lamp', 'reason':'no_object_fit', 'bbox':None}
    if frame is None or min(frame.size)<60: return no
    w,h = frame.size
    rgb = np.array(frame.convert('RGB').resize((960,round(h*960/w)), Image.Resampling.BILINEAR))
    hh,ww=rgb.shape[:2]; mask=np.zeros((hh,ww),np.uint8)
    mask[int(hh*.13):int(hh*.93),int(ww*.08):int(ww*.91)]=255
    mask[:int(.30*hh),:int(.23*ww)]=0; mask[:int(.65*hh),int(.82*ww):]=0
    mask[int(.79*hh):,int(.80*ww):]=0
    sift, objects = _objects(); q,e=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),mask)
    if e is None or len(e)<2: return no
    for obj in (objects if multiview else objects[:1]):
        evidence = _fit(obj,q,e,rgb,mask,w/ww)
        if evidence: return evidence
    return no
