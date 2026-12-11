"""Read-only pixel witnesses. Coordinates in a reference image are never input coordinates.

All returned rectangles/points describe the supplied current frame. A match is a
visual cue, not permission to press a key or proof of an entire quest.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .observation import inspect_hud

ROOT = Path(__file__).resolve().parents[1]
WORLD = (.06, .075, .91, .90)


@dataclass(frozen=True)
class Match:
    score: float = 0.
    box: tuple[float, float, float, float] = (0., 0., 0., 0.)
    source: str = ''

    @property
    def center(self):
        l, t, r, b = self.box
        return ((l+r)/2, (t+b)/2)

    def contains(self, p, pad=.003):
        if not p or not self.score:
            return False
        x, y = p
        l, t, r, b = self.box
        return l-pad <= x <= r+pad and t-pad <= y <= b+pad

    def public(self):
        return asdict(self)


def rect(image, area):
    if len(area) != 4 or not (0 <= area[0] < area[2] <= 1 and 0 <= area[1] < area[3] <= 1):
        raise ValueError('invalid normalized rectangle')
    return tuple(round(q*n) for q,n in zip(area, image.size * 2))


@lru_cache(maxsize=64)
def _source(filename):
    # Route references are local image assets, not arbitrary filesystem reads or URLs.
    path = (ROOT / filename).resolve()
    if (not path.is_relative_to(ROOT) or path.suffix.lower() not in ('.png','.jpg','.jpeg','.webp')
            or not path.is_file() or path.stat().st_size > 16_000_000):
        raise ValueError('reference must be a bounded workspace image')
    with Image.open(path) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError('reference too large')
        return image.convert('RGB')


def reference(ref, *, crop=True):
    image = _source(ref['image'])
    if crop and ref.get('roi_norm'):
        return image.crop(rect(image, ref['roi_norm']))
    return image.copy()


def _grey(image):
    return np.asarray(image.convert('L'))


def _search(image, template, scales, area, name, *, max_width=1000):
    """Pyramid NCC; reject flat templates and do not search the HUD for a world object."""
    l,t,r,b = rect(image, area)
    factor = min(1., max_width / max(1,r-l))
    scene = _grey(image.crop((l,t,r,b)))
    if factor < 1:
        scene = cv2.resize(scene, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    tpl = _grey(template); th, tw = tpl.shape
    sh, sw = scene.shape
    best = Match(); tried = set()
    for scale in scales:
        w,h = round(tw*scale*factor),round(th*scale*factor)
        if (w,h) in tried or min(w,h) < 7 or w>sw or h>sh:
            continue
        tried.add((w,h))
        small = cv2.resize(tpl, (w,h), interpolation=cv2.INTER_AREA if w<tw else cv2.INTER_LINEAR)
        if small.std()<7: continue
        scores = cv2.matchTemplate(scene, small, cv2.TM_CCOEFF_NORMED)
        _,val,_,(x,y) = cv2.minMaxLoc(scores)
        if val > best.score:
            best = Match(round(val,4), tuple(round(v,5) for v in (
                (l+x/factor)/image.width,(t+y/factor)/image.height,
                (l+(x+w)/factor)/image.width,(t+(y+h)/factor)/image.height)), name)
    return best


def _hud(image, name, band, orig_h=720):
    template = _source(f'data/follow-hud/{name}.png')
    return _search(image, template, (image.height/orig_h*v for v in (.91,.96,1.,1.04,1.09)), band, name)


def _bandref(image, ref, band):
    return _search(image, reference(ref), (image.height/_source(ref['image']).height*v for v in (.91,.96,1.,1.04,1.09)), band, ref['image'])


def prompt(image, label='使用', refs=()):
    key = _hud(image, 'key-f', (.54,.39,.63,.63))
    if key.score<.83:
        alternatives=[_hud(image,'key-f-native-876',(.54,.39,.63,.63),orig_h=876)]
        alternatives.extend(_bandref(image,r,(.54,.39,.63,.63)) for r in refs if r.get('role')=='prompt-key' and r.get('text')=='F' and r.get('roi_norm'))
        alt=max(alternatives,key=lambda m:m.score,default=Match())
        if alt.score>=.90:key=alt
    x,y=key.center
    if key.score < .83: return {'ok':False,'key':key.score,'label':0.}
    # Match the *same selected row*. A keycap beside 调查 plus another row's 使用 is not 使用.
    band=(min(.90,x+.025),max(.01,y-.028),min(.98,x+.225),min(.98,y+.028))
    if label=='使用':
        text=_hud(image,'label-use',band)
    else:
        text=max((_bandref(image,r,band) for r in refs if r.get('role')=='prompt' and
                  r.get('roi_norm') and r.get('text',label)==label),key=lambda v:v.score,default=Match())
    ok = text.score>=.82 and abs(text.center[1]-y)<.016
    return {'ok':ok,'key':key.score,'label':text.score,'text':label,'at':text.center}


def device(image):
    arrow = _hud(image,'device-arrow',(.88,.86,.99,.96)); space = _hud(image,'key-space',(.88,.925,.99,.986))
    if space.score<.84 or arrow.score<.8:
        alt_space=_hud(image,'space-native-876',(.90,.933,.99,.984),876);alt_arrow=_hud(image,'exit-native-876',(.90,.86,.99,.955),876)
        chosen=alt_arrow if alt_arrow.score>=.84 and alt_arrow.score>arrow.score else arrow
        if alt_space.score>=.91 and chosen.score>=.80 and abs(alt_space.center[0]-chosen.center[0])<.013 and .028<alt_space.center[1]-chosen.center[1]<.065:space,arrow=alt_space,chosen
    hud = inspect_hud(image)
    return {'ok':arrow.score>=.8 and space.score>=.84 and abs(arrow.center[0]-space.center[0])<.018 and
            not hud['hp_bar_present'] and not hud['minimap_present'], 'arrow':arrow.score,'space':space.score}


def landmark(image, refs, *, roles=('object','arrival-object'), proposed=None):
    """Use only a guide's cropped feature, never its full (HUD-laden) screenshot."""
    area=WORLD
    if proposed is not None:
        x,y=proposed
        area=(max(.025,x-.22),max(.055,y-.29),min(.975,x+.22),min(.93,y+.29))
        if area[0]>=area[2] or area[1]>=area[3]: return Match()
    best=Match()
    for ref in refs:
        if ref.get('role') not in roles or not ref.get('roi_norm'): continue
        tpl=reference(ref); source=_source(ref['image'])
        unit=image.height/source.height
        scales=unit*np.unique(np.r_[np.geomspace(.2,3.2,22), .5, 2/3, .75, 1., 1.25, 1.5, 2.])
        result=_search(image,tpl,scales,area,ref['image'],max_width=710)
        if result.score>best.score: best=result
    return best


def grounded_arrival(image, refs):
    """Require a destination surface, feet in contact, and *bright* ordinary controls.

    A familiar roof beneath a flying character or a just-disappeared wing glyph is not arrival.
    The runner pairs two freshly captured positive observations before accepting this checkpoint.
    """
    hud=inspect_hud(image)
    if hud['ui_mode']!='world_gameplay' or not hud['hp_bar_present'] or not hud['minimap_present']:
        return {'ok':False,'reason':'ordinary_world_hud_missing'}
    roles={r.get('role') for r in refs if r.get('roi_norm')}
    if not {'landing-contact','ground-control'}.issubset(roles) or not roles&{'arrival','arrival-object'}:
        return {'ok':False,'reason':'separate_surface_contact_and_ground_controls_required'}
    surface=landmark(image,refs,roles=('arrival','arrival-object'));foot=landmark(image,refs,roles=('landing-contact',))
    def large_enough(m,roles):
        return any(r.get('role') in roles and r.get('image')==m.source and r.get('roi_norm') and m.box[3]-m.box[1]>=.72*(r['roi_norm'][3]-r['roi_norm'][1]) for r in refs)
    physical=surface.score>=.87 and foot.score>=.89 and .28<foot.center[0]<.72 and .48<foot.center[1]<.91 and large_enough(surface,('arrival','arrival-object')) and large_enough(foot,('landing-contact',))
    if not physical:return {'ok':False,'reason':'feet_and_destination_not_matched','contact':foot.public(),'surface':surface.public()}
    best=None
    for r in refs:
        if r.get('role')!='ground-control' or not r.get('roi_norm'):continue
        l,t,x,y=r['roi_norm'];area=(max(0,l-.018),max(0,t-.024),min(1,x+.018),min(1,y+.024));m=_bandref(image,r,area)
        if m.score<.88:continue
        active=np.asarray(image.crop(rect(image,m.box)).convert('RGB')).max(axis=2);baseline=np.asarray(reference(r)).max(axis=2)
        ratio=float(np.percentile(active,90))/max(45.,float(np.percentile(baseline,90)));item={'score':m.score,'brightness_ratio':round(ratio,3)}
        if ratio>=.82:return {'ok':True,'surface':surface.public(),'contact':foot.public(),'ordinary_control':item}
        best=item
    return {'ok':False,'reason':'positive_ground_control_missing_or_dim','ordinary_control':best}


def travel_delta(before,after):
    """World structure and minimap shifts, excluding character, prompt and quest HUD.

    This is a *stall diagnostic*, never a proof of location or quest progress.
    """
    def region(im,box):
        w,h=im.size;l,t,r,b=box
        patch=im.crop((round(w*l),round(h*t),round(w*r),round(h*b))).convert('L').resize((64,32))
        return np.asarray(patch,dtype=np.int16)
    parts=((.17,.13,.36,.39),(.62,.13,.84,.43),(.16,.58,.34,.84),(.64,.59,.85,.81))
    diffs=[float(np.abs(region(before,q)-region(after,q)).mean()) for q in parts]
    mini=(.055,.058,.077,.102)
    return {'world_mad':round(float(np.median(diffs)),2),'minimap_mad':round(float(np.abs(region(before,mini)-region(after,mini)).mean()),2)}


def ray_socket(image):
    """Locate a compact blue-white emitter with a long, high-contrast outgoing ray.

    Only an approach proposal. A bright spot, beam, or this score on its own is
    NOT an object/interaction witness. The caller must opt in via its guide.
    """
    w=900; h=round(w*image.height/image.width)
    rgb=np.asarray(image.convert('RGB').resize((w,h)),dtype=np.int16)
    mask=((rgb.min(2)>225)&(rgb[:,:,2]>240)&(rgb[:,:,2]-rgb[:,:,0]>=-1)).astype('uint8')
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask); best=Match()
    for (x,y,ww,hh,a),(cx,cy) in zip(stats[1:],centers[1:]):
        if not (.08*w<cx<.86*w and .12*h<cy<.84*h and 7<=a<=2500 and .55<=ww/max(hh,1)<=1.7 and a>=ww*hh*.44): continue
        d=max(float(ww),float(hh)); dist=np.linspace(max(8,d*1.6),max(w*.15,d*6),26)
        theta=np.linspace(-np.pi,np.pi,180,endpoint=False)[:,None]; co,si=np.cos(theta),np.sin(theta)
        rx=cx+dist*co; ry=cy+dist*si; gap=max(6,d*1.25)+dist*.024
        def samples(xx,yy): return rgb[np.clip(np.rint(yy).astype(int),0,h-1),np.clip(np.rint(xx).astype(int),0,w-1)]
        color=samples(rx,ry); f=(samples(rx-gap*si,ry+gap*co)+samples(rx+gap*si,ry-gap*co))*.5
        valid=((rx>0)&(rx<w-1)&(ry>0)&(ry<h-1)&(color[:,:,0]>110)&(color[:,:,2]>171)&(color[:,:,2]-color[:,:,0]>12)&(color[:,:,1]-f[:,:,1]>22))
        support=float(np.max(np.mean(valid,axis=1)))
        if support<.73: continue
        box=(max(.02,(cx-3.7*d)/w),max(.03,(cy-3.0*d)/h),min(.96,(cx+2.65*d)/w),min(.94,(cy+4.3*d)/h))
        score=round(.62+.29*support,4)
        if score>best.score: best=Match(score,tuple(round(float(v),5) for v in box),'current:outgoing-light-ray')
    return best


def supported_object(image,refs,affordances=()):
    """Near-range identity: template, or distinct plinth below a verified outgoing ray.

    A beam on an unrelated prop (and F over any other object) is insufficient.
    The support feature must come from the guide, independently of the policy.
    """
    whole=landmark(image,refs)
    if whole.score>=.76 and whole.box[3]-whole.box[1]>=.055: return whole
    if 'outgoing-light-ray' not in affordances or not any(r.get('role')=='reflector-support' for r in refs):return whole
    ray=ray_socket(image)
    if ray.score<.80:return whole
    support=landmark(image,refs,roles=('reflector-support',),proposed=ray.center)
    l,t,r,b=ray.box; sx,sy=support.center
    if support.score>=.86 and support.box[3]-support.box[1]>=.037 and l<sx<r and t+.50*(b-t)<sy<b+.09:
        return Match(min(ray.score,support.score),ray.box,'outgoing-ray+plinth:'+support.source)
    return whole


def same_scene(before, after):
    """Conservative no-camera-change check while a model was thinking (HUD excluded)."""
    if before.size!=after.size: return False
    def raster(im):
        return cv2.resize(_grey(im.crop(rect(im,(.13,.13,.85,.82)))),(120,72),interpolation=cv2.INTER_AREA).astype('int16')
    delta=np.abs(raster(before)-raster(after))
    return float((delta>20).mean())<.12 and float(delta.mean())<8


def framing_witness(before,after):
    """Measure stable non-HUD world features despite character/companion idle animation.

    Use for navigation or separately witnessed, noncommitting UI inspection only.
    A moving camera, flat wall or isolated HUD feature cannot unlock it.
    """
    if before.size!=after.size:return {'ok':False,'reason':'size_changed'}
    w=760;h=round(w*before.height/before.width);mask=np.zeros((h,w),np.uint8)
    mask[round(.10*h):round(.87*h),round(.21*w):round(.85*w)]=255
    mask[round(.16*h):,round(.36*w):round(.64*w)]=0
    det=cv2.ORB_create(nfeatures=1200,fastThreshold=7)
    pairs=[det.detectAndCompute(cv2.resize(_grey(im),(w,h),interpolation=cv2.INTER_AREA),mask) for im in (before,after)]
    (ka,da),(kb,db)=pairs
    if da is None or db is None or min(len(ka),len(kb))<18:return {'ok':False,'reason':'few_features'}
    good=[m for matches in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2) if len(matches)==2 for m,n in [matches] if m.distance<.72*n.distance]
    if len(good)<16:return {'ok':False,'reason':'too_few_matches'}
    a=np.float32([ka[m.queryIdx].pt for m in good]);b=np.float32([kb[m.trainIdx].pt for m in good]);aff,good_in=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.8)
    if aff is None:return {'ok':False,'reason':'no_geometric_fit'}
    ii=good_in.ravel()!=0;span=np.ptp(a[ii],axis=0);corners=np.float32([[[0,0],[w,0],[0,h],[w,h]]]);warp=float(np.linalg.norm(cv2.transform(corners,aff)-corners,axis=2).max())/w
    return {'ok':bool(ii.sum()>=14 and ii.mean()>=.65 and span[0]>.19*w and span[1]>.12*h and warp<.016),'inliers':int(ii.sum()),'inlier_ratio':round(float(ii.mean()),3),'maximum_warp':round(warp,4)}


def relay_response(image, refs):
    """A specific centered receiver plus both freshly displayed speaker and success line; not quest completion."""
    if not device(image)['ok']:return {'ok':False,'reason':'not_device'}
    def score(role,region):
        return max((_bandref(image,r,region).score for r in refs if r.get('role')==role),default=0.)
    speaker=score('success-speaker',(.32,.68,.68,.85));line=score('success-line',(.12,.76,.90,.92)) if speaker>=.75 else 0.
    tower=landmark(image,refs,roles=('socket-context',)) if line>=.77 else Match()
    return {'ok':speaker>=.78 and line>=.77 and tower.score>=.72 and abs(tower.center[0]-.5)<.07,'speaker':speaker,'line':line,'tower':tower.public()}


def reflected_beam(image, point=None):
    """Two light segments must meet near the socket in device view, not just an illuminated wall."""
    if not device(image)['ok']: return {'ok':False,'reason':'not_device'}
    rgb=np.asarray(image.convert('RGB').resize((800,450)), dtype='int16')
    # Cold, bright beam cores only. Reject neutral stonework, HUD and distant glass.
    mask=((rgb[:,:,0]>135)&(rgb[:,:,1]>157)&(rgb[:,:,2]>185)&(rgb[:,:,2]-rgb[:,:,0]>=12)).astype('uint8')*255
    mask[:48,:]=0; mask[370:,:]=0; mask[:,:100]=0; mask[:,680:]=0
    segments=cv2.HoughLinesP(mask,1,np.pi/360,18,minLineLength=37,maxLineGap=16)
    if segments is None: return {'ok':False,'reason':'no_segments'}
    lines=[tuple(map(int,s)) for s in segments.reshape(-1,4)]
    for x,y,X,Y in lines:
        if x>X: x,y,X,Y=X,Y,x,y
        if X-x<90 or abs(Y-y)>.36*(X-x) or not .40*800<X<.58*800: continue
        for a,b,A,B in lines:
            if b>B: a,b,A,B=A,B,a,b
            if B-b<52 or abs(A-a)>.22*(B-b) or abs(a-400)>44: continue
            if abs(a-X)>37 or abs(b-Y)>20: continue
            if point and (abs(point[0]*800-a)>52 or abs(point[1]*450-b)>42): continue
            return {'ok':True,'junction':[round(a/800,3),round(b/450,3)],'incoming':[a,b,A,B],'outgoing':[x,y,X,Y]}
    return {'ok':False,'reason':'no_joined_reflection'}


def completion(image, title, refs):
    """Title and green 任务完成 on adjacent lines; no title/label-only success."""
    if not title: return {'ok':False,'reason':'missing quest title'}
    band=(.008,.16,.36,.42)
    names=[r for r in refs if r.get('role')=='quest-title' and r.get('roi_norm') and r.get('text',r.get('title',title))==title]
    name=max((_bandref(image,r,band) for r in names),key=lambda v:v.score,default=Match())
    label=_hud(image,'complete-green',band,1080)
    if name.score<.83 or label.score<.84: return {'ok':False,'title_score':name.score,'complete_score':label.score}
    l,t,r,b=label.box; rgb=np.asarray(image.crop(rect(image,label.box)),dtype='int16')
    green=(rgb[:,:,1]>140)&(rgb[:,:,1]-rgb[:,:,0]>40)&(rgb[:,:,1]-rgb[:,:,2]>40)
    ok=(.005<label.center[1]-name.center[1]<.072 and abs(l-name.box[0])<.034 and green.mean()>.095)
    return {'ok':bool(ok),'title':title,'title_score':name.score,'complete_score':label.score,'green_fraction':round(float(green.mean()),3)}
