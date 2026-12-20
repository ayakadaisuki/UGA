"""Image-only flight observations. References and bearings come from a guide, never world coordinates."""
import math
import cv2
import numpy as np
from . import follow_witness as v
from .observation import inspect_hud


def stamina_arc(image):
    """A positive yellow stamina-arc segment, not a guessed percentage from a missing gauge."""
    bounds=v.rect(image,(.523,.34,.617,.81));crop=np.asarray(image.crop(bounds).convert('RGB'))
    hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV);mask=cv2.inRange(hsv,np.array([12,135,155],np.uint8),np.array([42,255,255],np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    return any(h>=.022*image.height and .001*image.width<=w<=.019*image.width and h>2*w and fill>=.00005*image.width*image.height for _,_,w,h,fill in stats[1:])


def flight_hud(image, refs, *, stamina_visible=None):
    """Separate climbing from gliding: both have Space but only climbing has an adjacent X."""
    scores={k:v._bandref(image,refs[k],region).score for k,region in [('person',(.85,.853,.93,.953)),('space',(.85,.939,.932,.987)),('climb_x',(.811,.935,.862,.989))]}
    visible = bool(stamina_arc(image)) if stamina_visible is None else bool(stamina_visible)
    return dict(scores,stamina_visible=visible,climbing=scores['climb_x']>=.88 and scores['space']>=.80,gliding=scores['space']>=.82 and scores['person']>=.76 and scores['climb_x']<.83)


def jump_transition(before, after, refs):
    """Skill/party controls dim on actual ascent. A press or an unrelated camera change isn't ascent."""
    def metric(im,box):
        a=np.asarray(im.crop(v.rect(im,box)).convert('RGB'),dtype='float32');return float(np.percentile(a.max(axis=2),80))
    hud=inspect_hud(after);flight=flight_hud(after,refs);boxes=[(.929,.861,.969,.925),(.87,.90,.901,.94),(.917,.315,.95,.374)]
    down=[round(metric(after,b)/max(30.,metric(before,b)),3) for b in boxes];shift=v.travel_delta(before,after)
    return {'airborne':bool(hud['hp_bar_present'] and not flight['climbing'] and not flight['gliding'] and sum(n<.76 for n in down)>=2 and shift['world_mad']>4),'ratios':down,'world_mad':shift['world_mad'],'hud':flight}


def beacon(image, marker_ref):
    """Find a marker *over a white ray endpoint*. A detached diamond, UI text or 2-D line alone is not a landing."""
    w=800;h=round(w*image.height/image.width);rgb=np.asarray(image.convert('RGB').resize((w,h))).astype('int16');r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=((b>175)&(g>138)&(r>100)&(b>=r)&(b-r<133)&(g-r<89)).astype('uint8')*255
    mask[:round(.08*h)]=0;mask[round(.89*h):]=0;mask[:,:round(.055*w)]=0;mask[:,round(.875*w):]=0
    lines=cv2.HoughLinesP(mask,1,np.pi/180,16,minLineLength=28,maxLineGap=5)
    if lines is None:return {'found':False,'why':'no_line'}
    grey=cv2.cvtColor(rgb.astype(np.uint8),cv2.COLOR_RGB2GRAY);tpl=np.asarray(v.reference(marker_ref).convert('L'));sc=w/image.width*image.height/v._source(marker_ref['image']).height;peaks=[]
    for scale in (.86,1.,1.14,1.3):
        tw=max(7,round(tpl.shape[1]*sc*scale));th=max(7,round(tpl.shape[0]*sc*scale));sm=cv2.resize(tpl,(tw,th),interpolation=cv2.INTER_AREA);m=cv2.matchTemplate(grey,sm,cv2.TM_CCOEFF_NORMED);m[:,int(.872*w):]=0;m[:int(.085*h)]=0;m[int(.86*h):]=0;m[:int(.34*h),:int(.225*w)]=0;m[:,:int(.07*w)]=0
        for i in range(5):
            _,n,_,(x,y)=cv2.minMaxLoc(m)
            if n<.79:break
            peaks.append((n,x+tw/2,y+th/2));m[max(0,y-11):y+12,max(0,x-11):x+12]=0
    best=None
    # A wing can occlude the middle of the ray. Extrapolate only a SHORT gap, and require
    # a real luminous core under the diamond on that line. UI distances are white, not blue.
    bright=((r>142)&(g>162)&(b>190)&(b>=r+5)&(b-r<96)).astype('uint8');radius=cv2.distanceTransform(bright,cv2.DIST_L2,3)
    for score,x,y in peaks:
        left=max(0,int(x-.020*w));right=min(w,int(x+.020*w)+1);top=max(0,int(y+.035*h));bottom=min(h,int(y+.19*h))
        if bottom<=top or right<=left:continue
        ys,xs=np.where(radius[top:bottom,left:right]>1.35);xs=xs+left;ys=ys+top
        if not len(xs):continue
        for raw in np.asarray(lines).reshape(-1,4):
            x1,y1,x2,y2=map(int,raw);vx=x2-x1;vy=y2-y1;length=math.hypot(vx,vy)
            if length<.047*w:continue
            along=((xs-x1)*vx+(ys-y1)*vy)/length;miss=np.abs((xs-x1)*vy-(ys-y1)*vx)/length
            gap=np.maximum(0,np.maximum(-along,along-length));valid=(miss<=3.7)&(gap<.155*w)
            if not valid.any():continue
            q=np.where(valid,score+.013*np.minimum(4.,radius[ys,xs])-.003*miss-.003*np.abs(xs-x)-.00028*gap,-1);j=int(q.argmax());cand=(float(q[j]),x,y,int(xs[j]),int(ys[j]),score)
            if best is None or cand[0]>best[0]:best=cand
    if best is None:return {'found':False,'markers':len(peaks),'why':'no_paired_terminal'}
    q,x,y,ex,ey,n=best;return {'found':True,'marker':(round(x/w,4),round(y/h,4)),'terminal':(round(ex/w,4),round(ey/h,4)),'marker_score':round(n,4),'physical_landing_proved':False}
