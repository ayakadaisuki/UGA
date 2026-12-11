"""Reviewed one-shot construction adapter. Spatial targets/labels are data, not keys.

The static review must positively identify the chosen blueprint, the current count,
a legal surface, and the intended receiver. It is invalidated by changed framing.
An input receipt alone never proves the new object's placement or connection.
"""
from __future__ import annotations
import hashlib,json,re,time
from pathlib import Path
from PIL import Image
from . import follow_witness as vision
from .follow_dispatch import FollowDispatcher
from .follow_tools import CurrentFrame,FrameWitness,FollowTools

HUD={'selected-blueprint','count','confirm-label'}
WORLD={'receiver','support','incoming'}

def load_permit(path):
    p=Path(path).resolve(); raw=p.read_bytes(); v=json.loads(raw)
    if not isinstance(v,dict) or len(v.get('review','').strip())<40 or not re.fullmatch(r'[a-z0-9-]{1,80}',v.get('block','')): raise ValueError('invalid build review')
    if v.get('mode')!='confirm' or type(v.get('remaining')) is not int or v['remaining']<1:raise ValueError('approved capacity or confirm mode missing')
    if set(v.get('patches',{})) not in (HUD|WORLD,HUD|WORLD|{'terminal'}):raise ValueError('requires blueprint, count, confirmation, receiver, support and incoming witnesses')
    ref=vision.reference({'image':v['image']});[vision.rect(ref,box) for box in v['patches'].values()]
    return v,ref,hashlib.sha256(raw).hexdigest()

def scores(image,permit,roles):
    out={}
    for role in sorted(roles):
        box=permit['patches'][role]; b=.10 if role in ('count','confirm-label') else .013
        band=(max(0,box[0]-b),max(0,box[1]-b),min(1,box[2]+b),min(1,box[3]+b))
        out[role]=vision._bandref(image,{'image':permit['image'],'roi_norm':box},band).score
    return out

def claim_build_once(directory,*,block,permit_sha,frame_id,episode):
    """Durably claim a logical placement, not mutable permit bytes. Unknown ledgers fail closed."""
    import os
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    for old in directory.glob('*.json'):
        try:record=json.loads(old.read_text(encoding='utf8'))
        except (OSError,ValueError):return False
        if not isinstance(record,dict) or record.get('block')==block:return False
    name=hashlib.sha256(('follow-build/v2/'+block).encode()).hexdigest()+'.json'
    try:
        with (directory/name).open('x',encoding='utf8') as f:
            json.dump({'block':block,'permit_sha':permit_sha,'frame':frame_id,'episode':str(episode)},f);f.flush();os.fsync(f.fileno())
    except FileExistsError:return False
    return True


def make_builder(io,profile,out,*,clock=time.monotonic):
    permit,ref,digest=load_permit(profile);out=Path(out); log=out/'build-witness.jsonl'
    def record(event,**kw):
        with log.open('a',encoding='utf8') as f:f.write(json.dumps({'event':event,**kw},ensure_ascii=False)+'\n')
    def hud(f,condition):
        sc=scores(f.payload,permit,HUD);ok=min(sc.values())>=.84 and sc['count']>=.91
        record('hud',frame=f.frame_id,scores=sc,ok=ok);return FrameWitness(f.frame_id,condition,ok,'independent-ui-patches','selected blueprint, available count, stationary confirmation')
    def world(f,condition):
        import numpy as np
        sc=scores(f.payload,permit,WORLD|({'terminal'} if 'terminal' in permit['patches'] else set()));fr=vision.same_scene(ref,f.payload) or vision.framing_witness(ref,f.payload)['ok']
        def colourmask(im):
            x=np.array(im.crop(vision.rect(im,permit['patches']['receiver'])).resize((128,70)),dtype='int16');r,g,b=x[:,:,0],x[:,:,1],x[:,:,2];return (b>r+35)&(g>r+12)&(b>115),(r>g+30)&(r>b+4)
        m,_=colourmask(ref);n,red=colourmask(f.payload);iou=float((m&n).sum())/max(1,int((m|n).sum()));ok=fr and min(sc.values())>=.82 and float(n.mean())>=.22 and float(red.mean())<.08 and (sc['receiver']>=.90 or (iou>=.89 and sc['receiver']>=.84));sc['blue_shape_iou']=round(iou,4)
        # Each patch is localized around the reviewed placement rather than searched across the scene.
        record('reviewed_ground',frame=f.frame_id,scores=sc,stable=fr,ok=ok);return FrameWitness(f.frame_id,condition,ok,'operator-reviewed-world-geometry',permit['review'])
    def sender(name,act):
        if name!='construction_confirm' or act.get('button')!='left' or act.get('seconds')!=.08 or act.get('cursor_move') is not False:raise ValueError('not the stationary reviewed builder')
        io.guard(); now=clock();im=io.capture();im.save(out/'build-preflight.jpg',quality=95);fresh=CurrentFrame('recheck-'+hashlib.sha256(im.tobytes()).hexdigest()[:12],im,now)
        if not hud(fresh,'blueprint_hud').verified or not world(fresh,'main_review').verified:
            record('preflight_refused');return {'input_sent':False,'inputs_released':not io.held()}
        # Claim before physical input. Even if the process dies after pressing, this exact permit cannot replay.
        from .follow_placement import placement_geometry
        geometry=placement_geometry(im);record('two_dimensional_measurement_only',frame=fresh.frame_id,visual_state=geometry.get('visual_state'),vertical_error_px=geometry.get('vertical_error_px'),confidence=geometry.get('geometry_confidence'),confirmed_3d=False)
        if not claim_build_once(vision.ROOT/'artifacts/director-runtime/build-claims',block=permit['block'],permit_sha=digest,frame_id=fresh.frame_id,episode=out):
            record('already_claimed_or_uncertain',block=permit['block']);return {'input_sent':False,'inputs_released':not io.held()}
        io.guard();io.driver.press('LB')
        try:
            end=clock()+.08
            while clock()<end:io.guard();time.sleep(min(.008,max(0,end-clock())))
        finally:io.driver.release('LB')
        record('single_stationary_left',released=not io.held());return {'input_sent':True,'inputs_released':not io.held()}
    d=FollowDispatcher(FollowTools(sender=sender,clock=clock),construction_blueprint_hud=hud,construction_main_review=world,clock=clock)
    return d,{'construction_review':permit['review']}
