"""Run the local, no-interaction oasis guide. No combat, F, or reward action exists."""
import argparse,json,math,time
from pathlib import Path
from uga.guide import load_guide
from uga.minimap import Locator
from uga.native import NativeInput
from uga.p28_run import dispatch
from uga.session import new_run,read_frame
from uga.windows import WindowRef,WindowsDesktop
from uga.oasis_chest import ROOT,ASSETS,marker,rear_view,sealed_view,text_prompt,feature_fit
from uga.keylog import summarise

BASE=ROOT/'artifacts/oasis-chests'
GUIDE=ROOT/'data/guides/oasis-rear-chest-dry.json'


def trial(r,d,capture,cfg,loc,out,*,discovery=False):
    geo=tuple(cfg['reference_geometry']);end=time.monotonic()+115;started=time.monotonic(); journal_start=len(d.journal);prev=None;pos=None
    result={'arrived':False,'collected':False,'discovery':discovery,'sealed_rejected':False,'rear_registered':False,'walks':0,'start_ok':False}; streak=[]; scans=0; stalling=0; step_from=None; stage='exclude'; fixes=[]
    def guard():
        if d.stop_requested() or not d.is_target_active() or time.monotonic()>=end: raise RuntimeError('focus/F8/budget')
    with (out/'trace.jsonl').open('w',encoding='utf8',buffering=1) as fp:
        def log(**v):fp.write(json.dumps({'t_s':round(time.monotonic()-started,3),**v},ensure_ascii=False)+'\n')
        try:
            for i in range(150):
                guard();began=time.monotonic();im=capture();f=loc.fix(im,geometry=geo);guard();
                if f is None and not result['start_ok']:
                    im.save(out/f'start-miss-{i}.jpg',quality=90)
                    if i<3: time.sleep(.25); continue
                if d.held or not f or (prev and math.dist(prev,f.offset)>8) or math.hypot(*f.offset)>cfg['travel_limit_px']:
                    im.save(out/'position-stop.jpg');raise RuntimeError('unknown_position_or_held')
                pos=f.offset;prev=pos;name=f'obs-{i:03d}.jpg';im.save(out/name,quality=91)
                if not result['start_ok']:
                    if math.hypot(*pos)>cfg['start_tolerance_px']:raise RuntimeError('not_at_start')
                    fixes.append(pos)
                    if len(fixes)<3:continue
                    if max(math.dist(x,fixes[0]) for x in fixes)>0.8:raise RuntimeError('landing_drift')
                    result['start_ok']=True
                if step_from is not None:
                    motion=math.dist(pos,step_from);stalling=stalling+1 if motion<.20 else 0;step_from=None
                    if stalling>=2:raise RuntimeError('blocked')
                action=None; diag={};n=result['walks']
                if stage=='exclude':
                    seal=sealed_view(im,cfg)
                    if seal:
                        result.update(sealed_rejected=True,sealed_frame=name);diag['sealed']=seal;stage='rear';scans=0
                    action=('look',210,0)
                elif stage=='rear':
                    ev=rear_view(im,cfg);diag['rear']=ev
                    if ev['matched']:
                        result.update(rear_registered=True,rear_frame=name);stage='walk';scans=0
                    else:action=('look',230,0)
                if stage=='walk' and action is None:
                    m=marker(im,cfg['marker']);diag['marker']=m
                    # Discovery is deliberately unable to award an automatic stop proof.
                    if n>=7 or (not m and n):
                        p,words=text_prompt(im);diag['prompt']=p;diag['words']=words
                        if p:
                            body=None if discovery else (feature_fit(im,'closed-body.png',(70,95),n_min=10,region=(200,310,1630,985)) or feature_fit(im,'closed-body-mid.png',(35,44),n_min=8,region=(200,310,1630,985)))
                            diag['body']=body
                            if not discovery and math.dist(pos,cfg['terminal_offset'])>cfg['terminal_tolerance_px']:
                                raise RuntimeError('prompt_at_wrong_landmark')
                            if not discovery and not body:
                                streak.clear();j=result.get('proof_looks',0)
                                if j>=5:raise RuntimeError('prompt_without_verified_body')
                                dx=(-145,-145,420,160,160)[j];guard();d.apply_look(dx,0);result['proof_looks']=j+1;log(stage='frame_body_only',frame=name,pos=pos,observations=diag,dx=dx,held=[]);time.sleep(.28);continue
                            im.save(out/f'candidate-{len(streak)+1}.png');streak.append((pos,p));
                            if len(streak)==2:
                                if streak[0][1]!=p or math.dist(streak[0][0],pos)>1:raise RuntimeError('confirmation_changed')
                                result.update(arrived=not discovery,stop='discovery_candidate' if discovery else 'verified_dry_stop',prompt=p,proof=['candidate-1.png','candidate-2.png']);log(stage=stage,frame=name,pos=pos,proof=diag);break
                            log(stage=stage,frame=name,pos=pos,proof=diag);time.sleep(.22);continue
                    streak.clear()
                    if not m:raise RuntimeError('target_marker_lost')
                    x,y=m['xy'];err=x-960
                    if not 280<=y<=820:raise RuntimeError('marker_out_of_lane')
                    if abs(err)>105: action=('look',int(max(-280,min(280,err*.58))),0)
                    else:
                        if n>=cfg['max_walks']:raise RuntimeError('walk_budget')
                        action=('walk',cfg['walk_pulse_ms'],0)
                log(stage=stage,frame=name,pos=pos,observations=diag,action=action,held=list(d.held))
                # OCR/feature measurement owned the earlier frame. If it took too long,
                # reacquire and recheck target alignment & position before moving.
                if time.monotonic()-began>2.5:
                    fresh=capture();ff=loc.fix(fresh,geometry=geo);mm=marker(fresh,cfg['marker']);guard()
                    if not ff or math.dist(ff.offset,pos)>.8 or (stage=='walk' and (not mm or not diag.get('marker') or math.dist(mm['xy'],diag['marker']['xy'])>45)):raise RuntimeError('stale_observation')
                guard()
                if action[0]=='look':
                    scans+=1
                    if scans>40:raise RuntimeError('scan_budget')
                    d.apply_look(action[1],action[2])
                else:
                    step_from=pos;dispatch(d,{'kind':'walk','keys':['W'],'walk_ms':action[1]},guard);result['walks']+=1
                time.sleep(.23)
            else:raise RuntimeError('cycle_budget')
        except Exception as exc:
            result['stop']=str(exc);log(error=str(exc),stage=stage)
        finally:
            d.release_all();result.update(keys=summarise(d.journal[journal_start:]),held_after=list(d.held),final_pos=pos,elapsed_s=round(time.monotonic()-started,2));(out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',required=True,type=WindowRef.parse);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--discovery',action='store_true');a=p.parse_args();r=a.target
    desk=WindowsDesktop();
    if not any(w.ref==r and w.title.strip() in ('原神','Genshin Impact') for w in desk.windows()): p.error('wrong window')
    d=NativeInput(r,desk);desk.activate(r);time.sleep(.3);guide=load_guide(GUIDE);cfg=guide.source['runtime']
    if cfg['allow_interact'] is not False or not 100<=cfg['walk_pulse_ms']<=650 or not 1<=cfg['max_walks']<=45: p.error('guide bounds')
    loc=Locator([BASE/'survey/default.png'],geometry=cfg['reference_geometry']);out=new_run(BASE/'attempts','dry');print(out,flush=True)
    res=trial(r,d,lambda:read_frame(r,native=True),cfg,loc,out,discovery=a.discovery);print({k:res[k] for k in ('stop','arrived','collected','walks','held_after')});return 0 if res['stop'] in ('discovery_candidate','verified_dry_stop') else 1

if __name__=='__main__':raise SystemExit(main())
