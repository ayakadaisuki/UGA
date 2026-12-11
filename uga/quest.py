"""Evidence-gated story runner: screenshot -> route memory -> one local VLA chunk.
No map automation, account actions, timed macro replay or arbitrary coordinates.
An option click is bound to a text box discovered on this frame, never a slot.
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep, time as wall_time

from .gs_client import GameScalingClient, build_system_prompt
from .gs_protocol import Chunk
from .quest_vision import ROOT, Scene, inspect, norm, privacy_frame, read_labels
from .quest_terrain import observe_terrain
from .travel import FREE_ACTIONS, TravelPolicy, TravelObservation, free_menu
from .windows import WindowRef

GUIDE = ROOT/'data/kaeya_hangout.json'
WAIT = Chunk(0,0,0,((),)*6)
# Grounded pointer proposals: digit tokens encode a visible OCR row for this
# frame, NOT a keyboard shortcut. Only an admitted row becomes a mouse click.
ROW_KEYS = ('one','two','three','four')

def tap(key): return Chunk(0,0,0,((key,),)+((),)*5)


def read_stream_capture(directory, *, max_age_ms=3000, now=wall_time):
    """Read the newest frame published by an external capture stream (BGI script).

    The stream writes <file> plus latest.json {file, ts(ms)} with an atomic rename.
    Stale metadata is rejected: an old frame must never drive a new input.
    """
    from PIL import Image
    base = Path(directory)
    for root in (base, base/'frames'):
        try:
            meta = json.loads((root/'latest.json').read_text(encoding='utf-8'))
        except OSError:
            continue
        except (ValueError, TypeError) as exc:
            raise RuntimeError('frame_stream_unavailable') from exc
        try:
            age = now()*1000 - float(meta['ts'])
            if not 0 <= age <= max_age_ms:
                raise RuntimeError('frame_stream_stale')
            name = meta['file']
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError('frame_stream_unavailable') from exc
        # The project stream publishes exactly two buffers; metadata is data,
        # not permission to open a path elsewhere on the host.
        if not isinstance(name,str) or name.replace('\\','/') not in (
                'frame0.png','frame1.png','frames/frame0.png','frames/frame1.png'):
            raise RuntimeError('frame_stream_unreadable')
        for path in (root/Path(name).name, base/name):
            if not path.is_file():
                continue
            for attempt in (0, 1):
                try:
                    with Image.open(path) as img:
                        return img.convert('RGB')
                except OSError:
                    if not attempt: sleep(.08)
            raise RuntimeError('frame_stream_unreadable')
        raise RuntimeError('frame_stream_unreadable')
    raise RuntimeError('frame_stream_unavailable')


def missing(scene, guide):
    if scene.kind!='album' or scene.count is None or scene.count!=len(set(scene.album)):
        raise ValueError('album has incomplete evidence; do not infer from the counter alone')
    titles = {e['name'] for e in guide['endings']}
    if not set(scene.album)<=titles: raise ValueError('unrecognized album title')
    return [e for e in guide['endings'] if e['name'] not in scene.album]


@dataclass(frozen=True)
class Offer:
    kind: str
    reason: str
    choices: tuple = ()
    label: object = None
    keyword: str = ''
    travel: object = None
    free: bool = False


def story_offer(scene, route, remaining):
    if scene.kind=='world' and scene.npc=='凯亚' and '凯亚' in scene.text:
        return Offer('npc','visible F + Kaeya',(WAIT,tap('F')))
    if scene.kind!='dialogue': return Offer('stop',scene.kind)
    if not scene.options: return Offer('advance','visible continue prompt',(WAIT,tap('Space')))
    hits=[(kw,l) for kw in remaining for l in scene.options if norm(kw) in norm(l.text)]
    if len(hits)!=1: return Offer('stop','unknown_or_ambiguous_choices')
    kw,label=hits[0]
    if not 1<=len(scene.options)<=4: return Offer('stop','unexpected_option_count')
    return Offer('option','unique route keyword', (WAIT,)+tuple(tap(k) for k in ROW_KEYS[:len(scene.options)]),label,kw)


def admitted_choices(scene, offer):
    if not offer.label:
        return offer.choices
    row=sorted(scene.options,key=lambda label:label.center[1]).index(offer.label)
    return (WAIT,tap(ROW_KEYS[row]))


def context_for(route,scene,offer,seen,trend=()):
    rising = len(trend)>=3 and trend[-1]>trend[0]
    return ('Target ending: '+route['name']+'; route guide: '+' → '.join(route['bgi_keywords'])+
        '\n'+route['strategy']+'\nLater subgoals (only when shown): '+'; '.join(x['hint'] for x in route['follow_up'])+
        '\nPhase: '+offer.kind+'; observed: '+scene.text[:140]+
        '; tracked distance: '+str(scene.distance)+' m; recent observed transitions: '+str(seen[-3:])+
        ('; recent tracked distances: '+' → '.join(map(str,trend[-5:]))+
         (' (distance rising: the marker is behind the camera; consider turning or stepping backward)' if rising else '')
         if trend else '')+
        ('; visible option row tokens: '+
         str([(k,l.text) for k,l in zip(ROW_KEYS,sorted(scene.options,key=lambda l:l.center[1]))]) if scene.options else '')+
        '; '+offer.reason+'. Choose the admitted action if supported, otherwise wait.')[:2048]


def free_admission(old, latest):
    """Fresh-frame grounding for model-decided offers; texts and boxes must match.

    The tracker reading can jitter (partial OCR of '179m' as '9m'), so world
    admission keys on the task text, not the exact distance.
    """
    if old.kind=='world':
        return latest.kind=='world' and latest.text==old.text and not latest.npc
    if old.kind!='dialogue' or latest.kind!='dialogue' or latest.text!=old.text:
        return False
    a=sorted(old.options,key=lambda l:l.center[1]); b=sorted(latest.options,key=lambda l:l.center[1])
    return len(a)==len(b) and all(norm(x.text)==norm(y.text) and
        abs(x.center[0]-y.center[0])<.012 and abs(x.center[1]-y.center[1])<.013 for x,y in zip(a,b))


def same_admission(a,b,offer,route,remaining):
    if a.kind!=b.kind or a.text!=b.text: return False
    if offer.travel: return a.distance==b.distance and not b.npc
    other=story_offer(b,route,remaining)
    if (other.kind,other.keyword)!=(offer.kind,offer.keyword): return False
    return not offer.label or (norm(offer.label.text)==norm(other.label.text) and
        all(abs(x-y)<.008 for x,y in zip(other.label.center,offer.label.center)))


def run(target, route, guide, run_dir, *, model, base_url, execute, seconds, steps, glider_unlocked=False,
        terrain_model=None, terrain_url=None, free=False, capture_dir=None,
        capture=None, observe=None, terrain=None, client=None, driver=None, clock=monotonic, pause=sleep):
    from .session import read_frame
    from .observation import describe_frame
    from .native import NativeInput,build_plan
    from .windows import WindowsDesktop
    from .movement import InputRefused
    if capture is None:
        capture = (lambda target: read_stream_capture(capture_dir)) if capture_dir else read_frame
    observe=observe or (lambda f:inspect(f,read_labels(f),guide))
    terrain=terrain or (lambda img,**kw: observe_terrain(
        img, model=terrain_model or kw['model'], base_url=terrain_url or kw['base_url'],
        glider_unlocked=kw.get('glider_unlocked',False), bold=kw.get('bold',False)))
    client=client or GameScalingClient(build_system_prompt('Genshin Impact', rules=(
        'Follow the Kaeya hangout guide. Follow the visible tracker, not unrelated NPCs. On low stamina rest '
        'on ground, seek safe shore or landing otherwise. If blocked try a safe detour. Only deploy an unlocked '
        'glider with Space when falling; do not retract open wings. F talks, Space advances a verified line. '
        'For a dialogue choice output one/two/three/four to indicate the matching option row from top to bottom. '
        'These tokens point to text, not number key shortcuts. Wait when uncertain.')),
        model=model,base_url=base_url,history_len=1,temperature=.2,max_tokens=70,timeout_s=8)
    if execute and driver is None: driver=NativeInput(target,WindowsDesktop())
    report={'ending':route['name'],'mode':'live' if execute else 'preview','model':model,
            'terrain_model':terrain_model or model,'decision_authority':'model_free' if free else 'rule_gated',
            'capture':'stream' if capture_dir else 'window',
            'inputs':0,'confirmed_ending':False,'transitions':[],'steps':[],'stop_reason':'step_budget'}
    policy=TravelPolicy(); task=''; pending=None; pending_checks=0; remaining=list(route['bgi_keywords']); idle=0
    stall=0; prev_dist=None; trend=[]; unknown_checks=0
    started=clock(); deadline=started+seconds
    def guard():
        if clock()>=deadline: raise RuntimeError('deadline')
        if execute and driver.stop_requested(): raise RuntimeError('f8')
        if execute and not driver.is_target_active(): raise RuntimeError('target_inactive')
    def view():
        image=capture(target)
        if describe_frame(image)['quality']!='usable': raise RuntimeError('unusable_frame')
        return privacy_frame(image)
    try:
        for n in range(1,steps+1):
            guard(); img=view(); sc=observe(img); guard()
            row={'frame':n,'scene':sc.kind,'observed':sc.text[:120],'distance_m':sc.distance,'npc':sc.npc}
            report['steps'].append(row)
            if n==1: img.save(run_dir/'before.png')
            if sc.kind=='album':
                todo=missing(sc,guide); row['missing']=[e['name'] for e in todo]
                if route['name'] in sc.album:
                    report['confirmed_ending']=True; report['stop_reason']='ending_visible_in_album'
                else: report['stop_reason']='select_unlocked_checkpoint'
                img.save(run_dir/'album.png'); break
            if pending:
                old,offer=pending
                if sc.kind in ('unknown','menu','options_unreadable'):
                    report['stop_reason']='cannot_verify_transition'; break
                unchanged = (old.kind==sc.kind and old.text==sc.text and
                             tuple(norm(l.text) for l in old.options)==tuple(norm(l.text) for l in sc.options))
                if unchanged:
                    pending_checks+=1; row['status']='awaiting_transition'
                    if pending_checks>=3:
                        report['stop_reason']='no_observed_transition'; break
                    pause(.45); continue
                report['transitions'].append({'from':old.kind,'to':sc.kind,'input':offer.kind,
                                              'observed':sc.text[:100]})
                if offer.keyword: remaining=remaining[remaining.index(offer.keyword)+1:]
                pending=None; pending_checks=0
            if sc.kind=='unknown' and free and unknown_checks<2:
                unknown_checks+=1; row['status']='unknown_recheck'; pause(.45); continue
            unknown_checks=0
            if sc.kind=='world' and not sc.npc:
                if sc.distance is None or sc.distance>350:
                    report['stop_reason']='marker_unreadable_or_needs_map'; break
                if sc.distance is not None:
                    trend=(trend+[sc.distance])[-5:]
                if prev_dist is not None:
                    stall = stall+1 if sc.distance>=prev_dist else 0
                    prev_dist=None
                if stall>=8: report['stop_reason']='no_progress'; break
                if sc.distance<=2: report['stop_reason']='near_marker_no_prompt'; break
                state=terrain(img,model=model,base_url=base_url,glider_unlocked=glider_unlocked,bold=free)
                if free:
                    rising = len(trend)>=3 and trend[-1]>trend[0]
                    ids = ('move_backward','look_left','look_right') if rising else FREE_ACTIONS
                    reason = ('distance rising over three readings; the marker is likely behind the camera — '
                              'turn or step backward' if rising else
                              'model decides each step from vision; quest keywords are context only')
                    row.update(terrain=state,intent='free_walk',candidates=[*ids,'wait'])
                    offer=Offer('travel',reason,(*free_menu(ids),WAIT),free=True)
                else:
                    if task!=sc.text: policy=TravelPolicy(); task=sc.text
                    travel=policy.step(TravelObservation(n,world=True,distance_m=sc.distance,**state))
                    row.update(terrain=state,intent=travel.intent,candidates=travel.action_ids)
                    if travel.terminal: report['stop_reason']=travel.reason; break
                    offer=Offer('travel',travel.reason,travel.choices,travel=travel)
            else:
                task=''; prev_dist=None
                if free and sc.kind=='dialogue' and sc.options:
                    if not 1<=len(sc.options)<=4: report['stop_reason']='unexpected_option_count'; break
                    offer=Offer('option','model judges from the guide context; keywords are not a gate',
                        (WAIT,)+tuple(tap(k) for k in ROW_KEYS[:len(sc.options)]),free=True)
                else:
                    offer=story_offer(sc,route,remaining)
            row.update(kind=offer.kind,reason=offer.reason,keyword=offer.keyword)
            if not offer.choices: report['stop_reason']=offer.reason; break
            if len(offer.choices)==1: chunk=WAIT
            else:
                allowed=admitted_choices(sc,offer)
                client.set_action_choices(allowed)
                row['candidate_source']='model_free_choice' if offer.free else ('guide_keyword_or_wait' if offer.label else 'scene_guard')
                row['selection_authority']='model_free_choice' if offer.free else ('route_keyword_gate' if offer.label else 'model_with_scene_guard')
                row['admitted_actions']=[c.history_text for c in allowed]
                ctx=context_for(route,sc,offer,report['transitions'],trend)
                d=client.act(img.resize((854,round(854*img.height/img.width))),context=ctx)
                row['model']=d.trace(); chunk=d.chunk
                if chunk not in offer.choices: report['stop_reason']='invalid_model_proposal'; break
            guard()
            if chunk!=WAIT and offer.kind=='option':
                idx=offer.choices.index(chunk)-1
                selected=sorted(sc.options,key=lambda l:l.center[1])[idx]
                row['selected_text']=selected.text
                row['route_keyword_match']=any(norm(kw) in norm(selected.text) for kw in route['bgi_keywords'])
                if offer.label and selected!=offer.label:
                    report['stop_reason']='model_chose_wrong_branch'; break
            if not execute: report['stop_reason']='preview'; break
            if chunk==WAIT:
                idle+=1; row['status']='wait'
                if idle>=4: report['stop_reason']='wait_budget'; break
                pause(.30); continue
            idle=0
            # Model latency can exceed an entire game animation. Verify semantic
            # anchors again immediately before dispatch; do not click an old box.
            fresh=view(); t=clock(); latest=observe(fresh); guard()
            if clock()-t>3 or not (free_admission(sc,latest) if offer.free else
                                   same_admission(sc,latest,offer,route,remaining)):
                report['stop_reason']='stale_observation'; break
            if offer.travel:
                from .session import _compare
                if _compare(img,fresh).get('mean_luma_delta',999)>8:
                    report['stop_reason']='terrain_changed'; break
            if offer.label:
                label=story_offer(latest,route,remaining).label
                driver.click_at(*label.center); row['point']=label.center
            elif offer.kind=='option':
                point=sorted(latest.options,key=lambda l:l.center[1])[idx].center
                driver.click_at(*point); row['point']=point
            else:
                driver.execute(build_plan(chunk,look_scale=img.width/1000),cancel_check=guard,carry=False)
            if offer.travel: policy.record_sent(offer.travel,chunk)
            elif offer.free and offer.kind=='travel': prev_dist=sc.distance
            else: pending=(sc,offer)
            client.remember(d); report['inputs']+=1; row['status']='sent'; pause(.45)
        if execute:
            # No input or model call for the final independent snapshot.
            last=view(); sc=observe(last); last.save(run_dir/'after.png')
            report['last_observation']={'kind':sc.kind,'text':sc.text[:120],'distance_m':sc.distance}
            if sc.kind=='album':
                missing(sc,guide)  # Same complete-evidence check as an in-loop album.
                if route['name'] in sc.album:
                    report.update(confirmed_ending=True, stop_reason='ending_visible_in_album')
    except (RuntimeError,OSError,ValueError,InputRefused,KeyError,IndexError) as exc:
        report['stop_reason']=str(exc)[:200] or type(exc).__name__
    except KeyboardInterrupt: report['stop_reason']='interrupted'
    finally:
        if execute and driver is not None: driver.release_all()
        report['elapsed_s']=round(clock()-started,2)
        (run_dir/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def add_arguments(p):
    p.add_argument('--target',type=WindowRef.parse,help='PID:0xHWND; must be foreground to execute')
    p.add_argument('--album',type=Path,help='read prior progress from a saved travel record; never click it')
    p.add_argument('--ending',choices=[f'kaeya-{n}' for n in range(1,6)])
    p.add_argument('--model',default='GameScaling-2B-S3'); p.add_argument('--base-url',default='http://127.0.0.1:18080/v1')
    p.add_argument('--terrain-model',help='separate visual model for terrain labels; defaults to --model')
    p.add_argument('--terrain-url',help='OpenAI-compatible endpoint for the terrain model; defaults to --base-url')
    p.add_argument('--execute',action='store_true'); p.add_argument('--glider-unlocked',action='store_true',
        help='operator knows glider is unlocked, still requires safe visual evidence')
    p.add_argument('--free',action='store_true',
        help='operator experiment: the model alone decides every admitted action from a bounded menu; '
             'route keywords stay context only and the report marks model_free_choice')
    p.add_argument('--capture-dir',type=Path,
        help='read frames from an external capture stream (BGI script workDir with latest.json); '
             'input still requires the game window foreground')
    p.add_argument('--delay',type=int,choices=range(16),default=3,help='seconds to manually switch to game before live input')
    p.add_argument('--seconds',type=int,default=45); p.add_argument('--steps',type=int,default=12)
    p.add_argument('--output-dir',type=Path,default=Path('artifacts'))


def command(a,parser):
    from .session import new_run
    guide=json.loads(GUIDE.read_text(encoding='utf-8')); candidates=guide['endings']
    if not (1<=a.seconds<=300 and 1<=a.steps<=180): parser.error('budget: 1–300 seconds / 1–180 observations')
    if a.album:
        from PIL import Image
        with Image.open(a.album) as img:
            sc=inspect(img,read_labels(img),guide)
        try: candidates=missing(sc,guide)
        except ValueError as exc: parser.error(str(exc))
        print(json.dumps({'completed':sc.album,'missing':[e['name'] for e in candidates]},ensure_ascii=False))
        if not a.target and not a.execute: return 0
    if a.capture_dir and not a.capture_dir.is_dir(): parser.error('--capture-dir must be an existing directory')
    if not a.target or not a.ending: parser.error('choose --ending and specify --target (or use --album alone)')
    route=next((e for e in candidates if e['id']==a.ending),None)
    if route is None: parser.error('ending already visible in the supplied album')
    if a.execute:
        from .__main__ import _countdown
        from .native import NativeInput
        from .windows import WindowsDesktop
        if not _countdown(NativeInput(a.target,WindowsDesktop()),a.target,a.delay): return 130
    run_dir=new_run(a.output_dir,'kaeya'); report=run(a.target,route,guide,run_dir,model=a.model,base_url=a.base_url,
        execute=a.execute,seconds=a.seconds,steps=a.steps,glider_unlocked=a.glider_unlocked,
        terrain_model=a.terrain_model,terrain_url=a.terrain_url,free=a.free,capture_dir=a.capture_dir)
    print(json.dumps({'report':str(run_dir/'report.json'),**{k:report[k] for k in ('ending','stop_reason','inputs','confirmed_ending')}},ensure_ascii=False))
    return 0 if report['stop_reason'] in ('preview','ending_visible_in_album') else 1
