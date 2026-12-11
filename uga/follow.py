"""Guide follower: current game pixels → one grounded decision → bounded local actuation.

Preview is data-only. Recordings/guide images can never be the source of a live
input. OS leases, a pinned foreground window, F8 and a finite budget enclose the
whole live run. Only a fresh, matching completion banner can finish a quest.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
from threading import Event, Thread
import time

from .executor import Executor
from .follow_brain import FollowBrain, FollowBrainError, Frame, ProviderConfig, preflight
from .follow_guide import load_follow_guide
from . import follow_witness as vision
from .observation import crop_zoom, describe_frame, inspect_hud
from .session import new_run
from .windows import WindowRef
from .follow_async import FollowAsync, FollowAsyncError

DEFAULT_GUIDE=Path('guides/follow/inexhaustible-rivers.json')
DEFAULT_MODEL='group/deepseek-v4.1-flash-1017'
NAV={'goto-visible-landmark','approach-visible-object','move','goto','approach'}
USE={'single-interaction-if-gated','interact-only-on-exact-prompt','interact'}
DEVICE={'adjust-visible-device','look-device','aim'}
EXIT={'exit-visible-device','device_exit'}


def _save(path, row):
    path.write_text(json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _encoded(image, size=(1350,810)):
    view=image.convert('RGB'); view.thumbnail(size)
    stream=BytesIO(); view.save(stream,format='JPEG',quality=88)
    return stream.getvalue()


def _point(raw):
    return (raw['x'],raw['y']) if isinstance(raw,dict) and 'x' in raw and 'y' in raw else None


def _label(acceptance):
    return next((a.get('prompt','').removeprefix('F').strip() for a in acceptance if a.get('type')=='prompt+object'),'')


def _aim_registration(image,block):
    """Guide-supplied landmarks only. Never treats a small aiming error as a receiver hit."""
    cfg=block.metadata.get('aim_calibration')
    if not cfg or not set(block.available_actions)&DEVICE or not vision.device(image)['ok']:return None
    from .follow_aim import suggest_correction
    if not isinstance(cfg,dict) or not 2<=len(cfg.get('anchors',[]))<=4:return {'ok':False,'reason':'bad_calibration'}
    reference=vision.reference({'image':cfg['image']})
    result=suggest_correction(image,reference,anchors=cfg['anchors'],target=cfg['target'],sight=cfg['sight'],gain=cfg['gain'],limit=430,deadband=10)
    return result


def _predicate(acceptance,name):
    return any(a.get('predicate')==name for a in acceptance)


@dataclass
class Sample:
    image: object
    id: str
    captured: float
    file: str


class Runner:
    def __init__(self,guide,brain,session,out,*,execute=False,backend='servo',max_steps=18,
                 seconds=120,clock=time.monotonic,pause=time.sleep,start_image=None,late_dispatcher=None,dispatch_options=None,takeoff=None,async_perception=False):
        self.takeoff=takeoff;self.aim_progress={}
        self.guide,self.brain,self.io,self.out=guide,brain,session,Path(out)
        self.live,self.backend,self.max_steps,self.seconds=execute,backend,max_steps,seconds
        self.clock,self.pause,self.start_image=clock,pause,start_image
        self.serial=0; self.previous=None; self.feedback=[]; self.local_request=None
        self.late_dispatcher=late_dispatcher; self.dispatch_options=dict(dispatch_options or {})
        self.async_perception=async_perception; self.perception=FollowAsync(clock=clock) if async_perception else None
        self.report={'mode':'live' if execute else 'observation_only','backend':backend,
            'model':brain.config.public(),'guide':guide.guide.route_id,'steps':[],
            'milestones':[],'success_verified':False,'inputs_released':None,'stop_reason':'not_started'}

    def snap(self,tag):
        self.io.guard(); start=self.clock(); im=self.io.capture(); self.io.guard()
        if describe_frame(im)['quality']!='usable': raise RuntimeError('unusable_capture')
        self.serial+=1; name=f'{self.serial:03d}-{tag}.jpg'; data=_encoded(im,im.size); (self.out/name).write_bytes(data)
        return Sample(im,f'f{self.serial}-{hashlib.sha256(data).hexdigest()[:8]}',start,name)

    def log(self,row):
        with (self.out/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

    def run(self,start,through=None):
        try:
            self.deadline=self.clock()+self.seconds
            self._loop(start,through)
        except (ValueError,RuntimeError,OSError) as ex:
            self.report.update(stop_reason='stopped_on_error',error=f'{type(ex).__name__}: {ex}'[:350])
        except KeyboardInterrupt:
            self.report['stop_reason']='interrupted'; raise
        finally:
            if self.perception is not None:
                self.report['perception'] = self.perception.snapshot()
                self.perception.close()
            self.report['elapsed_s']=round(self.seconds-(self.deadline-self.clock()),3)
            self.report['inputs_released']=self.io.release()
            if hasattr(self.io,'driver'):
                self.report['physical_transitions']=list(self.io.driver.journal)
            if self.report['inputs_released'] is not True: self.report['stop_reason']='input_release_uncertain'
            handoff=self.report.get('handoff',{})
            if self.report['inputs_released'] is True and 'child_record' in handoff:_save(self.out/'child-exit-record.json',handoff['child_record'])
            _save(self.out/'report.json',self.report)
        return self.report

    @staticmethod
    def _object(image,block):
        return vision.supported_object(image,block.references,block.metadata.get('visual_affordances',()))

    @staticmethod
    def _candidate(image,block):
        m=Runner._object(image,block)
        if 'outgoing-light-ray' in block.metadata.get('visual_affordances',[]):
            socket=vision.ray_socket(image)
            if socket.score and (not m.contains(socket.center,.012) or m.box[3]-m.box[1]<.045): return socket
        return m

    def _proof(self,s,block,point=None,*,model_stop=False,was_device=False):
        ac=block.metadata.get('acceptance',[]); actions=set(block.available_actions)
        if not block.runnable: return {'ok':False,'reason':'blocked'}
        if any(a.get('type')=='quest-completion' for a in ac):
            title=next(a.get('title','') for a in ac if a.get('type')=='quest-completion')
            return dict(vision.completion(s.image,title,block.references),kind='quest-completion')
        if block.block.kind=='glide':
            return dict(vision.grounded_arrival(s.image,block.references),kind='physical-landing')
        if _predicate(ac,'window-relay-response'):
            return dict(vision.relay_response(s.image,block.references),kind='window-relay-response')
        if _predicate(ac,'reflected-beam'):
            return dict(vision.reflected_beam(s.image,point),kind='reflected-beam')
        if actions & EXIT or _predicate(ac,'returned-to-world'):
            hud=inspect_hud(s.image)
            return {'kind':'returned-to-world','ok':was_device and hud['hp_bar_present'] and hud['minimap_present'] and not vision.device(s.image)['ok']}
        if any(a.get('type')=='device' for a in ac): return dict(vision.device(s.image),kind='device')
        # A visible F row is an interaction PREcondition, not proof of having used it.
        # Interact blocks without an independently recognisable post-state stop unverified.
        if actions & USE:
            post=vision.landmark(s.image,block.references,roles=('interaction-result','item-card','dialogue-result'))
            return {'kind':'interaction-result','ok':post.score>=.91,'object':post.public()}
        label=_label(ac)
        if label:
            prompt=vision.prompt(s.image,label,block.references)
            if not prompt['ok']: return {'ok':False,'kind':'prompt+object','prompt':prompt}
            m=self._object(s.image,block)
            world=inspect_hud(s.image)['ui_mode']=='world_gameplay'
            ok=world and m.score>=.76 and (m.box[3]-m.box[1])>=.055 and (point is None or m.contains(point,.012))
            return {'ok':ok,'kind':'prompt+object','prompt':prompt,'object':m.public(),'world':world}
        if model_stop and any(a.get('type')=='visual' for a in ac):
            m=vision.landmark(s.image,block.references,roles=('arrival',))
            ref=next((r for r in block.references if r['image']==m.source and r.get('role')=='arrival'),{})
            roi=ref.get('roi_norm') or (0,0,1,1)
            return {'ok':m.score>=.87 and m.box[3]-m.box[1]>=.82*(roi[3]-roi[1]),'kind':'visual-checkpoint','object':m.public()}
        return {'ok':False,'reason':'no_independent_witness'}

    def _send_interaction(self,s,block,point):
        from .follow_tools import FollowTools, CurrentFrame, FrameWitness
        label=_label(block.metadata.get('acceptance',[]))
        def witness(frame,condition):
            im=frame.payload; m=self._object(im,block)
            ok=bool(label and m.score>=.76 and m.contains(point,.025) and
                    vision.prompt(im,label,block.references)['ok'] and inspect_hud(im)['ui_mode']=='world_gameplay')
            return FrameWitness(frame.frame_id,condition,ok,'independent-pixel-gate',f'同排 F {label} 与当前实物')
        def send(name,act):
            if name!='interact' or act.get('key')!='F' or act.get('frame_id')!=s.id: raise ValueError('unapproved interaction')
            self.io.guard(); native=self.io.key('F',60)
            return {'input_sent':True,'inputs_released':not self.io.held(),'native':native}
        tools=FollowTools(witness=witness,sender=send,clock=self.clock)
        return tools.interact(CurrentFrame(s.id,s.image,s.captured),expected_prompt='F',execute=self.live).public()

    def _llm(self,s,block,guess,ac):
        refs=[r for r in block.references if r.get('role') in ('navigation-reference','object','arrival-object','arrival') and r.get('roi_norm')]
        ref=refs[0] if refs else None
        # Crops are re-extracted from the CURRENT image, never stale pixels from a prior turn.
        at=self.local_request or (guess.center if guess and guess.score>=.63 else None)
        local=[]; crop_note=''
        if at:
            zoom,meta=crop_zoom(s.image,at,scale=4,annotate=False)
            label='current crop xyxy='+str(meta['crop_box_norm']); local=[Frame(s.id+'/crop',_encoded(zoom),role='local',label=label,source_frame_id=s.id,crop_box_norm=tuple(meta['crop_box_norm']))]
            crop_note='\n局部图是当前原图放大。其范围为 '+str(meta['crop_box_norm'])+' (左上右下归一化)。所有输出的点都必须换算回第一张 CURRENT 全图。局部中心只是候选，不一定正确。'
        if guess and guess.score>=.63 and guess.box[3]-guess.box[1]>=.025:
            # Give the policy a *selectable current-frame proposal*, not a landmark coordinate from the video.
            # Its native pixels and a separate context crop let it reject confounders. No confirmation => no movement.
            l,t,r,b=guess.box; pad_x=.20*(r-l); pad_y=.16*(b-t)
            box=(max(0,l-pad_x),max(0,t-pad_y),min(1,r+pad_x),min(1,b+pad_y))
            detail=s.image.crop(vision.rect(s.image,box)); detail=detail.resize((320,max(64,min(640,round(320*detail.height/detail.width)))))
            local.append(Frame(s.id+'/candidate',_encoded(detail),role='local',label='候选 A 的当前实拍，不是正确答案',source_frame_id=s.id,crop_box_norm=box))
            crop_note+=f'\n候选 A 是从当前现场图检索的物体，框 {guess.box}，中心 ({guess.center[0]:.4f},{guess.center[1]:.4f})。请比较最后一张候选特写与参考物的金属骨架/外形，排除跟宠、菱形标记和背景。若确认就是目标，请用上述中心选 A，另在全图选可走地面；不匹配则拒选并 observe/look，不要猜位置。'
        allowed=set(block.available_actions)
        if 'build-if-missing' in allowed and self.dispatch_options.get('construction_review'):rule='当前块有一次审阅许可。只有当前蓝色合法预览、正确蓝图、可用空位、承托石面与入射束都符合时，才选受光底座并提议 construction mode=confirm。已有实体或F 使用、拆除/返还、红色或不确定时不确认。建造回执不证明接通。'
        elif 'launch-visible-glide' in allowed and self.takeoff is not None:rule='站稳的起飞点和前方可到达的具体落脚地面必须同时可见，须有体力，target_object.point选在落脚面而不是任务标、虚空或起飞点。符合才建议 action={"kind":"takeoff"}，evidence.glide_ready=true。本地还将复拍门槛和落脚面，观察实际离地才展翼。看不清就 observe/stop。'
        elif NAV & allowed: rule='导航模式：只能 move/look/observe/stop，不可交互。指明真实物体和沿路可走地面；目标和落脚点都看清且位于前方时，用 W 正常跑1000–2000ms，接近改200–500ms，不要原地等待。看到正确提示则 stop。'
        elif allowed & USE: rule='若当前攻略点名的物件和精确 F 提示清晰，返回 interact key=F，只会按一次；看到要求的后置状态就 stop。'
        elif allowed & DEVICE: rule='只有装置视角允许 look，相对光束与目标窗晶调整，目标在上则 dy 为负。已接通就 stop。'
        elif allowed & EXIT: rule='仅在右下退出箭头和 Space 键帽清楚时请求退出。严格 JSON：action={"kind":"device_exit","key":"Space","ready":true} 而且 evidence={"device_exit_ready":true,"notes":"说明看到何种键帽"}；device_exit_ready 在 evidence 内，不是在顶层。若已回到普通 HUD，action={"kind":"stop"}。'
        elif any('construct' in k or 'build' in k for k in allowed): rule='只在当前有相应凝造 HUD 时提出 construction toggle 或 confirm，数量有余量、有效蓝色预览、可用地面与目标都必须确认。只做一项。不能以发送成功认定放置或光路成功。'
        elif 'glide-only-with-visible-landing' in allowed: rule='只有当前翼已经展开，以独立观察确认有体力、前方可达落脚地面时，建议一次 glide W 50–1200ms，evidence.glide_ready=true。不能用这项动作盲目起跳。'
        elif 'handoff-battle' in allowed:rule='只能在出现真实敌人和对应战斗目标时建议 combat，实际交给外部BGI；自身不发送任何战斗键。'
        else: rule='观察当前画面；无可核动作时 stop。'
        if block.metadata.get('depart_from_prompt') and allowed & NAV:
            rule+=' 正在从前一个交互点离开，先前物件的 F '+str(block.metadata['depart_from_prompt'])+' 不是本段终点；不按键交互，依当前图确认可走路面后向攻略的下个地标走。'
        if self.backend=='servo' and allowed&DEVICE:
            aim=_aim_registration(s.image,block)
            if aim and aim.get('ok'):
                anchor=aim['anchors'][0]['center'];cx,cy=anchor;box=(max(0,cx-.065),max(0,cy-.092),min(1,cx+.065),min(1,cy+.092))
                detail=s.image.crop(vision.rect(s.image,box));detail=detail.resize((340,max(80,round(340*detail.height/detail.width))))
                local=[Frame(s.id+'/architecture',_encoded(detail),role='local',label='建筑锚点 A 当前实拍（不是接收晶体）',source_frame_id=s.id,crop_box_norm=box)];crop_note=''
                cfg=block.metadata['aim_calibration'];ref={'image':cfg['image'],'roi_norm':cfg['anchors'][0]}
                rule=f'装置射窗：对比参考建筑图样和最后一张当前建筑特写。蓝玻璃窗与石檐是固定建筑锚点，不是白晶。接收晶体在建筑上的推定位置 {aim["point"]}，可能被前景的巨大本地蓝晶遮住，不要声称看见被挡住的目标。若认出同一塔窗，请选可见的塔窗锚点 A：target_object.label=塔窗锚点，point 为其当前全图中心 {anchor}，action={{"kind":"align_camera","direction":"registered_receiver"}}。本地用两处新鲜匹配进行一次有界对准，之后重新观察。认不出时 observe，不要绕过工具猜方向。只有新光路和接收反馈才可 stop。'
        # Qwen4 native task HUD auxiliary view. Appended after object/anchor crops.
        model_name = getattr(getattr(self.brain, 'config', None), 'model', '')
        build_actions = {'build-if-missing','construction-review','construction-reviewed',
                         'reviewed-construction','construction-toggle','construction-confirm'}
        ordinary = not (allowed & (DEVICE | EXIT | build_actions))
        if (model_name == 'Qwen4-35B-A3B-OBLITERATED' and len(local) < 2 and ordinary
                and s.image.width >= 480 and s.image.height >= 250):
            from .qwen4_hud import TASK_ROI, task_detail
            try:
                local.append(Frame(s.id+'/task-hud', _encoded(task_detail(s.image)), role='local',
                                   label='当前左侧任务栏，只用于核对文字；不是实体或落脚点',
                                   source_frame_id=s.id, crop_box_norm=TASK_ROI))
            except (ValueError, OSError):
                pass
        capability='look uses integer relative mouse pixels (not normalized): positive dx turns right; 60–180 px is a small turn. Travel using NORMAL speed unless a supported sprint is justified; toggle-style walk is unavailable on this rig. When a companion obscures the goal, turn to center the visible stairs and reacquire rather than moving onto the companion.'
        segment=self.guide.brief(block.id)+'\n'+rule+'\n'+capability+crop_note
        previous=(Frame(self.previous.id,_encoded(self.previous.image,(680,410)),role='previous',label='before last physical action') if self.previous else None)
        rf=Frame('guide-'+block.id,_encoded(vision.reference(ref)),role='reference',label='参考物外观；不可把参考图的坐标或状态当作现场') if ref else None
        self.local_request=None
        remain=min(self.deadline,self.block_ends)-self.clock()
        if remain<.15: raise RuntimeError('time_budget')
        return self.brain.decide(Frame(s.id,_encoded(s.image)),brief=segment,current_segment=block.id,
                previous_frame=previous,reference_frame=rf,local_views=local,feedback=self.feedback[-3:],timeout_s=min(25,remain))

    def _async_decide(self,s,block,ac):
        guess=None
        if (not (set(block.available_actions)&DEVICE) and
                any(r.get('role') in ('object','arrival-object') for r in block.references)):
            guess=self._candidate(s.image,block)
        return guess,self._llm(s,block,guess,ac)

    def _loop(self,start,through):
        ids=[b.id for b in self.guide.guide.blocks]; index=ids.index(start); last=ids.index(through) if through else len(ids)-1
        if last<index: raise ValueError('through precedes start')
        self.report.update(start=start,through=ids[last]); stall=0; attempted=set(); was_device=False
        segment=None; self.block_ends=self.deadline; stuck_moves=0; departure_pulses=0
        for _ in range(self.max_steps):
            if self.clock()>=self.deadline: self.report['stop_reason']='time_budget'; return
            block=self.guide.block(ids[index]); ac=block.metadata.get('acceptance',[]); allowed=set(block.available_actions)
            if segment!=block.id:
                if self.perception is not None:self.perception.invalidate('segment_changed')
                self.block_ends=min(self.deadline,self.clock()+block.block.budget_s);segment=block.id;stuck_moves=0;departure_pulses=0
            if self.clock()>=self.block_ends:
                self.report.update(stop_reason='block_budget',blocked_at=block.id);return
            if not block.runnable or not ac or not allowed:
                self.report.update(stop_reason='guide_blocked',blocked_at=block.id); return
            s=self.snap('current')
            if self.start_image is not None and self.serial==1 and not vision.same_scene(self.start_image,s.image):
                self.report['stop_reason']='start_pose_mismatch'; return
            row={'block':block.id,'frame_id':s.id,'frame':s.file,'capture_to_model_ms':round((self.clock()-s.captured)*1000),'input_sent':False}
            self.report['steps'].append(row)
            pre_ticket=None; pre_window='offline'; overlap_started=time.monotonic()
            if self.perception is not None and not _predicate(ac,'window-relay-response'):
                if self.io.held(): raise FollowAsyncError('input_held_during_model_request')
                target=getattr(self.io,'target',None)
                pre_window=f'{target.pid}:{target.hwnd}' if isinstance(target,WindowRef) else 'offline'
                pre_ticket=self.perception.submit(window=pre_window,segment=block.id,frame_id=s.id,
                                                  work=lambda:self._async_decide(s,block,ac))
            pre_started=time.monotonic()
            pre=self._proof(s,block,was_device=was_device)
            pre_ended=time.monotonic(); row['pre']=pre
            # A subtitle can disappear during inference. Two current native observations, no key,
            # are sufficient for this explicitly transient LOCAL milestone, never quest completion.
            if self.live and pre.get('kind')=='window-relay-response' and pre['ok']:
                self.pause(.09);check=self.snap('dialogue-confirm');second=self._proof(check,block)
                if second['ok']:
                    row.update(outcome='witnessed_transient_response',after=check.file,proof=second);self.log(row);self.report['milestones'].append({'block':block.id,'frame':check.file,'proof':second});index+=1;self.previous=None;self.local_request=None;self.feedback=[];stall=0
                    if index>last:self.report['stop_reason']='through_block_verified';return
                    continue
            guess=None
            if pre_ticket is None and any(r.get('role') in ('object','arrival-object') for r in block.references) and not (pre['ok'] and pre['kind']=='device'):
                guess=self._candidate(s.image,block); row['candidate']=guess.public()
            # Even if arrived, the next decision is the model's (no automatic F).
            try:
                row['capture_to_model_ms']=round((self.clock()-s.captured)*1000)
                if pre_ticket is None:
                    d=self._llm(s,block,guess,ac)
                else:
                    guess,d=self.perception.result(pre_ticket,timeout=min(65,max(1.0,self.brain.config.timeout_s+3)),
                        current_window=pre_window,current_segment=block.id,current_frame_id=s.id,
                        focus_lost=lambda:bool(getattr(self.io,'stop',None) and self.io.stop.is_set()))
                    if guess is not None:row['candidate']=guess.public()
                    job=next((j for j in reversed(self.perception.metrics['jobs']) if j['frame_id']==s.id and j['segment']==block.id),{})
                    overlap=max(0.,min(pre_ended,job.get('finished_at',pre_ended))-max(pre_started,job.get('started_at',pre_started)))
                    row['async_perception']={'window':pre_ticket.key.window,'segment':pre_ticket.key.segment,
                        'frame_id':pre_ticket.key.frame_id,'epoch':pre_ticket.key.epoch,
                        'proof_interval_ms':round((pre_ended-pre_started)*1000,3),
                        'worker_interval_ms':job.get('worker_ms',0),
                        'overlap_ms':round(overlap*1000,3),
                        'preflight_proof_kind':pre.get('kind'),'preflight_proof_ok':bool(pre.get('ok'))}
            except (FollowBrainError,FollowAsyncError) as exc:
                # Invalid/stale proposals send no input; reobserve with a fresh frame.
                row['outcome']='proposal_rejected'; row['error']=str(exc)[:180]; self.log(row)
                self.feedback.append({'result':'proposal_rejected','instruction':'Return the exact JSON envelope; no extra fields.'}); stall+=1
                if stall>=3 or block.id in attempted or not self.live: self.report['stop_reason']='proposal_rejected'; return
                continue
            row.update(decision=d.public(),model_ms=self.brain.last_metadata.get('latency_ms'))
            if d.frame_id!=s.id: raise ValueError('stale_decision')
            p=_point(d.target_object['point']) if d.target_object else None
            if not self.live:
                row['independent_witness']=pre; self.log(row); self.report['stop_reason']='observation_only'; return
            if self.clock()-s.captured>min(20,self.seconds) or self.clock()>=min(self.deadline,self.block_ends):
                self.log(row); self.report['stop_reason']='stale_or_budget'; return
            self.io.guard(); fresh=self.snap('preflight')
            stable=vision.same_scene(s.image,fresh.image)
            if not stable and ((d.action['kind'] in ('move','look') and allowed & NAV and not allowed & (USE|DEVICE|EXIT)) or (d.action['kind']=='takeoff' and self.takeoff and 'launch-visible-glide' in allowed)):
                frame_check=vision.framing_witness(s.image,fresh.image);row['frame_geometry']=frame_check;stable=frame_check['ok']
            if not stable:
                reason='scene_changed_during_inference'; self.feedback.append({'reason':reason}); row['outcome']=reason; self.log(row); stall+=1
                if stall>=3: self.report['stop_reason']=reason; return
                continue
            kind=d.action['kind']; proof=self._proof(fresh,block,p,model_stop=(kind=='stop'),was_device=was_device)
            if proof['ok'] and pre['ok'] and proof['kind']!='visual-checkpoint':
                # Confirm persistent witnesses with two different captures; require the model to
                # agree on the target in approach mode, not just name it in prose.
                if proof['kind']!='prompt+object' or (p and kind in ('stop','observe','interact','move')):
                    row['outcome']='witnessed'; row['proof']=proof
                else: proof['ok']=False
            elif proof['ok'] and proof.get('kind')=='visual-checkpoint' and kind=='stop':
                row['outcome']='witnessed'; row['proof']=proof
            else: proof['ok']=False
            if row.get('outcome')=='witnessed':
                self.report['milestones'].append({'block':block.id,'frame':fresh.file,'proof':proof,'after_input':bool(attempted or self.previous)})
                if proof['kind']=='quest-completion': self.report['success_verified']=True
                self.log(row); index+=1; stall=0; self.feedback=[]; self.local_request=None; self.previous=None
                if index>last:
                    self.report['stop_reason']='quest_complete' if self.report['success_verified'] else 'through_block_verified'; return
                continue
            if block.id in attempted:
                self.log(row); self.report['stop_reason']='single_interaction_unconfirmed'; return
            if kind in ('interact','device_exit') and ((kind=='interact' and allowed&USE) or (kind=='device_exit' and allowed&EXIT)):
                if kind=='interact':
                    label=_label(ac); m=self._object(fresh.image,block)
                    if d.action.get('key')!='F' or not label or not p or not m.contains(p,.012) or m.score<.76 or not vision.prompt(fresh.image,label,block.references)['ok'] or inspect_hud(fresh.image)['ui_mode']!='world_gameplay':
                        outcome='exact_prompt_and_object_required'
                    else:
                        attempted.add(block.id); row['action_start_ms']=round((self.clock()-s.captured)*1000); self.log(dict(row,event='interaction_intent'))
                        # Wake the character only for a guide with the explicit idle-unlock recipe. Recheck after moving, before F.
                        if block.metadata.get('wake_before_interact'):
                            self.io.walk('W',120); row['input_sent']=True; fresh=self.snap('awake'); now=fresh.image; awake=self._object(now,block)
                            if awake.score<.76 or not awake.contains(p,.03) or not vision.prompt(now,label,block.references)['ok']:
                                row['outcome']='prompt_changed_after_wake'; self.log(row); self.report['stop_reason']=row['outcome']; return
                        result=self._send_interaction(fresh,block,p); row['receipt']=result
                        if not result['input_sent'] or result['inputs_released'] is not True:
                            row['outcome']='interaction_receipt_uncertain'; self.log(row); self.report['stop_reason']=row['outcome']; return
                        row['input_sent']=True; outcome='single_F_sent'
                elif not vision.device(fresh.image)['ok']: outcome='device_exit_witness_missing'
                else:
                    attempted.add(block.id); was_device=True; self.log(dict(row,event='device_exit_intent')); row.update(input_sent=True,receipt=self.io.key('Space',1000)); outcome='single_device_exit_sent'
            elif kind=='move' and allowed&NAV:
                floor=d.walkable_points[0] if d.walkable_points else None; target_proof=self._candidate(fresh.image,block) if guess else None
                hud=inspect_hud(fresh.image)
                departure=block.metadata.get('depart_from_prompt',''); depart=bool(departure and departure_pulses<2 and vision.prompt(fresh.image,departure,block.references)['ok'])
                if hud['ui_mode']!='world_gameplay' or (hud['f_prompt_visible'] and not depart): outcome='prompt_or_nonworld_stop'
                elif not p or not floor or not (.15<floor['x']<.87 and .22<floor['y']<.91): outcome='no_walkable_ground'
                elif d.action['duration_ms']>=450 and d.action['direction']=='W' and abs(floor['x']-.5)>.23: outcome='turn_toward_visible_ground_first'
                elif target_proof and (target_proof.score<.65 or not target_proof.contains(p,.003)):
                    self.local_request=target_proof.center if target_proof.score>=.63 else p; outcome='target_disagrees_with_reference'
                elif depart and d.action['direction']=='W' and abs(floor['x']-.5)<.19:
                    duration=min(340,d.action['duration_ms'],int(1000*(self.block_ends-self.clock())))
                    if duration<50:self.log(row);self.report['stop_reason']='block_budget';return
                    departure_pulses+=1;row['action_start_ms']=round((self.clock()-s.captured)*1000);row.update(receipt=self.io.walk('W',duration),input_sent=True);outcome='departed_previous_prompt'
                elif depart:outcome='visible_departure_ground_required'
                elif self.backend=='lumine2':
                    row['action_start_ms']=round((self.clock()-s.captured)*1000); r=self.io.delegate(fresh.image,p,d.target_object['label'],floor,self.block_ends); row.update(receipt=r,input_sent=r.get('input_sent',False)); outcome=r['reason']
                else:
                    duration=d.action['duration_ms']; direction=d.action['direction']; speed=d.action['speed']
                    if self.backend=='direct' and speed!='normal': outcome='baseline_normal_only'
                    else:
                        row['action_start_ms']=round((self.clock()-s.captured)*1000)
                        duration=min(duration,int(1000*(self.block_ends-self.clock())))
                        if duration<50: self.report['stop_reason']='block_budget';self.log(row);return
                        r=(self.io.approach(fresh,p,direction,duration,speed,self.block_ends) if self.backend=='servo' else self.io.walk(direction,duration)); row.update(receipt=r,input_sent=r.get('input_sent',True)); outcome=r.get('reason','walk_timed_out')
            elif kind=='align_camera' and self.backend=='servo' and allowed&DEVICE and d.action.get('direction')=='registered_receiver':
                cal=_aim_registration(fresh.image,block);row['registered_aim']=cal
                if not cal or not cal.get('ok'):outcome='no_verified_architectural_registration'
                elif not p or not any(abs(p[0]-a['center'][0])<=.030 and abs(p[1]-a['center'][1])<=.040 for a in cal['anchors']):outcome='visible_anchor_not_selected'
                else:
                    progress=self.aim_progress.get(block.id,[]);err=sum(e*e for e in cal['error_px'])**.5
                    magnitude=max(abs(cal['dx']),abs(cal['dy']));scale=min(1.,210/max(1.,magnitude));dx,dy=round(cal['dx']*scale),round(cal['dy']*scale)
                    if not (dx or dy):outcome='within_aim_deadband_wait_for_independent_response'
                    elif len(progress)>=4 or (progress and err>progress[-1]-3):outcome='no_registration_progress'
                    elif self.clock()>=min(self.deadline,self.block_ends):outcome='block_budget'
                    else:
                        self.io.guard();row['action_start_ms']=round((self.clock()-s.captured)*1000);row.update(input_sent=True,receipt=self.io.look(dx,dy),motion_source='selected_visible_architecture',applied_delta=[dx,dy]);self.aim_progress[block.id]=progress+[err];outcome='one_registered_adjustment'
            elif kind=='look' and (allowed & (NAV|DEVICE)):
                hud=inspect_hud(fresh.image); dev=vision.device(fresh.image)['ok']
                if (allowed&DEVICE and not dev) or (allowed&NAV and hud['ui_mode']!='world_gameplay'): outcome='wrong_mode_for_look'
                else:
                    dx,dy=round(d.action['dx']),round(d.action['dy']);rejected=None
                    cal=_aim_registration(fresh.image,block) if self.backend=='servo' and allowed&DEVICE else None
                    if cal and cal.get('ok'):
                        row['registered_aim']=cal;ax,ay=round(cal['dx']),round(cal['dy']);cx,cy=cal['point']
                        if not p or abs(p[0]-cx)>.033 or abs(p[1]-cy)>.049:rejected='registered_receiver_not_selected'
                        elif not (ax or ay):rejected='within_aim_deadband_wait_for_independent_response'
                        elif abs(dx)>450 or abs(dy)>450 or ax*dx+ay*dy<=0:rejected='model_and_registration_disagree'
                        else:dx,dy=ax,ay;row['motion_source']='fresh_two_anchor_servo_with_model_agreement'
                    if rejected:outcome=rejected
                    elif abs(dx)>450 or abs(dy)>450 or not (dx or dy): outcome='look_out_of_bounds'
                    else:
                        row['action_start_ms']=round((self.clock()-s.captured)*1000)
                        # The delegate owns both walking and looking in the A arm.
                        if self.backend=='lumine2' and allowed&NAV:
                            if p and guess and guess.contains(p):
                                r=self.io.delegate(fresh.image,p,d.target_object['label'],None,self.block_ends);row.update(receipt=r,input_sent=r.get('input_sent',False));outcome=r['reason']
                            else: outcome='delegate_requires_grounded_target'
                        else: row.update(input_sent=True,receipt=self.io.look(dx,dy)); outcome='look_sent'
            elif kind=='takeoff':
                if 'launch-visible-glide' not in allowed or self.takeoff is None or not p or d.evidence.get('glide_ready') is not True:outcome='launch_not_authorized'
                else:
                    r=self.takeoff(fresh,p,block.id,min(self.deadline,self.block_ends));row.update(receipt=r,input_sent=r['input_sent']);outcome=r['state']
                    if r['input_sent']:attempted.add(block.id)
                    if r['inputs_released'] is not True:raise RuntimeError('launch_release_uncertain')
            elif kind in ('construction','glide','combat','teleport'):
                action_names={'construction':{'construction','construction-preview','construction-reviewed','reviewed-construction','build-if-missing','construction-toggle','construction-confirm'},'glide':{'glide','glide-only-with-visible-landing'},'combat':{'combat','handoff-battle'},'teleport':{'teleport','teleport-registered'}}
                if not (allowed & action_names[kind]): outcome='action_not_in_block'
                elif kind=='combat':
                    # This process is still a controller. A different, subsequent supervisor must
                    # confirm its exit; never synthesize a no_controller claim in this process.
                    row['outcome']='external_handoff_required'; self.log(row);pid=__import__('os').getpid();handoff={'kind':kind,'controller_pid':pid,'evidence_frame':fresh.file,'input_sent':False};target=getattr(self.io,'target',None)
                    if isinstance(target,WindowRef):
                        now=time.time();rid='follow-'+__import__('uuid').uuid4().hex;framepath=(self.out/fresh.file).resolve();handoff['child_record']={'event':'follow_controller_exit_report','source':'follow_runner','request_id':rid,'controller_pid':pid,'game_pid':target.pid,'game_hwnd':target.hwnd,'last_frame_id':fresh.id,'reported_at':now};handoff['before_capture']={'frame_id':fresh.id,'image_path':str(framepath),'image_sha256':hashlib.sha256(framepath.read_bytes()).hexdigest(),'observed_at':now-max(0,self.clock()-fresh.captured)}
                    self.report.update(stop_reason=row['outcome'],handoff=handoff);return
                elif self.late_dispatcher is None: outcome='independent_backend_not_configured'
                else:
                    from .follow_tools import CurrentFrame
                    result=self.late_dispatcher.dispatch(d,CurrentFrame(s.id,s.image,s.captured),execute=True,**self.dispatch_options).public();row.update(receipt=result,input_sent=result['input_sent']);outcome=result['state']
                    if result['input_sent'] or outcome in ('unknown','send_error','ownership_unknown','controller_blocked'): attempted.add(block.id)
                    if outcome in ('unknown','send_error','ownership_unknown','controller_blocked') or (result['input_sent'] and result['inputs_released'] is not True):
                        row['outcome']=outcome;self.log(row);self.report['stop_reason']='advanced_ownership_uncertain';return
            elif kind=='observe':
                crop=d.action.get('crop'); self.local_request=(min(1,crop['x']+crop['width']/2),min(1,crop['y']+crop['height']/2)) if crop else (p or (guess.center if guess else None)); outcome='observe_again'
            elif kind=='stop': outcome='stop_without_independent_witness'
            else: outcome='action_not_in_block'
            row['outcome']=outcome
            if row['input_sent']:
                if self.perception is not None:self.perception.invalidate('physical_action')
                self.previous=s; self.local_request=None; self.pause(.42 if kind in ('move','interact','device_exit') else .22)
                after=self.snap('after'); row['after']=after.file; row['after_frame_id']=after.id
                if self.io.held(): raise RuntimeError('release_not_confirmed')
                was_device=was_device or vision.device(after.image)['ok']
                feedback={'kind':kind,'action':d.action,'result':outcome,'frame_before':s.id,'frame_after':after.id,'actual_ms':row.get('receipt',{}).get('actual_ms')}
                if kind=='move' and d.action.get('duration_ms',0)>=450:
                    shift=vision.travel_delta(fresh.image,after.image); row['travel_delta']=shift
                    stuck_moves=(stuck_moves+1 if (shift['world_mad']<3 and shift['minimap_mad']<3) or (shift['world_mad']<15 and shift['minimap_mad']<.65) else 0)
                    if stuck_moves: feedback['instruction']='刚才移动未造成路面和小地图的可测变化。不要继续向墙按 W；认清门口或楼梯的落脚点，转镜/侧移。'
                self.feedback.append(feedback); stall=0
                if stuck_moves>=2: self.log(row);self.report.update(stop_reason='translation_stalled',blocked_at=block.id);return
            else:
                stall+=1; self.feedback.append({'kind':kind,'result':outcome,'input_sent':False,'instruction':'重新核对当前局部和可行走的落脚点；不要重复同一错误点。'})
            self.log(row); _save(self.out/'report.json',self.report)
            if stall>=3: self.report['stop_reason']=outcome; return
        self.report['stop_reason']='step_budget'


class ReadOnly:
    def __init__(self,capture,target=None): self.capture=capture; self.target=target
    def guard(self): pass
    def held(self): return ()
    def release(self): return True


class LiveIO:
    def __init__(self,target,desktop,stop,backend):
        from .native import NativeInput
        from .observation import capture_window
        self.target=target;self.driver=NativeInput(target,desktop); self.capture=lambda:capture_window(target); self.stop=stop; self.executor=Executor(driver=self.driver,guard=self.guard); self.lumine=None
        if backend=='lumine2':
            from .model_adapter import OpenAICompatibleAdapter
            self.lumine=OpenAICompatibleAdapter('http://127.0.0.1:18101/v1','Lumine2',protocol='lumine2_movement',timeout_s=12)
            self.lumine.reset_server_context()

    def guard(self):
        if (vision.ROOT/'artifacts/director-runtime/ownership-block.json').exists(): raise RuntimeError('global_ownership_block')
        if self.stop.is_set(): raise RuntimeError('manual_stop_or_focus_loss')
        self.driver._check()

    def release(self):
        self.driver.release_all(); return not self.driver.held

    def held(self): return self.driver.held

    def _result(self,result):
        if not result.ok: raise RuntimeError(result.error)
        if self.held(): raise RuntimeError('inputs_still_held')
        return result.as_dict()

    def walk(self,direction,ms): return self._result(self.executor.walk([direction],ms))
    def look(self,dx,dy): return self._result(self.executor.look(dx,dy))
    def key(self,key,ms):
        if (key,ms) not in (('F',60),('Space',1000)): raise ValueError('unregistered key operation')
        return self._result(self.executor.macro([{'op':'hold','keys':[key],'ms':ms}]))

    def approach(self,fresh,point,direction,duration,speed,deadline):
        from .follow_motor import LocalMotionController
        remaining=int(1000*(deadline-time.monotonic()))
        if remaining<50: raise RuntimeError('time_budget')
        journal_start=len(self.driver.journal)
        receipt=LocalMotionController(self.driver).approach(fresh.image,point,capture=self.capture,
            prompt=lambda im:inspect_hud(im)['f_prompt_visible'],direction=direction,duration_ms=min(duration,remaining),
            speed=speed,cancel=self.stop,target_frame_id=fresh.id)
        if not receipt.get('release_confirmed'): raise RuntimeError('motor_release_uncertain')
        transitions=self.driver.journal[journal_start:];downs=[v['t'] for v in transitions if v.get('op')=='down' and v.get('key')==direction];ups=[v['t'] for v in transitions if v.get('op')=='up' and v.get('key')==direction]
        measured=round((ups[-1]-downs[0])*1000) if downs and ups else receipt.get('actual_ms',0)
        return {**receipt,'actual_ms':measured,'input_sent':bool(downs),'measurement':'physical_transition_journal'}

    def delegate(self,image,point,label,floor,deadline):
        from .gs_protocol import parse_action
        # Existing Lumine2 movement proposal, not its unrestricted macro executor.
        # No keyboard carry-over/across network calls. F/Space/menu actions cannot escape.
        goal=f'仅沿可见短阶向{label[:120]}靠近；全图归一化位置{point}，可走地面{floor}。只WASD和小幅转镜，见交互提示停住，禁止F。'
        call=self.lumine.choose(goal,image,deadline_at=deadline); self.guard()
        if call.name=='uga_observe': return {'input_sent':False,'reason':'delegate_idle'}
        if call.name!='uga_macro' or len(call.arguments.get('steps',[]))!=1: return {'input_sent':False,'reason':'delegate_nonmovement'}
        step=call.arguments['steps'][0]
        if step.get('op')!='chunk': return {'input_sent':False,'reason':'delegate_nonmovement'}
        chunk=parse_action(step['action'])
        if chunk.dz or abs(chunk.dx)>450 or abs(chunk.dy)>350 or any(set(keys)-set('WASD') for keys in chunk.steps):
            return {'input_sent':False,'reason':'delegate_nonmovement'}
        live=self.capture()
        if not vision.same_scene(image,live) or inspect_hud(live)['f_prompt_visible']: return {'input_sent':False,'reason':'delegate_scene_change'}
        receipt=self._result(self.executor.macro([step]));return {**receipt,'input_sent':True,'reason':'delegate_chunk'}


class ForegroundUnavailable(RuntimeError):
    """The referenced game is present, but this controller must not acquire keyboard focus."""


@contextmanager
def live_io(target,focus,backend):
    from .director_native import _load_safety, _preflight, CONTROLLER_LEASE_PATH
    from .windows import WindowsDesktop
    safety=_load_safety(); desk=WindowsDesktop()
    if not any(w.ref==target and w.title.strip() in ('原神','Genshin Impact') for w in desk.windows()): raise ValueError('select the visible game PID/HWND, not the launcher')
    with ExitStack() as stack:
        for path in (vision.ROOT/'artifacts/director-runtime/api-session.lock',CONTROLLER_LEASE_PATH):
            stack.enter_context(safety.ControllerLease(path,'guide-follow'))
        _preflight(safety)
        if focus and not desk.is_active(target) and not desk.activate(target): raise RuntimeError('initial_focus_refused')
        if not desk.is_active(target): raise ForegroundUnavailable('game_not_foreground')
        stop=Event(); done=Event(); io=LiveIO(target,desk,stop,backend)
        def watch():
            while not done.wait(.025):
                if io.driver.stop_requested() or not desk.is_active(target): stop.set(); return
        watcher=Thread(target=watch,daemon=True); watcher.start()
        try: yield io
        finally:
            done.set(); watcher.join(.2)
            if not io.release(): raise RuntimeError('input_release_uncertain')


def command(a,parser):
    from PIL import Image
    default_config=Path(__file__).resolve().parents[1]/'configs/qwen4-follow-local.json'
    config_path=a.config or default_config
    use_async=(a.async_perception is True) if a.config else (a.async_perception is not False)
    if not config_path.is_file(): parser.error(f'provider config not found: {config_path}')
    config=ProviderConfig.from_settings(path=config_path)
    endpoint=config.base_url.rstrip('/')
    if use_async and ':3425/' in endpoint: parser.error('--async-perception refuses the legacy 3425 endpoint; choose an explicit local Qwen4 config')
    if not a.config and (config.model!='Qwen4-35B-A3B-Parasyte' or endpoint!='http://127.0.0.1:8090/v1'):
        parser.error('bundled Qwen4 default must target exactly http://127.0.0.1:8090/v1; refusing fallback')
    if use_async and a.backend=='lumine2': parser.error('--async-perception is Qwen4-only; select servo/direct, not Lumine2')
    if a.preflight:
        info=preflight(config); print(json.dumps(info.public(),ensure_ascii=False)); return 0 if info.reachable else 1
    guide=load_follow_guide(a.guide); ids=[b.id for b in guide.guide.blocks]; start=a.start or ids[0]
    if start not in ids or a.through and (a.through not in ids or ids.index(a.through)<ids.index(start)): parser.error('unknown or reversed start/through block')
    if not 1<=a.max_steps<=160 or not 4<=a.seconds<=600: parser.error('budget: 1-160 steps and 4-600 seconds')
    if (a.execute and (not a.target or a.image)) or a.focus_once and not a.execute: parser.error('live requires --execute --target and never a saved frame; --focus-once is live only')
    if not a.execute and not a.image and not a.target:
        print(json.dumps({'mode':'guide_preview','model':config.public(),'blocks':ids,'start':start,'brief':guide.brief(start),'input_sent':False},ensure_ascii=False,indent=2)); return 0
    out=new_run(a.output_dir,'follow'); brain=FollowBrain(config)
    with ExitStack() as stack:
        if a.execute:
            try:io=stack.enter_context(live_io(a.target,a.focus_once,a.backend))
            except ForegroundUnavailable:
                # No LiveIO was yielded. We know only what this run did, not who owns other input.
                refusal={'mode':'live','target':str(a.target),'start':start,'stop_reason':'game_not_foreground','input_sent':False,'inputs_released':None,'controller_started':False,'steps':[],'milestones':[],'success_verified':False}
                _save(out/'report.json',refusal);print(json.dumps({'run':str(out),'reason':'game_not_foreground','input_sent':False,'success_verified':False},ensure_ascii=False));return 1
        elif a.image:
            im=stack.enter_context(Image.open(a.image)).convert('RGB'); io=ReadOnly(lambda:im.copy(),a.target)
        else:
            from .session import read_frame
            io=ReadOnly(lambda:read_frame(a.target,native=True),a.target)
        anchor=stack.enter_context(Image.open(a.require_start_image)).convert('RGB') if a.require_start_image else None
        dispatcher=None;options=None
        if getattr(a,'build_permit',None):
            from .follow_build import load_permit,make_builder
            permit,_,_=load_permit(a.build_permit)
            if not a.execute or start!=permit['block'] or a.through!=start: parser.error('a reviewed build permit is scoped to its single matching live block')
            dispatcher,options=make_builder(io,a.build_permit,out)
        takeoff=None
        if getattr(a,'takeoff_permit',None):
            from .follow_takeoff import load_profile,make_takeoff
            p,_=load_profile(a.takeoff_permit)
            if not a.execute or a.through!=start or p['block']!=start or dispatcher is not None:parser.error('takeoff permit requires its single matching live block; cannot combine with construction')
            takeoff=make_takeoff(io,a.takeoff_permit,out)
        runner=Runner(guide,brain,io,out,execute=a.execute,backend=a.backend,seconds=a.seconds,max_steps=a.max_steps,start_image=anchor,late_dispatcher=dispatcher,dispatch_options=options,takeoff=takeoff,async_perception=use_async)
        result=runner.run(start,a.through)
    print(json.dumps({'run':str(out),'reason':result['stop_reason'],'steps':len(result['steps']),'milestones':[x['block'] for x in result['milestones']],'error':result.get('error'),'success_verified':result['success_verified']},ensure_ascii=False)); return 0 if result['stop_reason'] in ('observation_only','quest_complete','through_block_verified') else 1
