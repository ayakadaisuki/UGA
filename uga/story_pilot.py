"""Local visual quest harness. Preview by default; no global hooks or input replay."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from time import monotonic, sleep

from .gs_protocol import Chunk
from .native import NativeInput, build_plan
from .observation import describe_frame
from .quest import GUIDE, missing, read_stream_capture, same_admission, story_offer, tap
from .quest_terrain import observe_terrain
from .quest_vision import inspect, kaeya_port_opening_dialogue, norm, privacy_frame, read_labels
from .session import _compare, new_run, read_frame
from .steering import Command, Steering, wrap
from .windows import WindowRef, WindowsDesktop
from .visual_nav import VisualNavigator, NAV_KINDS, MOVE_KINDS
from .planner import PlannerError


PORT_GUIDE = GUIDE.with_name('kaeya_port_route.json')
PORT_TALK_TASKS = frozenset(('与凯亚对话', '和凯亚对话', '与凯亚交谈'))


def port_guide():
    """Read only the bundled opening leg; it supplies text, never commands."""
    data = json.loads(PORT_GUIDE.read_text(encoding='utf-8'))
    hint = data.get('hint_en') if isinstance(data, dict) else None
    if (not isinstance(hint, str) or not hint.strip() or len(hint) > 650
            or data.get('schema_version') != 1 or data.get('id') != 'kaeya-port-opening'
            or data.get('task') != '与凯亚对话'):
        raise ValueError('invalid bundled Kaeya port guide')
    return data


def entered_npc_dialogue(scene):
    # A gold speaker with OCR text is independent of whether choices or the
    # continue control are readable. No further story input is needed here.
    speaker, sep, line = scene.text.partition('|')
    return (scene.kind in ('dialogue', 'options_unreadable') and bool(sep)
            and bool(norm(speaker)) and len(norm(line)) >= 3)


def transition(old, new, kind):
    """Only count an observed semantic change. Typewriter growth is not a new line."""
    if kind == 'npc':
        return new.kind == 'dialogue'
    if new.kind in ('world', 'album'):
        return True
    if new.kind != 'dialogue':
        return False
    a, b = norm(old.text), norm(new.text)
    if kind == 'option' and old.options and not new.options:
        return True
    if kind == 'advance' and not old.options and new.options:
        return True
    return bool(a and b and not (a.startswith(b) or b.startswith(a)))


def route_bearing(img, compass):
    if not compass:
        return None
    try:
        from .port_route import read_port_route
    except ModuleNotFoundError as exc:
        if exc.name != f'{__package__}.port_route':
            raise
        return None  # No local waypoint; the tracker and terrain gates still apply.
    return read_port_route(img, compass)


def _compass(img):
    from .quest_compass import read_compass
    return read_compass(img)


def pilot(target, run_dir, *, ending='kaeya-5', execute=False, steps=90, seconds=240,
          model='GameScaling-9B-S3', base_url='http://127.0.0.1:18081/v1', capture_dir=None,
          capture=None, verify_capture=None, observe=None, compass=_compass, pathfinder=route_bearing,
          terrain=None, driver=None, cancelled=lambda: False, on_step=lambda row: None,
          on_frame=lambda img: None, pause=sleep, clock=monotonic,
          navigation='compass', nav_model='bonsai-2-27b', nav_url='http://127.0.0.1:6657/v1', navigator=None,
          observation_only=False):
    if observation_only and execute:
        raise ValueError('observation_only cannot execute input')
    if navigation not in ('compass', 'vision', 'guide'):
        raise ValueError('navigation must be compass, vision or guide')
    if not (1 <= steps <= 180 and 1 <= seconds <= 1800):
        raise ValueError('budget: 1–180 observations / 1–1800 seconds')
    opening = port_guide() if navigation == 'guide' and not observation_only else None
    visual = None
    if navigation in ('vision', 'guide') and not observation_only:
        visual = navigator or VisualNavigator(model=nav_model, base_url=nav_url,
                                               guide_hint=opening['hint_en'] if opening else None)
    guide = json.loads(GUIDE.read_text(encoding='utf-8'))
    route = next(r for r in guide['endings'] if r['id'] == ending)
    keywords = list(route['bgi_keywords'])
    native_capture = lambda ref: read_frame(ref, native=True)
    capture = capture or ((lambda ref: read_stream_capture(capture_dir)) if capture_dir else native_capture)
    # External frames never authorize a live key on their own. Cross-check against the bound HWND.
    verify_capture = verify_capture or (native_capture if capture_dir else capture)
    observed_labels=[]
    if observe is None:
        def observe(img):
            observed_labels[:]=read_labels(img)
            return inspect(img, observed_labels, guide)
    terrain = terrain or (lambda img: observe_terrain(img, model=model, base_url=base_url, bold=True))
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    report = dict(mode='live' if execute else 'preview', target=str(target), ending=None if opening else route['name'],
                  capture='bgi+window_check' if capture_dir else 'window', inputs=0, steps=[], transitions=[],
                  decision_authority=('local_visual_model_with_guide' if opening else
                                      'local_visual_model' if visual else 'visual_compass_and_route_rules'),
                  navigation=navigation, navigation_model=nav_model if visual else None,
                  terrain_model=model, reached_npc=False,
                  terrain_policy='most_likely_short_step_v2', movement_input='timed_continuous_hold_then_release',
                  confirmed_ending=False, stop_reason='step_budget', run_dir=str(run_dir.resolve()))
    if opening:
        report.update(goal='kaeya_dialogue', navigation_guide=opening['id'],
                      verified_npc_dialogue=False, arrival_evidence=None, guide_refreshes=0,
                      model_selected_movement_inputs=0)
    last_refresh = float('-inf')
    trace = run_dir/'trace.jsonl'
    start = clock(); nav = Steering(); task = None; pending = None; misses = 0; last_img = None
    recent_opening_move = None
    distance_state = {'task': None, 'accepted': None, 'raw': None}

    def observe_scene(img):
        scene = observe(img)
        if opening and scene.kind == 'unknown':
            scene = kaeya_port_opening_dialogue(img, observed_labels) or scene
        distance_state['raw'] = scene.distance
        if scene.kind!='world' or scene.text!=distance_state['task']:
            distance_state.update(task=scene.text if scene.kind=='world' else None, accepted=None)
        previous = distance_state['accepted']
        if scene.kind=='world' and scene.distance is not None:
            # The runner sends at most one short move between these captures.
            # A missing leading digit is not a 100m teleport toward the quest.
            if previous is not None and abs(scene.distance-previous)>12:
                return replace(scene, distance=None, vertical=None)
            distance_state['accepted'] = scene.distance
        return scene

    def guard():
        if cancelled(): raise RuntimeError('cancelled')
        if clock()-start >= seconds: raise RuntimeError('deadline')
        if execute and driver.stop_requested(): raise RuntimeError('f8')
        if execute and not driver.is_target_active(): raise RuntimeError('target_inactive')

    def view(capture_fn, *, transition_retry=False):
        for attempt in range(6 if transition_retry else 1):
            if attempt:
                pause(.45)
                guard()
            img = privacy_frame(capture_fn(target)); img.thumbnail((2560,1440))
            if describe_frame(img)['quality'] == 'usable':
                return img
        raise RuntimeError('unusable_frame')

    def record(row):
        with trace.open('a', encoding='utf-8') as out:
            out.write(json.dumps(row, ensure_ascii=False)+'\n')
        on_step(dict(row))

    try:
        if execute and driver is None: driver = NativeInput(target, WindowsDesktop())
        for index in range(1, steps+1):
            guard()
            img = last_img = view(capture, transition_retry=bool(opening and (recent_opening_move or pending)))
            sc = observe_scene(img); guard()
            # The native scene can fade to black and show an establishing
            # shot before it draws dialogue. Probe without keys or replanning.
            trigger_reads = 0
            if opening and recent_opening_move and sc.kind == 'unknown':
                img.save(run_dir/f'trigger-wait-{index:03}.png')
                while (sc.kind == 'unknown' and trigger_reads < 12 and
                       clock()-recent_opening_move[-1] < 18):
                    pause(.5); guard()
                    img = last_img = view(capture, transition_retry=True)
                    sc = observe_scene(img); guard()
                    trigger_reads += 1
            ui_frame = img.copy(); ui_frame.thumbnail((480,270)); on_frame(ui_frame)
            row = dict(index=index, scene=sc.kind, text=sc.text, distance_m=sc.distance,
                       raw_distance_m=distance_state['raw'], npc=sc.npc)
            if trigger_reads:
                row['post_move_read_only_probes'] = trigger_reads
            if opening and sc.vertical:
                row['tracker_vertical'] = sc.vertical
            report['steps'].append(row)
            if index==1: img.save(run_dir/'before.png')
            if visual or sc.kind in ('unknown','options_unreadable'):
                img.save(run_dir/f'frame-{index:03}.png')
            if sc.kind=='unknown' and observed_labels:
                row['ocr_labels']=[{'text':label.text,'box':label.box} for label in observed_labels]
            try:
                if observation_only:
                    row['command'] = {'kind':'wait','value':0,'why':'observation_only'}
                    report['decision_authority'] = 'observation_only'
                    report['stop_reason'] = 'preview'
                    report['last_observation'] = {'scene':sc.kind,'distance_m':sc.distance,'text':sc.text}
                    break
                if sc.kind=='album' and opening:
                    report['stop_reason']='unsupported_menu'
                    break
                if sc.kind=='album':
                    missing(sc, guide)
                    report['confirmed_ending'] = route['name'] in sc.album
                    report['stop_reason'] = 'ending_visible_in_album' if report['confirmed_ending'] else 'album_visible'
                    break
                if sc.kind=='menu': report['stop_reason']='unsupported_menu'; break
                if pending:
                    old, offer, age = pending
                    # In the guided opening we stop at the first verified
                    # Kaeya interaction; no AutoSkip or dialogue branch input.
                    changed = entered_npc_dialogue(sc) if opening else transition(old, sc, offer.kind)
                    if changed:
                        report['transitions'].append(dict(after_input=offer.kind, before=old.text, after=sc.text, scene=sc.kind))
                        name = f'transition-{index:03}.png'
                        img.save(run_dir/name)
                        if opening:
                            report['arrival_evidence']['dialogue_frame'] = name
                            report['verified_npc_dialogue'] = True
                            report['stop_reason'] = 'npc_dialogue_verified'
                            report['last_observation'] = {'scene':sc.kind,'distance_m':sc.distance,'text':sc.text,'npc':sc.npc}
                            break
                        if offer.keyword: keywords=keywords[keywords.index(offer.keyword)+1:]
                        pending = None
                    elif age >= 5: report['stop_reason']='transition_unverified'; break
                    else:
                        pending = (old,offer,age+1); row['waiting']='transition'; pause(.38); continue
                if opening and recent_opening_move and (entered_npc_dialogue(sc) or sc.kind == 'kaeya_opening_cutscene'):
                    # A ground quest light can trigger a cutscene with no F.
                    # Only attribute it to a recent, guarded model-selected move.
                    move_index, task_text, move_kind, pre_move, move_at = recent_opening_move
                    if index-move_index <= 5 and clock()-move_at <= 20:
                        post = view(verify_capture) if capture_dir else img
                        confirmed = observe_scene(post) if capture_dir else sc
                        guard()
                        before_name = f'pre-trigger-{move_index:03}.png'
                        after_name = f'transition-{index:03}.png'
                        pre_move.save(run_dir/before_name)
                        post.save(run_dir/after_name)
                        speaker, _, line = confirmed.text.partition('|')
                        verified = (confirmed.kind == 'kaeya_opening_cutscene' or
                                    (entered_npc_dialogue(confirmed) and
                                     (norm(speaker) == '凯亚' or '凯亚' in norm(line))))
                        report['arrival_evidence'] = dict(trigger='after_model_movement',
                            movement_step=move_index, pre_move_frame=before_name,
                            pre_move_task=task_text, prompt_frame=None, dialogue_frame=after_name)
                        report['transitions'].append(dict(after_input=move_kind, before=task_text,
                            after=confirmed.text, scene=confirmed.kind))
                        report['last_observation'] = dict(scene=confirmed.kind, distance_m=confirmed.distance,
                            text=confirmed.text, npc=confirmed.npc)
                        report['verified_npc_dialogue'] = verified
                        report['stop_reason'] = ('npc_dialogue_verified' if verified else 'auto_dialogue_needs_review')
                        last_img = post
                        break
                if opening and (sc.kind not in ('world', 'unknown') or
                                (sc.kind == 'world' and sc.text not in PORT_TALK_TASKS)):
                    report['stop_reason'] = 'guide_requires_port_talk_task'
                    break
                c = local = offer = None
                if sc.kind=='world' and not sc.npc:
                    if opening and execute and clock()-last_refresh >= 6:
                        # The game's native V overlay fades before a slow VLM
                        # returns. Refresh just before the model observation.
                        # Do not bind V to the model or let an external frame
                        # alone authorize it.
                        anchor = observe_scene(view(verify_capture)) if capture_dir else sc
                        if anchor.kind != 'world' or anchor.text != sc.text or anchor.npc:
                            row['waiting'] = 'guide_refresh_anchor_changed'
                            misses += 1
                            if misses >= 3:
                                report['stop_reason'] = 'unstable_fresh_anchor'
                                break
                            continue
                        guard()
                        row['guide_refresh'] = driver.execute(build_plan(tap('V')), cancel_check=guard,
                                                              carry=False, slot_ms=40)
                        report['guide_refreshes'] += 1
                        last_refresh = clock()
                        pause(.30)
                        guard()
                        img = last_img = view(verify_capture)
                        img.save(run_dir/f'guide-{index:03}.png')
                        row['guide_frame'] = f'guide-{index:03}.png'
                    if task != sc.text: nav = Steering(); task = sc.text
                    c = compass(img)
                    if visual:
                        planned_at = clock()
                        try:
                            cmd = visual.plan(img, sc, c)
                        finally:
                            if opening: row['planning_s'] = round(clock()-planned_at, 3)
                        row.update(compass=c, local_path=None, visual_decision=visual.last_decision)
                        panorama=getattr(visual,'evidence_image',None)
                        if isinstance(panorama,bytes):
                            surveyed=(visual.last_decision or {}).get('survey_views')==6
                            name=f'{"survey" if surveyed else "decision"}-{index:03}.png'
                            (run_dir/name).write_bytes(panorama)
                            row['model_image']=name
                            if surveyed:row['survey_image']=name
                    else:
                        local = pathfinder(img,c)
                        row.update(compass=c, local_path=local)
                        cmd = nav.plan(sc.distance, c, (local or c or {}).get('error_deg'), waypoint=bool(local))
                    if not visual and cmd.kind=='walk':
                        ground = terrain(img); row['terrain']=ground
                        directions = ground['safe_directions']
                        if ground['mode']!='ground' or not directions:
                            cmd=Command('wait',why='forward_footing_unconfirmed')
                        elif 'forward' not in directions:
                            side = next((d for d in ('left','right') if d in directions), None)
                            cmd = (Command('strafe', (-1 if side=='left' else 1)*min(600,cmd.value),
                                           'visible_ground_detour') if side else
                                   Command('wait',why='forward_footing_unconfirmed'))
                        # Normal walking/side-stepping does not consume stamina.
                        # A low or misread arc must not veto a grounded walk.
                else:
                    task=None
                    if sc.npc and not opening: report['reached_npc']=True
                    offer=story_offer(sc,route,keywords)
                    if offer.kind=='stop':
                        cmd=Command('wait' if sc.kind in ('unknown','options_unreadable') else 'stop', why=offer.reason)
                    else: cmd=Command(offer.kind,why=offer.keyword or offer.reason)
                row['command']=asdict(cmd)
                if cmd.kind=='stop': report['stop_reason']=cmd.why; break
                if not execute: report['stop_reason']='preview'; break
                if cmd.kind=='wait':
                    misses+=1
                    if misses>=3: report['stop_reason']=cmd.why; break
                    pause(.35); continue
                # All actions are single-shot, based on a new capture of the bound target.
                guard(); fresh_start=clock(); fresh=view(verify_capture); latest=observe_scene(fresh); guard()
                if opening and latest.kind == 'unknown':
                    # One transient OCR dropout is not a reason to reuse the
                    # old frame or to press through a login/menu. Read again.
                    pause(.16)
                    guard(); fresh=view(verify_capture); latest=observe_scene(fresh); guard()
                    row['verification_recheck'] = True
                if clock()-fresh_start > (4.5 if opening else 3.5):
                    raise RuntimeError('verification_timeout')
                if visual and cmd.kind in NAV_KINDS:
                    luma = _compare(img,fresh).get('mean_luma_delta', float('inf'))
                    ok = (latest.kind=='world' and latest.text==sc.text and not latest.npc
                          and (latest.distance is None or sc.distance is None or abs(latest.distance-sc.distance)<=4)
                          and luma<=18)
                    if opening:
                        row['fresh_anchor'] = dict(scene=latest.kind,text=latest.text,distance_m=latest.distance,
                                                   npc=latest.npc,luma_delta=None if luma==float('inf') else luma)
                elif cmd.kind in ('walk','strafe','turn'):
                    fresh_c=compass(fresh); fresh_local=pathfinder(fresh,fresh_c)
                    ok = (latest.kind=='world' and latest.text==sc.text and not latest.npc and latest.distance is not None
                          and abs(latest.distance-sc.distance)<=2 and fresh_c and bool(fresh_local)==bool(local)
                          and abs(wrap((fresh_local or fresh_c)['error_deg']-(local or c)['error_deg']))<=14
                          and _compare(img,fresh).get('mean_luma_delta', float('inf'))<=8)
                else: ok=same_admission(sc,latest,offer,route,keywords)
                if not ok:
                    row['waiting']='fresh_anchor_changed'; misses+=1
                    if misses>=3: report['stop_reason']='unstable_fresh_anchor'; break
                    continue
                if opening and cmd.kind=='npc':
                    # Save the fresh in-client F + 凯亚 prompt, not the older
                    # model frame. Reaching the prompt is not dialogue success.
                    name = f'kaeya-prompt-{index:03}.png'
                    fresh.save(run_dir/name)
                    report['reached_npc'] = True
                    report['arrival_evidence'] = {'prompt_frame':name,'prompt_npc':latest.npc,
                                                  'prompt_task':latest.text,'dialogue_frame':None}
                guard(); misses=0
                # One key block only, released before OCR / inference. No key carry.
                if cmd.kind=='option':
                    label=story_offer(latest,route,keywords).label
                    row['selected_text']=label.text; driver.click_at(*label.center)
                elif cmd.kind=='turn':
                    driver.apply_look(cmd.value,0)
                else:
                    moving = cmd.kind in MOVE_KINDS
                    if moving:
                        keys = {'walk':('W',), 'backstep':('S',),
                                'strafe':('A' if cmd.value<0 else 'D',),
                                'diagonal':('W', 'A' if cmd.value<0 else 'D'),
                                'jump_forward':('W',)}[cmd.kind]
                        slots = (keys+('Space',),)+(keys,)*5 if cmd.kind=='jump_forward' else (keys,)*6
                        chunk = Chunk(0,0,0,slots)
                    else:
                        chunk = tap({'npc':'F','advance':'Space','drop':'X'}[cmd.kind])
                    kw = {'slot_ms':max(10,abs(cmd.value)//6)} if moving else {}
                    row['input_style'] = 'hold' if moving else 'tap'
                    row['input'] = driver.execute(build_plan(chunk), cancel_check=guard, carry=False, **kw)
                report['inputs']+=1; row['sent']=True
                if opening:
                    recent_opening_move = None
                    if cmd.kind in MOVE_KINDS and row.get('model_image'):
                        report['model_selected_movement_inputs'] += 1
                        recent_opening_move = (index, latest.text, cmd.kind, fresh, clock())
                if visual and cmd.kind in NAV_KINDS:
                    visual.sent(sc.distance)
                elif cmd.kind in ('walk','strafe','turn'):
                    nav.sent(cmd,sc.distance,c['heading_deg'],waypoint=bool(local))
                else: pending=(sc,offer,0)
                if not visual and (index%3==0 or offer): img.save(run_dir/f'frame-{index:03}.png')
                pause(.32)
            finally: record(row)
        if execute and report['stop_reason'] not in ('npc_dialogue_verified', 'auto_dialogue_needs_review'):
            guard(); last_img=view(capture); last=observe_scene(last_img)
            report['last_observation']={'scene':last.kind,'distance_m':last.distance,'text':last.text,'npc':last.npc}
    except (RuntimeError, ValueError, OSError, PlannerError, KeyboardInterrupt) as exc:
        report['stop_reason']=str(exc)[:240] or type(exc).__name__
    finally:
        if execute and driver is not None: driver.release_all()
        if last_img is not None: last_img.save(run_dir/'last-view.png')
        report['elapsed_s']=round(clock()-start,2)
        (run_dir/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def add_arguments(p):
    p.add_argument('--target',type=WindowRef.parse,required=True)
    p.add_argument('--ending',choices=[f'kaeya-{n}' for n in range(1,6)],default='kaeya-5')
    p.add_argument('--steps',type=int,default=90); p.add_argument('--seconds',type=int,default=240)
    p.add_argument('--observation-only', action='store_true', help='read one scene without querying a model or sending input')
    p.add_argument('--execute',action='store_true'); p.add_argument('--delay',type=int,choices=range(16),default=3)
    p.add_argument('--focus-once',action='store_true',help='request foreground once at startup, never refocus after loss')
    p.add_argument('--capture-dir',type=Path); p.add_argument('--output-dir',type=Path,default=Path('artifacts'))
    p.add_argument('--model',default='GameScaling-9B-S3'); p.add_argument('--base-url',default='http://127.0.0.1:18081/v1')
    p.add_argument('--navigation', choices=('compass','vision','guide'), default='compass',
                   help='guide: visual pilot for the opening Port Ormos Kaeya dialogue only')
    p.add_argument('--nav-model', default='bonsai-2-27b')
    p.add_argument('--nav-url', default='http://127.0.0.1:6657/v1')


def command(a, parser):
    from .__main__ import _countdown
    if a.focus_once and not a.execute: parser.error('--focus-once requires --execute')
    if getattr(a,'observation_only',False) and a.execute: parser.error('--observation-only cannot execute')
    if not 1<=a.steps<=180 or not 1<=a.seconds<=1800: parser.error('invalid step / time budget')
    desktop=WindowsDesktop()
    if not any(w.ref==a.target and w.title.strip() in ('原神','Genshin Impact') for w in desktop.windows()):
        parser.error('select the visible Genshin Impact game client (not launcher)')
    driver=None
    if a.execute:
        driver=NativeInput(a.target,desktop)
        if not _countdown(driver,a.target,a.delay): return 130
        if a.focus_once and not desktop.is_active(a.target): desktop.activate(a.target)
    out=new_run(a.output_dir,'pilot')
    r=pilot(a.target,out,ending=a.ending,execute=a.execute,steps=a.steps,seconds=a.seconds,model=a.model,
            base_url=a.base_url,capture_dir=a.capture_dir,driver=driver,
            navigation=a.navigation,nav_model=a.nav_model,nav_url=a.nav_url,
            observation_only=getattr(a,'observation_only',False))
    print(json.dumps({'report':str(out/'report.json'),'inputs':r['inputs'],'stop_reason':r['stop_reason'],
                      'verified_npc_dialogue':r.get('verified_npc_dialogue',False)},ensure_ascii=True))
    if a.navigation == 'guide' and a.execute:
        return 0 if r.get('verified_npc_dialogue') else 1
    return 0 if r['stop_reason'] in ('preview','step_budget','ending_visible_in_album') else 1
