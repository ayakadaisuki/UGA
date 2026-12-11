"""Local vision navigation with measured progress and camera surveys.

Only proposes bounded commands. Capture, fresh-frame checks and input remain in
story_pilot. A stalled route is surveyed from several views before another move.
"""
from __future__ import annotations

from collections import deque
import io
import json

from PIL import Image, ImageChops, ImageDraw, ImageFont
from .planner import plan_local
from .steering import Command, wrap
from .quest_hud import climb_controls
from .quest_trail import trail_hint

# Relative mouse counts, not an assumed world yaw. Every turn is observed again.
ACTIONS = {
    'forward': (Command('walk', 900, 'visual_forward'), 'Hold W 900ms toward the center of the CURRENT camera view.'),
    'backward': (Command('backstep', 900, 'visual_retreat'), 'Hold S 900ms away from an obstruction, onto previously visited ground.'),
    'left': (Command('strafe', -900, 'visual_left_detour'), 'Hold A 900ms, CURRENT camera-relative left around an obstruction.'),
    'right': (Command('strafe', 900, 'visual_right_detour'), 'Hold D 900ms, CURRENT camera-relative right around an obstruction.'),
    'forward_left': (Command('diagonal', -900, 'visual_forward_left'), 'Hold W+A 900ms toward visible open ground on the CURRENT left.'),
    'forward_right': (Command('diagonal', 900, 'visual_forward_right'), 'Hold W+D 900ms toward visible open ground on the CURRENT right.'),
    'turn_left': (Command('turn', -240, 'visual_look_left'), 'Rotate the current camera left; no walking. Reobserve the path.'),
    'turn_right': (Command('turn', 240, 'visual_look_right'), 'Rotate the current camera right; no walking. Reobserve the path.'),
    'turn_around': (Command('turn', 720, 'visual_look_behind'), 'Rotate toward a target behind or look beyond a blocked view.'),
    'jump_forward': (Command('jump_forward', 900, 'visual_low_obstacle'), 'Hold W 900ms and tap Space to cross a visible low step. Not an obscured cliff.'),
    'drop': (Command('drop', 0, 'visual_release_climb'), 'Tap X to release a wall/tree if visibly gripping it.'),
    'wait': (Command('wait', 0, 'visual_wait'), 'Wait for loading, an unreadable view, or an impassable drop.'),
}
# Guided movement is local and measured again after each input; IDs and command kinds
# still use the same bounded input path as normal visual navigation.
GUIDED_ACTIONS = {
    **ACTIONS,
    'forward': (Command('walk', 900, 'guided_forward'), 'Hold W 900ms only on a clearly visible straight, same-level trail or bridge deck aligned with CURRENT camera center.'),
    'forward_short': (Command('walk', 450, 'guided_forward_short'), 'Hold W 450ms to approach a bend, obstacle, or narrow entrance on visible footing.'),
    'backward': (Command('backstep', 360, 'guided_retreat'), 'Hold S 360ms onto known footing to clear an obstruction.'),
    'left': (Command('strafe', -300, 'guided_left'), 'Hold A 300ms to adjust left on the current ground.'),
    'right': (Command('strafe', 300, 'guided_right'), 'Hold D 300ms to adjust right on the current ground.'),
    'forward_left': (Command('diagonal', -360, 'guided_forward_left'), 'Hold W+A 360ms toward nearby open ground ahead-left.'),
    'forward_right': (Command('diagonal', 360, 'guided_forward_right'), 'Hold W+D 360ms toward nearby open ground ahead-right.'),
    'turn_left': (Command('turn', -180, 'guided_look_left'), 'Turn the camera a little left without walking; check the trail again.'),
    'turn_right': (Command('turn', 180, 'guided_look_right'), 'Turn the camera a little right without walking; check the trail again.'),
    'turn_around': (Command('turn', 720, 'guided_look_beyond'), 'Make a larger rightward camera turn if the local trail is lost or leads out of view; do not walk.'),
    'jump_forward': (Command('jump_forward', 450, 'guided_low_obstacle'), 'Hold W 450ms and tap Space only for a visible low step with clear landing; never across a gap.'),
}
NAV_KINDS = frozenset(c.kind for c, _ in ACTIONS.values()) - {'wait'}
MOVE_KINDS = frozenset(('walk', 'strafe', 'diagonal', 'backstep', 'jump_forward'))
GUIDE_HINT_LIMIT = 650
GOAL_LIMIT = 2048  # plan_local's validation limit
_GUIDE_POLICY = (
    'Follow the bright GOLDEN STAR-DOT TRAIL at the player\'s feet. '
    'Trace continuous dots around bends even if the floating quest diamond points elsewhere; never steer by it. '
    'Prefer same-level walkways and reachable bridge decks. Use stairs/ramps that visibly connect. Avoid walls, gaps, drops. '
    'If dots fade, follow the guide only on visible terrain. Drop only if climbing; look if footing is unclear. '
    'A grounded quest light pillar may start dialogue on approach; use connected footing. Never identify a bystander as Kaeya. '
    'Brief scene and reason: trail direction or loss, footing/obstacle, and action evidence.'
)
_GUIDE_CURRENT = (
    'Infer left/right from CURRENT, not the guide. W center, A/D strafe, W+A/W+D diagonal. '
    'Turn to align with an off-center trail instead of chaining diagonals; then use longer W on clear straight footing. '
    'Reobserve; unchanged quest distance does not prove a stall. '
    'Near-feet inset is CURRENT; ground_change_pct measures view change only.'
)
_GUIDE_SURVEY = (
    'Compare all six views from the SAME position for continuous stars and traversable passages. '
    'Use face_view_N to face a remembered view and reobserve; walk only in CURRENT.'
)


def _kind(action):
    return GUIDED_ACTIONS[action][0].kind if action in GUIDED_ACTIONS else 'turn'


def _ground_sample(image):
    # Sample both sides of the player between the HUD and the bottom overlays.
    # Downsampling damps isolated sparkles; this measures view change, not travel.
    w, h = image.size
    return tuple(image.crop((round(left*w), round(.38*h), round(right*w), round(.86*h)))
                 .convert('L').resize((48, 48), Image.Resampling.BOX)
                 for left, right in ((.17, .42), (.58, .83)))


def _ground_change(before, image):
    changed = sum(sum(ImageChops.difference(a, b).histogram()[13:])
                  for a, b in zip(before, _ground_sample(image)))
    return round(100 * changed / (2 * 48**2), 1)


def _guide_context(hint, task, distance, views, stalls, settled_view, history, *, cue=None, vertical=None):
    # The policy and full hint are required. Admit optional context as whole
    # fields/records so the 2048-character planner cap cannot cut either of them.
    context = f'{_GUIDE_POLICY}\n{_GUIDE_CURRENT}'
    if views:
        context += f'\n{_GUIDE_SURVEY}'
    elif settled_view:
        context += '\nJust faced a surveyed route; verify the CURRENT footing and try that passage.'
    context += f'\nRoute guide (advisory):\n{hint}'
    context += f'\nQuest distance_m={distance}; suspected stalls={stalls}.'
    if vertical in ('higher', 'lower'):
        context += f' HUD says target is {vertical}; find a connected change in level.'
    if cue:
        context += (f"\nPixel cue, CURRENT only: {cue['point_count']} coherent gold dots; lower end "
                    f"{cue['near_band']} ({cue['near_x']:.0%} width), upper end "
                    f"{cue['far_band']} ({cue['far_x']:.0%}). Confirm with pixels; follow the bend, not a diagonal shortcut.")
    task_field = f'\nTask={json.dumps(task, ensure_ascii=False)}'
    if len(context) + len(task_field) <= GOAL_LIMIT:
        context += task_field
    # Automatic sweeps are already represented by the survey tiles. Keep fresh
    # movement evidence visible rather than spending the budget on sweep inputs.
    history = [entry for entry in history if entry['action'] not in ('survey_turn','face_survey_view')]
    for start in range(len(history)):
        field = '\nRecent executed inputs/results=' + json.dumps(history[start:], separators=(',', ':'))
        if len(context) + len(field) <= GOAL_LIMIT:
            context += field
            break
    return context


class VisualNavigator:
    def __init__(self, *, model='bonsai-2-27b', base_url='http://127.0.0.1:6657/v1',
                 proposer=plan_local, timeout_s=30, survey_after=2, guide_hint=None):
        if guide_hint is not None and (not isinstance(guide_hint, str) or not guide_hint.strip()
                                       or len(guide_hint)>GUIDE_HINT_LIMIT):
            raise ValueError(f'guide_hint must be non-empty text of at most {GUIDE_HINT_LIMIT} characters')
        self.guide_hint = guide_hint
        self.model, self.base_url, self.proposer, self.timeout_s = model, base_url, proposer, timeout_s
        self.survey_after=survey_after
        self.wait_proposals=0
        self.history = deque(maxlen=8)
        self.stalls = self.looks = self.escape_left = 0
        self.last_action = self.last_command = self.pending = self.last_decision = None
        self.survey_views = []
        self.survey_active = self.survey_capture_due = False
        self.survey_pose = 0
        self.survey_direction = 1
        self.moves_since_survey = 3
        self.face_goal = None
        self.face_attempts = 0
        self.evidence_image = None
        self.task = None
        self.climb_release_sent=False
        self._candidate_ground = self._pending_ground = self._last_input_evidence = None

    def _choose(self, action, command, decision):
        self.last_action, self.last_command = action, command
        self.last_decision = dict(decision, progress_stalls=self.stalls)
        if self._last_input_evidence is not None:
            self.last_decision['last_input_evidence'] = self._last_input_evidence
        return command

    def _remember_view(self, image, compass):
        frame = image.copy(); frame.thumbnail((768,432))
        self.survey_views.append({'image':frame, 'heading':(compass or {}).get('heading_deg'),
                                  'pose':self.survey_pose})

    def _survey_turn(self):
        value = 900*self.survey_direction
        return self._choose('survey_turn',Command('turn',value,'stalled_camera_survey'),
                            {'action_id':'survey_turn','scene':f'卡住后环视：已记录 {len(self.survey_views)}/6 个视角',
                             'reason':'先转动视角收集周围道路与障碍，完成后比较多个方向再移动。',
                             'survey_views':len(self.survey_views),'turn_counts':value})

    def _face_turn(self, view, compass):
        heading = (compass or {}).get('heading_deg')
        if view['heading'] is not None and heading is not None:
            error = wrap(view['heading']-heading)
            if abs(error)<12:return None
            counts = round(error*15)
        else:
            counts = view['pose']-self.survey_pose
            if abs(counts)<120:return None
        return Command('turn',max(-900,min(900,counts)),'face_surveyed_path')

    @staticmethod
    def _trail_detail(frame, image, draw, font, y):
        w, h = image.size
        detail = image.crop((round(.27*w), round(.69*h), round(.80*w), round(.90*h)))
        detail.thumbnail((1020, frame.height-y-24))
        draw.text((5,y+2),'CURRENT NEAR-FEET DETAIL',font=font,fill='white')
        frame.paste(detail,(0,y+24))

    def _model_frame(self, image, compass):
        guided = self.guide_hint is not None
        if not self.survey_views:
            # Keep the full route view plus readable posture/controls from the
            # SAME capture. A small full-frame thumbnail hid the climbing pose
            # behind leaves in the recorded 89m case.
            w,h=image.size
            frame=Image.new('RGB',(1536,864),'#121c26')
            draw=ImageDraw.Draw(frame);font=ImageFont.load_default(size=18)
            main=image.copy();main.thumbnail((1152,648));frame.paste(main,(0,24))
            draw.text((5,2),'CURRENT GAME VIEW',font=font,fill='white')
            player=image.crop((round(.37*w),round(.29*h),round(.63*w),round(.92*h)))
            player.thumbnail((384,560));frame.paste(player,(1152,24))
            draw.text((1157,2),'PLAYER POSTURE',font=font,fill='white')
            controls=image.crop((round(.76*w),round(.82*h),round(.94*w),round(.962*h)))
            controls.thumbnail((480,188));frame.paste(controls,(1030,660))
            draw.text((1035,636),'CURRENT ACTION CONTROLS',font=font,fill='white')
            if guided:
                self._trail_detail(frame, image, draw, font, 680)
            return frame,[]
        # The sixth tile is always fresh. The other five retain the actual
        # observations collected while the player remained at this position.
        views=self.survey_views[:5]
        sheet=Image.new('RGB',(1536,864 if guided else 624),'#111923');draw=ImageDraw.Draw(sheet)
        font=ImageFont.load_default(size=18)
        notes=[]
        for i,view in enumerate([*views,{'image':image,'heading':(compass or {}).get('heading_deg')} ]):
            x=(i%3)*512;y=(i//3)*312
            source=view['image'];w,h=source.size
            box=(.03,.17,.97,.97) if guided else (.12,.09,.83,.90)
            tile=source.crop(tuple(round(f*size) for f,size in zip(box,(w,h,w,h))))
            tile.thumbnail((512,288))
            sheet.paste(tile,(x+(512-tile.width)//2,y+24))
            title=f"VIEW {i+1}" if i<5 else 'CURRENT VIEW'
            heading=view['heading']
            if heading is not None:title+=f' yaw {heading:.0f}'
            draw.text((x+5,y+3),title,fill='white',font=font)
            notes.append({'view':i+1 if i<5 else 'current','heading':heading})
        if guided:
            self._trail_detail(sheet, image, draw, font, 624)
        return sheet,notes

    def plan(self, image, scene, compass=None):
        guided = self.guide_hint is not None
        self.evidence_image = self._candidate_ground = self._last_input_evidence = None
        if self.task is not None and scene.text!=self.task:
            self.history.clear();self.pending=None;self.stalls=self.looks=self.escape_left=0
            self.survey_views=[];self.survey_active=self.survey_capture_due=False;self.face_goal=None
            self.climb_release_sent=False
            if guided:
                self._pending_ground = None
                self.wait_proposals = 0
                self.moves_since_survey = 3
        self.task=scene.text
        distance=scene.distance
        if self.pending is not None:
            previous,action=self.pending
            delta=previous-distance if previous is not None and distance is not None else None
            observed = {'action':action,'before_m':previous,'after_m':distance,'progress_m':delta}
            if _kind(action) in MOVE_KINDS:
                if not guided and delta is not None:
                    self.stalls = self.stalls+1 if delta<=0 else 0
                elif guided and self._pending_ground is not None:
                    change = _ground_change(self._pending_ground, image)
                    observed['ground_change_pct'] = change
                    # A signed distance gain/loss can accompany a legitimate
                    # bend or detour. Recover when the view AND distance stay still.
                    self.stalls = self.stalls+1 if change<5 and delta in (None, 0) else 0
                    self._last_input_evidence = observed
            self.history.append(observed)
            self.pending = self._pending_ground = None
        if self.stalls>=14:return Command('stop',why='visual_recovery_exhausted')
        climb=climb_controls(image)
        if climb['climbing']:
            if not self.climb_release_sent:
                self.survey_views=[];self.survey_active=self.survey_capture_due=False;self.face_goal=None
                return self._choose('drop',ACTIONS['drop'][0],{'action_id':'drop',
                    'reason':'Both climbing-release HUD icons match the saved in-client reference; release grip before moving.',
                    'posture_evidence':climb})
            return self._choose('wait',ACTIONS['wait'][0],{'action_id':'wait',
                'reason':'Climbing HUD remains after one release; reobserve rather than repeat or move.',
                'posture_evidence':climb})
        self.climb_release_sent=False

        if self.survey_active:
            if self.survey_capture_due:
                self._remember_view(image,compass);self.survey_capture_due=False
            if len(self.survey_views)<6:return self._survey_turn()
            self.survey_active=False
        elif not self.survey_views and ((self.stalls>=self.survey_after and self.moves_since_survey>=2)
                                       or self.wait_proposals>=2 or (guided and self.looks>=6)):
            self.survey_active=True;self.moves_since_survey=0;self.survey_pose=0;self.wait_proposals=0
            self.survey_direction*=-1
            self._remember_view(image,compass)
            return self._survey_turn()

        settled_view=False
        if self.face_goal is not None:
            cmd=self._face_turn(self.face_goal,compass)
            if cmd is not None and self.face_attempts<4:
                return self._choose('face_survey_view',cmd,{'action_id':'face_survey_view',
                    'reason':'继续转向模型从环视画面中选出的可行道路；每次转动后重新确认朝向。',
                    'turn_counts':cmd.value})
            settled_view=cmd is None
            self.face_goal=None;self.survey_views=[];self.looks=0

        allowed = (GUIDED_ACTIONS if guided else ACTIONS).copy()
        if settled_view and not guided:
            # A survey must lead to a local route attempt, not another choice
            # between the same two remembered views. Still permit drop or wait.
            allowed={k:v for k,v in allowed.items() if v[0].kind!='turn'}
        if self.stalls>=2 and (not guided or _kind(self.last_action) in MOVE_KINDS):
            allowed.pop(self.last_action,None)
        if not guided and self.looks>=3 and not self.survey_views and (not compass or abs(compass.get('error_deg',0))<35):
            allowed={k:v for k,v in allowed.items() if v[0].kind!='turn'}
        if self.escape_left:
            allowed={k:v for k,v in allowed.items() if k not in ('forward','forward_short','forward_left','forward_right','jump_forward')}
        for i,view in enumerate(self.survey_views[:5]):
            cmd=self._face_turn(view,compass)
            if cmd is not None:
                allowed[f'face_view_{i+1}']=(cmd,f'Face the open route shown in VIEW {i+1}; turn only, then observe before walking.')
        frame,views=self._model_frame(image,compass)
        data=io.BytesIO();frame.save(data,format='PNG')
        self.evidence_image=data.getvalue()
        cue = trail_hint(image) if guided else None
        if guided:
            context = _guide_context(self.guide_hint, scene.text, distance, views, self.stalls,
                                     settled_view, self.history, cue=cue, vertical=getattr(scene,'vertical',None))
            if views:
                # Keep precise local moves when the clearest passage is slightly
                # off-center in CURRENT; remembered tiles still require facing first.
                keep = {'forward','forward_short','forward_left','forward_right','left','right','drop','wait'}
                allowed = {k:v for k,v in allowed.items() if k in keep or k.startswith('face_view_')}
        else:
            context = self._vision_context(scene.text, distance, compass, views, settled_view)
            if views:
                keep={'forward','drop','wait'}
                allowed={k:v for k,v in allowed.items() if k in keep or k.startswith('face_view_')}
        decision=self.proposer(self.base_url,self.model,context,self.evidence_image,
                               [{'id':k,'description':v[1]} for k,v in allowed.items()],
                               timeout_s=self.timeout_s,use_json_schema=True)
        selected=decision['action_id']
        if selected not in allowed:raise ValueError('visual navigator returned an unavailable action')
        cmd=allowed[selected][0]
        if selected.startswith('face_view_'):
            self.face_goal=self.survey_views[int(selected.rsplit('_',1)[1])-1];self.face_attempts=0
        elif cmd.kind=='turn' and not guided:
            error=(compass or {}).get('error_deg')
            if error is not None and abs(error)>35 and (cmd.value*error>0 or selected=='turn_around'):
                amount=min(900,max(240,round(abs(error)*15)))
                cmd=Command('turn',amount if error>0 else -amount,cmd.why)
        if cmd.kind=='turn':decision=dict(decision,turn_counts=cmd.value)
        if views:decision=dict(decision,survey_views=6)
        if guided:
            decision=dict(decision, trail_hint=cue)
        if guided and cmd.kind in MOVE_KINDS:
            self._candidate_ground = _ground_sample(image)
        self.wait_proposals=self.wait_proposals+1 if cmd.kind=='wait' else 0
        return self._choose(selected,cmd,decision)

    def _vision_context(self, task, distance, compass, views, settled_view):
        bearing=({k:compass[k] for k in ('error_deg','heading_deg','target_deg') if k in compass} if compass else None)
        if views:
            return (
                'Choose the clearest TRAVERSABLE passage from six camera views taken at the SAME position. '
                'The centered woman/avatar in every tile is the PLAYER, not the quest NPC. '
                'First escape the blocked area. Look for continuous ground, a road, a cave opening, visible sky/horizon. '
                'Reject solid rock walls, tree trunks, stacked crates and cobweb-covered walls. '
                'If in a cave, choose its visible EXIT even when that heading points AWAY from the quest. '
                'A quest behind a wall cannot be reached by facing that wall. Compare the actual terrain in ALL six tiles. '
                'Select face_view_N to face that tile. Select forward only if the CURRENT tile has the best passage; '
                'drop only if visibly hanging; wait only if no passage is visible. '
                f'Quest distance_m={distance}; views={json.dumps(views)}; camera={json.dumps(bearing)}. '
                'Explain the visible passage/obstacle, not a guessed NPC identity.'
            )
        return (
            'First establish PLAYER locomotion from visible pose and CURRENT ACTION CONTROLS. '
            'X release + Space climb-jump and hands gripping or feet hanging means CLIMBING: choose drop FIRST. '
            'W/A/D while gripping keeps climbing; release, then retreat/strafe onto open ground. '
            'The posture/controls insets are enlarged crops of the SAME current frame, not other views. '
            'Reach Kaeya via GOLD quest diamond. W goes toward CURRENT camera center, A/D strafe, S retreats. '
            'Positive camera error means target RIGHT; negative LEFT; >90 means behind. '
            'A floating pet is not a glider. Detour around trunks/walls, follow a road/bridge instead of a cliff. '
            'Do not repeat a failed route. If several views are shown, compare ALL the surveyed directions '
            'for an open road or way around the obstacle. face_view_N faces that tile before moving. '
            'Movement actions always refer to the tile marked CURRENT, never to a remembered tile. '
            'Use the supplied distance_m, not a guessed reading of small digits in the image. '
            'A task saying TALK does not mean dialogue has started. In WORLD, visible bystanders are not confirmed Kaeya. '
            'Moving temporarily away from the target is useful to get around a wall. '
            'Dialogue is handled separately. Give short factual scene and reason.\n'
            f'Task={task}; distance_m={distance}; camera={json.dumps(bearing)}; '
            f'failed_moves={self.stalls}; views={json.dumps(views)}; '
            f'just_faced_surveyed_route={settled_view}. If just faced, assess the CURRENT ground and attempt that route.\n'
            f'Actual recent inputs/results={json.dumps(list(self.history),ensure_ascii=False,separators=(",",":"))}.'
        )[:GOAL_LIMIT]

    def sent(self, distance):
        self.pending=distance,self.last_action
        self._pending_ground = self._candidate_ground
        kind=self.last_command.kind
        self.looks=self.looks+1 if kind=='turn' else 0
        if kind=='turn':
            self.survey_pose+=self.last_command.value
            if self.last_action=='survey_turn':self.survey_capture_due=True
            if self.face_goal is not None:self.face_attempts+=1
        if self.last_action=='drop':self.escape_left=2;self.climb_release_sent=True
        elif kind in MOVE_KINDS:self.escape_left=max(0,self.escape_left-1)
        if kind in MOVE_KINDS or self.last_action=='drop':
            self.survey_views=[];self.face_goal=None;self.face_attempts=0
            if kind in MOVE_KINDS:self.moves_since_survey+=1
