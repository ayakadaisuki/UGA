"""Model-owned chest search. No route, locator, target template or servo imports.

Environment setup may randomize the camera; after that EVERY look/walk is a
model proposal. The injected witness can veto or verify a stop, never propose
an action or supply policy context. No interaction primitive is available.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import io
import json
import math
from pathlib import Path
import random
from time import monotonic, sleep

from .gs_protocol import Chunk, KEY_VOCAB
from .native import build_plan
from .chest_navigation import ChestNavigationClient, NavigationDecision
from .gs_client import GameScalingClient, build_system_prompt
from .observation import describe_frame
from .planner import PlannerError, plan_local

TASK = '找到附近未封印、尚未开启的精致宝箱，在能交互的位置停下。不要打开宝箱。'
RULES = (
    '你正在控制原神角色。只依据当前游戏画面、游戏原生HUD和你自己的近期记录决定下一步。'
    '每次重新检查本帧；之前的猜测不是事实，不能照抄为已见目标。'
    '初始视角未知，主图既无箱体也无白色宝箱标时才用较大幅转动原地搜寻。主图已见白标时停止大幅环视，改用小幅转动对准并短步接近查证。'
    '原生小地图及画面边缘的白色宝箱标可帮助选择观察方向；黄色菱形是任务标记。方向标不是箱体，也不能证明未封印。'
    '普通木箱、NPC、神像不是目标；红色符文封印/锁住的箱子不可用。'
    '远处小箱可能看不清种类：可依据原生白色宝箱标，沿本帧可见的平坦安全通路短步接近以查证；不必在远处就读出箱名。'
    '目标或白标在画面侧边时先转镜头对准，再走；每步检查地面和目标，避开悬崖、水边、敌人、障碍物和红封印。'
    '白标居中且通路清楚时应短步查证，持续绕圈不能完成任务；近处看清箱体后继续靠近，接近时减小步长。'
    '有明确的精致宝箱交互提示且能看到未开箱体时选择finish停车。'
    '遇到战斗、悬崖风险、菜单或不可判断场景时选择abort。'
    '禁止F、攻击、跳跃、冲刺、技能、拾取和开箱。每步后自动松键重新观察。'
)


@dataclass(frozen=True)
class SearchAction:
    id: str
    description: str
    dx: int = 0
    dy: int = 0
    keys: tuple[str, ...] = ()
    ms: int = 0

    @property
    def moves(self):
        return bool(self.dx or self.dy or self.keys)


# Fixed generic motor vocabulary: neither candidates nor bounds depend on the
# witness or on where a chest actually is. Mouse values are native relative counts.
ACTIONS = (
    SearchAction('look_left_small', '原地向左微调镜头（80鼠标计数）', dx=-80),
    SearchAction('look_right_small', '原地向右微调镜头（80鼠标计数）', dx=80),
    SearchAction('look_left', '原地向左转镜头（260鼠标计数）', dx=-260),
    SearchAction('look_right', '原地向右转镜头（260鼠标计数）', dx=260),
    SearchAction('look_left_large', '原地向左较大幅环视（500鼠标计数）', dx=-500),
    SearchAction('look_right_large', '原地向右较大幅环视（500鼠标计数）', dx=500),
    SearchAction('look_up', '原地向上调整镜头（80鼠标计数）', dy=-80),
    SearchAction('look_down', '原地向下调整镜头（80鼠标计数）', dy=80),
    SearchAction('forward_short', '沿当前镜头朝向W前进200毫秒', keys=('W',), ms=200),
    SearchAction('forward', '沿当前镜头朝向W前进540毫秒', keys=('W',), ms=540),
    SearchAction('back', 'S后退300毫秒', keys=('S',), ms=300),
    SearchAction('left', 'A向左平移300毫秒', keys=('A',), ms=300),
    SearchAction('right', 'D向右平移300毫秒', keys=('D',), ms=300),
    SearchAction('observe', '原地松键，重新看一帧'),
    SearchAction('finish', '模型认为已在正确箱子的可交互位置，松键停车并申请独立验收'),
    SearchAction('abort', '无法判断或有风险，松键停止本轮'),
)
_ACTIONS = {a.id: a for a in ACTIONS}
_UNCERTAIN_SCAN_CHOICES = tuple(
    Chunk(dx, 0, 0, ((),) * 6) for dx in (-500, -260, 260, 500)
)
_MIN_NAVIGATION_CONFIDENCE = .25
_MIN_EXPLORATION_CONFIDENCE = .30
_MAX_EXPLORATION_STEP_MS = 120
_EXPLORATION_BEARING_TOLERANCE_DEG = 15
_MAX_CONSECUTIVE_EXPLORATION_STEPS = 5
_MAX_UNCERTAIN_SCANS = 12
_MAX_ROUTE_GATE_CAMERA_TURNS = 9
_ROUTE_GATE_CORRECTION_DEG = 20
_UNCERTAIN_SCAN_PROMPT = build_system_prompt(
    'Genshin Impact',
    rules=('Find a nearby unopened exquisite chest. Never open, collect, or interact. '
           'Use the current screenshot only. If no chest or white chest marker is visible, '
           'choose one allowed left or right horizontal camera turn to inspect more of the scene. '
           'Do not wait and never guess a movement direction.'),
    key_bindings={'W': 'walk forward', 'A': 'strafe left', 'D': 'strafe right'},
)


def make_uncertain_scan_client(*, base_url='http://127.0.0.1:18081/v1',
                               model='GameScaling-9B-S3', image_size=(1280, 720),
                               timeout_s=30, max_tokens=512):
    return GameScalingClient(
        _UNCERTAIN_SCAN_PROMPT, base_url=base_url, model=model, image_size=image_size,
        history_len=0, reasoning=False, keep_thought=False, max_tokens=max_tokens,
        timeout_s=timeout_s, action_choices=_UNCERTAIN_SCAN_CHOICES,
        horizontal_camera_only=True,
    )


# On repeated model no-ops, constrain the next proposal to one bounded,
# key-free horizontal camera turn. The image still determines its direction.
_CAMERA_SCAN_CHOICES = tuple(
    Chunk(dx, 0, 0, ((),) * 6) for dx in (-500, -260, -80, 80, 260, 500)
)
# Normal inference is also constrained to generic safe primitives. The model
# still chooses direction and whether to move; the witness remains an independent
# veto for every W proposal. No route, target, or witness result enters this set.
_SAFE_SEARCH_CHOICES = (
    Chunk(0, 0, 0, ((),) * 6),
    *_CAMERA_SCAN_CHOICES,
    *(Chunk(0, 0, 0, (('W',),) * count + ((),) * (6 - count))
      for count in (1, 3, 6)),
)
_LOOK_ONLY_CHOICES = (Chunk(0, 0, 0, ((),) * 6), *_CAMERA_SCAN_CHOICES)


@dataclass(frozen=True)
class Proposal:
    action: SearchAction | Chunk
    trace: dict
    commit: object = None


class DispatchInterrupted(RuntimeError):
    """A stopped dispatch, retaining confirmed input and any uncertainty."""
    def __init__(self, reason, receipt):
        super().__init__(reason)
        self.receipt = receipt


class JsonSearchPolicy:
    """Local VLM selects exactly one generic primitive. No hidden servo follows."""
    def __init__(self, *, base_url='http://127.0.0.1:6657/v1', model='bonsai-2-27b',
                 timeout_s=30, planner=plan_local, view_mode='concentric'):
        if view_mode not in ('full', 'concentric'):
            raise ValueError('view_mode must be full or concentric')
        self.base_url, self.model, self.timeout_s = base_url, model, timeout_s
        self.planner = planner
        self.view_mode = view_mode
        self.history = []

    def reset(self):
        self.history.clear()

    def set_wait_guard(self, guard):
        """Bind stop checks to a polling transport, never to the model payload."""
        bind = getattr(self.planner, 'set_wait_guard', None)
        if callable(bind):
            bind(guard)

    def act(self, frame):
        image = frame.convert('RGB').copy()
        image.thumbnail((1280, 720))
        buf = io.BytesIO()
        image.save(buf, format='PNG')
        # Retain dispatched action IDs, not self-generated visual guesses: a
        # hallucinated box description must not become a fact on the next turn.
        history = json.dumps(self.history[-8:], ensure_ascii=False, separators=(',', ':'))
        view_rules = ('第一张是完整主视野，后两张是同一帧固定中心放大图，中心和左右方向完全相同；放大图外仍以主图为准。'
                      if self.view_mode == 'concentric' else '只有一张当前完整主视野。')
        goal = TASK + '\n' + RULES + '\n' + view_rules + '先描述主图目标或白色宝箱标的位置（无/左/中/右），再选择下一步。\n近期实际操作（按时间排序；当前视野可能已不同）：' + history
        width, height = frame.size
        views = []
        # Concentric fixed crops preserve the forward axis in every image. Half-
        # frame crops caused left/right confusion even with explicit labels.
        if self.view_mode == 'concentric':
            for label, box in (
                    ('same-frame centered 1.5x zoom; center and left/right match the full view',
                     (width // 6, height // 6, width * 5 // 6, height * 5 // 6)),
                    ('same-frame centered 3x zoom; center and left/right match the full view',
                     (width // 3, height // 3, width * 2 // 3, height * 2 // 3))):
                crop = io.BytesIO()
                frame.crop(box).convert('RGB').save(crop, format='PNG')
                views.append((label, crop.getvalue()))
        response = self.planner(self.base_url, self.model, goal, buf.getvalue(),
                                [{'id': a.id, 'description': a.description} for a in ACTIONS],
                                timeout_s=self.timeout_s, use_json_schema=True, additional_views=views)
        action_id = response.get('action_id')
        if type(action_id) is not str or action_id not in _ACTIONS:
            raise PlannerError('unknown search action')
        # The transport validates these too. Bound injected planner output so the
        # policy's own memory never breaks the next request's context contract.
        trace = {'action_id': action_id, 'scene': str(response.get('scene', ''))[:240],
                 'reason': str(response.get('reason', ''))[:300]}
        return Proposal(_ACTIONS[action_id], trace, trace)

    def remember(self, proposal):
        self.history.append({'action_id': proposal.action.id})
        self.history[:] = self.history[-8:]


class GameScalingSearchPolicy:
    """Separate raw 198-ms action-block arm; no primitive conversion or repeats."""
    def __init__(self, client, *, idle_retry_context=None, constrain_safe_actions=False):
        if type(constrain_safe_actions) is not bool:
            raise ValueError('constrain_safe_actions must be a bool')
        if idle_retry_context is not None and (type(idle_retry_context) is not str
                                               or not idle_retry_context.strip()
                                               or len(idle_retry_context) > 1024):
            raise ValueError('idle_retry_context must be a non-empty string up to 1024 chars')
        self.client = client
        self.idle_retry_context = idle_retry_context
        self.constrain_safe_actions = constrain_safe_actions
        self.forward_gate = False
        self.history = []
        self.idle_streak = 0

    def set_forward_gate(self, allowed):
        """Apply an admission-only veto; never serialize witness data into context."""
        if type(allowed) is not bool:
            raise ValueError('forward gate must be a bool')
        self.forward_gate = allowed

    def reset(self):
        self.client.reset()
        set_choices = getattr(self.client, 'set_action_choices', None)
        if callable(set_choices):
            set_choices(None, horizontal_camera_only=False)
        self.history.clear()
        self.idle_streak = 0
        self.forward_gate = False

    def act(self, frame):
        # The CLI uses history_len=0. Reset as well so injected clients cannot
        # replay old screenshots; only dispatched movement decisions survive.
        self.client.reset()
        set_choices = getattr(self.client, 'set_action_choices', None)
        if callable(set_choices):
            scanning = self.idle_streak > 0
            if self.constrain_safe_actions:
                choices = (_CAMERA_SCAN_CHOICES if scanning else
                           (_SAFE_SEARCH_CHOICES if self.forward_gate else _LOOK_ONLY_CHOICES))
                set_choices(choices, horizontal_camera_only=scanning)
            else:
                # Free proposal mode: do not retain an idle-triggered scan grammar.
                set_choices(None, horizontal_camera_only=False)
        context_parts = []
        if self.history:
            context_parts.append('最近实际下发的最后一段非空动作（仅作历史参考；必须按当前画面重新选择）：' + json.dumps(
                self.history[-1:], ensure_ascii=False, separators=(',', ':')))
        if self.idle_streak:
            retry = self.idle_retry_context or (
                '请重新检查当前帧，如路径安全则选短步移动或小幅转镜头；只有确认危险时才继续等待。')
            context_parts.append(
                f'连续{self.idle_streak}次全空等待后没有位移或视角变化；空块不表示完成。' + retry)
        context = '\n'.join(context_parts)
        decision = self.client.act(frame, context=context)
        if decision.chunk is None:
            raise PlannerError('gamescaling_' + str(decision.error))
        return Proposal(decision.chunk, decision.trace(), decision)

    def remember(self, proposal):
        self.client.remember(proposal.commit)
        if is_motion(proposal.action):
            self.history.append(proposal.action.history_text)
            self.history[:] = self.history[-8:]
            self.idle_streak = 0
        else:
            self.idle_streak += 1


def navigation_action(decision, *, align_before_walk=False, forward_gate=None,
                      max_turn_deg=180, explore_before_acquisition=False,
                      exploration_turn_required=False):
    """Convert relative bearings and approach into one short camera-relative pulse."""
    if type(decision) is not NavigationDecision:
        raise TypeError('expected NavigationDecision')
    if type(align_before_walk) is not bool:
        raise ValueError('align_before_walk must be a bool')
    if forward_gate is not None and type(forward_gate) is not bool:
        raise ValueError('forward_gate must be a bool or None')
    if type(max_turn_deg) is not int or not 1 <= max_turn_deg <= 180:
        raise ValueError('max_turn_deg must be an integer in 1..180')
    if type(explore_before_acquisition) is not bool:
        raise ValueError('explore_before_acquisition must be a bool')
    if type(exploration_turn_required) is not bool:
        raise ValueError('exploration_turn_required must be a bool')
    if (decision.approach == 'interaction' and decision.target_visible
            and decision.target_kind == 'exquisite_chest' and decision.confidence >= .55):
        return _ACTIONS['finish']
    scan_direction_only = (not decision.target_visible
                           and abs(decision.travel_bearing_deg) <= 3
                           and abs(decision.target_bearing_deg) > 3)
    bearing = decision.target_bearing_deg if scan_direction_only else decision.travel_bearing_deg
    # When the chest is not visible, target_bearing is a camera search bearing,
    # never a walking direction. A nonzero search bearing produces look-only input.
    magnitude = abs(bearing)
    turn_limit = max_turn_deg * 4
    turn = max(-turn_limit, min(turn_limit, round(bearing * 4)))
    if decision.confidence < _MIN_NAVIGATION_CONFIDENCE:
        return _ACTIONS['abort']
    if scan_direction_only:
        return SearchAction('navigate', '目标未见，按模型选定方位只转镜头搜索', dx=turn)
    if decision.approach in ('blocked', 'uncertain') or not decision.path_clear:
        if not turn:
            return _ACTIONS['abort']
        return SearchAction('navigate', '路径不明，原地转向观察', dx=turn)
    if align_before_walk:
        # The independent Oasis forward gate rejects any chunk which combines
        # camera motion and W. During exploration, a small model-selected heading
        # error may be accepted for one short W pulse; all other motion stays strict.
        deadzone = 3
        if (explore_before_acquisition and forward_gate is False
                and not decision.target_visible and decision.approach in ('not_found', 'far')
                and decision.path_clear and decision.confidence >= _MIN_EXPLORATION_CONFIDENCE):
            deadzone = _EXPLORATION_BEARING_TOLERANCE_DEG
        if abs(round(bearing)) > deadzone:
            return SearchAction('navigate', '先对准可通行方向，本轮只转镜头', dx=turn)
        turn = 0  # Small bearing errors inside the selected deadzone do not mix look and W.
    elif magnitude > 55:
        return SearchAction('navigate', '先转向可通行方向，随后复核', dx=turn)
    if forward_gate is False:
        if (explore_before_acquisition and not exploration_turn_required
                and not decision.target_visible
                and decision.approach in ('not_found', 'far')
                and decision.path_clear
                and decision.confidence >= _MIN_EXPLORATION_CONFIDENCE
                and not turn):
            duration = max(70, round(_MAX_EXPLORATION_STEP_MS * (.5 + .5 * decision.confidence)))
            duration = min(_MAX_EXPLORATION_STEP_MS, duration)
            return SearchAction('explore', '目标尚未可见；沿模型确认的清晰地面短步探索',
                                keys=('W',), ms=duration)
        # If the model returns zero alignment and does not qualify an exploration
        # step, stop; never invent a camera turn or a walking direction.
        if not turn:
            return _ACTIONS['abort']
        # The model may choose the camera direction, but no translation is
        # admitted until the model-qualified exploration primitive or the
        # independent centered-marker gate opens.
        return SearchAction('navigate', '前向门控未通过，本轮仅按模型方位转镜头', dx=turn)
    if decision.approach == 'near':
        duration = 110
    elif decision.approach == 'medium':
        duration = 200
    else:
        duration = 280 if decision.target_visible else 180
    duration = max(70, round(duration * (.5 + .5 * decision.confidence)))
    return SearchAction('navigate', '按相对方位短步接近', dx=turn, keys=('W',), ms=duration)


class ChestNavigationPolicy:
    def __init__(self, client, scan_client=None, *, route_context=None,
                 align_before_walk=False, explore_before_acquisition=False):
        if route_context is not None and (
                type(route_context) is not str or len(route_context) > 1024
                or not route_context.strip()):
            raise ValueError('route_context must be non-empty text up to 1024 characters')
        if type(align_before_walk) is not bool:
            raise ValueError('align_before_walk must be a bool')
        if type(explore_before_acquisition) is not bool:
            raise ValueError('explore_before_acquisition must be a bool')
        self.client = client
        self.scan_client = scan_client
        self.route_context = route_context.strip() if route_context is not None else None
        self.align_before_walk = align_before_walk
        self.explore_before_acquisition = explore_before_acquisition
        self.wait_guard = None
        self.history = []
        self.uncertain_scans = 0
        self.forward_gate = None
        self.camera_only_turns = 0
        self.exploration_steps_since_turn = 0
        self.uses_forward_gate_admission = True

    def set_forward_gate(self, allowed):
        """Pass only the independent one-bit forward-admission state to policy."""
        if type(allowed) is not bool:
            raise ValueError('forward gate must be a bool')
        self.forward_gate = allowed

    def set_wait_guard(self, guard):
        if guard is not None and not callable(guard):
            raise ValueError('wait guard must be callable or None')
        self.wait_guard = guard
        for client in (self.client, self.scan_client):
            setter = getattr(client, 'set_wait_guard', None) if client is not None else None
            if callable(setter):
                setter(guard)

    def reset(self):
        self.history.clear()
        self.uncertain_scans = 0
        self.forward_gate = None
        self.camera_only_turns = 0
        self.exploration_steps_since_turn = 0
        if self.scan_client is not None:
            self.scan_client.reset(_UNCERTAIN_SCAN_PROMPT)

    def act(self, frame):
        if self.wait_guard is not None:
            self.wait_guard()
        context_parts = []
        if self.route_context:
            context_parts.append('Known route instructions (guide block text only; verify with the current frame):\n'
                                 + self.route_context)
            if self.forward_gate is False and self.camera_only_turns == 0:
                context_parts.append('Route phase: before walking, make the guide-prescribed rearward '
                                     'camera turn once. Choose a decisive camera-only bearing from the '
                                     'current frame. path_clear applies to walking, not turning. The chest-marker gate '
                                     'blocks target approach; bounded pre-acquisition exploration may proceed.')
            elif self.forward_gate is False and self.camera_only_turns >= _MAX_ROUTE_GATE_CAMERA_TURNS:
                context_parts.append('Route camera-only turn budget is exhausted: '
                                     + str(_MAX_ROUTE_GATE_CAMERA_TURNS)
                                     + ' turns were already executed without opening the independent gate. '
                                     'Do not choose another camera turn; use a qualified short exploration step only '
                                      'when current-frame conditions hold, otherwise stop.')
            elif self.forward_gate is False and self.camera_only_turns > 0:
                context_parts.append('Route phase: the initial rearward camera turn has already been '
                                     'dispatched and a fresh frame reobserved. Do not repeat a large turn '
                                     'or blindly repeat the same bearing. Continue from the current view '
                                     'with a small camera-only correction of at most 20 degrees chosen '
                                     'from this image. Keep target pursuit gated; only the qualified short exploration step may move. '
                                     'stop rather than spin if the bounded scan budget is exhausted.')
            if self.explore_before_acquisition and self.forward_gate is False:
                if self.exploration_steps_since_turn >= _MAX_CONSECUTIVE_EXPLORATION_STEPS:
                    context_parts.append('Straight-ahead exploration streak exhausted after '
                                         + str(_MAX_CONSECUTIVE_EXPLORATION_STEPS)
                                         + ' short W-only steps without a camera scan. Do not propose '
                                         'another straight W step. Select a nonzero target_bearing_deg '
                                         'from a visible alternate corridor or sector, set travel_bearing_deg '
                                         'to zero for a camera-only inspection, and reobserve. If no safe '
                                         'scan heading is supported by this frame, stop.')
                context_parts.append('Exploration phase: before the chest is visible, you may move a '
                                     'very short step to change the scene, but only when this frame '
                                     'shows a clearly traversable ground route and you are confident. '
                                     'Do not wait for the chest or marker to explore. Keep the camera '
                                     'aligned, use W only, and reobserve immediately. If path_clear is '
                                     'false or confidence is low, turn only if useful or stop.')
        if self.forward_gate is False:
            context_parts.append('Independent chest-marker forward gate is closed for target pursuit. '
                                 'A model-qualified short exploration step may still be allowed under '
                                 'the stated exploration rules; otherwise use a model-selected camera-only '
                                 'turn or stop. This bit does not mean a chest has been seen.')
                                 
                                 
                                 
        if self.history:
            context_parts.append('Recent dispatched actions (history only; not current scene facts): '
                                 + json.dumps(self.history[-3:], ensure_ascii=False, separators=(',', ':')))
        context = '\n'.join(context_parts)
        decision = self.client.act(frame, context=context)
        if self.wait_guard is not None:
            self.wait_guard()
        correction_cap = (_ROUTE_GATE_CORRECTION_DEG
                         if self.route_context and self.forward_gate is False
                         and self.camera_only_turns > 0 else 180)
        action = navigation_action(decision, align_before_walk=self.align_before_walk,
                                   forward_gate=self.forward_gate,
                                   max_turn_deg=correction_cap,
                                   explore_before_acquisition=self.explore_before_acquisition,
                                    exploration_turn_required=(
                                        self.forward_gate is False and self.explore_before_acquisition
                                        and self.exploration_steps_since_turn >= _MAX_CONSECUTIVE_EXPLORATION_STEPS))
        if (self.route_context and self.forward_gate is False
                and self.camera_only_turns >= _MAX_ROUTE_GATE_CAMERA_TURNS
                and action.id == 'navigate' and not action.keys):
            return Proposal(_ACTIONS['abort'], {
                'navigation': decision.trace(),
                'policy_stop': 'route_camera_turn_budget_exhausted',
                'camera_only_turns': self.camera_only_turns,
                'correction_cap_deg': correction_cap,
            }, decision)
        if action.id == 'abort' and self.scan_client is not None:
            if self.uncertain_scans >= _MAX_UNCERTAIN_SCANS:
                return Proposal(action, {'navigation': decision.trace(),
                                         'scan_fallback': 'budget_exhausted'}, decision)
            choices = (_UNCERTAIN_SCAN_CHOICES if self.uncertain_scans % 2 == 0
                       else tuple(reversed(_UNCERTAIN_SCAN_CHOICES)))
            self.scan_client.set_action_choices(choices)
            scan = self.scan_client.act(
                frame, context='The structured navigation estimate was unusable; select one camera-only scan turn.')
            chunk = scan.chunk
            if (chunk is None or chunk not in _UNCERTAIN_SCAN_CHOICES
                    or chunk.dx == 0 or chunk.dy or chunk.dz or any(chunk.steps)):
                return Proposal(action, {'navigation': decision.trace(),
                                         'scan_fallback': 'invalid_scan',
                                         'scan_error': scan.error}, decision)
            self.uncertain_scans += 1
            return Proposal(chunk, {'navigation': decision.trace(),
                                    'scan_fallback': 'camera_only',
                                    'scan_index': self.uncertain_scans,
                                    'scan_action': chunk.history_text}, scan)
        if action.id != 'abort':
            self.uncertain_scans = 0
        return Proposal(action, decision.trace(), decision)

    def remember(self, proposal):
        if type(proposal.action) is Chunk:
            self.scan_client.remember(proposal.commit)
            return
        action = proposal.action
        if self.route_context and self.forward_gate is False and action.id == 'navigate' \
                and not action.keys and (action.dx or action.dy):
            self.camera_only_turns += 1
        if action.id == 'explore':
            self.exploration_steps_since_turn += 1
        elif action.id == 'navigate' and not action.keys and (action.dx or action.dy):
            self.exploration_steps_since_turn = 0
        self.history.append({'id': action.id, 'keys': list(action.keys),
                             'look': [action.dx, action.dy], 'ms': action.ms})
        self.history[:] = self.history[-3:]


def validate_action(action, *, allowed_keys=None):
    """Validate a typed proposal and any caller-selected game-key boundary."""
    if type(action) is SearchAction:
        if action.id == 'navigate':
            if (type(action.dx) is not int or type(action.dy) is not int
                    or type(action.ms) is not int or not -720 <= action.dx <= 720
                    or not -120 <= action.dy <= 120 or not 0 <= action.ms <= 350
                    or type(action.keys) is not tuple
                    or not set(action.keys).issubset({'W', 'A', 'S', 'D'})):
                return 'invalid_navigation_motor_command'
        elif action.id == 'explore':
            if (type(action.dx) is not int or action.dx != 0
                    or type(action.dy) is not int or action.dy != 0
                    or type(action.ms) is not int or not 1 <= action.ms <= _MAX_EXPLORATION_STEP_MS
                    or type(action.keys) is not tuple or action.keys != ('W',)):
                return 'invalid_exploration_primitive'
        elif action.id not in _ACTIONS or action != _ACTIONS[action.id]:
            return 'unknown_or_modified_primitive'
        keys = action.keys
    elif type(action) is Chunk:
        keys = {key for group in action.steps for key in group}
        if allowed_keys is not None and action.dz:
            return 'wheel_not_allowed'
    else:
        return 'unknown_action_type'
    if allowed_keys is not None and not set(keys).issubset(allowed_keys):
        return 'game_key_not_allowed'
    return None


def is_motion(action):
    if type(action) is SearchAction:
        return action.moves
    return bool(action.dx or action.dy or any(action.steps))


def is_translation(action):
    if type(action) is SearchAction:
        return bool(action.keys)
    return any(key in {'W', 'A', 'S', 'D', 'Up', 'Down', 'Left', 'Right'}
               for group in action.steps for key in group)


def witness_motion_veto(action, witness, *, required=False):
    """Gate target pursuit on a centered marker; separately admit bounded W-only exploration."""
    if not required:
        return None
    if type(action) is SearchAction:
        keys = set(action.keys)
    elif type(action) is Chunk:
        keys = {key for group in action.steps for key in group}
    else:
        return None
    if not keys:
        return None
    if keys != {'W'}:
        return 'forward_only'
    if action.dx or action.dy:
        return 'forward_with_look'
    if 'forward_gate' not in witness:
        return 'motion_gate_missing' if required else None
    if type(action) is SearchAction and action.id == 'explore':
        # Exploration is model-qualified by a fresh clear-path prediction,
        # restricted to a single short W pulse, and reobserved before replanning.
        return None
    if witness.get('forward_gate') is not True:
        return 'marker_not_centered'
    return None


def randomized_look(seed):
    """Blind setup only, independent of scene/route. Never enters policy memory."""
    rng = random.Random(seed)
    yaw = rng.choice((-1, 1)) * rng.randint(300, 1700)
    pitch = rng.randint(-90, 90)
    pieces = max(1, math.ceil(abs(yaw) / 500))
    return [(round(yaw * (i + 1) / pieces) - round(yaw * i / pieces),
             pitch if i == pieces - 1 else 0) for i in range(pieces)]


def dispatch(driver, action, guard, pause=sleep, clock=monotonic):
    """Execute one request, preserving partial/uncertain input on interruption."""
    reason = validate_action(action)
    if reason:
        raise RuntimeError(reason)
    receipt = {'keys': [], 'look': [0, 0], 'completed': False,
               'input_attempted': False, 'input_confirmed': False,
               'requested_ms': (action.ms if type(action) is SearchAction else
                                33 * sum(bool(group) for group in action.steps))}
    try:
        guard()
        if type(action) is Chunk:
            # Raw native execution can stop internally before returning a receipt.
            # Without that receipt, submitted input is uncertain, never zero-proof.
            plan = replace(build_plan(action),
                           look=(round(action.dx * 1920 / 1000), round(action.dy * 1080 / 1000)))
            receipt.update(wire_look=[action.dx, action.dy], native_look=list(plan.look),
                           input_attempted=is_motion(action))
            native_receipt = driver.execute(plan, cancel_check=guard, carry=False)
            receipt.update(native_receipt, completed=True, input_confirmed=is_motion(action))
            return receipt
        if action.dx or action.dy:
            receipt['input_attempted'] = True
            driver.apply_look(action.dx, action.dy)
            receipt.update(look=[action.dx, action.dy], input_confirmed=True)
        if action.keys:
            for key in action.keys:
                receipt['input_attempted'] = True
                driver.press(key)
                receipt['keys'].append(key)
                receipt['input_confirmed'] = True
            end = clock() + action.ms / 1000
            while clock() < end:
                guard()
                pause(min(.015, max(0, end - clock())))
        receipt['completed'] = True
        return receipt
    except Exception as exc:
        raise DispatchInterrupted(str(exc), receipt) from exc
    finally:
        driver.release_all()


def frame_delta(first, second):
    """Read-only stale-frame veto, never a steering signal. Ignore animated HUD."""
    import numpy as np
    a = np.asarray(first.convert('L').resize((160, 90)), dtype=float)[18:78, 20:140]
    b = np.asarray(second.convert('L').resize((160, 90)), dtype=float)[18:78, 20:140]
    return float(np.mean(np.abs(a - b)))


def search(policy, capture, witness, out, *, driver=None, execute=False, seed=0,
           max_steps=80, seconds=420, max_idle=10, max_walk_ms=20000,
           post_setup_settle_s=0, setup_look_override=None,
           replan_on_stale=False, max_stale_replans=12, require_forward_gate=False,
           require_safe_witness=True, mask_account=True, allowed_keys=None,
           max_no_progress=None, min_progress_px=.6,
           cancelled=lambda: False, pause=sleep, clock=monotonic,
           on_step=lambda _: None):
    """One trial, with a newly randomized initial view and a clean model memory.

    witness(frame, held) returns hidden {safe, arrived, candidate, ...} evidence.
    Its result is recorded in artifacts but never given to the policy; it can
    terminate a run or veto motion, but it cannot choose/modify an action. Preview
    proposals, never inputs.
    """
    if (type(seed) is not int or type(max_steps) is not int or not 1 <= max_steps <= 180
            or type(seconds) not in (int, float) or not math.isfinite(seconds) or not 1 <= seconds <= 1800
            or type(max_idle) is not int or not 1 <= max_idle <= 30
            or type(max_walk_ms) is not int or not 1 <= max_walk_ms <= 60000
            or type(post_setup_settle_s) not in (int, float) or not math.isfinite(post_setup_settle_s)
            or not 0 <= post_setup_settle_s <= 15
            or (setup_look_override is not None and (
                type(setup_look_override) not in (tuple, list) or len(setup_look_override) > 12
                or any(type(pair) not in (tuple, list) or len(pair) != 2
                       or any(type(value) is not int for value in pair)
                       or abs(pair[0]) > 500 or abs(pair[1]) > 120
                       for pair in setup_look_override)))
            or type(replan_on_stale) is not bool or type(require_forward_gate) is not bool
            or type(require_safe_witness) is not bool or type(mask_account) is not bool
            or (allowed_keys is not None and (type(allowed_keys) not in (set, frozenset)
                                               or not allowed_keys
                                               or not allowed_keys.issubset(KEY_VOCAB)))
            or (max_no_progress is not None and (type(max_no_progress) is not int
                                                 or not 1 <= max_no_progress <= 10))
            or type(min_progress_px) not in (int, float) or not math.isfinite(min_progress_px)
            or not 0 < min_progress_px <= 20
            or type(max_stale_replans) is not int or not 1 <= max_stale_replans <= 60):
        raise ValueError('invalid search budget')
    if execute and driver is None:
        raise ValueError('execute requires an explicitly bound driver')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'report.json').exists() or (out / 'trace.jsonl').exists():
        raise ValueError('use a fresh trial directory')
    started = clock()
    report = {'protocol_version': 2, 'mode': 'live' if execute else 'preview',
              'decision_authority': 'model_only', 'witness_feedback_to_policy': False,
              'forward_gate_admission_bit_to_policy': bool(
                  getattr(policy, 'uses_forward_gate_admission', False)),
              'route_camera_turn_budget': (_MAX_ROUTE_GATE_CAMERA_TURNS
                                           if getattr(policy, 'route_context', None) else None),
              'route_camera_only_turns': 0,
              'explore_before_acquisition': bool(
                  getattr(policy, 'explore_before_acquisition', False)),
              'exploration_step_cap_ms': (_MAX_EXPLORATION_STEP_MS
                                          if getattr(policy, 'explore_before_acquisition', False) else None),
              'exploration_heading_tolerance_deg': (_EXPLORATION_BEARING_TOLERANCE_DEG
                                                    if getattr(policy, 'explore_before_acquisition', False) else None),
              'max_consecutive_exploration_steps': (_MAX_CONSECUTIVE_EXPLORATION_STEPS
                                                    if getattr(policy, 'explore_before_acquisition', False) else None),
              'exploration_actions_attempted': 0, 'exploration_actions_dispatched': 0,
              'exploration_walk_ms': 0,
              'witness_motion_gate_required': require_forward_gate,
              'witness_action_set_veto': require_forward_gate,
              'witness_safety_stop_required': require_safe_witness,
              'replan_on_stale': replan_on_stale,
              'max_stale_replans': max_stale_replans,
              'route_or_reference_to_policy': bool(getattr(policy, 'route_context', None)),
              'automatic_search_or_servo': False,
              'allowed_keys': sorted(allowed_keys) if allowed_keys is not None else None,
              'account_masked': mask_account, 'max_no_progress': max_no_progress,
              'arrived': False, 'collected': False, 'opened': 0, 'seed': seed,
              'setup_looks': list(setup_look_override) if setup_look_override is not None else randomized_look(seed), 'setup_dispatched': 0,
              'model_calls': 0, 'decisions': 0, 'model_actions_dispatched': 0,
              'model_actions_attempted': 0, 'model_actions_interrupted': 0,
              'model_actions_uncertain': 0, 'walk_requested_ms': 0,
              'movement_checks': 0, 'movement_verified': 0, 'no_progress_streak': 0,
              'stop': 'decision_budget', 'proof': [], 'model_finish_requested': False}
    trace = out / 'trace.jsonl'
    idle = 0
    stale_replans = 0
    pending_movement_position = None
    pending_movement_frame = None

    def held():
        return list(driver.held) if driver is not None else []

    def guard():
        if cancelled():
            raise RuntimeError('cancelled')
        if clock() - started >= seconds:
            raise RuntimeError('deadline')
        if execute:
            if driver.stop_requested():
                raise RuntimeError('f8')
            if not driver.is_target_active():
                raise RuntimeError('target_inactive')

    def record(row):
        row.update(t_s=round(clock() - started, 3),
                   at=datetime.now().astimezone().isoformat(timespec='milliseconds'))
        with trace.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        on_step(row)

    def verify_movement(image, observation, index):
        nonlocal pending_movement_position, pending_movement_frame
        if pending_movement_position is None and pending_movement_frame is None:
            return False
        position = observation.get('position')
        position_delta = (math.dist(pending_movement_position, position)
                          if isinstance(pending_movement_position, (tuple, list))
                          and len(pending_movement_position) == 2
                          and isinstance(position, (tuple, list)) and len(position) == 2 else None)
        image_delta = (frame_delta(pending_movement_frame, image)
                       if pending_movement_frame is not None else None)
        movement_verified = ((position_delta is not None and position_delta >= min_progress_px)
                             or (image_delta is not None and image_delta >= 1.2))
        report['movement_checks'] += 1
        report['movement_verified'] += int(movement_verified)
        report['no_progress_streak'] = 0 if movement_verified else report['no_progress_streak'] + 1
        record({'kind': 'movement_verification', 'index': index,
                'delta': round(position_delta, 3) if position_delta is not None else None,
                'frame_delta': round(image_delta, 3) if image_delta is not None else None,
                'threshold': min_progress_px, 'verified': movement_verified,
                'consecutive_failures': report['no_progress_streak']})
        pending_movement_position = pending_movement_frame = None
        if max_no_progress is not None and report['no_progress_streak'] >= max_no_progress:
            report['stop'] = 'movement_not_verified'
            record({'kind': 'stop', 'reason': report['stop']})
            return True
        return False

    def fresh(name):
        guard()
        if held():
            raise RuntimeError('held_during_observation')
        image = capture()
        guard()
        if image.size != (1920, 1080) or describe_frame(image)['quality'] != 'usable':
            raise RuntimeError('unusable_or_wrong_size_frame')
        image = image.convert('RGB').copy()
        if mask_account:
            from PIL import ImageDraw
            ImageDraw.Draw(image).rectangle((1630, 1040, 1919, 1079), fill=(0, 0, 0))
        image.save(out / name)
        return image

    def evidence(image):
        value = witness(image, held())
        guard()
        if type(value) is not dict:
            raise RuntimeError('witness_invalid')
        if require_safe_witness and value.get('safe') is not True and value.get('reason') != 'unknown_arena_position':
            raise RuntimeError('witness_safety_stop:' + str(value.get('reason', 'unknown')))
        return value

    def confirm(image, first, label):
        if not first.get('arrived'):
            return False
        image.save(out / f'{label}-1.png')
        pause(.28)
        second = fresh(f'{label}-2.png')
        proof = evidence(second)
        record({'kind': 'confirmation', 'witness': proof, 'held': held()})
        if (proof.get('arrived') and not held()
                and first.get('prompt') == proof.get('prompt')):
            report.update(arrived=bool(execute), stop='verified_dry_stop' if execute else 'preview_terminal',
                          proof=[f'{label}-1.png', f'{label}-2.png'])
            return True
        # The second frame is now the newest observation. Never resume a proposal
        # based on the older frame after contradictory terminal evidence.
        raise RuntimeError('arrival_confirmation_failed')

    wait_guard = getattr(policy, 'set_wait_guard', None)
    try:
        if callable(wait_guard):
            wait_guard(guard)
        policy.reset()
        initial = fresh('setup-before.png')
        initial_evidence = evidence(initial)
        record({'kind': 'setup_before', 'witness': initial_evidence, 'held': held()})
        if execute:
            for dx, dy in report['setup_looks']:
                guard()
                driver.apply_look(dx, dy)
                driver.release_all()
                report['setup_dispatched'] += 1
                pause(.15)
        if post_setup_settle_s:
            guard()
            pause(post_setup_settle_s)
            guard()
            record({'kind': 'setup_settled', 'seconds': post_setup_settle_s, 'held': held()})
        for index in range(1, max_steps + 1):
            image = fresh(f'frame-{index:03d}.png')
            before = evidence(image)
            record({'kind': 'observation', 'index': index, 'witness': before, 'held': held()})
            if confirm(image, before, 'terminal'):
                break
            if verify_movement(image, before, index):
                break
            guard()
            gate_policy = getattr(policy, 'set_forward_gate', None)
            if callable(gate_policy):
                # This one-bit admission veto only limits target-directed W;
                # route-qualified exploration remains separately bounded.
                gate_policy(before.get('forward_gate') is True)
            tick = clock()
            report['model_calls'] += 1
            record({'kind': 'model_call', 'index': index, 'held': held()})
            proposal = policy.act(image)
            guard()
            report['decisions'] += 1
            reason = validate_action(proposal.action, allowed_keys=allowed_keys)
            row = {'kind': 'decision', 'index': index, 'proposal': proposal.trace,
                   'latency_ms': round((clock() - tick) * 1000, 1), 'held': held()}
            if reason:
                row['rejected'] = reason
                record(row)
                raise RuntimeError('action_rejected:' + reason)
            action = proposal.action
            if type(action) is SearchAction:
                row['admitted_action'] = {'id': action.id, 'keys': list(action.keys),
                                          'look': [action.dx, action.dy], 'ms': action.ms}
            else:
                row['admitted_action'] = {'id': 'model_chunk', 'keys': sorted(
                    {key for group in action.steps for key in group}),
                    'look': [action.dx, action.dy], 'ms': 33 * sum(bool(group) for group in action.steps)}
            if type(action) is SearchAction and action.id == 'abort':
                record(row)
                report['stop'] = proposal.trace.get('policy_stop', 'model_abort')
                break
            # Recheck a real new frame after synchronous model latency. A stale
            # proposal is discarded, never converted into a corrective action.
            verify = fresh(f'verify-{index:03d}.png')
            after = evidence(verify)
            row['verification_witness'] = after
            row['frame_delta'] = round(frame_delta(image, verify), 3)
            try:
                confirmed = confirm(verify, after, 'terminal')
            except Exception as exc:
                row.update(rejected=str(exc), executed=False, held_after=held())
                record(row)
                raise
            if confirmed:
                record(row)
                break
            if row['frame_delta'] > 18:
                row['rejected'] = 'scene_changed_during_inference'
                if replan_on_stale:
                    stale_replans += 1
                    row['stale_replan'] = stale_replans
                    record(row)
                    if stale_replans >= max_stale_replans:
                        raise RuntimeError('scene_unstable_during_inference')
                    # The proposal was never dispatched. Discard it and ask the
                    # model again on the newest verified frame; stale input must
                    # never be turned into a corrective action.
                    continue
                record(row)
                raise RuntimeError('scene_changed_during_inference')
            stale_replans = 0
            if type(action) is SearchAction and action.id == 'finish':
                report.update(model_finish_requested=True, stop='model_finish_unverified')
                record(row)
                break
            veto = witness_motion_veto(action, after, required=require_forward_gate)
            if veto:
                row.update(rejected='witness_motion_gate:' + veto,
                           executed=False, held_after=held())
                retry_scan = veto == 'marker_not_centered' and callable(gate_policy)
                if retry_scan:
                    # The model's forward proposal was vetoed without dispatch;
                    # reobserve and ask it for a key-free scan, never auto-correct.
                    gate_policy(False)
                    row['replanned_after_gate_veto'] = True
                else:
                    report['stop'] = row['rejected']
                record(row)
                if retry_scan:
                    continue
                break
            moving = is_motion(action)
            idle = 0 if moving else idle + 1
            if idle >= max_idle:
                record(row)
                raise RuntimeError('model_idle_budget')
            walk_ms = (action.ms if type(action) is SearchAction and action.keys else
                       33 * sum(bool(group) for group in action.steps) if type(action) is Chunk else 0)
            if report['walk_requested_ms'] + walk_ms > max_walk_ms:
                record(row)
                raise RuntimeError('walk_budget')
            if execute:
                # Reserve the full admitted request, not a claimed held duration.
                # A stopped dispatch can already have sent input and must be logged.
                report['model_actions_attempted'] += int(moving)
                report['walk_requested_ms'] += walk_ms
                is_explore = type(action) is SearchAction and action.id == 'explore'
                report['exploration_actions_attempted'] += int(is_explore)
                if is_explore:
                    report['exploration_walk_ms'] += walk_ms
                try:
                    row['receipt'] = dispatch(driver, action, guard, pause, clock)
                except Exception as exc:
                    receipt = getattr(exc, 'receipt', {
                        'completed': False, 'input_attempted': moving,
                        'input_confirmed': False, 'requested_ms': walk_ms})
                    report['model_actions_dispatched'] += int(moving and receipt['input_confirmed'])
                    report['model_actions_interrupted'] += int(moving)
                    report['model_actions_uncertain'] += int(
                        moving and receipt['input_attempted'] and not receipt['input_confirmed'])
                    row.update(receipt=receipt, executed=None, dispatch_state='interrupted',
                               dispatch_error=str(exc), held_after=held())
                    record(row)
                    raise
                report['model_actions_dispatched'] += int(moving)
                report['exploration_actions_dispatched'] += int(is_explore)
                row['dispatch_state'] = 'completed'
                policy.remember(proposal)
                if max_no_progress is not None and is_translation(action):
                    position = after.get('position')
                    pending_movement_position = (tuple(position) if isinstance(position, (tuple, list))
                                                 and len(position) == 2 else None)
                    pending_movement_frame = verify.copy()
            row['executed'] = bool(execute)
            row['held_after'] = held()
            record(row)
            if not execute:
                report['stop'] = 'preview_one_proposal'
                break
            pause(.22)
        if (pending_movement_position is not None or pending_movement_frame is not None) and report['stop'] == 'decision_budget':
            image = fresh(f'post-action-{report["decisions"]:03d}.png')
            after = evidence(image)
            record({'kind': 'post_action_observation', 'index': report['decisions'] + 1,
                    'witness': after, 'held': held()})
            if not confirm(image, after, 'terminal'):
                verify_movement(image, after, report['decisions'] + 1)
    except Exception as exc:
        report['stop'] = str(exc)
        record({'kind': 'stop', 'reason': str(exc)})
    finally:
        if driver is not None:
            driver.release_all()
        if callable(wait_guard):
            wait_guard(None)
        report['route_camera_only_turns'] = int(getattr(policy, 'camera_only_turns', 0))
        report.update(held_after=held(), elapsed_s=round(clock() - started, 3))
        (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report
