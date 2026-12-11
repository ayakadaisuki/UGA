"""Structured, image-only relative navigation decisions for chest search."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import time

from .gs_client import GameScalingError, _image_url, _port
from .planner import PlannerError, _json, _post


SYSTEM_PROMPT = (
    'Navigate in Genshin Impact from the complete current screenshot. Find the '
    'nearest unopened, unsealed exquisite chest. Judge chest and traversable '
    'ground from the main scene; the minimap is optional corroboration, never a '
    'prerequisite. Return exactly one JSON object with target_bearing_deg, '
    'travel_bearing_deg, approach, confidence, target_visible, target_kind, '
    'path_clear. Both bearings are signed camera-relative horizontal angles: '
    '-180 is left, +180 is right. When target_visible is true, target_bearing_deg '
    'points toward the visible chest. When target_visible is false, target_bearing_deg '
    'is your model-selected camera search/scan direction from the current scene, not '
    'a claim that the chest has been found; choose a nonzero scan bearing whenever the '
    'current corridor exploration budget requires a different view. travel_bearing_deg '
    'is the clearest traversable direction that makes progress toward the objective, '
    'and may differ from target_bearing_deg to go around an obstacle. If no chest is visible, '
    'choose a deliberate search heading from visible surroundings rather than a '
    'fixed route. When bounded route instructions are supplied in the user context, '
    'use them to choose the next camera-relative heading and movement, while checking '
    'every instruction against the current frame; do not ignore a guide merely because '
    'the chest is not currently visible. When the chest-marker pursuit gate is closed, do not '
    'approach a target without that gate. However, the bounded pre-acquisition exploration '
    'phase may still move before any chest marker is found: only when target_visible is false, '
    'approach is not_found or far, path_clear is true, confidence is at least 0.30, and the '
    'walking heading is within 15 degrees of straight ahead, choose that short exploration step. path_clear refers '
    'only to the immediate walking corridor. Otherwise choose a camera-only turn or stop. '
    'When the guide or bounded policy context defines a one-time turn that has already been '
    'executed and reobserved, do not repeat it; use only bounded corrections from the latest '
    'frame. 路线与阶段上下文优先于一般搜索建议：若当前阶段明确要求原地转身，且前向许可关闭，'
    '只返回一个基于当前画面的非零水平镜头方位。完成一次转身并检查新帧后，不得重复大幅转动，'
    '只能按最新画面作不超过20度的小幅校正；达到相位预算后停止。宝箱未在画面中时先探索改变环境，'
    '不要等宝箱或标记出现才移动：仅当 approach 为 not_found/far、target_visible=false、path_clear=true、'
    'confidence>=0.30 且 travel_bearing_deg 在正前方±15度内时，使用当前可见安全地面作短步探索；执行层会把它限制为 '
    'W-only、单步不超过120毫秒；同一方向连续探索最多5步，之后需先做模型选定的镜头扫描，再重新观察。'
    '否则只转镜头或停止。path_clear=false 表示不能步行。 '
    'When the frame is usable, do not return zero confidence or zero bearings merely because no chest is visible: estimate a '
    'traversable heading from the scene and state uncertainty honestly. Use zero confidence '
    'only when the frame itself is unusable. approach is one of not_found, far, medium, near, interaction, '
    'blocked, uncertain. Use interaction only when the correct closed chest is '
    'at native interaction range. target_kind is exquisite_chest, other, or '
    'unknown. path_clear is whether the route in travel_bearing_deg is visibly '
    'traversable. confidence is a number from 0 to 1; target_visible and '
    'path_clear are booleans. A floating marker alone is not proof of a chest. '
    'Do not interact, open the chest, attack, use skills, switch characters, or '
    'open menus. Output JSON only, no prose or additional fields.'
)


@dataclass(frozen=True, slots=True)
class NavigationDecision:
    target_bearing_deg: float
    travel_bearing_deg: float
    approach: str
    confidence: float
    target_visible: bool
    target_kind: str
    path_clear: bool

    def trace(self) -> dict:
        return {'target_bearing_deg': self.target_bearing_deg,
                'travel_bearing_deg': self.travel_bearing_deg,
                'approach': self.approach, 'confidence': self.confidence,
                'target_visible': self.target_visible, 'target_kind': self.target_kind,
                'path_clear': self.path_clear}


def parse_navigation_response(data: bytes) -> NavigationDecision:
    try:
        payload = _json(data)
    except PlannerError as exc:
        raise GameScalingError('invalid navigation JSON response') from exc
    choices = payload.get('choices') if type(payload) is dict else None
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        raise GameScalingError('expected one completed navigation response')
    choice = choices[0]
    message = choice.get('message')
    if (choice.get('finish_reason') != 'stop' or choice.get('truncated', False) is not False
            or type(message) is not dict or message.get('role') != 'assistant'
            or message.get('tool_calls') or message.get('function_call')
            or message.get('refusal') or type(message.get('content')) is not str):
        raise GameScalingError('incomplete or invalid navigation response')
    content = message['content'].strip()
    fenced = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', content, re.IGNORECASE)
    if fenced:
        content = fenced.group(1)
    try:
        value = _json(content)
    except PlannerError as exc:
        raise GameScalingError('invalid navigation decision') from exc
    fields = {'target_bearing_deg', 'travel_bearing_deg', 'approach', 'confidence',
              'target_visible', 'target_kind', 'path_clear'}
    if type(value) is not dict or set(value) != fields:
        raise GameScalingError('navigation decision fields do not match the contract')
    target_bearing, travel_bearing, confidence = (value['target_bearing_deg'],
                                                   value['travel_bearing_deg'],
                                                   value['confidence'])
    if any(type(number) not in (int, float) or not math.isfinite(number)
           for number in (target_bearing, travel_bearing, confidence)):
        raise GameScalingError('navigation decision contains a non-finite number')
    if (not -180 <= target_bearing <= 180 or not -180 <= travel_bearing <= 180
            or not 0 <= confidence <= 1
            or type(value['approach']) is not str or value['approach'] not in
            {'not_found', 'far', 'medium', 'near', 'interaction', 'blocked', 'uncertain'}
            or type(value['target_kind']) is not str or value['target_kind'] not in
            {'exquisite_chest', 'other', 'unknown'}
            or type(value['target_visible']) is not bool or type(value['path_clear']) is not bool):
        raise GameScalingError('navigation decision contains an invalid value')
    return NavigationDecision(float(target_bearing), float(travel_bearing), value['approach'],
                              float(confidence), value['target_visible'], value['target_kind'],
                              value['path_clear'])


class ChestNavigationClient:
    """One-frame local vision request; never has access to game input."""
    def __init__(self, *, base_url='http://127.0.0.1:18081/v1', model='GameScaling-9B-S3',
                 image_size=(1280, 720), timeout_s=30, max_tokens=192):
        try:
            self.port = _port(base_url)
        except PlannerError as exc:
            raise GameScalingError('expected an IPv4 loopback HTTP /v1 endpoint') from exc
        if type(model) is not str or not model.strip() or len(model) > 256:
            raise GameScalingError('invalid model identifier')
        if (type(image_size) is not tuple or len(image_size) != 2
                or any(type(v) is not int or not 1 <= v <= 4096 for v in image_size)):
            raise GameScalingError('invalid image size')
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 120:
            raise GameScalingError('invalid request timeout')
        if type(max_tokens) is not int or not 32 <= max_tokens <= 1024:
            raise GameScalingError('invalid response token limit')
        self.model, self.image_size = model, image_size
        self.timeout_s, self.max_tokens = timeout_s, max_tokens
        self.wait_guard = None

    def set_wait_guard(self, guard):
        """Bind a pre/post transport safety check; the HTTP call keeps its timeout."""
        if guard is not None and not callable(guard):
            raise ValueError('wait guard must be callable or None')
        self.wait_guard = guard

    def act(self, frame, *, context='') -> NavigationDecision:
        if type(context) is not str or len(context) > 2048:
            raise GameScalingError('invalid navigation context')
        url = _image_url(frame, self.image_size)
        user_text = 'Current complete game screenshot.'
        if context:
            user_text += '\nTask context and recent dispatched movement (verify against current frame): ' + context
        body = {'model': self.model, 'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': user_text},
                {'type': 'image_url', 'image_url': {'url': url}},
            ]},
        ], 'temperature': 0.0, 'max_tokens': self.max_tokens}
        started = time.perf_counter()
        if self.wait_guard is not None:
            self.wait_guard()
        data = _post(self.port, json.dumps(body, separators=(',', ':')).encode('utf-8'), self.timeout_s)
        if self.wait_guard is not None:
            self.wait_guard()
        return parse_navigation_response(data)
