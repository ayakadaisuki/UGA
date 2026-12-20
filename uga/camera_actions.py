"""Shared named camera actions and execution-side camera calibration.

The model-facing protocol uses literal action names. Only the native execution
boundary converts those names to the original Lumine2 mouse-count fields.
"""
from __future__ import annotations

import math
import os
import re

CAMERA_PROTOCOL = 'uga-camera-v1'
CAMERA_PROFILES = ('world', 'device')
_DIRECTIONS = {'up': (0, -1), 'down': (0, 1), 'left': (-1, 0), 'right': (1, 0)}
CAMERA_CODES = {f'{direction}_{angle}': (x * angle, y * angle)
                for direction, (x, y) in _DIRECTIONS.items()
                for angle in (1, 15, 30, 45, 90)}
CAMERA_ACTIONS = tuple(CAMERA_CODES)
CAMERA_NO_TURN = 'no_turn'
_START, _SEP, _END = '<|action_start|>', '<|action_sep|>', '<|action_end|>'


def _axis(profile: str, axis: str) -> dict:
    # One exploratory world-X measurement supports a provisional estimate. It
    # is intentionally not marked verified and does not imply anything about
    # world-Y or either device axis.
    key = f'UGA_CAMERA_{profile.upper()}_{axis}_DEG_PER_COUNT'
    provisional = profile == 'world' and axis == 'X'
    default = '0.05' if provisional else '0.12'
    scale = float(os.environ.get(key, default))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f'{key} must be finite and positive')
    evidence = os.environ.get(key + '_EVIDENCE', '').strip()
    source = key if key in os.environ else ('provisional_observation' if provisional else 'nominal')
    return {'degrees_per_count': scale, 'verified': bool(evidence),
            'source': source, 'evidence': evidence or None}


def camera_calibration(profile: str = 'world') -> dict:
    """Expose measured or provisional X and Y scales independently per view."""
    if profile not in CAMERA_PROFILES:
        raise ValueError(f'unknown camera profile: {profile!r}')
    x, y = _axis(profile, 'X'), _axis(profile, 'Y')
    verified = x['verified'] and y['verified']
    return {'profile': profile, 'x': x, 'y': y, 'verified': verified,
            'status': 'verified' if verified else 'unverified'}


def camera_delta(name: str, profile: str = 'world') -> tuple[int, int]:
    """Round only the physical count required by the selected named turn."""
    if not isinstance(name, str) or name not in CAMERA_CODES:
        raise ValueError(f'unknown camera action: {name!r}')
    x, y = CAMERA_CODES[name]
    calibration = camera_calibration(profile)
    return (round(x / calibration['x']['degrees_per_count']),
            round(y / calibration['y']['degrees_per_count']))


def camera_prompt() -> str:
    names = ', '.join(CAMERA_ACTIONS)
    return (f'镜头动作：选择一个命名档位（{names}），或选择 {CAMERA_NO_TURN} 表示本批不转镜；'
            '其后给出独立滚轮整数，0表示不操作滚轮。观察或原地转镜通常填0。单位为滚动格数，'
            '正数向上滚，负数向下滚。普通探索视角上滚拉近、下滚拉远，地形也可能挤近镜头，结合实景核对。'
            '每个动作块只选择一个档位；要连续转镜就连续输出动作块。'
            '收到转镜观察指令时，自主选择视角并对照转前转后的地标。'
            '档位名是动作指令，不是角度、像素或鼠标计数。')


def camera_prompt_template(template: str) -> str:
    """Reconcile the stock Genshin prompt with live observations and named IDs."""
    history = '你会接收按 200ms 间隔采样的连续历史画面及其对应的已执行动作。'
    if history not in template:
        raise ValueError('unrecognized upstream history instruction')
    template = template.replace(
        history,
        '历史画面采样间隔不固定；历史动作表示此前的模型输出，不保证已经执行。'
        '当前画面可能在上一批动作执行前采集，请结合新画面和执行回执判断实际变化。',
    )
    template = template.replace('其后为连续执行帧，相邻帧间隔 200 ms。',
                                '其后为近期观察，帧间隔随推理和指挥交接而变化。')
    template = template.replace('最后一轮思考代表当前计划，默认延续执行。',
                                '以最新画面中的本轮指令为当前目标，历史计划只提供背景。')
    if 'Adaptive Thinking\n\n**总体目标**' in template:
        template = template.replace('只有在当前局势发生明显变化、先前策略不再适用、需要重新判断目标或调整战术时，',
            '在总指挥要求辨认地标、反馈路线，或局势发生明显变化、需要重新判断目标或调整战术时，')
        template += ('\n总指挥交给你的本轮指令可能与历史计划不同。勘察路线时，新看到的地标和通路关系就是新信息。'
                     '请用原生文字通道向总指挥简报实际看到的地标、相对位置和接路方向，未看清的部分明确说未看清。')
    template = template.replace('dx dy wheel', 'camera_action wheel')
    template, count = re.subn(
        r'(?ms)^3\. 鼠标位移：.*?(?=^4\. 按键序列：)',
        '3. ' + camera_prompt() + '\n', template,
    )
    if count != 1:
        raise ValueError('could not replace the upstream mouse-action instructions')
    template += ('\n总指挥指定本轮局部目标，你根据实时画面自主选路和操作。任务徽标提供方向，可能指向另一层或更远的目标。'
                 '探索时，镜头改变视线，W/A/S/D 分别使角色相对视线前进、左移、后退、右移，可以组合。'
                 '移动任务用角色与地标的相对位置核对进展。转镜会改变徽标在屏幕上的位置。'
                 '\n当本轮指令要求观察或反馈环境时，结合当前帧和最近历史画面核实上批结果；'
                 '不得把推测说成看到。只在所用模式与协议允许的原生思考通道中写文字；'
                 'action-only 模式必须保持原生动作格式，不要输出思考标签或动作块外的文字。')
    return template


def _header(raw: str) -> tuple[str, str, str]:
    if not isinstance(raw, str) or raw.count(_START) != 1 or raw.count(_END) != 1:
        raise ValueError('expected one Lumine2 action block')
    prefix, _, body = raw.partition(_START)
    header, sep, tail = body.partition(_SEP)
    if not sep or not tail.rstrip().endswith(_END):
        raise ValueError('expected keyboard slices and action end')
    return prefix + _START, header.strip(), sep + tail


def _intent(header: str) -> tuple[str | None, str]:
    fields = header.split()
    if len(fields) != 2:
        raise ValueError('expected a named camera action and wheel integer')
    name, wheel = fields
    if name != CAMERA_NO_TURN and name not in CAMERA_CODES:
        raise ValueError(f'unknown {CAMERA_PROTOCOL} action: {name!r}')
    if not re.fullmatch(r'[+-]?[0-9]+', wheel):
        raise ValueError('invalid wheel field')
    return (None if name == CAMERA_NO_TURN else name), wheel


def camera_intent(raw: str) -> str | None:
    """Return the named choice for the receipt, or None for no camera input."""
    return _intent(_header(raw)[1])[0]


def camera_validation_output(raw: str) -> str:
    """Normalize a validated camera header for SASH's existing key/wheel checks."""
    prefix, header, suffix = _header(raw)
    _, wheel = _intent(header)
    return f'{prefix}0 0 {wheel}{suffix}'


def expand_camera_output(raw: str, profile: str = 'world') -> str:
    """Translate the selected ID for native parse_output, preserving other fields."""
    prefix, header, suffix = _header(raw)
    name, wheel = _intent(header)
    if name is None:
        return f'{prefix}0 0 {wheel}{suffix}'
    x, y = camera_delta(name, profile)
    return f'{prefix}{x} {y} {wheel}{suffix}'
