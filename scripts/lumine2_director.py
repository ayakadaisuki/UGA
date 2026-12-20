"""Continuous multimodal director over the same commands as uga_live."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import deepcopy
import json
import http.client
from functools import partial
from pathlib import Path
import re
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from uga.camera_actions import CAMERA_ACTIONS, CAMERA_NO_TURN
from uga.director_config import REMOTE_CONFIG, load_settings
from uga.live_director import RIVER, native_feedback_text, open_session, _json
from uga.live_mcp import LIVE_TOOL, _validate, dispatch
from uga.model_adapter import (MAX_RESPONSE_BYTES, ModelAdapterError, ToolCall, _extract_content,
                               _http_exchange, _image_data, _json_load, parse_endpoint, parse_tool_call)


SYSTEM = ('你是原神任务总指挥，由你看画面亲自决策。依据视频步骤、当场地标和任务提示，判断上次指令造成的实际变化。'
          '每轮调用 uga_live 时，用 observed 写现场依据，landmark 和 expected 指定地标与预期。'
          'objective 给小模型一项当前局部目标；observed/landmark/expected 会随本次指令直接送入原生请求，历史攻略、参考图不会自动送到小模型。'
          '前后画面中的任务徽标、任务栏距离、任务层级和动作回执都是可核对事实；结合新鲜实景判断变化，不把数字变化单独当作已到达或方向正确。'
          '传送或换层后重新看现场并让小模型先报告相对地标，再据其报告决定下一段，不沿用旧场景方向。'
          '根据任务和当前证据决定委派批数、原生动作序列、观察频率、等待、改道或接管；不受固定批数、按键、时长或频率上限约束。'
          '接管可以在原生推理或动作执行期间发生；迟到的旧回复不得夺回控制。委派仍运行时，可用 view 观察，也可随时决定接管。'
          '不要将地形风险、距离、识别置信度、耗时或旧攻略卡转成程序安全门槛；不要求程序预转、裁剪、缩放、替换或拒绝模型动作，也不强制交接。'
          '参考图仅用于对齐。follow_block 切换攻略步骤，reference_index 选取新步骤的参考图。'
          '核实阶段变化时，用 progress_note 简记已确认的地标、结果与下一步，并用 follow_block 选择 guide.steps 中对应的新参考。'
          'director_progress 保留你上次写的摘要，hud_transitions 按帧记录界面和 F 提示显隐。摘要可能有误，结合实景自行修订。'
          '参考步骤只在你选择时切换。director_briefing 是开局背景，其中的历史失误和初始位置不属于此刻。field_note 是现场补充材料。'
          'last_device_exit 是本轮最近一次从机关恢复世界界面时的存图记录，interaction_receipts 是近期已执行的 F 和 Space。'
          '转镜使光路离开视野、退出后仍有 F 使用，均不足以推断光路断开。复核之前确认的进展和此后实际交互。'
          '每次操作后核对新画面、回执和任务进度。last_native_feedback 是最近一次小模型自述，按 epoch、time 和观察序号辨认历史反馈，路线判断由你对照实景验证。'
          'recent_orders 记已下达指令与执行数，recent_executions 按回执顺序记镜头、键名和滚轮。recent_changes 的 after_seq 是采图前最近的已知执行回执。'
          '用这些记录识别来回转镜、空批或位置重复，对比预期和实际地标，自主判断是否换观察方式、调整远近或俯仰、移动或重新定位。'
          'hud.ui_mode=device_aim 表示根据原图右下 Space 键形和 HUD 判断处于机关视角。blue_white_boxes 列出蓝白亮块范围，'
          '每项是以左上为原点的归一化左、上、右、下。结合画面辨认束端与目标。仅凭同列亮点无法确认连通。'
          '当前目标由 task 指定。视频跟跑时按 guide.order 逐步对齐。无攻略的独立操作仅按本段目标执行。'
          'native 表示由你取代原生模型决策。delegate、native 与 takeover 每次动作都要设置 camera_profile：world 为探索视角，device 为机关瞄准视角。'
          '两模型只选择相同的20个命名镜头档位：' + ', '.join(CAMERA_ACTIONS) + f'；{CAMERA_NO_TURN} 表示本批不转镜。'
          '命名镜头写在第一个分隔符前的首字段，不能当成按键。自由角度、像素、dx/dy、速度、时长或比例都不是合法镜头动作。'
          'replies 是数组，每项为一个原生动作块；适配器保留原始块并只在固定上游解析器入口把命名动作换成对应执行计数。'
          '上游原生格式每块含1到6个 <|action_sep|>，一个分隔符引出一个键组，末尾不再加分隔符。原程序按6槽执行，省略的后续键组为空。点按用单槽，持续按键在所需的各槽里分别写键名。'
          'wheel 是独立的滚轮格数，正数上滚、负数下滚，不滚动写 0。普通探索中上滚拉近、下滚拉远。wheel_clicks 是本会话累计格数，不能当作相机的实际距离。'
          '首个分隔符前恰好两项，如 no_turn 0，不能把按键、wheel 字样或逗号放在这里。每组约33ms，空组留空，多键空格分隔。支持连续多个动作块。'
          '基础任务追踪优先用 delegate 委派原生 Lumine2 自主转镜和移动。每段指向当前实景中的一个地标。'
          'tracking 将指令前的画面与当前画面对照，delta_m 分开记录任务栏和菱形距离差，负值表示读数变小。'
          'executed_before_capture 只计采图前已有的本轮回执。steps 与连续动作安排由你决定，0 为持续直到接管。'
          'delegate 异步运行，刚提交的截图可能早于首次动作。last_run 按 epoch 汇总实际返回和执行，active 表示还在运行。'
          'view 继续监看，takeover 只接手，takeover 带 replies 等同 native，接手并执行。'
          'tool_feedback.submitted=false 仅指该帧的新提案未发出，previous_command/previous_receipt 仍是上次已提交的指令与回执。核对现场实际变化。teleport 由你按攻略选择 target_name。以新现场核对实际落点。'
          '你判断何时纠错、接管、交还和 close。close 结束实机测试，observed 写最后现场和进度。'
          '把走到任务区、交互、光路和最终结算分别核实。用户没有提到每日奖励，本轮不得领取任何每日奖励。')


class DirectorQuotaExhausted(RuntimeError):
    pass


class DirectorToolError(ValueError):
    """No tool was dispatched. The director can decide again on a new frame."""


def quota_exhausted(status, body):
    if status not in (400, 401, 402, 403, 429):
        return False
    try:
        error = json.loads(body).get('error', {})
        text = ' '.join(str(error.get(k, '')) for k in ('type', 'code', 'message')).lower()
    except (ValueError, AttributeError):
        return False
    if any(label in text for label in ('rate_limit', 'rate limit', 'per minute', 'per second', '限流', '频率')):
        return False
    return any(label in text for label in ('insufficient_quota', 'insufficient_balance', 'quota_exhausted',
        'insufficient balance', 'insufficient quota', 'exceeded your current quota', '额度用尽', '额度已用完',
        '额度耗尽', '额度不足', '余额不足', '剩余额度为0'))


def _exchange_once(method, endpoint, path, body, api_key, timeout_s, maximum):
    if endpoint.scheme != 'https':
        return _http_exchange(method, endpoint, path, body, api_key, timeout_s, maximum)
    connection = http.client.HTTPSConnection(endpoint.host, endpoint.port, timeout=timeout_s)
    try:
        connection.request(method, path, body, {'Content-Type':'application/json', 'Authorization':'Bearer '+api_key})
        response = connection.getresponse()
        data = response.read(maximum+1)
        if response.status != 200:
            if quota_exhausted(response.status, data):
                raise DirectorQuotaExhausted('director API quota exhausted')
            raise RuntimeError(f'director HTTP {response.status}')
        if len(data)>maximum:
            raise RuntimeError('director response exceeds transport capacity')
        return data
    finally:
        connection.close()


def director_exchange(method, endpoint, path, body, api_key, timeout_s, maximum):
    """One retry for standalone requests. The live loop re-observes instead."""
    args = method, endpoint, path, body, api_key, timeout_s, maximum
    try:
        return _exchange_once(*args)
    except ModelAdapterError as exc:
        if not (re.search(r'HTTP (?:502|503|504)\b', str(exc)) or 'timed out' in str(exc).lower()):
            raise
        time.sleep(.75)
        return _exchange_once(*args)


def tool():
    schema = deepcopy(LIVE_TOOL['inputSchema'])
    fields = schema['properties']
    fields['target_name']['description'] = (
        'op=teleport 时必填，写当前 waypoints 中的攻略名称或 point_id，如 ruins_upper_bridge。')
    fields['replies']['description'] = (
        '每项写一整块。单槽点按示例 <|action_start|>no_turn 0<|action_sep|> J<|action_end|>。'
        '六槽按住示例 <|action_start|>no_turn 0' + '<|action_sep|> W' * 6 + '<|action_end|>。'
        '纯转镜示例 <|action_start|>left_15 0<|action_sep|><|action_end|>。动作由你另选。')
    for key in ('target', 'focus_once', 'task', 'follow_guide', 'image', 'since', 'compare'):
        fields.pop(key)
    fields['op']['enum'] = [op for op in fields['op']['enum'] if op not in ('open', 'status')]
    ops = ', '.join(fields['op']['enum'])
    description = (f'指挥本次实测。op 必须是这些枚举值之一：{ops}。查看新画面用 view。'
                   'native 需 replies，delegate 需 objective；对 delegate/native/takeover 设置 camera_profile（world/device）。'
                   '回复块镜头字段必须使用命名档位而非鼠标坐标。teleport 需 target_name，'
                   'takeover 可带 replies，close 结束并释放。')
    return {'type': 'function', 'function': dict(name='uga_live', description=description, parameters=schema)}


def _json_decision(reply):
    """Accept an explicit uga_live argument object, never infer a missing operation."""
    message, content = _extract_content(reply)
    if message.get('tool_calls') is None and message.get('function_call') is None and content.strip():
        value = _json_load(content)
        if type(value) is dict and 'op' in value:
            return ToolCall('uga_live', value, source='json_arguments')
    return parse_tool_call(reply)


def prior_observation(directory, run, frame_number=None):
    """Read evidence from a closed session, without importing its control state."""
    if not re.fullmatch(r'api-[a-z0-9_-]+', run):
        raise ValueError('expected a prior api run name')
    folder = (directory / run).resolve()
    folder.relative_to(directory.resolve())
    stop = json.loads((folder / 'stop.json').read_text(encoding='utf-8-sig'))
    if stop['active'] or not stop['inputs_released'] or any(stop['held_inputs'].values()):
        raise ValueError('expected a closed session with released inputs')
    summary = dict(run=run, source='historical', executed=stop['executed_kinds'])
    image = None
    selected_epoch = None
    selected_receipts = []
    latest_frame = None
    with (folder / 'events.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('late'):
                continue
            if row['event'] == 'progress_note':
                if row.get('text'):
                    summary['last_director_progress'] = dict(frame=row['frame'], text=row['text'])
                else:
                    summary.pop('last_director_progress', None)
            if row['event'] == 'frame':
                latest_frame = row['frame']
                if frame_number in (None, latest_frame):
                    image = folder / f'view-{latest_frame:06d}.jpg'
                    summary.update(frame=latest_frame, captured=row.get('captured'),
                                   marker=row.get('marker', {}).get('hint'))
                    summary.pop('selected_observation', None)
                    selected_epoch = None
                    selected_receipts.clear()
                elif image is not None and 'next_frame' not in summary:
                    counts = Counter(kind for finished, kind in selected_receipts
                                     if finished is not None and finished <= row.get('captured', 0))
                    summary['next_frame'] = dict(frame=latest_frame, marker=row.get('marker', {}).get('hint'),
                                                 executed_before_capture=dict(counts))
            if row['event'] == 'command' and image is not None and row.get('before_frame') == summary['frame']:
                selected_epoch = row['epoch']
            if (selected_epoch is not None and row['event'] == 'receipt' and row.get('epoch') == selected_epoch
                    and row.get('action_status') == 'executed'):
                selected_receipts.append((row.get('action_finished_at_unix') or row.get('time'),
                                          row.get('action_kind', 'unknown')))
            if row['event'] == 'director_decision' and row['decision'].get('observed'):
                observation = dict(seq=row['seq'], frame=row['frame'], text=row['decision']['observed'])
                summary['last_director_observation'] = observation
                if row['frame'] == summary.get('frame'):
                    summary['selected_observation'] = observation
            if row['event'] == 'decision' and row.get('model_source') == 'lumine2':
                text = native_feedback_text(row)
                if text:
                    summary['native_report'] = dict(seq=row['seq'], epoch=row['epoch'], time=row['time'],
                                                    latest_frame=latest_frame, text=text)
    if image is None:
        raise ValueError('previous observation not found')
    with Image.open(image) as raw:
        return summary, raw.convert('RGB')


def choose(settings, data, frame, previous, reference, *, exchange=_exchange_once, json_decision=False):
    endpoint = parse_endpoint(settings.base_url)
    data = dict(data)
    exit_preview = data.pop('_exit_preview', None)
    # The execution summary already carries keys, wheel and named camera turns.
    # Keep failures, but leave duplicate raw/expanded blocks and calibration in the local journal.
    if 'events' in data:
        data['events'] = [{k: r[k] for k in ('event', 'seq', 'epoch', 'observation_index', 'action_status',
                            'error', 'action_error', 'late', 'inputs_released') if k in r}
                          for r in data['events'] if r.get('error') or r.get('action_error') or
                          r.get('action_status') not in (None, 'executed') or r.get('event') == 'takeover']
    if 'previous_command' in data:
        data['previous_command'] = {k: v for k, v in data['previous_command'].items() if k != 'replies'}
    content = [{'type': 'text', 'text': _json(data)}]

    def image(label, source):
        clean = source.convert('RGB')
        clean.paste('black', (round(clean.width*.84),round(clean.height*.96),clean.width,clean.height))
        url, size = _image_data(clean)
        content.extend([{'type': 'text', 'text': f'{label} {size}'},
                        {'type': 'image_url', 'image_url': {'url': url}}])

    if reference and reference['available']:
        with Image.open(reference['path']) as source:
            image('参考图 ' + reference['source'] + ' ' + str(reference['timestamp'] or ''), source)
    if exit_preview is not None:
        image(f"本轮先前从机关退出的第{data['last_device_exit']['frame']}帧，仅用于回看当时状态", exit_preview)
    if previous is not None:
        image('历史会话参考图，仅用于对照' if data.get('previous_is_historical') else '上次现场', previous)
    image('当前现场', frame)
    spec = tool()
    payload = dict(model=settings.model, max_tokens=settings.max_tokens, stream=False,
                   parallel_tool_calls=False, tools=[spec], tool_choice='required',
                   messages=[{'role': 'system', 'content': SYSTEM},
                             {'role': 'user', 'content': content}])
    if json_decision:
        for key in ('tools', 'parallel_tool_calls', 'tool_choice'):
            del payload[key]
        payload['messages'][0]['content'] += (
            '\n直接输出 uga_live 的 JSON 参数对象。顶层第一个字段为 op，observed 写现场依据。'
            '其他字段按所选操作提供。只输出 JSON，无代码块和外层包装。参数定义为'
            + _json(spec['function']['parameters']))
    if settings.enable_thinking is not None:
        payload['enable_thinking'] = settings.enable_thinking
    reply = exchange('POST', endpoint, endpoint.api_path, _json(payload).encode('utf-8'),
                     settings.api_key, settings.timeout_s, MAX_RESPONSE_BYTES)
    try:
        call = _json_decision(reply) if json_decision else parse_tool_call(reply)
        args = call.arguments
        _validate(args)
    except (ModelAdapterError, ValueError) as exc:
        # Only parser diagnostics. Do not persist the HTTP body or model's free text.
        raise DirectorToolError(str(exc)) from None
    fields = spec['function']['parameters']['properties']
    if call.name != 'uga_live' or args.keys() - fields.keys() or args['op'] not in fields['op']['enum']:
        raise DirectorToolError('expected one uga_live decision from the supplied schema')
    return args


def direct(session, settings, *, decide=choose, controller=None, briefing=None, prior=None,
           transport_retries=1, field_notes=False):
    cursor, previous, decision, result, reference_index = 0, None, {}, None, None
    if prior:
        previous = prior[1]
    operations = Counter()
    transport_failures = 0
    observations = deque(maxlen=12)
    exit_preview = None
    note = None
    feedback = None
    call = controller.call if controller is not None else (lambda fn, *args: fn(*args))
    try:
        while True:
            if controller is not None:
                controller.check()
            data, frame = session.observe(since=cursor, compare=True, ocr=decision.get('ocr', True), full=True)
            cursor = data['cursor']
            ref = session.route.reference(reference_index)
            data.update(previous_command=decision, previous_receipt=result, commands_so_far=dict(operations))
            marker = data['marker']
            sample = dict(tracker_m=marker.get('tracker_distance_m'), diamond_m=marker.get('marker_distance_m'),
                          area=marker.get('tracker_area'), direction=marker.get('direction'),
                          different_layer=marker.get('different_layer'),
                          offscreen=marker.get('offscreen'), executed=data['executed_kinds'])
            sample['after_seq'] = next((r['seq'] for r in reversed(data.get('recent_executions', []))
                                        if r['finished'] <= data['captured']), None)
            if not observations or observations[-1]['state'] != sample:
                observations.append(dict(frame=data['frame'], state=sample))
            data['recent_changes'] = list(observations)
            if briefing:
                data['director_briefing'] = briefing
                data['briefing_source'] = 'before_first_frame'
            if field_notes:
                # Optional run-local observations. Never read operations, activate a
                # command, or terminate a delegation on the basis of this text.
                source = session.directory / 'field-note.txt'
                try:
                    text = source.read_text(encoding='utf-8-sig').strip() if source.is_file() and not source.is_symlink() else ''
                except (OSError, UnicodeError):
                    text = None
                if text is not None and text != (note or {}).get('text', ''):
                    note = dict(received_frame=data['frame'], text=text)
                    session.record('field_note', **note)
                if note and note['text']:
                    data['field_note'] = dict(note)
            last_exit = data.get('last_device_exit')
            if last_exit and last_exit['frame'] == data['frame']:
                exit_preview = frame.copy()
                exit_preview.thumbnail((720, 405))
            elif last_exit and exit_preview is not None and data['hud']['ui_mode'] == 'world_gameplay':
                data['_exit_preview'] = exit_preview
            if prior:
                data['historical_evidence'] = prior[0]
                data['previous_is_historical'] = previous is prior[1]
            if feedback:
                data['tool_feedback'] = feedback
            # The selected reference may be a different one from the guide default.
            if ref and data.get('guide'):
                data['guide']['reference'] = {k: v for k, v in ref.items() if k != 'path'}
            # Local paths have no meaning at the remote endpoint.
            for key in ('path', 'run_dir', 'target', 'more_events_at'):
                data.pop(key, None)
            start = time.perf_counter()
            try:
                decision = call(decide, settings, data, frame, previous, ref)
            except DirectorToolError as exc:
                transport_failures = 0
                feedback = dict(submitted=False, error=str(exc), frame=data['frame'])
                session.record('director_tool_error', model=settings.model, elapsed_s=time.perf_counter()-start,
                               **feedback)
                print(_json(feedback), flush=True)
                # A formatting error neither changes the game nor undoes the
                # previous command. Retain its receipt and pre-command image.
                continue
            except DirectorQuotaExhausted:
                session.record('quota_exhausted', model=settings.model, frame=data['frame'])
                raise
            except Exception as exc:
                diagnostics = {}
                if isinstance(exc, (ModelAdapterError, TimeoutError)):
                    status = re.search(r'HTTP (\d{3})\b', str(exc))
                    if status:
                        diagnostics['http_status'] = int(status.group(1))
                    if isinstance(exc, TimeoutError) or 'timed out' in str(exc).lower():
                        diagnostics['timed_out'] = True
                transient = diagnostics.get('http_status') in (502,503,504) or diagnostics.get('timed_out')
                if transient and transport_failures < transport_retries:
                    # Re-observe even when a native delegate is still running.
                    # Repeating the HTTP body would conceal recent actions and feedback.
                    transport_failures += 1
                    feedback = dict(submitted=False, frame=data['frame'], transport_failure=diagnostics)
                    session.record('director_retry', model=settings.model, attempt=transport_failures,
                                   elapsed_s=time.perf_counter()-start, **feedback)
                    print(_json(feedback), flush=True)
                    call(time.sleep, .75)
                    continue
                session.record('director_error', model=settings.model, frame=data['frame'],
                               elapsed_s=time.perf_counter()-start, error=type(exc).__name__, **diagnostics)
                raise
            transport_failures = 0
            operations[decision['op']] += 1
            feedback = None
            session.record('director_decision', frame=data['frame'], decision=decision,
                           model=settings.model, reference=ref, elapsed_s=time.perf_counter()-start)
            if 'progress_note' in decision:
                session.note_progress(decision['progress_note'])
            print(_json(dict(frame=data['frame'], marker=data['marker'].get('hint'),
                             owner=data['owner'], executed=data['executed_kinds'], op=decision['op'],
                             observed=decision.get('observed'), objective=decision.get('objective'),
                             steps=decision.get('steps'), batches=len(decision.get('replies', [])),
                             error=data.get('native_error'))), flush=True)
            if decision['op'] == 'close':
                break
            # Guide lookup is advisory and independent of the supplied native replies.
            try:
                if 'follow_block' in decision:
                    session.route.select(decision['follow_block'])
                reference_index = decision.get('reference_index')
                session.route.reference(reference_index)
            except ValueError:
                reference_index = None
                feedback = dict(guide_error='unknown follow_block or reference_index, using current step default')
                session.record('reference_error', frame=data['frame'], **feedback)
            previous = frame
            if controller is not None:
                controller.check()
            result = None if decision['op'] == 'view' else dispatch(
                session, decision, cancel=controller.event if controller is not None else None)
            if decision['op'] in ('native', 'takeover') and 'replies' in decision:
                call(session.wait_for_native)
                result['last_run'] = session.status()['last_run']
    except KeyboardInterrupt:
        session.record('user_stop')
    finally:
        stopped = session.close()
    return stopped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', required=True, help='PID:0xHWND')
    parser.add_argument('--config', type=Path, default=REMOTE_CONFIG)
    parser.add_argument('--task', default='不可使一切江河干涸')
    parser.add_argument('--briefing', help='Context for the API director only, separate from the shared game task')
    parser.add_argument('--json-decision', action='store_true', help='Request a JSON argument object instead of tool_calls')
    parser.add_argument('--previous-run', help='Read prior observation evidence from a closed api-* session')
    parser.add_argument('--previous-frame', type=int, help='Historical comparison frame (defaults to last)')
    parser.add_argument('--follow-block', help='Initial video reference for a resumed guide step')
    parser.add_argument('--field-notes', action='store_true', help='Include UTF-8 field-note.txt from this run directory in API observations')
    parser.add_argument('--transport-retries', type=int, default=1,
                        help='Fresh-frame retries after consecutive transient HTTP failures')
    route = parser.add_mutually_exclusive_group()
    route.add_argument('--follow-guide', default=RIVER)
    route.add_argument('--no-guide', dest='follow_guide', action='store_const', const=None,
                       help='Independent task without route prompts or reference images')
    args = parser.parse_args()
    if args.previous_frame is not None and not args.previous_run:
        parser.error('--previous-frame requires --previous-run')
    if args.transport_retries < 0:
        parser.error('--transport-retries must be nonnegative')
    prior = prior_observation(Path(__file__).resolve().parents[1] / 'artifacts/lumine2-live',
                              args.previous_run, args.previous_frame) if args.previous_run else None
    from uga.stock_lumine2 import load_client
    load_client()
    from lumine2_client.env.stop_hotkey import StopController
    settings = load_settings(args.config)
    parse_endpoint(settings.base_url)
    with StopController() as controller:
        session = open_session(args.target, task=args.task, follow_guide=args.follow_guide, director='api')
        try:
            print(_json({'run_dir': str(session.directory), 'model': settings.model}), flush=True)
            if args.follow_block:
                session.route.select(args.follow_block)
                session.record('initial_reference', follow_block=args.follow_block)
            if args.briefing:
                session.record('director_briefing', briefing=args.briefing)
            if prior:
                session.record('historical_evidence', evidence=prior[0])
            session.record('director_protocol', mode='json' if args.json_decision else 'tools',
                           transport_retries=args.transport_retries)
            decide = partial(choose, json_decision=args.json_decision)
            print(_json(direct(session, settings, controller=controller, briefing=args.briefing, field_notes=args.field_notes,
                               decide=decide, prior=prior, transport_retries=args.transport_retries)), flush=True)
        except DirectorQuotaExhausted:
            print(_json({'quota_exhausted': True, 'released': session.closed}), flush=True)
        finally:
            if not session.closed:
                session.close()


if __name__ == '__main__':
    main()
