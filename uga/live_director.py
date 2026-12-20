"""One live control session shared by a harness director and an API director."""
from __future__ import annotations

from collections import Counter, deque
from itertools import groupby
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.request import urlopen

from .camera_actions import CAMERA_ACTIONS, CAMERA_PROTOCOL, CAMERA_PROFILES, camera_calibration
from .stock_lumine2 import COMMIT, StockLumine2, load_client
from .controller_lease import ControllerLease
from .follow_guide import load_follow_guide
from .observation import inspect_hud
from .session import minimap_displacement, new_run

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'upstream-live-v12-quest-tracking'
RIVER = 'inexhaustible-rivers'
RIVER_NOTES = (
    'BV1KBxS6DEAC 15:49 V1-030/031。79m 高台先委派 Lumine2 主动转镜看脚边、'
    '靠墙草坡石阶、主桥、白束、星镜和徽标，反馈哪条路接桥。由总指挥对照视频、转镜前后实景、'
    '本轮小模型反馈与回执，在 observed 说明核对结果，再指挥沿坡、阶、桥走。'
    '传送重新回到高台后，重新由小模型勘察报告，之前的报告对应旧位置。'
    '高台锚点背后通往紫色洞口的宽上行石梯曾走到101米和132米。锚点面向白束时，可见下行阶梯接靠墙草坡、黄灯木箱、右侧石栏。'
    '回廊和通向蓝图的两段梯在首镜的金边门一侧，和锚点旁的上行石梯分属两处。'
    '金属星镜旁核实实际光路。未连通时辨认 F 使用与木箱调查，进机关瞄尖拱窗内蓝白晶。'
    'V1-031 的 16:03 光束落在窗下立柱。16:05 参考图在 river-first-beam。'
    '竖线与上方晶体同列时仍可能隔着整段立柱。分别看发亮的束端、星晶和两者间隔，'
    '观察向左新折射线和对白，Space 退出核对普通 HUD。已接通时记录现场依据。'
    '接着 V1-032 用 river-blueprint-stairs 的 16:13–16:19 视频。由金边门沿墙边上层回廊，'
    '经黄灯、小门短阶进门，上左侧长梯和转角第二段楼梯到储物平台。任务仍写激活台座。'
    'V1-033 用 river-get-blueprint，扫描木板平台上的原有折光机关，核实蓝色高亮、F 获取临时蓝图和已凝造 0/2。'
    'V1-034–038 两面复制镜接力至下层窗晶，'
    '下层原镜照中央台座，按现场核对守护者任务变化。V1-039–045 拾取树心的棱晶，'
    '经水渠步行回树内核对替换晶树核心，顺水出遗迹并返回新基捷城。'
    '仅本机绿色「不可使一切江河干涸」任务完成提示能证明通关。')


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, default=str, separators=(',', ':'))


def _optical_features(frame):
    """Normalized bounds of visible blue-white regions, without a hit or action verdict."""
    import cv2
    import numpy as np

    rgb = np.asarray(frame.convert('RGB'))
    h, w = rgb.shape[:2]
    r, g, b = rgb.astype('int16').transpose(2, 0, 1)
    mask = (b > 215) & (g > 175) & (b - r > 20) & (b >= g)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    regions = []
    for x, y, width, height, area in boxes[1:]:
        if (area < w*h*.00005 or (x+width)/w < .2 or x/w > .8 or y/h > .76):
            continue
        regions.append([round(float(v), 3) for v in (x/w, y/h, (x+width)/w, (y+height)/h)])
    return regions


def _live_hud(frame, *, ocr):
    hud = inspect_hud(frame, fast_mode=not ocr)
    if hud.get('ui_mode') == 'unknown' and not hud.get('minimap_present'):
        try:
            from .player_state import detect_player_state
            state = detect_player_state(frame, hud=hud, fast_mode=True)
            if state.get('state') == 'device_aim':
                hud = dict(hud, ui_mode='device_aim', space_pill=state['signals']['space_pill'],
                           blue_white_boxes=_optical_features(frame))
        except (OSError, RuntimeError, ValueError):
            hud = dict(hud, device_observation='unavailable')
    return hud


def native_feedback_text(row):
    prefix = (row.get('raw') or '').partition('<|action_start|>')[0]
    _, start, tail = prefix.partition('<|thought_start|>')
    text, end, _ = tail.partition('<|thought_end|>')
    return text.strip() if start and end else ''


def _failure_reason(data):
    """Send actionable diagnostics, without copying HTTP bodies into model context."""
    text = str(data.get('action_error') or data.get('error') or '')
    for label in ('Action block must contain between 1 and 6 keyboard slices',
                  'Mouse wheel must be between -120 and 120', 'invalid keyboard slices'):
        if label in text:
            return label
    code = data.get('http_status')
    if type(code) is int:
        return f'HTTP {code}'
    if data.get('error_phase') == 'parse':
        if any(text == f'Unsupported action key: {name!r}' for name in CAMERA_ACTIONS):
            return 'camera name in keyboard slice, use the camera header before the first separator'
        return 'native parse error'
    return data.get('action_status') or 'native error'


def _health_url(url):
    url = url.rstrip('/')
    if url.endswith('/v1'):
        return url[:-3] + '/health'
    if url.endswith('/v1/chat/completions'):
        return url[:-len('/v1/chat/completions')] + '/health'
    return url + '/health'


def verify_camera_protocol(url):
    """Require the live server's compiled SASH grammar before opening a session."""
    try:
        with urlopen(_health_url(url), timeout=10) as response:
            report = json.load(response)
    except Exception as exc:
        raise RuntimeError('Lumine2 /health is unavailable; refusing to open the native session.') from exc
    if report.get('camera_protocol') != CAMERA_PROTOCOL:
        raise RuntimeError(f'Lumine2 server must advertise {CAMERA_PROTOCOL} before opening a session.')
    return report


class RouteNotes:
    """Expose video cues, without using old route restrictions to choose actions."""
    def __init__(self, guide_id=None):
        self.id = guide_id
        self.guide = None
        self.block = None
        if guide_id:
            if not re.fullmatch('[a-z0-9-]+', guide_id):
                raise ValueError('invalid follow_guide')
            self.guide = load_follow_guide(ROOT / 'guides' / 'follow' / (guide_id + '.json'))
            self.select('river-upper-79m-start' if guide_id == RIVER else self.guide.guide.blocks[0].id)

    def select(self, block):
        if not self.guide:
            raise ValueError('select a follow_guide at open')
        self.block = self.guide.block(block)

    def describe(self, full=False):
        if not self.block:
            return None
        b = self.block.block
        result = dict(step=b.id, cue=b.cue, prompt=b.prompt, reference_count=len(self._references()))
        if b.evidence:
            result['expected'] = b.evidence.contains or b.evidence.text or b.evidence.visual
        if full:
            result.update(video=self.guide.guide.source.get('video'),
                          steps=[s.id for s in self.guide.guide.blocks])
            default_ref = self.reference()
            if default_ref:
                result['reference'] = {k: v for k, v in default_ref.items() if k != 'path'}
            if self.id == RIVER:
                result['order'] = RIVER_NOTES
        return result

    def _references(self):
        refs = list(self.block.references) if self.block else []
        if self.id == RIVER and self.block and self.block.block.id == 'river-upper-79m-start':
            refs.append({'image': 'artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/current_0949000.jpg',
                         'timestamp': '15:49'})
        return refs

    def reference(self, index=None):
        refs = self._references()
        if index is None:
            # Prefer an actual video frame to a prior local run when both exist.
            if not refs:
                return None
            index = next((i for i, r in enumerate(refs) if r.get('timestamp') == '15:49'), None)
            if index is None:
                index = next((i for i, r in enumerate(refs) if re.fullmatch(
                    r'\d+:\d\d', str(r.get('timestamp')))), 0)
        if not 0 <= index < len(refs):
            raise ValueError('unknown reference_index')
        ref = refs[index]
        path = (ROOT / ref['image']).resolve()
        path.relative_to(ROOT)
        return {'index': index, 'path': str(path), 'timestamp': ref.get('timestamp'),
                'source': 'video' if 'video-guides-' in str(path) else 'historical',
                'available': path.is_file()}


def open_session(target, *, task='', follow_guide=None, focus_once=True,
                 camera_profile='world', director='mcp',
                 output=ROOT / 'artifacts' / 'lumine2-live'):
    """Load the native client only on explicit open. Stdio startup stays read-only."""
    from .windows import WindowRef, WindowsDesktop
    from .quest_navigation import QuestDirectionTracker

    route = RouteNotes(follow_guide)
    if camera_profile not in CAMERA_PROFILES:
        raise ValueError(f'unknown camera profile: {camera_profile!r}')
    window = WindowRef.parse(target)
    load_client()
    base_url = os.getenv('UGA_LUMINE2_BASE_URL') or 'http://127.0.0.1:18101/v1'
    verify_camera_protocol(base_url)

    lease = ControllerLease(ROOT / 'artifacts/director-runtime/api-session.lock', 'live-' + director)
    lease.__enter__()
    runtime = None
    try:
        desktop = WindowsDesktop()
        if focus_once and not desktop.is_active(window):
            desktop.activate(window)
        directory = new_run(output, director)
        runtime = StockLumine2(window, directory, base_url, task=task)
        runtime.profile = camera_profile
        session = LiveDirector(runtime, directory, QuestDirectionTracker, task=task,
                               route=route, director=director, lease=lease, target=target)
        session.record('open', target=target, task=task, guide=follow_guide, director=director,
                       camera_profile=camera_profile, camera_calibration=camera_calibration(camera_profile),
                       upstream=COMMIT)
        return session
    except BaseException:
        try:
            if runtime is not None:
                runtime.close()
        finally:
            lease.__exit__(None, None, None)
        raise


class LiveDirector:
    """Commands are serialized, native inference and observations are independent."""
    def __init__(self, runtime, directory, tracker_factory, *, task='', route=None,
                 director='mcp', lease=None, target=None):
        self.runtime, self.directory = runtime, Path(directory)
        self.task, self.route = task, route or RouteNotes()
        self.director, self.lease, self.target = director, lease, target
        self.owner = director
        self._commands = threading.RLock()
        self._lock = threading.RLock()
        self._frames = threading.Lock()
        self._events = deque(maxlen=256)
        self._seq = self._epoch = self._frame = 0
        self._previous = self._stop = None
        self._worker = None
        self._tracker_factory = tracker_factory
        self._tracker = tracker_factory()
        self._native_tracker = tracker_factory()
        self._last_view = None
        self._order_start = None
        self._scene_epoch = 0
        self.closed = False
        self._start = time.perf_counter()
        self._duration = 0.
        self._source_seconds = Counter()
        self._source_batches = Counter()
        self._source = None
        self._last_run = None
        self._last_native_feedback = None
        self._recent_orders = deque(maxlen=6)
        self._recent_executions = deque(maxlen=12)
        self._empty_streak = 0
        self._progress_note = None
        self._hud_transitions = deque(maxlen=6)
        self._device_seen = None
        self._last_device_exit = None
        self._interaction_receipts = deque(maxlen=8)
        self._wheel = Counter()
        self._active_at = None
        self._api_decisions = 0
        self._executed = Counter()
        self._error = None
        self.runtime.direction = self._direction

    def record(self, event, **fields):
        with self._lock:
            self._seq += 1
            row = dict(fields, seq=self._seq, event=event, time=time.time(),
                       elapsed=round(time.perf_counter() - self._start, 6))
            with (self.directory / 'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(_json(row) + '\n')
            self._events.append(row)
            if event == 'director_decision':
                self._api_decisions += 1
            elif event == 'command':
                order = {k: row[k] for k in ('epoch', 'before_frame', 'objective', 'landmark', 'expected', 'observed') if k in row}
                order.update(op=row.get('requested_op', row['op']), executed=Counter())
                self._recent_orders.append(order)
                self._order_start = self._last_view if row['op'] in ('delegate','native') else None
                self._empty_streak = 0
            return row

    def note_progress(self, text):
        """The director can record or correct its own assessment, never a success flag."""
        with self._lock:
            self._progress_note = dict(frame=self._frame, author=self.director, text=text) if text else None
            if self._last_device_exit and self._last_device_exit['frame'] == self._frame:
                self._last_device_exit['director_note'] = text
            self.record('progress_note', frame=self._frame, author=self.director, text=text)

    def _remember_hud(self, data):
        hud = data['hud']
        state = (hud.get('ui_mode'), hud.get('f_prompt_visible'))
        if state[0] == 'device_aim':
            self._device_seen = data['frame']
        elif state[0] == 'world_gameplay' and self._device_seen is not None:
            self._last_device_exit = dict(frame=data['frame'], captured=data['captured'],
                                          last_device_frame=self._device_seen, f_visible=state[1])
            self._device_seen = None
        if self._hud_transitions and self._hud_transitions[-1]['state'] == state:
            return
        self._hud_transitions.append(dict(frame=data['frame'], state=state,
                                         prompt=hud.get('f_prompt_text')))

    def _direction(self, frame):
        tracker = self._native_tracker
        hud = _live_hud(frame, ocr=False)
        marker = tracker.update(frame, hud=hud, include_ocr=True)
        if hud['ui_mode'] == 'device_aim':
            marker = dict(marker, device_hint='机关视角，右下有 Space 键形提示。蓝白亮块范围（左上为原点，归一化左、上、右、下）'
                          + _json(hud['blue_white_boxes']) + '。请结合画面分辨束端与星晶。')
        with self._lock:
            recent = [r for r in self._recent_executions if r['epoch'] > self._scene_epoch]
            if not recent:
                return marker
            labels = []
            for item in recent[-4:]:
                parts = [item['camera_action'] or 'no_turn', item['kind']]
                if item.get('keys'):
                    parts.append(item['keys'])
                if item.get('wheel'):
                    parts.append(f"wheel={item['wheel']}")
                labels.append(f"{item['epoch']}/{item['index']} " + ' '.join(parts))
            hint = f'执行记录（当前第{self._epoch}轮，轮次/观察号）：' + '，'.join(labels)
            hint += f'。连续已执行空批 {self._empty_streak}。回执可能晚于画面。'
            return dict(marker, receipt_hint=hint)

    def _track_order(self, data, prior_executions):
        """Link the current view to the director's pre-order view, even after intermediate views."""
        marker = data['marker']
        current = dict(frame=data['frame'], hint=marker.get('hint'),
                       tracker_m=marker.get('tracker_distance_m'), diamond_m=marker.get('marker_distance_m'),
                       area=marker.get('tracker_area'), different_layer=marker.get('different_layer'),
                       change=marker.get('change'), direction=marker.get('direction'),
                       offscreen=marker.get('offscreen'))
        self._last_view = current
        if not self._order_start or not self._recent_orders:
            return
        order = self._recent_orders[-1]
        before = self._order_start
        deltas = {key: current[key] - before[key] for key in ('tracker_m', 'diamond_m')
                  if before[key] is not None and current[key] is not None}
        data['tracking'] = dict(epoch=order['epoch'], objective=order.get('objective'),
                                observed=order.get('observed'), landmark=order.get('landmark'),
                                expected=order.get('expected'),
                                before=before, now=current, delta_m=deltas,
                                executed_before_capture=prior_executions)

    def _remember_receipt(self, row):
        """Maintain a factual receipt history independent of the event cursor."""
        if row.get('action_status') != 'executed':
            self._empty_streak = 0
            return
        kind = row.get('action_kind', 'unknown')
        index = row.get('observation_index')
        previous = self._recent_executions[-1] if self._recent_executions else None
        if not (previous and previous['epoch'] == row['epoch'] and type(index) is int
                and previous['index'] == index - 1):
            self._empty_streak = 0
        self._empty_streak = self._empty_streak + 1 if kind == 'empty' else 0
        item = dict(seq=row['seq'], epoch=row['epoch'], index=index, source=row.get('model_source'),
                    finished=row.get('action_finished_at_unix') or row['time'], kind=kind,
                    camera_action=row.get('camera_action'))
        slots = row.get('action_string') or []
        if any(group for _, group in slots):
            groups = ('+'.join(group) or '空' for _, group in slots)
            item['keys'] = ' / '.join(f'{key}×{sum(1 for _ in run)}槽' for key, run in groupby(groups))
            if any(key.lower() in ('f', 'space') for _, group in slots for key in group):
                self._interaction_receipts.append(dict(seq=row['seq'], epoch=row['epoch'],
                     finished=item['finished'], keys=item['keys'], source=item['source']))
        wheel = sum(mouse[2] for mouse, _ in slots)
        if wheel:
            item['wheel'] = wheel
            direction = 'up' if wheel > 0 else 'down'
            self._wheel[direction] += abs(wheel)
            self._recent_orders[-1]['wheel_' + direction] = self._recent_orders[-1].get('wheel_' + direction, 0) + abs(wheel)
        self._recent_executions.append(item)
        self._recent_orders[-1]['executed'][kind] += 1

    def _native_event(self, epoch, data):
        with self._lock:
            late = epoch != self._epoch
            if not late and data.get('event') == 'decision':
                self._source_batches[self._source] += 1
                self._last_run['returned'] += 1
            if data.get('event') == 'receipt' and data.get('action_status') == 'executed':
                kind = data.get('action_kind', 'unknown')
                self._executed[kind] += 1
                if not late:
                    self._last_run['executed'][kind] += 1
            elif not late and data.get('event') == 'receipt':
                self._last_run.setdefault('failed_observations', []).append(dict(
                    observation_index=data.get('observation_index'), status=data.get('action_status'),
                    reason=_failure_reason(data)))
            row = self.record(**dict(data, epoch=epoch, late=late))
            if not late and row['event'] == 'receipt':
                self._remember_receipt(row)
            # A long delegation can outlive both the public event window and the deque.
            if not late and row['event'] == 'decision' and self._source == 'lumine2':
                text = native_feedback_text(row)
                if text:
                    self._last_native_feedback = dict(epoch=epoch, seq=row['seq'], time=row['time'],
                        observation_index=row.get('observation_index'), text=text)

    def _end_interval(self):
        if self._active_at is not None:
            duration = time.perf_counter() - self._active_at
            self._duration += duration
            self._source_seconds[self._source] += duration
            self._last_run.update(active=False, seconds=round(duration, 6))
            self._active_at = None

    def _run(self, epoch, stop, objective, steps, replies=None):
        try:
            if stop.is_set():
                return
            options = {} if replies is None else {'replies': replies}
            self.runtime.run(objective, stop, lambda data: self._native_event(epoch, data),
                             max_steps=steps, **options)
        except (Exception, KeyboardInterrupt) as exc:
            with self._lock:
                error = f'{type(exc).__name__}: {exc}'
                if epoch == self._epoch:
                    self._error = type(exc).__name__
                self.record('native_error', epoch=epoch, error=error, late=epoch != self._epoch)
        finally:
            with self._lock:
                if epoch == self._epoch:
                    self._end_interval()
                    self._stop = None
                    self.owner = self.director
                self.record('native_end', epoch=epoch, late=epoch != self._epoch)

    def _revoke(self):
        requested = time.time()
        start = time.perf_counter()
        with self._lock:
            previous = self.owner
            self._epoch += 1
            self.owner = self.director
            stop, self._stop = self._stop, None
            if stop is not None:
                self._last_run['interrupted'] = True
            self._end_interval()
            if stop is not None:
                stop.set()
        if stop is not None:
            # Never wait for an HTTP reply or hold the journal lock while
            # releasing inputs. The old worker may still report a receipt.
            self.runtime.interrupt()
            held = self.runtime.held_inputs
            result = dict(previous=previous, owner=self.owner, requested_at=requested,
                          release_ms=round((time.perf_counter()-start)*1000, 3),
                          held_inputs=held, inputs_released=not any(held.values()))
            self.record('takeover', **result)
            return dict(result, interrupted=True)
        return dict(previous=previous, owner=self.owner, interrupted=False)

    def wait_for_native(self):
        worker = self._worker
        if worker is not None:
            worker.join()

    def command(self, op, *, objective=None, steps=0, action=None, cancel=None, **context):
        with self._commands:
            if self.closed:
                raise RuntimeError('live session closed')
            if op == 'delegate' and (not isinstance(objective, str) or not objective.strip()):
                raise ValueError('delegate requires objective')
            if type(steps) is not int or steps < 0:
                raise ValueError('steps must be a nonnegative integer')
            if op == 'native':
                if not action or not action.get('replies'):
                    raise ValueError('native requires director replies')
                objective = objective or self.task or '执行指挥模型的原生动作'
                steps = len(action['replies'])
            if op not in ('delegate', 'takeover', 'native', 'teleport'):
                raise ValueError('unknown director command')
            profile = context.pop('camera_profile', context.pop('profile', None))
            if profile is not None:
                if profile not in CAMERA_PROFILES:
                    raise ValueError(f'unknown camera profile: {profile!r}')
            transfer = self._revoke()
            if profile is not None:
                self.runtime.profile = profile
            self.record('command', op=op, objective=objective, steps=steps, director=self.director,
                        profile=self.runtime.profile, camera_profile=self.runtime.profile,
                        action=action, epoch=self._epoch,
                        before_frame=self._frame, guide=self.route.describe(), **context)
            if op in ('delegate', 'native'):
                with self._lock:
                    self.runtime.local_context = {key: context[key] for key in ('observed', 'landmark', 'expected')
                                                  if context.get(key)}
                    self._error = None
                    self.owner = 'lumine2' if op == 'delegate' else 'director_model'
                    self._source = 'lumine2' if op == 'delegate' else 'director'
                    self._last_run = dict(epoch=self._epoch, model_source=self._source, active=True,
                                          planned=steps, returned=0, executed=Counter(), interrupted=False)
                    self._stop = stop = threading.Event()
                    self._active_at = time.perf_counter()
                    worker = threading.Thread(target=self._run, daemon=True, name='lumine2-command',
                        args=(self._epoch, stop, objective, steps, action['replies'] if op == 'native' else None))
                    self._worker = worker
                    worker.start()
                    return dict(submitted=True, epoch=self._epoch, model_source=self._source,
                                owner=self.owner, transfer=transfer)
            if op == 'takeover':
                return transfer
            try:
                from .quest_navigation import teleport_to_quest
                map_input = _map_actuator(self.runtime.ref, cancel)
                try:
                    map_input.guard()
                    result = teleport_to_quest(map_input, self.runtime.capture,
                                               out_dir=self.directory, step_prefix=f'{self._epoch}-', **action)
                finally:
                    map_input.close()
            except Exception as exc:
                self.record('direct_error', op=op, error=str(exc))
                raise
            with self._lock:
                self._scene_epoch = self._epoch
                self._tracker = self._tracker_factory()
                self._native_tracker = self._tracker_factory()
                self._last_view = self._previous = self._order_start = self._last_native_feedback = None
                self.runtime.local_context = {}
                reset_scene = getattr(self.runtime, 'reset_scene', None)
                if reset_scene:
                    reset_scene()
            self.record('direct_receipt', op=op, result=result)
            return result

    def status(self, since=None):
        held = self.runtime.held_inputs
        with self._lock:
            end = time.perf_counter()
            current_s = end - self._active_at if self._active_at is not None else 0.
            elapsed = end - self._start
            seconds = self._source_seconds.copy()
            if self._active_at is not None:
                seconds[self._source] += current_s
            native, decisions = seconds['lumine2'], self._source_batches['lumine2']
            data = dict(active=not self.closed, movement_revision=REVISION, target=self.target,
                          owner=self.owner, epoch=self._epoch, cursor=self._seq, run_dir=str(self.directory),
                          held_inputs=held, profile=self.runtime.profile, executed_kinds=dict(self._executed),
                          camera_profile=self.runtime.profile,
                          camera_calibration=camera_calibration(self.runtime.profile),
                          total_batches=sum(self._source_batches.values()), execution_s=round(self._duration + current_s, 4),
                         director_decisions=self._api_decisions, director_blocks=self._source_batches['director'],
                         decisions=decisions, native_s=round(native, 4), wall_s=round(elapsed, 4),
                         native_hz=round(decisions/native, 3) if native else None,
                         wall_hz=round(decisions/elapsed, 3) if elapsed else None)
            data['by_source'] = {name: dict(seconds=round(duration, 6), batches=self._source_batches[name])
                                 for name, duration in seconds.items()}
            if self._last_run:
                data['last_run'] = dict(self._last_run, executed=dict(self._last_run['executed']))
                if 'failed_observations' in self._last_run:
                    data['last_run']['failed_observations'] = [dict(row) for row in self._last_run['failed_observations']]
            if self._error:
                data['native_error'] = self._error
            if since is not None:
                if self._progress_note is not None:
                    data['director_progress'] = dict(self._progress_note)
                if self._last_device_exit:
                    data['last_device_exit'] = dict(self._last_device_exit)
                data['interaction_receipts'] = [dict(r) for r in self._interaction_receipts]
                data['wheel_clicks'] = dict(self._wheel)
                data['hud_transitions'] = [dict(row) for row in self._hud_transitions]
                data['recent_executions'] = [dict(item) for item in self._recent_executions]
                data['recent_orders'] = [dict(order, executed=dict(order['executed'])) for order in self._recent_orders]
                data['executed_empty_streak'] = self._empty_streak
                if self._last_native_feedback:
                    data['last_native_feedback'] = dict(self._last_native_feedback)
                rows = [r for r in self._events if r['seq'] > since and r['event'] != 'frame']
                public_fields = {
                    'seq', 'time', 'elapsed', 'event', 'epoch', 'late', 'op', 'action', 'objective', 'error',
                    'observation_index', 'action_status', 'action_string', 'camera', 'camera_action', 'release_ms',
                    'camera_profile', 'expanded', 'raw', 'camera_calibration',
                    'raw_named_output', 'expanded_output', 'elapsed_s', 'direction', 'direction_ms',
                    'retries', 'inputs_released', 'action_error', 'action_kind', 'inference_status',
                    'previous', 'owner', 'model_source', 'inference_latency_ms',
                    'action_started_at_unix', 'action_finished_at_unix',
                }
                data['events'] = []
                for row in rows[-12:]:
                    fields = public_fields - ({'raw', 'raw_named_output', 'expanded', 'expanded_output'}
                                              if row.get('late') else set())
                    public = {k: v for k, v in row.items() if k in fields}
                    if row['event'] in ('receipt', 'native_error', 'direct_error'):
                        for key in ('error', 'action_error'):
                            if public.get(key):
                                public[key] = _failure_reason(row)
                    data['events'].append(public)
                if len(rows) > 12 or (self._events and since < self._events[0]['seq'] - 1):
                    data['more_events_at'] = str(self.directory / 'events.jsonl')
            return data

    def observe(self, *, since=0, ocr=False, compare=False, full=False):
        with self._frames:
            start = time.perf_counter()
            with self._lock:
                view_epoch = self._epoch
                prior_executions = dict(self._recent_orders[-1]['executed']) if self._recent_orders else {}
            frame = self.runtime.capture().convert('RGB')
            captured = time.time()
            self._frame += 1
            path = self.directory / f'view-{self._frame:06d}.jpg'
            frame.save(path, quality=91)
            hud = _live_hud(frame, ocr=ocr)
            data = dict(frame=self._frame, captured=captured, path=str(path), size=frame.size, hud=hud)
            if ocr:
                from .quest_hud_ocr import read_quest_tracker
                data['quest'] = read_quest_tracker(frame)
            data['marker'] = self._tracker.update(frame, hud=hud, include_ocr=ocr, quest=data.get('quest'))
            if self._previous is not None and compare:
                data['minimap_displacement'] = minimap_displacement(self._previous, frame)
            self._previous = frame
            data['guide'] = self.route.describe(full)
            if full:
                from .quest_navigation import waypoint_targets
                data['waypoints'] = {name: {k: p.get(k) for k in ('label', 'region', 'layer', 'point_id')}
                                     for name, p in waypoint_targets().items()}
                data.update(upstream=COMMIT, task=self.task)
            data['observe_ms'] = round((time.perf_counter() - start)*1000, 2)
            with self._lock:
                if view_epoch == self._epoch:
                    self._track_order(data, prior_executions)
                self._remember_hud(data)
                self.record('frame', **data)
            return dict(data, **self.status(since)), frame

    def close(self):
        with self._commands:
            if not self.closed:
                self._revoke()
                self.runtime.close()
                held = self.runtime.held_inputs
                if any(held.values()):
                    raise RuntimeError(f'inputs remain held: {held}')
                self.closed = True
                if self.lease:
                    self.lease.__exit__(None, None, None)
            result = dict(self.status(), stopped=True, inputs_released=True)
            (self.directory / 'stop.json').write_text(_json(result), encoding='utf-8')
            return result


def _map_actuator(ref, cancel):
    """Use the existing UGA map interface and honour the caller's cancellation."""
    from .qwen4_agent import GameActuator

    class MapActuator(GameActuator):
        def guard(self):
            if cancel is not None and cancel.is_set():
                raise InterruptedError('map command cancelled')
            super().guard()

    return MapActuator(ref)
