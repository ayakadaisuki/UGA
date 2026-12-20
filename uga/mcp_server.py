from __future__ import annotations

import base64
from contextlib import contextmanager, redirect_stdout
import io
import json
import math
import os
import re
import uuid
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uga.director_native import CONTROLLER_LEASE_PATH, _load_safety, _preflight
from uga.native import NativeInput
from uga.mcp_transport import cancelled, cancellation_event, serve_stdio
from uga.knowledge_hub import KnowledgeHub, SEARCH_SCHEMA, search_tool
from uga.guide_tracker import GuideTracker, locate_route_stage
from uga.route_controller import VideoGuideRouteController
from uga.observation import inspect_hud, inspect_quest_marker, inspect_spatial, quest_marker_hint
from uga.phase6_verifiers import verify_live_completion
from uga.qwen4_agent import ALLOWED_KEYS, GameActuator, validate_action
from uga.quest_hud_ocr import QuestTrackerWatcher, read_marker_distance, read_quest_tracker
from uga.follow_guide import load_follow_guide
from uga.live_mcp import LIVE_TOOL, LiveMCP
from uga.teleport_tool import assess_path_safety, is_map_open
from uga.session import new_run, read_frame
from uga.windows import WindowRef, WindowsDesktop
from scripts.director_newapi_lumine2 import (
    Lumine2Delegate,
    Route,
    SESSION_LEASE_PATH,
    SessionError,
    _guard_for,
    _reset_lumine2_contexts,
)

_GAME_TITLES = {"原神", "Genshin Impact"}
_PROCESS_NAME = "yuanshen.exe"
_MCP_CAMERA_DELTA = 400
_MOVEMENT_REVISION = 'native-direct-v8'
_INITIALIZE_VERSIONS = ('2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25')
_OUTPUT_ROOT = ROOT / "artifacts" / "qwen4-quest-runs" / "mcp"
_MCP_MOVEMENT_SUFFIX = (
    "上层指挥器决定任务和追踪切换。追踪文字的有无或变化只作观察信息。"
    "总体任务仅作背景。只执行最新一帧的局部目标，动作限制和停止条件优先。镜头每轴最多400像素。"
    "历史动作可能只预览、被拦截或被截短，画面间隔不固定。按当前实景判断站位和落脚面。"
)
_REFERENCE_IMAGE_NOTICE = (
    "此图仅为攻略中声明的本地静态/历史参考图，用于辨认路段；不是当前游戏画面，"
    "不能证明本次现场已到达、已执行或已完成。图中坐标仅属于参考图。"
)


def _jsonable(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False, default=str))


def _image_block(image) -> dict:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=86, optimize=True)
    return {"type": "image", "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "mimeType": "image/jpeg"}


def _available_follow_guide_ids() -> list[str]:
    guide_dir = ROOT / "guides" / "follow"
    if not guide_dir.is_dir():
        return []
    return sorted(path.stem for path in guide_dir.glob("*.json")
                  if not path.name.endswith(".follow.json") and path.is_file()
                  and re.fullmatch(r"[a-z0-9-]{1,80}", path.stem))


def _follow_phase_report(guide, index: int) -> dict:
    blocks = guide.guide.blocks
    block = blocks[index]
    followed = guide.block(block.id)
    blocked_prerequisites = [item.id for item in blocks[:index + 1]
                             if not guide.block(item.id).runnable]
    metadata = followed.metadata
    evidence = block.evidence.as_dict() if block.evidence is not None else None
    executable = any(action not in {"observe", "stop", "turn-survey"} and not action.startswith("handoff")
                     for action in followed.available_actions)
    return {
        "index": index,
        "number": index + 1,
        "total": len(blocks),
        "id": block.id,
        "kind": block.kind,
        "text": block.text,
        "cue": block.cue,
        "prompt": block.prompt or None,
        "anchor": block.anchor or None,
        "bearing": block.bearing,
        "status": metadata.get("status", "reference"),
        "blocked": bool(blocked_prerequisites),
        "runnable": executable and not blocked_prerequisites,
        "blocked_prerequisites": blocked_prerequisites,
        "available_actions": list(followed.available_actions),
        "acceptance": metadata.get("acceptance", []),
        "guide_evidence": evidence,
        "reference_count": len(followed.references),
    }


def _declared_reference_path(reference: dict) -> Path:
    image_path = reference.get("image")
    if not isinstance(image_path, str) or not image_path.strip():
        raise ValueError("guide reference does not declare a local image")
    if Path(image_path).is_absolute() or ".." in image_path.replace("\\", "/").split("/"):
        raise ValueError("guide reference image must be a project-relative asset")
    try:
        resolved = (ROOT / image_path).resolve(strict=True)
        resolved.relative_to(ROOT.resolve())
    except (OSError, ValueError) as exc:
        raise ValueError("guide reference image is not a local project asset") from exc
    if not resolved.is_file():
        raise ValueError("guide reference image is unavailable")
    return resolved


def _load_declared_reference_image(reference: dict):
    from PIL import Image

    with Image.open(_declared_reference_path(reference)) as image:
        return image.convert("RGB").copy()


def _path_anchors(references):
    from uga.guide_tracker import extract_minimap_features
    from uga.path_progress import parse_video_timestamp

    anchors = []
    for index, reference in enumerate(references):
        if not reference.get('path_hint'):
            continue
        video = 'timestamp' in reference
        if video and parse_video_timestamp(reference['timestamp']) is None:
            continue
        try:
            image = _load_declared_reference_image(reference)
        except (OSError, ValueError):
            continue
        terrain = extract_minimap_features(image, source='video' if video else 'live')
        if terrain['valid'] and terrain['std_v'] >= 8:
            if video:
                reference = dict(reference, video_marker=inspect_quest_marker(image))
            anchors.append((index, reference, terrain))
    return anchors


def _completion_gate(session: dict | None) -> tuple[str, str, Path] | None:
    guide = session.get('follow_guide') if session else None
    if guide is None or not guide.guide.blocks or not session.get('run_dir'):
        return None
    last = guide.guide.blocks[-1]
    checks = [item for item in guide.block(last.id).metadata.get('acceptance', ())
              if item.get('type') == 'quest-completion']
    if len(checks) != 1:
        return None
    check = checks[0]
    title = check.get('title')
    if (not isinstance(title, str) or not title.strip() or
            check.get('text', '任务完成') != '任务完成' or check.get('color', 'green') != 'green'):
        return None
    return last.id, title.strip(), session['run_dir']


def _check_live_completion(target: WindowRef, frame, result: dict, gate: tuple[str, str, Path]):
    block_id, title, run_dir = gate
    proof = result['quest_completion'] = {'block_id': block_id, 'title': title, 'source': 'live',
                                         'status': 'FAIL', 'done_allowed': False, 'streak': 0}
    def capture_next():
        nonlocal frame
        _check_request()
        captured_at = time.time()
        frame = read_frame(target, native=True)
        result['captured_at'] = captured_at
        _check_request()
        return frame

    try:
        proof.update(verify_live_completion(frame, title=title, evidence_dir=run_dir, capture_next=capture_next))
        result['success_verified'] = proof['status'] == 'PASS' and proof['done_allowed'] is True
    except Exception as exc:
        # A failed supplementary capture or evidence write must not hide an action receipt.
        _check_request()
        proof.update(status='FAIL', done_allowed=False, reason=f'completion_check_failed:{type(exc).__name__}')
    return frame


def _observation(target: WindowRef, *, include_ocr: bool = True,
                 tracker_watcher: QuestTrackerWatcher | None = None,
                 completion_gate: tuple[str, str, Path] | None = None) -> tuple[dict, object]:
    result = {'target': str(target), 'captured_at': time.time(), 'success_verified': False}
    frame = read_frame(target, native=True)
    if include_ocr and completion_gate is not None:
        frame = _check_live_completion(target, frame, result, completion_gate)
    # Derive the HUD, watcher update and eventual capture_id from the returned frame only.
    hud = inspect_hud(frame, fast_mode=True)
    if hud.get('ui_mode') == 'unknown' and not hud.get('minimap_present'):
        try:
            from .player_state import detect_player_state
            state = detect_player_state(frame, hud=hud, fast_mode=True)
        except (OSError, RuntimeError, ValueError):
            state = {}
        if state.get('state') == 'device_aim':
            hud = {**hud, 'ui_mode': 'device_aim'}
    map_state = (is_map_open(frame, hud=hud) if hud.get('ui_mode') != 'device_aim'
                 else {"open": False, "reason": "device_aim_hud"})
    result.update(hud=hud, map=map_state)
    if map_state.get('open') or hud.get('ui_mode') != 'world_gameplay':
        result['spatial'] = {'quest_marker': None, 'minimap_compass': None, 'in_quest_area': False}
        if include_ocr:
            if hud.get('ui_mode') == 'device_aim':
                result.update(tracking_state='device_aim', tracking_notice='机关瞄准中，退出后再核对任务徽标。')
            elif map_state.get('open'):
                result.update(tracking_state='map', tracking_notice='地图界面中，需返回世界画面后复核追踪状态')
            else:
                result.update(tracking_state='not_world', tracking_notice='当前不是可识别的世界画面，暂不判断任务追踪状态')
        return result, frame
    spatial = result['spatial'] = inspect_spatial(frame)
    ground = assess_path_safety(frame)
    result['ground'] = {key: ground[key] for key in (
        'risk_level', 'hazard', 'near_ground', 'foot_band', 'ground_occlusion_ratio')}
    marker = spatial.get('quest_marker')
    if include_ocr and marker and marker.get('distance_label'):
        marker['distance_m'] = read_marker_distance(frame, marker['at'])
    spatial['quest_marker_hint'] = quest_marker_hint(marker)
    if not include_ocr:
        return result, frame
    tracker = read_quest_tracker(frame, timeout_s=1.5)
    result["quest_tracker"] = tracker
    if tracker.get("ocr_error"):
        result.update(tracking_state="ocr_error", tracking_notice="追踪栏识别失败，请上层查看截图")
    elif not tracker.get("visible") or not (tracker.get("objective") or tracker.get("title")):
        result.update(tracking_state="unreadable", tracking_notice="未识别到任务追踪文字，请上层复核；不代表任务已取消")
        if tracker_watcher is not None:
            result["tracking_change"] = tracker_watcher.update(tracker)
    else:
        had_text = tracker_watcher is not None and bool(tracker_watcher.last_objective or tracker_watcher.last_title)
        change = tracker_watcher.update(tracker) if tracker_watcher is not None else None
        if had_text and change["changed"]:
            result.update(tracking_state="changed", tracking_change=change,
                          tracking_notice="追踪目标文字发生变化，请上层判断是否切换或恢复任务")
        else:
            result.update(tracking_state="visible", tracking_notice="已识别到任务追踪文字，请上层与当前目标核对")
            if change is not None:
                result["tracking_change"] = change
    return result, frame


def validate_uga_action(arguments: dict) -> dict:
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    kind = arguments.get("kind")
    fields = {
        "teleport_waypoint": {"kind", "target", "x", "y", "region", "map_name", "tp_kind", "area"},
        "teleport_statue_heal": {"kind", "target", "region"},
        "key_tap": {"kind", "key", "ms"},
        "combat_round": {"kind"},
        "wait": {"kind", "ms"},
        "walk": {"kind", "direction", "step"},
        "look": {"kind", "dx", "dy"},
        "turn": {"kind", "deg"},
    }
    if kind not in fields:
        raise ValueError("unsupported UGA action kind")
    if set(arguments) - fields[kind]:
        raise ValueError("unexpected action arguments")
    if kind == "wait":
        milliseconds = arguments.get("ms")
        if type(milliseconds) is not int or not 100 <= milliseconds <= 4000:
            raise ValueError("wait ms must be an integer from 100 to 4000")
    if kind == "key_tap":
        key, milliseconds = arguments.get("key"), arguments.get("ms", 70)
        if type(key) is not str or key.casefold() not in ALLOWED_KEYS:
            raise ValueError("key_tap requires a supported gameplay key")
        if type(milliseconds) is not int or not 40 <= milliseconds <= 1500:
            raise ValueError("key_tap ms must be an integer from 40 to 1500")
        return validate_action({"kind": "key_tap", "key": key, "ms": milliseconds})
    if kind in {"teleport_waypoint", "teleport_statue_heal"}:
        target = arguments.get("target")
        if not isinstance(target, str) or not target.strip() or len(target) > 100:
            raise ValueError("teleport target must be a nonempty string of at most 100 characters")
    if kind == "walk":
        direction = arguments.get("direction")
        step = arguments.get("step", "tap")
        if (type(direction) is not str or direction not in {"w", "a", "s", "d"} or
                type(step) is not str or step not in {"tap", "short"}):
            raise ValueError("walk requires one WASD direction and a tap or short step")
        return validate_action({"kind": "walk", "keys": [direction], "mode": step})
    if kind == "look":
        dx, dy = arguments.get("dx"), arguments.get("dy", 0)
        if (type(dx) is not int or type(dy) is not int or
                not -_MCP_CAMERA_DELTA <= dx <= _MCP_CAMERA_DELTA or
                not -_MCP_CAMERA_DELTA <= dy <= _MCP_CAMERA_DELTA):
            raise ValueError(
                f"look dx and dy must be integers from -{_MCP_CAMERA_DELTA} to {_MCP_CAMERA_DELTA}")
        return {"kind": "look", "dx": dx, "dy": dy}
    if kind == "turn":
        degrees = arguments.get("deg")
        if (type(degrees) not in (int, float) or not math.isfinite(degrees) or
                not -45 <= degrees <= 45):
            raise ValueError("turn deg must be a finite number from -45 to 45")
        return validate_action({"kind": "turn", "deg": degrees})
    return validate_action(arguments)


def _check_request():
    if cancelled():
        raise RuntimeError('MCP request cancelled')


class _SessionInput(NativeInput):
    def stop_requested(self):
        return cancelled() or super().stop_requested()


class _DirectAction(GameActuator):
    def __init__(self, *args, **kwargs):
        self.request_cancel = cancellation_event()
        super().__init__(*args, **kwargs)

    def guard(self):
        if self.request_cancel is not None and self.request_cancel.is_set():
            raise RuntimeError('MCP request cancelled')
        super().guard()

    @property
    def held(self):
        state = self.input_coordinator.cleanup_snapshot()
        return state['remaining_keys'] + state['remaining_buttons']


class MCPController:
    def __init__(self) -> None:
        self.target: WindowRef | None = None
        self.session: dict | None = None
        self.safety = None
        self._capture = None
        self._route_assets = None
        self._hud_guide = None

    def _ready(self):
        _check_request()
        if self.session is not None and (self.session.get('release_error') or
                                         self.session.get('direct') is not None):
            raise RuntimeError('release pending, retry stop_lumine2 before further input')

    def consume_capture(self, capture_id):
        current, self._capture = self._capture, None
        if current is None or type(capture_id) is not str:
            raise ValueError('observe_game first to obtain a capture_id')
        token, target, expires = current
        if capture_id != token or target != self.target or time.monotonic() >= expires:
            raise ValueError('stale or mismatched capture_id, observe_game again')
        return expires

    def _require_target(self) -> WindowRef:
        if self.target is None:
            raise RuntimeError("select a visible Genshin window first")
        return self.target

    def _focus_target(self, controller, focus_once: bool) -> None:
        _check_request()
        if focus_once and not controller.desktop.is_active(controller.target):
            if not controller.desktop.activate(controller.target):
                raise RuntimeError("one-time focus request was not accepted")
            time.sleep(0.25)
        if not controller.desktop.is_active(controller.target):
            raise RuntimeError("game lost foreground; no background input will be sent")

    def _action_lease(self):
        if self.safety is None:
            self.safety = _load_safety()

        @contextmanager
        def lease():
            with self.safety.ControllerLease(CONTROLLER_LEASE_PATH, "uga-lumine2-mcp-action"):
                yield
        return lease

    def list_game_windows(self) -> dict:
        import psutil

        windows = []
        for window in WindowsDesktop().windows():
            if window.title.strip() not in _GAME_TITLES:
                continue
            try:
                process_name = psutil.Process(window.ref.pid).name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if process_name.casefold() != _PROCESS_NAME:
                continue
            windows.append({"target": str(window.ref), "pid": window.ref.pid,
                            "hwnd": window.ref.hwnd, "title": window.title})
        return {"windows": windows}

    def select_game_target(self, target: str) -> dict:
        if self.session is not None:
            raise RuntimeError("stop the active Lumine2 session before changing target")
        if not isinstance(target, str):
            raise ValueError("target must be PID:0xHWND")
        ref = WindowRef.parse(target)
        matching = [window for window in WindowsDesktop().windows()
                    if window.ref == ref and window.title.strip() in _GAME_TITLES]
        if len(matching) != 1:
            raise RuntimeError("target is not one visible Genshin client window")
        import psutil
        try:
            process_name = psutil.Process(ref.pid).name()
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            raise RuntimeError("target process is unavailable") from exc
        if process_name.casefold() != _PROCESS_NAME:
            raise RuntimeError("target process is not YuanShen.exe")
        self.target = ref
        self._capture = None
        self._hud_guide = self._route_assets = None
        return {"selected": str(ref), "title": matching[0].title}

    def _route_observation(self, data, frame):
        """Report live identity and video localization to the director only."""
        tracker = data.get('quest_tracker') or {}
        hud = data.get('hud') or {}
        if not tracker.get('visible') or tracker.get('ocr_error') or hud.get('ui_mode') != 'world_gameplay':
            return None
        match = KnowledgeHub().match_executable_route(tracker.get('title') or '', tracker.get('objective') or '')
        if not match:
            return None
        route_id = match['route_id']
        if not self._route_assets or self._route_assets[0] != match['route_path']:
            ctrl = VideoGuideRouteController(route_path=match['route_path'], use_default_route=False)
            self._route_assets = (match['route_path'], ctrl.stages, GuideTracker(analysis_dir=ctrl.analysis_dir))
        _, stages, video = self._route_assets
        loc = locate_route_stage(video, stages, tracker, frame, hud)
        data['guide_match'] = {'route_id': route_id, 'quest_name': match['quest_name'], 'location': loc}
        if loc and route_id in _available_follow_guide_ids():
            data['guide_match']['follow_guide'] = route_id
            return route_id
        return None

    def observe_game(self, include_ocr: bool = True) -> tuple[dict, object]:
        target = self._require_target()
        if type(include_ocr) is not bool:
            raise ValueError("include_ocr must be a boolean")
        watcher = self.session.get("tracker_watcher") if self.session is not None else None
        self._capture = None
        self._hud_guide = None
        _check_request()
        expires = time.monotonic() + 30.0
        data, frame = _observation(target, include_ocr=include_ocr, tracker_watcher=watcher,
                                   completion_gate=_completion_gate(self.session))
        if include_ocr and not data.get('success_verified'):
            try:
                guide_id = self._route_observation(data, frame)
                if guide_id and self.session is None:
                    self._hud_guide = (target, expires, guide_id)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                data['guide_match_error'] = type(exc).__name__
        _check_request()
        data['capture_id'] = uuid.uuid4().hex
        data['capture_ttl_s'] = max(0, round(expires - time.monotonic(), 3))
        self._capture = (data['capture_id'], target, expires)
        return data, frame

    def _require_follow_execution(self, block_id: str | None, *, execute: bool,
                                  operation: str | None = None) -> None:
        if self.session is None:
            return
        guide = self.session.get("follow_guide")
        if guide is None:
            if block_id is not None:
                raise ValueError("follow_block requires a follow guide on the active session")
            return
        if not isinstance(block_id, str) or not block_id:
            raise ValueError("follow_block is required when a follow guide is active")
        block = guide.block(block_id)
        blocks = guide.guide.blocks
        block_index = next(i for i, item in enumerate(blocks) if item.id == block_id)
        blocked_prerequisites = [item.id for item in blocks[:block_index + 1]
                                 if not guide.block(item.id).runnable]
        executable_actions = {action for action in block.available_actions
                              if action not in {"observe", "stop", "turn-survey"}
                              and not action.startswith("handoff")}
        if execute and blocked_prerequisites:
            raise RuntimeError(
                f"video guide block {block_id} is blocked by prerequisite {blocked_prerequisites[0]}")
        if execute and not executable_actions:
            raise RuntimeError(f"video guide block {block_id} is observation-only or has no executable actions")
        if (execute and operation and blocks[block_index].kind == 'verify' and
                executable_actions == {'goto-visible-landmark'} and 'turn-survey' in block.available_actions and
                operation not in {'walk', 'turn', 'look', 'wait', 'restricted_motion'}):
            raise ValueError('survey permits only walking or looking. Set walk_keys on delegate_lumine2')

    def inspect_follow_guide(self, follow_guide: str | None = None,
                             follow_block: str | None = None,
                             reference_index: int | None = None) -> tuple[dict, object | None]:
        if follow_guide is not None:
            if not isinstance(follow_guide, str) or not re.fullmatch(r"[a-z0-9-]{1,80}", follow_guide):
                raise ValueError("follow_guide must be a local guide id")
            guide_path = ROOT / "guides" / "follow" / f"{follow_guide}.json"
            if not guide_path.is_file():
                raise ValueError("follow guide was not found")
            guide = load_follow_guide(guide_path)
            guide_id = follow_guide
            started = self.session.get("started", {}) if self.session is not None else {}
            bound_to_session = bool(self.session is not None and
                                    (self.session.get("follow_guide") is guide or
                                     started.get("follow_guide_id") == follow_guide or
                                     started.get("follow_guide") == guide.guide.route_id))
        elif self.session is not None and self.session.get("follow_guide") is not None:
            guide = self.session["follow_guide"]
            started = self.session.get("started", {})
            guide_id = started.get("follow_guide_id") or started.get("follow_guide") or guide.guide.route_id
            bound_to_session = True
        else:
            if follow_block is not None or reference_index is not None:
                raise ValueError("follow_block requires a selected or session-bound follow guide")
            return ({"available": False, "session_active": self.session is not None,
                     "guide_ids": _available_follow_guide_ids()}, None)

        if reference_index is not None:
            if type(reference_index) is not int or reference_index < 0:
                raise ValueError("reference_index must be a non-negative integer")
            if follow_block is None:
                raise ValueError("reference_index requires follow_block")
        if follow_block is None:
            stages = [_follow_phase_report(guide, index)
                      for index in range(len(guide.guide.blocks))]
            return ({"available": True, "guide_id": guide_id,
                     "route_id": guide.guide.route_id, "region": guide.guide.region,
                     "bound_to_session": bound_to_session,
                     "session_active": self.session is not None,
                     "stages": stages}, None)

        if not isinstance(follow_block, str) or not follow_block:
            raise ValueError("follow_block must be a block id")
        block = guide.block(follow_block)
        blocks = guide.guide.blocks
        index = next(i for i, item in enumerate(blocks) if item.id == follow_block)
        phase = _follow_phase_report(guide, index)
        references = [dict(reference) for reference in guide.block(follow_block).references]
        neighbors = {}
        if index > 0:
            previous = blocks[index - 1]
            neighbors["previous"] = {"index": index - 1, "id": previous.id,
                                      "kind": previous.kind, "text": previous.text,
                                      "cue": previous.cue}
        if index + 1 < len(blocks):
            following = blocks[index + 1]
            neighbors["next"] = {"index": index + 1, "id": following.id,
                                  "kind": following.kind, "text": following.text,
                                  "cue": following.cue}
        data = {"available": True, "guide_id": guide_id,
                "route_id": guide.guide.route_id, "region": guide.guide.region,
                "bound_to_session": bound_to_session,
                "session_active": self.session is not None,
                "block": phase, "neighbors": neighbors,
                "references": references,
                "reference_notes": {"evidence_note": block.metadata.get("evidence_note"),
                                    "items": [{"image": item.get("image"),
                                               "role": item.get("role"),
                                               "timestamp": item.get("timestamp"),
                                               "note": item.get("note"),
                                               "verification": item.get("verification"),
                                               "coordinate_scope": item.get("coordinate_scope")}
                                              for item in references]},
                "reference_notice": _REFERENCE_IMAGE_NOTICE}
        image = None
        if reference_index is not None:
            if reference_index >= len(references):
                raise ValueError("reference_index is out of range for this block")
            image = _load_declared_reference_image(references[reference_index])
            data["selected_reference"] = {"index": reference_index,
                                           "image": references[reference_index]["image"],
                                           "notice": _REFERENCE_IMAGE_NOTICE}
            if references[reference_index].get('path_hint'):
                data['selected_reference']['reference_marker'] = inspect_quest_marker(image)
        return data, image

    def start_lumine2(self, focus_once: bool = True, task: str | None = None,
                      follow_guide: str | None = None) -> dict:
        if self.session is not None:
            raise RuntimeError("Lumine2 session is already active")
        if type(focus_once) is not bool:
            raise ValueError("focus_once must be a boolean")
        if task is not None and (not isinstance(task, str) or not task.strip() or len(task) > 1200):
            raise ValueError("task must contain 1 to 1200 characters")
        if (follow_guide is None and task is not None and
                ("不可使一切江河干涸" in task or "rivers shall not run dry" in task.casefold())):
            follow_guide = "inexhaustible-rivers"
        elif follow_guide is None and task is None and self._hud_guide:
            observed_target, expires, observed_guide = self._hud_guide
            if self.target == observed_target and time.monotonic() < expires:
                follow_guide = observed_guide
        guide = None
        if follow_guide is not None:
            if not isinstance(follow_guide, str) or not re.fullmatch(r"[a-z0-9-]{1,80}", follow_guide):
                raise ValueError("follow_guide must be a guide id")
            guide_path = ROOT / "guides" / "follow" / f"{follow_guide}.json"
            if not guide_path.is_file():
                raise ValueError("follow guide was not found")
            guide = load_follow_guide(guide_path)
        target = self._require_target()
        _check_request()
        self._capture = None
        self._hud_guide = None
        self.safety = _load_safety()
        session_lease = self.safety.ControllerLease(SESSION_LEASE_PATH, "uga-lumine2-mcp-session")
        session_lease.__enter__()
        driver = None
        run_dir = None
        try:
            route = Route(os.environ.get("UGA_LUMINE2_BASE_URL", "http://127.0.0.1:18101/v1"),
                          os.environ.get("UGA_LUMINE2_MODEL", "Lumine2"),
                          "lumine2_native_movement", 15.0)
            run_dir = new_run(_OUTPUT_ROOT, "session")
            reset = _reset_lumine2_contexts((("movement", route),), run_dir)
            with self._action_lease()():
                runtime_state = _preflight(self.safety)
                desktop = WindowsDesktop()
                visible = [window for window in desktop.windows()
                           if window.ref == target and window.title.strip() in _GAME_TITLES]
                if not visible:
                    raise SessionError("specified PID/HWND is not a visible Genshin client")
                _check_request()
                driver = _SessionInput(target, desktop)
                if focus_once and not driver.is_target_active():
                    if not desktop.activate(target):
                        raise SessionError("one-time focus request was not accepted")
                if not driver.is_target_active():
                    raise SessionError("target is not foreground; no background input will be sent")
                _guard_for(driver)()
            system_suffix = _MCP_MOVEMENT_SUFFIX
            if task is not None:
                system_suffix += "\n\n本次跟跑的总体任务：\n" + task.strip()
            delegate = Lumine2Delegate(target=target, driver=driver, route=route,
                run_dir=run_dir, action_lease=self._action_lease(), guard=_guard_for(driver),
                max_observation_age_s=6.0, max_movement_idle_actions=2,
                native_task=task.strip() if task else '根据指挥给出的当前地标在游戏内移动。',
                system_suffix=system_suffix)
            state = {"target": str(target), "route": route.public(), "run_dir": str(run_dir),
                     "movement_revision": _MOVEMENT_REVISION,
                     "started_at": time.time(), "focus_once": focus_once,
                     "task": task.strip() if task is not None else None,
                     "follow_guide": guide.guide.route_id if guide is not None else None,
                     "follow_guide_id": follow_guide,
                     "runtime_controller_state": runtime_state, "server_reset": reset}
            (run_dir / "mcp-session.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            self.session = {"lease": session_lease, "driver": driver, "delegate": delegate,
                            "route": route, "run_dir": run_dir, "started": state,
                            "follow_guide": guide, "tracker_watcher": QuestTrackerWatcher()}
            return {"started": True, **state}
        except BaseException:
            if driver is not None:
                release_failed = False
                try:
                    with self._action_lease()():
                        driver.release_all()
                except Exception:
                    release_failed = True
                if release_failed or driver.held:
                    self.session = {"lease": session_lease, "driver": driver, "delegate": None,
                                    "route": locals().get("route"), "run_dir": run_dir,
                                    "started": locals().get("state", {}), "follow_guide": guide,
                                    "tracker_watcher": None, "release_error": "session_start_release_failed"}
                    raise RuntimeError("input release failed during session startup; session lease retained")
            session_lease.__exit__(None, None, None)
            raise

    def delegate_lumine2(self, objective: str, max_batches: int = 6,
                         focus_once: bool = True, execute: bool = True,
                         follow_block: str | None = None,
                         walk_keys: list[str] | None = None,
                         max_walk_slices: int | None = None, *, exact_walk: bool = False,
                         max_camera_delta: int = _MCP_CAMERA_DELTA, trim_walk: bool = False) -> tuple[dict, object]:
        if max_walk_slices is not None and (
                type(max_walk_slices) is not int or not 1 <= max_walk_slices <= 6):
            raise ValueError("max_walk_slices must be an integer from 1 to 6")
        if max_walk_slices is not None and not walk_keys:
            raise ValueError("max_walk_slices requires non-empty walk_keys")
        if self.session is None:
            raise RuntimeError("start a Lumine2 session first")
        if walk_keys is not None and (
                type(walk_keys) is not list or len(walk_keys) > 4
                or any(type(key) is not str or key not in {"W", "A", "S", "D"} for key in walk_keys)
                or len(set(walk_keys)) != len(walk_keys)):
            raise ValueError("walk_keys must be a list of distinct W/A/S/D keys")
        if type(exact_walk) is not bool or (exact_walk and (not walk_keys or
                {'W', 'S'} <= set(walk_keys) or {'A', 'D'} <= set(walk_keys))):
            raise ValueError('exact_walk requires a single direction or a diagonal in walk_keys')
        if (type(max_camera_delta) is not int or not 0 <= max_camera_delta <= _MCP_CAMERA_DELTA or
                (max_camera_delta != _MCP_CAMERA_DELTA and walk_keys is None)):
            raise ValueError('custom max_camera_delta requires walk_keys and an integer from 0 to 400')
        if type(trim_walk) is not bool or (trim_walk and (
                not exact_walk or max_camera_delta != 0 or max_walk_slices is None)):
            raise ValueError('trim_walk requires exact_walk, max_camera_delta=0 and max_walk_slices')
        if not isinstance(objective, str) or not objective.strip() or len(objective) > 1200:
            raise ValueError("objective must contain 1 to 1200 characters")
        if type(max_batches) is not int or not 1 <= max_batches <= 8:
            raise ValueError("max_batches must be an integer from 1 to 8")
        if type(focus_once) is not bool or type(execute) is not bool:
            raise ValueError("focus_once and execute must be booleans")
        self._require_follow_execution(follow_block, execute=execute,
                                       operation='restricted_motion' if walk_keys is not None else 'unrestricted')
        self._ready()
        self._capture = None
        delegate_objective = objective.strip()
        # Omitted keys select the upstream movement worker. An explicit list
        # (including [] for camera only) requests the existing constrained mode.
        native_direct = walk_keys is None
        bound_phase = None
        anchors = None
        guide = self.session.get("follow_guide")
        if guide is not None and follow_block is not None:
            blocks = guide.guide.blocks
            block_index = next(i for i, block in enumerate(blocks) if block.id == follow_block)
            block = blocks[block_index]
            report = _follow_phase_report(guide, block_index)
            bound_phase = {"guide_id": self.session.get("started", {}).get("follow_guide_id") or
                           guide.guide.route_id, "index": report["index"],
                           "number": report["number"], "total": report["total"],
                           "block_id": report["id"], "kind": report["kind"],
                           "status": report["status"], "blocked": report["blocked"],
                           "blocked_prerequisites": report["blocked_prerequisites"],
                           "cue": report["cue"]}
            if (native_direct or walk_keys) and block.kind == "goto":
                cache = self.session.setdefault("path_anchors", {})
                if follow_block not in cache:
                    cache[follow_block] = _path_anchors(guide.block(follow_block).references)
                anchors = cache[follow_block]
            if walk_keys and not exact_walk and block.kind == 'goto' and block.cue and not anchors:
                delegate_objective += '\n地标参考（仅用于辨认，方向以实景为准）：' + block.cue[:180]
        if walk_keys is not None:
            allowed = '只允许 ' + '、'.join(walk_keys) if walk_keys else '六组按键全部留空，不移动'
            if exact_walk:
                direction = ''.join(name for key, name in zip('ADWS', '左右前后') if key in walk_keys)
                allowed = f'向{direction}移动时，每个非空按键组必须完整填写 ' + ' '.join(walk_keys)
            if walk_keys:
                allowed = ('从脚边到短步落点有连续落脚面，且方向与局部目标一致时才短步。' + allowed)
            if max_walk_slices is not None:
                allowed += f'，六组中最多{max_walk_slices}组有按键，其余组留空'
            camera = f'镜头每轴最多{max_camera_delta}像素' if max_camera_delta else '锁定镜头，dx=dy=0'
            delegate_objective += f'\n【硬限制】{allowed}。滚轮为0，{camera}。'
        driver = self.session["driver"]
        if driver.held:
            raise RuntimeError("input state was not clear before delegation")
        self._focus_target(driver, focus_once)
        before_events = len(driver.journal)
        try:
            result = self.session["delegate"](delegate_objective, max_batches,
                                               execute=execute, walk_keys=walk_keys, path_anchors=anchors,
                                               native_direct=native_direct,
                                               route_hint=follow_block or '',
                                               max_walk_slices=max_walk_slices, exact_walk=exact_walk,
                                               max_camera_delta=max_camera_delta, trim_walk=trim_walk)
        except BaseException:
            if driver.held:
                self.session['release_error'] = 'delegate_release_failed'
                with self._action_lease()():
                    driver.release_all()
                if not driver.held:
                    self.session.pop('release_error', None)
            raise
        data = result.as_dict()
        released = not driver.held and data.get('inputs_released', True) is True
        if not released:
            self.session['release_error'] = 'delegate_release_unverified'
        data.update({"input_events_before": before_events,
                     "input_events_after": len(driver.journal),
                     "native_direct": native_direct,
                     "inputs_released": released,
                     "execution_mode": "executed" if execute else "preview"})
        if bound_phase is not None:
            data["bound_follow_phase"] = bound_phase
        _check_request()
        observation, frame = self.observe_game()
        data["observation"] = observation
        sent = data.get('actions_sent')
        data['success_verified'] = (execute and released and data.get('ok') is True and
                                    type(sent) is int and sent > 0 and not data.get('actions_uncertain') and
                                    observation.get('success_verified') is True)
        return data, frame

    def execute_uga_action(self, arguments: dict, focus_once: bool = True,
                           follow_block: str | None = None, capture_id=None) -> tuple[dict, object | None]:
        target = self._require_target()
        if type(focus_once) is not bool:
            raise ValueError("focus_once must be a boolean")
        action = validate_uga_action(arguments)
        self._require_follow_execution(follow_block, execute=True, operation=action['kind'])
        self._ready()
        if self.session is not None and self.session['driver'].held:
            raise RuntimeError('input state was not clear before direct action')
        expires = self.consume_capture(capture_id)
        self.safety = self.safety or _load_safety()
        transient_lease = None
        run_dir = self.session['run_dir'] if self.session else new_run(_OUTPUT_ROOT, 'uga-action')
        if self.session is None:
            transient_lease = self.safety.ControllerLease(SESSION_LEASE_PATH, 'uga-lumine2-mcp-direct')
            transient_lease.__enter__()
        try:
            with self._action_lease()():
                _preflight(self.safety)
                actuator = _DirectAction(target, WindowsDesktop())
                try:
                    self._focus_target(actuator, focus_once)
                    actuator.guard()
                    if time.monotonic() >= expires:
                        raise ValueError('capture expired during preflight, observe_game again')
                    result = actuator.execute(action, out_dir=run_dir, step_prefix=f"mcp-{action['kind']}-")
                finally:
                    try:
                        actuator.close()
                        if actuator.held:
                            raise RuntimeError('direct input release failed, retry stop_lumine2')
                    except BaseException:
                        if self.session is None:
                            self.session = {'lease': transient_lease, 'driver': actuator,
                                            'run_dir': run_dir, 'follow_guide': None}
                            transient_lease = None
                        self.session.update(direct=actuator, release_error='direct_input_release_failed')
                        raise
        finally:
            if transient_lease is not None:
                transient_lease.__exit__(None, None, None)
        _check_request()
        observation, frame = self.observe_game()
        return {"result": result, "observation": observation, "inputs_released": True,
                "success_verified": result.get('ok') is True and observation.get('success_verified') is True}, frame

    def status(self) -> dict:
        if self.session is None:
            return {"active": False, "movement_revision": _MOVEMENT_REVISION,
                    "target": str(self.target) if self.target else None,
                    "held_inputs": [], "camera_limit_px": _MCP_CAMERA_DELTA, "request_cancellation": True}
        driver = self.session["driver"]
        direct = self.session.get('direct')
        return {"active": True, "movement_revision": _MOVEMENT_REVISION, "target": str(self.target),
                "foreground": driver.desktop.is_active(self.target) if driver is direct else driver.is_target_active(),
                "held_inputs": list(driver.held) + (direct.held if direct and direct is not driver else []),
                "release_pending": bool(self.session.get('release_error') or direct),
                "route": self.session["route"].public() if self.session.get("route") else None,
                "run_dir": str(self.session["run_dir"])}

    def stop_lumine2(self) -> dict:
        if self.session is None:
            return {"stopped": True, "inputs_released": True, "already_stopped": True}
        session = self.session
        self._capture = None
        driver = session["driver"]
        direct = session.get('direct')
        release_error = None
        try:
            with self._action_lease()():
                if direct is not None:
                    direct.close()
                if driver is not direct:
                    driver.release_all()
            if driver.held or (direct is not None and direct.held):
                release_error = "inputs_remain_held"
        except Exception as exc:
            release_error = type(exc).__name__
        if release_error:
            session['release_error'] = release_error
            return {'stopped': False, 'inputs_released': False, 'release_error': release_error,
                    'run_dir': str(session['run_dir'])}
        session["lease"].__exit__(None, None, None)
        self.session = None
        (session["run_dir"] / "mcp-stop.json").write_text(json.dumps({
            "stopped_at": time.time(), "inputs_released": not driver.held,
            "release_error": release_error}, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"stopped": True, "inputs_released": not driver.held,
                "release_error": release_error, "run_dir": str(session["run_dir"])}

    def close(self) -> None:
        for _ in range(3):
            if self.session is None:
                return
            self.stop_lumine2()
        if self.session is not None:
            raise RuntimeError('controller shutdown could not confirm input release')


_TOOLS = [
    {'name': 'uga_kb_search', 'description': 'Read local guide stages, mechanics or pitfalls. Pass route_hint for the current follow block. No game or model required.',
     'inputSchema': SEARCH_SCHEMA, 'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'idempotentHint': True}},
    {"name": "list_game_windows", "description": "List visible Genshin client windows without activating them.",
     "annotations": {"readOnlyHint": True, "destructiveHint": False},
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "select_game_target", "description": "Select one visible YuanShen.exe window by PID:0xHWND.",
     "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}},
                      "required": ["target"], "additionalProperties": False}},
    {"name": "observe_game", "description": "Capture the selected game and return HUD/quest evidence plus an image. With OCR enabled, a bound guide's final quest-completion check requires two distinct live frames and saved PNGs for success_verified.",
     "inputSchema": {"type": "object", "properties": {"include_ocr": {"type": "boolean", "default": True}},
                      "additionalProperties": False}},
    {"name": "inspect_follow_guide", "description": "Read local follow-guide stages or one block and its declared reference notes/image; works before a session by guide id or uses the active session binding. Read-only: never captures the game, calls a model, advances a guide, or changes session state. Reference images are navigation aids only, not current-run proof.",
     "inputSchema": {"type": "object", "properties": {
         "follow_guide": {"type": "string", "pattern": "^[a-z0-9-]{1,80}$"},
         "follow_block": {"type": "string"},
         "reference_index": {"type": "integer", "minimum": 0}},
         "additionalProperties": False},
     "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True}},
    {"name": "start_lumine2", "description": "Start one foreground Lumine2 session. An explicit follow_guide takes priority. With neither task nor guide, a fresh pre-session HUD and video match can bind its follow guide. Check returned follow_guide_id.",
     "inputSchema": {"type": "object", "properties": {
                      "focus_once": {"type": "boolean", "default": True},
                      "task": {"type": "string", "minLength": 1, "maxLength": 1200},
                      "follow_guide": {"type": "string", "pattern": "^[a-z0-9-]{1,80}$"}},
                      "additionalProperties": False}},
    {"name": "delegate_lumine2", "description": "Give native Lumine2 one local landmark goal for 1-8 batches (default 6). Omit walk_keys for autonomous movement and camera. Set walk_keys only for constrained tests. Default executes, execute=false previews. Guided sessions require follow_block. Use the returned observation, path_matches and quest_markers to choose the next landmark.",
     "inputSchema": {"type": "object", "properties": {"objective": {"type": "string", "minLength": 1, "maxLength": 1200},
                      "max_batches": {"type": "integer", "minimum": 1, "maximum": 8, "default": 6},
                      "focus_once": {"type": "boolean", "default": True},
                      "execute": {"type": "boolean", "default": True},
                       "walk_keys": {"type": "array", "items": {"type": "string", "enum": ["W", "A", "S", "D"]},
                                     "uniqueItems": True, "maxItems": 4,
                                      "description": "For walking, restrict every slot to these keys, e.g. [W,A]. Unconfirmed ground vetoes the affected direction, including S (rear unseen). No jump, sprint, interaction or wheel. [] permits only camera or idle. Omit for other gameplay."},
                       "max_walk_slices": {"type": "integer", "minimum": 1, "maximum": 6,
                                           "description": "Per batch, at most this many 33ms slots with movement. Requires non-empty walk_keys."},
                       "exact_walk": {"type": "boolean", "default": False,
                                      "description": "Require every nonempty slot to contain all walk_keys together, e.g. [W,A] for diagonal only. Idle allowed."},
                       "trim_walk": {"type": "boolean", "default": False,
                                     "description": "Opt in to shortening a uniform six-slot native hold to max_walk_slices. Requires exact_walk=true, max_camera_delta=0 and max_walk_slices. Never adds keys or removes mouse input. Preview first after changing direction or mode."},
                       "max_camera_delta": {"type": "integer", "minimum": 0, "maximum": 400,
                                            "description": "Per-axis camera limit for walk_keys legs. 0 locks camera. Default 400."},
                      "follow_block": {"type": "string"}},
                      "required": ["objective"], "additionalProperties": False}},
    {"name": "execute_uga_action", "description": "Run one bounded UGA action using the latest one-use capture_id from observe_game or an action observation (30s TTL). Guided sessions require follow_block.",
     "inputSchema": {"type": "object", "properties": {
         "kind": {"type": "string", "enum": ["teleport_waypoint", "teleport_statue_heal", "key_tap", "combat_round", "wait", "walk", "look", "turn"]},
         "target": {"type": "string"}, "key": {"type": "string", "enum": sorted(ALLOWED_KEYS)},
         "x": {"type": "number"}, "y": {"type": "number"},
         "region": {"type": "string"}, "map_name": {"type": "string"}, "tp_kind": {"type": "string"},
         "area": {"type": "string"}, "ms": {"type": "integer", "minimum": 40, "maximum": 4000},
         "direction": {"type": "string", "enum": ["w", "a", "s", "d"]},
         "step": {"type": "string", "enum": ["tap", "short"], "default": "tap"},
          "dx": {"type": "integer", "minimum": -_MCP_CAMERA_DELTA, "maximum": _MCP_CAMERA_DELTA},
          "dy": {"type": "integer", "minimum": -_MCP_CAMERA_DELTA, "maximum": _MCP_CAMERA_DELTA},
          "deg": {"type": "number", "minimum": -45, "maximum": 45},
          "capture_id": {"type": "string", "minLength": 32, "maxLength": 32},
         "focus_once": {"type": "boolean", "default": True},
         "follow_block": {"type": "string"}},
          "required": ["kind", "capture_id"], "additionalProperties": False}},
    {"name": "lumine2_status", "description": "Report session foreground and held-input state.",
     "annotations": {"readOnlyHint": True, "destructiveHint": False},
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "stop_lumine2", "description": "Stop the session and release held inputs before unlocking the controller.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
]


class MCPServer:
    def __init__(self, controller: MCPController | None = None, *, local_images: bool = False) -> None:
        self.controller = controller or MCPController()
        self.live = LiveMCP(self.controller)
        self.local_images = local_images
        self._observation_dir: Path | None = None

    def _local_image(self, name: str, data: dict, block: dict) -> dict:
        # Only the local desktop launcher opts in. Never accept an output path
        # from a tool argument, or reuse a filename for a later observation.
        if name == 'inspect_follow_guide':
            path = _declared_reference_path(data['selected_reference'])
            return {'kind': 'reference', 'path': str(path)}
        observation = data.get('observation', data)
        capture_id = observation['capture_id']
        if not re.fullmatch(r'[0-9a-f]{32}', capture_id):
            raise ValueError('invalid observation id')
        if self.controller.session is not None:
            directory = self.controller.session['run_dir'] / 'observations'
            directory.mkdir(exist_ok=True)
        else:
            if self._observation_dir is None:
                self._observation_dir = new_run(_OUTPUT_ROOT, 'observations')
            directory = self._observation_dir
        path = directory / f'{capture_id}.jpg'
        with path.open('xb') as stream:
            stream.write(base64.b64decode(block['data'], validate=True))
        return {'kind': 'live', 'path': str(path), 'capture_id': capture_id}

    def _invoke(self, name: str, arguments: dict) -> tuple[dict, object | None]:
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")
        if name == 'uga_live':
            return self.live.call(arguments)
        if self.live.session is not None:
            if name == 'lumine2_status':
                return self.live.session.status(), None
            if name == 'stop_lumine2':
                return self.live.close(), None
            if name in ('select_game_target', 'start_lumine2', 'delegate_lumine2', 'execute_uga_action'):
                raise RuntimeError('active native session belongs to uga_live on this connection')
        if name == 'uga_kb_search':
            return search_tool(arguments), None
        if name == "list_game_windows":
            return self.controller.list_game_windows(), None
        if name == "select_game_target":
            return self.controller.select_game_target(arguments.get("target")), None
        if name == "observe_game":
            data, image = self.controller.observe_game(arguments.get("include_ocr", True))
            return data, image
        if name == "inspect_follow_guide":
            allowed = {"follow_guide", "follow_block", "reference_index"}
            if set(arguments) - allowed:
                raise ValueError("unexpected inspect_follow_guide arguments")
            return self.controller.inspect_follow_guide(
                arguments.get("follow_guide"), arguments.get("follow_block"),
                arguments.get("reference_index"))
        if name == "start_lumine2":
            return self.controller.start_lumine2(arguments.get("focus_once", True),
                arguments.get("task"), arguments.get("follow_guide")), None
        if name == "delegate_lumine2":
            allowed = {"objective", "max_batches", "focus_once", "execute", "follow_block", "walk_keys", "max_walk_slices"}
            options = {key: arguments[key] for key in ('exact_walk', 'max_camera_delta', 'trim_walk') if key in arguments}
            if (set(arguments) - allowed - options.keys() or
                    ('max_camera_delta' in options and 'walk_keys' not in arguments) or
                    any(arguments[key] is None for key in ('walk_keys', 'max_walk_slices', *options) if key in arguments)):
                raise ValueError("invalid delegate_lumine2 arguments")
            return self.controller.delegate_lumine2(arguments.get("objective"),
                arguments.get("max_batches", 6), arguments.get("focus_once", True),
                arguments.get("execute", True), arguments.get("follow_block"), arguments.get("walk_keys"),
                arguments.get("max_walk_slices"), **options)
        if name == "execute_uga_action":
            action = dict(arguments)
            focus_once = action.pop("focus_once", True)
            follow_block = action.pop("follow_block", None)
            capture_id = action.pop('capture_id', None)
            return self.controller.execute_uga_action(action, focus_once, follow_block, capture_id)
        if name == "lumine2_status":
            return self.controller.status(), None
        if name == "stop_lumine2":
            return self.controller.stop_lumine2(), None
        raise KeyError(f"unknown MCP tool: {name}")

    def handle(self, message: dict) -> dict | None:
        if not isinstance(message, dict):
            raise ValueError("JSON-RPC message must be an object")
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}
        if method == "notifications/initialized" or method == "notifications/cancelled":
            return None
        if method == "initialize":
            requested = params.get('protocolVersion') if isinstance(params, dict) else None
            version = requested or _INITIALIZE_VERSIONS[0]
            if version not in _INITIALIZE_VERSIONS:
                version = _INITIALIZE_VERSIONS[-1]
            return {"jsonrpc": "2.0", "id": request_id, "result": {
                "protocolVersion": version, "capabilities": {"tools": {}},
                "serverInfo": {"name": "uga-lumine2", "version": "0.2.0"}}}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": request_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": [LIVE_TOOL, *_TOOLS]}}
        if method == "tools/call":
            if request_id is None:
                return None
            try:
                if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                    raise ValueError("tools/call requires a tool name")
                try:
                    data, image = self._invoke(params["name"], params.get("arguments", {}))
                finally:
                    if cancelled() and params['name'] in {'start_lumine2', 'delegate_lumine2', 'execute_uga_action'}:
                        self.controller.stop_lumine2()
                    if cancelled() and params['name'] == 'uga_live':
                        self.live.close()
                live_blocks = image if params['name'] == 'uga_live' else []
                block = _image_block(image) if image is not None and params['name'] != 'uga_live' else None
                if block and self.local_images:
                    try:
                        local = self._local_image(params['name'], data, block)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        # An optional file failure must not mask a sent action.
                        local = {'error': type(exc).__name__}
                    data = {'local_image': local, **data}
                payload = _jsonable(data)
                content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}]
                content.extend(live_blocks)
                if block:
                    content.append(block)
                # UGA's original 2024-11-05 follow client consumes this extension too.
                result = {"content": content, "structuredContent": payload}
                return {"jsonrpc": "2.0", "id": request_id, "result": result}
            except Exception as exc:
                payload = {"error": type(exc).__name__, "message": str(exc)[:800]}
                return {"jsonrpc": "2.0", "id": request_id, "result": {
                    "isError": True, "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}}
        if request_id is None:
            return None
        return {"jsonrpc": "2.0", "id": request_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve(self, input_stream=None, output_stream=None) -> None:
        input_stream = input_stream or sys.stdin
        output_stream = output_stream or sys.stdout
        try:
            # Native worker threads also print outside the duration of tools/call.
            # Reserve the original stdout stream exclusively for JSON-RPC lines.
            with redirect_stdout(sys.stderr):
                serve_stdio(self.handle, input_stream, output_stream)
        finally:
            with redirect_stdout(sys.stderr):
                try:
                    self.live.close()
                finally:
                    self.controller.close()


def main() -> None:
    MCPServer().serve(output_stream=sys.stdout)


if __name__ == "__main__":
    main()
