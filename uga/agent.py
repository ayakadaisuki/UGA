"""Closed-loop, tool-calling game agent with preview-by-default input.

The loop is in Python: one fresh frame -> one model decision -> one validated
UGA tool -> release -> a fresh frame. There is never an open-ended key hold while
the model is thinking, and a model-requested stop is not completion evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep, time
from typing import Callable

from .abilities import MAX_STEPS as MAX_MACRO_STEPS, MAX_TOTAL_MS, MacroError, parse_step
from .executor import Executor, ToolResult
from .gs_protocol import Chunk, KEY_VOCAB
from .model_adapter import ModelAdapterError, OpenAICompatibleAdapter, ToolCall
from .movement import InputRefused, MoveStatus
from .observation import inspect_quest_marker, marker_direction, quest_marker_hint
from .path_progress import PathProgress
from .session import MinimapTranslationTracker, _compare, minimap_displacement, new_run, read_frame
from .windows import WindowRef, WindowsDesktop

MAX_NOOP_STREAK = 5
MAX_MOVEMENT_IDLE_STREAK = 1
MAX_CONSECUTIVE_TOOL_ERRORS = 3
DIRECTIONAL_STALL_WARNING_ACTIONS = 2
MAX_UNTRANSLATED_DIRECTIONAL_ACTIONS = 4

_BLOCKED_TOKENS = frozenset(("Alt", "Tab", "Caps", "Pause", "Win"))
_AGENT_KEYS = frozenset(KEY_VOCAB - _BLOCKED_TOKENS)


def _tool_error(name: str, message: str) -> ToolResult:
    return ToolResult(False, name.removeprefix("uga_"), error=message)


def _normalize_macro_steps(raw_steps):
    """Normalize unambiguous model aliases before strict macro validation."""
    if type(raw_steps) is not list:
        return raw_steps
    operations = {"wait", "hold", "tap", "click", "double_click", "drag", "scroll", "look", "chunk"}
    digit_names = dict(zip("0123456789", (
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")))
    function_names = {f"f{number}": name for number, name in zip(
        (*range(1, 8), *range(9, 13)),
        ("One", "Two", "Three", "Four", "Five", "Six", "Seven",
         "Nine", "Ten", "Eleven", "Twelve"))}
    aliases = {"lmb": "LB", "rmb": "RB", "mmb": "MB", "escape": "Esc",
               "backspace": "Back", "return": "Enter", "spacebar": "Space"}
    normalized = []
    for raw in raw_steps:
        if type(raw) is not dict:
            normalized.append(raw)
            continue
        step = dict(raw)
        if "op" not in step and len(step) == 1:
            op, payload = next(iter(step.items()))
            if op in operations and type(payload) is dict and "op" not in payload:
                step = {"op": op, **payload}
        if "op" not in step and step.get("action") in {"tap", "key", "press"}:
            step["op"] = "tap"
            step.pop("action")
        elif step.get("op") in {"key", "press"}:
            step["op"] = "tap"
        if step.get("op") in {"tap", "hold"}:
            if "keys" not in step and type(step.get("key")) is str:
                step["keys"] = [step.pop("key")]
            keys = step.get("keys")
            if type(keys) is list:
                canonical = []
                for token in keys:
                    if type(token) is not str:
                        canonical.append(token)
                        continue
                    folded = token.casefold()
                    if token in digit_names:
                        token = digit_names[token]
                    elif folded in function_names:
                        token = function_names[folded]
                    elif len(token) == 1 and "a" <= token <= "z":
                        token = token.upper()
                    else:
                        token = aliases.get(folded, token)
                    canonical.append(token)
                step["keys"] = canonical
        normalized.append(step)
    return normalized


def _inspect_hud(frame) -> dict:
    try:
        from .observation import inspect_hud
        data = inspect_hud(frame)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"ui_mode": "unknown", "minimap_present": False, "hp_bar_present": False,
            "hp_ratio": None, "low_hp": False, "f_prompt_visible": False}


def _inspect_spatial(frame) -> dict:
    try:
        from .observation import inspect_spatial
        data = inspect_spatial(frame)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"quest_marker": None, "minimap_compass": None, "in_quest_area": False}


def _directional_keys(decision: ToolCall) -> set[str]:
    """Inspect all slices, including direction changes and mixed camera moves."""
    arguments = decision.arguments
    if decision.name == "uga_walk":
        keys = arguments.get("keys") if isinstance(arguments, dict) else None
        return set(keys) & set('WASD') if isinstance(keys, (list, tuple)) else set()
    if decision.name != "uga_macro":
        return set()
    steps = arguments.get("steps") if isinstance(arguments, dict) else None
    if not isinstance(steps, list):
        return set()
    keys = set()
    try:
        for raw in _normalize_macro_steps(steps):
            step = parse_step(raw)
            groups = ([step.keys] if step.op in {"tap", "hold"} else
                      step.chunk.steps if step.op == "chunk" else [])
            keys.update(*groups)
    except ValueError:
        pass  # The full macro validator rejects malformed steps before dispatch.
    return keys & set('WASD')


def _has_directional_input(decision: ToolCall) -> bool:
    return bool(_directional_keys(decision))


def _ground_vetoes(ground: dict, keys) -> dict[str, str]:
    # A requested retreat is also unconfirmed: the camera has no rear strip.
    strips = ground.get('near_ground')
    strips = strips if isinstance(strips, dict) else {}
    blocked = {}
    for key, side in (('W', 'front'), ('A', 'left'), ('D', 'right'), ('S', None)):
        state = strips.get(side) if side else None
        if key in keys and state != 'clear':
            blocked[key] = 'gap' if state == 'gap' else 'unknown'
    return blocked


def _pure_direction_decision(decision: ToolCall) -> str | None:
    steps = decision.arguments.get("steps") if decision.name == "uga_macro" else None
    if not isinstance(steps, list):
        return None
    keys = set()
    try:
        for raw in _normalize_macro_steps(steps):
            step = parse_step(raw)
            if step.op == "wait":
                continue
            if step.op in {"tap", "hold"}:
                keys.update(step.keys)
            elif step.op == "chunk" and not any(step.chunk.mouse):
                keys.update(*step.chunk.steps)
            else:
                return None
    except ValueError:
        return None
    return keys.pop() if len(keys) == 1 and keys <= {"W", "A", "S", "D"} else None


def _bounded_camera_proposal(decision: ToolCall, limit: int) -> ToolCall:
    if decision.source not in {'lumine2_movement_action', 'lumine2_native_movement_action'} or decision.name != 'uga_macro':
        return decision
    steps = decision.arguments.get('steps')
    if set(decision.arguments) != {'steps'} or not isinstance(steps, list) or len(steps) != 1:
        return decision
    try:
        chunk = parse_step(steps[0]).chunk
    except ValueError:
        return decision
    if not chunk or chunk.dz or any(chunk.steps):
        return decision
    span = max(abs(chunk.dx), abs(chunk.dy))
    if span <= limit:
        return decision
    bounded = Chunk(round(chunk.dx * limit / span), round(chunk.dy * limit / span), 0, chunk.steps)
    return replace(decision, arguments={'steps': [{'op': 'chunk', 'action': bounded.history_text}]})


def _shorten_native_walk(decision: ToolCall, executor: Executor) -> ToolCall:
    """Opt-in only. Remove the tail of a uniform six-slot hold, never add input."""
    limit = getattr(executor, 'max_walk_slices', None)
    if (decision.source != 'lumine2_native_movement_action' or decision.name != 'uga_macro'
            or getattr(executor, 'trim_walk', False) is not True or not executor.exact_walk
            or executor.max_camera_delta != 0 or not executor.walk_keys
            or type(limit) is not int or not 1 <= limit < 6):
        return decision
    steps = decision.arguments.get('steps')
    if set(decision.arguments) != {'steps'} or type(steps) is not list or len(steps) != 1:
        return decision
    try:
        chunk = parse_step(steps[0]).chunk
    except ValueError:
        return decision
    if not chunk or any(chunk.mouse) or any(set(group) != executor.walk_keys for group in chunk.steps):
        return decision
    bounded = Chunk(0, 0, 0, chunk.steps[:limit] + ((),) * (6 - limit))
    return replace(decision, arguments={'steps': [{'op': 'chunk', 'action': bounded.history_text}]})


def _with_motion_context(goal: str, context: str) -> str:
    """Keep the command intact, dropping low-priority evidence first."""
    command = '【本轮唯一局部目标】\n' + goal.strip()
    if len(command) > 2048:
        return goal
    lines = []
    room = 2048 - len(command)
    for line in reversed(context.strip().splitlines()):
        if line and len(line) + 1 <= room:
            lines.append(line)
            room -= len(line) + 1
    return '\n'.join([*reversed(lines), command])


def _validate_macro(raw_steps, *, max_camera_delta: int | None = None,
                    walk_keys: frozenset[str] | None = None,
                    max_walk_slices: int | None = None, exact_walk: bool = False) -> list[dict]:
    """Validate a model-selected macro against the installed game grammar."""
    if type(raw_steps) is not list or not 1 <= len(raw_steps) <= MAX_MACRO_STEPS:
        raise MacroError(f"agent macro must contain 1-{MAX_MACRO_STEPS} steps")
    if max_camera_delta is not None and (type(max_camera_delta) is not int or max_camera_delta < 0):
        raise ValueError("max_camera_delta must be a nonnegative integer")
    if exact_walk and not walk_keys:
        raise ValueError('exact_walk requires non-empty walk_keys')
    if max_walk_slices is not None:
        if type(max_walk_slices) is not int or not 1 <= max_walk_slices <= 6:
            raise ValueError("max_walk_slices must be an integer from 1 to 6")
        if not walk_keys:
            raise ValueError("max_walk_slices requires non-empty walk_keys")
    checked = []
    total_ms = 0
    for raw in raw_steps:
        step = parse_step(raw)
        if walk_keys is not None:
            if len(raw_steps) != 1 or step.op != "chunk" or step.chunk.dz:
                raise MacroError("walk_keys requires a single motion chunk with zero wheel")
            denied = set().union(*step.chunk.steps) - walk_keys
            if denied:
                raise MacroError(f"keys outside walk_keys: {', '.join(sorted(denied))}")
            for group in step.chunk.steps:
                if {'W', 'S'} <= set(group) or {'A', 'D'} <= set(group):
                    raise MacroError('opposing directions in one walk slot')
                if exact_walk and group and set(group) != walk_keys:
                    raise MacroError('exact_walk: 每个非空组必须同时按 ' + ' '.join(sorted(walk_keys)))
            if max_walk_slices is not None:
                walk_slots = sum(bool(set(group) & {"W", "A", "S", "D"})
                                 for group in step.chunk.steps)
                if walk_slots > max_walk_slices:
                    raise MacroError(f"walking action exceeds max_walk_slices ({max_walk_slices})")
        if (max_camera_delta is not None and step.op == "chunk" and
                (abs(step.chunk.dx) > max_camera_delta or abs(step.chunk.dy) > max_camera_delta)):
            raise MacroError(f"camera delta exceeds the {max_camera_delta} px delegation limit")
        groups = ([step.keys] if step.op in {"hold", "tap"} else
                  list(step.chunk.steps) if step.op == "chunk" else [])
        for group in groups:
            if not set(group) <= _AGENT_KEYS or set(group) & _BLOCKED_TOKENS:
                raise MacroError("agent macro contains an OS-level or unsupported key")
        total_ms += step.budget_ms
        checked.append(raw)
    if total_ms > MAX_TOTAL_MS:
        raise MacroError(f"agent macro exceeds the {MAX_TOTAL_MS} ms per-call budget")
    return checked


def _game_action(executor: Executor, *, preview: bool, action: Callable[[], ToolResult]) -> ToolResult:
    """Take the shared game-input lease only for the duration of one action."""
    lease_factory = getattr(executor, "action_lease", None)
    lease = lease_factory() if not preview and callable(lease_factory) else nullcontext()
    with lease:
        executor.guard()
        return action()


def dispatch_tool(executor: Executor, call: ToolCall, *, preview: bool) -> ToolResult:
    """Validate a model decision at the execution boundary and route to UGA verbs."""
    if type(call) is not ToolCall or type(call.arguments) is not dict:
        return _tool_error("uga_tool", "invalid_tool_call")
    name, args = call.name, call.arguments
    walk_keys = getattr(executor, "walk_keys", None)
    if walk_keys is not None and name not in {"uga_macro", "uga_observe", "uga_done", "uga_kb_search"}:
        return _tool_error(name, "walk_keys accepts only a motion chunk or observation")
    try:
        if name == 'uga_kb_search':
            from .knowledge_hub import search_tool
            return ToolResult(True, 'kb_search', search_tool(args))
        if name == "uga_zoom":
            if set(args) - {"at", "scale", "enhance", "label"} or "at" not in args:
                return _tool_error(name, "zoom requires at and accepts scale, enhance and label")
            scale = args.get("scale", 3.0)
            enhance = args.get("enhance", True)
            label = args.get("label", "")
            if (type(enhance) is not bool or type(label) is not str or len(label) > 80 or
                    isinstance(scale, bool) or type(scale) not in (int, float) or
                    not math.isfinite(scale)):
                return _tool_error(name, "zoom scale, enhance or label is invalid")
            from .observation import crop_zoom
            current_frame = executor.capture()
            zoomed_img, meta = crop_zoom(current_frame, args["at"], scale=scale,
                                         enhance=enhance, label=label)
            executor._last_zoom = (label or f"{meta['scale']}x@{meta['at']}", zoomed_img, meta)
            return ToolResult(True, "zoom", meta)
        if name == "uga_survey":
            if (set(args) - {"landmarks", "chosen_target", "route_note"} or
                    not {"landmarks", "chosen_target"} <= set(args)):
                return _tool_error(name, "survey requires landmarks and chosen_target")
            landmarks, chosen_target = args["landmarks"], args["chosen_target"]
            route_note = args.get("route_note", "")
            bearings = {"center", "front_left", "front_right", "down_ahead", "up_ahead"}
            if (type(landmarks) is not list or not 1 <= len(landmarks) <= 5 or
                    type(chosen_target) is not str or len(chosen_target) > 120 or
                    type(route_note) is not str or len(route_note) > 200):
                return _tool_error(name, "survey values are invalid")
            cleaned = []
            for item in landmarks:
                if type(item) is not dict or set(item) - {
                        "name", "at", "screen_bearing", "est_distance_m", "is_target", "needs_zoom"}:
                    return _tool_error(name, "landmark fields are invalid")
                point = item.get("at")
                distance = item.get("est_distance_m")
                if (type(item.get("name")) is not str or not 1 <= len(item["name"]) <= 100 or
                        type(point) is not list or len(point) != 2 or
                        any(isinstance(v, bool) or type(v) not in (int, float) or
                            not math.isfinite(v) or not 0 <= v <= 1 for v in point) or
                        item.get("screen_bearing") not in bearings or
                        isinstance(distance, bool) or type(distance) not in (int, float) or
                        not math.isfinite(distance) or not 0.5 <= distance <= 60 or
                        ("is_target" in item and type(item["is_target"]) is not bool) or
                        ("needs_zoom" in item and type(item["needs_zoom"]) is not bool)):
                    return _tool_error(name, "landmark name, coordinates, bearing or distance is invalid")
                cleaned.append({key: item[key] for key in item})
            target = None
            if chosen_target.strip():
                target = next((item for item in cleaned if item["name"] == chosen_target.strip()), None)
                if target is None:
                    target = next((item for item in cleaned if item.get("is_target")), cleaned[0])
            target_at = [round(float(value), 3) for value in target["at"]] if target else None
            data = {"landmarks_count": len(landmarks),
                    "chosen_target": chosen_target.strip(), "target_at": target_at,
                    "est_distance_m": round(float(target["est_distance_m"]), 1) if target else None,
                    "needs_zoom": bool(target and target.get("needs_zoom", False)),
                    "computed_aim_dx_px": int(round((target["at"][0] - 0.5) * 1152)) if target else None,
                    "landmarks": cleaned}
            if route_note:
                data["route_note"] = route_note
            return ToolResult(True, "survey", data)
        if name == "uga_observe":
            if args:
                return _tool_error(name, "observe accepts no arguments")
            return executor.observe_now()
        if name == "uga_lumine2_move":
            if set(args) - {"objective", "max_batches", "visible_landmark", "screen_bearing"}:
                return _tool_error(name, "delegation accepts only objective, max_batches, visible_landmark and screen_bearing")
            objective = args.get("objective")
            max_batches = args.get("max_batches", 6)
            landmark = args.get("visible_landmark")
            bearing = args.get("screen_bearing")
            bearings = {"center": "画面正前方", "front_left": "画面左前方",
                        "front_right": "画面右前方", "down_ahead": "画面前下方",
                        "up_ahead": "画面前上方"}
            if (type(objective) is not str or not objective.strip() or len(objective) > 400 or
                    type(max_batches) is not int or not 1 <= max_batches <= 16 or
                    (landmark is not None and
                     (type(landmark) is not str or not 1 <= len(landmark.strip()) <= 120)) or
                    (bearing is not None and bearing not in bearings)):
                return _tool_error(name, "objective, landmark, bearing or batch budget is invalid")
            composed_objective = objective.strip()
            if landmark is not None or bearing is not None:
                bearing_text = bearings.get(bearing)
                landmark_text = f"可见的{landmark.strip()}方向" if landmark is not None else "目标方向"
                prefix = f"朝{bearing_text}{landmark_text}" if bearing_text else landmark_text
                if prefix.lower() not in composed_objective.lower() and prefix not in composed_objective:
                    composed_objective = f"{prefix}移动：{composed_objective}"
                if len(composed_objective) > 400:
                    return _tool_error(name, "screen-anchored objective must not exceed 400 characters")
            delegate = getattr(executor, "delegate_lumine2", None)
            if not callable(delegate):
                return _tool_error(name, "Lumine2 movement delegate is unavailable")
            if preview:
                return ToolResult(True, "lumine2_move", {"preview": True, "objective": composed_objective,
                                                           "max_batches": max_batches})
            return delegate(composed_objective, max_batches,
                            deadline_at=getattr(executor, "agent_deadline_at", None))
        if name == "uga_walk":
            if set(args) - {"keys", "pace", "ms"}:
                return _tool_error(name, "unexpected walk arguments")
            if ("pace" in args) == ("ms" in args):
                return _tool_error(name, "provide exactly one of pace or ms")
            return _game_action(executor, preview=preview,
                                action=lambda: executor.walk(args.get("keys"), args.get("ms"),
                                                            pace=args.get("pace"), preview=preview))
        if name == "uga_look":
            if set(args) - {"dx", "dy"} or "dx" not in args:
                return _tool_error(name, "look requires dx and optional dy only")
            return _game_action(executor, preview=preview,
                                action=lambda: executor.look(args["dx"], args.get("dy", 0),
                                                            preview=preview))
        if name == "uga_interact":
            if args:
                return _tool_error(name, "interact accepts no arguments")
            return _game_action(executor, preview=preview,
                                action=lambda: executor.interact(preview=preview))
        if name == "uga_macro":
            if set(args) != {"steps"}:
                return _tool_error(name, "macro requires only steps")
            normalized = _normalize_macro_steps(args["steps"])
            if type(normalized) is list:
                for step in normalized:
                    if type(step) is dict and step.get("op") in {"tap", "hold"}:
                        keys = step.get("keys", [])
                        if type(keys) is list and any(
                                type(key) is str and key.casefold() == "f8" for key in keys):
                            raise MacroError("F8 is reserved as the UGA emergency stop key")
            if getattr(executor, "block_world_menu_keys", False):
                blocked = {"Esc", "M", "B", "J", "C", "One", "Two", "Three", "Four", "Five"}
                if type(normalized) is list and any(
                        type(step) is dict and step.get("op") in {"tap", "hold"} and
                        type(step.get("keys")) is list and blocked.intersection(step["keys"])
                        for step in normalized):
                    return ToolResult(False, "macro", error='menu/function key blocked in world_gameplay (Esc opens Paimon menu; "Four" is F4 Battle Pass — use lowercase "four" or "4" for party character 4)')
            checked = _validate_macro(
                normalized, max_camera_delta=getattr(executor, "max_camera_delta", None),
                walk_keys=walk_keys, max_walk_slices=getattr(executor, "max_walk_slices", None),
                exact_walk=getattr(executor, 'exact_walk', False))
            return _game_action(executor, preview=preview,
                                action=lambda: executor.macro(checked, preview=preview))
        if name == "uga_teleport":
            if set(args) == {"destination"}:
                destination = args["destination"]
            elif set(args) == {"anchor"}:  # legacy callers from saved guide prompts
                destination = args["anchor"]
            else:
                return _tool_error(name, "teleport requires only destination")
            return executor.jump_to(destination, preview=preview)
        if name == "uga_done":
            if set(args) - {"reason"} or ("reason" in args and
                    (type(args["reason"]) is not str or len(args["reason"]) > 200)):
                return _tool_error(name, "done accepts an optional reason up to 200 characters")
            return ToolResult(True, "done", {"requested": True,
                                               "reason": args.get("reason", ""),
                                               "verified": False})
        return _tool_error(name, "unknown_tool")
    except InputRefused:
        raise
    except (OSError, RuntimeError) as exc:
        if name == "uga_lumine2_move":
            raise
        return _tool_error(name, f"{type(exc).__name__}: {str(exc)[:240]}")
    except MacroError as exc:
        message = str(exc)
        if name == "uga_macro" and walk_keys is None:
            message += '; valid step examples: {"op":"tap","keys":["four"]}, {"op":"tap","keys":["E"]}, {"op":"hold","keys":["LB"],"ms":600}, {"op":"wait","ms":500}'
        return _tool_error(name, message[:600])
    except (ValueError, TypeError) as exc:
        return _tool_error(name, str(exc)[:240])


def _safe_result(result: ToolResult) -> dict:
    value = result.as_dict()
    # Keep remote model history compact and prevent path/error details from growing unbounded.
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value if len(encoded) <= 8_000 else {"ok": result.ok, "tool": result.tool,
                                                "error": result.error[:240], "truncated": True}


def _jpeg_bytes(frame) -> bytes:
    """Encode the same bounded JPEG that used to be written to disk."""
    image = frame.convert("RGB")
    image.thumbnail((1280, 720))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=80, optimize=True)
    return buffer.getvalue()


def run_agent(target: WindowRef, run_dir: Path, *, executor: Executor,
              adapter: OpenAICompatibleAdapter, goal: str, max_steps: int = 40,
              seconds: float = 300, execute: bool = False,
              capture: Callable[[WindowRef], object] = read_frame,
              max_observation_age_s: float | None = 20.0,
              max_movement_idle_actions: int = MAX_MOVEMENT_IDLE_STREAK,
              settle_s: float = 0.18, deadline_at: float | None = None, on_event: Callable[[dict], None] | None = None,
              require_displacement_before_done: bool = False,
              two_stage_navigation: bool = False) -> dict:
    """Run a bounded autonomous control loop; default mode never sends input."""
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if type(max_movement_idle_actions) is not int or not 1 <= max_movement_idle_actions <= 10:
        raise ValueError("max_movement_idle_actions must be an integer in [1, 10]")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 1:
        raise ValueError("seconds must be finite and at least 1")
    if max_observation_age_s is not None and (
            type(max_observation_age_s) not in (int, float) or not math.isfinite(max_observation_age_s)
            or max_observation_age_s < 1):
        raise ValueError("max_observation_age_s must be None or finite and at least 1")
    if deadline_at is not None and (type(deadline_at) not in (int, float) or not math.isfinite(deadline_at)):
        raise ValueError("deadline_at must be a finite monotonic timestamp")
    if type(goal) is not str or not goal.strip() or len(goal) > 2048:
        raise ValueError("goal must contain 1-2048 characters")
    if not 0 <= settle_s <= 2:
        raise ValueError("settle_s must be in [0, 2]")
    native_direct = getattr(adapter, 'native_direct', False) is True
    if native_direct and (adapter.protocol != 'lumine2_native_movement' or
                          getattr(executor, 'walk_keys', None) is not None):
        raise ValueError('native_direct requires the native protocol and walk_keys=None')
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    deadline = started + seconds
    if deadline_at is not None:
        deadline = min(deadline, deadline_at)
    executor.agent_deadline_at = deadline
    history: list[dict] = []
    events: list[dict] = []
    report = {"target": str(target), "model": adapter.model, "protocol": adapter.protocol,
              "endpoint": adapter.endpoint.api_url, "goal": goal, "mode": "live" if execute else "preview",
              "max_steps": max_steps, "budget_s": seconds, "model_calls": 0, "native_direct": native_direct,
              "max_movement_idle_actions": max_movement_idle_actions,
              "fallback_attempts": 0, "fallback_calls": 0,
              "actions_sent": 0, "actions_uncertain": 0, "actions_previewed": 0, "tool_errors": 0,
              "objective_verified": False, "stop_reason": "incomplete",
              "frames": [], "final_frame": None, "events": events}
    frame = None
    frame_captured_at = None
    frame_captured_unix = None
    frame_evidence = None
    last_frame = None
    last_frame_captured_unix = None
    saved_frames: dict[str, dict] = {}
    noop_streak = consecutive_tool_errors = movement_idle_streak = 0
    next_call_id = 0
    current_tool = None
    recoverable_delegation_errors = 0
    prior_action_frame = None
    look_history: list[int] = []
    translated_steps = 0
    done_challenged = False
    origin_frame = None
    pending_zoom_views: list[tuple[str, object]] = []
    pos_px = [0.0, 0.0]
    total_path_px = 0.0
    visited_landmarks: list[dict] = []
    breadcrumbs: list[str] = []
    active_survey: dict | None = None
    consecutive_zooms = 0
    last_delegation_no_move = False
    last_was_planning_trigger = True
    survey_noop_streak = 0
    local_movement = adapter.protocol in {"lumine2_movement", "lumine2_native_movement"}
    guided_movement = local_movement and not native_direct
    local_movement_idle_sources = {'lumine2_movement_idle', 'lumine2_native_movement_idle'}
    knowledge = None
    if guided_movement and getattr(executor, 'walk_keys', None) is None:
        from .knowledge_hub import model_search
        stage = getattr(executor, 'knowledge_stage', '')
        stage = stage if isinstance(stage, str) else ''
        knowledge = model_search(goal.strip()[:1200], route_hint=stage, limit=1, token_budget=80)
    directional_translation = MinimapTranslationTracker()
    directional_no_motion_streak = 0
    last_direction = None
    last_direction_step = 0
    last_movement_unverified = False
    unverified_walks = 0
    walk_origin = None
    walk_observed = False
    movement_rejection = ""
    camera_streak = 0
    motion_leg = local_movement and getattr(executor, 'walk_keys', None) is not None
    walking_leg = motion_leg and bool(executor.walk_keys)
    exact_leg = walking_leg and getattr(executor, 'exact_walk', False)
    path_anchors = getattr(executor, 'path_anchors', None) if walking_leg or native_direct else None
    path_progress = PathProgress()
    no_pending_frame = object()
    pending_anchor = no_pending_frame
    configured_walk_limit = getattr(executor, 'max_walk_slices', None)
    hp_baseline = None

    def record(event_name: str, **fields) -> dict:
        event = {"step": report["model_calls"], "elapsed_s": round(monotonic() - started, 3),
                 "event": event_name, **fields}
        events.append(event)
        if on_event:
            on_event(event)
        return event

    def handoff(kind, reason, **details):
        report.update(handoff=True, stop_reason=kind)
        record(kind, reason=reason, objective_verified=False, **details)

    def locate_path(image, snapshot, *, forward, step, evidence):
        if not path_anchors or not snapshot.get('minimap_present') or snapshot.get('ui_mode') != 'world_gameplay':
            return None
        try:
            from .guide_tracker import extract_minimap_features
            from .guide_trajectory import match_path_anchor
            match = match_path_anchor(extract_minimap_features(image), path_anchors, forward_fresh=forward)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            if not native_direct:
                raise
            # Reference matching is optional telemetry for the external director.
            record('path_anchor_unavailable', step=step, frame_file=evidence['file'], error_type=type(exc).__name__)
            return None
        if match:
            record('path_anchor', step=step, frame_file=evidence['file'], phase=evidence['phase'], **match)
        return match

    def check_health(snapshot):
        nonlocal hp_baseline
        if snapshot.get("ui_mode") != "world_gameplay":
            return False
        from .qwen4_agent import _evaluate_hp_stop_gate
        reason, hp_baseline, details = _evaluate_hp_stop_gate(snapshot, baseline_hp=hp_baseline)
        if reason:
            handoff("movement_safety_handoff", reason, **details)
            return True
        return False

    def save_observation(image, filename: str, phase: str, *, step: int | None = None,
                         captured_unix_s: float | None = None, **fields) -> dict:
        """Persist one frame and its digest, reusing identical frame bytes.

        Each observation gets its own capture time and phase so a decision can be
        tied back to the exact pixels it saw, while an unchanged screen does not
        produce a duplicate low-value file.
        """
        data = _jpeg_bytes(image)
        digest = hashlib.sha256(data).hexdigest()
        observed_at = time() if captured_unix_s is None else captured_unix_s
        existing = saved_frames.get(digest)
        if existing is not None:
            evidence = {"file": existing["file"], "sha256": digest,
                        "captured_unix_s": observed_at, "phase": phase, "step": step,
                        "reused": True, "duplicate_of": existing["file"], **fields}
        else:
            path = run_dir / filename
            path.write_bytes(data)
            on_disk = hashlib.sha256(path.read_bytes()).hexdigest()
            if on_disk != digest:
                raise OSError("frame digest changed while writing evidence")
            evidence = {"file": filename, "sha256": digest,
                        "captured_unix_s": observed_at, "phase": phase, "step": step,
                        "reused": False, "bytes": len(data), **fields}
            saved_frames[digest] = evidence
        report["frames"].append(dict(evidence))
        record("frame_reused" if evidence["reused"] else "frame_saved", **evidence)
        return evidence

    base_guard = getattr(executor, "guard", None)

    def active_guard() -> None:
        if not (execute or native_direct) or executor.driver is None:
            return
        if monotonic() >= deadline:
            raise InputRefused(MoveStatus.CANCELLED)
        if callable(base_guard):
            base_guard()
        else:
            driver = executor.driver
            if driver.stop_requested():
                raise InputRefused(MoveStatus.CANCELLED)
            if not driver.is_target_active():
                raise InputRefused(MoveStatus.TARGET_INACTIVE)

    if execute and executor.driver is not None:
        # The macro runner calls executor.guard between input slices too.
        executor.guard = active_guard

    try:
        for index in range(1, max_steps + 1):
            if monotonic() >= deadline:
                report["stop_reason"] = "time_budget"
                break
            active_guard()
            try:
                new_capture = frame is None
                if new_capture:
                    frame = capture(target)
                    frame_captured_at = monotonic()
                    frame_captured_unix = time()
                    last_frame = frame
                    last_frame_captured_unix = frame_captured_unix
                from .observation import describe_frame
                quality = describe_frame(frame)["quality"]
                frame_evidence = save_observation(frame, f"frame-{index:03}.jpg", "before_decision",
                                                  step=index, captured_unix_s=frame_captured_unix,
                                                  quality=quality)
                if quality != "usable":
                    record("capture_unusable", quality=quality, frame_file=frame_evidence["file"],
                           frame_sha256=frame_evidence["sha256"])
                    report["stop_reason"] = "unusable_frame"
                    break
                if origin_frame is None:
                    origin_frame = frame
                hud = _inspect_hud(frame)
                if native_direct and new_capture:
                    locate_path(frame, hud, forward=False, step=index, evidence=frame_evidence)
                ground_assessment = None
                walking_risk_note = ''
                no_walk_reason = None
                camera_limit = getattr(executor, 'max_camera_delta', None)
                if walking_leg:
                    executor.max_walk_slices = configured_walk_limit
                    if hud.get('ui_mode') != 'world_gameplay':
                        reason = 'menu_or_overlay' if hud.get('ui_mode') == 'menu_or_overlay' else 'world_hud_unconfirmed'
                        handoff('movement_safety_handoff', reason, step=index, phase='before_model',
                                ui_mode=hud.get('ui_mode'), frame_file=frame_evidence['file'])
                        break
                    from .teleport_tool import assess_path_safety
                    ground_assessment = assess_path_safety(frame)
                    blocked = _ground_vetoes(ground_assessment, executor.walk_keys)
                    if ground_assessment['risk_level'] == 'danger':
                        no_walk_reason = 'ledge_ahead'
                    elif blocked and (getattr(executor, 'exact_walk', False) or set(blocked) == executor.walk_keys):
                        no_walk_reason = 'near_ground_unconfirmed'
                    record('ground_check', step=index, frame_file=frame_evidence['file'],
                           risk_level=ground_assessment['risk_level'], hazard=ground_assessment.get('hazard'),
                           near_ground=ground_assessment.get('near_ground'), blocked=blocked,
                           foot_band=ground_assessment.get('foot_band'),
                           ground_occlusion_ratio=ground_assessment.get('ground_occlusion_ratio', 0.0),
                           walk_blocked=bool(no_walk_reason))
                    if ground_assessment.get('hazard') == 'stair_glare':
                        executor.max_walk_slices = min(configured_walk_limit if configured_walk_limit is not None else 6, 2)
                        walking_risk_note = f'台阶有光效遮挡，本批上限收紧到{executor.max_walk_slices}片，其余留空。'
                        record('walk_limit', step=index, reason='stair_glare', max_walk_slices=executor.max_walk_slices)
                    elif ground_assessment.get('risk_level') == 'danger':
                        walking_risk_note = '前方疑似断崖，本批禁止步行。'
                    if blocked and ground_assessment.get('risk_level') != 'danger':
                        walking_risk_note += '近处落脚面不明，禁用' + '、'.join(blocked) + '。'
                        if no_walk_reason:
                            walking_risk_note += '本批按键全部留空。'
                spatial = {} if local_movement else _inspect_spatial(frame)
                menu_allowed = any(w in goal.lower() for w in (
                    "地图", "map", "菜单", "menu", "背包", "inventory", "纪行", "角色界面"))
                executor.block_world_menu_keys = (
                    hud.get("ui_mode") == "world_gameplay" and not menu_allowed)
                oscillating = (len(look_history) >= 3 or (
                    len(look_history) >= 2 and look_history[-1] * look_history[-2] < 0
                    and min(abs(look_history[-1]), abs(look_history[-2])) >= 300))
                dist_from_start = round(math.hypot(pos_px[0], pos_px[1]), 2)
                spatial_memory = {"pos_px": [round(pos_px[0], 2), round(pos_px[1], 2)],
                    "distance_from_start_px": dist_from_start, "total_path_px": round(total_path_px, 2),
                    "breadcrumbs": breadcrumbs[-6:], "visited_landmarks": visited_landmarks[-8:],
                    "survey_ready": active_survey is not None}
                screen_state = {**hud, "translated_steps": translated_steps, "spatial": spatial,
                    "spatial_memory": spatial_memory, **({
                    "active_survey": {key: active_survey[key] for key in (
                        "chosen_target", "target_at", "est_distance_m", "computed_aim_dx_px", "zoom_confirmed")
                        if key in active_survey}
                } if active_survey else {}), **({
                    "camera_warning": "oscillation_detected: avoid large back-and-forth dx; use |dx|<=300 or walk/delegate"
                } if oscillating else {})}
                executor.capture = lambda captured=frame: captured
                if not local_movement or executor.observe or executor.labels or executor.locate:
                    observed = executor.observe_now(frame=frame)
                    if not observed.ok:
                        record("observe_failed", error=observed.error)
                        report["stop_reason"] = "observe_failed"
                        break
            except (OSError, RuntimeError, ValueError) as exc:
                record("capture_failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
                report["stop_reason"] = "capture_error"
                break

            request_started = monotonic()
            timeout = min(adapter.timeout_s, deadline - request_started)
            if timeout < 0.1:
                report["stop_reason"] = "time_budget"
                break
            try:
                planning_step = bool(index == 1 or (two_stage_navigation and active_survey is None)
                                     or last_was_planning_trigger)
                decision_goal = '' if motion_leg else goal
                if guided_movement:
                    if hud.get('ui_mode') == 'world_gameplay':
                        marker = inspect_quest_marker(frame)
                        hint = quest_marker_hint(marker, camera_only=motion_leg and not walking_leg)
                        if motion_leg and getattr(executor, 'max_camera_delta', None) == 0 and not walking_leg:
                            hint = '仅观察，所有输入留空。'
                        elif walking_leg and marker and marker.get('visible'):
                            hint = marker_direction(marker) + '，仅作方位参考，不能据此改变局部路线。'
                        record('quest_marker', step=index, marker=marker, hint=hint, frame_file=frame_evidence['file'])
                        if not exact_leg:
                            decision_goal += '\n' + hint
                    if walking_leg and hud.get('ui_mode') == 'world_gameplay':
                        if pending_anchor is no_pending_frame:
                            path_progress.observe(None, walked=False, forward=False)
                            anchor = locate_path(frame, hud, forward=False, step=index, evidence=frame_evidence)
                        else:
                            anchor, pending_anchor = pending_anchor, no_pending_frame
                        # Retain both location and marker evidence even when the
                        # current contract leaves no legal non-idle action.
                        if no_walk_reason and camera_limit == 0:
                            handoff('movement_safety_handoff', no_walk_reason, step=index, phase='before_model',
                                    blocked=blocked, ground=ground_assessment, frame_file=frame_evidence['file'],
                                    camera_locked=True, exact_walk=getattr(executor, 'exact_walk', False))
                            break
                        if anchor and exact_leg and anchor.get('arrival_candidate'):
                            decision_goal += '\n可能接近终点。核对实景，看到目标就停步。'
                        if anchor and not exact_leg:
                            if anchor.get('arrival_candidate'):
                                decision_goal += '\n小地图接近本段终点。核对实景，看到目标就停步。'
                            else:
                                decision_goal += '\n攻略参考（仅辨认地标，左右属于参考图）：' + anchor['hint'][:180]
                            video_marker = anchor.get('video_marker')
                            if marker and video_marker:
                                if marker_direction(marker) == marker_direction(video_marker):
                                    decision_goal += '攻略画面也显示' + marker_direction(marker) + '。'
                                else:
                                    decision_goal += '攻略与实景的徽标方向不同，按当前视角核对地标。'
                            turn = anchor.get('turn_error_deg')
                            if turn is not None and 8 <= abs(turn):
                                side = '右' if turn > 0 else '左'
                                decision_goal += (
                                    f'上次直行后参考路线偏{side}约{abs(turn):.0f}度。'
                                    '只可在本批授权的按键和镜头范围内核对；不能安全执行就停步。')
                        if movement_idle_streak and not no_walk_reason:
                            decision_goal += '\n上一批没有输入。按新画面判断，安全且未到目标时才短步移动。'
                            if getattr(executor, 'max_camera_delta', None) != 0:
                                decision_goal += '允许时可原地转镜。'
                    if movement_rejection:
                        decision_goal += (
                            f"\n上一批被拦截，未发送输入。原因是 {movement_rejection}。"
                            "遵守本批限制，无法判断时留空。")
                    elif directional_no_motion_streak >= DIRECTIONAL_STALL_WARNING_ACTIONS:
                        decision_goal += (
                            f"\n最近连续 {directional_no_motion_streak} 批同方向纯移动后，没有检测到可靠的小地图地形位移。"
                            "不要原样重复。没有合规的安全通路就留空。"
                        )
                    elif last_movement_unverified:
                        decision_goal += (
                            "\n上一批已发送移动键，位移未确认。仅在实景有连续落脚面时短步尝试。"
                        )
                if motion_leg and adapter.protocol == 'lumine2_native_movement' and not execute:
                    decision_goal += '\n本轮是预览，不会发送输入。按当前画面提议动作。'
                if motion_leg:
                    command = goal
                    if exact_leg:
                        allowed = ' '.join(key for key in 'WASD' if key in executor.walk_keys)
                        decision_goal += f'\n本批只授权按 {allowed} 移动。无法安全执行就将六组按键全部留空。'
                    if no_walk_reason:
                        walking_risk_note += '仅在目标允许时可原地转镜核对脚边与前方的衔接，否则留空。'
                    if walking_risk_note:
                        command += '\n' + walking_risk_note
                    decision_goal = _with_motion_context(command, decision_goal)
                if local_movement and len(decision_goal) > 2048:
                    decision_goal = goal
                if knowledge and knowledge['hits'] and len(decision_goal) + len(knowledge['context']) + 2 <= 2048:
                    decision_goal += '\n\n' + knowledge['context']
                    report['knowledge_hit_ids'] = knowledge['hit_ids']
                report['model_calls'] = index
                if native_direct:
                    # SASH owns its own history. Only the current landmark and
                    # the fresh frame belong in the native user turn.
                    decision = adapter.choose(goal, frame, history=[], timeout_s=timeout)
                elif getattr(adapter, "accepts_extended_vision", False):
                    decision = adapter.choose(
                        decision_goal, frame, history=history, timeout_s=timeout,
                        previous_frame=prior_action_frame, screen_state=screen_state,
                        zoom_views=list(pending_zoom_views),
                        origin_frame=(origin_frame if dist_from_start >= 5.0 else None),
                        planning_step=planning_step)
                elif getattr(adapter, "accepts_visual_context", False):
                    decision = adapter.choose(
                        decision_goal, frame, history=history, timeout_s=timeout,
                        previous_frame=prior_action_frame, screen_state=screen_state)
                else:
                    decision = adapter.choose(decision_goal, frame, history=history, timeout_s=timeout)
                pending_zoom_views.clear()
                last_was_planning_trigger = False
            except (ModelAdapterError, OSError, RuntimeError, ValueError) as exc:
                report["fallback_attempts"] = int(getattr(adapter, "fallback_attempts", 0))
                report["fallback_calls"] = int(getattr(adapter, "fallback_calls", 0))
                route = getattr(adapter, "last_route", "primary")
                record("model_failed", route=route,
                       error=f"{type(exc).__name__}: {str(exc)[:240]}")
                report["stop_reason"] = "model_error"
                break
            latency = monotonic() - request_started
            report["fallback_attempts"] = int(getattr(adapter, "fallback_attempts", 0))
            report["fallback_calls"] = int(getattr(adapter, "fallback_calls", 0))
            route = getattr(adapter, "last_route", "primary")
            age = monotonic() - (frame_captured_at or request_started)
            if decision.native_request is not None:
                record('native_request', **decision.native_request, frame_file=frame_evidence['file'])
            if decision.native_proposal is not None:
                record('native_proposal', **decision.native_proposal, frame_file=frame_evidence['file'],
                       observation_age_s=round(age, 3))
            preview_only = False
            if (max_observation_age_s is not None and decision.name != "uga_done"
                    and age > max_observation_age_s):
                preview_only = not execute and adapter.protocol == 'lumine2_native_movement'
                record('stale_preview' if preview_only else 'stale_decision_discarded', tool=decision.name,
                       observation_age_s=round(age, 3), limit_s=max_observation_age_s,
                       latency_s=round(latency, 3))
                if not preview_only:
                    report["stop_reason"] = "stale_model_response"
                    break
            if execute or native_direct:
                try:
                    active_guard()
                except InputRefused as exc:
                    record("input_guard_refused", status=str(exc.status))
                    report["stop_reason"] = ("time_budget" if monotonic() >= deadline else
                                              "f8" if exc.status == MoveStatus.CANCELLED else
                                              "target_inactive")
                    break

            if walking_leg and hud.get('ui_mode') == 'world_gameplay':
                bounded = _shorten_native_walk(decision, executor)
                if bounded is not decision:
                    record('walk_shortened', proposed=decision.arguments, bounded=bounded.arguments,
                           max_walk_slices=executor.max_walk_slices)
                    decision = bounded
            if motion_leg and camera_limit and hud.get('ui_mode') == 'world_gameplay':
                bounded = _bounded_camera_proposal(decision, camera_limit)
                if bounded is not decision:
                    record('camera_rescaled', proposed=decision.arguments, bounded=bounded.arguments)
                    decision = bounded
            next_call_id += 1
            call_id = decision.call_id or f"uga_{next_call_id}"
            call_row = {"name": decision.name, "arguments": decision.arguments,
                        "call_id": call_id, "source": decision.source}
            history_added = False

            def append_history_once():
                nonlocal history_added
                if not history_added:
                    history.append({"call": call_row, "result": result_row})
                    history_added = True

            record("decision", tool=decision.name, arguments=decision.arguments,
                   source=decision.source, route=route, latency_s=round(latency, 3),
                   observation_age_s=round(age, 3), frame_quality=quality,
                   freshness_limit_s=max_observation_age_s,
                   frame_file=frame_evidence["file"], frame_sha256=frame_evidence["sha256"],
                   frame_captured_unix_s=frame_evidence["captured_unix_s"],
                   frame_phase=frame_evidence["phase"], frame_reused=frame_evidence["reused"])
            if decision.name == "uga_done":
                if require_displacement_before_done and translated_steps == 0 and not done_challenged:
                    done_challenged = True
                    noop_streak += 1
                    result_row = {"ok": False, "tool": "done", "verified": False,
                                  "error": "done_rejected_once: zero character displacement observed in this session; verify actual movement on screen before claiming done"}
                    append_history_once()
                    record("done_challenged", reason=decision.arguments.get("reason", ""),
                           translated_steps=0)
                    if noop_streak >= MAX_NOOP_STREAK:
                        report["stop_reason"] = "no_progress_tool_streak"
                        record("stopped_no_progress", streak=noop_streak)
                        break
                    frame = frame_captured_at = frame_captured_unix = frame_evidence = None
                    continue
                result = dispatch_tool(executor, decision, preview=not execute)
                result_row = _safe_result(result)
                append_history_once()
                record("stop_requested", reason=decision.arguments.get("reason", ""),
                       objective_verified=False, frame_file=frame_evidence["file"],
                       frame_sha256=frame_evidence["sha256"])
                report["stop_reason"] = "model_requested_stop_unverified"
                break

            if two_stage_navigation and decision.name == "uga_lumine2_move":
                precheck_reason = None
                if hud.get("f_prompt_visible") is True:
                    precheck_reason = "precheck_at_interactable: F prompt is already visible next to character; stop or use uga_zoom to verify instead of delegating movement"
                elif last_delegation_no_move:
                    precheck_reason = ("precheck_stalled_retry: previous delegation produced no independently "
                                       "verified displacement; inspect the current view and choose a visible route "
                                       "before attempting movement again")
                elif (active_survey is None or not active_survey.get("chosen_target") or
                      active_survey.get("target_at") is None):
                    precheck_reason = "precheck_stage1_required: call uga_survey first to name visible landmarks, their [x,y] coordinates, and est_distance_m before uga_lumine2_move"
                elif active_survey["target_at"][0] < 0.10 or active_survey["target_at"][0] > 0.90:
                    precheck_reason = (f"precheck_off_center: target x={active_survey['target_at'][0]:.2f} "
                        f"is at screen edge; center it first with uga_look(dx={active_survey.get('computed_aim_dx_px', 0)})")
                elif active_survey["est_distance_m"] < 2.5:
                    precheck_reason = "precheck_too_close: target est_distance_m < 2.5m; use uga_walk(keys=['W'], pace='short' or 'medium') to avoid overshooting"
                elif active_survey["est_distance_m"] > 22.0 and not active_survey.get("zoom_confirmed"):
                    precheck_reason = "precheck_too_far_unzoomed: target > 22m; call uga_zoom on target_at to confirm identity or survey a nearer intermediate waypoint <=18m"
                if precheck_reason:
                    result_row = {"ok": False, "tool": "lumine2_move",
                                  "precheck_rejected": True, "error": precheck_reason}
                    record("delegation_precheck_rejected", reason=precheck_reason)
                    noop_streak += 1
                    last_was_planning_trigger = True
                    append_history_once()
                    if noop_streak >= MAX_NOOP_STREAK:
                        report["stop_reason"] = "no_progress_tool_streak"
                        record("stopped_no_progress", streak=noop_streak)
                        break
                    continue
            if local_movement and (execute or walking_leg):
                directions = _directional_keys(decision)
                walking = bool(directions)
                camera_only = False
                if decision.name == "uga_macro" and not walking:
                    try:
                        chunks = [parse_step(raw).chunk for raw in decision.arguments["steps"]]
                        camera_only = bool(chunks) and all(
                            chunk and any(chunk.mouse) and not any(chunk.steps) for chunk in chunks)
                    except ValueError:
                        pass
                if guided_movement and execute and check_health(hud):
                    break
                if guided_movement and walking and hud.get("ui_mode") == "world_gameplay":
                    if walking_leg and (unauthorized := directions - set(executor.walk_keys)):
                        record('movement_proposal_rejected', step=index, reason='walk_keys_mismatch',
                               proposed=sorted(directions), authorized=sorted(executor.walk_keys),
                               rejected=sorted(unauthorized), frame_file=frame_evidence['file'])
                        handoff('movement_safety_handoff', 'walk_keys_mismatch', step=index,
                                phase='after_model', proposed=sorted(directions),
                                authorized=sorted(executor.walk_keys), rejected=sorted(unauthorized),
                                frame_file=frame_evidence['file'])
                        break
                    ground = ground_assessment
                    if ground is None:
                        from .teleport_tool import assess_path_safety
                        ground = assess_path_safety(frame)
                    if ground["risk_level"] == "danger" or (not walking_leg and ground.get('hazard') == 'stair_glare'):
                        handoff("movement_safety_handoff", "ledge_ahead", ground=ground)
                        break
                    if walking_leg and (blocked_move := _ground_vetoes(ground, directions)):
                        handoff('movement_safety_handoff', 'near_ground_unconfirmed',
                                blocked=blocked_move, ground=ground, frame_file=frame_evidence['file'])
                        break
                elif guided_movement and walking and hud.get("ui_mode") == "menu_or_overlay":
                    handoff("movement_safety_handoff", "menu_or_overlay")
                    break
                elif walking and walking_leg:
                    handoff('movement_safety_handoff', 'world_hud_unconfirmed', ui_mode=hud.get('ui_mode'))
                    break
            current_tool = decision.name
            if (local_movement and decision.source in local_movement_idle_sources and
                    decision.name == 'uga_observe' and not decision.arguments):
                result = ToolResult(True, 'observe', {'frame_size': list(frame.size), 'hud': hud})
            else:
                result = dispatch_tool(executor, decision, preview=not execute)
            current_tool = None
            result_row = _safe_result(result)
            if local_movement and decision.name != 'uga_observe':
                record('action_result', step=index, tool=decision.name, ok=result.ok, preview=not execute)
            if local_movement and result.ok:
                movement_rejection = ""
                consecutive_tool_errors = 0
            reuse_current_frame = False
            is_zoom = decision.name == "uga_zoom"
            is_survey = decision.name == "uga_survey"
            if result.ok and is_zoom:
                zoom_record = getattr(executor, "_last_zoom", None)
                if zoom_record is not None:
                    zoom_label, zoomed_img, zoom_meta = zoom_record
                    zoom_path = run_dir / f"zoom-{index:03}.png"
                    zoomed_img.save(zoom_path, format="PNG")
                    pending_zoom_views.append((zoom_label, zoomed_img))
                    del pending_zoom_views[:-2]
                    if (active_survey and active_survey.get("target_at") and
                            math.hypot(*(a - b for a, b in zip(
                                decision.arguments["at"], active_survey["target_at"]))) <= 0.18):
                        active_survey["zoom_confirmed"] = True
                    consecutive_zooms += 1
                    if consecutive_zooms > 2:
                        noop_streak += 1
                    result_row["file"] = zoom_path.name
                    result_row["label"] = zoom_label
                reuse_current_frame = True
            elif result.ok and is_survey:
                consecutive_zooms = 0
                survey_noop_streak += 1
                active_survey = dict(result.data, step=index, zoom_confirmed=False)
                if (spatial.get("quest_marker") and not spatial["quest_marker"].get("direction_only")
                        and result.data.get("target_at")):
                    tx, ty = result.data["target_at"]
                    qx, qy = spatial["quest_marker"]["at"]
                    result_row["quest_marker_at"] = spatial["quest_marker"]["at"]
                    result_row["dist_to_quest_marker_norm"] = round(math.hypot(tx - qx, ty - qy), 3)
                for landmark in result.data.get("landmarks", []):
                    visited_landmarks.append({**landmark, "pos_px": [round(pos_px[0], 2), round(pos_px[1], 2)],
                                              "step": index})
                target_at = result.data.get("target_at")
                if target_at and (result.data.get("needs_zoom") or
                                  (result.data.get("est_distance_m") or 0) >= 14.0):
                    from .observation import crop_zoom
                    auto_zoom, auto_meta = crop_zoom(frame, target_at, scale=3.2,
                                                     enhance=True, label=result.data["chosen_target"][:20])
                    auto_path = run_dir / f"zoom-auto-{index:03}.png"
                    auto_zoom.save(auto_path, format="PNG")
                    pending_zoom_views.append((result.data["chosen_target"][:20], auto_zoom))
                    del pending_zoom_views[:-2]
                    active_survey["zoom_confirmed"] = True
                    result_row["auto_zoom_file"] = auto_path.name
                if survey_noop_streak >= 2:
                    noop_streak += 1
                reuse_current_frame = True
            if (decision.source in local_movement_idle_sources and decision.name == "uga_observe"
                    and result.ok):
                movement_idle_streak += 1
                # Direct SASH may pause for a scene change. Give it a fresh
                # frame until the external director's batch or time budget ends.
                if not native_direct and movement_idle_streak >= max_movement_idle_actions:
                    report["handoff"] = True
                    report["stop_reason"] = "movement_idle_handoff"
                    record("movement_idle_handoff", reason="empty_movement_chunk",
                           streak=movement_idle_streak, limit=max_movement_idle_actions,
                           objective_verified=False)
                    append_history_once()
                    break
                record("movement_idle_observation", streak=movement_idle_streak,
                       limit=max_movement_idle_actions, objective_verified=False)
                frame = None
                frame_captured_at = None
                frame_captured_unix = None
                frame_evidence = None
                append_history_once()
                continue
            movement_idle_streak = 0
            is_lumine = decision.name == "uga_lumine2_move"
            nested_actions = result.data.get("actions_sent", 0) if is_lumine else 0
            if type(nested_actions) is int and nested_actions > 0:
                report["actions_sent"] += nested_actions
            recoverable_lumine_stop = is_lumine and result.ok and result.data.get("recoverable_stop") is True
            if recoverable_lumine_stop:
                recoverable_delegation_errors += 1
                report["tool_errors"] += 1
                record("delegation_model_error_recovered", result=result_row,
                       count=recoverable_delegation_errors)
                if recoverable_delegation_errors >= 3:
                    report["stop_reason"] = "repeated_delegation_model_errors"
                    append_history_once()
                    break
            rejected_handoff = (is_lumine and not result.ok and result.data.get('handoff') is True
                                and result.data.get('stop_reason') == 'movement_rejected_handoff'
                                and result.data.get('inputs_released') is True
                                and result.data.get('actions_uncertain') == 0)
            if rejected_handoff:
                record('delegation_rejected_handoff', result=result_row)
                last_delegation_no_move = not result.data.get('player_translated')
                active_survey = None
                last_was_planning_trigger = True
            if is_lumine and not result.ok and not rejected_handoff:
                report["tool_errors"] += 1
                report["actions_uncertain"] += int(bool(result.data.get("actions_uncertain", 0)))
                record("delegation_failed", result=result_row)
                nested_stop = result.data.get("stop_reason")
                report["stop_reason"] = (nested_stop if nested_stop in {
                    "f8", "target_inactive", "time_budget", "safety_error"} else "delegation_error")
                append_history_once()
                break
            backend_result = result.data.get("backend_result") if decision.name == "uga_teleport" else None
            if type(backend_result) is dict and backend_result.get("state") in {
                    "wait_timeout", "launch_unknown", "launch_error", "running"}:
                report["tool_errors"] += 1
                report["actions_uncertain"] += 1
                record("teleport_outcome_unknown", result=result_row,
                       note="direct teleport may still be active; no further actions will be sent")
                report["stop_reason"] = "teleport_outcome_unknown"
                append_history_once()
                break
            if decision.name == "uga_observe" and result.ok:
                noop_streak += 1
                record("observation_tool", result=result_row)
            elif decision.name == 'uga_kb_search' and result.ok:
                consecutive_tool_errors = 0
                record('knowledge_search', result=result_row)
            elif decision.name in {"uga_zoom", "uga_survey"} and result.ok:
                consecutive_tool_errors = 0
                record("visual_inspection_tool", result=result_row)
            elif not result.ok:
                report["tool_errors"] += 1
                consecutive_tool_errors += 1
                record("tool_rejected", result=result_row)
                if consecutive_tool_errors >= MAX_CONSECUTIVE_TOOL_ERRORS:
                    report["stop_reason"] = "repeated_tool_errors"
                    append_history_once()
                    break
                # A validation error can be corrected with a new frame/decision; input errors stop.
                if any(code in result.error for code in ("SessionError:", "_Failure:",
                                                          "OSError:", "PermissionError:")):
                    report["stop_reason"] = "safety_error"
                    append_history_once()
                    break
                if any(code in result.error for code in ("InputReleaseFailed", "InputRefused", "CANCELLED",
                                                          "TARGET_INACTIVE", "RuntimeError:")):
                    report["stop_reason"] = "input_error"
                    append_history_once()
                    break
                if local_movement:
                    movement_rejection = result.error.split(";")[0][:180]
                    if consecutive_tool_errors >= 2 or index == max_steps:
                        handoff("movement_rejected_handoff", "rejected_action", error=movement_rejection,
                                streak=consecutive_tool_errors)
                        append_history_once()
                        break
                noop_streak += 1
            else:
                if not recoverable_lumine_stop:
                    consecutive_tool_errors = 0
                if execute and decision.name not in {"uga_observe"} and not is_lumine:
                    report["actions_sent"] += 1
                elif not execute and not preview_only and decision.name not in {"uga_observe", "uga_lumine2_move"}:
                    report["actions_previewed"] += 1
                if decision.name == "uga_observe" or decision.name == "uga_teleport":
                    noop_streak += 1
                else:
                    noop_streak = 0

            if noop_streak >= MAX_NOOP_STREAK:
                report["stop_reason"] = "no_progress_tool_streak"
                record("stopped_no_progress", streak=noop_streak)
                append_history_once()
                break

            if result.ok and execute and decision.name not in {"uga_observe", "uga_teleport", "uga_zoom", "uga_survey", "uga_kb_search"}:
                if settle_s:
                    sleep(min(settle_s, max(0.0, deadline - monotonic())))
                try:
                    before = frame
                    frame = capture(target)
                    frame_captured_at = monotonic()
                    frame_captured_unix = time()
                    last_frame = frame
                    last_frame_captured_unix = frame_captured_unix
                    quality_after = describe_frame(frame)["quality"]
                    delta = _compare(before, frame) if quality_after == "usable" else {
                        "visual_delta": "unusable_after_frame", "effect": "unknown"}
                    if local_movement:
                        direction = _pure_direction_decision(decision)
                        if not direction or direction != last_direction or last_direction_step != index - 1:
                            directional_translation.clear()
                            directional_no_motion_streak = 0
                        last_direction, last_direction_step = direction, index
                        if not walking:
                            delta["player_translated"] = False
                            delta["minimap_shift_px"] = [0.0, 0.0]
                        if direction:
                            evidence = directional_translation.observe(delta)
                            if evidence is not None:
                                if direction != "W" and evidence["mode"] == "accumulated_forward_minimap_match":
                                    evidence = {**evidence, "mode": "accumulated_directional_minimap_match",
                                                "direction": direction}
                                delta.update(player_translated=True, minimap_shift_px=evidence["shift_px"],
                                             translation_evidence=evidence)
                            directional_no_motion_streak = (directional_no_motion_streak + 1
                                if directional_translation.last_confident_zero else 0)
                        if walking and quality_after == 'usable':
                            if walk_origin is None:
                                walk_origin = before
                            if not delta.get('player_translated') and unverified_walks >= 3:
                                window = minimap_displacement(walk_origin, frame, previous=before)
                                if window and window.get('ncc', window.get('min_ncc', 0)) >= 0.8:
                                    delta.update(player_translated=True, minimap_shift_px=window['shift_px'],
                                                 translation_evidence={**window, 'walk_batches': unverified_walks + 1})
                                    directional_translation.clear()
                                    directional_no_motion_streak = 0
                            if delta.get('player_translated'):
                                walk_origin = None
                            walk_observed = True
                            unverified_walks = 0 if delta.get('player_translated') else unverified_walks + 1
                        last_movement_unverified = walking and not delta.get("player_translated")
                        camera_streak = camera_streak + 1 if camera_only else 0
                        delta.update(walk_direction=direction, unverified_walks=unverified_walks,
                                     stationary_streak=directional_no_motion_streak, camera_streak=camera_streak)
                    after_hud = _inspect_hud(frame)
                    result_row["post_action"] = {
                        "visual_delta": delta.get("visual_delta"),
                        "mean_luma_delta": delta.get("mean_luma_delta"),
                        "changed_fraction": delta.get("changed_fraction"),
                        "minimap_shift_px": delta.get("minimap_shift_px", [0.0, 0.0]),
                        "player_translated": bool(delta.get("player_translated", False)),
                        "camera_whip": bool(delta.get("camera_whip", False)),
                        "ui_mode": after_hud.get("ui_mode", "unknown"),
                        "hp_ratio": after_hud.get("hp_ratio"),
                        "f_prompt_visible": bool(after_hud.get("f_prompt_visible", False))}
                    prior_action_frame = before
                    if decision.name == "uga_look":
                        look_history.append(int(decision.arguments.get("dx", 0)))
                        if (len(look_history) >= 3 or (len(look_history) >= 2
                                and look_history[-1] * look_history[-2] < 0
                                and min(abs(look_history[-1]), abs(look_history[-2])) >= 300)):
                            result_row["warning"] = (
                                "camera_oscillation_detected: stop spinning with large dx; pick a visible path or use |dx|<=300")
                    if decision.name == "uga_walk" or (
                            is_lumine and result.data.get("net_walk_batches", 0) > 0):
                        look_history.clear()
                    sx, sy = delta.get("minimap_shift_px", [0.0, 0.0])
                    if delta.get("player_translated"):
                        pos_px[0] -= sx
                        pos_px[1] -= sy
                        seg = math.hypot(sx, sy)
                        total_path_px += seg
                        breadcrumbs.append(f"step {index} ({decision.name}): delta [{-sx:+.1f},{-sy:+.1f}] -> pos [{pos_px[0]:+.1f},{pos_px[1]:+.1f}]")
                    player_translated = (delta.get("player_translated") is True or
                                         (is_lumine and result.data.get("player_translated") is True))
                    if decision.name == "uga_lumine2_move":
                        last_delegation_no_move = not player_translated
                        active_survey = None
                        last_was_planning_trigger = True
                    elif decision.name in {"uga_walk", "uga_look"} and result.ok:
                        last_delegation_no_move = False
                        if decision.name == "uga_look" and abs(int(decision.arguments.get("dx", 0))) >= 280:
                            active_survey = None
                            last_was_planning_trigger = True
                    if player_translated:
                        translated_steps += 1
                    action_evidence = save_observation(
                        frame, f"action-{index:03}.jpg", "after_action", step=index,
                        captured_unix_s=frame_captured_unix, quality=quality_after, **delta)
                    record("post_action_observation", quality=quality_after, **delta,
                           frame_file=action_evidence["file"],
                           frame_sha256=action_evidence["sha256"],
                           frame_captured_unix_s=action_evidence["captured_unix_s"],
                           frame_phase=action_evidence["phase"],
                           frame_reused=action_evidence["reused"])
                    frame_evidence = action_evidence
                    if decision.name in {"uga_walk", "uga_look", "uga_lumine2_move",
                                          "uga_interact", "uga_macro"}:
                        consecutive_zooms = 0
                        survey_noop_streak = 0
                    if quality_after != "usable":
                        report["stop_reason"] = "unusable_after_action"
                        append_history_once()
                        break
                    if native_direct:
                        locate_path(frame, after_hud, forward=direction == 'W', step=index, evidence=action_evidence)
                    elif guided_movement:
                        if check_health(after_hud):
                            append_history_once()
                            break
                        if hud.get("ui_mode") == "world_gameplay" and after_hud.get("ui_mode") != "world_gameplay":
                            handoff("movement_safety_handoff", "world_hud_lost", ui_mode=after_hud.get("ui_mode"))
                        elif walking and after_hud.get("f_prompt_visible") and not hud.get("f_prompt_visible"):
                            handoff("movement_landmark_handoff", "new_interaction_prompt",
                                    prompt=after_hud.get("f_prompt_text"))
                        elif directional_no_motion_streak >= MAX_UNTRANSLATED_DIRECTIONAL_ACTIONS:
                            handoff("movement_stall_handoff", "repeated_direction_without_minimap_motion",
                                    streak=directional_no_motion_streak, limit=MAX_UNTRANSLATED_DIRECTIONAL_ACTIONS)
                        elif unverified_walks >= 6:
                            handoff("movement_stall_handoff", "displacement_unverified", streak=unverified_walks)
                        elif camera_streak >= 4 and not (motion_leg and not walking_leg):
                            handoff("movement_camera_handoff", "repeated_camera_only", streak=camera_streak)
                        elif walking_leg and walking and path_anchors:
                            anchor = locate_path(frame, after_hud, forward=direction == 'W', step=index,
                                                 evidence=action_evidence)
                            pending_anchor = anchor  # The next decision uses this same frame, even on a miss.
                            review = path_progress.observe(anchor, walked=True, forward=direction == 'W')
                            if review:
                                handoff('movement_path_handoff', review, anchor=anchor, frame_file=action_evidence['file'])
                        if report.get("handoff"):
                            append_history_once()
                            break
                except (OSError, RuntimeError, ValueError) as exc:
                    record("post_action_capture_failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
                    report["stop_reason"] = "post_action_capture_error"
                    append_history_once()
                    break
            elif not reuse_current_frame:
                frame = None
                frame_captured_at = None
                frame_captured_unix = None
                frame_evidence = None  # recapture after observation-only/preview calls
            append_history_once()
        else:
            report["stop_reason"] = "step_budget"
        if walk_observed and report["stop_reason"] in {
                "step_budget", "movement_idle_handoff", "movement_stall_handoff",
                "movement_rejected_handoff", "movement_camera_handoff", "movement_landmark_handoff",
                "movement_path_handoff"}:
            active_guard()
            try:
                settled = capture(target)
                captured_unix = time()
                settled_quality = describe_frame(settled)["quality"]
                evidence = (minimap_displacement(origin_frame, settled, previous=last_frame)
                            if settled_quality == "usable" else None)
                record("settled_observation", quality=settled_quality, translation_evidence=evidence)
                if settled_quality == "usable":
                    last_frame, last_frame_captured_unix = settled, captured_unix
                    settled_hud = _inspect_hud(settled)
                    if guided_movement and not check_health(settled_hud) and not report.get("handoff"):
                        if hud.get("ui_mode") == "world_gameplay" and settled_hud.get("ui_mode") != "world_gameplay":
                            handoff("movement_safety_handoff", "world_hud_lost", ui_mode=settled_hud.get("ui_mode"))
                        elif settled_hud.get("f_prompt_visible") and not hud.get("f_prompt_visible"):
                            handoff("movement_landmark_handoff", "new_interaction_prompt",
                                    prompt=settled_hud.get("f_prompt_text"))
            except (OSError, RuntimeError, ValueError) as exc:
                record("settled_capture_failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
    except InputRefused as exc:
        report["stop_reason"] = ("time_budget" if monotonic() >= deadline else
                                  "f8" if exc.status == MoveStatus.CANCELLED else
                                  "target_inactive")
        record("stopped_by_guard", status=str(exc.status))
    except (OSError, RuntimeError) as exc:
        report["stop_reason"] = "safety_error"
        if current_tool == "uga_lumine2_move":
            report["actions_uncertain"] += 1
        record("safety_failure", error=f"{type(exc).__name__}: {str(exc)[:240]}")
    except KeyboardInterrupt:
        report["stop_reason"] = "interrupted"
    finally:
        if walking_leg:
            executor.max_walk_slices = configured_walk_limit
        driver = executor.driver
        release = getattr(driver, "release_all", None) if driver is not None else None
        if callable(release):
            try:
                release()
            except Exception as exc:
                report["release_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                if report["stop_reason"] == "incomplete":
                    report["stop_reason"] = "release_error"
        if last_frame is not None:
            try:
                report["final_frame"] = save_observation(
                    last_frame, "final.jpg", "final", step=report["model_calls"],
                    captured_unix_s=last_frame_captured_unix)
            except (OSError, RuntimeError, ValueError) as exc:
                report["final_frame_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        report["elapsed_s"] = round(monotonic() - started, 3)
        report["events"] = events
        (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    return report


def add_agent_arguments(parser) -> None:
    parser.add_argument("--target", type=WindowRef.parse, required=True,
                        help="PID:0xHWND from `python -m uga windows`")
    parser.add_argument("--goal", required=True, help="task for the game agent (max 2048 characters)")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1",
                        help="OpenAI-compatible endpoint; HTTP is restricted to localhost/private IPs")
    parser.add_argument("--model", required=True, help="model ID, e.g. Qwen4-35B-A3B-OBLITERATED")
    parser.add_argument("--protocol", choices=("tools", "gamescaling", "lumine2", "lumine2_movement"), default="tools",
                        help="tool calls, GameScaling, full Lumine2, or Lumine2 locomotion actions")
    parser.add_argument("--api-key-env", default="",
                        help="optional environment-variable name containing a bearer token; omitted by default")
    parser.add_argument("--steps", type=int, default=40, help="bounded model turns (positive integer)")
    parser.add_argument("--seconds", type=int, default=300, help="wall-clock budget in seconds (at least 1)")
    parser.add_argument("--max-observation-age", type=float, default=20.0,
                        help="discard live decisions observed longer ago than this; 0 disables the age guard")
    parser.add_argument("--timeout", type=float, default=45.0, help="per-request timeout, 0.1-60 seconds")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--execute", action="store_true", help="enable live game input; default only previews")
    parser.add_argument("--bettergi-teleport", action="store_true",
                        help="enable the direct named-waypoint tool through the installed BetterGI bridge")
    parser.add_argument("--bettergi-root", default=r"F:\BetterGI", help="BetterGI installation root")
    parser.add_argument("--tp-json", type=Path, default=Path(r"F:\BetterGI\GameTask\AutoTrackPath\Assets\tp.json"),
                        help="local BetterGI waypoint table used for unique destination matching")
    parser.add_argument("--delay", type=int, choices=range(31), default=3,
                        help="seconds to focus the game before live input")


def agent_command(args, parser) -> int:
    try:
        if args.api_key_env:
            import os
            api_key = os.environ.get(args.api_key_env)
            if not api_key:
                parser.error(f"environment variable {args.api_key_env} is empty or unset")
        else:
            api_key = None
        adapter = OpenAICompatibleAdapter(args.base_url, args.model, api_key=api_key,
                                          protocol=args.protocol, timeout_s=args.timeout)
    except (ModelAdapterError, ValueError) as exc:
        parser.error(str(exc))
    if args.execute:
        desktop = WindowsDesktop()
        from .__main__ import _countdown
        from .native import NativeInput
        driver = NativeInput(args.target, desktop)
        if not _countdown(driver, args.target, args.delay):
            print(json.dumps({"stop_reason": "f8", "actions_sent": 0}))
            return 130
    else:
        driver = None
    teleport = None
    if args.bettergi_teleport:
        try:
            from .bgi_bridge import BetterGIBridge
            from .teleport import make_bgi_teleport
            teleport = make_bgi_teleport(BetterGIBridge(args.bettergi_root),
                                         waypoint_path=args.tp_json, timeout_s=55)
        except (OSError, ValueError) as exc:
            parser.error(f"cannot configure BetterGI teleport: {exc}")
    def capture(ref):
        return read_frame(ref)
    def guard():
        if driver is None:
            return
        if driver.stop_requested():
            raise InputRefused(MoveStatus.CANCELLED)
        if not driver.is_target_active():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)
    executor = Executor(driver=driver, capture=lambda: None, guard=guard, teleport=teleport)
    run_dir = new_run(args.output_dir, "agent")
    observation_age = None if args.max_observation_age == 0 else args.max_observation_age
    print(json.dumps({"run": str(run_dir), "model": adapter.model, "protocol": adapter.protocol,
                      "mode": "live" if args.execute else "preview"}, ensure_ascii=False), flush=True)
    try:
        report = run_agent(args.target, run_dir, executor=executor, adapter=adapter, goal=args.goal,
                           max_steps=args.steps, seconds=args.seconds, execute=args.execute,
                           capture=capture, max_observation_age_s=observation_age)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({key: report.get(key) for key in
                      ("stop_reason", "model_calls", "actions_sent", "actions_uncertain", "actions_previewed",
                       "objective_verified", "elapsed_s")}, ensure_ascii=False))
    return 0 if report["stop_reason"] in {"model_requested_stop_unverified", "step_budget",
                                          "time_budget"} else 1


def models_command(args, parser) -> int:
    try:
        api_key = None
        if args.api_key_env:
            import os
            api_key = os.environ.get(args.api_key_env)
            if not api_key:
                parser.error(f"environment variable {args.api_key_env} is empty or unset")
        adapter = OpenAICompatibleAdapter(args.base_url, "models", api_key=api_key, timeout_s=8)
        models = adapter.list_models()
    except (ModelAdapterError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, "endpoint": adapter.endpoint.models_url,
                      "models": models}, ensure_ascii=False))
    return 0
