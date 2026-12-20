"""Self-contained Qwen4-driven quest tracking, navigation, and puzzle agent for UGA.

Features:
- Ultra-compact JSON output schema (~25-45 tokens) for high decision frequency
- Async pipeline overlap: prefetches the next Qwen4 inference in a background
  worker while bounded continuous actions (walk / glide / combat) are executing
- 100% self-contained inside UGA (native Win32 capture/input/lease, zero Lumine2/BGI)
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import urllib.request

import numpy as np
from PIL import Image

from .controller_lease import ControllerLease
from . import director_kb
from .knowledge_hub import KnowledgeHub, KnowledgeSlotState
from .phase6_verifiers import verify_live_completion
from .quest_hud_ocr import QuestTrackerWatcher, read_quest_tracker
from .director_native import CONTROLLER_LEASE_PATH
from .follow_brain import ProviderConfig
from .native_capture import async_key_held
from .observation import assess_device_aim_scene, capture_window, inspect_hud
from .player_state import detect_player_state, get_physical_state, is_gliding_state
from .airborne_reflex import AirborneReflexGuard, InputCoordinator, InputInterrupted
from .timing import ActionTimer
from .guide_tracker import GuideTracker, locate_route_stage
from .qwen4_hud import task_detail
from .session import new_run
from .status_overlay import StatusOverlay
from .teleport_tool import assess_path_safety, execute_statue_heal, execute_teleport
from .route_controller import VideoGuideRouteController
from .windows import VK_F8, WindowRef, WindowsDesktop, physical_pixels
from . import windows_input as win_in

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/qwen4-follow-local.json"

ALLOWED_KEYS = frozenset({
    "w", "a", "s", "d", "f", "t", "e", "q", "v", "m", "x", "z", "r", "j",
    "space", "shift", "ctrl", "esc", "enter", "1", "2", "3", "4",
})

# Halved turning amplitude: half the look multiplier and twice the degrees per mouse count.
LOOK_MULT = float(os.environ.get("UGA_LOOK_MULT", "0.75"))
DEG_PER_COUNT = float(os.environ.get("UGA_DEG_PER_COUNT", "0.12"))

# Calibrated fixed walk presets (measured facing target, 937m->934m->927m->914m, ~4.4-4.7 m/s):
#   tap   =   60ms (~0.15m) — fine alignment at devices/edges (<1m)
#   short =  300ms (~1.4m)  — safe step for narrow bridges, stairs, corners (1-6m)
#   long  = 1000ms (~4.3m)  — full stride for wide straight walkways / plazas (>=6m)
# The model picks `mode` based on distance & terrain and can NEVER override key-hold duration.
WALK_STEP_MODES: dict[str, int] = {
    "tap": 60,
    "short": 300,
    "long": 1000,
}
WALK_STEP_DIST_M: dict[str, float] = {
    "tap": 0.15,
    "short": 1.4,
    "long": 4.3,
}
_WALK_MODE_ALIASES: dict[str, str] = {
    "tap": "tap", "micro": "tap", "tiny": "tap", "点按": "tap", "微调": "tap",
    "short": "short", "small": "short", "step": "short", "小步": "short",
    "long": "long", "far": "long", "stride": "long", "大步": "long",
}

# Discrete / abrupt-transition actions should never reuse a mid-action prefetch.
CONTINUOUS_OVERLAP_ACTIONS = frozenset({"walk", "jump_glide", "glide_steer", "combat_round", "wait"})
DISCRETE_STATES = frozenset({"device", "build", "dlg", "dialogue", "map", "quest_complete", "done"})

SYSTEM_PROMPT = """你是 UGA（Universal Game Agent）视觉决策智能体，以类似 DSH/Codex 的「工具优先、必要时再直接操控游戏」范式，自主完成《原神》追踪任务。
收到：图1=全屏画面，图2=左侧任务栏放大图，可选图3=视频攻略本步目标参考画面，任务总目标、【知识库参考】与【状态遥测】。
只输出极简 JSON（禁代码块、禁多余文字）：
{"s":"world","st":"当前阶段目标(<=24字)","t":"简短思考依据(<=22字)","safe":true,"a":{"k":"walk","keys":["w"],"mode":"short"}}

字段：
- s: world|glide|device|build|dlg|combat|cutscene|map|quest_complete
- glide_cancel_land：仅在确认滑翔/空中时用 mode=fold_reopen 或 plunge；climb_control 用 mode=climb 或 drop
- d: 仅当左上角任务栏明确显示数字米数(如63m)时才填整数；若显示"已到达任务区域"或无数字，必须省略d，绝不编造！
- st: 当前阶段目标(<=24字，随进度自动更新)
- t: 本步视觉判断与思考(<=22字)
- q: 仅在任务文字变化或完成时附带简短任务名
- beam_ok: 仅在机关瞄准视角(s="device")时可选输出布尔值；仅当图1明确显示白色光束命中目标晶石并产生折射/连通反馈（与图3一致）才填true，否则填false并继续用look微调！
- a: 下一步决策（【优先调用高层工具】，必要时再用底层键鼠操控）：
  【高层工具】
  {"k":"teleport_waypoint","target":"nearest_quest|<锚点ID/名称/如471或sumeru_dendro_statue>","region":"<可选大区名>","area":"<可选子区域名>","x":<可选X>,"y":<可选Y>}  # 自动开地图→右下角切区域→标准缩放→定位选点/面板区域核验→点击传送→等待落地
  {"k":"teleport_statue_heal","region":"<可选大区名>","target":"<可选神像ID>"}  # 自动回血工具：传送至须弥·化城郭七天神像-草(id=471)并原地等待5秒自动复活回血（仅在需要回血/复活时按需调用）
  {"k":"kb_search","q":"知识库查询关键词(<=20字)","scope":"all|guide|mechanics|pitfalls"}  # 只读本地知识库，不发键鼠输入
  {"k":"combat_round"}  # 全队自动技能循环战斗
  {"k":"done","sum":"完成依据(<=15字)"}  # 仅画面明确出现绿色「任务完成」横幅且任务名匹配时使用
  【底层操控（仅工具无法直接完成时使用）】
  {"k":"look","dx":-600..600,"dy":-400..400}
  {"k":"turn","deg":-360..360}  # 按角度转身(负=左转,正=右转); 找路/对准廊道时优先用它, 如 -90 左转直角
  {"k":"align_quest"}  # 自动识别画面中的世界任务菱形并转向对准
  {"k":"walk","keys":["w"],"mode":"tap|short|long"}  # 按键时长由程序固定(模型不可改ms)，按距离与地形选档：tap=60ms(≈0.15m 机关/拾取/边缘微调) | short=300ms(≈1.4m 窄桥/石梯/拐角/1-6m) | long=1000ms(≈4.3m 宽直步道/广场/≥6m)
  {"k":"jump_glide","fwd":180..450,"ms":400..10000,"dx":-300..300}
  {"k":"glide_steer","keys":["w"],"ms":300..2500,"dx":-300..300}
  {"k":"key_tap","key":"f|t|space|esc|m|v|e|q|x|1|2|3|4","ms":50..1200}
  {"k":"mouse_click","btn":"left|right","ms":50..200}
  {"k":"click_client","x":0..1,"y":0..1,"btn":"left"}
  {"k":"wait","ms":300..3000}

核心原则：
1. 【工具优先】需要传送、回锚点重置位置、切去城区交任务时，直接调用 teleport_waypoint 工具（不要手忙脚乱按 Esc/M！）；仅在需要全队复活/回血时按需调用 teleport_statue_heal；遇路线/机关疑问用 kb_search 查攻略；遇敌用 combat_round。
2. 【视频攻略路线锁与图3对照】必须严格遵循注入的【视频攻略路线锁】当前单步路线与动作约束；有图3时必须对照图3找门洞、石阶、机关或目标晶石，绝不偏离攻略去追随可能指向悬崖下方的游戏任务标记；路线锁禁止的 follow_quest、jump_glide 等动作绝不可输出。判断地面可行性/安全性时，必须检查路线上的小型台阶、窄边与落差，并在JSON中输出 safe:true 或 safe:false。
   【断层保护】walk/follow_quest 返回 reason=ledge_ahead 表示前方断层，禁止继续直走！先 look 观察，再按路线锁寻找桥面/台阶。
3. 【看不到目标先环顾 & 按徽标定方向】大世界中前方被墙/岩石挡住、找不到目标、或蓝色任务菱形在画面边缘/身后时，严禁向前 walk/jump_glide/glide_steer！先按 X 脱攀（若右下角有 X+Space 攀爬图标）。转向用 turn(deg)：小徽标在画面右侧就 turn(deg=+30..45)，在左侧就 turn(deg=-30..45)，每次转后重新看画面；徽标进入画面中部(|x-0.5|<0.2)或消失即停止转向并立刻 walk，最多连转 2 次，禁止原地转圈。
4. 【禁止误判爬墙为滑翔】右下角出现 X(松手)+Space(跳) 图标且人物贴墙是攀爬而非滑翔！先 key_tap(key="x",ms=80) 松手落地，再 look(dx=550) 背离墙面环顾，绝不落地后直扑原墙。
5. 【机关与地图】机关视角(右下有Space退出)只用小幅 look(dx/dy) 瞄准，严禁 WASD；对照图3确认光束已命中目标晶石并折射连通后输出 beam_ok:true 并 key_tap(key="space",ms=1000) 退出；地图界面(s="map")若想传送直接调用 teleport_waypoint 或 teleport_statue_heal，仅确认不传送想返回大世界时按一次 Esc。
"""


def encode_jpeg_b64(image, max_size: tuple[int, int] | None = (960, 546), quality: int = 84) -> str:
    view = image.convert("RGB")
    if max_size is not None:
        view.thumbnail(max_size)
    buf = BytesIO()
    view.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_json_object(text: str) -> dict[str, Any]:
    raw = re.sub(r"<think>[\s\S]*?</think>", "", text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in model reply: {raw[:200]}")
    obj = json.loads(raw[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Model reply must be a JSON object")
    # Support both compact {"s":..,"a":..} and verbose {"state":..,"action":..}
    action = obj.get("a") if isinstance(obj.get("a"), dict) else obj.get("action")
    if not isinstance(action, dict):
        raise ValueError("Model reply missing action object")
    state = str(obj.get("s") or obj.get("state") or "world").strip().lower()
    dist = obj.get("d") if "d" in obj else obj.get("distance_m")
    quest = obj.get("q") if "q" in obj else obj.get("quest_text")
    thought = obj.get("t") if "t" in obj else (obj.get("thought") or obj.get("reason"))
    stage = obj.get("st") if "st" in obj else obj.get("stage_goal")
    normalized: dict[str, Any] = {"state": state, "action": action}
    if dist is not None:
        normalized["distance_m"] = dist
    if quest:
        normalized["quest_text"] = str(quest)[:80]
    if thought:
        normalized["thought"] = str(thought).strip()[:80]
    if stage:
        normalized["stage_goal"] = str(stage).strip()[:60]
    if "safe" in obj:
        normalized["safe"] = obj["safe"]
    if "beam_ok" in obj:
        normalized["beam_ok"] = bool(obj["beam_ok"])
    return normalized


def validate_action(action: dict[str, Any]) -> dict[str, Any]:
    kind = str(action.get("k") or action.get("kind") or "").strip().lower()
    if kind == "look":
        dx = max(-600, min(600, int(round(float(action.get("dx", 0))))))
        dy = max(-400, min(400, int(round(float(action.get("dy", 0))))))
        return {"kind": "look", "dx": dx, "dy": dy}
    if kind == "turn":
        deg = max(-360.0, min(360.0, float(action.get("deg", 0))))
        return {"kind": "turn", "deg": deg}
    if kind == "align_quest":
        return {"kind": "align_quest"}
    if kind == "follow_quest":
        secs = max(3.0, min(20.0, float(action.get("seconds", 8))))
        return {"kind": "follow_quest", "seconds": secs, "sprint": bool(action.get("sprint", False))}
    if kind == "walk":
        raw_keys = action.get("keys") or ["w"]
        keys = [str(k).lower() for k in raw_keys if str(k).lower() in {"w", "a", "s", "d"}]
        if not keys:
            keys = ["w"]
        raw_mode = action.get("mode") if action.get("mode") is not None else action.get("step")
        mode: str | None = None
        if raw_mode is not None:
            mode = _WALK_MODE_ALIASES.get(str(raw_mode).strip().lower())
        if mode is None:
            # Snap any legacy ms/duration_ms input to the nearest calibrated fixed preset
            raw_ms = action.get("ms", action.get("duration_ms"))
            if raw_ms is None:
                mode = "short"
            else:
                ms_val = float(raw_ms)
                if ms_val <= 150.0:
                    mode = "tap"
                elif ms_val <= 650.0:
                    mode = "short"
                else:
                    mode = "long"
        dur = WALK_STEP_MODES[mode]
        raw_dur = action.get("duration_ms")
        if mode == "short" and any(k in {"a", "d"} for k in keys) and raw_dur is not None:
            dur = max(WALK_STEP_MODES["tap"], min(WALK_STEP_MODES["short"], int(round(float(raw_dur)))))
        return {"kind": "walk", "mode": mode, "keys": keys, "duration_ms": dur, "sprint": False}
    if kind == "jump_glide":
        fwd = max(150, min(500, int(round(float(action.get("fwd", action.get("forward_ms", 260)))))))
        glide = max(300, min(10000, int(round(float(action.get("ms", action.get("glide_ms", 2500)))))))
        dx = max(-300, min(300, int(round(float(action.get("dx", 0))))))
        return {"kind": "jump_glide", "forward_ms": fwd, "glide_ms": glide, "dx": dx}
    if kind == "glide_steer":
        raw_keys = action.get("keys") or ["w"]
        keys = [str(k).lower() for k in raw_keys if str(k).lower() in {"w", "a", "s", "d"}]
        dur = max(200, min(3000, int(round(float(action.get("ms", action.get("duration_ms", 1000)))))))
        dx = max(-300, min(300, int(round(float(action.get("dx", 0))))))
        return {"kind": "glide_steer", "keys": keys, "duration_ms": dur, "dx": dx}
    if kind == "glide_cancel_land":
        mode = str(action.get("mode", "")).lower().strip()
        if mode not in {"fold_reopen", "plunge"}:
            raise ValueError("glide_cancel_land mode must be fold_reopen or plunge")
        return {"kind": kind, "mode": mode, "fall_ms": max(150, min(1800, int(action.get("fall_ms", 700))))}
    if kind == "climb_control":
        mode = str(action.get("mode", "")).lower().strip()
        if mode not in {"climb", "drop"}:
            raise ValueError("climb_control mode must be climb or drop")
        keys = [str(k).lower() for k in (action.get("keys") or ["w"]) if str(k).lower() in {"w", "a", "s", "d"}]
        return {"kind": kind, "mode": mode, "keys": keys or ["w"], "duration_ms": max(100, min(3000, int(action.get("ms", 1000))))}
    if kind == "key_tap":
        key = str(action.get("key", "")).lower().strip()
        if key not in ALLOWED_KEYS:
            raise ValueError(f"Disallowed key: {key!r}")
        hold = max(40, min(1500, int(round(float(action.get("ms", action.get("hold_ms", 70)))))))
        return {"kind": "key_tap", "key": key, "hold_ms": hold}
    if kind == "mouse_click":
        btn = str(action.get("btn", action.get("button", "left"))).lower().strip()
        if btn not in {"left", "right", "middle"}:
            raise ValueError(f"Invalid mouse button: {btn!r}")
        hold = max(40, min(500, int(round(float(action.get("ms", action.get("hold_ms", 70)))))))
        return {"kind": "mouse_click", "button": btn, "hold_ms": hold}
    if kind == "click_client":
        x = max(0.02, min(0.98, float(action.get("x", 0.5))))
        y = max(0.02, min(0.98, float(action.get("y", 0.5))))
        btn = str(action.get("btn", action.get("button", "left"))).lower().strip()
        if btn not in {"left", "right"}:
            btn = "left"
        return {"kind": "click_client", "x": round(x, 4), "y": round(y, 4), "button": btn}
    if kind == "drag_client":
        x1 = max(0.02, min(0.98, float(action.get("x1", 0.5))))
        y1 = max(0.02, min(0.98, float(action.get("y1", 0.5))))
        x2 = max(0.02, min(0.98, float(action.get("x2", 0.5))))
        y2 = max(0.02, min(0.98, float(action.get("y2", 0.5))))
        dur = max(120, min(1500, int(round(float(action.get("duration_ms", action.get("ms", 380)))))))
        return {
            "kind": "drag_client",
            "x1": round(x1, 4),
            "y1": round(y1, 4),
            "x2": round(x2, 4),
            "y2": round(y2, 4),
            "duration_ms": dur,
        }
    if kind == "combat_round":
        return {"kind": "combat_round"}
    if kind == "teleport_waypoint":
        raw_tgt = action.get("target") if action.get("target") is not None else action.get("t")
        tgt = str(raw_tgt if raw_tgt is not None else "nearest_quest").strip()[:48] or "nearest_quest"
        out_act: dict[str, Any] = {"kind": "teleport_waypoint", "target": tgt}
        if action.get("x") is not None and action.get("y") is not None:
            out_act["x"] = round(float(action["x"]), 2)
            out_act["y"] = round(float(action["y"]), 2)
        if action.get("region"):
            out_act["region"] = str(action["region"]).strip()[:32]
        if action.get("area"):
            out_act["area"] = str(action["area"]).strip()[:32]
        if action.get("map_name"):
            out_act["map_name"] = str(action["map_name"]).strip()[:32]
        if action.get("tp_kind") or action.get("point_kind"):
            out_act["tp_kind"] = str(action.get("tp_kind") or action.get("point_kind")).strip()[:16]
        return out_act
    if kind == "teleport_statue_heal":
        out_act = {"kind": "teleport_statue_heal"}
        if action.get("region"):
            out_act["region"] = str(action["region"]).strip()[:32]
        if action.get("target") is not None:
            out_act["target"] = str(action["target"]).strip()[:48]
        return out_act
    if kind == "kb_search":
        q = str(action.get("q") or action.get("query") or "").strip()[:60]
        if not q:
            raise ValueError("kb_search requires nonempty query")
        scope = action.get("scope", "all")
        if scope not in ("all", "guide", "mechanics", "pitfalls"):
            raise ValueError("invalid kb_search scope")
        return {"kind": "kb_search", "query": q, **({"scope": scope} if "scope" in action else {})}
    if kind == "wait":
        ms = max(200, min(4000, int(round(float(action.get("ms", 1000))))))
        return {"kind": "wait", "ms": ms}
    if kind == "done":
        return {"kind": "done", "summary": str(action.get("sum", action.get("summary", "")))[:120]}
    raise ValueError(f"Unknown action kind: {kind!r}")


def query_kb_context(query: str, *, limit: int = 2, max_chars: int = 380) -> str:
    """Query the local UGA director knowledge base and return a compact walkthrough excerpt."""
    q = str(query or "").strip()
    if not q:
        return ""
    try:
        hits = director_kb.search(q, limit=limit)
    except Exception:
        return ""
    if not hits:
        return ""
    parts: list[str] = []
    for h in hits:
        title = str(h.get("summary") or h.get("title") or h.get("id") or "").strip()
        act = h.get("action")
        if isinstance(act, list):
            body = "；".join(str(x) for x in act[:4])
        elif act:
            body = str(act)
        else:
            body = str(h.get("excerpt") or "")
        body = re.sub(r"\s+", " ", body).strip()
        parts.append(f"[{h.get('id','kb')}] {title[:70]} => {body[:170]}")
    text = " | ".join(parts)
    return text[:max_chars]


class LoopKnowledge:
    """Slow-loop owner of OCR, passive guidance and expiring manual evidence."""

    def __init__(self, objective):
        self.hub = KnowledgeHub()
        self.slots = KnowledgeSlotState()
        self.watcher = QuestTrackerWatcher()
        self.quest = {"objective": objective}
        self.physical_state = None
        self.stage = None
        self.last_query_stage = None
        self.bound_pack_id = None
        self.route_candidate = None
        self.guide_match = None
        self.binding = None
        self.reason = None
        self.auto_hit_ids = []
        self.auto_ref_frame = None
        self.last_refresh = None
        self.last_manual_step = None
        self.manual_distance = None
        self.manual_stage = None
        self.unblocked_after_kb = None

    def search(self, step, decision):
        action = decision["action"]
        card = self.query(action["query"], action.get("scope", "all"), 225)
        self.slots.set_active_card(card)
        self.last_manual_step = step
        self.manual_distance = decision.get("distance_m")
        self.manual_stage = self.stage
        self.unblocked_after_kb = None
        return card

    def observe_tracker(self, image):
        snapshot = read_quest_tracker(image, timeout_s=1.0)
        event = self.watcher.update(snapshot)
        if snapshot.get('visible') and (snapshot.get('objective') or snapshot.get('title')):
            self.quest = event
            # Neither model-generated quest text nor a stale title inherited
            # from the previous tracker can authorize a new route.
            self.route_candidate = self.hub.match_executable_route(
                snapshot.get('title') or '', snapshot.get('objective') or '')
            return snapshot
        return None

    def refresh(self, history):
        stalled, _ = _is_stalled(history)
        self.reason = "连续移动无进展" if stalled else None
        changed = self.hub.should_refresh(quest_snapshot=self.quest, physical_state=self.physical_state,
                                          stuck_reason=self.reason, consecutive_stuck=4 if stalled else 0)
        if changed or self.stage != self.last_query_stage:
            self.last_query_stage = self.stage
            card = self.query(self.stage or "", "all", 75)
            self.guide_match = card.get('guide_match')
            self.slots.set_auto_brief(card["text"])
            self.slots.auto_kb_calls += 1
            self.auto_hit_ids = card["hit_ids"]
            self.auto_ref_frame = card["ref_frame"]
            self.last_refresh = self.hub.last_refresh_reason or "route_stage_changed"

    def query(self, text, scope, budget):
        return self.hub.query(quest_snapshot=self.quest, physical_state=self.physical_state,
                              query_text=text, scope=scope, stuck_reason=self.reason, token_budget=budget)

    def consume_decision(self, decision, step):
        self.slots.tick_step()
        stage = decision.get("route_stage")
        if self.last_manual_step is not None and self.unblocked_after_kb is None:
            distance = decision.get("distance_m")
            progressed = ((stage and self.manual_stage and stage != self.manual_stage) or
                          (isinstance(distance, int) and isinstance(self.manual_distance, int)
                           and distance <= self.manual_distance - 3))
            age = step - self.last_manual_step
            if age <= 5 and progressed:
                self.unblocked_after_kb = True
            elif age >= 5:
                self.unblocked_after_kb = False
        if self.stage and stage and stage != self.stage:
            self.slots.clear_active_on_stage_advance()
        self.stage = stage
        self.physical_state = decision.get("physical_state") or decision.get("programmatic_state")
        if decision.get("quest_text") and not self.watcher.last_objective:
            self.quest = {"objective": decision["quest_text"], "distance_m": decision.get("distance_m")}

    def metrics(self):
        return {"manual_kb_calls": self.slots.manual_kb_calls, "auto_kb_calls": self.slots.auto_kb_calls,
                "hit_ids": list(self.slots.active_hit_ids), "auto_hit_ids": list(self.auto_hit_ids),
                "active_kb_ttl": self.slots.active_kb_ttl, "refresh_reason": self.last_refresh,
                "auto_consult_triggered": self.last_refresh == "consecutive_stuck",
                "unblocked_after_kb": self.unblocked_after_kb, "bound_pack_id": self.bound_pack_id,
                "route_binding": self.binding, "search_stage": (self.guide_match or {}).get('stage_id')}


def _frame_delta_score(img_a, img_b) -> float:
    """Fast 64x36 normalized mean absolute pixel difference in [0, 1]."""
    if img_a is None or img_b is None:
        return 1.0
    a = img_a.convert("L").resize((64, 36)).tobytes()
    b = img_b.convert("L").resize((64, 36)).tobytes()
    return sum(abs(x - y) for x, y in zip(a, b)) / (len(a) * 255.0)


def _is_stalled(history: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return (mild_stall, severe_stall) from recent history after the latest teleport."""
    # Reset stall history after any teleport action so landing never triggers a duplicate teleport!
    last_tp_idx = -1
    for i, r in enumerate(history):
        act_kind = (r.get("action") or {}).get("kind")
        if act_kind in {"teleport_waypoint", "teleport_statue_heal"}:
            last_tp_idx = i
    post_tp = history[last_tp_idx + 1 :] if last_tp_idx >= 0 else history
    if len(post_tp) < 4:
        return False, False
    recent = post_tp[-10:]
    # Only consider world/glide locomotion steps; ignore map/menu/kb_search steps
    world_recent = [r for r in recent if r.get("state") in {"world", "glide"}]
    if len(world_recent) < 4:
        return False, False
    last3_chg = [r.get("delta") for r in world_recent[-3:] if isinstance(r.get("delta"), (int, float))]
    vis_low = len(last3_chg) >= 3 and all(c < 0.045 for c in last3_chg)
    last4_d = [r.get("distance_m") for r in world_recent[-4:] if isinstance(r.get("distance_m"), (int, float))]
    dist_flat = len(last4_d) >= 4 and (max(last4_d) - min(last4_d) <= 3)
    # Require visual stagnation OR flat distance with modest visual motion (<0.075) so moving inside "已到达任务区域" never false-triggers
    avg_chg = (sum(last3_chg) / len(last3_chg)) if last3_chg else 1.0
    mild = vis_low or (dist_flat and avg_chg < 0.075)
    last8_chg = [r.get("delta") for r in world_recent[-8:] if isinstance(r.get("delta"), (int, float))]
    last8_d = [r.get("distance_m") for r in world_recent[-8:] if isinstance(r.get("distance_m"), (int, float))]
    # Missing model-reported distances must not fake a stall: with >=4 numeric
    # readings a real span keeps locomotion alive even if a few steps omit `d`.
    severe = (
        len(last8_chg) >= 8
        and (sum(last8_chg) / len(last8_chg) < 0.065)
        and (len(last8_d) < 4 or (max(last8_d) - min(last8_d) <= 5))
    )
    return mild, severe


def apply_teleport_guard(
    action: dict[str, Any],
    *,
    step: int,
    last_tp_ok_step: int | None,
    last_tp_fail_step: int | None,
    programmatic_state: str = "on_ground",
    in_area: bool = False,
    cooldown_steps: int = 5,
    fail_cooldown_steps: int = 8,
    route_forbids_follow: bool = False,
) -> tuple[dict[str, Any], str | None]:
    """Prevent teleport death-loops and post-landing hallucinated repeat teleports.

    - Never blocks ``teleport_statue_heal`` (party revival/healing is always allowed).
    - After a failed ``teleport_waypoint``, blocks immediate retry for ``fail_cooldown_steps``
      and forces Esc (if still on map) or ``look(dx=500, dy=0)`` (if in world).
    - After a successful ``teleport_waypoint``, blocks repeating ``nearest_quest`` within
      ``cooldown_steps`` while already in the world, replacing with ``look(dx=500, dy=0)``.
    - Blocks ``nearest_quest`` while the quest world diamond was visible recently
      (``in_area``): the player is already in the quest area, so walking must continue;
      replaced with ``follow_quest``. When the diamond has been unseen for a while the
      player likely fell to another map layer — teleporting back is then allowed.
    """
    if action.get("kind") != "teleport_waypoint":
        return action, None

    target = str(action.get("target") or "nearest_quest").strip().lower()
    if programmatic_state != "map" and in_area and target in {"nearest_quest", ""}:
        if route_forbids_follow:
            return (
                {"kind": "look", "dx": -180, "dy": 0},
                "任务区内禁止回锚传送；当前路线锁禁止follow_quest，改为环顾观察",
            )
        return (
            {"kind": "follow_quest", "seconds": 6.0, "sprint": False},
            "任务菱形近期可见=已在任务区内，禁止回锚传送：已改为 follow_quest 跟随前进",
        )

    if last_tp_fail_step is not None and (step - last_tp_fail_step) <= fail_cooldown_steps:
        if programmatic_state == "map":
            return (
                {"kind": "key_tap", "key": "esc", "hold_ms": 80},
                "上次传送失败，禁止原地重试：已强制按 Esc 退出地图",
            )
        return (
            {"kind": "look", "dx": 180, "dy": 0},
            "上次传送失败冷却中，已改用小幅环顾视角观察大世界路线",
        )

    if (
        last_tp_ok_step is not None
        and (step - last_tp_ok_step) <= cooldown_steps
        and programmatic_state != "map"
        and target in {"nearest_quest", ""}
    ):
        return (
            {"kind": "look", "dx": 500, "dy": 0},
            f"第{last_tp_ok_step}步已传送落地(冷却{cooldown_steps}步内禁止重复传送)，已改为环顾观察路线",
        )

    return action, None


def _compact_history_item(item: dict[str, Any]) -> dict[str, Any]:
    act = item.get("action") or {}
    short: dict[str, Any] = {"step": item.get("step"), "s": item.get("state"), "k": act.get("kind")}
    if "dx" in act or "dy" in act:
        short["dx"] = act.get("dx", 0)
        short["dy"] = act.get("dy", 0)
    if "keys" in act:
        short["keys"] = act["keys"]
    if "mode" in act:
        short["mode"] = act["mode"]
    if "key" in act:
        short["key"] = act["key"]
    if item.get("distance_m") is not None:
        short["d"] = item["distance_m"]
    if item.get("delta") is not None:
        short["chg"] = round(float(item["delta"]), 3)
    if item.get("tp_ok") is not None:
        short["tp_ok"] = bool(item["tp_ok"])
    if item.get("tp_note"):
        short["note"] = str(item["tp_note"])[:48]
    return short


class Qwen4Brain:
    """Direct HTTP client with deterministic video-route and safety constraints."""

    system_prompt: str = SYSTEM_PROMPT

    def __init__(self, config: ProviderConfig | None = None, *, max_tokens: int | None = None,
                 use_route_controller: bool = True, start_stage: str | None = None,
                 route_path: Path | str | None = None, fallback_mode: bool = False,
                 system_prompt: str | None = None, allow_needs_review: bool = False,
                 optical_verifier=None, optical_verify: bool = False) -> None:
        self.config = config or ProviderConfig.from_settings(path=DEFAULT_CONFIG)
        cfg_max = int(self.config.max_tokens)
        self.max_tokens = min(cfg_max, int(max_tokens)) if max_tokens is not None else cfg_max
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self._ref_image_cache: dict[str, str] = {}
        self.auto_route = bool(use_route_controller and not fallback_mode and route_path is None and not start_stage)
        self.live_tracker = {}
        self.route_binding = None
        from .guide_pack_runtime import load_runtime_guide
        analysis_dir = None
        if route_path is not None:
            route_file = Path(route_path).resolve()
            if route_file.is_file():
                try:
                    analysis_dir = load_runtime_guide(route_file, allow_needs_review=allow_needs_review).analysis_dir
                except Exception:
                    analysis_dir = None
        try:
            self.guide_tracker: GuideTracker | None = (
                GuideTracker(analysis_dir=analysis_dir) if analysis_dir else
                GuideTracker() if start_stage and not fallback_mode and route_path is None else None)
        except Exception:
            self.guide_tracker = None
        if optical_verifier is None and optical_verify:
            from .device_aim_verifier import OpticalRefractionVerifier
            optical_verifier = OpticalRefractionVerifier(min_consecutive_frames=2)
        self.optical_verifier = optical_verifier
        if self.optical_verifier is not None:
            from .device_aim_verifier import DeviceAimAligner
            self.device_aim_aligner: Any = DeviceAimAligner()
        else:
            self.device_aim_aligner = None
        self._optical_reference_cache: dict[str, Any] = {}
        if use_route_controller or fallback_mode:
            self.route_controller: VideoGuideRouteController | None = VideoGuideRouteController(
                guide_tracker=self.guide_tracker,
                route_path=route_path,
                fallback_mode=fallback_mode,
                use_default_route=bool(start_stage and route_path is None),
                allow_needs_review=allow_needs_review,
            )
        else:
            self.route_controller = None
        if self.route_controller is not None and start_stage and not fallback_mode:
            self.route_controller.set_stage(start_stage)

    def bind_tracker(self, snapshot, candidate, image, hud):
        """Bind an HUD identity once. Search hit rank is never a stage hint."""
        self.live_tracker = dict(snapshot)
        if not self.auto_route:
            return None
        current = self.route_binding
        if current:
            if candidate and candidate['route_id'] == current['route_id']:
                return current
            # Keep the same controller and progress on distance changes, an
            # unreadable tracker, and intermediate objectives of this quest.
            if not candidate and (not snapshot.get('title') or snapshot['title'] == current['quest_name']):
                return current
            self.route_binding = self.guide_tracker = None
            self.route_controller = VideoGuideRouteController(use_default_route=False)
        if not candidate:
            return None
        ctrl = VideoGuideRouteController(route_path=candidate['route_path'], use_default_route=False)
        if not ctrl.data_driven:
            return None
        tracker = GuideTracker(analysis_dir=ctrl.analysis_dir)
        loc = locate_route_stage(tracker, ctrl.stages, snapshot, image, hud)
        if not loc:
            return None
        ctrl.guide_tracker = self.guide_tracker = tracker
        ctrl.set_stage(loc['stage_id'])
        ctrl.bound_pack_id = candidate['route_id']
        self.route_controller = ctrl
        self.route_binding = {**candidate, **loc, 'initial_stage': loc['stage_id']}
        return self.route_binding

    def _load_optical_reference(self, frame_path: str | None):
        if not frame_path:
            return None
        cache = getattr(self, "_optical_reference_cache", None)
        if cache is None:
            cache = {}
            self._optical_reference_cache = cache
        if frame_path not in cache:
            from PIL import Image
            with Image.open(frame_path) as im:
                cache[frame_path] = im.convert("RGB").copy()
        return cache[frame_path]

    def _encode_ref_frame_b64(self, frame_path: str) -> str | None:
        cache = getattr(self, "_ref_image_cache", None)
        if cache is None:
            cache = {}
            self._ref_image_cache = cache
        if frame_path in cache:
            return cache[frame_path]
        try:
            from PIL import Image
            with Image.open(frame_path) as im:
                b64 = encode_jpeg_b64(im, (480, 270), quality=80)
            cache[frame_path] = b64
            return b64
        except Exception:
            return None

    def decide(
        self,
        image,
        *,
        objective: str,
        history: list[dict[str, Any]] | None = None,
        kb_context: str = "",
        kb_ref_frame: str | None = None,
        extra_crop=None,
        extra_crop_label: str = "",
        hud=None,
        rgb=None,
    ) -> tuple[dict[str, Any], float]:
        rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
        hud = hud if hud is not None else inspect_hud(image)
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_jpeg_b64(image, (768, 432), quality=82)}"},
            }
        ]
        try:
            hud_img = task_detail(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_jpeg_b64(hud_img, (384, 80), quality=85)}"},
            })
        except (ValueError, OSError):
            pass

        pstate: dict[str, Any] = {"state": "unknown", "label_zh": "未知", "guidance": ""}
        try:
            pstate = detect_player_state(image, hud=hud, rgb=rgb)
        except Exception:
            pass
        telemetry_block = f"\n【程序角色状态遥测】{pstate['guidance']}" if pstate.get("guidance") else ""
        telemetry_block += f"\n【交互提示遥测】f_prompt_visible={hud.get('f_prompt_visible', 'unknown')} f_prompt_text={hud.get('f_prompt_text') or '无'}"
        ground_safety = assess_path_safety(image, rgb=rgb) if pstate.get("state") in {"on_ground", "climbing"} else None

        # Integrate real-time programmatic minimap + layer + quest-progress guide localization
        guide_card = ""
        guide_loc: dict[str, Any] | None = None
        latest_quest = next((r.get("quest_text") for r in reversed(history or []) if r.get("quest_text")), None)
        if not latest_quest and objective:
            latest_quest = objective.splitlines()[0][:40]
        latest_dist = next((r.get("distance_m") for r in reversed(history or []) if r.get("distance_m") is not None), None)
        live_tracker = getattr(self, 'live_tracker', {})
        if live_tracker:
            latest_quest = live_tracker.get('objective') or live_tracker.get('title') or ''
            latest_dist = live_tracker.get('distance_m')
        if self.guide_tracker is not None and pstate.get("state") in {"on_ground", "climbing", "gliding"}:
            try:
                last_act = (history[-1].get("action") or {}) if history else {}
                last_keys = {str(k).lower() for k in (last_act.get("keys") or ["w"])}
                loc_kwargs: dict[str, Any] = {
                    "quest_text": latest_quest,
                    "distance_m": latest_dist,
                    "hud": hud,
                    "rgb": rgb,
                    # Minimap arrow only aligns with camera-forward after a pure W walk;
                    # spawn/idle, turn/look, or lateral/diagonal walks (a/d/s) rotate the body away from camera yaw.
                    "heading_fresh": last_act.get("kind") == "walk" and last_keys == {"w"},
                }
                if self.route_controller is not None:
                    win = self.route_controller.active_step_window()
                    if win:
                        loc_kwargs["allowed_step_ids"] = win
                try:
                    localization = self.guide_tracker.localize(image, **loc_kwargs)
                except TypeError:
                    loc_kwargs.pop("allowed_step_ids", None)
                    loc_kwargs.pop("heading_fresh", None)
                    localization = self.guide_tracker.localize(image, **loc_kwargs)
                if localization.get("ok"):
                    guide_loc = {
                        "step_id": localization["step_id"],
                        "confidence": localization["confidence"],
                        "layer": localization["layer_label"],
                        "mean_v": localization["mean_v"],
                        "ref_mean_v": localization.get("ref_mean_v", localization["mean_v"]),
                        "heading_deg": localization.get("heading_deg"),
                        "target_heading_deg": localization.get("target_heading_deg"),
                        "off_track": bool(localization.get("off_track", False)),
                        "deviation_score": localization.get("deviation_score"),
                        "matched_frame_abs": localization.get("matched_frame_abs"),
                        "lookahead_frame_abs": localization.get("lookahead_frame_abs"),
                        "in_quest_ring": localization["in_quest_ring"],
                        "objective": localization["objective"],
                    }
                    guide_card = f"\n【程序小地图实时定位】{localization['guide_card']}"
            except Exception:
                pass
        route_directive = ""
        verification_result = None
        ref_frame_path: str | None = None
        ref_frame_label = ""
        live_minimap_gray = (
            getattr(self.guide_tracker, "last_live_gray72", None)
            if (self.guide_tracker is not None and guide_loc is not None)
            else None
        )
        if live_minimap_gray is None and hud.get("minimap_present") and pstate.get("state") == "on_ground":
            try:
                from .guide_tracker import extract_minimap_features
                mm_feat = extract_minimap_features(image, source="live", rgb=rgb)
                if mm_feat.get("valid"):
                    live_minimap_gray = mm_feat.get("gray72")
            except Exception:
                pass
        aim_scene: dict[str, Any] | None = None
        if self.route_controller is not None:
            # Pass only the immediately previous step's actual distance_m (None inside quest ring),
            # never a stale historical value that would falsely look like zero distance progress.
            current_dist = history[-1].get("distance_m") if history else None
            if live_tracker:
                current_dist = latest_dist
            ref_frame_path, ref_frame_label = self.route_controller.get_reference_frame(guide_loc=guide_loc)
            if pstate.get("state") == "device_aim" and ref_frame_path:
                try:
                    aim_scene = assess_device_aim_scene(image, ref_frame_path, rgb=rgb)
                except Exception:
                    aim_scene = None
            optical_verifier = getattr(self, "optical_verifier", None)
            aim_alignment = None
            if optical_verifier is not None and pstate.get("state") == "device_aim":
                stage = self.route_controller.stage
                before_path = stage.reference_frame_path
                target_path = stage.target_ref_path
                if before_path is None:
                    before_path = getattr(optical_verifier, "before_path", None)
                if target_path is None:
                    target_path = getattr(optical_verifier, "target_path", None)
                try:
                    before_image = self._load_optical_reference(before_path)
                    target_image = self._load_optical_reference(target_path)
                    verification_result = optical_verifier.verify(
                        image, mode_state=pstate.get("state"), hud=hud, before=before_image,
                        target=target_image,
                        scene_matched=(aim_scene or {}).get("scene_matched"),
                        scene_confidence=(aim_scene or {}).get("struct_sim"),
                        timestamp_ms=time.monotonic_ns() // 1_000_000,
                    )
                    if target_image is not None and getattr(self, "device_aim_aligner", None) is not None:
                        aim_alignment = self.device_aim_aligner.suggest(target_image, image)
                except Exception:
                    from .guide_pack_runtime import VerificationResult, VerificationState
                    verification_result = VerificationResult(VerificationState.UNKNOWN,
                        ("optical_verifier_runtime_error",), {}, 0,
                        (aim_scene or {}).get("scene_matched"), pstate.get("state") == "device_aim", False)
            self.route_controller.update_state(
                decision={}, pstate=pstate, guide_loc=guide_loc,
                quest_text=latest_quest, distance_m=current_dist, hud=hud,
                minimap_gray=live_minimap_gray, aim_scene=aim_scene,
                verification_result=verification_result,
                aim_alignment=aim_alignment,
            )
            route_directive = self.route_controller.build_stage_directive(
                guide_loc=guide_loc, ground_safety=ground_safety, aim_scene=aim_scene, hud=hud
            )
            telemetry_block += f"\n【视频攻略路线锁】\n{route_directive}"
            ref_frame_path, ref_frame_label = self.route_controller.get_reference_frame(guide_loc=guide_loc)
        telemetry_block += guide_card

        # Attach Fig 3: explicit crop if supplied, else current step's video reference frame.
        fig3_label = ""
        if extra_crop is not None:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_jpeg_b64(extra_crop, (480, 360), quality=88)}"},
            })
            fig3_label = extra_crop_label
        elif ref_frame_path or kb_ref_frame:
            # Never replace the route/optical verifier's calibrated reference.
            if not ref_frame_path:
                ref_frame_label = "知识库地标参考，不能据此推断当前镜头方位"
            ref_b64 = self._encode_ref_frame_b64(ref_frame_path or kb_ref_frame)
            if ref_b64:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
                })
                fig3_label = f"{ref_frame_label}（请对照图3找门洞/路径/目标晶石或确认折射光束）"

        hist_text = ""
        anti_repeat = ""
        if history:
            recent = [_compact_history_item(r) for r in history[-5:]]
            hist_text = "\n近期:" + json.dumps(recent, ensure_ascii=False, separators=(",", ":"))
            last_act = recent[-1]
            # Stop Esc spam loops immediately
            if len(recent) >= 2 and all(r.get("k") == "key_tap" and r.get("key") == "esc" for r in recent[-2:]):
                anti_repeat = (
                    "\n【禁止连按Esc】已连续按Esc！禁止再按Esc！"
                    "若地图开着且你想传送，直接调用 {\"k\":\"teleport_waypoint\",\"target\":\"nearest_quest\"}；"
                    "若已在大世界，请环顾四周(look)或按攻略移动！"
                )
            elif (len(recent) >= 3 and all(r.get("k") == "key_tap" for r in recent[-3:])
                  and len({r.get("key") for r in recent[-3:]}) == 1):
                same_key = recent[-1].get("key")
                anti_repeat = (
                    f"\n【禁止重复按{same_key}】已连续3次按{same_key}画面无变化！禁止再按{same_key}。"
                    "若右下角只有 Space(返回)键帽且无HP条，说明正在机关瞄准视角：用 look 微调光束，"
                    "或长按 key_tap(key=\"space\",ms=1000) 退出；在地图界面则直接调 teleport_waypoint；大世界则先 look 环顾再行动。"
                )
            elif (len(recent) >= 5
                  and sum(1 for r in recent[-5:] if r.get("k") == "key_tap" and r.get("key") == "space") >= 2
                  and sum(1 for r in recent[-5:] if r.get("k") == "key_tap" and r.get("key") == "f") >= 2):
                anti_repeat = (
                    "\n【停止反复进出机关视角】近5步内已在 F 进入 / Space 退出之间来回切换≥2次！"
                    "禁止本步再按 F 或 Space。若当前在瞄准视角(无HP条)：目标是把白色光束抬向画面左上方高塔的尖拱窗、"
                    "命中窗内的蓝白星形晶石；用 look(dx=±100..200, dy=±40..100) 小幅连续微调并观察光束末端，"
                    "命中出现光束折射/反馈后再 Space 长按退出；完全无法定位时才允许退出并 look 环顾。"
                )
            elif (
                pstate.get("state") != "device_aim"
                and len(recent) >= 3
                and all(r.get("k") in {"look", "turn", "align_quest"} for r in recent[-3:])
            ):
                anti_repeat = (
                    "\n【禁止继续转圈】连续3步只转向/对齐未移动，不要继续原地旋转！"
                    "请远离暗色岩壁，寻找开阔步道、石桥或石阶；朝向已看清的开阔且安全地面后，用 walk(mode=short) 向前移动。"
                    "ground_safety 为 danger 或前方不可通行时严禁盲走；必要时小幅调整视角确认安全路线，始终遵守路线锁与地面安全限制。"
                )
            # Allow up to 5 consecutive look steps so the model can complete a full 360° scan when the target is behind it!
            elif len(recent) >= 5 and all(r.get("k") == "look" and r.get("s") != "device" for r in recent[-5:]):
                anti_repeat = "\n【提示】已完成一圈环顾(连续5次look)，请根据视野中最佳路线开始移动，或调用 kb_search / teleport_waypoint 工具！"
            elif last_act.get("k") == "key_tap" and last_act.get("key") == "x":
                anti_repeat = (
                    "\n【脱攀后先环顾】你刚按X松手脱攀，目标很可能在角色身后！"
                    "本步禁止直接朝墙 walk/jump_glide/glide_steer，必须先用 look(dx=550,dy=0) 转视角环顾四周看清目标与路线！"
                )
            else:
                mild_stall, severe_stall = _is_stalled(history)
                if severe_stall:
                    anti_repeat = (
                        "\n【严重卡死自救】已连续8步以上停滞在同一位置附近！"
                        "严禁再输出 glide_steer 或朝墙 jump_glide！"
                        "若任务距离>400m 才可调用 {\"k\":\"teleport_waypoint\",\"target\":\"nearest_quest\"} 回锚重置；"
                        "若已到达任务区域(距离≤400m或无米数——地下遗迹内的几百米是到机关台座的距离)禁止传送，先 key_tap(key=\"x\") 脱攀（若在攀爬），"
                        "再 turn(deg=±45..90) 沿边缘/桥面找路，或 align_quest+follow_quest 继续前进！"
                    )
                elif mild_stall:
                    anti_repeat = (
                        "\n【脱困与环顾】连续多步距离或画面几乎未变（可能面对墙壁或目标在身后）！"
                        "若右下角有 X+Space 攀爬图标，先 key_tap(key=\"x\",ms=80) 松手；否则先用 look(dx=500,dy=0) 转视角环顾一圈找到清晰路线后再走！"
                    )
        recent = (history or [])[-4:]
        if (_is_stalled(recent)[0] or pstate.get("state") == "unknown" or
                (recent and recent[-1].get("interaction_blocked"))):
            anti_repeat += "\n遇阻或状态不明时优先用只读 kb_search 查当前目标、机关或卡点，不要重复输入。"
        kb_block = f"\n【知识库参考】{kb_context}" if kb_context else ""
        crop_hint = f"\n图3:{fig3_label}" if fig3_label else ""
        prompt_objective = objective.splitlines()[0][:120] if self.route_controller is not None and objective else objective
        if self.route_controller is not None:
            anti_repeat += "\n上述脱困建议不得覆盖视频攻略路线锁或地面安全限制；不安全时不得强制前进。"
        content.append({
            "type": "text",
            "text": f"目标:{prompt_objective}{kb_block}{telemetry_block}{crop_hint}{hist_text}{anti_repeat}\n输出极简JSON。",
        })

        sys_prompt = getattr(self, "system_prompt", None) or SYSTEM_PROMPT
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.config.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.config.enable_thinking}

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        t0 = time.monotonic()
        last_exc: Exception | None = None
        for attempt in range(3):
            if attempt > 0:
                payload["messages"] = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": content + [{"type": "text", "text": "【纠错】上一次未输出合法JSON。请严格只输出单行JSON对象，以{开头以}结尾，禁止任何解释文字！"}]},
                ]
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            text = msg.get("content") or ""
            reasoning = (msg.get("reasoning_content") or "").strip()
            try:
                decision = extract_json_object(text)
                if reasoning:
                    decision["reasoning_summary"] = reasoning[:140]
                decision["action"] = validate_action(decision["action"])
                if decision['action']['kind'] == 'done':
                    decision['completion_proposed'] = True
                if self.route_controller is not None:
                    self.route_controller.update_state(
                        decision=decision, pstate=pstate, guide_loc=guide_loc,
                        quest_text=latest_quest if live_tracker else decision.get("quest_text") or latest_quest,
                        distance_m=latest_dist if live_tracker else decision.get("distance_m"),
                        hud=hud, aim_scene=aim_scene,
                    )
                    effective_safety = ground_safety
                    if decision.get("safe") is False and decision["action"]["kind"] == "walk" and decision["action"].get("mode") != "tap":
                        effective_safety = {"risk_level": "danger", "walkable": False, "hazard": "model_unsafe"}
                    constrained_action, override_reason = self.route_controller.enforce_decision(
                        decision["action"], pstate=pstate, ground_safety=effective_safety,
                        guide_loc=guide_loc, hud=hud, decision_meta=decision, aim_scene=aim_scene,
                    )
                    if override_reason:
                        decision["action"] = validate_action(constrained_action)
                        decision["route_override"] = override_reason
                    decision["route_stage"] = self.route_controller.stage.stage_id
                    decision["ground_safety"] = ground_safety
                    if aim_scene is not None:
                        decision["aim_scene"] = aim_scene
                    if verification_result is not None:
                        decision["optical_verification"] = {
                            "state": verification_result.state.value,
                            "reasons": list(verification_result.reasons),
                            "consecutive_frames": verification_result.consecutive_frames,
                            "scene_matched": verification_result.scene_matched,
                            "mode_valid": verification_result.mode_valid,
                            "optical_verified": verification_result.optical_verified,
                            "evidence": verification_result.evidence,
                        }
                    if ref_frame_path:
                        decision["ref_frame"] = ref_frame_path
                decision["physical_state"] = get_physical_state(pstate)
                decision["kb_ref_frame_injected"] = bool(fig3_label and not ref_frame_path and extra_crop is None and kb_ref_frame)
                decision["programmatic_state"] = pstate.get("state", "unknown")
                decision["programmatic_label"] = pstate.get("label_zh", "未知")
                if guide_loc is not None:
                    decision["guide_loc"] = guide_loc
                latency_ms = round((time.monotonic() - t0) * 1000, 1)
                return decision, latency_ms
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc


# Preserve the existing public client name for callers.
Qwen4Client = Qwen4Brain


class AsyncPipeline:
    """Single-worker async inference pipeline overlapping model calls with action execution."""

    def __init__(self, decide_fn: Callable[..., tuple[dict[str, Any], float]]) -> None:
        self._decide_fn = decide_fn
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uga-qwen4")
        self._lock = threading.Lock()
        self._pending: tuple[Future, float, Any, Any] | None = None
        self.consumed_hud = None

    def submit(self, image, *, objective: str, history: list[dict[str, Any]], kb_context: str = "", hud=None, kb_ref_frame: str | None = None) -> None:
        hist_snapshot = list(history)
        started = time.monotonic()
        before_hud = hud if hud is not None else inspect_hud(image)
        fut = self._pool.submit(
            self._decide_fn, image, objective=objective, history=hist_snapshot, kb_context=kb_context, hud=before_hud,
            **({"kb_ref_frame": kb_ref_frame} if kb_ref_frame else {})
        )
        with self._lock:
            self._pending = (fut, started, image, before_hud)

    def has_pending(self) -> bool:
        with self._lock:
            return self._pending is not None

    def consume(self) -> tuple[dict[str, Any], float, float, Any] | None:
        """Return (decision, latency_ms, submitted_at, frame_image) if a prefetched job exists."""
        with self._lock:
            item = self._pending
            self._pending = None
        if item is None:
            return None
        fut, started, image, hud = item
        decision, latency_ms = fut.result()
        self.consumed_hud = hud
        return decision, latency_ms, started, image

    def invalidate_pending(self) -> None:
        with self._lock:
            item, self._pending = self._pending, None
        if item is not None:
            item[0].cancel()

    def close(self) -> None:
        self.invalidate_pending()
        self._pool.shutdown(wait=False, cancel_futures=True)


class GameActuator:
    """Foreground-guarded, F8-cancellable, guaranteed-release Windows game actuator."""

    def __init__(self, target: WindowRef, desktop: WindowsDesktop | None = None, *, ledge_guard: bool = True,
                 input_coordinator: InputCoordinator | None = None, reflex_guard: AirborneReflexGuard | None = None,
                 state_classifier: Callable | None = None) -> None:
        self.target = target
        self.desktop = desktop or WindowsDesktop()
        self.ledge_guard = bool(ledge_guard)
        self._post_ledge_short_steps: int = 0
        self._held_keys: set[str] = set()
        self._held_buttons: set[str] = set()
        # Construction must be safe before --focus-once activates the game window.
        # begin() remains deferred to execute(), where the foreground guard is strict.
        self.input_coordinator = input_coordinator or InputCoordinator(guard=self.guard)
        self._lease = None
        self._active_action_lease = None
        self._action_timer = ActionTimer()
        if reflex_guard is None:
            from .player_state import PlayerStateContext
            reflex_context = PlayerStateContext()
            self._player_state_context = reflex_context
            reflex_guard = AirborneReflexGuard(
                lambda: capture_window(self.target),
                lambda frame: detect_player_state(frame, context=reflex_context, fast_mode=True),
                self.input_coordinator,
            )
        self.reflex_guard = reflex_guard
        self.state_classifier = state_classifier

    def telemetry_snapshot(self):
        coord = self.input_coordinator
        with coord.lock:
            counts = getattr(self.reflex_guard, "physical_state_counts", None)
            return {"fast_physical_state_counts": dict(counts) if counts is not None else None,
                    **coord.cleanup_snapshot()}

    def get_scene_epoch(self) -> int:
        return int(getattr(getattr(self, "reflex_guard", None), "scene_epoch", 0))

    def consume_scene_event(self):
        reflex = getattr(self, "reflex_guard", None)
        return reflex.consume_scene_event() if reflex is not None and hasattr(reflex, "consume_scene_event") else None

    def _current_action_state(self):
        classifier = getattr(self, "state_classifier", None)
        reflex = getattr(self, "reflex_guard", None)
        if classifier is not None:
            return classifier(capture_window(self.target))
        if reflex is not None and hasattr(reflex, "sample"):
            return reflex.sample()
        return None

    def guard(self) -> None:
        reason = "cancelled_f8" if async_key_held(VK_F8) else (
            "target_not_foreground" if not self.desktop.is_active(self.target) else None)
        if reason:
            coord = getattr(self, "input_coordinator", None)
            if coord is not None:
                coord.stop(reason)
            raise RuntimeError(reason)

    def ensure_foreground(self) -> bool:
        if self.desktop.is_active(self.target):
            return True
        ok = self.desktop.activate(self.target)
        time.sleep(0.25)
        return ok and self.desktop.is_active(self.target)

    def _sleep_guarded(
        self,
        seconds: float,
        *,
        on_midpoint: Callable[[], None] | None = None,
        midpoint_ratio: float = 0.55,
    ) -> None:
        total = max(0.0, seconds)
        start = time.monotonic()
        end = start + total
        mid = start + total * midpoint_ratio
        fired = False
        reflex_at = start
        while True:
            self.guard()
            coord = getattr(self, "input_coordinator", None)
            lease = getattr(self, "_active_action_lease", None) or getattr(self, "_lease", None)
            if coord is not None and lease is not None:
                try:
                    coord.check(lease)
                except InputInterrupted:
                    self._last_reflex_event = {"reflex_event": coord.reason or "input_preempted",
                                               "forced_launch": bool(coord.reason and "forced_launch" in coord.reason),
                                               "latest_frame": getattr(getattr(self, "reflex_guard", None), "latest_frame", None)}
                    raise
            now = time.monotonic()
            reflex = getattr(self, "reflex_guard", None)
            if reflex is not None and now - reflex_at >= 1 / 15:
                reflex_at = now
                event = reflex.tick()
                if event:
                    self._last_reflex_event = event
                    raise InputInterrupted(event["reflex_event"] )
            if on_midpoint is not None and not fired and now >= mid:
                fired = True
                on_midpoint()
            rem = end - now
            if rem <= 0:
                return
            self._action_timer.wait(min(0.015, rem), clock=time.monotonic, sleep=time.sleep)

    def _key_down(self, key: str) -> None:
        self.guard()
        coord = getattr(self, "input_coordinator", None)
        if coord is not None:
            lease = getattr(self, "_active_action_lease", None) or getattr(self, "_lease", None)
            if lease is None:
                raise InputInterrupted("slow_action_has_no_lease")
            coord.press(key, lease)
        elif not win_in.set_key(key, True):
            raise RuntimeError(f"keydown_failed:{key}")
        self._held_keys.add(key)

    def _key_up(self, key: str) -> None:
        if key in self._held_keys:
            coord = getattr(self, "input_coordinator", None)
            if coord is not None:
                coord.release(key, getattr(self, "_lease", None))
            else:
                win_in.set_key(key, False)
            self._held_keys.discard(key)

    def _mouse_down(self, btn: str) -> None:
        self.guard()
        coord = getattr(self, "input_coordinator", None)
        if coord is not None:
            lease = getattr(self, "_active_action_lease", None) or getattr(self, "_lease", None)
            if lease is None:
                raise InputInterrupted("slow_action_has_no_lease")
            coord.press(btn, lease, mouse=True)
        elif not win_in.set_mouse_button(btn, True):
            raise RuntimeError(f"mousedown_failed:{btn}")
        self._held_buttons.add(btn)

    def _mouse_move(self, dx: int, dy: int) -> None:
        coord = getattr(self, "input_coordinator", None)
        lease = getattr(self, "_active_action_lease", None) or getattr(self, "_lease", None)
        if coord is not None and lease is not None:
            coord.perform(lease, win_in.move_mouse, dx, dy)
        else:
            self.guard()
            win_in.move_mouse(dx, dy)

    def _place_cursor(self, *args):
        coord = getattr(self, "input_coordinator", None)
        lease = getattr(self, "_active_action_lease", None) or getattr(self, "_lease", None)
        call = self.desktop.place_cursor_at_client
        if coord is not None and lease is not None:
            return coord.perform(lease, call, *args)
        self.guard()
        return call(*args)

    def _mouse_up(self, btn: str) -> None:
        if btn in self._held_buttons:
            coord = getattr(self, "input_coordinator", None)
            if coord is not None:
                coord.release(btn, getattr(self, "_lease", None), mouse=True)
            else:
                win_in.set_mouse_button(btn, False)
            self._held_buttons.discard(btn)

    def release_all(self) -> None:
        coord = getattr(self, "input_coordinator", None)
        lease = getattr(self, "_active_action_lease", None) or getattr(self, "_lease", None)
        if coord is not None and lease is not None:
            coord.release_all(lease)
            self._held_keys.clear()
            self._held_buttons.clear()
            self._lease = None
            return
        for k in list(self._held_keys):
            try:
                win_in.set_key(k, False)
            except Exception:
                pass
            self._held_keys.discard(k)
        for b in list(self._held_buttons):
            try:
                win_in.set_mouse_button(b, False)
            except Exception:
                pass
            self._held_buttons.discard(b)

    def close(self) -> None:
        reflex = getattr(self, "reflex_guard", None)
        if reflex is not None and hasattr(reflex, "close"):
            reflex.close()
        elif reflex is not None and hasattr(reflex, "stop_background_monitor"):
            reflex.stop_background_monitor()
        coord = getattr(self, "input_coordinator", None)
        if coord is not None:
            coord.stop("actuator_closed")
        else:
            self.release_all()
        timer = getattr(self, "_action_timer", None)
        if timer is not None:
            timer.close()

    def look(self, dx: int, dy: int, duration_ms: int = 120) -> dict[str, Any]:
        return self._look_counts(int(round(dx * LOOK_MULT)), int(round(dy * LOOK_MULT)), duration_ms)

    def turn(self, deg: float, duration_ms: int = 180) -> dict[str, Any]:
        # Negative deg turns left, positive turns right (same sign as raw mouse dx).
        return self._look_counts(int(round(deg / DEG_PER_COUNT)), 0, duration_ms)

    def align_quest(self) -> dict[str, Any]:
        """Turn toward the in-world tracked-quest diamond (template-matched, no layers tag)."""
        from .teleport_tool import detect_quest_badges, is_map_open

        frame = capture_window(self.target)
        if is_map_open(frame).get("open"):
            return {"ok": False, "reason": "map_open"}
        try:
            hits = detect_quest_badges(frame, screen="world")
        except Exception:
            hits = []
        plain = [h for h in hits if h.get("variant") == "plain"] or hits
        if not plain:
            return {"ok": False, "reason": "no_quest_marker"}
        # The off-screen quest edge indicator sits at the screen border; the tracked
        # destination is the diamond nearest to the view center.
        best = min(plain, key=lambda h: (abs(float(h["x"]) - 0.5), -float(h.get("score") or 0)))
        ndc = 2.0 * float(best["x"]) - 1.0
        deg = math.degrees(math.atan(ndc * math.tan(math.radians(36.5))))
        if abs(deg) <= 8.0:
            return {"ok": True, "aligned": True, "marker_xy": [best["x"], best["y"]],
                    "turn_deg": 0.0, "score": best.get("score")}
        deg = max(-100.0, min(100.0, deg))
        res = self.turn(deg)
        res.update({"aligned": False, "marker_xy": [best["x"], best["y"]],
                    "turn_deg": round(deg, 1), "score": best.get("score")})
        return res

    def follow_quest(self, seconds: float = 8.0, sprint: bool = False) -> dict[str, Any]:
        """Closed-loop servo: keep the centered quest diamond in view and walk toward it."""
        from .teleport_tool import detect_quest_badges, walkable_ahead
        from .player_state import detect_player_state

        deadline = time.monotonic() + max(3.0, min(20.0, seconds))
        walks = turns = 0
        lost_sweeps = 0
        last_marker = None
        while time.monotonic() < deadline:
            self.guard()
            frame = capture_window(self.target)
            st = detect_player_state(frame)
            if st.get("state") == "map":
                return {"ok": False, "reason": "map_open", "walks": walks, "turns": turns}
            if st.get("state") == "climbing":
                self._key_down("x")
                self._sleep_guarded(0.08)
                self._key_up("x")
                return {"ok": False, "reason": "climbing", "walks": walks,
                        "turns": turns, "last_marker": last_marker}
            try:
                hits = detect_quest_badges(frame, screen="world")
            except Exception:
                hits = []
            if not hits:
                if lost_sweeps < 3:
                    # Marker left the FOV while walking along a bend; sweep a bit.
                    self.turn(25.0, duration_ms=140)
                    lost_sweeps += 1
                    turns += 1
                    time.sleep(0.12)
                    continue
                return {"ok": False, "reason": "marker_lost", "walks": walks,
                        "turns": turns, "last_marker": last_marker}
            lost_sweeps = 0
            best = min(hits, key=lambda h: (abs(float(h["x"]) - 0.5), -float(h.get("score") or 0)))
            last_marker = [best["x"], best["y"]]
            ndc = 2.0 * float(best["x"]) - 1.0
            deg = math.degrees(math.atan(ndc * math.tan(math.radians(36.5))))
            if abs(deg) > 8.0:
                self.turn(max(-20.0, min(20.0, deg)), duration_ms=130)
                turns += 1
                time.sleep(0.1)
                continue
            # Never step blindly toward a cliff: the marker may be across a chasm.
            if self.ledge_guard:
                ground = walkable_ahead(frame)
                if not ground["walkable"]:
                    return {"ok": False, "reason": "ledge_ahead", "walks": walks,
                            "turns": turns, "last_marker": last_marker,
                            "ground": ground}
            ms = WALK_STEP_MODES["short"]
            self._key_down("w")
            if sprint:
                self._key_down("shift")
            try:
                self._sleep_guarded(ms / 1000.0)
            finally:
                self._key_up("w")
                if sprint:
                    self._key_up("shift")
            walks += 1
        return {"ok": True, "walks": walks, "turns": turns, "last_marker": last_marker}

    def _look_counts(self, dx: int, dy: int, duration_ms: int = 120) -> dict[str, Any]:
        # Relative mouse injection stops producing movement once the OS cursor hits the
        # screen edge, which silently truncated large turns to ~120 degrees. Split the
        # drag into segments that recenter the cursor inside the client rect first.
        segment_limit = 240
        segments = max(1, math.ceil(max(abs(dx), abs(dy)) / segment_limit))
        step_x, step_y = dx / segments, dy / segments
        segment_ms = max(30, duration_ms // segments)
        sent_x = sent_y = 0
        with physical_pixels():
            for seg in range(segments):
                self.guard()
                if segments > 1:
                    self._place_cursor(self.target, 0.5, 0.5)
                slices = max(4, min(30, segment_ms // 10))
                dt = (segment_ms / 1000.0) / slices
                sx = sy = 0
                for i in range(1, slices + 1):
                    self.guard()
                    nx = round(step_x * i / slices)
                    ny = round(step_y * i / slices)
                    ddx, ddy = nx - sx, ny - sy
                    if ddx or ddy:
                        self._mouse_move(ddx, ddy)
                        sx, sy = nx, ny
                    self._sleep_guarded(dt)
                sent_x += sx
                sent_y += sy
        return {"ok": True, "dx": sent_x, "dy": sent_y}

    def execute(
        self,
        action: dict[str, Any],
        *,
        out_dir: Path | None = None,
        step_prefix: str = "",
        on_overlap_trigger: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        action = validate_action(action)
        kind = action["kind"]
        try:
            reflex = getattr(self, "reflex_guard", None)
            if reflex is not None and hasattr(reflex, "stop_background_monitor"):
                reflex.stop_background_monitor()
            coord = getattr(self, "input_coordinator", None)
            if coord is not None:
                self._active_action_lease = coord.begin("slow")
                self._lease = self._active_action_lease
            if kind == "look":
                return self.look(action["dx"], action["dy"])
            if kind == "turn":
                return self.turn(action["deg"])
            if kind == "align_quest":
                return self.align_quest()
            if kind == "follow_quest":
                return {"ok": False, "reason": "follow_quest_disabled"}
            if kind == "walk":
                dur_ms = action["duration_ms"]
                post_ledge = getattr(self, "_post_ledge_short_steps", 0)
                if post_ledge > 0 and action["mode"] == "long":
                    action = {**action, "mode": "short", "duration_ms": WALK_STEP_MODES["short"]}
                    dur_ms = WALK_STEP_MODES["short"]
                if getattr(self, "ledge_guard", True):
                    from .teleport_tool import assess_path_safety
                    ground = assess_path_safety(capture_window(self.target))
                    risk = ground.get("risk_level")
                    if risk == "danger" and action["mode"] != "tap":
                        self._post_ledge_short_steps = 2
                        return {"ok": False, "reason": "ledge_ahead", "ground": ground}
                    if risk == "caution" and action["mode"] == "long":
                        action = {**action, "mode": "short", "duration_ms": WALK_STEP_MODES["short"]}
                        dur_ms = WALK_STEP_MODES["short"]
                if post_ledge > 0:
                    self._post_ledge_short_steps = post_ledge - 1
                for k in action["keys"]:
                    self._key_down(k)
                if action.get("sprint"):
                    self._key_down("shift")
                trig = on_overlap_trigger if dur_ms >= 250 else None
                self._sleep_guarded(dur_ms / 1000.0, on_midpoint=trig)
                return {"ok": True, "action": action}
            if kind == "jump_glide":
                frames = []
                def snap_tag(tag: str) -> None:
                    if out_dir is None:
                        return
                    try:
                        im = capture_window(self.target)
                        name = f"{step_prefix}{tag}.jpg"
                        im.save(out_dir / name, quality=86)
                        frames.append(name)
                    except Exception:
                        pass
                from .player_state import PlayerStateContext
                context = getattr(self, "_player_state_context", None) or PlayerStateContext()
                reflex = getattr(self, "reflex_guard", None)
                if reflex is not None and hasattr(reflex, "mark_active"):
                    reflex.mark_active("jump_glide")
                context.mark_active("jump_glide")
                def observe():
                    frame = capture_window(self.target)
                    return frame, detect_player_state(frame, context=context, fast_mode=True)
                self._key_down("w")
                self._sleep_guarded(.03)
                self._key_down("space")
                self._sleep_guarded(.065)
                self._key_up("space")
                deadline = time.monotonic() + .6
                airborne = False
                latest = None
                while time.monotonic() < deadline:
                    self._sleep_guarded(1 / 15)
                    latest, st = observe()
                    if get_physical_state(st) in {"airborne_rising", "falling", "gliding_voluntary", "gliding_forced"}:
                        airborne = True
                        break
                if not airborne:
                    self._key_up("w")
                    return {"ok": False, "reason": "ascent_unconfirmed", "action": action}
                snap_tag("ascent")
                _, st = observe()
                if get_physical_state(st) == "climbing":
                    self._key_up("w")
                    return {"ok": False, "reason": "climbing_not_gliding", "action": action}
                if not is_gliding_state(st):
                    self._key_down("space")
                    self._sleep_guarded(.055)
                    self._key_up("space")
                wings = 0
                retried = False
                for _ in range(4):
                    self._sleep_guarded(1 / 15)
                    latest, st = observe()
                    wings = wings + 1 if is_gliding_state(st) else 0
                    if wings >= 2:
                        break
                    if get_physical_state(st) == "climbing":
                        self._key_up("w")
                        return {"ok": False, "reason": "climbing_not_gliding", "action": action}
                    if get_physical_state(st) == "falling" and wings == 0 and not retried:
                        _, fresh = observe()
                        if not is_gliding_state(fresh):
                            retried = True
                            self._key_down("space"); self._sleep_guarded(.055); self._key_up("space")
                if wings < 2:
                    self._key_up("w")
                    return {"ok": False, "reason": "glider_unconfirmed", "action": action}
                snap_tag("wings")
                if action["dx"]:
                    self.look(action["dx"], 0, duration_ms=160)
                end_t = time.monotonic() + action["glide_ms"] / 1000
                ground_frames = 0
                idx = 0
                while time.monotonic() < end_t:
                    self._sleep_guarded(min(1 / 15, end_t - time.monotonic()))
                    latest, st = observe()
                    ground_frames = ground_frames + 1 if get_physical_state(st) == "on_ground" and not is_gliding_state(st) else 0
                    if ground_frames >= 2:
                        self._key_up("w")
                        return {"ok": True, "reason": "landed_early", "action": action, "flight_frames": frames}
                    if on_overlap_trigger is not None and idx == max(1, int(action["glide_ms"] / 1800)):
                        on_overlap_trigger()
                    idx += 1
                    snap_tag(f"glide-{idx:02d}")
                self._key_up("w")
                return {"ok": True, "action": action, "flight_frames": frames}
            if kind == "glide_cancel_land":
                reflex = getattr(self, "reflex_guard", None)
                current = self._current_action_state()
                if current is not None and (not is_gliding_state(current) or
                        get_physical_state(current) in {"climbing", "ui_or_cutscene", "dialog_or_confirm", "map", "device_aim"}):
                    return {"ok": False, "reason": "glide_cancel_requires_confirmed_gliding"}
                coord = getattr(self, "input_coordinator", None)
                active_lease = getattr(self, "_active_action_lease", None)
                if coord is not None and active_lease is not None:
                    coord.check(active_lease)
                if action["mode"] == "fold_reopen":
                    self._key_down("space")
                    self._sleep_guarded(.055)
                    self._key_up("space")
                    from .player_state import PlayerStateContext
                    context = PlayerStateContext()
                    deadline = time.monotonic() + action["fall_ms"] / 1000
                    reopened = False
                    while time.monotonic() < deadline:
                        self._sleep_guarded(min(1 / 15, deadline - time.monotonic()))
                        frame = capture_window(self.target)
                        state = detect_player_state(frame, context=context, fast_mode=True)
                        if get_physical_state(state) == "on_ground":
                            break
                        if get_physical_state(state) == "falling" and not is_gliding_state(state):
                            fresh = detect_player_state(capture_window(self.target), context=context, fast_mode=True)
                            if get_physical_state(fresh) == "falling" and not is_gliding_state(fresh):
                                self._key_down("space")
                                self._sleep_guarded(.055)
                                self._key_up("space")
                                reopened = True
                                break
                    return {"ok": True, "action": action, "reopened": reopened}
                coord = getattr(self, "input_coordinator", None)
                lock = coord.lock if coord is not None else threading.RLock()
                with lock:
                    if coord is not None and active_lease is not None:
                        coord.check(active_lease)
                    self._mouse_down("left")
                    if reflex is not None and hasattr(reflex, "mark_plunge"):
                        reflex.mark_plunge()
                self._sleep_guarded(.055)
                self._mouse_up("left")
                return {"ok": True, "action": action}
            if kind == "climb_control":
                current = self._current_action_state()
                if current is not None and get_physical_state(current) != "climbing":
                    return {"ok": False, "reason": "climb_control_requires_confirmed_climbing"}
                if action["mode"] == "drop":
                    self._key_down("x")
                    self._sleep_guarded(.08)
                    self._key_up("x")
                    return {"ok": True, "action": action}
                self._key_down("w")
                end = time.monotonic() + action["duration_ms"] / 1000
                while time.monotonic() < end:
                    self._sleep_guarded(min(.065, end - time.monotonic()))
                    frame = capture_window(self.target)
                    state = detect_player_state(frame, fast_mode=True)
                    if get_physical_state(state) == "on_ground":
                        break
                self._key_up("w")
                return {"ok": True, "action": action}
            if kind == "glide_steer":
                reflex = getattr(self, "reflex_guard", None)
                current = self._current_action_state()
                if current is not None and not is_gliding_state(current):
                    return {"ok": False, "reason": "glide_steer_requires_confirmed_gliding"}
                if current is not None and reflex is not None:
                    reflex._seen_glide = True
                coord = getattr(self, "input_coordinator", None)
                active_lease = getattr(self, "_active_action_lease", None)
                if coord is not None and active_lease is not None:
                    coord.check(active_lease)
                for k in action["keys"]:
                    self._key_down(k)
                if action["dx"]:
                    self.look(action["dx"], 0, duration_ms=150)
                trig = on_overlap_trigger if action["duration_ms"] >= 250 else None
                self._sleep_guarded(action["duration_ms"] / 1000.0, on_midpoint=trig)
                return {"ok": True, "action": action}
            if kind == "key_tap":
                key = action["key"]
                self._key_down(key)
                self._sleep_guarded(action["hold_ms"] / 1000.0)
                self._key_up(key)
                if key in {"esc", "m"}:
                    self._sleep_guarded(0.55)
                return {"ok": True, "action": action}
            if kind == "mouse_click":
                self._mouse_down(action["button"])
                self._sleep_guarded(action["hold_ms"] / 1000.0)
                return {"ok": True, "action": action}
            if kind == "click_client":
                self.guard()
                pt = self._place_cursor(self.target, action["x"], action["y"] )
                if pt is None:
                    raise RuntimeError("cursor_place_failed")
                self._sleep_guarded(0.05)
                self._mouse_down(action["button"])
                self._sleep_guarded(0.07)
                return {"ok": True, "action": action, "screen_pt": list(pt)}
            if kind == "drag_client":
                self.guard()
                x1, y1 = float(action["x1"]), float(action["y1"])
                x2, y2 = float(action["x2"]), float(action["y2"])
                dur_s = max(0.12, min(1.5, float(action.get("duration_ms", 380)) / 1000.0))
                p_start = self._place_cursor(self.target, x1, y1)
                if p_start is None:
                    raise RuntimeError("cursor_place_failed_start")
                self._sleep_guarded(0.05)
                self._mouse_down("left")
                self._sleep_guarded(0.05)
                steps = 12
                step_dt = dur_s / steps
                p_end = p_start
                for idx in range(1, steps + 1):
                    frac = idx / steps
                    cx = x1 + (x2 - x1) * frac
                    cy = y1 + (y2 - y1) * frac
                    self.guard()
                    pt = self._place_cursor(self.target, cx, cy)
                    if pt is not None:
                        p_end = pt
                    self._sleep_guarded(step_dt)
                self._sleep_guarded(0.04)
                self._mouse_up("left")
                return {
                    "ok": True,
                    "action": action,
                    "start_pt": list(p_start),
                    "end_pt": list(p_end),
                }
            if kind == "combat_round":
                return self._combat_round(on_overlap_trigger=on_overlap_trigger)
            if kind == "teleport_waypoint":
                return execute_teleport(
                    self,
                    self.target,
                    target_name=action["target"],
                    x=action.get("x"),
                    y=action.get("y"),
                    region=action.get("region"),
                    map_name=action.get("map_name"),
                    kind=action.get("tp_kind"),
                    expected_area=action.get("area"),
                    out_dir=out_dir,
                    step_prefix=step_prefix,
                )
            if kind == "teleport_statue_heal":
                return execute_statue_heal(
                    self,
                    self.target,
                    region=action.get("region"),
                    statue_target=action.get("target"),
                    out_dir=out_dir,
                    step_prefix=step_prefix,
                )
            if kind == "wait":
                trig = on_overlap_trigger if action["ms"] >= 500 else None
                self._sleep_guarded(action["ms"] / 1000.0, on_midpoint=trig)
                return {"ok": True, "action": action}
            if kind == "done":
                return {"ok": True, "done": True, "summary": action.get("summary", "")}
            raise ValueError(f"Unsupported action kind: {kind}")
        except InputInterrupted as exc:
            event = getattr(self, "_last_reflex_event", None) or {}
            reflex = getattr(self, "reflex_guard", None)
            if reflex is not None and hasattr(reflex, "start_background_monitor") and (
                    event.get("reflex_event", "").endswith("_pending") or
                    event.get("reflex_event", "").startswith("forced_launch_gliding") or
                    event.get("reflex_event") in {"auto_deploy_glider", "low_stamina_emergency"}):
                reflex.start_background_monitor(mode="pending" if event.get("reflex_event", "").endswith("_pending") else "airborne")
            self._last_reflex_event = None
            return {"ok": True, "reason": str(exc), "reflex_event": event.get("reflex_event", str(exc)),
                    "forced_launch": bool(event.get("forced_launch")), "latest_frame": event.get("latest_frame")}
        finally:
            self.release_all()
            self._active_action_lease = None

    def _combat_round(self, *, on_overlap_trigger: Callable[[], None] | None = None) -> dict[str, Any]:
        """Bounded combat skill rotation: Zhongli shield -> Furina E -> Raiden E -> Kazuha E + attacks."""
        self._key_down("1"); self._sleep_guarded(0.06); self._key_up("1")
        self._sleep_guarded(0.25)
        self._key_down("e"); self._sleep_guarded(0.85); self._key_up("e")
        self._sleep_guarded(0.45)
        self._key_down("4"); self._sleep_guarded(0.06); self._key_up("4")
        self._sleep_guarded(0.25)
        self._key_down("e"); self._sleep_guarded(0.08); self._key_up("e")
        self._sleep_guarded(0.45)
        self._key_down("3"); self._sleep_guarded(0.06); self._key_up("3")
        self._sleep_guarded(0.25)
        self._key_down("e"); self._sleep_guarded(0.08); self._key_up("e")
        self._sleep_guarded(0.45)
        if on_overlap_trigger is not None:
            on_overlap_trigger()
        self._key_down("2"); self._sleep_guarded(0.06); self._key_up("2")
        self._sleep_guarded(0.25)
        self._key_down("e"); self._sleep_guarded(0.08); self._key_up("e")
        self._sleep_guarded(0.55)
        for _ in range(5):
            self._mouse_down("left"); self._sleep_guarded(0.06); self._mouse_up("left")
            self._sleep_guarded(0.22)
        return {"ok": True, "action": {"kind": "combat_round"}}


def format_action_brief(action: dict[str, Any]) -> str:
    kind = action.get("kind", "?")
    if kind == "walk":
        ks = "+".join(action.get("keys", ["w"])).upper()
        mode = action.get("mode")
        dist = WALK_STEP_DIST_M.get(mode) if mode else None
        if mode and dist is not None:
            return f"walk {ks} {mode}({action.get('duration_ms', 0)}ms≈{dist:g}m)"
        return f"walk {ks} {action.get('duration_ms', 0)}ms"
    if kind == "look":
        return f"look dx={action.get('dx', 0)} dy={action.get('dy', 0)}"
    if kind == "turn":
        return f"turn {action.get('deg', 0):g}°"
    if kind == "align_quest":
        return "align_quest 自动对准任务菱形"
    if kind == "follow_quest":
        return f"follow_quest 自动跟随任务菱形前进 {action.get('seconds', 8):g}s"
    if kind == "jump_glide":
        return f"jump_glide {action.get('glide_ms', 0)}ms dx={action.get('dx', 0)}"
    if kind == "glide_cancel_land":
        return f"glide_cancel_land {action.get('mode')}"
    if kind == "climb_control":
        return f"climb_control {action.get('mode')} {action.get('duration_ms', 0)}ms"
    if kind == "glide_steer":
        ks = "+".join(action.get("keys", ["w"])).upper()
        return f"glide_steer {ks} {action.get('duration_ms', 0)}ms dx={action.get('dx', 0)}"
    if kind == "key_tap":
        return f"key_tap {str(action.get('key', '')).upper()} {action.get('hold_ms', 0)}ms"
    if kind == "mouse_click":
        return f"mouse_{action.get('button', 'left')}"
    if kind == "click_client":
        return f"click ({action.get('x', 0):.2f},{action.get('y', 0):.2f})"
    if kind == "drag_client":
        return f"drag ({action.get('x1', 0):.2f},{action.get('y1', 0):.2f})->({action.get('x2', 0):.2f},{action.get('y2', 0):.2f})"
    if kind == "combat_round":
        return "工具: 全队自动战斗"
    if kind == "teleport_waypoint":
        if action.get("x") is not None and action.get("y") is not None:
            reg = f"{action.get('region')} " if action.get("region") else ""
            return f"工具: 坐标传送({reg}{action['x']},{action['y']})"
        return f"工具: 自动传送({action.get('target', 'nearest_quest')})"
    if kind == "teleport_statue_heal":
        reg = f"({action['region']})" if action.get("region") else ""
        return f"工具: 传送七天神像回血{reg}"
    if kind == "kb_search":
        return f"工具: 查知识库({action.get('query', '')})"
    if kind == "wait":
        return f"wait {action.get('ms', action.get('duration_ms', 0))}ms"
    if kind == "done":
        return f"done: {action.get('summary', '')}"
    return str(kind)


def _json_safe(value):
    """Convert runtime observations to JSON-safe values before report persistence."""
    if isinstance(value, Image.Image):
        return {"has_latest_frame": True, "size": list(value.size)}
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items() if k != "latest_frame"} | (
            {"has_latest_frame": value.get("latest_frame") is not None} if "latest_frame" in value else {})
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _evaluate_hp_stop_gate(
    hud: dict[str, Any] | None,
    *,
    baseline_hp: float | None,
    drop_threshold: float = 0.08,
    low_hp_threshold: float = 0.35,
) -> tuple[str | None, float | None, dict[str, Any] | None]:
    """Evaluate a fresh HUD snapshot for significant HP drop or dangerous low HP."""
    if not isinstance(hud, dict):
        return None, baseline_hp, None
    if hud.get("ui_mode") != "world_gameplay" or not hud.get("hp_bar_present"):
        return None, baseline_hp, None
    raw_hp = hud.get("hp_ratio")
    if not isinstance(raw_hp, (int, float)):
        return None, baseline_hp, None
    hp_now = float(raw_hp)
    next_baseline = hp_now if baseline_hp is None else max(baseline_hp, hp_now)
    if baseline_hp is not None and (baseline_hp - hp_now) >= drop_threshold:
        return (
            "hp_drop",
            baseline_hp,
            {
                "baseline_hp": round(baseline_hp, 3),
                "current_hp": round(hp_now, 3),
                "drop": round(baseline_hp - hp_now, 3),
                "threshold": round(drop_threshold, 3),
            },
        )
    if bool(hud.get("low_hp")) or hp_now < low_hp_threshold:
        return (
            "low_hp",
            next_baseline,
            {
                "baseline_hp": round(next_baseline, 3),
                "current_hp": round(hp_now, 3),
                "low_hp_threshold": round(low_hp_threshold, 3),
            },
        )
    return None, next_baseline, None


def run_qwen4_loop(
    target: WindowRef,
    objective: str,
    *,
    max_steps: int = 8,
    execute: bool = True,
    focus_once: bool = True,
    async_overlap: bool = True,
    overlay: bool = False,
    overall_goal: str = "",
    stage_goal: str = "",
    output_dir: Path = Path("artifacts/qwen4-quest-runs"),
    config_path: Path = DEFAULT_CONFIG,
    settle_s: float = 0.25,
    start_stage: str | None = None,
    use_route_controller: bool = True,
    route_path: Path | str | None = None,
    fallback_mode: bool = False,
    ledge_guard: bool = True,
    stop_on_hp_drop: bool = False,
    hp_drop_threshold: float = 0.08,
    system_prompt: str | None = None,
    system_prompt_source: str | None = None,
    optical_verify: bool = False,
) -> dict[str, Any]:
    """Run a bounded Qwen4 visual observe-decide-act loop with async pipeline overlap."""
    out = new_run(output_dir, "qwen4")
    client = Qwen4Brain(
        ProviderConfig.from_settings(path=config_path),
        use_route_controller=use_route_controller,
        start_stage=start_stage,
        route_path=route_path,
        fallback_mode=fallback_mode,
        system_prompt=system_prompt,
        optical_verify=optical_verify,
    )
    actuator = GameActuator(target, ledge_guard=ledge_guard)
    pipeline = AsyncPipeline(client.decide) if (execute and async_overlap and max_steps > 1) else None
    hud_overlay: StatusOverlay | None = None
    cur_overall = overall_goal or "自主完成追踪任务"
    cur_stage = stage_goal or (objective.splitlines()[0][:60] if objective else cur_overall)
    if overlay:
        hud_overlay = StatusOverlay(target, overall_goal=cur_overall, stage_goal=cur_stage)
        hud_overlay.start()
    history: list[dict[str, Any]] = []
    prev_before_img = None
    last_tp_ok_step: int | None = None
    last_tp_fail_step: int | None = None
    last_marker_step: int | None = None
    baseline_hp: float | None = None
    knowledge = LoopKnowledge(cur_stage)
    knowledge.bound_pack_id = getattr(client.route_controller, "bound_pack_id", None)

    def knowledge_args():
        ref = knowledge.slots.active_ref_frame if knowledge.slots.active_kb_card else knowledge.auto_ref_frame
        return {"kb_context": knowledge.slots.render_prompt_context(), **({"kb_ref_frame": ref} if ref else {})}
    loop_start = time.monotonic()
    report: dict[str, Any] = {
        "target": str(target),
        "objective": objective,
        "overall_goal": cur_overall,
        "execute": execute,
        "async_overlap": bool(pipeline is not None),
        "overlay": bool(hud_overlay is not None),
        "stop_on_hp_drop": bool(stop_on_hp_drop),
        "optical_verify": bool(optical_verify),
        "hp_drop_threshold": round(float(hp_drop_threshold), 3) if stop_on_hp_drop else None,
        "model": client.config.public(),
        "system_prompt_source": system_prompt_source or "builtin",
        "steps": [],
        "success_verified": False,
        "stop_reason": "not_started",
    }

    def check_completion(frame, row):
        ctrl = client.route_controller
        if ctrl is None or not ctrl.data_driven or (ctrl.stage.exit_gate or {}).get('type') != 'green_banner':
            return False

        def capture_next():
            actuator.guard()
            return capture_window(target)

        proof = verify_live_completion(frame, title=ctrl.quest_title, evidence_dir=out,
                                       capture_next=capture_next)
        row['quest_completion'] = proof
        if ctrl.confirm_green_banner(proof['done_allowed']):
            report.update(success_verified=True, stop_reason='done', quest_completion=proof)
            return True
        return False

    def telemetry():
        getter = getattr(actuator, "telemetry_snapshot", None)
        value = getter() if callable(getter) else None
        return value if isinstance(value, dict) else None

    def record(row):
        row.setdefault("kb_metrics", knowledge.metrics())
        row["kb_metrics"]["ref_frame_injected"] = bool(row.get("decision", {}).get("kb_ref_frame_injected"))
        row["telemetry"] = telemetry()
        row["quest_snapshot"] = dict(knowledge.quest)
        safe = _json_safe(row)
        report["steps"].append(safe)
        with (out / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(safe, ensure_ascii=False) + "\n")

    try:
        with ControllerLease(CONTROLLER_LEASE_PATH, "qwen4-quest-agent"):
            if focus_once and not actuator.ensure_foreground():
                report["stop_reason"] = "focus_refused"
                report["telemetry"] = telemetry()
                report["kb_metrics"] = knowledge.metrics()
                (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                return report

            for step in range(1, max_steps + 1):
                actuator.guard()
                wait_start = time.monotonic()
                prefetched = False
                knowledge.last_refresh = None
                overlap_ms = 0.0

                decision_epoch = actuator.get_scene_epoch()
                if pipeline is not None and pipeline.has_pending():
                    decision_epoch = getattr(pipeline, "scene_epoch", decision_epoch)
                    try:
                        consumed = pipeline.consume()
                        assert consumed is not None
                        decision, latency_ms, submitted_at, before = consumed
                        before_hud = pipeline.consumed_hud
                        prefetched = True
                        effective_wait_ms = round((time.monotonic() - wait_start) * 1000, 1)
                        overlap_ms = round(max(0.0, (wait_start - submitted_at) * 1000), 1)
                    except Exception as exc:
                        record({"step": step, "error": str(exc)[:250], "prefetched": True})
                        report["stop_reason"] = "model_error"
                        break
                else:
                    before = capture_window(target)
                    before_hud = inspect_hud(before)
                    try:
                        initial_row = {'step': step, 'executed': False, 'hud': before_hud}
                        if check_completion(before, initial_row):
                            record(initial_row)
                            break
                        if (step - 1) % 4 == 0 and before_hud.get("ui_mode") == "world_gameplay":
                            snapshot = knowledge.observe_tracker(before)
                            if snapshot:
                                binding = client.bind_tracker(snapshot, knowledge.route_candidate, before, before_hud)
                                if binding != knowledge.binding:
                                    knowledge.binding = binding
                                    knowledge.slots.clear_active_on_stage_advance()
                                    knowledge.stage = client.route_controller.stage.stage_id
                                    knowledge.bound_pack_id = client.route_controller.bound_pack_id
                        knowledge.refresh(history)
                        decision, latency_ms = client.decide(
                            before, objective=objective, history=history, hud=before_hud, **knowledge_args()
                        )
                    except Exception as exc:
                        before_file = f"{step:03d}-before.jpg"
                        before.save(out / before_file, quality=88)
                        record({"step": step, "before": before_file, "error": str(exc)[:250]})
                        report["stop_reason"] = "model_error"
                        break
                    effective_wait_ms = latency_ms

                current_epoch = actuator.get_scene_epoch()
                scene_event = actuator.consume_scene_event() if current_epoch != decision_epoch else None
                if current_epoch != decision_epoch or scene_event is not None:
                    if pipeline is not None:
                        pipeline.invalidate_pending()
                    decision_epoch = current_epoch
                    before = (scene_event or {}).get("latest_frame")
                    if not isinstance(before, Image.Image):
                        before = capture_window(target)
                    before_hud = inspect_hud(before)
                    decision, latency_ms = client.decide(
                        before, objective=objective, history=history, hud=before_hud, **knowledge_args()
                    )
                    prefetched = False
                    effective_wait_ms = latency_ms

                if actuator.get_scene_epoch() != decision_epoch:
                    # A second reflex while re-deciding must not age the KB or commit stale history.
                    actuator.consume_scene_event()
                    if pipeline is not None:
                        pipeline.invalidate_pending()
                    continue

                before_file = f"{step:03d}-before.jpg"
                before.save(out / before_file, quality=88)
                delta_score = _frame_delta_score(prev_before_img, before)
                prev_before_img = before
                hud = before_hud

                if decision.get("stage_goal"):
                    cur_stage = decision["stage_goal"]
                knowledge.consume_decision(decision, step)
                thought_text = decision.get("thought") or f"状态={decision.get('state')} 距离={decision.get('distance_m', '-')}"
                act_brief = format_action_brief(decision["action"])
                elapsed_now = max(0.01, time.monotonic() - loop_start)
                hz_now = step / elapsed_now
                p_label = decision.get("programmatic_label") or ""
                p_tag = f" | {p_label}" if p_label else ""
                gloc = decision.get("guide_loc") or {}
                g_tag = f" | {gloc['step_id']}({int(gloc.get('confidence', 0)*100)}%)" if gloc.get("step_id") else ""
                metrics_str = f"#{step}{p_tag}{g_tag} | {latency_ms/1000:.2f}s | {hz_now:.2f}Hz"
                if hud_overlay is not None:
                    hud_overlay.update(
                        overall_goal=cur_overall,
                        stage_goal=cur_stage,
                        thought=thought_text,
                        action_text=act_brief,
                        metrics_text=metrics_str,
                    )
                (out / "live_status.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "max_steps": max_steps,
                            "overall_goal": cur_overall,
                            "stage_goal": cur_stage,
                            "thought": thought_text,
                            "state": decision.get("state"),
                            "distance_m": decision.get("distance_m"),
                            "quest_text": decision.get("quest_text"),
                            "action": decision["action"],
                            "action_brief": act_brief,
                            "latency_ms": latency_ms,
                            "effective_wait_ms": effective_wait_ms,
                            "prefetched": prefetched,
                            "overlap_ms": overlap_ms,
                            "elapsed_s": round(elapsed_now, 2),
                            "before": before_file,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                row: dict[str, Any] = {
                    "step": step,
                    "before": before_file,
                    "hud": hud,
                    "decision": decision,
                    "latency_ms": latency_ms,
                    "effective_wait_ms": effective_wait_ms,
                    "overlap_ms": overlap_ms,
                    "prefetched": prefetched,
                    "executed": False,
                }
                kind = decision["action"]["kind"]
                if kind == 'done' or decision.get('completion_proposed'):
                    # Only the verifier may set success. No actuator calls for a model claim.
                    row['completion_proposed'] = True
                    if check_completion(capture_window(target), row):
                        record(row)
                        break
                    row['completion_unverified'] = True
                    record(row)
                    if not execute or step == max_steps:
                        report['stop_reason'] = 'completion_unverified'
                        break
                    continue

                # Guard against post-failure teleport death loops and post-landing duplicate teleport spam
                dist_now = decision.get("distance_m")
                if dist_now is not None:
                    in_area = dist_now <= 400
                else:
                    in_area = last_marker_step is not None and (step - last_marker_step) <= 6
                guarded_act, tp_guard_note = apply_teleport_guard(
                    decision["action"],
                    step=step,
                    last_tp_ok_step=last_tp_ok_step,
                    last_tp_fail_step=last_tp_fail_step,
                    programmatic_state=str(decision.get("programmatic_state") or "on_ground"),
                    in_area=in_area,
                    route_forbids_follow=bool(client.route_controller and not client.route_controller.stage.allow_follow_quest),
                )
                if tp_guard_note:
                    row["tp_guard_override"] = {"original": decision["action"], "replacement": guarded_act, "note": tp_guard_note}
                    decision["action"] = guarded_act
                    kind = guarded_act["kind"]

                # Anti-spin guard: never trigger during device_aim (mirror aiming only uses look).
                if (
                    client.route_controller is None
                    and kind in {"look", "turn", "align_quest"}
                    and decision.get("programmatic_state") != "device_aim"
                    and decision.get("state") != "device"
                ):
                    recent_kinds = [(h.get("action") or {}).get("kind") for h in history[-3:]]
                    if len(recent_kinds) == 3 and all(k in {"look", "turn", "align_quest"} for k in recent_kinds):
                        spin_act = {"kind": "walk", "keys": ["w"], "mode": "short",
                                    "duration_ms": WALK_STEP_MODES["short"], "sprint": False}
                        row["spin_guard_override"] = {
                            "original": decision["action"], "replacement": spin_act,
                            "note": "连续3次纯转向未移动，已强制 short 小步前进以打断转圈",
                        }
                        decision["action"] = spin_act
                        kind = "walk"

                hist_entry: dict[str, Any] = {
                    "step": step,
                    "quest_text": decision.get("quest_text"),
                    "distance_m": decision.get("distance_m"),
                    "state": decision.get("state"),
                    "stage_goal": decision.get("stage_goal"),
                    "delta": delta_score,
                    "interaction_blocked": "交互" in str(decision.get("route_override") or ""),
                    "action": decision["action"],
                }
                if tp_guard_note:
                    hist_entry["tp_note"] = tp_guard_note
                history.append(hist_entry)
                knowledge.refresh(history)
                row["kb_metrics"] = knowledge.metrics()

                if kind == "kb_search":
                    card = knowledge.search(step, decision)
                    row["kb_metrics"] = knowledge.metrics()
                    row["executed"] = True
                    row["exec_result"] = {"ok": True, "action": decision["action"], "kb_hit": card["text"],
                                          "hit_ids": card["hit_ids"], "ref_frame": card["ref_frame"],
                                          "evidence_levels": card["evidence_levels"], "fallback": card["fallback"]}
                    record(row)
                    continue

                if execute:
                    if stop_on_hp_drop:
                        # Always inspect a fresh live screenshot before acting rather than stale async HUD.
                        live_pre = capture_window(target)
                        live_pre_hud = inspect_hud(live_pre)
                        hp_stop_reason, baseline_hp, hp_detail = _evaluate_hp_stop_gate(
                            live_pre_hud,
                            baseline_hp=baseline_hp,
                            drop_threshold=hp_drop_threshold,
                        )
                        if hp_stop_reason is not None:
                            actuator.release_all()
                            hp_stop_file = f"{step:03d}-hp-stop.jpg"
                            live_pre.save(out / hp_stop_file, quality=88)
                            row["hp_stop"] = {
                                **(hp_detail or {}),
                                "phase": "pre_execute",
                                "frame": hp_stop_file,
                            }
                            record(row)
                            report["stop_reason"] = hp_stop_reason
                            break

                    # Overlap next step's inference only on safe long straightaways / continuous actions;
                    # precision steps (short/tap, caution, device_aim, interact, off_track) inspect settled frames.
                    mild_stall_now, severe_stall_now = _is_stalled(history)
                    risk_now = (decision.get("ground_safety") or {}).get("risk_level", "safe")
                    off_track_now = bool((decision.get("guide_loc") or {}).get("off_track"))
                    stage_allows_overlap = (
                        client.route_controller is None
                        or client.route_controller.stage.step_type in {"navigate", "glide", "combat", "fallback"}
                    )
                    walk_overlap_ok = (
                        kind != "walk"
                        or (decision["action"].get("mode") == "long" and risk_now == "safe" and not off_track_now)
                    )
                    can_overlap = (
                        pipeline is not None
                        and step < max_steps
                        and step % 4 != 0  # Next slow-loop OCR must precede its decision.
                        and kind in CONTINUOUS_OVERLAP_ACTIONS
                        and walk_overlap_ok
                        and stage_allows_overlap
                        and decision.get("state") not in DISCRETE_STATES
                        and decision.get("programmatic_state") not in {"climbing", "device_aim"}
                        and not mild_stall_now
                        and not severe_stall_now
                    )
                    overlap_cb = None
                    if can_overlap:
                        def _trigger_prefetch() -> None:
                            try:
                                frame_epoch = actuator.get_scene_epoch()
                                mid_frame = capture_window(target)
                                pipeline.submit(
                                    mid_frame, objective=objective, history=history, **knowledge_args()
                                )
                                pipeline.scene_epoch = frame_epoch
                            except Exception:
                                pass
                        overlap_cb = _trigger_prefetch

                    if actuator.get_scene_epoch() != decision_epoch:
                        actuator.consume_scene_event()
                        if pipeline is not None:
                            pipeline.invalidate_pending()
                        continue
                    try:
                        exec_res = actuator.execute(
                            decision["action"],
                            out_dir=out,
                            step_prefix=f"{step:03d}-",
                            on_overlap_trigger=overlap_cb,
                        )
                        if isinstance(exec_res, dict) and exec_res.get("reflex_event") and pipeline is not None:
                            pipeline.invalidate_pending()
                        if isinstance(exec_res, dict) and exec_res.get("reflex_event"):
                            row["reflex_event"] = exec_res["reflex_event"]
                            row["forced_launch"] = exec_res.get("forced_launch", False)
                        if client.route_controller is not None:
                            rec_payload = (
                                {**exec_res, "action": exec_res.get("action") or decision["action"]}
                                if isinstance(exec_res, dict)
                                else {"ok": False, "action": decision["action"]}
                            )
                            client.route_controller.record_exec_result(
                                rec_payload, pstate={"state": decision.get("programmatic_state")}
                            )
                        row["executed"] = True
                        row["exec_result"] = exec_res
                        if kind == "teleport_waypoint" and isinstance(exec_res, dict):
                            tp_ok = bool(exec_res.get("ok"))
                            hist_entry["tp_ok"] = tp_ok
                            if tp_ok:
                                last_tp_ok_step = step
                                hist_entry["tp_note"] = "传送已落地，禁止立即重复传送"
                            else:
                                last_tp_fail_step = step
                                hist_entry["tp_note"] = f"传送失败({exec_res.get('reason', 'unknown')})，已退出地图，改用环顾/步行"
                        if isinstance(exec_res, dict) and (exec_res.get("last_marker") or exec_res.get("marker_xy")):
                            last_marker_step = step
                            hist_entry["marker_seen"] = True
                        if settle_s > 0 and not (pipeline is not None and pipeline.has_pending()):
                            time.sleep(settle_s)
                        after = capture_window(target)
                        after_file = f"{step:03d}-after.jpg"
                        after.save(out / after_file, quality=88)
                        row["after"] = after_file
                        if stop_on_hp_drop:
                            after_hud = inspect_hud(after)
                            row["hud_after"] = after_hud
                            hp_stop_reason, baseline_hp, hp_detail = _evaluate_hp_stop_gate(
                                after_hud,
                                baseline_hp=baseline_hp,
                                drop_threshold=hp_drop_threshold,
                            )
                            if hp_stop_reason is not None:
                                actuator.release_all()
                                row["hp_stop"] = {
                                    **(hp_detail or {}),
                                    "phase": "post_execute",
                                    "frame": after_file,
                                }
                                record(row)
                                report["stop_reason"] = hp_stop_reason
                                break
                        if check_completion(after, row):
                            record(row)
                            break
                    except Exception as exc:
                        row["exec_error"] = str(exc)[:250]
                        record(row)
                        report["stop_reason"] = f"exec_error:{exc}"
                        break
                else:
                    record(row)
                    report["stop_reason"] = "observation_only"
                    break

                record(row)
            else:
                report["stop_reason"] = "max_steps"
    finally:
        if actuator is not None and hasattr(actuator, "close"):
            actuator.close()
        elif actuator is not None and hasattr(getattr(actuator, "reflex_guard", None), "stop_background_monitor"):
            actuator.reflex_guard.stop_background_monitor()
        if pipeline is not None:
            pipeline.close()
        if hud_overlay is not None:
            hud_overlay.close()

    elapsed_s = round(time.monotonic() - loop_start, 2)
    lats = [s["latency_ms"] for s in report["steps"] if "latency_ms" in s]
    waits = [s["effective_wait_ms"] for s in report["steps"] if "effective_wait_ms" in s]
    overlaps = [s["overlap_ms"] for s in report["steps"] if s.get("prefetched")]
    report["timing"] = {
        "elapsed_s": elapsed_s,
        "steps": len(report["steps"]),
        "effective_hz": round(len(report["steps"]) / max(elapsed_s, 0.01), 3),
        "mean_latency_ms": round(sum(lats) / len(lats), 1) if lats else None,
        "mean_effective_wait_ms": round(sum(waits) / len(waits), 1) if waits else None,
        "prefetched_steps": len(overlaps),
        "mean_overlap_ms": round(sum(overlaps) / len(overlaps), 1) if overlaps else 0.0,
    }
    report["telemetry"] = telemetry()  # After final release, not just after the last action.
    report["kb_metrics"] = knowledge.metrics()
    samples = [s["kb_metrics"] for s in report["steps"] if "kb_metrics" in s]
    for flag in ("ref_frame_injected", "auto_consult_triggered"):
        report["kb_metrics"][flag] = any(s.get(flag) for s in samples)
    for key in ("hit_ids", "auto_hit_ids"):
        report["kb_metrics"][key] = list(dict.fromkeys(item for s in samples for item in s[key]))
    report["run_dir"] = str(out)
    report = _json_safe(report)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="UGA local Qwen4 quest & puzzle agent")
    p.add_argument("--target", required=True, type=WindowRef.parse)
    p.add_argument("--objective", default="")
    p.add_argument("--objective-file", type=Path, help="Read full autonomous quest guide from UTF-8 file")
    p.add_argument("--overall-goal", default="", help="Overall goal text shown on the HUD overlay")
    p.add_argument("--stage-goal", default="", help="Initial stage goal shown on the HUD overlay")
    p.add_argument("--start-stage", default=None, help="Initial video-guide route stage ID")
    p.add_argument("--route-file", type=Path, default=None, help="Path to data-driven atomic route JSON file")
    p.add_argument("--fallback-nav", action="store_true", help="Run safe no-guide fallback navigation mode")
    p.add_argument("--no-route-lock", action="store_true", help="Pass full text walkthrough directly as prompt without programmatic route-lock overrides")
    p.add_argument("--no-ledge-guard", action="store_true", help="Disable execution-time ledge_ahead walk interceptor")
    p.add_argument("--stop-on-hp-drop", action="store_true", help="Immediately release_all and stop if fresh HUD detects significant HP drop or low HP")
    p.add_argument("--optical-verify", action="store_true", help="Enable fail-closed independent optical refraction verification for route stages with before/target references")
    p.add_argument("--hp-drop-threshold", type=float, default=0.08, help="Minimum HP ratio drop to trigger --stop-on-hp-drop (default: 0.08)")
    p.add_argument("--system-prompt-file", type=Path, help="Replace the builtin system prompt with this UTF-8 file")
    p.add_argument("--overlay", action="store_true", help="Show compact BGI-style transparent HUD overlay")
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--focus-once", action="store_true")
    p.add_argument("--no-overlap", action="store_true", help="Disable async pipeline overlap")
    p.add_argument("--action-json", help="Execute one explicit JSON action with before/after capture")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen4-quest-runs"))
    args = p.parse_args(argv)

    objective = args.objective
    if args.objective_file:
        objective = args.objective_file.read_text(encoding="utf-8").strip()
    system_prompt = None
    if args.system_prompt_file:
        system_prompt = args.system_prompt_file.read_text(encoding="utf-8").strip()

    if args.action_json:
        act = validate_action(json.loads(args.action_json))
        out = new_run(args.output_dir, "act")
        actuator = GameActuator(args.target)
        with ControllerLease(CONTROLLER_LEASE_PATH, "qwen4-quest-act"):
            if args.focus_once and not actuator.ensure_foreground():
                print(json.dumps({"ok": False, "error": "focus_refused"}))
                return 1
            before = capture_window(args.target)
            before.save(out / "before.jpg", quality=92)
            res = actuator.execute(act, out_dir=out, step_prefix="teleport-")
            time.sleep(0.35)
            after = capture_window(args.target)
            after.save(out / "after.jpg", quality=92)
            rec = {"ok": True, "run_dir": str(out), "action": act, "result": res,
                   "before": str(out / "before.jpg"), "after": str(out / "after.jpg"),
                   "hud_after": inspect_hud(after)}
            (out / "receipt.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(rec, ensure_ascii=False))
            return 0

    rep = run_qwen4_loop(
        args.target,
        objective or "按照当前追踪任务推进进度。",
        max_steps=args.max_steps,
        execute=args.execute,
        focus_once=args.focus_once,
        async_overlap=not args.no_overlap,
        overlay=args.overlay,
        overall_goal=args.overall_goal,
        stage_goal=args.stage_goal,
        start_stage=args.start_stage,
        use_route_controller=not args.no_route_lock,
        route_path=args.route_file,
        fallback_mode=args.fallback_nav,
        ledge_guard=not args.no_ledge_guard,
        stop_on_hp_drop=args.stop_on_hp_drop,
        hp_drop_threshold=args.hp_drop_threshold,
        system_prompt=system_prompt,
        system_prompt_source=str(args.system_prompt_file) if args.system_prompt_file else None,
        optical_verify=args.optical_verify,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "run_dir": rep.get("run_dir"),
        "stop_reason": rep.get("stop_reason"),
        "steps": len(rep.get("steps", [])),
        "timing": rep.get("timing"),
        "last_decision": rep["steps"][-1].get("decision") if rep.get("steps") else None,
        "last_after": rep["steps"][-1].get("after") if rep.get("steps") else None,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
