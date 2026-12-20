"""Data-driven video walkthrough route controller with safety & exit-gate enforcement."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math

from .player_state import is_gliding_state
from pathlib import Path
from typing import Any

from .guide_tracker import shortest_turn_deg
from .guide_trajectory import estimate_minimap_shift

ROOT = Path(__file__).resolve().parents[1]
STEPS_PATH = ROOT / "artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/steps.jsonl"
DEFAULT_ROUTE_PATH = ROOT / "guides/routes/inexhaustible-rivers.route.json"

STEP_TYPE_BASE_ACTIONS: dict[str, frozenset[str]] = {
    "navigate": frozenset({"walk", "turn", "look", "key_tap", "wait", "kb_search"}),
    "interact": frozenset({"walk", "turn", "look", "key_tap", "wait", "kb_search"}),
    "device_aim": frozenset({"look", "key_tap", "wait"}),
    "build_place": frozenset({"walk", "turn", "look", "key_tap", "mouse_click", "click_client", "wait", "kb_search"}),
    "glide": frozenset({"walk", "turn", "look", "jump_glide", "glide_steer", "glide_cancel_land", "climb_control", "key_tap", "wait", "kb_search"}),
    "combat": frozenset({"combat_round", "walk", "turn", "look", "key_tap", "wait"}),
    "teleport": frozenset({"teleport_waypoint", "walk", "turn", "look", "key_tap", "wait"}),
    "dialog": frozenset({"walk", "turn", "look", "key_tap", "mouse_click", "click_client", "wait", "done"}),
    "fallback": frozenset({"walk", "turn", "look", "key_tap", "wait", "kb_search", "combat_round", "align_quest", "teleport_waypoint", "done"}),
}


@dataclass(frozen=True)
class RouteStage:
    stage_id: str
    title: str
    video_step_ids: tuple[str, ...]
    instruction: str
    allowed_actions: frozenset[str]
    forbidden_actions: frozenset[str]
    allow_follow_quest: bool
    allow_glide: bool
    allow_teleport: bool
    max_walk_mode: str
    stop_cue: str
    reference_frame_path: str | None = None
    target_heading_deg: float | None = None
    start_heading_deg: float | None = None
    start_heading_min_dist_m: float | None = None
    step_type: str = "navigate"
    ref_label: str = ""
    exit_gate: dict[str, Any] | None = None
    start_anchor: dict[str, Any] | None = None
    quest_keywords: tuple[str, ...] = ()
    interact_keywords: tuple[str, ...] = ()
    executable: bool = True
    verification_contract: dict[str, Any] | None = None
    target_ref_path: str | None = None


# Legacy fallback stage table used when no external route JSON is supplied.
_DEFS = [
    ("S1_UPPER_CORRIDOR", "上层廊道与高台", ("V1-030", "V1-031", "V1-032", "V1-033", "V1-034"), "严格走上层路线：锚点落地后左转面向西向石桥（左侧岩壁、右侧栏杆），沿桥直行勿翻栏杆/勿上斜屋顶，穿尖拱门至尖塔广场后右转上两段宽石阶到西南高台首镜处；禁跟直线任务标。", False, False, "long", "抵达西南高台首镜旁", "navigate"),
    ("S2_HIGH_PLATFORM_GLIDE", "高台滑翔", ("V1-035",), "首镜光束已通则不按F；从高台缺口跳滑至对面窄墙侧石台的白光落点。", False, True, "short", "安全落在对侧窄石台", "glide"),
    ("S3_BUILD_SECOND_MIRROR", "建造第二面镜", ("V1-036",), "在白束落点T建临时折光镜，左键放置，T退出，F使用；向下瞄准下层拱窗晶体接力后长按Space退出。", False, False, "tap", "光束接入下层窗晶并退出瞄准", "build_place"),
    ("S4_LOWER_MIRROR_ACTIVATE", "激活下层镜与台座", ("V1-037",), "从窄台滑翔至下层原镜，F使用并将光束瞄向中央发光台座；激活后长按Space退出。", False, True, "short", "台座激活且恢复普通视角", "glide"),
    ("S5_DEFEAT_GUARDIAN", "击败树之守卫", ("V1-038",), "台座激活后用combat_round处理树之守卫；以敌人战斗结束为准，不假设剪辑展示了战斗过程。", False, False, "short", "守卫已败", "combat"),
    ("S6_PICKUP_AND_DELIVER_PRISM", "拾取并交付棱晶", ("V1-039", "V1-040", "V1-041"), "靠近台座F拾取树心的棱晶；沿遗迹出口回晶树内部，在台座核对后交付棱晶。", False, False, "short", "确认晶树核心替换完成", "interact"),
    ("S7_LEAVE_RUINS", "沿水流离开遗迹", ("V1-042", "V1-043", "V1-044"), "确认替换后沿河道/水流通行路径离开洞穴，直到任务更新为返回新基捷城。", True, True, "long", "任务更新为返回新基捷城", "navigate"),
    ("S8_RETURN_CITY_FINISH", "返回城市并完成任务", ("V1-045",), "传送至new_kijie_city，走到任务光柱并按Space推进对话；看到绿色任务完成横幅才结束。", True, False, "long", "绿色任务完成横幅出现", "dialog"),
]


def _policy_sets(
    step_type: str,
    *,
    allow_follow: bool,
    allow_glide: bool,
    allow_teleport: bool,
    allow_done: bool = False,
) -> tuple[frozenset[str], frozenset[str]]:
    allowed = set(STEP_TYPE_BASE_ACTIONS.get(step_type, STEP_TYPE_BASE_ACTIONS["navigate"]))
    allowed.add("kb_search")  # Read-only; cannot touch controls even in device/dialog stages.
    if allow_follow:
        allowed.update(("follow_quest", "align_quest"))
    if allow_glide:
        allowed.update(("jump_glide", "glide_steer", "glide_cancel_land", "climb_control"))
    if allow_teleport:
        allowed.add("teleport_waypoint")
    # Flight recovery is a safety override, not a route-planning privilege.
    allowed.add("glide_cancel_land")
    if allow_done:
        allowed.add("done")
    forbidden: set[str] = set()
    if step_type == "device_aim":
        forbidden.update(("walk", "turn", "follow_quest", "align_quest", "jump_glide", "glide_steer", "teleport_waypoint"))
    else:
        if not allow_follow:
            forbidden.update(("follow_quest", "align_quest"))
        if not allow_glide:
            forbidden.update(("jump_glide", "glide_steer"))
        if not allow_teleport:
            forbidden.add("teleport_waypoint")
    return frozenset(allowed), frozenset(forbidden)


def _resolve_frame_path(base_dir: Path, rel_or_abs: str | None) -> str | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    candidates = [p] if p.is_absolute() else [base_dir / p, ROOT / p]
    for cand in candidates:
        try:
            resolved = cand.resolve()
            if resolved.is_file():
                return str(resolved)
        except OSError:
            continue
    return None


class VideoGuideRouteController:
    def __init__(
        self,
        steps_path: Path | str = STEPS_PATH,
        *,
        guide_tracker: Any = None,
        route_path: Path | str | None = None,
        fallback_mode: bool = False,
        allow_needs_review: bool = False,
        use_default_route: bool = True,
    ) -> None:
        self.steps_path = Path(steps_path).resolve()
        self.bound_pack_id: str | None = None
        self.route_path = Path(route_path).resolve() if route_path else None
        self.guide_tracker = guide_tracker
        self.fallback_mode = bool(fallback_mode)
        self.allow_needs_review = bool(allow_needs_review)
        self.verification_result = None
        self.optical_verification_required = False
        self.aim_alignment = None
        self._last_known_distance_m: float | None = None
        self.data_driven = False
        self.quest_title = ""
        self.analysis_dir = self.steps_path.parent
        self.stage_index = 0
        self.last_override: str | None = None
        self.distance_m: float | None = None
        self._ledge_recovery_pending: bool = False
        self._recent_climbing_steps: int = 0
        self._blocked_f_count: int = 0
        self._consecutive_turns: int = 0
        self._camera_aligned_after_turn: bool = False
        self._off_track_steps: int = 0
        self._start_anchor_verified: bool = False
        self._start_anchor_mismatch: bool = False
        self._device_aim_steps: int = 0
        self._device_aim_active: bool = False
        self._device_aim_entered_in_stage: bool = False
        self._beam_ok_confirmed: bool = False
        self._device_aim_dx_hist: list[int] = []
        self._device_aim_dy_hist: list[int] = []
        self._aim_off_scene_steps: int = 0
        self._aim_search_idx: int = 0
        self._aim_dither_active: bool = False
        self._stage_enter_step: int = 0
        self._step_counter: int = 0
        self._prev_pstate: str | None = None
        self._combat_seen_in_stage: bool = False
        self._layer_mismatch_steps: int = 0
        self._consecutive_layer_cue_steps: int = 0
        self._consecutive_cliff_blocks: int = 0
        self._last_cliff_turn_sign: float | None = None
        self._last_walk_distance_m: float | None = None
        self._walk_stall_steps: int = 0
        self._last_action_was_walk: bool = False
        self._prev_walk_minimap: Any = None
        self._anchor_minimap: Any = None
        self._pocket_stuck_walks: int = 0
        self._pocket_stuck_steps: int = 0
        self._recovery_teleports_in_stage: int = 0
        self._post_teleport_grace_steps: int = 0

        if self.fallback_mode:
            self.stages = [self._build_fallback_stage()]
            return

        if self.route_path is not None and self.route_path.is_file():
            loaded = self._load_route_json(self.route_path)
            if loaded:
                self.stages = loaded
                self.data_driven = True
                return

        if not use_default_route:
            self.fallback_mode = True
            self.stages = [self._build_fallback_stage()]
            return
        self.stages = self._build_legacy_stages()

    @classmethod
    def fallback(cls, *, title: str = "无攻略安全推进") -> "VideoGuideRouteController":
        ctrl = cls(fallback_mode=True)
        ctrl.quest_title = title
        return ctrl

    def _build_fallback_stage(self) -> RouteStage:
        allowed, forbidden = _policy_sets(
            "fallback", allow_follow=True, allow_glide=True, allow_teleport=True, allow_done=True
        )
        return RouteStage(
            stage_id="FALLBACK_SAFE_NAV",
            title="无攻略安全导航",
            video_step_ids=(),
            instruction="无视频攻略可用：依据游戏内任务追踪标记与地形安全检查稳步推进，遇断层/险坡禁盲走，遇敌用 combat_round。",
            allowed_actions=allowed,
            forbidden_actions=forbidden,
            allow_follow_quest=False,
            allow_glide=True,
            allow_teleport=True,
            max_walk_mode="short",
            stop_cue="任务完成横幅出现",
            step_type="fallback",
        )

    def _load_route_json(self, path: Path) -> list[RouteStage]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") == 2:
            from .guide_pack_runtime import load_runtime_guide
            runtime = load_runtime_guide(path, allow_needs_review=self.allow_needs_review)
            self.analysis_dir = runtime.analysis_dir
            self.quest_title = runtime.pack_id
            stages = []
            for item in runtime.stages:
                if not item["executable"]:
                    continue
                node_id = item["id"]
                node = next(n for n in payload["nodes"] if n["id"] == node_id)
                primitive = item["type"]
                step_type = primitive if primitive in STEP_TYPE_BASE_ACTIONS else "navigate"
                allowed, forbidden = _policy_sets(step_type, allow_follow=False, allow_glide=False,
                                                   allow_teleport=False)
                frames = node.get("evidence_frames") or []
                ref_path = _resolve_frame_path(path.parent, frames[0].get("path") if frames else None)
                stages.append(RouteStage(
                    node_id, node_id, tuple(item["steps"]),
                    str(item.get("instruction") or "Guide Pack v2 step requires reviewed instruction"),
                    allowed, forbidden, False, False, False, "short", "reviewed verification contract",
                    ref_path, step_type=step_type, exit_gate={"type": "beam_reflected"} if step_type == "device_aim" else None,
                    executable=True, verification_contract=runtime.verification_contracts[node_id]))
            if not stages:
                raise ValueError(f"Guide Pack v2 {runtime.pack_id} has no explicitly reviewed executable nodes")
            self.bound_pack_id = runtime.pack_id
            self.data_driven = True
            return stages
        self.quest_title = str(payload.get("title") or payload.get("quest_id") or "").strip()
        raw_dir = payload.get("analysis_dir")
        if raw_dir:
            cand = Path(raw_dir)
            self.analysis_dir = (cand if cand.is_absolute() else (ROOT / cand)).resolve()
        stages: list[RouteStage] = []
        for idx, item in enumerate(payload.get("stages") or []):
            sid = str(item.get("stage_id") or item.get("id") or f"STAGE_{idx + 1:02d}").strip()
            title = str(item.get("title") or sid).strip()
            step_type = str(item.get("step_type") or item.get("type") or "navigate").strip().lower()
            raw_vids = item.get("video_step_ids") if item.get("video_step_ids") is not None else item.get("steps")
            vids = tuple(str(v) for v in (raw_vids or []) if v)
            instruction = str(item.get("instruction") or "").strip()
            allow_follow = bool(item.get("allow_follow_quest", False))
            allow_glide = bool(item.get("allow_glide", step_type == "glide"))
            allow_teleport = bool(item.get("allow_teleport", step_type == "teleport"))
            allow_done = bool(item.get("allow_done", step_type == "dialog" or idx == len(payload.get("stages") or []) - 1))
            max_mode = str(item.get("max_walk_mode") or ("tap" if step_type == "build_place" else "short" if step_type in {"interact", "glide", "combat"} else "long")).strip().lower()
            if max_mode not in {"tap", "short", "long"}:
                max_mode = "short"
            allowed, forbidden = _policy_sets(
                step_type,
                allow_follow=allow_follow,
                allow_glide=allow_glide,
                allow_teleport=allow_teleport,
                allow_done=allow_done,
            )
            ref_path = _resolve_frame_path(self.analysis_dir, item.get("ref_frame"))
            target_ref_path = _resolve_frame_path(self.analysis_dir, item.get("target_ref_frame"))
            raw_heading = item.get("target_heading_deg")
            target_heading = float(raw_heading) if raw_heading is not None else None
            q_kws = tuple(str(k) for k in (item.get("quest_keywords") or []) if k)
            raw_gate = item.get("exit_gate")
            exit_gate: dict[str, Any] | None = None
            if isinstance(raw_gate, dict):
                exit_gate = dict(raw_gate)
                if "next_video_step_ids" not in exit_gate and exit_gate.get("next"):
                    nxt = exit_gate["next"]
                    exit_gate["next_video_step_ids"] = list(nxt) if isinstance(nxt, list) else [str(nxt)]
            raw_anchor = item.get("start_anchor")
            start_anchor: dict[str, Any] | None = None
            if isinstance(raw_anchor, dict):
                start_anchor = dict(raw_anchor)
            elif isinstance(raw_anchor, str) and raw_anchor.strip():
                start_anchor = {"video_step_id": raw_anchor.strip(), "min_confidence": 0.58, "max_mean_v_delta": 38.0}
            stages.append(
                RouteStage(
                    stage_id=sid,
                    title=title,
                    video_step_ids=vids,
                    instruction=instruction,
                    allowed_actions=allowed,
                    forbidden_actions=forbidden,
                    allow_follow_quest=allow_follow,
                    allow_glide=allow_glide,
                    allow_teleport=allow_teleport,
                    max_walk_mode=max_mode,
                    stop_cue=str(item.get("stop_cue") or "").strip(),
                    reference_frame_path=ref_path,
                    target_heading_deg=target_heading,
                    start_heading_deg=float(item["start_heading_deg"]) if item.get("start_heading_deg") is not None else None,
                    start_heading_min_dist_m=float(item["start_heading_min_dist_m"]) if item.get("start_heading_min_dist_m") is not None else None,
                    step_type=step_type,
                    ref_label=str(item.get("ref_label") or f"{title}参考画面").strip(),
                    exit_gate=exit_gate,
                    start_anchor=start_anchor,
                    quest_keywords=q_kws,
                    interact_keywords=tuple(str(k).strip() for k in (item.get("interact_keywords") or ()) if str(k).strip()),
                    target_ref_path=target_ref_path,
                )
            )
        return stages

    def _build_legacy_stages(self) -> list[RouteStage]:
        steps: dict[str, dict[str, Any]] = {}
        if self.steps_path.is_file():
            for line in self.steps_path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                    if item.get("id"):
                        steps[item["id"]] = item
                except (ValueError, TypeError):
                    continue
        stages: list[RouteStage] = []
        for sid, title, ids, instruction, follow, glide, mode, stop, stype in _DEFS:
            allow_tp = sid == "S8_RETURN_CITY_FINISH"
            allow_done = sid == "S8_RETURN_CITY_FINISH"
            allowed, forbidden = _policy_sets(
                stype,
                allow_follow=follow,
                allow_glide=glide,
                allow_teleport=allow_tp,
                allow_done=allow_done,
            )
            frame_path = None
            for stepid in ids:
                for ef in steps.get(stepid, {}).get("evidence_frames", []):
                    if ef.get("path"):
                        candidate = (self.steps_path.parent / ef["path"]).resolve()
                        if candidate.is_file():
                            frame_path = str(candidate)
                            break
                if frame_path is not None:
                    break
            target_heading = 232.0 if sid == "S1_UPPER_CORRIDOR" else None
            stages.append(
                RouteStage(
                    sid, title, ids, instruction, allowed, forbidden,
                    follow, glide, allow_tp, mode, stop, frame_path, target_heading,
                    step_type=stype, ref_label=f"{title}参考画面",
                )
            )
        return stages

    @property
    def stage(self) -> RouteStage:
        return self.stages[self.stage_index]

    def confirm_green_banner(self, verified: bool) -> bool:
        """Accept independent completion evidence only for the current terminal gate."""
        return (
            verified is True
            and self.stage_index == len(self.stages) - 1
            and (self.stage.exit_gate or {}).get("type") == "green_banner"
        )

    def active_step_window(self) -> tuple[str, ...]:
        """Video step IDs permitted for windowed minimap localization (current + next stage)."""
        if self.fallback_mode:
            return ()
        ids: list[str] = list(self.stage.video_step_ids)
        gate = self.stage.exit_gate or {}
        for nxt in gate.get("next_video_step_ids") or ():
            if nxt not in ids:
                ids.append(str(nxt))
        if self.stage_index + 1 < len(self.stages):
            for nxt in self.stages[self.stage_index + 1].video_step_ids[:2]:
                if nxt not in ids:
                    ids.append(nxt)
        return tuple(ids)

    def get_reference_frame(self, *, guide_loc: dict[str, Any] | None = None) -> tuple[str | None, str]:
        """Return (abs_image_path, label) for Fig 3 visual alignment."""
        if self.fallback_mode:
            return None, ""
        s = self.stage
        # For precision interactions, aiming, building, or landing, always show the exact stage target frame.
        if s.step_type in {"device_aim", "interact", "build_place", "glide"} and s.reference_frame_path:
            return s.reference_frame_path, s.ref_label or f"{s.title}目标参考图"
        # During navigation, prefer the dynamic lookahead trajectory frame if on-track, else stage reference frame.
        if guide_loc and not guide_loc.get("off_track"):
            la = guide_loc.get("lookahead_frame_abs") or guide_loc.get("matched_frame_abs")
            if la and Path(la).is_file():
                return str(la), f"视频攻略前方路径参考({guide_loc.get('step_id', s.stage_id)})"
        if s.reference_frame_path:
            return s.reference_frame_path, s.ref_label or f"{s.title}目标参考图"
        return None, ""

    def set_stage(self, stage_id: str) -> None:
        for i, stage in enumerate(self.stages):
            if stage.stage_id == stage_id:
                self.stage_index = i
                self._on_stage_changed()
                return
        raise ValueError(f"Unknown route stage: {stage_id}")

    def _on_stage_changed(self) -> None:
        self.verification_result = None
        self.optical_verification_required = False
        self.aim_alignment = None
        self._last_known_distance_m: float | None = None
        self._device_aim_steps = 0
        self._device_aim_entered_in_stage = False
        self._beam_ok_confirmed = False
        self._device_aim_dx_hist = []
        self._device_aim_dy_hist = []
        self._aim_off_scene_steps = 0
        self._aim_search_idx = 0
        self._off_track_steps = 0
        self._combat_seen_in_stage = False
        self._start_anchor_verified = False
        self._start_anchor_mismatch = False
        self._layer_mismatch_steps = 0
        self._consecutive_layer_cue_steps = 0
        self._consecutive_cliff_blocks = 0
        self._last_cliff_turn_sign = None
        self._last_walk_distance_m = None
        self._walk_stall_steps = 0
        self._last_action_was_walk = False
        self._prev_walk_minimap = None
        self._anchor_minimap = None
        self._pocket_stuck_walks = 0
        self._pocket_stuck_steps = 0
        self._recovery_teleports_in_stage = 0
        self._post_teleport_grace_steps = 0
        self._stage_enter_step = self._step_counter
        if self.guide_tracker is not None and self.stage.video_step_ids:
            try:
                self.guide_tracker.set_stage_hint(self.stage.video_step_ids[0])
            except ValueError:
                pass

    def _advance(self, idx: int) -> None:
        new_index = max(self.stage_index, min(idx, len(self.stages) - 1))
        if new_index != self.stage_index:
            self.stage_index = new_index
            self._on_stage_changed()

    def _check_start_anchor(self, guide_loc: dict[str, Any] | None) -> None:
        anchor = self.stage.start_anchor
        if not anchor or self._start_anchor_verified or not guide_loc:
            return
        conf = float(guide_loc.get("confidence") or 0.0)
        min_conf = float(anchor.get("min_confidence", 0.58))
        expected_sid = anchor.get("video_step_id")
        mean_v_delta = abs(float(guide_loc.get("mean_v", 0.0)) - float(guide_loc.get("ref_mean_v", guide_loc.get("mean_v", 0.0))))
        max_delta = float(anchor.get("max_mean_v_delta", 38.0))
        sid_ok = (not expected_sid) or (guide_loc.get("step_id") == expected_sid) or (guide_loc.get("step_id") in self.stage.video_step_ids)
        if sid_ok and conf >= min_conf and mean_v_delta <= max_delta and not guide_loc.get("off_track"):
            self._start_anchor_verified = True
            self._start_anchor_mismatch = False
        else:
            self._start_anchor_mismatch = True

    def _check_exit_gate(
        self,
        *,
        decision: dict[str, Any],
        state: str | None,
        guide_loc: dict[str, Any] | None,
        quest_text: str,
        hud: dict[str, Any] | None,
    ) -> bool:
        gate = self.stage.exit_gate
        if not gate or self.stage_index + 1 >= len(self.stages):
            return False
        gtype = str(gate.get("type") or "").strip().lower()
        next_sids = tuple(gate.get("next_video_step_ids") or ())
        min_conf = float(gate.get("min_confidence", 0.62))
        loc_sid = (guide_loc or {}).get("step_id")
        loc_conf = float((guide_loc or {}).get("confidence") or 0.0)

        next_stage = self.stages[self.stage_index + 1]
        if gtype == "device_aim_enter":
            return state == "device_aim"
        if gtype == "f_prompt":
            if next_stage.step_type == "device_aim":
                return state == "device_aim"
            if not (hud and hud.get("f_prompt_visible") is True):
                return False
            req_kws = tuple(gate.get("interact_keywords") or self.stage.interact_keywords)
            if req_kws:
                f_text = str((hud or {}).get("f_prompt_text") or "").strip()
                return any(kw in f_text for kw in req_kws)
            return True
        if gtype == "f_prompt_or_minimap":
            if state == "device_aim":
                return True
            # Never advance into a device_aim stage via arbitrary F or minimap similarity alone.
            if next_stage.step_type == "device_aim":
                return False
            if hud and hud.get("f_prompt_visible") is True and (not next_sids or loc_sid in self.stage.video_step_ids or loc_sid in next_sids):
                req_kws = tuple(gate.get("interact_keywords") or self.stage.interact_keywords)
                if req_kws:
                    f_text = str((hud or {}).get("f_prompt_text") or "").strip()
                    if any(kw in f_text for kw in req_kws):
                        return True
                else:
                    return True
            return bool(next_sids and loc_sid in next_sids and loc_conf >= min_conf)
        if gtype == "beam_reflected":
            if not self._device_aim_entered_in_stage:
                return False
            if self.optical_verification_required:
                result = self.verification_result
                return bool(result is not None and getattr(result, "state", None) == "pass" and state == "on_ground")
            return bool(self._beam_ok_confirmed and state == "on_ground")
        if gtype == "hud_return":
            return self._prev_pstate == "device_aim" and state == "on_ground"
        if gtype == "minimap_anchor":
            return bool(next_sids and loc_sid in next_sids and loc_conf >= min_conf and not (guide_loc or {}).get("off_track"))
        if gtype == "quest_text":
            kws = gate.get("quest_keywords") or ()
            return any(kw in quest_text for kw in kws if kw)
        if gtype == "combat_end":
            kws = gate.get("quest_keywords") or ()
            if kws and any(kw in quest_text for kw in kws if kw):
                return True
            return bool(next_sids and loc_sid in next_sids and loc_conf >= min_conf)
        return False

    @staticmethod
    def _minimap_shift_px(prev_gray: Any, curr_gray: Any) -> tuple[float, float] | None:
        if prev_gray is None or curr_gray is None:
            return None
        try:
            dx, dy, resp = estimate_minimap_shift(prev_gray, curr_gray)
            return math.hypot(float(dx), float(dy)), float(resp)
        except Exception:
            return None

    _UNFINISHED_AIM_TOKENS = ("需微调", "继续微调", "未命中", "未对准", "未连通", "还没", "尚未", "仍偏")
    _OFF_SCENE_SWEEP_PATTERN = (
        (-350, 300),
        (-400, 200),
        (-400, 0),
        (400, 200),
        (400, 0),
        (-350, -150),
    )

    @classmethod
    def _beam_ok_visually_valid(
        cls,
        meta: dict[str, Any] | None,
        aim_scene: dict[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        m = meta or {}
        if m.get("beam_ok") is not True:
            return False, "beam_ok!=true"
        thought = str(m.get("thought") or "")
        for tok in cls._UNFINISHED_AIM_TOKENS:
            if tok in thought:
                return False, f"thought语义冲突({tok})"
        if isinstance(aim_scene, dict) and aim_scene.get("ref_checked"):
            if aim_scene.get("scene_matched") is not True:
                return (
                    False,
                    f"场景未匹配图3(hist={aim_scene.get('hist_sim')},dark={aim_scene.get('dark_ratio')})",
                )
        return True, None

    def update_state(
        self,
        *,
        decision: dict[str, Any],
        pstate: Any,
        guide_loc: dict[str, Any] | None = None,
        quest_text: str | None = None,
        distance_m: float | None = None,
        hud: dict[str, Any] | None = None,
        minimap_gray: Any = None,
        aim_scene: dict[str, Any] | None = None,
        verification_result: Any = None,
        aim_alignment: Any = None,
    ) -> RouteStage:
        self.distance_m = distance_m
        if distance_m is not None:
            self._last_known_distance_m = float(distance_m)
        elif bool((guide_loc or {}).get("in_quest_ring")):
            self._last_known_distance_m = None
        if aim_alignment is not None:
            self.aim_alignment = aim_alignment
        elif (pstate.get("state") if isinstance(pstate, dict) else getattr(pstate, "state", None)) != "device_aim":
            self.aim_alignment = None
        if verification_result is not None:
            self.optical_verification_required = True
            self.verification_result = verification_result
        if self.optical_verification_required and self.verification_result is not None:
            if getattr(self.verification_result, "state", None) != "pass":
                self._beam_ok_confirmed = False
        state = pstate.get("state") if isinstance(pstate, dict) else getattr(pstate, "state", None)
        was_walk = self._last_action_was_walk
        if was_walk and (distance_m is not None or minimap_gray is not None):
            dist_known = distance_m is not None and self._last_walk_distance_m is not None
            dist_stalled = dist_known and abs(distance_m - self._last_walk_distance_m) <= 0.5
            mm_shift = (
                self._minimap_shift_px(self._prev_walk_minimap, minimap_gray)
                if (minimap_gray is not None and self._prev_walk_minimap is not None)
                else None
            )
            mm_moved = mm_shift is not None and mm_shift[0] >= 1.0
            mm_known = mm_shift is not None and mm_shift[1] >= 0.70
            mm_stalled = mm_known and mm_shift[0] < 0.5
            if mm_moved:
                self._walk_stall_steps = 0
                self._prev_walk_minimap = minimap_gray
            elif dist_stalled or (not dist_known and mm_stalled):
                self._walk_stall_steps += 1
            elif dist_known or mm_known:
                self._walk_stall_steps = 0
                if minimap_gray is not None:
                    self._prev_walk_minimap = minimap_gray
            if distance_m is not None:
                self._last_walk_distance_m = distance_m
            if self._prev_walk_minimap is None and minimap_gray is not None:
                self._prev_walk_minimap = minimap_gray
            self._last_action_was_walk = False
        elif not was_walk and minimap_gray is not None:
            self._prev_walk_minimap = minimap_gray
        if (
            minimap_gray is not None
            and state == "on_ground"
            and self.stage.step_type == "navigate"
            and not (hud or {}).get("f_prompt_visible")
        ):
            if self._post_teleport_grace_steps > 0:
                self._anchor_minimap = minimap_gray
                self._pocket_stuck_walks = 0
                self._pocket_stuck_steps = 0
            elif self._anchor_minimap is None:
                self._anchor_minimap = minimap_gray
            else:
                anchor = self._minimap_shift_px(self._anchor_minimap, minimap_gray)
                if anchor is not None:
                    if anchor[0] >= 1.0:
                        self._anchor_minimap = minimap_gray
                        self._pocket_stuck_walks = 0
                        self._pocket_stuck_steps = 0
                    elif anchor[1] >= 0.65:
                        self._pocket_stuck_steps += 1
                        if was_walk:
                            self._pocket_stuck_walks += 1
        if self.fallback_mode:
            return self.stage
        q = quest_text or ""
        if state == "device_aim":
            self._device_aim_entered_in_stage = True
            valid_beam, _ = self._beam_ok_visually_valid(decision, aim_scene)
            if valid_beam:
                self._beam_ok_confirmed = True
            if isinstance(aim_scene, dict) and aim_scene.get("ref_checked"):
                if aim_scene.get("scene_matched") is False:
                    self._aim_off_scene_steps += 1
                else:
                    self._aim_off_scene_steps = 0
                    if not self._aim_dither_active:
                        self._aim_search_idx = 0
        thought_txt = str(decision.get("thought") or "")
        layer_cue = ("其它地图层级" in q or "其他地图层级" in q or "其它地图层级" in thought_txt or "其他地图层级" in thought_txt)
        if layer_cue:
            self._consecutive_layer_cue_steps += 1
        else:
            self._consecutive_layer_cue_steps = 0
        corroborated_stuck = bool(
            (guide_loc or {}).get("off_track")
            or self._consecutive_cliff_blocks >= 2
            or self._ledge_recovery_pending
            or self._recent_climbing_steps >= 2
            or self._consecutive_layer_cue_steps >= 6
        )
        if layer_cue and corroborated_stuck:
            self._layer_mismatch_steps += 1
        elif not layer_cue:
            self._layer_mismatch_steps = 0

        self._check_start_anchor(guide_loc)

        # Track consecutive off-track readings (only when minimap localization ran).
        if guide_loc is not None:
            if guide_loc.get("off_track"):
                self._off_track_steps += 1
            else:
                self._off_track_steps = 0

        if self.data_driven:
            # 1. Quest-keyword jump only to matching future stage (e.g. combat / prism / city).
            for i in range(self.stage_index + 1, len(self.stages)):
                kws = self.stages[i].quest_keywords
                if kws and any(kw in q for kw in kws):
                    self._advance(i)
                    break
            # 2. Strict per-step exit gate progression (one atomic step at a time).
            if self._check_exit_gate(decision=decision, state=state, guide_loc=guide_loc, quest_text=q, hud=hud):
                self._advance(self.stage_index + 1)
        else:
            if "树妖" in q or "守卫" in q:
                self._advance(4)
            if "棱晶" in q or "圣物" in q:
                self._advance(5)
            if "离开遗迹" in q or "水流" in q:
                self._advance(6)
            if "新基捷城" in q:
                self._advance(7)
            if guide_loc and float(guide_loc.get("confidence", 0) or 0) >= 0.62 and not guide_loc.get("off_track"):
                sid = guide_loc.get("step_id")
                for i, s in enumerate(self.stages):
                    if sid in s.video_step_ids:
                        self._advance(i)
                        break

        self._device_aim_active = state == "device_aim" and (
            self.stage.step_type in {"device_aim", "build_place"} or (not self.data_driven and self.stage_index in (2, 3))
        )
        self._prev_pstate = state
        return self.stage

    def record_exec_result(self, exec_result: dict[str, Any] | None, *, pstate: dict[str, Any] | None = None) -> None:
        self._step_counter += 1
        result = exec_result or {}
        action = result.get("action") or {}
        kind = action.get("kind")
        cur_pstate = pstate.get("state") if isinstance(pstate, dict) else None
        if cur_pstate == "device_aim":
            self._device_aim_steps += 1
            if kind == "look" and result.get("ok"):
                self._device_aim_dx_hist.append(int(action.get("dx", 0)))
                self._device_aim_dx_hist = self._device_aim_dx_hist[-10:]
                self._device_aim_dy_hist.append(int(action.get("dy", 0)))
                self._device_aim_dy_hist = self._device_aim_dy_hist[-10:]
        elif cur_pstate == "on_ground":
            self._device_aim_steps = 0
            self._device_aim_dx_hist = []
            self._device_aim_dy_hist = []
            self._aim_off_scene_steps = 0
            self._aim_search_idx = 0
            self._aim_dither_active = False
        if result.get("reason") == "ledge_ahead":
            self._ledge_recovery_pending = True
        elif kind in {"turn", "look"} or (result.get("ok") and kind != "walk"):
            self._ledge_recovery_pending = False
        if cur_pstate == "climbing":
            self._recent_climbing_steps += 1
        if result.get("ok") and kind in {"walk", "follow_quest", "jump_glide", "glide_steer", "combat_round", "teleport_waypoint"}:
            self._blocked_f_count = 0
            self._consecutive_cliff_blocks = 0
            self._last_cliff_turn_sign = None
            if self._off_track_steps == 0:
                self._layer_mismatch_steps = 0
        if kind == "combat_round" and result.get("ok"):
            self._combat_seen_in_stage = True
        if kind == "turn" and result.get("ok"):
            self._camera_aligned_after_turn = True
        elif kind in {"walk", "jump_glide", "glide_steer", "teleport_waypoint"}:
            self._camera_aligned_after_turn = False
        if self._post_teleport_grace_steps > 0:
            self._post_teleport_grace_steps -= 1
        if result.get("ok"):
            if kind == "walk":
                # 60ms micro-taps move ~0.15m (<0.1px on minimap) and must not count as stalled strides.
                self._last_action_was_walk = str(action.get("mode") or "short") != "tap"
            else:
                self._last_action_was_walk = False
                self._walk_stall_steps = 0
            if kind in {"turn", "look"} and cur_pstate != "device_aim":
                self._consecutive_turns += 1
            elif kind in {"walk", "jump_glide", "key_tap", "teleport_waypoint"}:
                self._consecutive_turns = 0
        if kind == "teleport_waypoint" and result.get("ok"):
            self._recent_climbing_steps = 0
            self._ledge_recovery_pending = False
            self._off_track_steps = 0
            self._start_anchor_mismatch = False
            self._layer_mismatch_steps = 0
            self._consecutive_layer_cue_steps = 0
            self._consecutive_cliff_blocks = 0
            self._last_cliff_turn_sign = None
            self._last_walk_distance_m = None
            self._walk_stall_steps = 0
            self._last_action_was_walk = False
            self._prev_walk_minimap = None
            self._anchor_minimap = None
            self._pocket_stuck_walks = 0
            self._pocket_stuck_steps = 0
            self._recovery_teleports_in_stage += 1
            self._post_teleport_grace_steps = 5
            self._stage_enter_step = self._step_counter

    def _override(self, action: dict[str, Any], reason: str) -> tuple[dict[str, Any], str]:
        self.last_override = reason
        return action, reason

    def _effective_target_heading(self, guide_loc: dict[str, Any] | None) -> float | None:
        if self.stage.start_heading_deg is not None and self.stage.start_heading_min_dist_m is not None:
            in_dist_band = self.distance_m is not None and self.distance_m >= self.stage.start_heading_min_dist_m
            in_opening_window = (
                self.distance_m is None
                and not bool((guide_loc or {}).get("in_quest_ring"))
                and ((self._step_counter - self._stage_enter_step) < 5 or self._post_teleport_grace_steps > 0)
            )
            if in_dist_band or in_opening_window:
                return float(self.stage.start_heading_deg)
        if guide_loc and guide_loc.get("target_heading_deg") is not None and not guide_loc.get("off_track"):
            return float(guide_loc["target_heading_deg"])
        target = self.stage.target_heading_deg
        if self.stage.stage_id == "S1_UPPER_CORRIDOR" and self.distance_m is not None and self.distance_m < 30:
            target = 215.0
        return target

    def _recovery_teleport_unlocked(self) -> bool:
        if self.stage.allow_teleport:
            return True
        if self.stage.stage_id == "S1_UPPER_CORRIDOR" and (
            self._recent_climbing_steps >= 3
            or self._blocked_f_count >= 3
            or self._pocket_stuck_walks >= 4
            or self._pocket_stuck_steps >= 12
        ):
            return True
        if self.data_driven and self.stage.step_type == "navigate" and (
            self._recent_climbing_steps >= 3
            or self._blocked_f_count >= 3
            or self._off_track_steps >= 4
            or self._layer_mismatch_steps >= 3
            or self._consecutive_cliff_blocks >= 4
            or self._pocket_stuck_walks >= 8
            or self._pocket_stuck_steps >= 24
            or (self._step_counter - self._stage_enter_step) >= 60
        ):
            return True
        return False

    def _cliff_avoid_action(self, safety: dict[str, Any]) -> dict[str, Any]:
        side = safety.get("safe_side")
        if self._last_cliff_turn_sign is not None and self._consecutive_cliff_blocks >= 1:
            return {"kind": "turn", "deg": 45.0 * self._last_cliff_turn_sign}
        if side in {"left", "right"}:
            sign = -1.0 if side == "left" else 1.0
            self._last_cliff_turn_sign = sign
            return {"kind": "turn", "deg": 45.0 * sign}
        return {"kind": "look", "dx": 0, "dy": 150}

    def enforce_decision(
        self,
        decision: dict[str, Any],
        *,
        pstate: Any,
        ground_safety: dict[str, Any] | None,
        guide_loc: dict[str, Any] | None = None,
        hud: dict[str, Any] | None = None,
        decision_meta: dict[str, Any] | None = None,
        aim_scene: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        action = dict(decision)
        kind = action.get("kind")
        state = pstate.get("state") if isinstance(pstate, dict) else getattr(pstate, "state", None)
        physical_state = pstate.get("physical_state", state) if isinstance(pstate, dict) else getattr(pstate, "physical_state", state)
        gliding = is_gliding_state(pstate)
        safety = ground_safety or {}
        stage = self.stage
        meta = decision_meta or {}
        # Read-only retrieval is handled outside the actuator in every stage.
        if kind == "kb_search":
            return action, None
        if kind == "done":
            # Only the caller of confirm_green_banner can attest to independent evidence.
            return self._override({"kind": "wait", "ms": 350}, "终局门控：模型提议不能确认任务完成，等待独立横幅验收")
        protected_specials = {"glide_cancel_land", "climb_control"}
        blocked_states = {"ui_or_cutscene", "dialog_or_confirm", "map", "device_aim"}
        if kind in protected_specials and (state in blocked_states or physical_state in blocked_states):
            return self._override({"kind": "wait", "ms": 350},
                                  f"状态门控：{physical_state or state} 下禁止执行特技原语")
        if kind == "glide_cancel_land" and not gliding:
            return self._override({"kind": "wait", "ms": 250}, "状态门控：仅确认滑翔时允许收伞/下落着陆")
        if kind == "climb_control" and state != "climbing" and physical_state != "climbing":
            return self._override({"kind": "wait", "ms": 250}, "状态门控：仅确认攀爬时允许攀爬/脱攀")

        if kind == "align_quest" and not stage.allow_follow_quest:
            side = safety.get("safe_side")
            replacement = {"kind": "turn", "deg": -45.0 if side == "left" else 45.0} if side in {"left", "right"} else {"kind": "look", "dx": -180, "dy": 0}
            return self._override(replacement, "路线锁拦截：当前阶段禁止align_quest对准跨断崖任务标，请按视频攻略视觉地标转向")

        if state == "on_ground" and kind == "key_tap" and str(action.get("key", "")).lower() == "f":
            gate_type = (stage.exit_gate or {}).get("type")
            if (
                self.data_driven
                and stage.step_type == "navigate"
                and not stage.interact_keywords
                and gate_type not in {"device_aim_enter", "interact", "dialog"}
            ):
                return self._override(
                    {"kind": "turn", "deg": -60.0},
                    "阶段导航拦截：本阶段为纯导航阶段（无交互目标），禁止重复按F进入已解机关，转向离开",
                )
            if hud is not None and hud.get("f_prompt_visible") is False:
                self._blocked_f_count += 1
                return self._override({"kind": "turn", "deg": 45.0}, "交互拦截：当前画面无[F]交互提示（左下Enter是聊天框，装饰蓝晶不可交互），请转向寻找正确路线或真正机关")
            if stage.interact_keywords and hud is not None:
                f_text = str(hud.get("f_prompt_text") or "").strip()
                if not any(kw in f_text for kw in stage.interact_keywords):
                    self._blocked_f_count += 1
                    walkable = safety.get("walkable") is True and safety.get("risk_level") != "danger"
                    replacement = (
                        {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False}
                        if walkable
                        else {"kind": "turn", "deg": 30.0}
                    )
                    return self._override(
                        replacement,
                        f"交互语义拦截：当前[F]提示为「{f_text or '未识别'}」，与本阶段目标交互({'/'.join(stage.interact_keywords)})不符，跳过杂项/调查点继续导航",
                    )

        if state == "on_ground" and kind == "look" and (meta.get("state") == "device" or meta.get("beam_ok") is not None):
            walkable = safety.get("walkable") is True and safety.get("risk_level") != "danger"
            replacement = (
                {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False}
                if walkable
                else {"kind": "turn", "deg": 30.0}
            )
            return self._override(
                replacement,
                "状态纠偏：当前处于大世界地面(on_ground)而非机关瞄准视角，禁止把普通相机当作光束微调，请继续寻找目标机关[F]交互",
            )

        if gliding:
            # Ground-only recovery state is stale once the character is confirmed airborne.
            self._ledge_recovery_pending = False
            if kind == "walk":
                keys = [str(k).lower() for k in action.get("keys", ["w"]) if str(k).lower() in {"w", "a", "s", "d"}]
                return self._override({"kind": "glide_steer", "keys": keys or ["w"],
                    "duration_ms": min(1200, max(200, int(action.get("duration_ms", 300)))), "dx": 0},
                    "滑翔态忽略地面断层恢复锁，并将步行转换为空中控制")

        if self._ledge_recovery_pending and kind == "walk" and action.get("mode") != "tap":
            replacement = self._cliff_avoid_action(safety)
            self._consecutive_cliff_blocks += 1
            self._ledge_recovery_pending = False
            return self._override(replacement, "断层恢复锁：上一步触发ledge_ahead，本步必须先转向避开断层，禁止继续直行")

        if state == "climbing" and kind in {"walk", "jump_glide", "glide_steer", "follow_quest"}:
            return self._override({"kind": "key_tap", "key": "x", "hold_ms": 80}, "攀爬状态禁止移动指令，先脱攀")

        if state == "ui_or_cutscene" and kind in {"walk", "jump_glide", "glide_steer", "follow_quest"}:
            return self._override({"kind": "wait", "ms": 350}, "状态门控拦截：当前处于界面/过场态(ui_or_cutscene)，禁止盲目移动")

        if state == "device_aim":
            if self.data_driven and stage.step_type != "device_aim":
                return self._override(
                    {"kind": "key_tap", "key": "space", "hold_ms": 1000},
                    "非瞄准阶段误入机关视角，立即长按Space退出",
                )
            if not (kind == "look" or (kind == "key_tap" and str(action.get("key", "")).lower() == "space") or kind == "wait"):
                return self._override({"kind": "key_tap", "key": "space", "hold_ms": 1000}, "瞄准状态仅允许look、Space退出或wait")
            if self.optical_verification_required and stage.step_type == "device_aim" and (stage.exit_gate or {}).get("type") == "beam_reflected":
                result = self.verification_result
                vstate = getattr(result, "state", None) if result is not None else None
                vreasons = tuple(getattr(result, "reasons", ()) or ()) if result is not None else ()
                if vstate == "pass":
                    if not (kind == "key_tap" and str(action.get("key", "")).lower() == "space"):
                        return self._override(
                            {"kind": "key_tap", "key": "space", "hold_ms": 1000},
                            "独立光学验收已连续通过(pass)，立即长按Space退出机关视角",
                        )
                    return action, None
                elif vstate == "unknown" and "insufficient_consecutive_frames" in vreasons:
                    return self._override(
                        {"kind": "wait", "ms": 350},
                        "独立光学验收检测到折射候选帧，保持镜头静止等待连续帧确认",
                    )
                align = self.aim_alignment
                if align is not None and getattr(align, "scene_matched", False):
                    s_act = getattr(align, "suggested_action", None)
                    dx_n = getattr(align, "dx_norm", None)
                    dy_n = getattr(align, "dy_norm", None)
                    in_dither_band = (
                        dx_n is not None
                        and dy_n is not None
                        and abs(float(dx_n)) < 0.09
                        and abs(float(dy_n)) < 0.09
                    )
                    if s_act == "hold":
                        self._aim_dither_active = True
                    elif not in_dither_band:
                        self._aim_dither_active = False
                    if s_act == "nudge_look" and dx_n is not None and dy_n is not None and not self._aim_dither_active:
                        servo_dx = max(-180, min(180, int(round(900.0 * float(dx_n)))))
                        servo_dy = max(-180, min(180, int(round(900.0 * float(dy_n)))))
                        if abs(servo_dx) >= 8 or abs(servo_dy) >= 8:
                            return self._override(
                                {"kind": "look", "dx": servo_dx, "dy": servo_dy},
                                f"视觉伺服闭环对齐(conf={getattr(align, 'confidence', 0.0):.2f},dx_n={dx_n:+.3f},dy_n={dy_n:+.3f})",
                            )
                    elif s_act == "hold" or self._aim_dither_active:
                        # 2D fine spiral sweep around aligned reference without getting pulled back by tight nudge_look deadband
                        dither = (
                            (-12, 0), (-12, 0), (0, -12), (12, 0), (12, 0), (12, 0),
                            (0, 12), (0, 12), (-12, 0), (-12, 0), (-12, 0), (-12, 0),
                            (0, -12), (0, -12), (12, 0), (12, 0),
                        )
                        d_dx, d_dy = dither[self._aim_search_idx % len(dither)]
                        self._aim_search_idx += 1
                        return self._override(
                            {"kind": "look", "dx": d_dx, "dy": d_dy},
                            f"视觉伺服已对准目标视野，微幅2D锁晶石(dx={d_dx:+d},dy={d_dy:+d})",
                        )
                elif align is not None and getattr(align, "suggested_action", None) == "reacquire":
                    self._aim_dither_active = False
                    reacq = ((0, -160), (0, -160), (0, -160), (0, 160), (-160, 0), (160, 0), (0, 160))
                    r_dx, r_dy = reacq[self._aim_search_idx % len(reacq)]
                    self._aim_search_idx += 1
                    return self._override(
                        {"kind": "look", "dx": r_dx, "dy": r_dy},
                        f"视觉伺服重定位(reacquire,conf={getattr(align, 'confidence', 0.0):.2f})，扫视(dx={r_dx:+d},dy={r_dy:+d})回目标捕获域",
                    )
            off_scene = isinstance(aim_scene, dict) and aim_scene.get("ref_checked") and aim_scene.get("scene_matched") is False
            # Gate premature/hallucinated Space exit on data-driven device_aim stages until beam_ok is visually & semantically valid.
            if (
                kind == "key_tap"
                and str(action.get("key", "")).lower() == "space"
                and stage.step_type == "device_aim"
                and (stage.exit_gate or {}).get("type") == "beam_reflected"
            ):
                if self.optical_verification_required:
                    result = self.verification_result
                    valid_beam = result is not None and getattr(result, "state", None) == "pass"
                    invalid_reason = None if valid_beam else "independent optical verification is not pass"
                else:
                    valid_beam, invalid_reason = self._beam_ok_visually_valid(meta, aim_scene)
                if not valid_beam and (self.optical_verification_required or self._device_aim_steps < 20):
                    if off_scene:
                        sw_dx, sw_dy = self._OFF_SCENE_SWEEP_PATTERN[self._aim_search_idx % len(self._OFF_SCENE_SWEEP_PATTERN)]
                        self._aim_search_idx += 1
                        return self._override(
                            {"kind": "look", "dx": sw_dx, "dy": sw_dy},
                            f"机关验收门控({invalid_reason})：当前画面未对准图3场景，禁止按Space退出，先扫视(dx={sw_dx:+d},dy={sw_dy:+d})找回开阔视野",
                        )
                    fine_pattern = ((-35, -35), (0, -40), (35, -35), (-45, 0), (45, 0), (0, 35))
                    f_dx, f_dy = fine_pattern[self._aim_search_idx % len(fine_pattern)]
                    self._aim_search_idx += 1
                    return self._override(
                        {"kind": "look", "dx": f_dx, "dy": f_dy},
                        f"机关验收门控({invalid_reason})：尚未确认光束命中并折射，禁止提前按Space退出，自动2D微调(dx={f_dx:+d},dy={f_dy:+d})对准晶石",
                    )
            if kind == "look":
                dx = int(action.get("dx", 0))
                dy = int(action.get("dy", 0))
                if off_scene:
                    dark_occluded = (
                        float(aim_scene.get("dark_ratio") or 0.0) - float(aim_scene.get("ref_dark_ratio") or 0.0)
                    ) > 0.25
                    pushing_into_ceiling = dark_occluded and dy < 0 and self._aim_off_scene_steps >= 2
                    if pushing_into_ceiling or self._aim_off_scene_steps >= 4:
                        sw_dx, sw_dy = self._OFF_SCENE_SWEEP_PATTERN[self._aim_search_idx % len(self._OFF_SCENE_SWEEP_PATTERN)]
                        self._aim_search_idx += 1
                        self._aim_off_scene_steps = 0
                        self._device_aim_dx_hist.clear()
                        self._device_aim_dy_hist.clear()
                        return self._override(
                            {"kind": "look", "dx": sw_dx, "dy": sw_dy},
                            f"机关视野找回：画面未匹配图3(hist={aim_scene.get('hist_sim')},dark={aim_scene.get('dark_ratio')})，自动执行扫视(dx={sw_dx:+d},dy={sw_dy:+d})脱离岩壁找回目标",
                        )
                in_open_scene = isinstance(aim_scene, dict) and aim_scene.get("ref_checked") and aim_scene.get("scene_matched") is True
                sat_window = 10 if in_open_scene else 5
                sat_dx_pos = len(self._device_aim_dx_hist) >= sat_window and all(v > 0 for v in self._device_aim_dx_hist[-sat_window:]) and dx > 0
                sat_dx_neg = len(self._device_aim_dx_hist) >= sat_window and all(v < 0 for v in self._device_aim_dx_hist[-sat_window:]) and dx < 0
                sat_dy_neg = len(self._device_aim_dy_hist) >= sat_window and all(v < 0 for v in self._device_aim_dy_hist[-sat_window:]) and dy < 0
                sat_dy_pos = len(self._device_aim_dy_hist) >= sat_window and all(v > 0 for v in self._device_aim_dy_hist[-sat_window:]) and dy > 0
                if sat_dx_pos or sat_dx_neg or sat_dy_neg or sat_dy_pos:
                    if in_open_scene:
                        sweep_dx = -45 if sat_dx_pos else (45 if sat_dx_neg else (-45 if (self._aim_search_idx % 2 == 0) else 45))
                        sweep_dy = 40 if sat_dy_neg else (-40 if sat_dy_pos else 0)
                        self._aim_search_idx += 1
                    else:
                        sweep_dx = -350 if sat_dx_pos else (350 if sat_dx_neg else dx)
                        sweep_dy = 250 if sat_dy_neg else (-250 if sat_dy_pos else dy)
                    self._device_aim_dx_hist.clear()
                    self._device_aim_dy_hist.clear()
                    return self._override(
                        {"kind": "look", "dx": sweep_dx, "dy": sweep_dy},
                        f"机关瞄准饱和拉回：已连续{sat_window}步同向微调未命中，自动调整(dx={sweep_dx:+d},dy={sweep_dy:+d})重新搜索目标",
                    )
            return action, None

        if gliding:
            if kind == "walk":
                keys = [str(k).lower() for k in action.get("keys", ["w"]) if str(k).lower() in {"w", "a", "s", "d"}]
                return self._override({"kind": "glide_steer", "keys": keys or ["w"],
                    "duration_ms": min(1200, max(200, int(action.get("duration_ms", 300)))), "dx": 0},
                    "滑翔态地面步行改为空中姿态控制；不应用地面安全评估")
            if kind in {"glide_steer", "glide_cancel_land"}:
                return action, None

        if kind == "key_tap" and str(action.get("key", "")).lower() == "space":
            hold_ms = int(action.get("hold_ms") or action.get("duration_ms") or action.get("ms") or 0)
            if state == "ui_or_cutscene" or hold_ms >= 400:
                return self._override(
                    {"kind": "wait", "ms": 400 if state == "ui_or_cutscene" else 250},
                    "状态门控拦截：当前非机关瞄准视角，禁止在界面态或地面长按 Space",
                )

        if kind == "teleport_waypoint" and self._recovery_teleport_unlocked():
            return action, None

        _eff_d = self.distance_m if self.distance_m is not None else (
            None if bool((guide_loc or {}).get("in_quest_ring")) else self._last_known_distance_m
        )
        _pocket_limit = (
            12
            if (
                stage.start_heading_deg is not None
                and stage.start_heading_min_dist_m is not None
                and _eff_d is not None
                and _eff_d >= stage.start_heading_min_dist_m
            )
            else 6
        )
        if (
            stage.step_type == "navigate"
            and state == "on_ground"
            and not (hud or {}).get("f_prompt_visible")
            and self._post_teleport_grace_steps == 0
            and self._pocket_stuck_walks >= _pocket_limit
            and kind != "teleport_waypoint"
        ):
            stuck_walks = self._pocket_stuck_walks
            # Reset immediately so downstream teleport cooldown never causes per-step override spam.
            self._pocket_stuck_walks = 0
            self._pocket_stuck_steps = 0
            self._anchor_minimap = None
            self._post_teleport_grace_steps = 5
            return self._override(
                {"kind": "teleport_waypoint", "target": "nearest_quest"},
                f"原地卡死脱困：已连续{stuck_walks}次移动但小地图位移不足1.5px，自动传送回任务锚点重走",
            )

        if kind == "follow_quest" and not stage.allow_follow_quest:
            reason = "路线锁拦截：当前阶段禁止盲目follow_quest，必须严格按视频攻略路线行进"
            if safety.get("risk_level") == "danger" or safety.get("walkable") is False:
                return self._override({"kind": "turn", "deg": -35.0}, reason)
            return self._override({"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False}, reason)

        if kind in {"jump_glide", "glide_steer"} and state != "gliding" and not stage.allow_glide:
            return self._override({"kind": "look", "dx": 0, "dy": 150}, "路线锁拦截：当前攻略阶段禁止跳崖/滑翔")

        if kind == "walk":
            if ground_safety is None:
                return self._override({"kind": "wait", "ms": 250}, "安全上下文缺失：无有效地面安全评估，禁止常规移动")
            mode = action.get("mode", "short")
            keys = [str(k).lower() for k in (action.get("keys") or ["w"])]
            if (safety.get("risk_level") == "danger" or safety.get("walkable") is False) and mode != "tap":
                replacement = self._cliff_avoid_action(safety)
                self._consecutive_cliff_blocks += 1
                return self._override(replacement, f"断层安全拦截：前方不可通行({safety.get('hazard') or '未知障碍'})，禁止直行")
            stall_threshold = 2 if self.distance_m is not None else 3
            if self._walk_stall_steps >= stall_threshold and set(keys) == {"w"}:
                safe_side = safety.get("safe_side")
                heading = guide_loc.get("heading_deg") if guide_loc else None
                target = self._effective_target_heading(guide_loc)
                aligned = (
                    heading is not None
                    and target is not None
                    and abs(shortest_turn_deg(float(heading), target)) <= 25.0
                )
                mag = 60.0 if aligned else 30.0
                turn_deg = mag if safe_side == "right" else -mag
                return self._override(
                    {"kind": "turn", "deg": turn_deg},
                    f"受阻绕行拦截：连续{self._walk_stall_steps}步直行无位移，先转向{turn_deg:+.0f}°观察安全侧绕开障碍",
                )
            order = {"tap": 0, "short": 1, "long": 2}
            has_lateral = any(k in {"a", "d"} for k in keys)
            safe_side = safety.get("safe_side")
            left_sim = safety.get("left_sim")
            right_sim = safety.get("right_sim")
            right_unsupported = "d" in keys and (
                safe_side == "left" or (right_sim is not None and float(right_sim) < 0.45)
            )
            left_unsupported = "a" in keys and (
                safe_side == "right" or (left_sim is not None and float(left_sim) < 0.45)
            )
            if right_unsupported or left_unsupported:
                turn_deg = -30.0 if right_unsupported else 30.0
                return self._override(
                    {"kind": "turn", "deg": turn_deg},
                    f"侧移方向安全拦截：目标侧支撑不足(safe_side={safe_side}, left={left_sim}, right={right_sim})，禁止向边缘侧移，先转向{turn_deg:+.0f}°确认",
                )
            unverified_heading = self._camera_aligned_after_turn or (
                guide_loc is not None and guide_loc.get("heading_deg") is None
            )
            low_hp = bool((hud or {}).get("low_hp")) or (
                (hud or {}).get("hp_ratio") is not None and float((hud or {})["hp_ratio"]) <= 0.45
            )
            if has_lateral:
                if safety.get("risk_level") == "caution":
                    mode = "tap"
                elif mode == "long":
                    mode = "short"
            if (safety.get("risk_level") == "caution" or safety.get("safe_for_long") is False or low_hp) and mode == "long":
                mode = "short"
            eff_dist = self.distance_m if self.distance_m is not None else (
                None if bool((guide_loc or {}).get("in_quest_ring")) else self._last_known_distance_m
            )
            in_narrow_entry = (
                stage.start_heading_deg is not None
                and stage.start_heading_min_dist_m is not None
                and eff_dist is not None
                and eff_dist >= stage.start_heading_min_dist_m
            )
            if in_narrow_entry:
                hd_now = (guide_loc or {}).get("heading_deg")
                if hd_now is not None:
                    delta_entry = shortest_turn_deg(float(hd_now), float(stage.start_heading_deg))
                    if abs(delta_entry) > 15.0:
                        clamped = max(-90.0, min(90.0, round(delta_entry, 1)))
                        return self._override(
                            {"kind": "turn", "deg": clamped},
                            f"窄入口航向保护：当前航向{float(hd_now):.1f}°偏离入口安全航向{float(stage.start_heading_deg):.0f}°({delta_entry:+.1f}°)，禁止直行，先转向{clamped:+.1f}°",
                        )
                if mode == "long":
                    mode = "short"
            if unverified_heading and mode == "long":
                mode = "short"
            if (
                guide_loc is not None
                and guide_loc.get("heading_deg") is None
                and not self._camera_aligned_after_turn
                and mode != "tap"
            ):
                # Refreshing an unknown spawn/post-teleport bearing must stay in place (~0.15m)
                # regardless of ground risk_level, so we never lunge onto a ledge before turning.
                mode = "tap"
            if (self._start_anchor_mismatch or self._off_track_steps >= 2 or self._layer_mismatch_steps >= 1) and mode == "long":
                mode = "short"
            if mode not in order:
                mode = "short"
            if order[mode] > order[stage.max_walk_mode]:
                mode = stage.max_walk_mode
            target_dur = {"tap": 60, "short": 180 if has_lateral else 300, "long": 1000}[mode]
            cur_dur = int(action.get("duration_ms") or target_dur)
            if mode != action.get("mode") or (has_lateral and cur_dur > target_dur):
                action["mode"] = mode
                action["duration_ms"] = target_dur
                reason = "路线锁限制侧移步幅：侧移/斜移限制为" + f"{mode}({target_dur}ms)" if has_lateral else "路线锁限制步幅：已将移动降为" + mode
                return action, reason

        if kind == "teleport_waypoint" and not stage.allow_teleport and not (self.distance_m is not None and self.distance_m > 400):
            return self._override({"kind": "look", "dx": -180, "dy": 0}, "路线锁拦截：仍在任务区内(<=400m)，禁止随意传送")

        if self._consecutive_turns >= 2 and kind in {"turn", "look"}:
            walkable = safety.get("walkable") is True and safety.get("risk_level") != "danger"
            heading = guide_loc.get("heading_deg") if guide_loc else None
            target = self._effective_target_heading(guide_loc)
            if walkable and heading is None and target is not None:
                # The minimap bearing only refreshes after real movement; turning again
                # would steer by a stale arrow, so take one short step to refresh it.
                return self._override(
                    {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False},
                    "防原地打转：小地图朝向尚未刷新，先迈短步刷新朝向再决定是否转向",
                )
            if self._camera_aligned_after_turn and walkable:
                return self._override(
                    {"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False},
                    "防镜头空转：镜头已转向且前方安全，自动迈出短步使角色朝向对齐镜头",
                )
            if not self._camera_aligned_after_turn and heading is not None and target is not None:
                turn_delta = shortest_turn_deg(float(heading), target)
                if abs(turn_delta) > 25:
                    self._camera_aligned_after_turn = True
                    return self._override({"kind": "turn", "deg": max(-90.0, min(90.0, round(turn_delta, 1)))}, "防原地打转：按攻略罗盘方位校准")
                if walkable:
                    return self._override({"kind": "walk", "keys": ["w"], "mode": "short", "duration_ms": 300, "sprint": False}, "防原地打转：已对准攻略方位且前方安全，自动前进一步")

        if kind == "turn":
            deg = float(action.get("deg", 0.0))
            heading = guide_loc.get("heading_deg") if guide_loc else None
            target = self._effective_target_heading(guide_loc)
            if (
                self._camera_aligned_after_turn
                and abs(deg) >= 60.0
                and heading is None
                and bool(safety.get("walkable", False))
                and safety.get("risk_level") != "danger"
            ):
                mode = "tap" if safety.get("risk_level") == "caution" else "short"
                dur = 60 if mode == "tap" else 300
                return self._override(
                    {"kind": "walk", "keys": ["w"], "mode": mode, "duration_ms": dur, "sprint": False},
                    f"刚完成转向且航向未刷新，禁止连续大转({deg:+.0f}°)，先{mode}前行刷新朝向",
                )
            if (stage.step_type == "navigate" and state == physical_state == "on_ground"
                    and guide_loc and heading is None and target is not None and abs(deg) >= 60
                    and not guide_loc.get("off_track") and not self._ledge_recovery_pending
                    and "walk" in stage.allowed_actions and "walk" not in stage.forbidden_actions
                    and not self._consecutive_cliff_blocks and not self._recent_climbing_steps
                    and not self._walk_stall_steps and not self._layer_mismatch_steps
                    and not self._start_anchor_mismatch and safety.get("walkable") is True
                    and safety.get("risk_level") in {"safe", "caution"} and meta.get("safe") is not False
                    and not self._recovery_teleport_unlocked()):
                # A lookahead corridor is not evidence of its direction in the live frame.
                # Probe a traversable surface before choosing the sign of a large rotation.
                return self._override({"kind": "walk", "keys": ["w"], "mode": "tap",
                                       "duration_ms": 60, "sprint": False},
                                      "导航航向未知：先在可行地面轻点W刷新朝向，不按图3猜大转方向")
            if (
                heading is not None
                and target is not None
                and not (guide_loc or {}).get("off_track")
                and safety.get("risk_level") != "danger"
                and self._walk_stall_steps == 0
            ):
                turn_delta = shortest_turn_deg(float(heading), target)
                expected_mag = min(90.0, abs(turn_delta))
                if abs(turn_delta) >= 20.0 and deg * turn_delta < 0 and abs(abs(deg) - expected_mag) <= 18.0:
                    corrected = max(-90.0, min(90.0, round(turn_delta, 1)))
                    action["deg"] = corrected
                    return self._override(
                        action,
                        f"转向符号纠偏：建议转向{turn_delta:+.0f}°但输出反号turn({deg:+.0f}°)，已自动修正为{corrected:+.0f}°",
                    )
            if abs(deg) > 90.0:
                clamped = 90.0 if deg > 0 else -90.0
                action["deg"] = clamped
                return self._override(action, f"转向幅度钳制：单次turn({deg:+.0f}°)超过±90°易被游戏截断，已钳制为{clamped:+.0f}°后重新观测")

        return action, None

    def build_stage_directive(
        self,
        *,
        guide_loc: dict[str, Any] | None = None,
        ground_safety: dict[str, Any] | None = None,
        last_override: str | None = None,
        aim_scene: dict[str, Any] | None = None,
        hud: dict[str, Any] | None = None,
    ) -> str:
        s = self.stage
        g = ground_safety or {}
        if self.fallback_mode:
            return (
                f"路线锁 [{s.stage_id}] {s.title}\n"
                f"导航模式：{s.instruction}\n"
                f"地面安全：walkable={g.get('walkable', 'unknown')} risk_level={g.get('risk_level', 'unknown')} hazard={g.get('hazard', 'unknown')} safe_side={g.get('safe_side', 'unknown')}\n"
                f"上次拦截：{last_override or self.last_override or '无'}"
            )
        warnings: list[str] = []
        if self._recovery_teleport_unlocked() and not s.allow_teleport:
            warnings.append("警告：已多次贴墙攀爬、无[F]提示或持续偏离路线，恢复传送已解锁，允许调用 teleport_waypoint(target='nearest_quest') 回上层锚点重走！")
        if self._start_anchor_mismatch:
            warnings.append("【起点核验未通过】当前位置/分层与本步起点锚点不一致，已禁止大步直冲(walk long)，请先环顾确认地标或回到正确起始锚点！")
        elif self._layer_mismatch_steps >= 1:
            warnings.append("【层级偏离】任务提示「位于其它地图层级」，当前高度不对（如走上屋顶或下层），请沿安全侧小步绕行寻找石阶或正确通道，禁原地来回左右转！")
        elif self._off_track_steps >= 2:
            warnings.append(f"【偏离路线预警】已连续{self._off_track_steps}步小地图偏离当前视频轨迹，已降为小步(short)，请对照图3参考画面找回地标！")
        if self._recovery_teleports_in_stage >= 1:
            warnings.append("【重走提醒】本阶段已回锚重走，起步前请对照图3仔细确认主路/石阶入口在左还是在右，先向正确入口转向并贴近主路再推进，切勿重复上次掉入下层/夹角的路线！")
        if self._pocket_stuck_walks >= 4 or self._pocket_stuck_steps >= 12:
            warnings.append("【原地卡死告警】已多次移动/转向但小地图位置几乎未变（可能卡在屋顶或岩壁夹角），恢复传送已解锁，请立即调用 teleport_waypoint(target='nearest_quest') 回到锚点重走！")
        elif self.data_driven and s.step_type == "navigate" and (self._step_counter - self._stage_enter_step) >= 35:
            warnings.append("【阶段超时告警】已在本导航阶段停留超过35步仍未抵达目标/出现[F]提示（可能已掉至下层水庭或偏离主路），恢复传送已解锁，若当前不在主桥/机关附近请立即调用 teleport_waypoint(target='nearest_quest') 回锚重走！")
        elif self._walk_stall_steps >= 1:
            warnings.append("【前进受阻】上一步前行距离/位置未变，前方可能有植被/障碍物阻挡，请先小幅转向观察安全侧绕开，避免在崖边大幅侧移或顶墙直冲！")
        if s.interact_keywords and isinstance(hud, dict) and hud.get("f_prompt_visible") is True:
            f_text = str(hud.get("f_prompt_text") or "").strip()
            if not any(kw in f_text for kw in s.interact_keywords):
                warnings.append(
                    f"【非目标交互点】当前[F]提示为「{f_text or '未识别'}」，不是本阶段目标交互({'/'.join(s.interact_keywords)})，严禁按F，继续导航寻找目标机关！"
                )
        if s.step_type == "device_aim":
            if isinstance(aim_scene, dict) and aim_scene.get("ref_checked") and aim_scene.get("scene_matched") is False:
                warnings.append(
                    f"【视野未对准参考场景(hist={aim_scene.get('hist_sim')},dark={aim_scene.get('dark_ratio')})】"
                    "当前画面与图3开阔目标场景不匹配（正对近处岩壁/天花板/石墙），画面里的圆形光斑只是光束打在墙面的反光点，绝不是目标晶石！"
                    "严禁输出 beam_ok:true 或按 Space 退出！请立即大幅调整视角（先向下 dy=+300 脱离天花板，再左右 dx=±350 扫视）找回图3所示的开阔场景与目标晶石！"
                )
            warnings.append("【机关瞄准规则】光束固定射向屏幕正中：目标在光束左侧→负值 dx<0（左移）；目标在右侧→正值 dx>0（右移）；目标在上方→负值 dy<0（上抬）；目标在下方→正值 dy>0（下压）。若画面只有近处岩壁/天花板/石墙而看不到发光目标晶石，说明镜头已偏离或顶到仰角上限，严禁继续同向微调，必须先大幅反向扫视（如向下 dy=+250 找回大厅视野，再左右 dx=±350 扫寻晶石）。")
            warnings.append("【机关验收】对照图3确认光束已命中目标晶石并出现折射后，在JSON输出 beam_ok:true 再长按 Space(1000ms) 退出；未命中前继续微调 look。")
            if len(self._device_aim_dx_hist) >= 3:
                recent_dx = self._device_aim_dx_hist[-3:]
                if all(v > 0 for v in recent_dx) or all(v < 0 for v in recent_dx):
                    pos = recent_dx[0] > 0
                    cum_dx = sum(self._device_aim_dx_hist)
                    warnings.append(
                        f"【水平漂移告警】已连续向同一侧({'右移 dx>0' if pos else '左移 dx<0'}，累计dx={cum_dx:+d})仍未命中！"
                        f"若画面只见墙面/岩壁，请改用大幅反向({'负值 dx=-350 左扫' if pos else '正值 dx=+350 右扫'})找回目标！"
                    )
            if len(self._device_aim_dy_hist) >= 3:
                recent_dy = self._device_aim_dy_hist[-3:]
                if all(v < 0 for v in recent_dy) or all(v > 0 for v in recent_dy):
                    up = recent_dy[0] < 0
                    cum_dy = sum(self._device_aim_dy_hist)
                    warnings.append(
                        f"【俯仰上限告警】已连续{'向上抬(dy<0)' if up else '向下压(dy>0)'}(累计dy={cum_dy:+d})仍未看到晶石，"
                        f"可能已顶死{'天花板/仰角上限' if up else '地面/俯角下限'}！请先用{'正值 dy=+250 低头' if up else '负值 dy=-250 抬头'}找回开阔大厅视野！"
                    )

        heading = guide_loc.get("heading_deg") if guide_loc else None
        target = self._effective_target_heading(guide_loc)
        bearing_hint = ""
        if self._camera_aligned_after_turn:
            bearing_hint = "\n朝向校准：镜头已完成转向（小地图箭头需迈步后才更新），请确认前方画面开阔安全后直接 walk(short) 迈步，禁止继续重复大角度 turn！"
        elif heading is not None and target is not None:
            turn_delta = shortest_turn_deg(float(heading), target)
            clamp_note = "（单次最多转±90°，分步转向）" if abs(turn_delta) > 90 else ""
            speed_note = "且前方safe，优先 walk(long) 快速推进" if (abs(turn_delta) <= 15 and g.get("risk_level") == "safe" and g.get("safe_for_long") is True and s.max_walk_mode == "long") else "直接前进"
            bearing_hint = f"\n朝向校准：当前={float(heading):.0f}° 目标={target:.0f}° 建议转向={turn_delta:+.0f}°{clamp_note}（|偏差|<=15°时{speed_note}，禁原地乱转！）"
        elif target is not None and not (guide_loc or {}).get("off_track"):
            if g.get("risk_level") not in {None, "safe"}:
                safe_hint = g.get("safe_side") if g.get("safe_side") in {"left", "right"} else "安全侧"
                bearing_hint = f"\n朝向校准：小地图朝向尚未刷新且前方地面不稳定({g.get('risk_level')})，优先对照图3向{safe_hint}微调视角或用 walk(tap) 极短步试探，严禁直接朝高台断口/边缘迈步！"
            else:
                bearing_hint = "\n朝向校准：小地图朝向尚未刷新（转向/观察后需迈步才更新）。前方可走就先 walk(short) 迈短步刷新朝向；被挡时依图3地标转向，禁止仅凭数字连续原地大转！"

        warn_block = "\n".join(warnings)
        progress = f"({self.stage_index + 1}/{len(self.stages)}, 类型={s.step_type})"
        return (
            f"路线锁 [{s.stage_id}] {s.title} {progress}\n"
            f"本阶段视频路线：{s.instruction}\n"
            f"完成判据：{s.stop_cue or '按画面确认'}\n"
            f"允许动作：{', '.join(sorted(s.allowed_actions))}\n"
            f"禁止动作：{', '.join(sorted(s.forbidden_actions)) or '无额外禁项'}\n"
            f"{warn_block}{bearing_hint}\n"
            '传送例外：任务距离>400m（远在遗迹外）时，允许teleport_waypoint(target="nearest_quest")；此例外优先于上述传送禁项。\n'
            f"地面安全：walkable={g.get('walkable', 'unknown')} risk_level={g.get('risk_level', 'unknown')} hazard={g.get('hazard', 'unknown')} safe_side={g.get('safe_side', 'unknown')}\n"
            f"上次拦截：{last_override or self.last_override or '无'}"
        )
