"""Unified multi-source local knowledge base (Unified KB v2) for UGA."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .director_kb import _normalize, _tokens
from .guide_pack_runtime import load_runtime_guide

_TIER_WEIGHTS = {
    "guide_pack": 4.0,
    "guide_doc": 3.0,
    "mechanics": 2.6,
    "pitfalls": 1.5,
}
_SCOPE_TIERS = {
    "all": {"guide_pack", "guide_doc", "mechanics", "pitfalls"},
    "guide": {"guide_pack", "guide_doc"},
    "mechanics": {"mechanics"},
    "pitfalls": {"pitfalls"},
}

# The legacy route starts after this objective appears (river-entry-check).
# Its stage keywords describe exit gates shared by other quests.
_HUD_OBJECTIVES = {
    ("inexhaustible-rivers", "不可使一切江河干涸"): {"利用荧光的束流激活台座"},
}


@lru_cache(maxsize=1)
def _model_hub() -> "KnowledgeHub":
    """Share the read-only index between model calls in this process."""
    hub = KnowledgeHub()
    entries = hub.entries
    for path in sorted((hub.root / 'guides' / 'follow').glob('*.json')):
        data = _read_json_object(path) or {}
        for block in data.get('blocks') or []:
            if not isinstance(block, dict) or not block.get('id'):
                continue
            stage = str(block['id'])
            cue = str(block.get('cue') or block.get('prompt') or stage)
            text = str(block.get('text') or '')
            terms = ' '.join((stage, cue, text, path.stem))
            entries.append(dict(id=f'follow:{path.stem}:{stage}', tier='guide_pack',
                                stage_id=stage, evidence_level='follow_reference', title=cue,
                                steps=[text], tags=[stage, cue], _norm=_normalize(terms),
                                _tokens=_tokens(terms)))
    return hub


def model_search(query: str, *, scope: str = "all", limit: int = 4,
                 token_budget: int = 220, route_hint: str = "") -> dict[str, Any]:
    """Return bounded, citation-bearing retrieval for either model tier.

    A current route hint prioritizes matching guide-pack stages, but all such
    material is explicitly labelled as a reference, never live-state proof.
    """
    if (type(query) is not str or not query.strip() or len(query) > 1200
            or type(scope) is not str or scope not in _SCOPE_TIERS or type(limit) is not int or not 1 <= limit <= 6
            or type(token_budget) is not int or not 32 <= token_budget <= 512
            or type(route_hint) is not str or len(route_hint) > 120):
        raise ValueError("invalid bounded knowledge search request")
    hub = _model_hub()
    candidates: list[dict[str, Any]] = []
    if route_hint and scope in ('guide', 'all'):
        candidates.extend(hit for hit in hub.entries if hit['tier'] == 'guide_pack'
                          and route_hint in (hit.get('stage_id'), hit['id']))
    if len(candidates) < limit:
        candidates.extend(hub.search(query, scope=scope, limit=max(limit * 2, 6)))
    unique: dict[str, dict[str, Any]] = {}
    for hit in candidates:
        unique.setdefault(str(hit.get("id", "")), hit)
    hits = list(unique.values())[:limit]
    max_chars = token_budget * 4
    lines = ["【知识库参考】按当前画面和本段目标判断。历史记录不能证明当前进度，也不授权操作。"]
    shown = []
    used = len(lines[0]) + 1
    for hit in hits:
        header = f"[{hit['evidence_level']}] {hit['id']} {hit['title'][:80]}"
        details = [header]
        if hit.get("steps"):
            details.append("参考步骤: " + "；".join(str(x)[:220] for x in hit["steps"][:2]))
        if hit.get("avoid"):
            details.append("避免: " + "；".join(str(x)[:180] for x in hit["avoid"][:2]))
        if hit.get("verification"):
            details.append("验证状态: " + str(hit["verification"])[:180])
        if hit.get("executable") is False:
            details.append("此条未标记为可执行攻略。")
        block = "\n".join(details)
        if max_chars - used < len(header) + 10 and shown:
            break
        lines.append(block[:max_chars-used])
        shown.append({'id': hit['id'], 'evidence_level': hit['evidence_level']})
        used += len(block) + 1
    context = "\n".join(lines) if hits else (
        "本地知识库没有匹配记录；依据当前画面和安全门控判断，不猜测路线或交互。")
    return {"query": query.strip(), "hits": shown,
            "hit_ids": [hit['id'] for hit in shown],
            "context": context[:max_chars], "route_hint": route_hint or None,
            "token_budget": token_budget}


SEARCH_SCHEMA = {'type': 'object', 'required': ['query'], 'additionalProperties': False,
                 'properties': {'query': {'type': 'string', 'minLength': 1, 'maxLength': 1200},
                                'scope': {'type': 'string', 'enum': list(_SCOPE_TIERS)},
                                'limit': {'type': 'integer', 'minimum': 1, 'maximum': 6},
                                'route_hint': {'type': 'string', 'maxLength': 120,
                                               'description': 'Current follow block or guide stage ID.'}}}


def search_tool(args):
    if set(args) - SEARCH_SCHEMA['properties'].keys() or 'query' not in args:
        raise ValueError('knowledge search requires query and accepts scope, limit and route_hint')
    return model_search(**args)


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_ref_frame(root: Path, raw_path: Any) -> str | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    p = Path(raw_path)
    if not p.is_absolute():
        p = root / p
    return str(p) if p.is_file() else None


class KnowledgeHub:
    """Indexes Guide Packs, routes, cleaned audio/guide docs, mechanics cards, and verified pitfalls."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        self._entries: list[dict[str, Any]] | None = None

    def reload(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        entries.extend(self._load_guide_packs())
        entries.extend(self._load_routes())
        entries.extend(self._load_guide_docs())
        entries.extend(self._load_mechanics_cards())
        entries.extend(self._load_verified_pitfalls())
        self._entries = entries
        return entries

    @property
    def entries(self) -> list[dict[str, Any]]:
        if self._entries is None:
            return self.reload()
        return self._entries

    def _load_guide_packs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        packs_dir = self.root / "guides" / "packs"
        if not packs_dir.is_dir():
            return out
        for path in sorted(packs_dir.glob("*.pack.v2.json")):
            data = _read_json_object(path)
            if data is None:
                continue
            video = data.get("video") if isinstance(data.get("video"), dict) else {}
            try:
                runtime = load_runtime_guide(path, validate_v2=False, check_files=False)
                runtime_stages = {str(s.get("id")): s for s in runtime.stages}
            except (OSError, ValueError, KeyError, TypeError):
                runtime_stages = {}
            pack_id = str(data.get("pack_id") or video.get("id") or path.stem)
            chapters = {str(c.get("id")): str(c.get("title") or c.get("id"))
                        for c in data.get("chapters", []) if isinstance(c, dict)}
            quest_title = str(data.get("quest_title") or data.get("title") or "")
            # Current v2 packs store executable/review metadata in ``nodes``;
            # retain compatibility with earlier draft ``stages`` assets.
            nodes = data.get("nodes") or data.get("stages") or []
            for stage in nodes:
                if not isinstance(stage, dict):
                    continue
                stage_id = str(stage.get("stage_id") or stage.get("id") or "")
                chapter_title = chapters.get(str(stage.get("chapter_id") or ""), "")
                instruction = stage.get("instruction") or (stage.get("auto_extracted") or {}).get("instruction")
                if isinstance(instruction, dict):
                    instruction = instruction.get("text")
                goal = str(stage.get("goal") or stage.get("summary") or instruction or "").strip()
                extracted = stage.get("auto_extracted") if isinstance(stage.get("auto_extracted"), dict) else {}
                subtitle = extracted.get("subtitle")
                narration = str(stage.get("narration") or stage.get("subtitle") or subtitle or "").strip()
                raw_keywords = extracted.get("interact_keywords", stage.get("interact_keywords", []))
                keywords = [str(k) for k in raw_keywords if k] if isinstance(raw_keywords, list) else []
                avoid = [str(a) for a in (stage.get("avoid") or []) if a]
                execution = stage.get("execution")
                acceptance = stage.get("acceptance")
                runtime_stage = runtime_stages.get(stage_id, {})
                evidence_frames = stage.get("evidence_frames") or []
                frame_ref = (stage.get("ref_frame") or stage.get("target_ref_frame")
                             or (evidence_frames[0].get("path") if evidence_frames and isinstance(evidence_frames[0], dict) else None))
                ref_frame = _resolve_ref_frame(path.parent, frame_ref)
                search_text = " ".join(part for part in (
                    quest_title, chapter_title, pack_id, stage_id, goal, narration,
                    " ".join(keywords), json.dumps(execution, ensure_ascii=False, default=str),
                ) if part)
                out.append({
                    "id": f"pack:{pack_id}:{stage_id}",
                    "tier": "guide_pack",
                    "tier_number": 2,
                    "evidence_level": "guide_pack",
                    "title": " · ".join(part for part in (quest_title, chapter_title, stage_id) if part),
                    "pack_id": pack_id,
                    "pack_path": str(path),
                    "stage_id": stage_id,
                    "step_type": (execution.get("primitive") if isinstance(execution, dict) else
                                  stage.get("type", "unknown")),
                    "steps": [s for s in (goal, narration) if s],
                    "avoid": avoid,
                    "preconditions": stage.get("preconditions", "unknown"),
                    "allowed_actions": stage.get("allowed_actions", "unknown"),
                    "acceptance": acceptance if acceptance is not None else "unknown",
                    "support": stage.get("support", "unknown"),
                    "executable": bool(runtime_stage.get("executable", False)),
                    "ref_frame": ref_frame,
                    "tags": keywords + [pack_id, stage_id, chapter_title, quest_title],
                    "_tokens": _tokens(search_text),
                    "_norm": _normalize(search_text),
                })
        return out

    def _load_routes(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        routes_dir = self.root / "guides" / "routes"
        if not routes_dir.is_dir():
            return out
        for path in sorted(routes_dir.glob("*.route.json")):
            data = _read_json_object(path)
            if data is None or not isinstance(data.get("stages"), list):
                continue
            route_id = str(data.get("route_id") or path.stem)
            quest_title = str(data.get("quest_title") or data.get("title") or data.get("name") or route_id)
            analysis_dir = data.get("analysis_dir")
            frame_base = (self.root / str(analysis_dir)) if analysis_dir else self.root
            for stage in data.get("stages") or []:
                if not isinstance(stage, dict):
                    continue
                stage_id = str(stage.get("id") or stage.get("stage_id") or "")
                goal = str(stage.get("goal") or stage.get("instruction") or "")
                keywords = [str(k) for k in (stage.get("interact_keywords") or []) if k]
                quest_kws = [str(k) for k in (stage.get("quest_keywords") or []) if k]
                avoid = [str(a) for a in (stage.get("avoid") or []) if a]
                ref_frame = (
                    _resolve_ref_frame(frame_base, stage.get("ref_frame"))
                    or _resolve_ref_frame(self.root, stage.get("ref_frame"))
                )
                search_text = " ".join(
                    part for part in (quest_title, route_id, stage_id, goal, " ".join(keywords), " ".join(quest_kws)) if part
                )
                out.append({
                    "id": f"route:{route_id}:{stage_id}",
                    "tier": "guide_pack",
                    "evidence_level": "guide_pack",
                    "title": f"{quest_title} · {stage_id}",
                    "pack_id": route_id,
                    "pack_path": str(path),
                    "stage_id": stage_id,
                    "steps": [goal] if goal else [],
                    "avoid": avoid,
                    "ref_frame": ref_frame,
                    "tags": keywords + quest_kws + [route_id, stage_id, quest_title],
                    "_tokens": _tokens(search_text),
                    "_norm": _normalize(search_text),
                })
        return out

    def _load_guide_docs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        candidates: list[Path] = []
        kb_docs = self.root / "docs" / "knowledge-base"
        if kb_docs.is_dir():
            candidates.extend(sorted(kb_docs.glob("*.md")))
        guides_dir = self.root / "guides"
        if guides_dir.is_dir():
            candidates.extend(sorted(guides_dir.glob("qwen4-*.txt")))
        for path in candidates:
            try:
                text = path.read_text(encoding="utf-8-sig").strip()
            except Exception:
                continue
            if not text:
                continue
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            title = lines[0].lstrip("# ").strip() if lines else path.stem
            steps = [ln for ln in lines[1:6] if len(ln) >= 4]
            search_text = f"{title} {text[:2500]}"
            out.append({
                "id": f"doc:{path.stem}",
                "tier": "guide_doc",
                "evidence_level": "guide_doc",
                "title": title[:80],
                "steps": steps,
                "avoid": [],
                "ref_frame": None,
                "tags": [path.stem],
                "_tokens": _tokens(search_text),
                "_norm": _normalize(search_text),
            })
        return out

    def _load_mechanics_cards(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        mech_dir = self.root / "data" / "kb-mechanics"
        if not mech_dir.is_dir():
            return out
        for path in sorted(mech_dir.glob("*.json")):
            data = _read_json_object(path)
            if data is None or not data.get("id"):
                continue
            tags = [str(t) for t in (data.get("tags") or [])]
            triggers = [str(t) for t in (data.get("triggers") or [])]
            steps = [str(s) for s in (data.get("steps") or [])]
            avoid = [str(a) for a in (data.get("avoid") or [])]
            search_text = " ".join([str(data.get("title") or ""), *tags, *triggers, *steps, *avoid])
            out.append({
                "id": str(data["id"]),
                "tier": "mechanics",
                "evidence_level": str(data.get("evidence_level") or "verified_mechanics"),
                "title": str(data.get("title") or path.stem),
                "steps": steps,
                "avoid": avoid,
                "verification": str(data.get("verification") or ""),
                "ref_frame": None,
                "tags": tags + triggers,
                "_tokens": _tokens(search_text),
                "_norm": _normalize(search_text),
            })
        return out

    def _load_verified_pitfalls(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        path = self.root / "data" / "temporary-kb" / "entries.jsonl"
        if not path.is_file():
            return out
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                status = str(row.get("status") or "")
                if status not in {"verified_success", "verified_failure"}:
                    continue
                entry_id = str(row.get("id") or "")
                summary = str(row.get("summary") or row.get("lesson") or row.get("title") or "").strip()
                if not entry_id or not summary:
                    continue
                tags = [str(t) for t in (row.get("tags") or [])]
                search_text = f"{entry_id} {summary} {' '.join(tags)}"
                out.append({
                    "id": f"pitfall:{entry_id}",
                    "tier": "pitfalls",
                    "evidence_level": status,
                    "title": str(row.get("title") or entry_id),
                    "steps": [] if status == "verified_failure" else [summary[:220]],
                    "avoid": [summary[:220]] if status == "verified_failure" else [],
                    "ref_frame": None,
                    "tags": tags,
                    "_tokens": _tokens(search_text),
                    "_norm": _normalize(search_text),
                })
        return out

    def search(self, query: str, *, scope: str = "all", limit: int = 4) -> list[dict[str, Any]]:
        if limit <= 0 or not query or not query.strip():
            return []
        allowed_tiers = _SCOPE_TIERS.get(scope, _SCOPE_TIERS["all"])
        q_norm = _normalize(query)
        q_tokens = _tokens(query)
        if not q_tokens:
            return []
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in self.entries:
            if item["tier"] not in allowed_tiers:
                continue
            overlap = len(q_tokens & item["_tokens"])
            if overlap == 0 and q_norm not in item["_norm"]:
                continue
            coverage = overlap / max(1, len(q_tokens))
            exact_bonus = 1.5 if q_norm in item["_norm"] else 0.0
            tag_bonus = 0.6 if any(_normalize(t) in q_norm or q_norm in _normalize(t) for t in item["tags"] if len(str(t)) >= 2) else 0.0
            score = (overlap * 0.45 + coverage * 2.5 + exact_bonus + tag_bonus) * _TIER_WEIGHTS[item["tier"]]
            scored.append((score, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        results: list[dict[str, Any]] = []
        for score, item in scored[:limit]:
            public = {k: v for k, v in item.items() if not k.startswith("_")}
            public["score"] = round(score, 3)
            results.append(public)
        return results

    @staticmethod
    def _quest_fields(quest: Any, *, quest_title: str = "", objective: str = "",
                      distance_m: int | None = None) -> dict[str, Any]:
        """Normalize read_quest_tracker/QuestTrackerWatcher snapshots or plain text."""
        snapshot = quest if isinstance(quest, dict) else {}
        if isinstance(quest, str) and not objective:
            objective = quest
        title = str(snapshot.get("title") or quest_title or "").strip()
        objective = str(snapshot.get("objective") or objective or "").strip()
        distance = snapshot.get("distance_m", distance_m)
        if isinstance(distance, bool) or not isinstance(distance, int):
            distance = None
        return {
            "visible": bool(snapshot.get("visible", title or objective or distance is not None)),
            "title": title,
            "objective": objective,
            "distance_m": distance,
            "changed": bool(snapshot.get("changed")),
        }

    def query(self, quest: dict[str, Any] | str | None = None, *,
              quest_snapshot: dict[str, Any] | None = None,
              quest_title: str = "", objective: str = "", distance_m: int | None = None,
              query_text: str = "", physical_state: str | None = None,
              stuck_reason: str | None = None, scope: str = "all", limit: int = 6,
              token_budget: int = 225) -> dict[str, Any]:
        """Retrieve structured local guidance and a bounded prompt context.

        Quest HUD text is retained as the highest-priority live context; guide
        records and mechanics cards remain separately identifiable in ``hits``.
        ``quest`` may be the result of ``read_quest_tracker`` or watcher.update().
        """
        live = self._quest_fields(quest_snapshot or quest, quest_title=quest_title,
                                  objective=objective, distance_m=distance_m)
        state = str(physical_state or "").strip()
        reason = str(stuck_reason or "").strip()
        anchor = " ".join(part for part in (live["title"], live["objective"]) if part)
        retrieval = " ".join(part for part in (anchor, query_text.strip(), state, reason) if part)
        hits = self.search(retrieval, scope=scope, limit=max(0, int(limit))) if retrieval else []
        # Search stage metadata is a reference only. Resolve the route separately
        # from the visible HUD, excluding free-form search terms and state hints.
        guide_match = self.match_guide_pack(anchor) if anchor else None
        route = self.match_executable_route(live["title"], live["objective"]) if live["visible"] else None
        if guide_match:
            guide_match.update(route or {"route_path": None})
            for hit in hits:
                if hit.get("pack_id") == guide_match.get("pack_id") and hit.get("stage_id") == guide_match.get("stage_id"):
                    hit["live_quest_match"] = True
        elif route:
            guide_match = route
        max_chars = max(0, int(token_budget)) * 4
        card = self.format_card(hits, max_chars=max_chars)
        prefix_parts = []
        if anchor:
            prefix_parts.append(f"【当前任务目标】{anchor}" +
                                (f"（{live['distance_m']}m）" if live["distance_m"] is not None else ""))
        if state:
            prefix_parts.append(f"【当前物理状态】{state}")
        if reason:
            prefix_parts.append(f"【当前卡点】{reason}")
        prefix = "\n".join(prefix_parts)
        if len(prefix) > max_chars:
            prefix = prefix[:max_chars]
        available = max(0, max_chars - len(prefix) - (1 if prefix and card["text"] else 0))
        guidance = card["text"][:available]
        if prefix and guidance:
            prompt_text = prefix + "\n" + guidance
        else:
            prompt_text = prefix or guidance
        if not hits:
            fallback = "本地知识库没有匹配攻略；按当前画面与安全门控行动，不猜测路线或交互。"
            prompt_text = (prefix + "\n" if prefix else "") + fallback
            prompt_text = prompt_text[:max_chars] if max_chars else ""
        return {
            "quest": live,
            "physical_state": state or None,
            "stuck_reason": reason or None,
            "hits": hits,
            "hit_ids": card["hit_ids"],
            "guide_match": guide_match,
            "ref_frame": card["ref_frame"],
            "evidence_levels": card["evidence_levels"],
            "text": prompt_text,
            "token_budget": max(0, int(token_budget)),
            "fallback": not bool(hits),
        }

    def should_refresh(self, quest: dict[str, Any] | str | None = None, *,
                       quest_snapshot: dict[str, Any] | None = None,
                       physical_state: str | None = None, stuck_reason: str | None = None,
                       consecutive_stuck: int = 0, stuck_threshold: int = 4) -> bool:
        """Return true once for task/state changes and each new stuck threshold.

        Watcher snapshots may carry ``changed``; distance-only changes update the
        stored distance but do not trigger re-indexing of the same objective.
        ``last_refresh_reason`` explains the most recent positive decision.
        """
        live = self._quest_fields(quest_snapshot or quest)
        signature = (_normalize(live["title"]), _normalize(live["objective"]))
        state = str(physical_state or "").strip()
        reasons: list[str] = []
        previous_signature = getattr(self, "_refresh_quest_signature", None)
        previous_state = getattr(self, "_refresh_physical_state", None)
        if live["visible"] and previous_signature is None:
            reasons.append("initial_quest")
        elif signature != previous_signature and any(signature):
            reasons.append("quest_target_changed")
        if state and previous_state is not None and state != previous_state:
            reasons.append("physical_state_changed")
        elif state and previous_state is None and not reasons:
            reasons.append("initial_physical_state")
        threshold = max(1, int(stuck_threshold))
        stuck_key = (_normalize(str(stuck_reason or "")), state)
        if consecutive_stuck >= threshold and stuck_reason and stuck_key != getattr(self, "_last_stuck_refresh_key", None):
            reasons.append("consecutive_stuck")
            self._last_stuck_refresh_key = stuck_key
        elif consecutive_stuck < threshold:
            self._last_stuck_refresh_key = None
        if signature:
            self._refresh_quest_signature = signature
        if state:
            self._refresh_physical_state = state
        self.last_refresh_reason = reasons[0] if reasons else None
        return bool(reasons)

    def format_card(self, hits: list[dict[str, Any]], *, max_chars: int = 900) -> dict[str, Any]:
        if not hits:
            return {"text": "", "hit_ids": [], "ref_frame": None, "evidence_levels": []}
        parts: list[str] = []
        hit_ids: list[str] = []
        levels: list[str] = []
        ref_frame: str | None = None
        for hit in hits:
            hit_ids.append(hit["id"])
            levels.append(hit["evidence_level"])
            if ref_frame is None and hit.get("ref_frame"):
                ref_frame = hit["ref_frame"]
            block = [f"[{hit['evidence_level']}] {hit['title']}"]
            if hit.get("steps"):
                block.append("步骤: " + "；".join(hit["steps"][:2]))
            if hit.get("avoid"):
                block.append("禁忌: " + "；".join(hit["avoid"][:2]))
            parts.append(" | ".join(block))
        text = "\n".join(parts)
        if len(text) > max_chars:
            text = text[: max(0, max_chars - 1)] + "…"
        return {"text": text, "hit_ids": hit_ids, "ref_frame": ref_frame, "evidence_levels": levels}

    def match_executable_route(self, quest_name: str, objective: str) -> dict[str, str] | None:
        """Identify one executable route from HUD text, without inferring a stage.

        A single OCR line can be the quest title or a distinctive full objective.
        When both fields are present they must agree. A v2 video may cover several
        quests and has no quest-level identity in its schema, so its search hits
        cannot establish an automatic binding, even when a node is reviewed.
        """
        from .quest_hud_ocr import _tracker_key

        if not isinstance(quest_name, str) or not isinstance(objective, str):
            return None
        title = _tracker_key(_normalize(quest_name))
        target = _tracker_key(_normalize(objective))
        if not (title or target):
            return None

        match = None
        for path in (self.root / "guides" / "routes").glob("*.route.json"):
            data = _read_json_object(path)
            if (not data or type(data.get("version")) is not int or data["version"] != 1
                    or "schema_version" in data or data.get("executable", True) is not True):
                continue
            route_id = data.get("route_id")
            name = data.get("quest_title") or data.get("title") or data.get("name")
            if not (isinstance(route_id, str) and route_id.strip() and isinstance(name, str) and name.strip()):
                continue
            key = _tracker_key(_normalize(name))
            if not key or (title and title != key):
                continue
            if target and target != key and target not in _HUD_OBJECTIVES.get((route_id, key), ()):
                continue
            stages = data.get("stages")
            if not isinstance(stages, list) or not stages:
                continue
            # The legacy runtime assumes every stage is executable. Respect any
            # explicit veto and reject incomplete or ambiguous stage identities.
            ids = [s.get("stage_id") or s.get("id") for s in stages
                   if isinstance(s, dict) and s.get("executable", True) is True]
            if (len(ids) != len(stages) or not all(isinstance(i, str) and i.strip() for i in ids)
                    or len({i.strip() for i in ids}) != len(ids)):
                continue
            try:
                runtime = load_runtime_guide(path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
                continue
            if runtime.version != 1 or runtime.pack_id != route_id or not runtime.stages:
                continue
            if match is not None:
                return None  # Duplicate identities must not be resolved by file order.
            match = {"route_path": str(runtime.source_path), "quest_name": name.strip(), "route_id": route_id}
        return match

    def match_guide_pack(self, quest_text: str, *, min_score: float = 3.5) -> dict[str, Any] | None:
        """Retrieve a reference stage. Search rank does not establish executability."""
        hits = self.search(quest_text, scope="guide", limit=3)
        for hit in hits:
            if hit["tier"] == "guide_pack" and hit["score"] >= min_score:
                return {
                    "pack_id": hit.get("pack_id"),
                    "pack_path": hit.get("pack_path"),
                    "stage_id": hit.get("stage_id"),
                    "title": hit.get("title"),
                    "score": hit["score"],
                    "ref_frame": hit.get("ref_frame"),
                }
        return None


@dataclass
class KnowledgeSlotState:
    """Separates passive quest brief from active model kb_search results with TTL protection."""
    auto_quest_brief: str = ""
    active_kb_card: str = ""
    active_kb_ttl: int = 0
    active_hit_ids: list[str] = field(default_factory=list)
    active_ref_frame: str | None = None
    manual_kb_calls: int = 0
    auto_kb_calls: int = 0

    def set_auto_brief(self, text: str, *, max_chars: int = 300) -> None:
        clean = (text or "").strip()
        self.auto_quest_brief = clean[:max_chars] if len(clean) > max_chars else clean

    def set_active_card(
        self,
        card: dict[str, Any],
        *,
        ttl: int = 6,
        manual: bool = True,
        max_chars: int = 900,
    ) -> None:
        text = str(card.get("text") or "").strip()
        if not text:
            return
        self.active_kb_card = text[:max_chars] if len(text) > max_chars else text
        self.active_kb_ttl = max(1, ttl)
        self.active_hit_ids = list(card.get("hit_ids") or [])
        self.active_ref_frame = card.get("ref_frame")
        if manual:
            self.manual_kb_calls += 1
        else:
            self.auto_kb_calls += 1

    def tick_step(self) -> None:
        if self.active_kb_ttl > 0:
            self.active_kb_ttl -= 1
            if self.active_kb_ttl == 0:
                self.active_kb_card = ""
                self.active_hit_ids = []
                self.active_ref_frame = None

    def clear_active_on_stage_advance(self) -> None:
        self.active_kb_card = ""
        self.active_kb_ttl = 0
        self.active_hit_ids = []
        self.active_ref_frame = None

    def render_prompt_context(self) -> str:
        sections: list[str] = []
        if self.active_kb_card:
            sections.append(f"【主动查库结果(剩余{self.active_kb_ttl}步)】\n{self.active_kb_card}")
        if self.auto_quest_brief:
            sections.append(f"【当前任务摘要】{self.auto_quest_brief}")
        return "\n".join(sections)
