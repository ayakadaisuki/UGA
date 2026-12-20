"""Real-time programmatic minimap + layer + quest-progress guide localizer for UGA.

Compares the live Genshin Impact circular minimap against indexed keyframes from a
video walkthrough (e.g., ``BV1KBxS6DEAC``) to determine:
1. **Exact map position** (translation-tolerant normalized cross-correlation over
   the North-up annular minimap ring, masking out the rotating center player arrow).
2. **Vertical layer / brightness-darkness state (分层明暗变化)** (overall minimap
   luminance + active highlighted floor bright-mask IoU, which distinguishes upper
   vs lower underground floors at overlapping 2D coordinates).
3. **Quest tracking progress** (yellow quest circle overlap on the minimap +
   left-side quest bar distance vs ``已到达任务区域`` state + temporal continuity).

Outputs a compact real-time Guide Localization Card injected directly into Qwen4 so
the LLM performs fast visual cross-verification instead of guessing blindly.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .observation import inspect_hud

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GUIDE_ANALYSIS_DIR = ROOT / "artifacts" / "video-guides-20261207" / "BV1KBxS6DEAC" / "analysis"

# Canonical minimap geometry (normalized to full 16:9 frame)
LIVE_MINIMAP_GEOM = (0.0875, 0.1145, 0.0920)       # (cx/w, cy/h, r/h) on live Genshin client
VIDEO_ZOOM_MINIMAP_GEOM = (0.1467, 0.2506, 0.2700)  # (cx/w, cy/h, r/h) calibrated on BV1KBxS6DEAC zoomed minimap
PATCH_SIZE = 72
CORE_SIZE = 56


def _build_annular_mask(size: int = PATCH_SIZE, inner_frac: float = 0.19, outer_frac: float = 0.80) -> np.ndarray:
    """Annular mask excluding the rotating cyan player arrow (center) and edge borders/compass labels."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) * 0.5
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.5)
    return ((r >= inner_frac) & (r <= outer_frac)).astype(np.uint8)


ANNULAR_MASK_72 = _build_annular_mask(PATCH_SIZE, inner_frac=0.19, outer_frac=0.78)
ANNULAR_MASK_56 = _build_annular_mask(CORE_SIZE, inner_frac=0.22, outer_frac=0.92)


def _crop_minimap_rgb(image: Image.Image, geom: tuple[float, float, float], rgb: np.ndarray | None = None) -> np.ndarray:
    if rgb is None:
        rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    cx, cy, r_frac = geom
    px, py, r = int(round(cx * w)), int(round(cy * h)), int(round(r_frac * h))
    x1, y1, x2, y2 = px - r, py - r, px + r, py + r
    # Safe padded crop if circle touches frame edge (as on zoomed video minimap)
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)
    crop = rgb[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if any((pad_l, pad_t, pad_r, pad_b)):
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)


def has_minimap_player_arrow(patch_rgb: np.ndarray) -> bool:
    """Confirm the cyan player arrow exists in the center of the minimap patch."""
    c = PATCH_SIZE // 2
    center = patch_rgb[c - 10:c + 10, c - 10:c + 10]
    if center.size == 0:
        return False
    hsv = cv2.cvtColor(center, cv2.COLOR_RGB2HSV)
    cyan = ((hsv[:, :, 0] >= 84) & (hsv[:, :, 0] <= 112) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 180)).mean()
    return float(cyan) >= 0.035


def detect_minimap_heading(patch_rgb: np.ndarray) -> float | None:
    """Estimate compass heading from the cyan player arrow in a 72x72 minimap patch."""
    center = patch_rgb[22:50, 22:50]
    if center.shape[:2] != (28, 28):
        return None
    hsv = cv2.cvtColor(center, cv2.COLOR_RGB2HSV)
    cyan = (hsv[:, :, 0] >= 84) & (hsv[:, :, 0] <= 114) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 175)
    cyan = cv2.morphologyEx(cyan.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)) > 0
    ys, xs = np.nonzero(cyan)
    if len(xs) < 8:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    # The arrow tip is the farthest cyan pixel from the centroid; averaging the
    # farthest few pixels makes the estimate less sensitive to individual pixels.
    distances = np.hypot(xs - cx, ys - cy)
    tip = distances >= np.percentile(distances, 97)
    dx, dy = float((xs[tip] - cx).mean()), float((ys[tip] - cy).mean())
    return (math.degrees(math.atan2(dx, -dy))) % 360.0


def shortest_turn_deg(current_deg: float, target_deg: float) -> float:
    """Signed shortest compass turn; negative is left, positive is right."""
    return (target_deg - current_deg + 180.0) % 360.0 - 180.0


def extract_minimap_features(image: Image.Image, *, source: str = "live", rgb: np.ndarray | None = None) -> dict[str, Any]:
    """Extract spatial, layer-brightness, color, and quest-ring features from a minimap."""
    geom = LIVE_MINIMAP_GEOM if source == "live" else VIDEO_ZOOM_MINIMAP_GEOM
    patch = _crop_minimap_rgb(image, geom, rgb)
    valid = has_minimap_player_arrow(patch)
    heading: float | None = None
    heading_confidence = 0.0
    if source == "live" and valid:
        try:
            full_rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
            if full_rgb.shape[0] >= 480 and full_rgb.shape[1] >= 800:
                from .p28_heading import measure_avatar
                av = measure_avatar(full_rgb)
                if av.get("deg") is not None and float(av.get("confidence") or 0.0) >= 0.55:
                    heading = float(av["deg"])
                    heading_confidence = float(av["confidence"])
        except Exception:
            heading = None
    if heading is None:
        heading = detect_minimap_heading(patch)

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    mask_bool = ANNULAR_MASK_72 > 0

    # 1. Layer brightness / darkness metrics (分层明暗变化)
    v_vals = hsv[:, :, 2][mask_bool].astype(np.float32)
    s_vals = hsv[:, :, 1][mask_bool].astype(np.float32)
    h_vals = hsv[:, :, 0][mask_bool].astype(np.float32)
    mean_v = float(v_vals.mean()) if v_vals.size else 0.0
    std_v = float(v_vals.std()) if v_vals.size else 0.0

    # Active-floor bright terrain mask: on Genshin multi-layer underground maps, the active
    # floor is noticeably brighter than darkened non-active floors!
    bright_thresh = max(88.0, mean_v + 12.0)
    bright_mask = ((hsv[:, :, 2] >= bright_thresh) & mask_bool).astype(np.uint8)
    bright_ratio = float(bright_mask[mask_bool].mean()) if v_vals.size else 0.0

    # Underground teal/blue-green terrain ratio & yellow quest-circle presence on minimap
    teal_ratio = float(((h_vals >= 75) & (h_vals <= 112) & (s_vals >= 45)).mean()) if v_vals.size else 0.0
    yellow_ring_ratio = float(
        ((h_vals >= 18) & (h_vals <= 42) & (s_vals >= 70) & (v_vals >= 115)).mean()
    ) if v_vals.size else 0.0

    if mean_v >= 135.0 and teal_ratio < 0.35:
        layer_label = "地表亮层"
    elif mean_v >= 102.0:
        layer_label = "遗迹中上层(较亮)"
    else:
        layer_label = "遗迹深层/暗层"

    # 2. Zero-mean spatial grayscale + Sobel edge patches for translation-tolerant matching
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0.7).astype(np.float32)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.hypot(gx, gy)
    edges = np.clip(edges / (edges[mask_bool].mean() + 1e-3), 0.0, 4.0).astype(np.float32)

    # Mask out center player arrow by filling inner circle with ring median
    inner_fill = float(np.median(gray_blur[mask_bool])) if v_vals.size else 90.0
    gray_clean = np.where(ANNULAR_MASK_72 > 0, gray_blur, inner_fill).astype(np.float32)
    edge_clean = np.where(ANNULAR_MASK_72 > 0, edges, 0.0).astype(np.float32)

    # 3. Compact HSV histogram (12 H-bins + 8 V-bins = 20-D L2-normalized vector)
    h_hist, _ = np.histogram(h_vals, bins=12, range=(0, 180))
    v_hist, _ = np.histogram(v_vals, bins=8, range=(0, 256))
    hist = np.concatenate([h_hist.astype(np.float32), v_hist.astype(np.float32)])
    norm = float(np.linalg.norm(hist)) + 1e-6
    hist = (hist / norm).astype(np.float32)

    return {
        "valid": bool(valid),
        "heading_deg": round(heading, 1) if heading is not None else None,
        "heading_confidence": heading_confidence,
        "gray72": gray_clean,
        "edge72": edge_clean,
        "bright72": bright_mask,
        "hist": hist,
        "mean_v": round(mean_v, 1),
        "std_v": round(std_v, 1),
        "bright_ratio": round(bright_ratio, 3),
        "teal_ratio": round(teal_ratio, 3),
        "yellow_ring_ratio": round(yellow_ring_ratio, 3),
        "in_quest_ring": bool(yellow_ring_ratio >= 0.055),
        "layer_label": layer_label,
    }


def _match_translation_ncc(live_72: np.ndarray, ref_72: np.ndarray) -> float:
    """Translation-tolerant NCC matching a 56x56 core of ref inside 72x72 live (allows ±8px shift)."""
    margin = (PATCH_SIZE - CORE_SIZE) // 2
    templ = ref_72 if ref_72.shape == (CORE_SIZE, CORE_SIZE) else ref_72[margin:margin + CORE_SIZE, margin:margin + CORE_SIZE]
    res = cv2.matchTemplate(live_72, templ, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    return float(max(0.0, min(1.0, max_val)))


def _bright_layer_iou(live_b: np.ndarray, ref_b: np.ndarray) -> float:
    """IoU of the active highlighted floor mask (directly compares vertical layer brightness layout)."""
    inter = float(np.logical_and(live_b > 0, ref_b > 0).sum())
    union = float(np.logical_or(live_b > 0, ref_b > 0).sum())
    if union < 20.0:
        return 0.5
    return inter / union


def locate_route_stage(tracker, stages, snapshot, image, hud):
    """Match a fresh minimap against the selected route, ignoring retrieval rank."""
    step_map = {}
    for stage in stages:
        for sid in stage.video_step_ids:
            step_map[sid] = stage if sid not in step_map else None
    if not step_map:
        return None
    loc = tracker.localize(image, quest_text=snapshot.get('objective'), distance_m=snapshot.get('distance_m'),
                           hud=hud, allowed_step_ids=tuple(step_map), heading_fresh=False)
    stage = step_map.get(loc.get('step_id'))
    if (not loc.get('ok') or loc.get('off_track') is not False or stage is None
            or not float(loc.get('confidence', 0)) >= .62):
        return None
    return {'stage_id': stage.stage_id, 'step_id': loc['step_id'], 'score': loc['confidence'],
            'timestamp': loc.get('timestamp'), 'source': 'hud_minimap'}


class GuideTracker:
    """Real-time programmatic walkthrough tracker indexed from video analysis frames."""

    def __init__(
        self,
        analysis_dir: Path = DEFAULT_GUIDE_ANALYSIS_DIR,
        *,
        min_step_index: int = 30,
    ) -> None:
        self.analysis_dir = Path(analysis_dir)
        self.min_step_index = min_step_index
        self.entries: list[dict[str, Any]] = []
        self.steps_by_id: dict[str, dict[str, Any]] = {}
        self.step_order: list[str] = []
        self._last_step_idx: int | None = None
        self._last_match_idx: int | None = None
        self.last_live_gray72: np.ndarray | None = None
        self._load_or_build_index()

    def _prepare_candidate_arrays(self) -> None:
        margin = (PATCH_SIZE - CORE_SIZE) // 2
        self._gray56 = np.stack([e["gray72"][margin:margin+CORE_SIZE, margin:margin+CORE_SIZE] for e in self.entries]).astype(np.float32) if self.entries else np.empty((0, CORE_SIZE, CORE_SIZE), np.float32)
        self._edge56 = np.stack([e["edge72"][margin:margin+CORE_SIZE, margin:margin+CORE_SIZE] for e in self.entries]).astype(np.float32) if self.entries else np.empty((0, CORE_SIZE, CORE_SIZE), np.float32)
        self._hist_matrix = np.stack([e["hist"] for e in self.entries]).astype(np.float32) if self.entries else np.empty((0, 20), np.float32)
        self._mean_v = np.asarray([e["mean_v"] for e in self.entries], dtype=np.float32)
        for i, entry in enumerate(self.entries):
            entry["gray56"] = self._gray56[i]
            entry["edge56"] = self._edge56[i]

    def set_stage_hint(self, step_id: str) -> None:
        """Anchor temporal matching to a route-controller/video step (no image required)."""
        if step_id not in self.step_order:
            raise ValueError(f"Unknown video step: {step_id}")
        self._last_step_idx = self.step_order.index(step_id)

    def reset_window(self) -> None:
        self._last_step_idx = None
        self._last_match_idx = None

    def _cache_paths(self) -> tuple[Path, Path]:
        return self.analysis_dir / "minimap_index.json", self.analysis_dir / "minimap_index.npz"

    def _load_or_build_index(self) -> None:
        steps_file = self.analysis_dir / "steps.jsonl"
        if not steps_file.is_file():
            self._prepare_candidate_arrays()
            return
        steps: list[dict[str, Any]] = []
        for line in steps_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = str(obj.get("id", ""))
            try:
                num = int(sid.split("-")[-1])
            except ValueError:
                num = 0
            if num < self.min_step_index:
                continue
            steps.append(obj)
            self.steps_by_id[sid] = obj
            self.step_order.append(sid)

        # Prefer dense trajectory index when available (falls back cleanly to sparse minimap_index).
        try:
            from .guide_trajectory import load_or_build_trajectory
            traj_entries = load_or_build_trajectory(
                self.analysis_dir,
                min_step_index=self.min_step_index,
                extract_features_fn=extract_minimap_features,
            )
            if traj_entries:
                self.entries = traj_entries
                self._prepare_candidate_arrays()
                return
        except Exception:
            pass

        meta_path, npz_path = self._cache_paths()
        if meta_path.is_file() and npz_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("min_step_index") == self.min_step_index and meta.get("version") == 2:
                    arrays = np.load(npz_path)
                    grays = arrays["gray72"]
                    edges = arrays["edge72"]
                    brights = arrays["bright72"]
                    hists = arrays["hist"]
                    for i, row in enumerate(meta["entries"]):
                        self.entries.append({
                            **row,
                            "gray72": grays[i],
                            "edge72": edges[i],
                            "bright72": brights[i],
                            "hist": hists[i],
                        })
                    self._prepare_candidate_arrays()
                    return
            except Exception:
                self.entries.clear()

        # Build index offline from evidence keyframes in steps.jsonl
        meta_rows: list[dict[str, Any]] = []
        grays_list: list[np.ndarray] = []
        edges_list: list[np.ndarray] = []
        brights_list: list[np.ndarray] = []
        hists_list: list[np.ndarray] = []
        seen_paths: set[str] = set()

        for step_idx, step in enumerate(steps):
            sid = step["id"]
            for ef in step.get("evidence_frames") or []:
                rel = ef.get("path")
                if not rel or rel in seen_paths:
                    continue
                img_path = self.analysis_dir / rel
                if not img_path.is_file():
                    continue
                seen_paths.add(rel)
                try:
                    with Image.open(img_path) as im:
                        feat = extract_minimap_features(im, source="video")
                except Exception:
                    continue
                if not feat["valid"]:
                    continue
                row = {
                    "step_id": sid,
                    "step_idx": step_idx,
                    "timestamp": ef.get("timestamp", ""),
                    "frame_path": rel,
                    "objective": step.get("objective", ""),
                    "mean_v": feat["mean_v"],
                    "bright_ratio": feat["bright_ratio"],
                    "teal_ratio": feat["teal_ratio"],
                    "yellow_ring_ratio": feat["yellow_ring_ratio"],
                    "in_quest_ring": feat["in_quest_ring"],
                    "layer_label": feat["layer_label"],
                    "heading_deg": feat["heading_deg"],
                    "lookahead_heading_deg": feat["heading_deg"],
                }
                meta_rows.append(row)
                grays_list.append(feat["gray72"])
                edges_list.append(feat["edge72"])
                brights_list.append(feat["bright72"])
                hists_list.append(feat["hist"])
                self.entries.append({
                    **row,
                    "gray72": feat["gray72"],
                    "edge72": feat["edge72"],
                    "bright72": feat["bright72"],
                    "hist": feat["hist"],
                })

        if meta_rows:
            meta_path.write_text(
                json.dumps({"version": 2, "min_step_index": self.min_step_index, "entries": meta_rows}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            np.savez_compressed(
                npz_path,
                gray72=np.stack(grays_list, axis=0),
                edge72=np.stack(edges_list, axis=0),
                bright72=np.stack(brights_list, axis=0),
                hist=np.stack(hists_list, axis=0),
            )
        self._prepare_candidate_arrays()

    def _resolve_entry_frame_abs(self, entry: dict[str, Any]) -> str | None:
        rel = entry.get("frame_path")
        if not rel:
            return None
        p = Path(rel)
        cand = p if p.is_absolute() else (self.analysis_dir / p)
        try:
            resolved = cand.resolve()
            return str(resolved) if resolved.is_file() else None
        except OSError:
            return None

    def _lookahead_frame_abs(self, matched_idx: int) -> str | None:
        if not (0 <= matched_idx < len(self.entries)):
            return None
        cur_step_idx = self.entries[matched_idx].get("step_idx", 0)
        for offset in (2, 1, 0):
            j = matched_idx + offset
            if 0 <= j < len(self.entries):
                cand_entry = self.entries[j]
                if cand_entry.get("step_idx", cur_step_idx) <= cur_step_idx + 1:
                    path = self._resolve_entry_frame_abs(cand_entry)
                    if path:
                        return path
        return None

    def localize(
        self,
        live_image: Image.Image,
        *,
        quest_text: str | None = None,
        distance_m: int | None = None,
        hud: dict[str, Any] | None = None,
        rgb: np.ndarray | None = None,
        allow_jump: bool = False,
        allowed_step_ids: tuple[str, ...] | list[str] | set[str] | None = None,
        heading_fresh: bool = True,
    ) -> dict[str, Any]:
        """Match live minimap + layer brightness + quest state against walkthrough frames."""
        t0 = time.monotonic()
        if not self.entries:
            return {"ok": False, "reason": "empty_guide_index"}
        hud = hud if hud is not None else inspect_hud(live_image)
        if not hud.get("hp_bar_present"):
            return {"ok": False, "reason": "not_in_world_hud"}

        live = extract_minimap_features(live_image, source="live", rgb=rgb)
        if not live["valid"]:
            self.last_live_gray72 = None
            return {"ok": False, "reason": "minimap_arrow_not_visible"}
        self.last_live_gray72 = live["gray72"]

        scored: list[tuple[float, int, dict[str, Any], dict[str, float]]] = []
        q_hint = (quest_text or "").strip()
        allowed_set = {str(s) for s in allowed_step_ids if s} if allowed_step_ids else set()

        hist_sims = self._hist_matrix @ live["hist"]
        hist_sims = np.maximum(0.0, hist_sims)
        v_sims = np.maximum(0.0, 1.0 - np.abs(self._mean_v - live["mean_v"]) / 85.0)
        rank = hist_sims + v_sims
        if ("激活台座" in q_hint or "荧光" in q_hint) and (
            not live["in_quest_ring"] or (distance_m is not None and distance_m >= 100)
        ):
            # Include the approaching upper route before expensive visual matching;
            # applying this prior only after selection can starve it of candidates.
            rank = rank + np.asarray([
                0.7 if "V1-030" <= e["step_id"] <= "V1-035" else
                -0.7 if "V1-037" <= e["step_id"] <= "V1-039" else -0.3
                for e in self.entries], dtype=np.float32)

        in_window_indices = [i for i, e in enumerate(self.entries) if e["step_id"] in allowed_set] if allowed_set else []
        if in_window_indices:
            candidates = set(in_window_indices)
            if allow_jump:
                count = min(10, len(self.entries))
                candidates.update(np.argpartition(rank, -count)[-count:].tolist())
        else:
            count = min(24, len(self.entries))
            candidates = set(np.argpartition(rank, -count)[-count:].tolist())
            if self._last_step_idx is not None:
                candidates.update(i for i, e in enumerate(self.entries)
                                  if self._last_step_idx - 1 <= e["step_idx"] <= self._last_step_idx + 3)

        for i in sorted(candidates):
            entry = self.entries[i]
            ncc_gray = _match_translation_ncc(live["gray72"], self._gray56[i])
            ncc_edge = _match_translation_ncc(live["edge72"], self._edge56[i])
            layer_iou = _bright_layer_iou(live["bright72"], entry["bright72"])
            v_sim = float(v_sims[i])
            hist_sim = float(hist_sims[i])

            # Quest-ring agreement bonus (inside yellow circle vs approaching outside)
            ring_bonus = 0.06 if (live["in_quest_ring"] == entry["in_quest_ring"]) else -0.04

            # Quest text stage prior when quest_text is known (e.g., "激活台座" vs "离开遗迹" vs "返回新基捷城")
            quest_bonus = 0.0
            if q_hint:
                sid = entry["step_id"]
                if "激活台座" in q_hint or "荧光" in q_hint:
                    if sid in {"V1-030", "V1-031", "V1-032", "V1-033", "V1-034", "V1-035", "V1-036"}:
                        quest_bonus = 0.07
                    elif sid == "V1-037":
                        # Never tell the agent to descend to the lower mirror while still approaching
                        # along the upper bridge outside the quest ring!
                        if (not live["in_quest_ring"]) or (isinstance(distance_m, int) and distance_m >= 15):
                            quest_bonus = -0.25
                        else:
                            quest_bonus = 0.05
                    elif sid >= "V1-040":
                        quest_bonus = -0.10
                elif "树妖" in q_hint or "守卫" in q_hint:
                    quest_bonus = 0.10 if sid in {"V1-037", "V1-038"} else -0.05
                elif "棱晶" in q_hint or "圣物" in q_hint:
                    quest_bonus = 0.10 if sid in {"V1-039", "V1-040", "V1-041"} else -0.05
                elif "离开遗迹" in q_hint or "晶树" in q_hint or "水流" in q_hint:
                    quest_bonus = 0.09 if sid in {"V1-040", "V1-041", "V1-042", "V1-043", "V1-044"} else -0.05
                elif "新基捷城" in q_hint:
                    quest_bonus = 0.12 if sid == "V1-045" else -0.06

            if ("激活台座" in q_hint or "荧光" in q_hint) and (
                not live["in_quest_ring"] or (distance_m is not None and distance_m >= 100)
            ):
                if "V1-030" <= entry["step_id"] <= "V1-035":
                    quest_bonus += 0.15
                elif "V1-037" <= entry["step_id"] <= "V1-039":
                    quest_bonus = -0.30

            # Enforce allowed_step_ids stage window unless allow_jump has overwhelming visual match.
            window_penalty = 0.0
            if in_window_indices and entry["step_id"] not in allowed_set:
                if (not allow_jump) or ((ncc_gray + ncc_edge) / 2 < 0.80):
                    window_penalty = -0.45
            elif self._last_step_idx is not None and not allow_jump:
                if not self._last_step_idx - 1 <= entry["step_idx"] <= self._last_step_idx + 2:
                    if (ncc_gray + ncc_edge) / 2 < 0.78:
                        window_penalty = -0.28

            # Mild temporal continuity prior (still allows instant jump after teleport!)
            cont_bonus = 0.0
            if self._last_step_idx is not None:
                diff = entry["step_idx"] - self._last_step_idx
                if 0 <= diff <= 2:
                    cont_bonus = 0.04
                elif diff == -1:
                    cont_bonus = 0.02

            total = (
                0.38 * ncc_gray
                + 0.22 * ncc_edge
                + 0.16 * layer_iou
                + 0.12 * v_sim
                + 0.12 * hist_sim
                + ring_bonus
                + quest_bonus
                + cont_bonus
                + window_penalty
            )
            scored.append((
                total,
                i,
                entry,
                {
                    "ncc_gray": round(ncc_gray, 3),
                    "ncc_edge": round(ncc_edge, 3),
                    "layer_iou": round(layer_iou, 3),
                    "v_sim": round(v_sim, 3),
                    "hist_sim": round(hist_sim, 3),
                },
            ))

        scored.sort(key=lambda item: -item[0])
        best_score, best_idx, best_entry, parts = scored[0]
        # Hysteresis: adjacent trajectory frames of one step can differ in lookahead
        # heading by ~90 degrees; flipping anchors step-to-step causes turn ping-pong.
        # Keep the previous anchor unless the new one wins by a clear margin.
        prev_idx = self._last_match_idx
        if prev_idx is not None and prev_idx != best_idx:
            for total, idx, entry, prev_parts in scored:
                if idx == prev_idx:
                    in_window = not allowed_set or entry["step_id"] in allowed_set
                    if (in_window or allow_jump) and total >= best_score - 0.05:
                        best_score, best_idx, best_entry, parts = total, idx, entry, prev_parts
                    break
        self._last_match_idx = best_idx
        self._last_step_idx = best_entry["step_idx"]

        sid = best_entry["step_id"]
        step_meta = self.steps_by_id.get(sid, {})
        next_sid = None
        if sid in self.step_order:
            pos = self.step_order.index(sid)
            if pos + 1 < len(self.step_order):
                next_sid = self.step_order[pos + 1]
        next_obj = (self.steps_by_id.get(next_sid) or {}).get("objective", "") if next_sid else ""

        ref_mean_v = float(best_entry.get("mean_v", live["mean_v"]))
        v_delta = abs(float(live["mean_v"]) - ref_mean_v)
        spatial_sim = 0.5 * (float(parts["ncc_gray"]) + float(parts["ncc_edge"]))
        # Evaluate off_track from pure visual spatial match so quest priors never mask a wrong anchor.
        off_track = bool(spatial_sim < 0.45 or best_score < 0.58 or v_delta > 35.0)
        deviation_score = round(min(1.0, max(0.0, 0.75 * max(0.0, 1.0 - spatial_sim) + 0.25 * min(1.0, v_delta / 60.0))), 3)

        target_heading = best_entry.get("lookahead_heading_deg")
        if target_heading is None:
            target_heading = best_entry.get("heading_deg")
        target_heading_deg = round(float(target_heading), 1) if target_heading is not None else None
        matched_frame_abs = self._resolve_entry_frame_abs(best_entry)
        lookahead_frame_abs = self._lookahead_frame_abs(best_idx) or matched_frame_abs

        # Compose concise live walkthrough card for LLM fast visual cross-verification
        landmarks = str(step_meta.get("start_landmarks") or "")[:60]
        path_txt = str(step_meta.get("path") or "")[:130]
        cam_txt = str((step_meta.get("camera_reference") or {}).get("screen_relative") or "")[:80]
        stop_txt = str(step_meta.get("stop_condition") or "")[:60]
        if sid == "V1-030" and not live["in_quest_ring"]:
            if isinstance(distance_m, int) and distance_m < 25:
                path_txt = "已近尖塔/宽石阶：右转对准两段宽石阶上至西南高台首镜处，注意平台边缘勿坠落"
            elif isinstance(distance_m, int) and distance_m < 76:
                path_txt = "已在西向石桥/廊道上：面向前方开阔石桥与蓝色菱形前进（左侧为岩壁、右侧为栏杆，严禁再左转撞墙），沿宽步道至尖塔右侧准备上两段宽石阶"
            elif distance_m is None or distance_m >= 76:
                path_txt = (
                    "跟着小的蓝色任务追踪点沿上层石桥与石阶前往第一个折光机关"
                    "（注意找小的任务追踪点，沿开阔桥面行走，勿跳下层水厅、勿贴墙原地转圈）"
                )
        ring_zh = "黄色任务圈内" if live["in_quest_ring"] else "任务圈外/接近中"
        dist_zh = f", 距离={distance_m}m" if isinstance(distance_m, int) else ""
        # The live minimap arrow only refreshes after the character actually moves;
        # right after a turn/look it reports a stale bearing, so only trust it when fresh.
        live_heading = live["heading_deg"] if heading_fresh else None
        heading_zh = ""
        if target_heading_deg is not None and live_heading is not None and not off_track:
            td = shortest_turn_deg(float(live_heading), target_heading_deg)
            heading_zh = f"；轨迹前瞻航向={target_heading_deg:.0f}°(差{td:+.0f}°)"
        off_zh = "【偏离预警：小地图匹配低或分层偏差大，禁大步直冲】" if off_track else ""

        guide_card = (
            f"{off_zh}匹配攻略节点={sid}「{best_entry['objective']}」(帧{best_entry['timestamp']}, 匹配度={best_score:.2f}, "
            f"分层={live['layer_label']} L={live['mean_v']}, {ring_zh}{dist_zh})。"
            f"参考地标：{landmarks}；本步路线：{path_txt}"
            + heading_zh
            + (f"；镜头参考：{cam_txt}" if cam_txt else "")
            + (f"；完成判据：{stop_txt}" if stop_txt else "")
            + (f"；下一步预告：{next_sid}「{next_obj}」" if next_sid else "")
            + "。请用当前全屏画面快速交叉验证位置与地标后再决策！"
        )

        return {
            "ok": True,
            "step_id": sid,
            "objective": best_entry["objective"],
            "frame_path": best_entry["frame_path"],
            "timestamp": best_entry["timestamp"],
            "confidence": round(float(best_score), 3),
            "layer_label": live["layer_label"],
            "heading_deg": live_heading,
            "target_heading_deg": target_heading_deg,
            "mean_v": live["mean_v"],
            "ref_mean_v": round(ref_mean_v, 1),
            "off_track": off_track,
            "deviation_score": deviation_score,
            "matched_frame_abs": matched_frame_abs,
            "lookahead_frame_abs": lookahead_frame_abs,
            "trajectory_idx": best_idx,
            "in_quest_ring": live["in_quest_ring"],
            "components": parts,
            "next_step_id": next_sid,
            "next_objective": next_obj,
            "top3": [
                {"step_id": e["step_id"], "ts": e["timestamp"], "score": round(s, 3), "obj": e["objective"]}
                for s, _, e, _ in scored[:3]
            ],
            "guide_card": guide_card,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }
