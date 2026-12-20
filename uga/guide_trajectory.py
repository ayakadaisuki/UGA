from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from .path_progress import parse_video_timestamp


def estimate_minimap_shift(prev_gray72: np.ndarray, next_gray72: np.ndarray) -> tuple[float, float, float]:
    """Match previous terrain core in next minimap; return image-space translation and NCC."""
    core = np.asarray(prev_gray72, dtype=np.float32)[10:62, 10:62]
    target = np.asarray(next_gray72, dtype=np.float32)
    _, corr, _, loc = cv2.minMaxLoc(cv2.matchTemplate(target, core, cv2.TM_CCOEFF_NORMED))
    return float(loc[0] - 10), float(loc[1] - 10), float(corr)


def shift_to_compass_deg(shift_x: float, shift_y: float) -> float:
    return math.degrees(math.atan2(-shift_x, shift_y)) % 360.0


def match_path_anchor(live: dict, anchors: list, *, forward_fresh: bool = False) -> dict | None:
    from .guide_tracker import shortest_turn_deg

    if not live['valid'] or live['std_v'] < 8:
        return None
    matches = []
    timed = []
    for index, reference, terrain in anchors:
        if not terrain['valid'] or terrain['std_v'] < 8 or not reference.get('path_hint'):
            continue
        if 'timestamp' in reference:
            seconds = parse_video_timestamp(reference['timestamp'])
            if seconds is None:
                continue
            timed.append((seconds, index, reference))
        if abs(live['mean_v'] - terrain['mean_v']) > 12:
            continue
        x, y, corr = estimate_minimap_shift(live['gray72'], terrain['gray72'])
        distance = math.hypot(x, y)
        if corr >= 0.88 and distance <= 3:
            matches.append((corr - 0.04 * distance, index, reference, x, y, corr))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    score, index, reference, x, y, corr = matches[0]
    if len(matches) > 1 and score - matches[1][0] < 0.02:
        return None
    result = {'reference_index': index, 'ncc': round(corr, 4), 'shift_px': [x, y],
              'hint': reference['path_hint'], 'arrival_candidate': reference.get('role') == 'arrival'}
    result['reference_source'] = 'video' if 'timestamp' in reference else 'live'
    if 'timestamp' in reference:
        result['timestamp'] = reference['timestamp']
        if not result['arrival_candidate']:
            next_reference = _next_video_reference(timed, index)
            if next_reference:
                result['next_video_reference'] = next_reference
    if reference.get('video_marker'):
        result['video_marker'] = reference['video_marker']
    bearing = reference.get('path_bearing')
    if (forward_fresh and bearing is not None and live.get('heading_deg') is not None
            and live.get('heading_confidence', 0) >= 0.6):
        error = shortest_turn_deg(live['heading_deg'], bearing)
        result.update(heading_deg=live['heading_deg'], bearing=bearing, turn_error_deg=round(error, 1))
    return result


def _next_video_reference(timed: list, current_index: int) -> dict | None:
    """Return the next unique timed landmark in this route block, never by list order."""
    current = [seconds for seconds, index, _ in timed if index == current_index]
    if len(current) != 1:
        return None
    now = current[0]
    if sum(seconds == now for seconds, _, _ in timed) != 1:
        return None
    next_time = min((seconds for seconds, _, _ in timed if seconds > now), default=None)
    next_rows = [(index, ref) for seconds, index, ref in timed if seconds == next_time]
    if len(next_rows) != 1:
        return None
    index, reference = next_rows[0]
    return {'reference_index': index, 'timestamp': reference['timestamp'],
            'hint': reference['path_hint']}


def _seconds(value: Any) -> float | None:
    if isinstance(value, (float, int)):
        return float(value)
    if not value:
        return None
    try:
        parts = str(value).split(":")
        return float(parts[-1]) + (int(parts[-2]) * 60 if len(parts) > 1 else 0) + (int(parts[-3]) * 3600 if len(parts) > 2 else 0)
    except (TypeError, ValueError):
        return None


def _step_number(row: dict[str, Any]) -> int:
    try:
        return int(str(row.get("id", "")).split("-")[-1])
    except ValueError:
        return 0


def load_or_build_trajectory(analysis_dir: Path, *, min_step_index: int = 30, extract_features_fn=None) -> list[dict[str, Any]]:
    analysis_dir = Path(analysis_dir)
    steps_path = analysis_dir / "steps.jsonl"
    steps = [json.loads(line) for line in steps_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()] if steps_path.is_file() else []
    steps = [s for s in steps if _step_number(s) >= min_step_index]
    meta_path, npz_path = analysis_dir / "trajectory_index.json", analysis_dir / "trajectory_index.npz"
    if meta_path.is_file() and npz_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("version") == 1 and meta.get("min_step_index") == min_step_index:
                with np.load(npz_path) as arrays:
                    if len(meta["entries"]) == len(arrays["gray72"]):
                        return [{**row, **{k: arrays[k][i] for k in ("gray72", "edge72", "bright72", "hist")}} for i, row in enumerate(meta["entries"])]
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    if extract_features_fn is None:
        from .guide_tracker import extract_minimap_features
        extract_features_fn = extract_minimap_features
    frames: dict[str, dict[str, Any]] = {}
    manifest = analysis_dir / "frame_manifest.jsonl"
    ranges = []
    for idx, step in enumerate(steps):
        tr = step.get("video_time_range") or {}
        start, end = _seconds(tr.get("start_seconds", tr.get("start"))), _seconds(tr.get("end_seconds", tr.get("end")))
        ranges.append((start, end, idx, step))
        for ef in step.get("evidence_frames") or []:
            path = ef.get("path")
            if path:
                frames[str(path)] = {**ef, "path": path}
    valid_starts = [r[0] for r in ranges if r[0] is not None]
    valid_ends = [r[1] for r in ranges if r[1] is not None]
    min_ts = min(valid_starts) if valid_starts else None
    max_ts = max(valid_ends) if valid_ends else None
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                f = json.loads(line)
                ts_f = _seconds(f.get("time_seconds", f.get("timestamp")))
                if f.get("group") == "current" and f.get("path") not in frames:
                    if ts_f is not None and min_ts is not None and ts_f < min_ts:
                        continue
                    if ts_f is not None and max_ts is not None and ts_f > max_ts:
                        continue
                    frames[str(f.get("path"))] = f
    ordered = sorted((f for f in frames.values() if f.get("path") and (analysis_dir / f["path"]).is_file()), key=lambda f: _seconds(f.get("time_seconds", f.get("timestamp"))) or 0)
    enriched = []
    for frame in ordered:
        ts = _seconds(frame.get("time_seconds", frame.get("timestamp")))
        containing = [r for r in ranges if ts is not None and r[0] is not None and r[1] is not None and r[0] <= ts <= r[1]]
        if containing:
            _, _, step_idx, step = containing[0]
        else:
            nearest = min(((abs(_seconds(ef.get("time_seconds", ef.get("timestamp"))) - ts), i, s) for i, s in enumerate(steps) for ef in (s.get("evidence_frames") or []) if ts is not None and _seconds(ef.get("time_seconds", ef.get("timestamp"))) is not None), default=(0, 0, {}))
            _, step_idx, step = nearest
        enriched.append((frame, ts, step_idx, step))
    features, rows = [], []
    for frame, ts, idx, step in enriched:
        try:
            with Image.open(analysis_dir / frame["path"]) as im:
                feat = extract_features_fn(im, source="video")
        except Exception:
            continue
        if not feat.get("valid"):
            continue
        row = {"step_id": step.get("id", ""), "step_idx": idx, "timestamp": frame.get("timestamp", ""), "time_seconds": ts, "frame_path": frame["path"], "objective": step.get("objective", ""), "mean_v": feat.get("mean_v", 0), "bright_ratio": feat.get("bright_ratio", 0), "teal_ratio": feat.get("teal_ratio", 0), "yellow_ring_ratio": feat.get("yellow_ring_ratio", 0), "in_quest_ring": feat.get("in_quest_ring", False), "layer_label": feat.get("layer_label", ""), "heading_deg": feat.get("heading_deg"), "lookahead_heading_deg": None}
        rows.append(row); features.append(feat)
    edges = []
    for i in range(max(0, len(rows)-1)):
        dt = (rows[i+1]["time_seconds"] or 0) - (rows[i]["time_seconds"] or 0)
        if dt <= 6 and abs(float(rows[i]["mean_v"]) - float(rows[i+1]["mean_v"])) <= 28:
            edges.append(estimate_minimap_shift(features[i]["gray72"], features[i+1]["gray72"]))
        else:
            edges.append((0., 0., 0.))
    for i, row in enumerate(rows):
        sx = sy = 0.0
        for j in range(i, min(i + 6, len(edges))):
            dt = (rows[j + 1]["time_seconds"] or 0) - (rows[j]["time_seconds"] or 0)
            if dt > 6 or rows[j + 1]["step_idx"] > rows[j]["step_idx"] + 1:
                break
            if edges[j][2] < 0.45:
                # If already accumulated movement, stop before a scene/layer jump; otherwise keep scanning past a pause.
                if math.hypot(sx, sy) >= 1.5:
                    break
                continue
            sx += edges[j][0]
            sy += edges[j][1]
            if j >= i + 2 and math.hypot(sx, sy) >= 2.0:
                break
        row["lookahead_heading_deg"] = (
            round(shift_to_compass_deg(sx, sy), 1)
            if math.hypot(sx, sy) >= 1.5
            else (round(float(row["heading_deg"]), 1) if row["heading_deg"] is not None else None)
        )
    if not rows:
        return []
    arrays = {k: np.asarray([f[k] for f in features]) for k in ("gray72", "edge72", "bright72", "hist")}
    meta_path.write_text(json.dumps({"version": 1, "min_step_index": min_step_index, "entries": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(npz_path, **arrays)
    return [{**row, **{k: arrays[k][i] for k in arrays}} for i, row in enumerate(rows)]


def extract_video_frames(video_path: Path, out_dir: Path, *, fps: float = 1.5, start_s: float = 0.0, end_s: float | None = None) -> list[dict[str, Any]]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise ValueError(f"Cannot open video: {video_path}")
    interval = 1.0 / max(float(fps), 0.01); manifest = []
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1e-6)
    limit = min(duration, end_s) if end_s is not None else duration
    t = max(0., start_s)
    while t <= limit:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, frame = cap.read()
        if ok:
            name = f"video_{int(round(t*1000)):010d}.jpg"
            cv2.imwrite(str(out_dir / name), frame)
            manifest.append({"time_seconds": t, "timestamp": f"{int(t//60):02d}:{t%60:06.3f}", "path": name, "group": "current"})
        t += interval
    cap.release()
    (out_dir / "frame_manifest.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in manifest), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--min-step-index", type=int, default=30)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--fps", type=float, default=1.5)
    args = parser.parse_args()
    if args.video: extract_video_frames(args.video, args.analysis_dir, fps=args.fps)
    if args.rebuild:
        for name in ("trajectory_index.json", "trajectory_index.npz"):
            (args.analysis_dir / name).unlink(missing_ok=True)
    print(f"Indexed {len(load_or_build_trajectory(args.analysis_dir, min_step_index=args.min_step_index))} trajectory frames")


if __name__ == "__main__":
    main()
