"""Top-left quest tracker OCR and objective-change watcher for autonomous quest tracking."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from PIL import Image, ImageFilter

# Start between the blue marker and the text, which otherwise merge during OCR.
QUEST_TRACKER_BOX = (0.042, 0.20, 0.28, 0.35)
_DIST_RE = re.compile(r"(?<![\d.,])(\d{1,4})\s*[mM米]\b")
_NOISE_RE = re.compile(r"^[\W_]+$")


def extract_quest_tracker_roi(image: Image.Image, box: tuple[float, float, float, float] = QUEST_TRACKER_BOX) -> Image.Image:
    w, h = image.size
    x0 = max(0, min(w - 1, int(round(w * box[0]))))
    y0 = max(0, min(h - 1, int(round(h * box[1]))))
    x1 = max(x0 + 1, min(w, int(round(w * box[2]))))
    y1 = max(y0 + 1, min(h, int(round(h * box[3]))))
    crop = image.convert("RGB").crop((x0, y0, x1, y1))
    roi = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.BICUBIC)
    if box == QUEST_TRACKER_BOX:
        # Restore small meter glyphs blurred by resampling. Leave the objective alone.
        lower = (0, round(roi.height * .4), roi.width, roi.height)
        # Strong sharpening can erase a digit on native 720p captures.
        strength = 160 if h < 720 else 80
        roi.paste(roi.crop(lower).filter(ImageFilter.UnsharpMask(2, strength, 3)), lower)
    return roi


def _group_ocr_lines(items: list[dict[str, Any]]) -> list[str]:
    entries: list[tuple[float, float, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        bbox = item.get("bbox") or item.get("box")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 2:
            x = float(bbox[0])
            y = float(bbox[1])
        else:
            x = float(item.get("x", 0.0))
            y = float(item.get("y", len(entries) * 24.0))
        entries.append((y, x, text))
    if not entries:
        return []
    entries.sort(key=lambda t: (t[0], t[1]))
    normalized = max(e[0] for e in entries) <= 1.5
    y_gap = 0.08 if normalized else 18.0
    lines: list[list[tuple[float, float, str]]] = []
    for entry in entries:
        if not lines or abs(entry[0] - lines[-1][0][0]) > y_gap:
            lines.append([entry])
        else:
            lines[-1].append(entry)
    result: list[str] = []
    for line in lines:
        line.sort(key=lambda t: t[1])
        joined = "".join(part[2] for part in line).strip()
        if joined and not _NOISE_RE.match(joined):
            result.append(joined)
    return result


def _normalize_meter_line(line: str) -> str:
    # OCR can split the digits or confuse a final 1 with l/I. Only join a
    # standalone meter label, never unrelated numbers in an objective.
    compact = re.sub(r'\s+', '', line)
    if re.fullmatch(r'\d{1,3}[lI][mM米]', compact):
        return re.sub('[lI]', '1', compact)
    return compact if re.fullmatch(r'\d+[mM米]', compact) else line


def parse_quest_lines(lines: list[str]) -> dict[str, Any]:
    cleaned = [re.sub(r"\s+", " ", line).strip() for line in lines if line and line.strip()]
    distance_m: int | None = None
    in_quest_area = False
    different_layer = False
    text_lines: list[str] = []
    for line in cleaned:
        line = _normalize_meter_line(line)
        dist_match = _DIST_RE.search(line)
        if dist_match and distance_m is None:
            distance_m = int(dist_match.group(1))
            line = _DIST_RE.sub("", line).strip(" ·•-:：")
        status = re.sub(r"\s+", "", line)
        if status == '已到达任务区域':
            in_quest_area = True
            continue
        if status in {"位于其它地图层级", "位于其他地图层级"}:
            different_layer = True
            continue
        # A broken left edge can leave just punctuation and a suffix of the objective.
        if len(line) >= 2 and not re.match(r"^(?:[」』]|[、，,。]\s*['’\"])", line):
            text_lines.append(line)

    title = ""
    objective = ""
    if len(text_lines) == 1:
        objective = text_lines[0]
    elif len(text_lines) >= 2:
        if distance_m is not None and len(text_lines) == 2 and len(text_lines[0]) <= 14:
            title, objective = text_lines[0], text_lines[1]
        else:
            objective = text_lines[0]
            if len(text_lines) >= 2 and len(text_lines[1]) > len(objective):
                title, objective = text_lines[0], text_lines[1]

    visible = bool(objective or title or distance_m is not None or in_quest_area or different_layer)
    return {
        "visible": visible,
        "title": title,
        "objective": objective,
        "distance_m": None if in_quest_area else distance_m,
        "in_quest_area": in_quest_area,
        "different_layer": different_layer,
        "raw_lines": cleaned,
    }


def read_quest_tracker(
    image: Image.Image,
    *,
    ocr_fn: Callable[[Image.Image], list[dict[str, Any]]] | None = None,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    started = time.monotonic()
    roi = extract_quest_tracker_roi(image)
    try:
        if ocr_fn is None:
            from .map_vision import windows_native_ocr
            items = windows_native_ocr(roi, timeout_s=timeout_s) or []
        else:
            items = ocr_fn(roi) or []
    except Exception:
        return {**parse_quest_lines([]), 'ocr_error': True}
    result = parse_quest_lines(_group_ocr_lines(items))
    if (ocr_fn is not None or not result['objective'] or result['distance_m'] is not None
            or result['in_quest_area'] or result['different_layer']):
        return result

    # Retain the first few objective characters as layout context. Cropping to
    # only the digits made Windows OCR read 79 as 19 on saved 720p frames.
    w, h = image.size
    crop = image.crop((round(.041*w), round(.218*h), round(.125*w), round(.304*h)))
    remaining = timeout_s - (time.monotonic() - started)
    if remaining <= 0 or not crop.width or not crop.height:
        return result
    try:
        retry = windows_native_ocr(crop.convert('RGB').resize((540, 310)), timeout_s=remaining)
    except Exception:
        return result
    labels = [line for line in _group_ocr_lines(retry or []) if _DIST_RE.fullmatch(_normalize_meter_line(line))]
    if len(labels) == 1:
        result['distance_m'] = parse_quest_lines(labels)['distance_m']
        result['distance_retry_line'] = labels[0]
    return result


def read_marker_distance(image: Image.Image, at: list[float]) -> int | None:
    from .map_vision import windows_native_ocr

    # Resizing the whole HUD before isolating the label can merge a narrow
    # trailing 1 with the m (71m -> 7m). Crop at source resolution first.
    w, h = image.size
    x, y = round(at[0]*w), round(at[1]*h)
    half_width = max(1, round(w*18/1280))
    region = image.crop((x-half_width, y+round(h*13/720), x+half_width, y+round(h*31/720)))
    if region.height:
        words = windows_native_ocr(region.resize((144, 72)), timeout_s=1.5)
        lines = _group_ocr_lines(words or [])
        if len(lines) == 1:
            match = _DIST_RE.fullmatch(_normalize_meter_line(lines[0]))
            if match:
                return int(match.group(1))
    # Wider fallback for labels with additional digits or a unit at the edge.
    x, y = round(at[0] * 1536), round(at[1] * 864)
    region = image.resize((1536, 864)).crop((x - 24, y + 14, x + 24, y + 37))
    # At 4x, Windows OCR confuses the narrow 1 in 81m with a dotted i.
    words = windows_native_ocr(region.resize((288, 138)), timeout_s=1.5)
    lines = _group_ocr_lines(words or [])
    if len(lines) != 1:
        return None
    match = _DIST_RE.fullmatch(_normalize_meter_line(lines[0]))
    return int(match.group(1)) if match else None


def _tracker_key(text: str) -> str:
    # Windows OCR sometimes reads a Chinese opening quote as a standalone r.
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+[rR]\s+(?=[\u4e00-\u9fff]+」)", "", text)
    return re.sub(r"[\s「」『』]", "", text)


@dataclass
class QuestTrackerWatcher:
    last_title: str = ""
    last_objective: str = ""
    last_distance_m: int | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def update(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        title = str(snapshot.get("title") or "").strip()
        objective = str(snapshot.get("objective") or "").strip()
        distance_m = snapshot.get("distance_m")
        visible = bool(snapshot.get("visible"))
        objective_changed = bool(objective) and _tracker_key(objective) != _tracker_key(self.last_objective)
        title_changed = bool(title) and _tracker_key(title) != _tracker_key(self.last_title)
        distance_delta_m = (
            distance_m - self.last_distance_m
            if isinstance(distance_m, int) and isinstance(self.last_distance_m, int)
            else None
        )
        changed = objective_changed or title_changed
        if title:
            self.last_title = title
        if objective:
            self.last_objective = objective
        self.last_distance_m = distance_m if isinstance(distance_m, int) else None
        event = {
            "visible": visible,
            "title": title or self.last_title,
            "objective": objective or self.last_objective,
            "distance_m": distance_m,
            "in_quest_area": bool(snapshot.get('in_quest_area')),
            "changed": changed,
            "objective_changed": objective_changed,
            "title_changed": title_changed,
            "distance_delta_m": distance_delta_m,
        }
        self.history.append(event)
        return event
