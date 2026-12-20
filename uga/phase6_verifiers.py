"""Data-driven, fail-closed gameplay evidence helpers for Phase 6.

These classes observe OCR/visual signals and return recommendations only. They
never send input, click a confirmation, or treat model claims as evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image

OCRCallback = Callable[[Image.Image], Sequence[dict[str, Any]] | str | None]


def _normalize_text(value: Any) -> str:
    """Normalize common OCR spacing while preserving meaningful characters."""
    return re.sub(r"\s+", "", str(value or "")).casefold()


def _ocr_lines(value: Sequence[dict[str, Any]] | str | None) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"text": value}]
    if not isinstance(value, (list, tuple)):
        return []
    return [row for row in value if isinstance(row, dict) and str(row.get("text") or "").strip()]


def _read_ocr(image: Image.Image, ocr_fn: OCRCallback | None) -> list[dict[str, Any]]:
    if ocr_fn is None:
        from .map_vision import windows_native_ocr
        raw = windows_native_ocr(image)
    else:
        raw = ocr_fn(image)
    return _ocr_lines(raw)


def _line_position(row: dict[str, Any]) -> tuple[float, float] | None:
    try:
        if "x" in row and "y" in row:
            return float(row["x"]), float(row["y"])
        box = row.get("bbox")
        if isinstance(box, (tuple, list)) and len(box) == 4:
            return (float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2
    except (TypeError, ValueError):
        return None
    return None


def _to_rgb(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("expected RGB image")
    return np.ascontiguousarray(array[..., :3], dtype=np.uint8)


def detect_enemy_health_bar(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Conservative top-center red health-bar detector; unknown frames fail closed."""
    rgb = _to_rgb(image)
    h, w = rgb.shape[:2]
    if h < 90 or w < 160:
        return {"detected": False, "red_fraction": 0.0, "horizontal_span": 0.0, "valid_frame": False}
    roi = rgb[int(.035 * h):int(.14 * h), int(.25 * w):int(.75 * w)].astype(np.int16)
    red = (roi[..., 0] >= 155) & (roi[..., 0] - roi[..., 1] >= 65) & (roi[..., 0] - roi[..., 2] >= 50)
    col_coverage = red.mean(axis=0)
    active = col_coverage >= .12
    padded = np.pad(active.astype(np.int8), (1, 1))
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    longest = int((ends - starts).max()) if len(starts) else 0
    span = longest / max(1, roi.shape[1])
    ratio = float(red.mean())
    return {"detected": span >= .30 and ratio >= .06, "red_fraction": round(ratio, 4),
            "horizontal_span": round(span, 4), "valid_frame": True}


def detect_damage_red_frame(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Detect a red hit vignette at the outer frame, not isolated red scene pixels."""
    rgb = _to_rgb(image)
    h, w = rgb.shape[:2]
    if h < 90 or w < 160:
        return {"detected": False, "edge_red_fraction": 0.0, "valid_frame": False}
    band = max(2, int(min(h, w) * .045))
    edge = np.zeros((h, w), dtype=bool)
    edge[:band, :] = True
    edge[-band:, :] = True
    edge[:, :band] = True
    edge[:, -band:] = True
    red, green, blue = (rgb[..., i].astype(np.int16) for i in range(3))
    red_mask = (red >= 120) & (red - green >= 45) & (red - blue >= 35)
    ratio = float(red_mask[edge].mean()) if edge.any() else 0.0
    # Require broad edge coverage so a red subtitle or isolated effect is not combat.
    return {"detected": ratio >= .10, "edge_red_fraction": round(ratio, 4), "valid_frame": True}


def detect_build_entry_prompt(image: Image.Image, *, ocr_fn: OCRCallback | None = None) -> dict[str, Any]:
    """OCR the lower-right HUD for a T/build prompt; no match means unavailable."""
    w, h = image.size
    crop = image.convert("RGB").crop((int(w * .68), int(h * .66), w, h))
    try:
        rows = _read_ocr(crop, ocr_fn)
    except Exception:
        return {"available": False, "text": "", "reason": "ocr_failed"}
    text = " ".join(str(row.get("text") or "") for row in rows)
    compact = _normalize_text(text).replace("［", "[").replace("］", "]")
    available = bool(re.search(r"(?:\[?t\]?[^\n]{0,8}(?:建造|蓝图)|(?:建造|蓝图)[^\n]{0,8}\[?t\]?)", compact))
    return {"available": available, "text": text, "reason": "matched" if available else "prompt_not_found"}


def detect_interaction_prompt(image: Image.Image, *, ocr_fn: OCRCallback | None = None) -> dict[str, Any]:
    """OCR near the lower-center interaction HUD for the F-use/investigate prompt."""
    w, h = image.size
    crop = image.convert("RGB").crop((int(w * .30), int(h * .62), int(w * .78), int(h * .96)))
    try:
        rows = _read_ocr(crop, ocr_fn)
    except Exception:
        return {"text": "", "reason": "ocr_failed"}
    return {"text": " ".join(str(row.get("text") or "") for row in rows), "reason": "ocr"}


def detect_acquisition_notice(
    image: Image.Image,
    *,
    expected_keywords: Sequence[str] = (),
    ocr_fn: OCRCallback | None = None,
) -> dict[str, Any]:
    """OCR the notification band for a named acquisition receipt."""
    w, h = image.size
    crop = image.convert("RGB").crop((int(w * .15), int(h * .05), int(w * .85), int(h * .55)))
    try:
        rows = _read_ocr(crop, ocr_fn)
    except Exception:
        return {"detected": False, "text": "", "reason": "ocr_failed"}
    text = " ".join(str(row.get("text") or "") for row in rows)
    compact = _normalize_text(text)
    acquired = any(word in compact for word in ("获得", "获取", "已获得", "成功获得", "已获取"))
    expected = [_normalize_text(word) for word in expected_keywords if word]
    object_named = any(word in compact for word in ("蓝图", "建造", "道具", "物品"))
    target_matches = not expected or any(word in compact for word in expected)
    detected = acquired and (object_named or bool(expected)) and target_matches
    return {"detected": detected, "text": text,
            "reason": "matched" if detected else "acquisition_notice_not_verified"}


def _detect_green_banner(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Detect green completion lettering in the upper-left quest notification area."""
    rgb = _to_rgb(image)
    h, w = rgb.shape[:2]
    if h < 90 or w < 160:
        return {"detected": False, "green_ratio": 0.0, "horizontal_span": 0.0, "valid_frame": False}
    roi = rgb[int(.245 * h):int(.35 * h), int(.025 * w):int(.40 * w)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    green = cv2.inRange(hsv, np.array([35, 65, 90], np.uint8), np.array([92, 255, 255], np.uint8))
    green_ratio = float(cv2.countNonZero(green)) / max(1, green.size)
    active_columns = (green > 0).mean(axis=0) >= .025
    span = float(active_columns.mean()) if active_columns.size else 0.0
    return {"detected": green_ratio >= .01 and span >= .08,
            "green_ratio": round(green_ratio, 4), "horizontal_span": round(span, 4),
            "valid_frame": True}


@dataclass
class BlueprintAcquireVerifier:
    """Confirm acquisition notice or a newly available build entry on 2 frames."""

    required_frames: int = 2
    streak: int = 0
    passed: bool = False

    def __post_init__(self) -> None:
        self.required_frames = max(2, int(self.required_frames))

    def observe(
        self,
        *,
        build_entry_available: bool | None = None,
        acquisition_notice: str | bool | None = None,
        expected_keywords: Sequence[str] = (),
        has_build_entry: bool | None = None,
    ) -> dict[str, Any]:
        """Accept programmatic T-entry evidence or OCR text, never unknowns.

        ``has_build_entry`` is retained as a compatibility alias. If expected
        item names are supplied, the OCR acquisition notice must match one.
        """
        if build_entry_available is None:
            build_entry_available = has_build_entry
        notice_ok = False
        notice_text = ""
        if acquisition_notice is True:
            notice_ok = True
        elif isinstance(acquisition_notice, str):
            notice_text = _normalize_text(acquisition_notice)
            expected = [_normalize_text(word) for word in expected_keywords if word]
            has_acquire_verb = any(word in notice_text for word in ("获得", "获取", "已获得", "成功获得", "已获取"))
            has_object = bool(expected and any(word in notice_text for word in expected)) or any(
                word in notice_text for word in ("蓝图", "建造", "道具", "物品")
            )
            notice_ok = has_acquire_verb and has_object and (not expected or any(word in notice_text for word in expected))
        positive = build_entry_available is True or notice_ok
        if positive:
            self.streak += 1
            if self.streak >= self.required_frames:
                self.passed = True
        else:
            self.streak = 0
        status = "PASS" if self.passed else ("PENDING" if self.streak else "FAIL")
        return {
            "status": status,
            "verified": self.passed,
            "streak": self.streak,
            "build_entry_available": build_entry_available is True,
            "acquisition_notice_matched": notice_ok,
            "notice_text": str(acquisition_notice) if isinstance(acquisition_notice, str) else "",
        }

    def observe_frame(
        self,
        image: Image.Image,
        *,
        expected_keywords: Sequence[str] = (),
        ocr_fn: OCRCallback | None = None,
    ) -> dict[str, Any]:
        """Run lower-right T-prompt and acquisition-notice OCR on one captured frame."""
        build = detect_build_entry_prompt(image, ocr_fn=ocr_fn)
        notice = detect_acquisition_notice(image, expected_keywords=expected_keywords, ocr_fn=ocr_fn)
        result = self.observe(
            build_entry_available=build["available"],
            acquisition_notice=notice["text"] if notice["detected"] else None,
            expected_keywords=expected_keywords,
        )
        result["build_prompt"] = build
        result["acquisition_evidence"] = notice
        return result


@dataclass
class BlueprintPlaceVerifier:
    """Verify a placed object exposes ``[F] 使用`` and reject ``[F] 调查``."""

    passed: bool = False

    def observe(self, *, interaction_text: str | None = None) -> dict[str, Any]:
        text = str(interaction_text or "")
        compact = _normalize_text(text).replace("［", "[").replace("］", "]")
        has_use = bool(re.search(r"\[?f\]?使用", compact))
        has_investigate = bool(re.search(r"\[?f\]?调查", compact))
        verified = has_use and not has_investigate
        if verified:
            self.passed = True
        return {
            "status": "PASS" if self.passed else "FAIL",
            "verified": self.passed,
            "use_prompt": has_use,
            "investigate_prompt": has_investigate,
            "evidence_text": text,
        }

    def observe_frame(self, image: Image.Image, *, ocr_fn: OCRCallback | None = None) -> dict[str, Any]:
        """Read the live F-prompt area and verify it says use, not investigate."""
        detected = detect_interaction_prompt(image, ocr_fn=ocr_fn)
        result = self.observe(interaction_text=detected["text"])
        result["ocr"] = detected
        return result


@dataclass
class CombatClearVerifier:
    """Require observed combat entry, absent enemy bar, normal HUD and 2 clear frames."""

    required_clear_frames: int = 2
    seen_combat: bool = False
    clear_streak: int = 0
    passed: bool = False
    seen_quest_change: bool = False
    _last_quest_text: str = field(default="", init=False, repr=False)
    _changed_quest_text: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        self.required_clear_frames = max(2, int(self.required_clear_frames))

    def observe(
        self,
        *,
        enemy_health_bar: bool | None = None,
        damage_red_frame: bool | None = None,
        world_hud: bool | None = None,
        combat_active: bool | None = None,
        quest_text: str = "",
        previous_quest_text: str | None = None,
        quest_text_changed: bool | None = None,
        expected_keywords: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Consume independent cues; optional quest change is enforced when asked.

        ``combat_active`` is a compatibility/fused perception cue: when true
        and no explicit enemy-bar cue is supplied, it counts as observed combat
        entry. A missing signal remains unknown and cannot clear.
        """
        if enemy_health_bar is None and combat_active is not None:
            enemy_health_bar = combat_active
        entering = enemy_health_bar is True or damage_red_frame is True or combat_active is True
        if entering:
            self.seen_combat = True
            self.clear_streak = 0
            self.passed = False
            self.seen_quest_change = False
            self._changed_quest_text = ""
            self._last_quest_text = _normalize_text(quest_text)
            return {
                "status": "PENDING", "seen_combat": True, "clear_streak": 0,
                "reason": "combat_evidence_present",
            }
        if not self.seen_combat:
            return {
                "status": "FAIL", "seen_combat": False, "clear_streak": 0,
                "reason": "combat_not_observed",
            }

        bar_absent = enemy_health_bar is False
        hud_normal = world_hud is True
        current_quest = _normalize_text(quest_text)
        expected = [_normalize_text(word) for word in expected_keywords if word]
        text_changed = quest_text_changed
        if text_changed is None and previous_quest_text is not None:
            text_changed = _normalize_text(previous_quest_text) != current_quest
        if text_changed is None and expected and self._last_quest_text:
            text_changed = self._last_quest_text != current_quest
        keyword_ok = not expected or any(word in current_quest for word in expected)
        quest_change_required = bool(expected or quest_text_changed is True or previous_quest_text is not None)
        goal_just_changed = False

        if text_changed is True:
            if not keyword_ok:
                self.seen_quest_change = False
                self._changed_quest_text = ""
                self.clear_streak = 0
            else:
                goal_just_changed = bool(expected and current_quest)
                if expected or not self.seen_quest_change or current_quest != self._changed_quest_text:
                    self.clear_streak = 0
                self.seen_quest_change = True
                self._changed_quest_text = current_quest
        elif expected and self.seen_quest_change and current_quest != self._changed_quest_text:
            # A changed objective must be witnessed again, even if old text still
            # contains the requested keyword.
            self.seen_quest_change = False
            self._changed_quest_text = ""
            self.clear_streak = 0

        self._last_quest_text = current_quest
        quest_ok = keyword_ok and (not quest_change_required or self.seen_quest_change)
        if not expected:
            quest_ok = quest_ok and text_changed is not False
        if expected and self.seen_quest_change:
            quest_ok = quest_ok and current_quest == self._changed_quest_text
        clear = bar_absent and hud_normal and quest_ok and not goal_just_changed
        if clear:
            self.clear_streak += 1
            if self.clear_streak >= self.required_clear_frames:
                self.passed = True
        else:
            self.clear_streak = 0
            self.passed = False
        return {
            "status": "PASS" if self.passed else "PENDING",
            "verified": self.passed,
            "seen_combat": self.seen_combat,
            "clear_streak": self.clear_streak,
            "enemy_bar_absent": bar_absent,
            "world_hud_normal": hud_normal,
            "quest_text_changed": text_changed,
            "quest_keywords_matched": keyword_ok,
            "quest_change_observed": self.seen_quest_change,
            "reason": "clear_confirmed" if self.passed else "clear_evidence_incomplete",
        }

    def observe_frame(
        self,
        image: Image.Image,
        *,
        quest_text: str = "",
        previous_quest_text: str | None = None,
        expected_keywords: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Derive enemy bar/red-hit and normal-world HUD cues from the same frame."""
        enemy = detect_enemy_health_bar(image)
        red_frame = detect_damage_red_frame(image)
        try:
            from .observation import inspect_hud
            hud = inspect_hud(image)
        except Exception:
            hud = {"ui_mode": "unknown", "minimap_present": False, "hp_bar_present": False}
        valid = enemy["valid_frame"] and red_frame["valid_frame"]
        world_hud = bool(valid and hud.get("ui_mode") == "world_gameplay"
                         and hud.get("minimap_present") and hud.get("hp_bar_present"))
        result = self.observe(
            enemy_health_bar=enemy["detected"] if valid else None,
            damage_red_frame=red_frame["detected"] if valid else None,
            world_hud=world_hud if valid else None,
            quest_text=quest_text,
            previous_quest_text=previous_quest_text,
            expected_keywords=expected_keywords,
        )
        result["visual_evidence"] = {"enemy_health_bar": enemy, "damage_red_frame": red_frame,
                                     "hud": hud, "valid_frame": valid}
        return result


@dataclass(frozen=True)
class CombatSlotConfig:
    """Per-character skill rotation; ``mode`` and duration are user-configurable."""

    slot: int
    skill_key: str = "e"
    skill_mode: str = "tap"
    skill_duration_ms: int = 100
    burst_key: str | None = None
    burst_mode: str = "tap"
    burst_duration_ms: int = 100

    def __post_init__(self) -> None:
        if self.slot not in (1, 2, 3, 4):
            raise ValueError("character slot must be in 1..4")
        if self.skill_mode not in {"tap", "hold"} or self.burst_mode not in {"tap", "hold"}:
            raise ValueError("skill and burst mode must be 'tap' or 'hold'")
        allowed_keys = {"e", "q"}
        if self.skill_key.lower() not in allowed_keys or (self.burst_key is not None and self.burst_key.lower() not in allowed_keys):
            raise ValueError("combat skill keys must be e or q")
        if not 40 <= self.skill_duration_ms <= 1500 or not 40 <= self.burst_duration_ms <= 1500:
            raise ValueError("skill durations must be between 40 and 1500 ms")


@dataclass(frozen=True)
class CombatRotationConfig:
    """Portable combat rotation and low-health policy, independent of character names."""

    slots: tuple[CombatSlotConfig, ...] = field(default_factory=lambda: tuple(CombatSlotConfig(slot=i) for i in range(1, 5)))
    low_health_threshold: float = 0.30
    low_health_strategy: str = "dodge"
    heal_slot: int | None = None
    heal_key: str | None = None
    dodge_key: str = "space"
    dodge_duration_ms: int = 120

    def __post_init__(self) -> None:
        if not math.isfinite(self.low_health_threshold) or not 0 <= self.low_health_threshold <= 1:
            raise ValueError("low_health_threshold must be between 0 and 1")
        if self.low_health_strategy not in {"heal", "dodge", "retreat", "none"}:
            raise ValueError("low_health_strategy must be heal, dodge, retreat, or none")
        slot_ids = [item.slot for item in self.slots]
        if len(slot_ids) != len(set(slot_ids)):
            raise ValueError("rotation slots must be unique")
        if self.heal_slot is not None and self.heal_slot not in (1, 2, 3, 4):
            raise ValueError("heal_slot must be in 1..4")
        if self.dodge_duration_ms <= 0:
            raise ValueError("dodge_duration_ms must be positive")

    def plan(self, health_ratio: float | None = None) -> list[dict[str, Any]]:
        """Return input-intent records for a later executor; never executes them."""
        if health_ratio is not None and (not math.isfinite(health_ratio) or not 0 <= health_ratio <= 1):
            raise ValueError("health_ratio must be between 0 and 1")
        if health_ratio is not None and health_ratio <= self.low_health_threshold:
            if self.low_health_strategy == "dodge":
                return [{"action": "key_tap", "key": self.dodge_key, "ms": self.dodge_duration_ms,
                         "reason": "low_health_dodge", "press_mode": "tap"}]
            if self.low_health_strategy == "retreat":
                return [{"action": "wait", "ms": 1000, "reason": "low_health_retreat_requires_controller_navigation"}]
            if self.low_health_strategy == "heal" and self.heal_slot is not None and self.heal_key:
                return [
                    {"action": "switch_character", "slot": self.heal_slot, "key": str(self.heal_slot)},
                    {"action": "key_tap", "key": self.heal_key, "ms": self._heal_duration(),
                     "reason": "low_health_heal", "press_mode": self._heal_mode()},
                ]
            if self.low_health_strategy in {"heal", "none"}:
                return [{"action": "wait", "reason": "low_health_no_safe_heal_configured"}]
        actions: list[dict[str, Any]] = []
        for config in self.slots:
            actions.append({"action": "switch_character", "slot": config.slot, "key": str(config.slot)})
            actions.append({
                "action": "key_tap",
                "key": config.skill_key, "ms": config.skill_duration_ms,
                "reason": "rotation_skill", "press_mode": config.skill_mode,
            })
            if config.burst_key:
                actions.append({
                    "action": "key_tap", "key": config.burst_key, "ms": config.burst_duration_ms,
                    "reason": "rotation_burst", "press_mode": config.burst_mode,
                })
        return actions

    def _heal_mode(self) -> str:
        config = next((item for item in self.slots if item.slot == self.heal_slot), None)
        return config.skill_mode if config else "tap"

    def _heal_duration(self) -> int:
        config = next((item for item in self.slots if item.slot == self.heal_slot), None)
        return config.skill_duration_ms if config else 100


@dataclass
class ConfirmDialogDetector:
    """OCR gate for item submission; only returns permission, never confirms."""

    ocr_fn: OCRCallback | None = None
    last_text: str = ""
    matched_items: list[str] = field(default_factory=list)

    def inspect(
        self,
        image: Image.Image,
        *,
        expected_item_keywords: Sequence[str] = (),
        dialog_visible: bool | None = None,
        confirm_button_visible: bool | None = None,
    ) -> dict[str, Any]:
        w, h = image.size
        crop = image.convert("RGB").crop((int(w * .20), int(h * .16), int(w * .80), int(h * .88)))
        try:
            rows = _read_ocr(crop, self.ocr_fn)
        except Exception:
            self.last_text = ""
            self.matched_items = []
            return {"safe_to_confirm": False, "text": "", "reason": "ocr_failed",
                    "dialog_detected": False, "item_matched": False, "confirm_button_detected": False}
        text = " ".join(str(row.get("text") or "").strip() for row in rows).strip()
        compact = _normalize_text(text)
        self.last_text = text
        expected = [str(word) for word in expected_item_keywords if str(word).strip()]
        matched = [word for word in expected if _normalize_text(word) in compact]
        self.matched_items = matched
        item_ok = bool(expected and matched)

        button_labels = ("确认", "确定", "提交", "交付")
        button_rows: list[dict[str, Any]] = []
        for row in rows:
            line = _normalize_text(row.get("text"))
            has_label = any(label in line for label in button_labels)
            # Only a standalone button label counts. A sentence such as
            # "确认提交后不可撤销" is not evidence of a visible button.
            exact_label = line.strip("[]【】()（）:：") in button_labels
            if has_label and exact_label:
                button_rows.append(row)
        inferred_button = bool(button_rows)
        if inferred_button:
            positioned = [_line_position(row) for row in button_rows]
            positioned = [pos for pos in positioned if pos is not None]
            # On the cropped confirmation panel, buttons should not be above the
            # item description. Exact button-only OCR without geometry is accepted.
            inferred_button = not positioned or any(y >= .30 for _, y in positioned)
        button_ok = confirm_button_visible is True or (confirm_button_visible is None and inferred_button)
        dialog_ok = dialog_visible is not False and bool(rows)
        safe = dialog_ok and item_ok and button_ok
        reason = "verified" if safe else (
            "missing_expected_item_keywords" if not expected else
            "dialog_not_detected" if not dialog_ok else
            "item_name_mismatch" if not item_ok else "confirm_button_not_verified"
        )
        return {
            "safe_to_confirm": safe,
            "text": text,
            "matched_keywords": matched,
            "dialog_detected": dialog_ok,
            "item_matched": item_ok,
            "confirm_button_detected": button_ok,
            "reason": reason,
        }


@dataclass
class DialogAdvancer:
    """Read-only dialogue detector that recommends, but never sends, an action."""

    ocr_fn: OCRCallback | None = None
    stuck_after: int = 3
    last_signature: str | None = None
    unchanged_observations: int = 0
    max_advance_attempts: int = 3
    advance_attempts: int = 0

    def __post_init__(self) -> None:
        self.stuck_after = max(2, int(self.stuck_after))
        self.max_advance_attempts = max(1, int(self.max_advance_attempts))

    def inspect(
        self,
        image: Image.Image,
        *,
        dialog_icon_visible: bool | None = None,
        options_visible: bool | None = None,
        preferred_option_keywords: Sequence[str] = (),
    ) -> dict[str, Any]:
        try:
            rows = _read_ocr(image.convert("RGB"), self.ocr_fn)
        except Exception:
            self.last_signature = None
            self.unchanged_observations = 0
            return {"dialog_detected": False, "options_detected": False,
                    "safe_to_advance": False, "suggested_action": None,
                    "status": "FAIL", "reason": "ocr_failed"}
        text = " ".join(str(row.get("text") or "").strip() for row in rows)
        compact = _normalize_text(text)
        dialog_markers = ("继续", "对话", "交谈", "自动播放", "space", "空格", "按下空格")
        text_dialog = any(marker in compact for marker in map(_normalize_text, dialog_markers))
        option_rows: list[dict[str, Any]] = []
        for row in rows:
            pos = _line_position(row)
            line = str(row.get("text") or "").strip()
            if pos and pos[0] >= .48 and .16 <= pos[1] <= .86 and len(line) >= 1:
                option_rows.append(row)
        inferred_options = bool(option_rows)
        options = options_visible if options_visible is not None else inferred_options
        dialog = dialog_icon_visible is True or text_dialog or bool(options)
        signature = "|".join(_normalize_text(row.get("text")) for row in rows)
        if dialog and signature and signature == self.last_signature:
            self.unchanged_observations += 1
        elif dialog:
            self.last_signature = signature
            self.unchanged_observations = 1
            self.advance_attempts = 0
        else:
            self.last_signature = None
            self.unchanged_observations = 0
            self.advance_attempts = 0

        suggested: dict[str, Any] | None = None
        reason = "dialog_not_detected"
        safe = False
        matched_options: list[dict[str, Any]] = []
        if dialog:
            if options:
                keywords = [_normalize_text(value) for value in preferred_option_keywords if value]
                matched_options = [row for row in option_rows
                                   if any(key in _normalize_text(row.get("text")) for key in keywords)]
                if len(matched_options) == 1:
                    position = _line_position(matched_options[0])
                    if position is not None and 0 <= position[0] <= 1 and 0 <= position[1] <= 1:
                        suggested = {"k": "click_client", "x": position[0], "y": position[1], "btn": "left"}
                        safe = True
                        reason = "unique_preferred_option"
                    else:
                        reason = "preferred_option_missing_coordinates"
                elif len(matched_options) > 1:
                    reason = "preferred_option_ambiguous"
                else:
                    reason = "option_selection_required"
            elif self.unchanged_observations >= self.stuck_after:
                reason = "dialog_unchanged_recheck_before_input"
            elif self.advance_attempts >= self.max_advance_attempts:
                reason = "dialog_advance_budget_exhausted"
            else:
                suggested = {"k": "key_tap", "key": "space", "ms": 80}
                self.advance_attempts += 1
                safe = True
                reason = "advance_dialog"
        return {
            "status": "PASS" if safe else ("PENDING" if dialog else "FAIL"),
            "dialog_detected": dialog,
            "options_detected": bool(options),
            "safe_to_advance": safe,
            "suggested_action": suggested,
            "text": text,
            "matched_options": [str(row.get("text") or "") for row in matched_options],
            "unchanged_observations": self.unchanged_observations,
            "reason": reason,
        }


@dataclass
class GreenBannerVerifier:
    """Require the named completion witness and two distinct saved frame images."""

    required_frames: int = 2
    streak: int = 0
    passed: bool = False
    ocr_fn: OCRCallback | None = None
    evidence_frames: list[str] = field(default_factory=list)
    evidence_paths: list[str] = field(default_factory=list)
    _last_frame_hash: str | None = None
    _active_task_name: str | None = None

    def __post_init__(self) -> None:
        self.required_frames = max(2, int(self.required_frames))

    def observe(
        self,
        image: Image.Image | np.ndarray,
        *,
        expected_task_name: str = "",
        ocr_text: str | None = None,
        evidence_dir: Path | None = None,
        references: Sequence[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        try:
            rgb = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else np.asarray(image)
            if rgb.ndim != 3 or rgb.shape[2] < 3:
                raise ValueError("image must be RGB")
            rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
            pil = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(rgb)
            frame_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
        except Exception:
            self.streak = 0
            self.evidence_frames.clear()
            self._last_frame_hash = None
            self.passed = False
            return {"status": "FAIL", "done_allowed": False, "streak": 0,
                    "visual_detected": False, "ocr_matched": False,
                    "reason": "invalid_frame", "evidence_paths": list(self.evidence_paths[-self.required_frames:])}

        expected = str(expected_task_name or "").strip()
        normalized_expected = _normalize_text(expected)
        if normalized_expected != self._active_task_name:
            if self._active_task_name is not None:
                self.streak = 0
                self.evidence_frames.clear()
                self._last_frame_hash = None
                self.passed = False
            self._active_task_name = normalized_expected or None

        if not normalized_expected:
            recognized_text = ocr_text or ""
            task_text_matched = False
            visual_detected = False
            signal = _detect_green_banner(rgb)
            reference_evidence: dict[str, Any] | None = None
            reason = "missing_task_name"
        elif references:
            try:
                from .follow_witness import completion
                reference_evidence = completion(pil, expected, references)
            except Exception as exc:
                reference_evidence = {"ok": False, "reason": f"reference_verification_failed:{type(exc).__name__}"}
            recognized_text = ""
            task_text_matched = bool(reference_evidence.get("ok"))
            visual_detected = task_text_matched
            signal = {"detected": visual_detected, "green_ratio": None, "horizontal_span": None,
                      "valid_frame": True}
            reason = "reference_mismatch" if not task_text_matched else "evidence_incomplete"
        else:
            try:
                if ocr_text is None:
                    rows = _read_ocr(pil, self.ocr_fn)
                    recognized_text = " ".join(str(row.get("text") or "") for row in rows)
                else:
                    recognized_text = str(ocr_text)
            except Exception:
                recognized_text = ""
            compact_text = _normalize_text(recognized_text)
            task_text_matched = (normalized_expected in compact_text
                                 and _normalize_text("任务完成") in compact_text)
            signal = _detect_green_banner(rgb)
            visual_detected = bool(signal.get("detected"))
            reference_evidence = None
            reason = ("title_or_completion_text_mismatch" if not task_text_matched
                      else "green_completion_color_missing" if not visual_detected
                      else "evidence_incomplete")

        result_base = {
            "visual_detected": visual_detected,
            "ocr_matched": task_text_matched,
            "recognized_task_text": recognized_text,
            "frame_sha256": frame_hash,
            "evidence_frame_sha256": list(self.evidence_frames),
            "evidence_paths": list(self.evidence_paths[-self.required_frames:]),
            "reference_evidence": reference_evidence,
            **signal,
        }

        def reset_evidence_streak() -> None:
            self.streak = 0
            self.evidence_frames.clear()
            self._last_frame_hash = None
            self.passed = False
            result_base["evidence_frame_sha256"] = []
            result_base["evidence_paths"] = list(self.evidence_paths[-self.required_frames:])

        if not normalized_expected or not task_text_matched or not visual_detected:
            reset_evidence_streak()
            return {"status": "FAIL", "done_allowed": False, "streak": 0,
                    "reason": reason, **result_base}

        if evidence_dir is None:
            reset_evidence_streak()
            return {"status": "FAIL", "done_allowed": False, "streak": 0,
                    "reason": "evidence_directory_required", **result_base}

        evidence_root = Path(evidence_dir)
        if not evidence_root.is_dir():
            reset_evidence_streak()
            return {"status": "FAIL", "done_allowed": False, "streak": 0,
                    "reason": "evidence_directory_missing", **result_base}

        if frame_hash == self._last_frame_hash:
            self.streak = 0
            self.evidence_frames.clear()
            self.passed = False
            result_base["evidence_frame_sha256"] = []
            result_base["evidence_paths"] = list(self.evidence_paths[-self.required_frames:])
            return {"status": "FAIL", "done_allowed": False, "streak": 0,
                    "reason": "duplicate_frame", **result_base}

        try:
            index = len(self.evidence_paths)
            evidence_path = evidence_root / f"green-banner-{index:02d}-{frame_hash[:12]}.png"
            while evidence_path.exists():
                index += 1
                evidence_path = evidence_root / f"green-banner-{index:02d}-{frame_hash[:12]}.png"
            Image.fromarray(rgb).save(evidence_path, format="PNG")
        except (OSError, ValueError) as exc:
            reset_evidence_streak()
            return {"status": "FAIL", "done_allowed": False, "streak": 0,
                    "reason": f"evidence_save_failed:{type(exc).__name__}", **result_base}

        self.evidence_paths.append(str(evidence_path))
        self.streak += 1
        self.evidence_frames.append(frame_hash)
        self.evidence_frames = self.evidence_frames[-self.required_frames:]
        self._last_frame_hash = frame_hash
        self.passed = self.streak >= self.required_frames
        reason = "clear_confirmed" if self.passed else "evidence_incomplete"
        return {
            "status": "PASS" if self.passed else "PENDING",
            "done_allowed": self.passed,
            "streak": self.streak,
            "reason": reason,
            **result_base,
            "evidence_frame_sha256": list(self.evidence_frames),
            "evidence_paths": list(self.evidence_paths[-self.required_frames:]),
        }


def verify_live_completion(frame: Image.Image, *, title: str, evidence_dir: Path,
                           capture_next: Callable[[], Image.Image]) -> dict[str, Any]:
    """Check a single live observation pair, never guide frames or previous requests."""
    from .quest_hud_ocr import extract_quest_tracker_roi
    from .map_vision import windows_native_ocr

    def read_banner(image):
        roi = extract_quest_tracker_roi(image, box=(.025, .20, .40, .35))
        return windows_native_ocr(roi, timeout_s=1.5)

    if not _detect_green_banner(frame)['detected']:
        return dict(status='FAIL', done_allowed=False, streak=0, reason='green_completion_color_missing')
    verifier = GreenBannerVerifier(ocr_fn=read_banner)
    first = verifier.observe(frame, expected_task_name=title, evidence_dir=evidence_dir)
    if first['status'] != 'PENDING':
        return first
    proof = verifier.observe(capture_next(), expected_task_name=title, evidence_dir=evidence_dir)
    if proof['done_allowed']:
        paths = set(proof['evidence_paths'])
        if len(paths) != 2 or not all(Path(path).is_file() for path in paths):
            proof.update(status='FAIL', done_allowed=False, reason='missing_evidence_files')
    return proof


_CUTSCENE_STREAM_STATES = {
    "cutscene", "cut_scene", "cinematic", "transition", "loading_transition",
    "ui_or_cutscene", "water_stream", "waterstream", "stream", "streaming",
    "waterway", "water_current", "current_ride", "slide", "sliding",
    "waterslide", "water_slide", "stream_slide", "forced_stream",
}


def is_cutscene_or_stream_state(pstate: Any) -> bool:
    """Return true for explicit cutscene/stream/slide states or state flags."""
    if isinstance(pstate, dict):
        if any(pstate.get(key) is True for key in ("is_cutscene", "is_streaming", "is_water_stream", "is_sliding")):
            return True
        candidates = (pstate.get("physical_state"), pstate.get("state"), pstate.get("label"), pstate.get("label_zh"))
    else:
        candidates = (getattr(pstate, "physical_state", None), getattr(pstate, "state", None),
                      getattr(pstate, "label", None), getattr(pstate, "label_zh", None))
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        normalized = _normalize_text(candidate).replace("-", "_").replace(" ", "_")
        if normalized in _CUTSCENE_STREAM_STATES or any(
            marker in normalized for marker in ("过场", "水流通行", "水流滑道", "水滑道", "自动滑道", "stream_slide", "water_slide")
        ):
            return True
    return False


def enforce_zero_input_guard(pstate: Any, action: dict[str, Any] | None) -> dict[str, Any] | None:
    """Replace any proposed control with a wait record during stream/cutscene states."""
    if not is_cutscene_or_stream_state(pstate):
        return action
    duration = action.get("ms", action.get("duration_ms", 1000)) if isinstance(action, dict) else 1000
    try:
        duration = max(200, min(4000, int(duration)))
    except (TypeError, ValueError):
        duration = 1000
    return {"k": "wait", "ms": duration,
            "reason": "cutscene_or_stream_zero_input_guard", "input_keys": [], "input_buttons": []}


__all__ = [
    "BlueprintAcquireVerifier", "BlueprintPlaceVerifier", "CombatClearVerifier",
    "CombatRotationConfig", "CombatSlotConfig", "ConfirmDialogDetector", "DialogAdvancer",
    "GreenBannerVerifier", "detect_acquisition_notice", "detect_build_entry_prompt",
    "detect_damage_red_frame", "detect_enemy_health_bar", "detect_interaction_prompt",
    "enforce_zero_input_guard", "is_cutscene_or_stream_state",
]
