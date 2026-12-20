"""Independent fail-closed gameplay verifiers for Phase 6 (banner, combat, blueprint, confirm dialog)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image


def _to_rgb(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    return np.asarray(image.convert("RGB"))


def detect_green_quest_banner(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Detect Genshin's upper-center green quest-completion banner (fail-closed)."""
    rgb = _to_rgb(image)
    h, w = rgb.shape[:2]
    roi = rgb[int(h * 0.14):max(int(h * 0.14) + 1, int(h * 0.30)),
              int(w * 0.25):max(int(w * 0.25) + 1, int(w * 0.75))]
    if roi.size == 0:
        return {"detected": False, "green_ratio": 0.0, "horizontal_span": 0.0}
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([38, 70, 110], np.uint8), np.array([86, 255, 255], np.uint8))
    green_ratio = float(cv2.countNonZero(mask)) / float(mask.size)
    col_hits = (mask.sum(axis=0) > 0)
    span = float(col_hits.mean()) if col_hits.size else 0.0
    detected = green_ratio >= 0.06 and span >= 0.35
    return {
        "detected": detected,
        "green_ratio": round(green_ratio, 4),
        "horizontal_span": round(span, 4),
    }


@dataclass
class GreenBannerVerifier:
    """Requires consecutive independent positive frames before allowing quest `done`."""
    required_frames: int = 2
    streak: int = 0
    passed: bool = False

    def observe(self, image: Image.Image | np.ndarray) -> dict[str, Any]:
        sig = detect_green_quest_banner(image)
        if sig["detected"]:
            self.streak += 1
            if self.streak >= self.required_frames:
                self.passed = True
        else:
            self.streak = 0
        status = "PASS" if self.passed else ("PENDING" if self.streak > 0 else "FAIL")
        return {"status": status, "streak": self.streak, **sig}


@dataclass
class CombatClearVerifier:
    """Fail-closed combat end verifier: must observe combat entry, then clear HUD + optional quest shift."""
    required_clear_frames: int = 2
    seen_combat: bool = False
    clear_streak: int = 0
    passed: bool = False

    def observe(
        self,
        *,
        combat_active: bool,
        world_hud: bool,
        quest_text: str = "",
        expected_keywords: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        if combat_active:
            self.seen_combat = True
            self.clear_streak = 0
            return {"status": "PENDING", "seen_combat": True, "clear_streak": 0}
        if not self.seen_combat:
            return {"status": "FAIL", "seen_combat": False, "clear_streak": 0, "reason": "combat_not_observed"}
        kw_ok = (not expected_keywords) or any(kw in quest_text for kw in expected_keywords)
        if world_hud and kw_ok:
            self.clear_streak += 1
            if self.clear_streak >= self.required_clear_frames:
                self.passed = True
        else:
            self.clear_streak = 0
        status = "PASS" if self.passed else "PENDING"
        return {"status": status, "seen_combat": True, "clear_streak": self.clear_streak, "kw_ok": kw_ok}


@dataclass
class BlueprintAcquireVerifier:
    """Requires 2 consecutive frames showing blueprint/T-skill availability or acquisition notice."""
    required_frames: int = 2
    streak: int = 0
    passed: bool = False

    def observe(self, *, has_build_entry: bool) -> dict[str, Any]:
        if has_build_entry:
            self.streak += 1
            if self.streak >= self.required_frames:
                self.passed = True
        else:
            self.streak = 0
        return {"status": "PASS" if self.passed else ("PENDING" if self.streak else "FAIL"), "streak": self.streak}


@dataclass
class ConfirmDialogDetector:
    """Verifies item-delivery confirmation popups via OCR before allowing click confirmation."""
    ocr_fn: Callable[[Image.Image], list[dict[str, Any]]] | None = None
    last_text: str = ""
    matched_items: list[str] = field(default_factory=list)

    def inspect(self, image: Image.Image, *, expected_item_keywords: tuple[str, ...] = ()) -> dict[str, Any]:
        w, h = image.size
        crop = image.convert("RGB").crop((int(w * 0.25), int(h * 0.22), int(w * 0.75), int(h * 0.80)))
        try:
            if self.ocr_fn is None:
                from .map_vision import windows_native_ocr
                items = windows_native_ocr(crop, timeout_s=3.0) or []
            else:
                items = self.ocr_fn(crop) or []
        except Exception:
            return {"safe_to_confirm": False, "text": "", "reason": "ocr_failed"}
        text = " ".join(str(it.get("text") or "").strip() for it in items if isinstance(it, dict)).strip()
        self.last_text = text
        has_confirm_word = any(tok in text for tok in ("交付", "提交", "确认", "确定"))
        if not expected_item_keywords:
            return {"safe_to_confirm": False, "text": text, "reason": "missing_expected_item_keywords"}
        matched = [kw for kw in expected_item_keywords if kw in text]
        self.matched_items = matched
        safe = has_confirm_word and bool(matched)
        return {
            "safe_to_confirm": safe,
            "text": text,
            "matched_keywords": matched,
            "reason": "verified" if safe else "item_or_confirm_mismatch",
        }
