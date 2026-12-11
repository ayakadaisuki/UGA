"""Big-map computer vision primitives for standalone long-distance teleportation.

Provides zero-BGI-runtime-dependency vision modules calibrated on real Genshin
Impact big-map captures:
1. Left-side zoom slider reader (`read_zoom_slider`, `zoom_clicks_needed`).
2. OpenCV SIFT + RANSAC big-map localizer & pair-wise visual odometry
   (`BigMapLocalizer`, `build_map_hud_mask`).
3. Right-side region-switcher drawer detector (`detect_region_drawer_open`) and
   Windows native WinRT OCR scanner (`RegionDrawerOCR`) with BGI-style bottom-up
   matching and interference exclusion.

Nothing in this module captures the screen or sends mouse/keyboard input.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import queue
import atexit
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

DEFAULT_ATLAS_DIR = Path(__file__).resolve().parents[1] / "data" / "map_atlas"

# Left-side vertical zoom bar geometry calibrated on 1540x876 captures:
# '+' icon center sits at y≈0.412, '-' icon center sits at y≈0.588, and the
# white diamond handle travels symmetrically along the rail y∈[0.425, 0.575].
ZOOM_ROI_X = (0.015, 0.036)
ZOOM_ROI_Y = (0.415, 0.575)
ZOOM_TRACK_TOP = 0.425
ZOOM_TRACK_BOTTOM = 0.575
ZOOM_MIN_LEVEL = 1.0
ZOOM_MAX_LEVEL = 6.0

# Right-side region-switcher drawer panel bounds.
REGION_DRAWER_X = (0.73, 0.98)
REGION_DRAWER_Y = (0.10, 0.90)
# Inner text area excludes the thin right-edge map-layer toggle icons (x>0.94).
REGION_DRAWER_TEXT_X = (0.74, 0.94)
REGION_DRAWER_TEXT_Y = (0.12, 0.88)

# BGI-style interference prefixes excluded during region drawer OCR matching.
REGION_OCR_INTERFERENCE_TERMS: tuple[str, ...] = (
    "每日委托",
    "游逸旅闻",
    "探索度",
    "声望",
    "地脉",
)

_CJK_SPACE_RE = re.compile(
    r"(?<=[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef])"
    r"\s+"
    r"(?=[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef])"
)

_WINRT_OCR_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $resultType) {
    $netTask = $asTaskGeneric.MakeGenericMethod($resultType).Invoke($null, @($op))
    $netTask.Wait()
    return $netTask.Result
}

$imgPath = $env:UGA_OCR_IMAGE_PATH
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

$engine = $null
foreach ($tag in @('zh-Hans-CN', 'zh-Hans', 'en-US')) {
    try {
        $lang = [Windows.Globalization.Language]::new($tag)
        $cand = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
        if ($null -ne $cand) { $engine = $cand; break }
    } catch {}
}
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) {
    Write-Output '[]'
    exit 0
}

$res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$w = [double]$bitmap.PixelWidth
$h = [double]$bitmap.PixelHeight
$out = New-Object System.Collections.ArrayList
foreach ($line in $res.Lines) {
    if ($line.Words.Count -eq 0) { continue }
    $x1 = 1e9; $y1 = 1e9; $x2 = -1e9; $y2 = -1e9
    foreach ($word in $line.Words) {
        $r = $word.BoundingRect
        if ($r.X -lt $x1) { $x1 = $r.X }
        if ($r.Y -lt $y1) { $y1 = $r.Y }
        if (($r.X + $r.Width) -gt $x2) { $x2 = $r.X + $r.Width }
        if (($r.Y + $r.Height) -gt $y2) { $y2 = $r.Y + $r.Height }
    }
    [void]$out.Add([PSCustomObject]@{
        text = $line.Text
        x = [math]::Round((($x1 + $x2) / 2.0) / $w, 4)
        y = [math]::Round((($y1 + $y2) / 2.0) / $h, 4)
        bbox = @(
            [math]::Round($x1 / $w, 4),
            [math]::Round($y1 / $h, 4),
            [math]::Round($x2 / $w, 4),
            [math]::Round($y2 / $h, 4)
        )
    })
}
if ($out.Count -eq 0) {
    Write-Output '[]'
} else {
    $json = ConvertTo-Json -InputObject @($out) -Compress
    Write-Output $json
}
"""


def _cv2():
    import cv2

    return cv2


def _rgb_array(image: Image.Image) -> np.ndarray:
    if not isinstance(image, Image.Image):
        raise TypeError(f"expected PIL.Image.Image, got {type(image).__name__}")
    return np.asarray(image.convert("RGB"), dtype=np.float32)


def _gray_array(image: Image.Image) -> np.ndarray:
    if not isinstance(image, Image.Image):
        raise TypeError(f"expected PIL.Image.Image, got {type(image).__name__}")
    return np.asarray(image.convert("L"), dtype=np.uint8)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _detect_yellow_quest_sidebar(arr: np.ndarray) -> bool:
    """Detect the bright cream/yellow Genshin quest/waypoint right sidebar."""
    h, w = arr.shape[:2]
    if w < 64 or h < 64:
        return False
    roi = arr[int(0.10 * h) : int(0.90 * h), int(0.75 * w) : int(0.98 * w)]
    if roi.size == 0:
        return False
    lum = roi.mean(axis=2)
    sat = roi.max(axis=2) - roi.min(axis=2)
    beige_ratio = float(((lum > 170.0) & (sat < 55.0)).mean())
    dark_ratio = float((lum < 95.0).mean())
    return beige_ratio >= 0.45 and dark_ratio <= 0.25


def read_zoom_slider(image: Image.Image) -> dict[str, Any]:
    """Read Genshin's left-side big-map zoom slider diamond position.

    Inspects `x=0.015..0.036, y=0.415..0.575` between `+` (y≈0.412) and `-`
    (y≈0.588). Handles both full-brightness and dimmed/overlay map frames by
    measuring neutral-white contrast above the local rail background.

    Returns:
        `{"ok": bool, "slider_pos": float, "zoom_level": float,
          "diamond_y": float, "peak_score": float}`
        where `slider_pos` is in `[0.0 (bottom/zoomed out) .. 1.0 (top/zoomed in)]`
        and `zoom_level` is `1.0 + 5.0 * slider_pos` in `[1.0 .. 6.0]`.
    """
    arr = _rgb_array(image)
    h, w = arr.shape[:2]
    if w < 64 or h < 64:
        return {
            "ok": False,
            "slider_pos": 0.5,
            "zoom_level": 3.5,
            "diamond_y": 0.5,
            "peak_score": 0.0,
        }

    x0 = max(0, int(round(ZOOM_ROI_X[0] * w)))
    x1 = min(w, max(x0 + 2, int(round(ZOOM_ROI_X[1] * w))))
    y0 = max(0, int(round(ZOOM_ROI_Y[0] * h)))
    y1 = min(h, max(y0 + 8, int(round(ZOOM_ROI_Y[1] * h))))

    roi = arr[y0:y1, x0:x1]
    lum = roi.mean(axis=2)
    sat = roi.max(axis=2) - roi.min(axis=2)

    # Local rail/background luminance (65th percentile ignores bright snowy terrain on the rail's flanks).
    bg = float(np.percentile(lum, 65))
    neutral_mask = (sat < 48.0).astype(np.float32)
    contrast = np.maximum(0.0, lum - bg) * neutral_mask

    # Use top-20% brightness per row so the narrow pure-white diamond beats wide gray/snow terrain bands.
    row_mean = np.percentile(contrast, 80, axis=1).astype(np.float32)
    k = max(3, int(round(0.012 * h)) | 1)
    kernel = np.ones(k, dtype=np.float32) / float(k)
    smooth = np.convolve(row_mean, kernel, mode="same")

    best_r = int(np.argmax(smooth))
    peak_val = float(smooth[best_r])

    # Off-peak baseline outside the diamond's vertical footprint.
    rad = max(6, int(round(0.024 * h)))
    off_mask = np.ones(len(smooth), dtype=bool)
    off_mask[max(0, best_r - rad) : min(len(smooth), best_r + rad + 1)] = False
    off_med = float(np.median(smooth[off_mask])) if np.any(off_mask) else 0.0

    prominence = max(0.0, peak_val - off_med)
    contrast_ratio = peak_val / (off_med + 1.0)

    # Sub-pixel vertical centroid over the diamond peak band.
    win = max(3, k // 2 + 2)
    r_lo = max(0, best_r - win)
    r_hi = min(len(smooth), best_r + win + 1)
    band_scores = np.maximum(0.0, smooth[r_lo:r_hi] - off_med)
    weight_sum = float(band_scores.sum())
    if weight_sum > 1e-6:
        rows = np.arange(r_lo, r_hi, dtype=np.float32)
        refined_r = float((rows * band_scores).sum() / weight_sum)
    else:
        refined_r = float(best_r)

    diamond_y = (y0 + refined_r + 0.5) / float(h)

    # Verify horizontal centering and compact vertical footprint of the diamond.
    band_x = contrast[max(0, best_r - 3) : min(contrast.shape[0], best_r + 4), :].mean(axis=0)
    bx_sum = float(band_x.sum())
    if bx_sum > 1e-6 and len(band_x) > 1:
        x_cent = float((np.arange(len(band_x), dtype=np.float32) * band_x).sum() / bx_sum) / float(
            len(band_x) - 1
        )
    else:
        x_cent = -1.0

    max_peak_lum = float(lum[max(0, best_r - 3) : min(lum.shape[0], best_r + 4), :].max())
    half_height_frac = (
        float(((smooth - off_med) > 0.5 * prominence).mean()) if prominence > 1e-6 else 1.0
    )

    peak_score = _clamp(prominence / 80.0, 0.0, 1.0)
    ok = (
        prominence >= 22.0
        and (contrast_ratio >= 2.2 or prominence >= 45.0)
        and max_peak_lum >= 110.0
        and 0.20 <= x_cent <= 0.80
        and half_height_frac <= 0.35
    )

    slider_pos = _clamp(
        (ZOOM_TRACK_BOTTOM - diamond_y) / (ZOOM_TRACK_BOTTOM - ZOOM_TRACK_TOP),
        0.0,
        1.0,
    )
    zoom_level = ZOOM_MIN_LEVEL + (ZOOM_MAX_LEVEL - ZOOM_MIN_LEVEL) * slider_pos

    return {
        "ok": bool(ok),
        "slider_pos": round(slider_pos, 4),
        "zoom_level": round(zoom_level, 4),
        "diamond_y": round(diamond_y, 4),
        "peak_score": round(peak_score, 4),
    }


def zoom_clicks_needed(
    current_zoom: float,
    target_zoom: float,
    *,
    step_per_click: float = 0.65,
    tolerance: float = 0.35,
    max_clicks: int = 8,
) -> int:
    """Compute signed `+` / `-` button clicks needed to reach `target_zoom`.

    Returns:
        `+N` to click `+` (zoom in), `-N` to click `-` (zoom out), or `0` when
        already within `tolerance`.
    """
    if step_per_click <= 0:
        raise ValueError("step_per_click must be positive")
    diff = float(target_zoom) - float(current_zoom)
    if abs(diff) <= float(tolerance):
        return 0
    clicks = int(round(diff / float(step_per_click)))
    if clicks == 0:
        clicks = 1 if diff > 0 else -1
    limit = max(0, int(max_clicks))
    return max(-limit, min(limit, clicks))


def detect_region_drawer_open(image: Image.Image) -> dict[str, Any]:
    """Detect whether Genshin's right-side dark translucent region drawer is open.

    Inspects `x=0.73..0.98, y=0.10..0.90` and distinguishes an open dark region
    drawer (dark slate backdrop + bright neutral text rows across multiple bands)
    from both the bright cream/yellow quest sidebar and clean map backgrounds.

    Returns:
        `{"open": bool, "panel_dark": float, "text_ratio": float}`
    """
    arr = _rgb_array(image)
    h, w = arr.shape[:2]
    if w < 64 or h < 64:
        return {"open": False, "panel_dark": 0.0, "text_ratio": 0.0}

    roi = arr[
        int(round(REGION_DRAWER_Y[0] * h)) : int(round(REGION_DRAWER_Y[1] * h)),
        int(round(REGION_DRAWER_X[0] * w)) : int(round(REGION_DRAWER_X[1] * w)),
    ]
    if roi.size == 0:
        return {"open": False, "panel_dark": 0.0, "text_ratio": 0.0}

    lum = roi.mean(axis=2)
    panel_dark = float((lum < 95.0).mean())

    troi = arr[
        int(round(REGION_DRAWER_TEXT_Y[0] * h)) : int(round(REGION_DRAWER_TEXT_Y[1] * h)),
        int(round(REGION_DRAWER_TEXT_X[0] * w)) : int(round(REGION_DRAWER_TEXT_X[1] * w)),
    ]
    tlum = troi.mean(axis=2)
    tsat = troi.max(axis=2) - troi.min(axis=2)
    text_mask = (tlum > 155.0) & (tsat < 65.0)
    text_ratio = float(text_mask.mean())

    # Require text distributed across at least 2 vertical bands so an isolated
    # bright waypoint or tooltip on a dark underground map cannot trigger.
    bands = np.array_split(text_mask, 10, axis=0)
    active_bands = sum(1 for band in bands if band.size > 0 and float(band.mean()) > 0.008)

    is_yellow_sidebar = _detect_yellow_quest_sidebar(arr)
    is_open = (
        not is_yellow_sidebar
        and panel_dark >= 0.55
        and 0.015 <= text_ratio <= 0.35
        and active_bands >= 2
    )

    return {
        "open": bool(is_open),
        "panel_dark": round(panel_dark, 4),
        "text_ratio": round(text_ratio, 4),
    }


def find_quest_region_in_drawer(image: Image.Image) -> dict[str, Any]:
    """Locate the region button inside the open region drawer that bears Genshin's tracked quest diamond.

    Genshin marks whichever nation/sub-map contains the currently tracked quest with a bright
    blue/gold quest diamond on the right side of that region's button (e.g., `至冬` at x≈0.968).
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if w < 100 or h < 100:
        return {"found": False, "click_xy": None, "score": 0.0}
    cv2 = _cv2()
    x1, y1 = int(round(0.67 * w)), int(round(0.08 * h))
    x2, y2 = int(round(0.99 * w)), int(round(0.88 * h))
    roi = arr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

    # Blue/periwinkle quest diamond (H: 94..132, S >= 75, V >= 130) inside drawer buttons
    # Exclude the bottom-left/bottom-right Teapot gold icon (orange-yellow, not blue diamond)
    bmask = (
        (hsv[:, :, 0] >= 94)
        & (hsv[:, :, 0] <= 132)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 130)
    ).astype(np.uint8) * 255
    bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_xy: list[float] | None = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 90 or area > 4500:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1, bh)
        if not (0.65 <= aspect <= 1.55):
            continue
        cx = (x1 + bx + bw * 0.5) / float(w)
        cy = (y1 + by + bh * 0.5) / float(h)
        # Click slightly left of the diamond (center of that region button)
        btn_x = max(0.71, cx - 0.055)
        score = float(area) * (1.0 - abs(1.0 - aspect))
        if score > best_score:
            best_score = score
            best_xy = [round(btn_x, 4), round(cy, 4)]

    return {
        "found": best_xy is not None,
        "click_xy": best_xy,
        "score": round(best_score, 1),
    }


def read_right_panel_text(
    image: Image.Image,
    *,
    ocr_fn: Callable[[Image.Image], list[dict[str, Any]]] | None = None,
) -> str:
    """Read text from the right-side waypoint/statue detail panel (x=0.72..0.99, y=0.00..0.38).

    Used to verify that a selected Statue of The Seven matches the exact configured area
    (e.g., ``道成林`` for BGI's Sumeru Dendro Statue id 471) before clicking ``传送``.
    """
    pil = image.convert("RGB")
    w, h = pil.size
    if w < 64 or h < 64:
        return ""
    crop = pil.crop((int(round(0.72 * w)), 0, w, int(round(0.38 * h))))
    fn = ocr_fn or windows_native_ocr
    try:
        lines = fn(crop)
    except Exception:
        return ""
    parts = [
        _clean_ocr_text(str(item.get("text", "")))
        for item in (lines or [])
        if isinstance(item, dict) and item.get("text")
    ]
    return " ".join(p for p in parts if p)


def build_map_hud_mask(
    image: Image.Image,
    *,
    mask_right_sidebar: bool | None = None,
) -> np.ndarray:
    """Build a uint8 SIFT feature mask (255=keep, 0=exclude) masking map HUD.

    Excludes:
    - Top bar (`y < 0.09`)
    - Top-left event banner & notification stack (`x < 0.22, y < 0.40`)
    - Left zoom bar & settings gear (`x < 0.06`)
    - Bottom-center event/management HUD pill (`0.38 < x < 0.62, y > 0.89`)
    - Bottom-right region star & UID (`x > 0.82, y > 0.84`)
    - Right-edge map layer toggle (`x > 0.93, 0.38 < y < 0.62`)
    - Right sidebar (`x > 0.73`) when present (or explicitly requested).
    """
    arr = _rgb_array(image)
    h, w = arr.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)

    # Top bar
    mask[: int(round(0.09 * h)), :] = 0
    # Top-left event banner and notification rows
    mask[: int(round(0.40 * h)), : int(round(0.22 * w))] = 0
    # Left zoom bar and bottom-left gear
    mask[:, : int(round(0.06 * w))] = 0
    # Bottom-center HUD button
    mask[int(round(0.89 * h)) :, int(round(0.38 * w)) : int(round(0.62 * w))] = 0
    # Bottom-right region star / exploration label / UID
    mask[int(round(0.84 * h)) :, int(round(0.82 * w)) :] = 0
    # Right-edge map layer toggle widget
    mask[int(round(0.38 * h)) : int(round(0.62 * h)), int(round(0.93 * w)) :] = 0

    if mask_right_sidebar is None:
        has_sidebar = _detect_yellow_quest_sidebar(arr) or detect_region_drawer_open(image)["open"]
    else:
        has_sidebar = bool(mask_right_sidebar)

    if has_sidebar:
        mask[:, int(round(0.73 * w)) :] = 0

    return mask


def _safe_map_stem(map_name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(map_name).strip())
    return cleaned or "map"


@dataclass
class _AtlasEntry:
    map_name: str
    width: int
    height: int
    center_px: tuple[float, float]
    center_game_xy: tuple[float, float]
    px_per_game_unit: float
    axis_sign: tuple[float, float]
    keypoints: tuple[Any, ...]
    descriptors: np.ndarray | None


class BigMapLocalizer:
    """OpenCV SIFT + RANSAC big-map localizer and pair-wise visual odometry."""

    def __init__(
        self,
        atlas_dir: Path = DEFAULT_ATLAS_DIR,
        *,
        ratio_thresh: float = 0.75,
        min_inliers: int = 8,
        ransac_reproj_thresh: float = 4.0,
        max_rotation_deg: float = 15.0,
    ) -> None:
        self.atlas_dir = Path(atlas_dir)
        self.ratio_thresh = float(ratio_thresh)
        self.min_inliers = int(min_inliers)
        self.ransac_reproj_thresh = float(ransac_reproj_thresh)
        self.max_rotation_deg = float(max_rotation_deg)
        self._cache: dict[str, _AtlasEntry] = {}
        self._sift: Any = None
        self._matcher: Any = None

    def _ensure_cv(self) -> tuple[Any, Any, Any]:
        cv2 = _cv2()
        if self._sift is None:
            self._sift = cv2.SIFT_create()
        if self._matcher is None:
            self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        return cv2, self._sift, self._matcher

    def _atlas_paths(self, map_name: str) -> tuple[Path, Path]:
        stem = _safe_map_stem(map_name)
        return self.atlas_dir / f"{stem}.png", self.atlas_dir / f"{stem}.json"

    def _extract_features(
        self,
        image: Image.Image,
        *,
        apply_hud_mask: bool = True,
    ) -> tuple[tuple[Any, ...], np.ndarray | None]:
        _, sift, _ = self._ensure_cv()
        gray = _gray_array(image)
        mask = build_map_hud_mask(image) if apply_hud_mask else None
        kp, des = sift.detectAndCompute(gray, mask)
        return tuple(kp or ()), des

    def _match_descriptors(
        self,
        des_query: np.ndarray | None,
        des_train: np.ndarray | None,
    ) -> list[Any]:
        if des_query is None or des_train is None:
            return []
        if len(des_query) < 2 or len(des_train) < 2:
            return []
        _, _, matcher = self._ensure_cv()
        raw = matcher.knnMatch(des_query, des_train, k=2)
        good = []
        ratio = self.ratio_thresh
        for pair in raw:
            if len(pair) == 2:
                m, n = pair
                if m.distance < ratio * n.distance:
                    good.append(m)
        return good

    def has_atlas(self, map_name: str) -> bool:
        """Return True if an atlas is cached in memory or saved on disk."""
        if map_name in self._cache:
            return True
        img_path, meta_path = self._atlas_paths(map_name)
        return img_path.is_file() and meta_path.is_file()

    def _load_atlas(self, map_name: str) -> _AtlasEntry | None:
        if map_name in self._cache:
            return self._cache[map_name]
        img_path, meta_path = self._atlas_paths(map_name)
        if not (img_path.is_file() and meta_path.is_file()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("RGB")
        kp, des = self._extract_features(im, apply_hud_mask=True)
        w, h = im.size
        c_px = meta.get("center_px") or [w / 2.0, h / 2.0]
        c_game = meta.get("center_game_xy") or [0.0, 0.0]
        axis_sign = meta.get("axis_sign") or [-1.0, -1.0]
        entry = _AtlasEntry(
            map_name=str(meta.get("map_name") or map_name),
            width=int(w),
            height=int(h),
            center_px=(float(c_px[0]), float(c_px[1])),
            center_game_xy=(float(c_game[0]), float(c_game[1])),
            px_per_game_unit=float(meta.get("px_per_game_unit", 1.0)),
            axis_sign=(float(axis_sign[0]), float(axis_sign[1])),
            keypoints=kp,
            descriptors=des,
        )
        self._cache[map_name] = entry
        return entry

    def register_atlas_tile(
        self,
        image: Image.Image,
        map_name: str,
        center_game_xy: tuple[float, float],
        px_per_game_unit: float = 1.0,
        axis_sign: tuple[float, float] = (-1.0, -1.0),
        save: bool = True,
    ) -> dict[str, Any]:
        """Register an atlas reference image + coordinate metadata and cache SIFT."""
        if px_per_game_unit == 0:
            raise ValueError("px_per_game_unit must be non-zero")
        if len(center_game_xy) != 2 or len(axis_sign) != 2:
            raise ValueError("center_game_xy and axis_sign must be 2-element tuples")
        if axis_sign[0] == 0 or axis_sign[1] == 0:
            raise ValueError("axis_sign components must be non-zero")

        rgb = image.convert("RGB")
        w, h = rgb.size
        kp, des = self._extract_features(rgb, apply_hud_mask=True)

        center_px = (w / 2.0, h / 2.0)
        gx, gy = float(center_game_xy[0]), float(center_game_xy[1])
        sx, sy = float(axis_sign[0]), float(axis_sign[1])
        ppgu = float(px_per_game_unit)

        entry = _AtlasEntry(
            map_name=map_name,
            width=w,
            height=h,
            center_px=center_px,
            center_game_xy=(gx, gy),
            px_per_game_unit=ppgu,
            axis_sign=(sx, sy),
            keypoints=kp,
            descriptors=des,
        )
        self._cache[map_name] = entry

        img_path_str: str | None = None
        meta_path_str: str | None = None
        if save:
            self.atlas_dir.mkdir(parents=True, exist_ok=True)
            img_path, meta_path = self._atlas_paths(map_name)
            rgb.save(img_path, format="PNG")
            meta = {
                "map_name": map_name,
                "image_file": img_path.name,
                "width": w,
                "height": h,
                "center_px": [center_px[0], center_px[1]],
                "center_game_xy": [gx, gy],
                "px_per_game_unit": ppgu,
                "axis_sign": [sx, sy],
                "keypoints": len(kp),
            }
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            img_path_str = str(img_path)
            meta_path_str = str(meta_path)

        return {
            "ok": True,
            "map_name": map_name,
            "atlas_size": [w, h],
            "center_px": [center_px[0], center_px[1]],
            "center_game_xy": [gx, gy],
            "px_per_game_unit": ppgu,
            "axis_sign": [sx, sy],
            "keypoints": len(kp),
            "saved": bool(save),
            "image_path": img_path_str,
            "meta_path": meta_path_str,
        }

    def localize_big_map(
        self,
        image: Image.Image,
        map_name: str = "Teyvat",
    ) -> dict[str, Any]:
        """Match a live big-map screenshot against the registered atlas tile."""

        def _fail(reason: str, inliers: int = 0) -> dict[str, Any]:
            return {
                "ok": False,
                "map_name": map_name,
                "center_game_xy": None,
                "center_atlas_px": None,
                "estimated_scale": 0.0,
                "inliers": int(inliers),
                "confidence": 0.0,
                "reason": reason,
            }

        entry = self._load_atlas(map_name)
        if entry is None:
            return _fail("atlas_not_found")
        if entry.descriptors is None or len(entry.keypoints) < 4:
            return _fail("atlas_insufficient_keypoints")

        kp_live, des_live = self._extract_features(image, apply_hud_mask=True)
        if des_live is None or len(kp_live) < 4:
            return _fail("insufficient_keypoints")

        good = self._match_descriptors(des_live, entry.descriptors)
        if len(good) < max(4, self.min_inliers):
            return _fail("insufficient_matches")

        cv2, _, _ = self._ensure_cv()
        pts_live = np.float32([kp_live[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_atlas = np.float32([entry.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        M, inliers_mask = cv2.estimateAffinePartial2D(
            pts_live,
            pts_atlas,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_thresh,
        )
        if M is None or inliers_mask is None:
            return _fail("ransac_failed")

        inlier_count = int(inliers_mask.ravel().sum())
        if inlier_count < self.min_inliers:
            return _fail("insufficient_inliers", inliers=inlier_count)

        # Validate rigid similarity invariants: Genshin big map is north-up.
        a, b = float(M[0, 0]), float(M[1, 0])
        s_live_to_atlas = math.hypot(a, b)
        rot_deg = abs(math.degrees(math.atan2(b, a)))
        if s_live_to_atlas < 0.05 or s_live_to_atlas > 20.0 or rot_deg > self.max_rotation_deg:
            return _fail("invalid_transform", inliers=inlier_count)

        live_w, live_h = image.size
        cx_live, cy_live = live_w / 2.0, live_h / 2.0
        atlas_px = float(M[0, 0] * cx_live + M[0, 1] * cy_live + M[0, 2])
        atlas_py = float(M[1, 0] * cx_live + M[1, 1] * cy_live + M[1, 2])

        dx_atlas = atlas_px - entry.center_px[0]
        dy_atlas = atlas_py - entry.center_px[1]
        gx = entry.center_game_xy[0] + dx_atlas / (entry.px_per_game_unit * entry.axis_sign[0])
        gy = entry.center_game_xy[1] + dy_atlas / (entry.px_per_game_unit * entry.axis_sign[1])

        # estimated_scale = live zoom relative to atlas (>1 means live is zoomed in).
        estimated_scale = 1.0 / s_live_to_atlas
        inlier_ratio = inlier_count / float(max(1, len(good)))
        support = min(1.0, inlier_count / 20.0)
        confidence = _clamp(inlier_ratio * (0.5 + 0.5 * support), 0.0, 1.0)

        return {
            "ok": True,
            "map_name": entry.map_name,
            "center_game_xy": [round(gx, 3), round(gy, 3)],
            "center_atlas_px": [round(atlas_px, 2), round(atlas_py, 2)],
            "estimated_scale": round(estimated_scale, 4),
            "inliers": inlier_count,
            "confidence": round(confidence, 4),
            "reason": "ok",
        }

    def estimate_pan_delta(
        self,
        before_img: Image.Image,
        after_img: Image.Image,
    ) -> dict[str, Any]:
        """Estimate normalized terrain shift `(dx_norm, dy_norm)` between two frames.

        Uses pair-wise SIFT + RANSAC similarity transform from `before_img` to
        `after_img`. Positive `dx_norm` means map terrain moved RIGHT on screen;
        positive `dy_norm` means map terrain moved DOWN on screen.
        """
        fail = {
            "ok": False,
            "dx_norm": 0.0,
            "dy_norm": 0.0,
            "scale_ratio": 1.0,
            "inliers": 0,
        }

        kp1, des1 = self._extract_features(before_img, apply_hud_mask=True)
        kp2, des2 = self._extract_features(after_img, apply_hud_mask=True)
        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return fail

        good = self._match_descriptors(des1, des2)
        if len(good) < max(4, self.min_inliers):
            return fail

        cv2, _, _ = self._ensure_cv()
        pts_before = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_after = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        M, inliers_mask = cv2.estimateAffinePartial2D(
            pts_before,
            pts_after,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_thresh,
        )
        if M is None or inliers_mask is None:
            return fail

        inlier_count = int(inliers_mask.ravel().sum())
        if inlier_count < self.min_inliers:
            return {**fail, "inliers": inlier_count}

        a, b = float(M[0, 0]), float(M[1, 0])
        scale_ratio = math.hypot(a, b)
        rot_deg = abs(math.degrees(math.atan2(b, a)))
        if scale_ratio < 0.1 or scale_ratio > 10.0 or rot_deg > self.max_rotation_deg:
            return {**fail, "inliers": inlier_count}

        bw, bh = before_img.size
        aw, ah = after_img.size
        bcx, bcy = bw / 2.0, bh / 2.0
        mapped_x = float(M[0, 0] * bcx + M[0, 1] * bcy + M[0, 2])
        mapped_y = float(M[1, 0] * bcx + M[1, 1] * bcy + M[1, 2])

        dx_px = mapped_x - (aw / 2.0)
        dy_px = mapped_y - (ah / 2.0)

        return {
            "ok": True,
            "dx_norm": round(dx_px / float(max(1, aw)), 5),
            "dy_norm": round(dy_px / float(max(1, ah)), 5),
            "scale_ratio": round(scale_ratio, 4),
            "inliers": inlier_count,
        }


def _clean_ocr_text(text: str) -> str:
    """Collapse spurious inter-character spaces produced by WinRT zh-Hans OCR."""
    stripped = str(text or "").strip()
    if not stripped:
        return ""
    return _CJK_SPACE_RE.sub("", stripped)


def _normalize_match_text(text: str) -> str:
    """Normalize text for case/width/whitespace-insensitive region matching."""
    norm = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(norm.split())


class _PersistentWinRTOcr:
    """Serialize requests to a reusable WinRT process; timeout invalidates the stream."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        atexit.register(self.close)

    def close(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2)
            for stream in (proc.stdin, proc.stdout):
                if stream:
                    stream.close()

    def recognize(self, executable, path, timeout):
        with self.lock:
            try:
                if self.proc is None or self.proc.poll() is not None:
                    self.close()
                    # Initialize WinRT once; each request owns and disposes its image handles.
                    setup, rest = _WINRT_OCR_PS_SCRIPT.split('$imgPath = $env:UGA_OCR_IMAGE_PATH', 1)
                    image_setup, engine_and_result = rest.split('$engine = $null', 1)
                    engine_setup, result = engine_and_result.split('$res = Await', 1)
                    script = (setup + '\n[Console]::InputEncoding = [System.Text.Encoding]::UTF8\n'
                              + '$engine = $null' + engine_setup.replace('exit 0', "throw 'No OCR engine'")
                              + '\nwhile ($null -ne ($imgPath = [Console]::ReadLine())) { try {\n'
                              + image_setup + '$res = Await' + result
                              + '\n} catch { [Console]::WriteLine(\'{"error":"ocr_failed"}\') } finally {'
                              + ' if ($bitmap) { $bitmap.Dispose(); $bitmap = $null };'
                              + ' if ($stream) { $stream.Dispose(); $stream = $null } } }')
                    self.proc = subprocess.Popen(
                        [executable, '-NoProfile', '-NonInteractive', '-Command', script],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        text=True, encoding='utf-8', errors='replace', bufsize=1,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                    )
                    self.responses = queue.Queue()
                    def read_lines(proc, responses):
                        try:
                            for line in proc.stdout:
                                responses.put(line)
                        finally:
                            responses.put(None)
                    threading.Thread(target=read_lines, args=(self.proc, self.responses), daemon=True).start()
                self.proc.stdin.write(str(path) + '\n')
                self.proc.stdin.flush()
                line = self.responses.get(timeout=max(.01, timeout))
                if line is None:
                    raise RuntimeError('OCR worker exited')
                parsed = json.loads(line.lstrip('\ufeff'))
                if isinstance(parsed, dict) and 'error' in parsed:
                    raise RuntimeError('OCR worker failed')
                return line
            except Exception:
                self.close()
                raise


_WINRT_OCR_WORKER = _PersistentWinRTOcr()


def windows_native_ocr(
    image: Image.Image,
    *,
    timeout_s: float = 12.0,
) -> list[dict[str, Any]]:
    """Run Windows built-in WinRT OCR (`Windows.Media.Ocr.OcrEngine`) via PowerShell.

    Writes `image` to a temporary PNG and runs a single `powershell.exe` WinRT
    invocation. Gracefully returns `[]` on non-Windows hosts or any runtime error.
    """
    if os.name != "nt":
        return []
    ps_exe = shutil.which("powershell.exe") or shutil.which("powershell")
    if not ps_exe:
        return []

    try:
        rgb = image.convert("RGB")
        with tempfile.TemporaryDirectory(prefix="uga-ocr-") as tmpdir:
            png_path = Path(tmpdir) / "frame.png"
            rgb.save(png_path, format="PNG")

            env = os.environ.copy()
            env["UGA_OCR_IMAGE_PATH"] = str(png_path)
            try:
                raw_out = _WINRT_OCR_WORKER.recognize(ps_exe, png_path, timeout_s).strip()
            except Exception:
                proc = subprocess.run(
                    [ps_exe, "-NoProfile", "-NonInteractive", "-Command", _WINRT_OCR_PS_SCRIPT],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=timeout_s, env=env, check=False,
                )
                if proc.returncode != 0:
                    return []
                raw_out = (proc.stdout or "").strip()
            if not raw_out:
                return []
            # Keep the last JSON line in case PowerShell printed preamble text.
            json_line = raw_out.splitlines()[-1].strip()
            parsed = json.loads(json_line)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list):
                return []

            items: list[dict[str, Any]] = []
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                text = _clean_ocr_text(str(row.get("text") or ""))
                if not text:
                    continue
                bbox = row.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    bbox_vals = [float(v) for v in bbox]
                else:
                    x_val = float(row.get("x", 0.0))
                    y_val = float(row.get("y", 0.0))
                    bbox_vals = [x_val, y_val, x_val, y_val]
                x_val = float(row.get("x", (bbox_vals[0] + bbox_vals[2]) / 2.0))
                y_val = float(row.get("y", (bbox_vals[1] + bbox_vals[3]) / 2.0))
                items.append(
                    {
                        "text": text,
                        "x": round(x_val, 4),
                        "y": round(y_val, 4),
                        "bbox": [round(v, 4) for v in bbox_vals],
                    }
                )
            return items
    except Exception:
        return []


class RegionDrawerOCR:
    """Region-switcher drawer OCR matcher with BGI-style bottom-up filtering."""

    def __init__(
        self,
        ocr_fn: Callable[[Image.Image], list[dict[str, Any]]] | None = None,
    ) -> None:
        self._ocr_fn: Callable[[Image.Image], list[dict[str, Any]]] = (
            ocr_fn if ocr_fn is not None else windows_native_ocr
        )

    # Standard 2-column region drawer row partners: (left_col_name, right_col_name)
    _ROW_PARTNERS: tuple[tuple[str, str], ...] = (
        ("蒙德", "璃月"),
        ("稻妻", "须弥"),
        ("枫丹", "纳塔"),
        ("挪德卡莱", "至冬"),
        ("渊下宫", "层岩巨渊"),
        ("旧日之海", "远古圣山"),
        ("尘歌壶", "千星奇域"),
    )

    def _run_ocr(self, image: Image.Image) -> list[dict[str, Any]]:
        """Run OCR; when using default WinRT OCR, crop & upscale the right-side drawer ROI for crisp Chinese text."""
        if self._ocr_fn is not windows_native_ocr:
            return self._ocr_fn(image) or []
        pil = image.convert("RGB")
        w, h = pil.size
        if w < 100 or h < 100:
            return windows_native_ocr(pil) or []
        rx1, ry1, rx2, ry2 = 0.63, 0.02, 0.99, 0.88
        cx1, cy1 = int(round(rx1 * w)), int(round(ry1 * h))
        cx2, cy2 = int(round(rx2 * w)), int(round(ry2 * h))
        crop = pil.crop((cx1, cy1, cx2, cy2))
        cw, ch = crop.size
        upscaled = crop.resize((cw * 2, ch * 2), Image.Resampling.BICUBIC)
        lines = windows_native_ocr(upscaled) or []
        mapped: list[dict[str, Any]] = []
        for row in lines:
            if not isinstance(row, dict):
                continue
            bbox_raw = row.get("bbox")
            if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
                bx1 = rx1 + float(bbox_raw[0]) * (rx2 - rx1)
                by1 = ry1 + float(bbox_raw[1]) * (ry2 - ry1)
                bx2 = rx1 + float(bbox_raw[2]) * (rx2 - rx1)
                by2 = ry1 + float(bbox_raw[3]) * (ry2 - ry1)
                mx = (bx1 + bx2) / 2.0
                my = (by1 + by2) / 2.0
                mapped.append({**row, "x": round(mx, 4), "y": round(my, 4),
                               "bbox": [round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)]})
            else:
                mx = rx1 + float(row.get("x", 0.5)) * (rx2 - rx1)
                my = ry1 + float(row.get("y", 0.5)) * (ry2 - ry1)
                mapped.append({**row, "x": round(mx, 4), "y": round(my, 4)})
        return mapped

    def find_region_click_xy(
        self,
        image: Image.Image,
        target_region: str,
        aliases: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Locate the click coordinate for `target_region` inside the region drawer.

        Implements BGI's bottom-up scan & interference exclusion:
        1. Sorts OCR lines from BOTTOM to TOP (`-y`).
        2. Skips any line containing interference terms (`每日委托`, `游逸旅闻`,
           `探索度`, `声望`, `地脉`).
        3. Matches `target_region` or any alias via normalized substring/exact match.
        4. If a highlighted active-region button is missed by OCR, infers its exact
           click coordinate from its 2-column row partner (e.g., 稻妻 -> 须弥).
        """
        raw_lines = self._run_ocr(image) or []
        candidates: list[dict[str, Any]] = []
        for row in raw_lines:
            if not isinstance(row, dict):
                continue
            text = _clean_ocr_text(str(row.get("text") or ""))
            if not text:
                continue
            bbox_raw = row.get("bbox")
            if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
                bbox = [float(v) for v in bbox_raw]
            else:
                rx = float(row.get("x", 0.0))
                ry = float(row.get("y", 0.0))
                bbox = [rx, ry, rx, ry]
            x = float(row.get("x", (bbox[0] + bbox[2]) / 2.0))
            y = float(row.get("y", (bbox[1] + bbox[3]) / 2.0))
            candidates.append(
                {
                    "text": text,
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "bbox": [round(v, 4) for v in bbox],
                }
            )

        # Bottom-to-top ordering matches BGI's drawer scan (commit b08a78a).
        candidates.sort(key=lambda item: float(item["y"]), reverse=True)

        targets = [
            norm
            for norm in (_normalize_match_text(t) for t in (target_region, *aliases))
            if norm
        ]
        if not targets:
            return {
                "found": False,
                "click_xy": None,
                "matched_text": "",
                "candidates": candidates,
            }

        interference = tuple(_normalize_match_text(t) for t in REGION_OCR_INTERFERENCE_TERMS)

        for item in candidates:
            norm_text = _normalize_match_text(item["text"])
            if not norm_text:
                continue
            if any(bad in norm_text for bad in interference):
                continue
            if any(target in norm_text for target in targets):
                return {
                    "found": True,
                    "click_xy": [item["x"], item["y"]],
                    "matched_text": item["text"],
                    "candidates": candidates,
                }

        # Partner-row geometric fallback: when the currently active region button is highlighted
        # in bright cream/gold and missed by OCR, use its same-row partner (left <-> right column).
        for left_name, right_name in self._ROW_PARTNERS:
            nl, nr = _normalize_match_text(left_name), _normalize_match_text(right_name)
            want_right = any(nr in t or t in nr for t in targets)
            want_left = any(nl in t or t in nl for t in targets)
            if not (want_right or want_left):
                continue
            partner = nl if want_right else nr
            for item in candidates:
                nt = _normalize_match_text(item["text"])
                if partner and partner in nt:
                    click_x = 0.875 if want_right else 0.725
                    return {
                        "found": True,
                        "click_xy": [round(click_x, 4), item["y"]],
                        "matched_text": f"{target_region}(partner:{item['text']})",
                        "candidates": candidates,
                    }

        return {
            "found": False,
            "click_xy": None,
            "matched_text": "",
            "candidates": candidates,
        }


__all__ = [
    "BigMapLocalizer",
    "DEFAULT_ATLAS_DIR",
    "REGION_OCR_INTERFERENCE_TERMS",
    "RegionDrawerOCR",
    "build_map_hud_mask",
    "detect_region_drawer_open",
    "read_zoom_slider",
    "windows_native_ocr",
    "zoom_clicks_needed",
]
