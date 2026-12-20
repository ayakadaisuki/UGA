"""Single-window, read-only Win32 client capture and coarse image diagnostics."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from hashlib import sha256
from typing import TYPE_CHECKING

from .windows import WindowRef, physical_pixels

if TYPE_CHECKING:
    from PIL.Image import Image

MAX_CAPTURE_PIXELS = 4096 * 2160  # At most about 34 MiB for the 32-bit DIB.
MAX_CAPTURE_SIDE = 8192
_PW_CLIENTONLY = 0x0001
_PW_RENDERFULLCONTENT = 0x0002
_HGDI_ERROR = ctypes.c_void_p(-1).value
_SAMPLE_SIDE = 64


class CaptureError(RuntimeError):
    """The requested client area could not be captured."""


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("planes", ctypes.c_uint16),
        ("bit_count", ctypes.c_uint16),
        ("compression", ctypes.c_uint32),
        ("size_image", ctypes.c_uint32),
        ("x_pixels_per_meter", ctypes.c_int32),
        ("y_pixels_per_meter", ctypes.c_int32),
        ("colors_used", ctypes.c_uint32),
        ("colors_important", ctypes.c_uint32),
    ]


class _BitmapInfo(ctypes.Structure):
    _fields_ = [("header", _BitmapInfoHeader), ("colors", ctypes.c_uint32 * 1)]


class _Win32:
    def __init__(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        hwnd, hdc, handle = wintypes.HWND, wintypes.HDC, wintypes.HANDLE
        for dll, name, args, result in (
            (user32, "GetWindowThreadProcessId", [hwnd, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            (user32, "IsWindowVisible", [hwnd], wintypes.BOOL),
            (user32, "IsIconic", [hwnd], wintypes.BOOL),
            (user32, "GetClientRect", [hwnd, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
            (user32, "PrintWindow", [hwnd, hdc, wintypes.UINT], wintypes.BOOL),
            (gdi32, "CreateCompatibleDC", [hdc], hdc),
            (gdi32, "CreateDIBSection", [hdc, ctypes.POINTER(_BitmapInfo), wintypes.UINT,
                                         ctypes.POINTER(ctypes.c_void_p), handle, wintypes.DWORD], handle),
            (gdi32, "SelectObject", [hdc, handle], handle),
            (gdi32, "GdiFlush", [], wintypes.BOOL),
            (gdi32, "DeleteDC", [hdc], wintypes.BOOL),
            (gdi32, "DeleteObject", [handle], wintypes.BOOL),
        ):
            function = getattr(dll, name)
            function.argtypes = args
            function.restype = result
            setattr(self, name, function)


def _pillow():
    try:
        from PIL import Image
    except ModuleNotFoundError as exc:
        if exc.name != "PIL":
            raise
        raise CaptureError("Window observation requires Pillow in the current Python environment.") from exc
    return Image


def _client_size(api: _Win32, ref: WindowRef) -> tuple[int, int]:
    pid = wintypes.DWORD()
    if not api.GetWindowThreadProcessId(ref.hwnd, ctypes.byref(pid)) or pid.value != ref.pid:
        raise CaptureError("The window does not exist or no longer belongs to the requested PID.")
    if not api.IsWindowVisible(ref.hwnd) or api.IsIconic(ref.hwnd):
        raise CaptureError("The requested window is hidden or minimized.")
    rect = wintypes.RECT()
    if not api.GetClientRect(ref.hwnd, ctypes.byref(rect)):
        raise CaptureError("GetClientRect failed for the requested window.")
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        raise CaptureError("The requested window has an empty client area.")
    if max(width, height) > MAX_CAPTURE_SIDE or width * height > MAX_CAPTURE_PIXELS:
        raise CaptureError(
            f"Client area {width}x{height} exceeds the capture limit "
            f"({MAX_CAPTURE_PIXELS} pixels, at most {MAX_CAPTURE_SIDE} per side); resize the window before retrying."
        )
    return width, height


def _capture_bgrx(api: _Win32, ref: WindowRef, size: tuple[int, int]) -> bytes:
    width, height = size
    buffer_size = width * height * 4
    info = _BitmapInfo()
    # A top-down, uncompressed DIB avoids a vertical flip; alpha is undefined.
    info.header = _BitmapInfoHeader(ctypes.sizeof(_BitmapInfoHeader), width, -height, 1, 32, 0,
                                    buffer_size, 0, 0, 0, 0)
    # This is an empty memory DC with a private DIB, not a screen DC or screen copy.
    dc = api.CreateCompatibleDC(None)
    if not dc:
        raise CaptureError("CreateCompatibleDC failed for the capture buffer.")
    bitmap = previous = None
    try:
        bits = ctypes.c_void_p()
        bitmap = api.CreateDIBSection(dc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
        if not bitmap or not bits.value:
            raise CaptureError("CreateDIBSection failed for the capture buffer.")
        selected = api.SelectObject(dc, bitmap)
        if not selected or selected == _HGDI_ERROR:
            raise CaptureError("SelectObject failed for the capture bitmap.")
        previous = selected

        def check_window() -> None:
            if _client_size(api, ref) != size:
                raise CaptureError("The window client area changed size during capture.")

        # The latter flags are a compatibility retry only; both are client-only.
        for flags in (_PW_CLIENTONLY | _PW_RENDERFULLCONTENT, _PW_CLIENTONLY):
            ctypes.memset(bits, 0, buffer_size)
            check_window()
            rendered = api.PrintWindow(ref.hwnd, dc, flags)
            # Synchronize the memory DIB before reading it or overwriting it for a retry.
            api.GdiFlush()
            if rendered:
                check_window()
                return ctypes.string_at(bits, buffer_size)
        raise CaptureError("PrintWindow could not capture this window's client area.")
    finally:
        if previous is not None:
            api.SelectObject(dc, previous)
        api.DeleteDC(dc)
        if bitmap:
            api.DeleteObject(bitmap)


def capture_window(ref: WindowRef) -> Image:
    """Return a detached RGB image of exactly the given Windows client rectangle.

    Never activates the window, captures the desktop, or writes a file. A window
    or its renderer may return a blank/stale frame even when PrintWindow reports
    success. PrintWindow is synchronous and may block: use a disposable process
    (not a timeout thread) if a caller needs a hard deadline.
    """
    if sys.platform != "win32":
        raise CaptureError("Window capture requires Windows.")
    if (not isinstance(ref, WindowRef)
            or type(ref.pid) is not int or not 0 < ref.pid <= 0xFFFFFFFF
            or type(ref.hwnd) is not int or not 0 < ref.hwnd < 1 << (8 * ctypes.sizeof(ctypes.c_void_p))):
        raise CaptureError("A valid WindowRef with an explicit PID and HWND is required.")
    image_api = _pillow()
    api = _Win32()
    with physical_pixels():
        size = _client_size(api, ref)
        return image_api.frombytes("RGB", size, _capture_bgrx(api, ref, size), "raw", "BGRX")


def describe_frame(image: Image) -> dict[str, str | int | float | None]:
    """Return JSON-friendly, non-semantic quality and a sampled visual signature.

    Quality is ``usable`` when the sample is not empty, nearly black, or nearly
    uniform; it cannot certify a fresh/correct render. Identical signatures only
    establish equality of coarse samples; different signatures do not prove movement.
    """
    image_api = _pillow()
    from PIL import ImageStat

    width, height = image.size
    result: dict[str, str | int | float | None] = {
        "width": width,
        "height": height,
        "quality": "empty",
        "signature": None,
        "luma_mean": None,
        "luma_stddev": None,
    }
    if width <= 0 or height <= 0:
        return result
    sample_size = (min(width, _SAMPLE_SIDE), min(height, _SAMPLE_SIDE))
    sample = image.resize(sample_size, image_api.Resampling.BOX).convert("RGB")
    rgb = ImageStat.Stat(sample)
    luma = ImageStat.Stat(sample.convert("L"))
    spread = max(rgb.stddev)
    quality = "usable"
    if max(rgb.mean) <= 5 and spread <= 3:
        quality = "black"
    elif spread < 1:
        quality = "flat"
    result.update(
        quality=quality,
        signature=sha256(f"rgb-box64:{width}x{height}:".encode("ascii") + sample.tobytes()).hexdigest(),
        luma_mean=round(luma.mean[0], 3),
        luma_stddev=round(luma.stddev[0], 3),
    )
    return result


def inspect_hud(image: Image, *, fast_mode: bool = False) -> dict:
    """Inspect a supported 16:9 frame for a small set of Genshin HUD cues.

    This is an offline, CPU-only image heuristic. It never changes ``image`` and
    deliberately returns ``unknown`` for small or non-16:9 synthetic frames.
    """
    width, height = image.size
    unknown = {
        "ui_mode": "unknown",
        "minimap_present": False,
        "hp_bar_present": False,
        "hp_ratio": None,
        "low_hp": False,
        "f_prompt_visible": False,
    }
    if (width < 480 or height < 270
            or abs(width / height - 16 / 9) > 0.08):
        return unknown

    import numpy as np

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    # The player's HP bar sits just above the lower screen edge. Requiring both
    # a colored left cap and a mostly bar-like row rejects scene-color noise.
    # The fill shifts from green to yellow-green at high HP, and the empty slot
    # is translucent, so bright scenes can bleed through; judge the row by the
    # cap/fill geometry instead of assuming a dark slot behind it.
    x0, x1 = int(w * 0.424), int(w * 0.576)
    y0, y1 = int(h * 0.927), min(h, int(h * 0.946) + 1)
    hp_pixels = rgb[y0:y1, x0:x1].astype(np.int16)
    red, green, blue = (hp_pixels[..., i] for i in range(3))
    green_fill = ((green >= 150) & (green - blue >= 80)
                  & (green - red >= -30) & (red <= 240))
    red_fill = ((red >= 170) & (green <= 135) & (blue <= 105) & (red - blue >= 80) & (red - green >= 50))
    fill = green_fill | red_fill
    maroon_slot = (red >= 42) & (red <= 155) & (red - blue >= 18) & (red - green >= 12)
    # Translucent peach-orange damage-drain trail immediately after a large HP drop.
    damage_drain = ((red >= 210) & (green >= 120) & (green <= 190) & (blue <= 135)
                    & (red - green >= 60) & (green - blue >= 35))
    white_text = hp_pixels.min(axis=2) >= 175
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    low_saturation = hp_pixels.max(axis=2) - hp_pixels.min(axis=2) <= 65
    dark_slot = (luma <= 95) & low_saturation
    bar_width = max(1, x1 - x0)
    left_limit = max(1, int(np.ceil(bar_width * 0.08)))
    required_left_run = max(1, int(np.ceil(bar_width * 0.04)))
    hp_candidates: list[tuple[float, float]] = []
    for row in range(fill.shape[0]):
        row_fill = fill[row]
        row_maroon = maroon_slot[row]
        row_white = white_text[row]
        left = row_fill[:left_limit]
        has_left_cap = False
        if left.any():
            padded = np.pad(left.astype(np.int8), (1, 1))
            starts = np.flatnonzero(np.diff(padded) == 1)
            ends = np.flatnonzero(np.diff(padded) == -1)
            has_left_cap = bool(len(starts) and int((ends - starts).max()) >= required_left_run)
        if has_left_cap:
            recognized = row_fill | row_white | dark_slot[row] | row_maroon
            coverage = float(recognized.mean())
            min_fill = bar_width * (0.04 if coverage >= 0.45 else 0.10)
            if coverage >= 0.30 and int(row_fill.sum()) >= min_fill:
                colored_columns = np.flatnonzero(row_fill)
                if len(colored_columns):
                    ratio = float(np.clip((int(colored_columns[-1]) + 1) / bar_width, 0.01, 1.0))
                    hp_candidates.append((coverage, ratio))
                    continue
        # Critical red HP bar (<5%, e.g. 299/16919): empty bar turns maroon with white HP digits
        # (and briefly shows an orange damage-drain trail on the left right after fall damage).
        maroon_cov = float(row_maroon.mean())
        crit_cov = float((row_fill | row_maroon | damage_drain[row] | row_white).mean())
        if maroon_cov >= 0.25 and crit_cov >= 0.55 and int(row_white.sum()) >= 6:
            ratio = float(np.clip(int(row_fill.sum()) / bar_width, 0.01, 0.30))
            hp_candidates.append((crit_cov, ratio))
    hp_bar_present = bool(hp_candidates)
    hp_ratio = (round(float(np.median([ratio for _coverage, ratio in hp_candidates])), 3)
                if hp_bar_present else None)

    # The map disk must have real texture in addition to a cyan player arrow,
    # or the alternate Paimon + party-keycaps evidence used by some HUD states.
    arrow_box = rgb[int(h * 0.103):max(int(h * 0.103) + 1, int(h * 0.125)),
                    int(w * 0.080):max(int(w * 0.080) + 1, int(w * 0.096))].astype(np.int16)
    arrow_pixels = ((arrow_box[..., 2] >= 185) & (arrow_box[..., 1] >= 165)
                    & (arrow_box[..., 2] - arrow_box[..., 0] >= 55))
    has_cyan_arrow = int(arrow_pixels.sum()) >= 3
    paimon = rgb[int(h * 0.025):max(int(h * 0.025) + 1, int(h * 0.075)),
                 int(w * 0.018):max(int(w * 0.018) + 1, int(w * 0.045))]
    paimon_white_ratio = float((paimon.min(axis=2) >= 205).mean())
    enough_paimon = 0.06 <= paimon_white_ratio <= 0.55
    white_keycaps = 0
    for y_fraction in (0.261, 0.347, 0.433, 0.519):
        center_y = int(h * y_fraction)
        key_box = rgb[max(0, center_y - int(h * 0.018)):min(h, center_y + int(h * 0.018) + 1),
                      int(w * 0.963):max(int(w * 0.963) + 1, int(w * 0.986))]
        if key_box.size and int((key_box.min(axis=2) >= 195).sum()) >= 3:
            white_keycaps += 1
    map_roi = rgb[int(h * 0.04):max(int(h * 0.04) + 1, int(h * 0.19)),
                  int(w * 0.04):max(int(w * 0.04) + 1, int(w * 0.135))].astype(np.float32)
    map_luma = (0.299 * map_roi[..., 0] + 0.587 * map_roi[..., 1] + 0.114 * map_roi[..., 2])
    textured_map = float(map_luma.std()) >= 10.0
    minimap_present = textured_map and (has_cyan_arrow or (enough_paimon and white_keycaps >= 2))

    f_box = _find_f_prompt_box(rgb)
    f_prompt_visible = f_box is not None
    f_prompt_text = read_f_prompt_text(image, rgb=rgb, f_box=f_box) if f_prompt_visible and not fast_mode else None
    if hp_bar_present and minimap_present:
        ui_mode = "world_gameplay"
    elif not hp_bar_present and not minimap_present:
        quality = describe_frame(image)["quality"]
        close_roi = rgb[int(h * 0.025):max(int(h * 0.025) + 1, int(h * 0.085)),
                        int(w * 0.945):max(int(w * 0.945) + 1, int(w * 0.985))]
        close_white_ratio = float((close_roi.min(axis=2) >= 200).mean()) if close_roi.size else 0.0
        no_cyan_arrow = not has_cyan_arrow
        ui_mode = ("menu_or_overlay" if quality == "usable" and no_cyan_arrow
                   and 0.04 <= close_white_ratio <= 0.45 else "unknown")
    else:
        ui_mode = "unknown"

    return {
        "ui_mode": ui_mode,
        "minimap_present": bool(minimap_present),
        "hp_bar_present": hp_bar_present,
        "hp_ratio": hp_ratio,
        "low_hp": hp_ratio is not None and hp_ratio < 0.35,
        "f_prompt_visible": f_prompt_visible,
        "f_prompt_text": f_prompt_text,
    }


def _find_f_prompt_box(rgb) -> tuple[int, int, int] | None:
    """Find a white F keycap followed by the dark-and-white interaction strip; return (gx, gy, side) or None."""
    import numpy as np

    height, width = rgb.shape[:2]
    x0, x1 = int(width * 0.570), min(width, int(width * 0.645))
    y0, y1 = int(height * 0.44), min(height, int(height * 0.60))
    region = rgb[y0:y1, x0:x1].astype(np.int16)
    if not region.size:
        return None
    white = ((region.min(axis=2) >= 210)
             & (region.max(axis=2) - region.min(axis=2) <= 25)).astype(np.int32)
    dark = (region.max(axis=2) <= 110).astype(np.int32)

    def integral(mask):
        return np.pad(mask.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    white_sum, dark_sum = integral(white), integral(dark)

    def counts(table, side):
        return (table[side:, side:] - table[:-side, side:]
                - table[side:, :-side] + table[:-side, :-side])

    min_side = max(5, int(round(width * 0.012)))
    max_side = max(min_side, int(round(width * 0.022)))
    for side in range(min_side, max_side + 1):
        if side > region.shape[0] or side > region.shape[1]:
            continue
        white_count = counts(white_sum, side)
        dark_count = counts(dark_sum, side)
        candidates = np.argwhere((white_count >= side * side * 0.45)
                                 & (white_count <= side * side * 0.88)
                                 & (dark_count >= side * side * 0.05)
                                 & (dark_count <= side * side * 0.35))
        for local_y, local_x in candidates:
            gx, gy = x0 + int(local_x), y0 + int(local_y)
            panel_y0 = max(0, gy + side // 2 - side // 2)
            panel_y1 = min(height, panel_y0 + side)
            panel_x0 = gx + side + int(round(width * 0.025))
            panel_x1 = min(width, gx + side + int(round(width * 0.09)))
            if panel_x1 <= panel_x0:
                continue
            panel = rgb[panel_y0:panel_y1, panel_x0:panel_x1].astype(np.int16)
            if not panel.size:
                continue
            panel_dark = panel.max(axis=2) <= 110
            panel_white = panel.min(axis=2) >= 175
            if panel_dark.mean() >= 0.15 and int(panel_white.sum()) >= max(2, int(panel.size * 0.015)):
                return (gx, gy, side)
    return None


def _has_f_prompt(rgb) -> bool:
    return _find_f_prompt_box(rgb) is not None


def read_f_prompt_text(
    image: Image,
    *,
    rgb=None,
    f_box: tuple[int, int, int] | None = None,
    ocr_fn=None,
) -> str | None:
    """Read the label text next to an already-detected [F] interaction keycap via local OCR; None on failure."""
    import numpy as np
    from PIL import Image as PilImage

    arr = rgb if rgb is not None else np.asarray(image.convert("RGB"))
    box = f_box if f_box is not None else _find_f_prompt_box(arr)
    if box is None:
        return None
    gx, gy, side = box
    h, w = arr.shape[:2]
    x0 = min(w - 1, gx + side + int(round(w * 0.015)))
    x1 = min(w, gx + side + int(round(w * 0.18)))
    y0 = max(0, gy - int(round(side * 1.2)))
    y1 = min(h, gy + int(round(side * 2.2)))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    crop = PilImage.fromarray(arr[y0:y1, x0:x1])
    up = crop.resize((crop.width * 2, crop.height * 2), PilImage.Resampling.BICUBIC)
    try:
        if ocr_fn is None:
            from .map_vision import windows_native_ocr
            items = windows_native_ocr(up, timeout_s=3.0) or []
        else:
            items = ocr_fn(up) or []
        text = "".join(str(it.get("text") or "").strip() for it in items if isinstance(it, dict)).strip()
        return text or None
    except Exception:
        return None


_REF_SCENE_CACHE: dict[str, tuple[Any, Any, float]] = {}


def _extract_aim_scene_features(rgb):
    import cv2
    import numpy as np

    h, w = rgb.shape[:2]
    crop = rgb[int(h * 0.14):max(int(h * 0.14) + 1, int(h * 0.72)),
               int(w * 0.18):max(int(w * 0.18) + 1, int(w * 0.82))]
    small = cv2.resize(crop, (160, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = (gray - float(gray.mean())) / (float(gray.std()) + 1e-5)
    dark_ratio = float((hsv[..., 2] < 48).mean())
    return hist, gray, dark_ratio


def assess_device_aim_scene(
    image: Image,
    ref_frame_path: str | Path | None,
    *,
    rgb=None,
) -> dict[str, Any]:
    """Compare a live device_aim frame against the stage reference frame to reject wall/ceiling occlusion."""
    if not ref_frame_path:
        return {"ref_checked": False, "scene_matched": None}
    ref_key = str(ref_frame_path)
    ref_feats = _REF_SCENE_CACHE.get(ref_key)
    if ref_feats is None:
        from pathlib import Path
        from PIL import Image
        ref_p = Path(ref_key)
        if not ref_p.is_file():
            return {"ref_checked": False, "scene_matched": None}
        import numpy as np
        with Image.open(ref_p) as ref_im:
            ref_rgb = np.asarray(ref_im.convert("RGB"))
        ref_feats = _extract_aim_scene_features(ref_rgb)
        _REF_SCENE_CACHE[ref_key] = ref_feats
    import cv2
    import numpy as np
    live_rgb = rgb if rgb is not None else np.asarray(image.convert("RGB"))
    live_hist, live_gray, live_dark = _extract_aim_scene_features(live_rgb)
    ref_hist, ref_gray, ref_dark = ref_feats
    hist_sim = float(cv2.compareHist(live_hist, ref_hist, cv2.HISTCMP_CORREL))
    struct_sim = float(np.mean(live_gray * ref_gray))
    scene_matched = bool(
        hist_sim >= 0.65
        and struct_sim >= 0.25
        and (live_dark - ref_dark) <= 0.25
    )
    return {
        "ref_checked": True,
        "hist_sim": round(hist_sim, 3),
        "struct_sim": round(struct_sim, 3),
        "dark_ratio": round(live_dark, 3),
        "ref_dark_ratio": round(ref_dark, 3),
        "scene_matched": scene_matched,
    }


def annotate_for_model(image: Image, *, label: str = "") -> Image:
    """Return a fresh RGB frame with a compact, safely placed horizontal scale."""
    result = image.convert("RGB").copy()
    width, height = result.size
    if width < 480 or height < 270:
        return result

    from PIL import ImageDraw

    x0, x1 = int(width * 0.22), int(width * 0.78)
    y1 = min(22, int(height * 0.04))
    if y1 <= 0:
        return result
    draw = ImageDraw.Draw(result)
    draw.rectangle((x0, 0, x1 - 1, y1 - 1), fill=(18, 22, 28))
    if label:
        draw.text((x0 + 4, 1), label, fill=(235, 239, 242))

    center = width // 2
    scale = width / 1152.0
    for value in (-400, -200, 0, 200, 400):
        raw_x = int(round(center + value * scale))
        tick_x = min(x1 - 1, max(x0, raw_x))
        draw.line((tick_x, 0, tick_x, min(4, y1 - 1)), fill=(190, 199, 208), width=1)
        draw.line((tick_x, max(0, y1 - 5), tick_x, y1 - 1), fill=(190, 199, 208), width=1)
        text = f"{value:+d}" if value > 0 else str(value)
        bbox = draw.textbbox((0, 0), text)
        text_width = bbox[2] - bbox[0]
        if value == -400:
            text_x = x0 + 2
        elif value == 400:
            text_x = x1 - text_width - 2
        else:
            text_x = tick_x - text_width // 2
            text_x = min(x1 - text_width - 1, max(x0 + 1, text_x))
        text_y = max(0, y1 - (bbox[3] - bbox[1]) - 1)
        draw.text((text_x, text_y), text, fill=(235, 239, 242))
    return result


def crop_zoom(
    image: Image,
    at: tuple[float, float] | list[float],
    *,
    scale: float = 3.0,
    enhance: bool = True,
    label: str = "",
    annotate: bool = True,
) -> tuple[Image, dict]:
    """Return a non-mutating enlarged RGB crop. Follow mode keeps pixels unmarked."""
    import math
    from numbers import Real

    from PIL import Image as ImageAPI
    from PIL import ImageDraw, ImageFilter, ImageStat

    if (not isinstance(at, (tuple, list)) or len(at) != 2
            or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in at)):
        raise ValueError("at must contain two finite numeric coordinates")
    x, y = map(float, at)
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError("at coordinates must be in [0, 1]")
    if isinstance(scale, bool) or not isinstance(scale, Real) or not math.isfinite(scale) or not 1.5 <= scale <= 6.0:
        raise ValueError("scale must be finite and in [1.5, 6.0]")
    scale = float(scale)
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("image must have positive dimensions")

    crop_w = max(48, min(width, int(round(width / scale))))
    crop_h = max(48, min(height, int(round(height / scale))))
    x0 = max(0, min(width - crop_w, int(round(x * width - crop_w / 2))))
    y0 = max(0, min(height - crop_h, int(round(y * height - crop_h / 2))))
    x1, y1 = x0 + crop_w, y0 + crop_h
    crop = image.convert("RGB").crop((x0, y0, x1, y1))
    raw_luma_mean = float(ImageStat.Stat(crop.convert("L")).mean[0])
    enhanced = bool(enhance and raw_luma_mean < 115)
    if enhanced:
        import numpy as np

        pixels = np.asarray(crop, dtype=np.float32)
        low, high = np.percentile(pixels, (2.0, 99.2))
        if high - low >= 8.0:
            pixels = np.clip((pixels - low) * (255.0 / (high - low)), 0.0, 255.0)
        pixels = np.rint(np.power(pixels / 255.0, 0.72) * 255.0).astype(np.uint8)
        crop = ImageAPI.fromarray(pixels, "RGB").filter(
            ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=2)
        )

    long_edge = min(960, max(512, int(round(max(crop_w, crop_h) * 2.2))))
    if crop_w >= crop_h:
        output_size = (long_edge, max(1, int(round(crop_h * long_edge / crop_w))))
    else:
        output_size = (max(1, int(round(crop_w * long_edge / crop_h))), long_edge)
    zoomed = crop.resize(output_size, ImageAPI.Resampling.LANCZOS)
    if annotate:
        draw = ImageDraw.Draw(zoomed)
        tag = f"ZOOM {scale:.1f}x @ [{x:.2f},{y:.2f}]" + (f" {label[:24]}" if label else "")
        bounds = draw.textbbox((0, 0), tag)
        tag_width = min(zoomed.width, bounds[2] - bounds[0] + 8)
        draw.rectangle((0, 0, tag_width - 1, min(17, zoomed.height - 1)), fill=(18, 22, 28))
        draw.text((4, 1), tag, fill=(238, 241, 245))
        cx, cy = zoomed.width // 2, zoomed.height // 2
        draw.line((cx - 1, 0, cx + 2, 0), fill=(235, 239, 242), width=1)
        draw.line((cx - 1, zoomed.height - 1, cx + 2, zoomed.height - 1), fill=(235, 239, 242), width=1)
        draw.line((0, cy - 1, 0, cy + 2), fill=(235, 239, 242), width=1)
        draw.line((zoomed.width - 1, cy - 1, zoomed.width - 1, cy + 2), fill=(235, 239, 242), width=1)
    return zoomed, {
        "at": [round(x, 3), round(y, 3)],
        "scale": round(scale, 2),
        "crop_box_norm": [round(x0 / width, 3), round(y0 / height, 3),
                          round(x1 / width, 3), round(y1 / height, 3)],
        "output_size": list(zoomed.size),
        "raw_luma_mean": round(raw_luma_mean, 2),
        "enhanced": enhanced,
    }


def _marker_arrow(rgb, x: int, y: int):
    import cv2
    import numpy as np

    patch = rgb[y-34:y+35, x-34:x+35]
    minimum = patch.min(axis=2)
    white = (minimum >= 185) & (np.ptp(patch, axis=2) <= 60)
    # A metre label spans both sides below the badge. One digit can look like an arrow.
    text = white[52:65, 16:53]
    columns = np.flatnonzero(text.any(axis=0))
    if (len(columns) >= 8 and columns[0] <= 12 and columns[-1] >= 23
            and np.count_nonzero(text.sum(axis=1) >= 2) >= 4 and text.sum(axis=1).max() < 25):
        return None, True
    # An arrow can merge with a sunlit window at the usual white threshold.
    for mask in (white, white & (minimum >= 220)):
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
            dx, dy = cx - 34, cy - 34
            if (14 <= area <= 65 and 4 <= w <= 15 and 4 <= h <= 15
                    and 18 <= np.hypot(dx, dy) <= 29 and (abs(dx) >= 5 or abs(dy) >= 22)):
                return [round(float(dx)), round(float(dy))], False
    return None, False


def _rimmed_marker(rgb):
    import cv2
    import numpy as np

    yy, xx = np.mgrid[-16:17, -16:17]
    distance = abs(xx) + abs(yy)
    rim = (distance >= 8) & (distance <= 10)
    surround = (distance >= 13) & (distance <= 16)
    matches = []
    for kind, low, high in [('main', (195, 130, 0), (255, 255, 65)),
                            ('world', (35, 55, 145), (165, 185, 255))]:
        mask = cv2.inRange(rgb, low, high)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
            if not (7 <= w <= 17 and 7 <= h <= 17 and abs(w-h) <= 3 and 32 <= area <= 145):
                continue
            x, y = round(cx), round(cy)
            if not (0.16 < x/1536 < 0.84 and 0.11 < y/864 < 0.84):
                continue
            patch = rgb[y-16:y+17, x-16:x+17]
            red, _, blue = map(int, rgb[y, x])
            if kind == 'world' and blue - red < 35:
                continue
            white = (patch.min(axis=2) >= 180) & (np.ptp(patch, axis=2) <= 65)
            if white[rim].mean() >= .65 and (patch[surround].mean(axis=1) < 115).mean() >= .65:
                matches.append((x, y, kind, *_marker_arrow(rgb, x, y), None))
    return matches[0] if len(matches) == 1 else None


def _arrowed_cyan_markers(rgb):
    """Recover arrowed diamonds whose enlarged or compressed blue ring is open."""
    import cv2
    import numpy as np

    core = cv2.inRange(rgb, (115, 200, 235), (209, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(core)
    yy, xx = np.mgrid[-15:16, -15:16]
    radius = abs(xx) + abs(yy)
    # At 1536x864 both HUD sizes have a blue rim outside a darker diamond.
    rings = [((radius == r) | (radius == r+1), (radius == r+3) | (radius == r+4))
             for r in (7, 10)]
    candidates = []
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if not (5 <= w <= 11 and 5 <= h <= 11 and abs(w-h) <= 2 and 17 <= area <= 62):
            continue
        x, y = round(cx), round(cy)
        if not (0.16 < x/1536 < 0.84 and 0.11 < y/864 < 0.84):
            continue
        red, green, blue = rgb[y-15:y+16, x-15:x+16].transpose(2, 0, 1)
        if not any(green[rim].mean() - green[inner].mean() >= 30
                   and blue[rim].mean() - red[rim].mean() >= 40 for inner, rim in rings):
            continue
        arrow, label = _marker_arrow(rgb, x, y)
        if arrow is not None:
            candidates.append((x, y, 'world', arrow, label, None))
    return candidates


def _world_marker(image):
    import numpy as np
    from .teleport_tool import detect_quest_badges

    # Both the ring template and arrow offsets are measured in HUD pixels.
    view = image.convert('RGB').resize((1536, 864))
    rgb = np.asarray(view)
    matches = []
    for badge in detect_quest_badges(view, screen='world'):
        if not 8 <= badge['size_px'] <= 21:
            continue
        x, y = round(badge['x'] * view.width), round(badge['y'] * view.height)
        red, green, blue = rgb[y-4:y+2, x-4:x+2].mean(axis=(0, 1))
        if blue < 200 or green < 155 or blue - red < 35:
            continue
        arrow, label = _marker_arrow(rgb, x, y)
        if badge['score'] >= .55 or arrow or label:
            matches.append((x, y, 'world', arrow, label, badge['score']))
    # The ring detector also finds blue light flecks near the beam. Require
    # a unique diamond with a separate white arrow to resolve such ties.
    recovered = _arrowed_cyan_markers(rgb)
    if len(recovered) > 1 or sum(bool(m[3] or m[4]) for m in matches) > 1:
        return None
    if recovered:
        x, y = recovered[0][:2]
        for match in matches:
            if match[3] or match[4]:
                return match if abs(match[0]-x) <= 5 and abs(match[1]-y) <= 5 else None
        return recovered[0]
    if matches:
        return matches[0] if len(matches) == 1 else None
    return _rimmed_marker(rgb)


def _elevation(rgb, x: int, y: int, scale: float) -> str:
    import numpy as np

    pixels = rgb.astype(np.int16)
    h, w = pixels.shape[:2]
    white = (pixels.min(axis=2) >= 195) & (pixels.max(axis=2) - pixels.min(axis=2) <= 55)
    half_x = max(2, int(round(4 * scale)))
    rows = max(1, int(round(3 * scale)))
    offset_near, offset_far = int(round(8 * scale)), int(round(19 * scale))
    evidence = []
    for sign in (-1, 1):
        ya, yb = sorted((max(0, y + sign * offset_near), max(0, y + sign * offset_far)))
        ya, yb = max(0, ya - rows), min(h, yb + rows + 1)
        xa, xb = max(0, x - half_x), min(w, x + half_x + 1)
        evidence.append(bool(white[ya:yb, xa:xb].sum() >= 3))
    return "above" if evidence[0] else "below" if evidence[1] else "level"


def _minimap_fallback(rgb, scale: float):
    import math
    import numpy as np

    h, w = rgb.shape[:2]
    cx, cy = 0.0881 * w, 0.1134 * h
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    distance = np.hypot(xx - cx, yy - cy)
    radius_scale = w / 1152.0
    in_disk = (distance >= 8 * radius_scale) & (distance <= 46 * radius_scale)
    pixels = rgb.astype(np.int16)
    red, green, blue = (pixels[..., i] for i in range(3))
    core = ((blue >= 145) & (blue - red >= 35) & (35 <= red) & (red <= 165)
            & (55 <= green) & (green <= 185) & in_disk)
    white = ((pixels.min(axis=2) >= 185)
             & (pixels.max(axis=2) - pixels.min(axis=2) <= 50))
    ys, xs = np.where(core)
    candidates = []
    for x, y in zip(xs, ys):
        if not any(np.hypot(x - px, y - py) <= max(2, 2 * scale) for px, py in candidates):
            if white[max(0, y - 3):min(h, y + 4), max(0, x - 3):min(w, x + 4)].sum() >= 2:
                candidates.append((int(x), int(y)))
    if not candidates:
        return None
    x, y = min(candidates, key=lambda point: np.hypot(point[0] - cx, point[1] - cy))
    bearing = math.degrees(math.atan2(x - cx, cy - y)) % 360
    return {"map_bearing_deg": round(bearing, 1),
            "minimap_dist_px": round(float(np.hypot(x - cx, y - cy)), 1)}


def inspect_quest_marker(image: Image) -> dict | None:
    width, height = image.size
    if width < 480 or height < 270 or abs(width / height - 16 / 9) > 0.08:
        return None
    candidate = _world_marker(image)
    if candidate is None:
        return None
    mx, my, kind, arrow, label, score = candidate
    x, y = mx / 1536, my / 864
    elevation = 'unknown'
    if not arrow and not label:
        import numpy as np
        patch = image.crop((round(x * width) - 32, round(y * height) - 64,
                            round(x * width) + 32, round(y * height) + 64))
        elevation = _elevation(np.asarray(patch.convert('RGB')), 32, 64, width / 1152.0)
    return {'visible': True, 'kind': kind, 'at': [round(x, 3), round(y, 3)],
            'template_score': score, 'direction_only': arrow is not None,
            'arrow_dx_dy': arrow, 'distance_label': label,
            'aim_dx_px': None if arrow else round((x - 0.5) * 1152),
            'screen_bearing': 'center' if abs(x - 0.5) <= .12 else 'front_left' if x < .5 else 'front_right',
            'elevation': elevation}


def marker_direction(marker: dict) -> str:
    if marker.get('direction_only'):
        dx, dy = marker['arrow_dx_dy']
        side = ('左' if dx < 0 else '右') if abs(dx) >= 5 else ''
        side += ('上' if dy < 0 else '下') if abs(dy) >= 8 else ''
        return f'任务箭头偏{side}'
    side = {'front_left': '偏左', 'center': '居中', 'front_right': '偏右'}[marker['screen_bearing']]
    return f'任务徽标{side}'


def quest_marker_hint(marker: dict | None, *, camera_only: bool = False) -> str:
    if not marker or not marker.get('visible'):
        return '本帧未定位到唯一任务徽标，忽略旧方向，按本批目标判断。'
    direction = marker_direction(marker)
    if marker.get('direction_only'):
        action = '按本批目标原地转镜，不移动。' if camera_only else '优先沿通向该方向的实地绕行，看不清路时原地转镜，勿直冲。'
        return f'{direction}，仅指屏外。{action}'
    distance = marker.get('distance_m')
    label = f'，约{distance}米' if distance is not None else ''
    action = '只按本批目标转镜，不移动。' if camera_only else '符合本批目标时优先沿连续实地向徽标靠近，遇障绕行。'
    return f'{direction}{label}。{action}'


def inspect_spatial(image: Image, *, hud=None, include_compass=True) -> dict:
    """Inspect world-space quest markers and minimap quest context offline."""
    width, height = image.size
    empty = {"quest_marker": None, "minimap_compass": None, "in_quest_area": False}
    if (width < 480 or height < 270 or abs(width / height - 16 / 9) > 0.08):
        return empty
    import numpy as np

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    scale = width / 1152.0
    marker = inspect_quest_marker(image)
    if hud is None:
        hud = inspect_hud(image, fast_mode=True)
    minimap_compass = None
    in_quest_area = False
    if hud["minimap_present"]:
        mini = rgb[:int(height * 0.21), :int(width * 0.17)]
        mini_pixels = mini.astype(np.int16)
        warm = ((mini_pixels[..., 0] >= 150) & (mini_pixels[..., 0] - mini_pixels[..., 2] >= 35)
                & (mini_pixels[..., 1] >= 95))
        in_quest_area = int(warm.sum()) >= max(12, int(mini.size * 0.008))
        if include_compass:
            try:
                from .quest_compass import read_compass
                compass = read_compass(image)
            except Exception:
                compass = None
            if compass:
                minimap_compass = {"camera_heading_deg": round(compass["heading_deg"], 1),
                                   "target_deg": round(compass["target_deg"], 1),
                                   "turn_error_deg": round(compass["error_deg"], 1)}
            else:
                minimap_compass = _minimap_fallback(rgb, scale)
    return {"quest_marker": marker, "minimap_compass": minimap_compass,
            "in_quest_area": bool(in_quest_area)}
