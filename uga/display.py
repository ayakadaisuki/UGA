"""Report the display geometry a live client is actually rendering at.

Two numbers decide whether click-driven automation lines up: the client's
physical pixel size, and the Windows scale factor. A process that reads logical
coordinates while the game draws physical pixels places every click at
1/scale of the intended position, which looks like "the automation is off by a
few hundred pixels" rather than like a bug.

This module reads both and says whether the geometry is inside the range the
installed BetterGI builds its templates for. It never changes anything.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import sys

from .windows import WindowRef, WindowsDesktop, physical_pixels

# BetterGI ships OCR/template assets authored at 1920x1080 and scales from that
# baseline; 1280x720 is the other officially supported size.
BGI_BASELINE = (1920, 1080)
BGI_SIZES = ((1920, 1080), (1280, 720))
BGI_SUPPORTED = set(BGI_SIZES)
COMMON_169 = {(1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)}


def _win_dpi(hwnd=None) -> tuple[int, int]:
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    system = 96
    try:
        system = int(user32.GetDpiForSystem())
    except AttributeError:
        pass
    window = system
    if hwnd:
        try:
            window = int(user32.GetDpiForWindow(hwnd))
        except AttributeError:
            pass
    return system, window or system


def assess(*, client, logical_client, scale) -> list[str]:
    """Judge a geometry without touching the system, so it can be tested."""
    width, height = client
    aspect = round(width / height, 4) if height else 0
    warnings = []
    if (width, height) not in BGI_SUPPORTED:
        nearest = min((abs(w - width) + abs(h - height), (w, h)) for w, h in BGI_SIZES)
        warnings.append(
            f'client {width}x{height} is not a {nearest[1][0]}x{nearest[1][1]} baseline; '
            f'BetterGI templates authored at that size may mis-match. '
            f'Change it in the in-game settings only.')
    if scale != 1.0:
        warnings.append(
            f'Windows scale is {scale:g}x. Any tool clicking in logical coordinates lands '
            f'{scale:g}x off; this project clicks in physical pixels and is unaffected.')
    if aspect and abs(aspect - 16 / 9) > 0.01:
        warnings.append(f'aspect {aspect:g} is not 16:9; UI anchors will drift.')
    if logical_client and tuple(logical_client) != tuple(client):
        warnings.append(
            f'logical client {logical_client[0]}x{logical_client[1]} differs from physical '
            f'{client[0]}x{client[1]} by {scale:g}x.')
    return warnings


def probe(ref: WindowRef) -> dict:
    """Read the window's geometry in both DPI contexts. Read-only."""
    if sys.platform != 'win32':
        raise RuntimeError('display probing requires Windows')
    desktop = WindowsDesktop()
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    system_dpi, window_dpi = _win_dpi(ref.hwnd)

    logical_client = logical_window = None
    rect, client = wintypes.RECT(), wintypes.RECT()
    if user32.GetWindowRect(ref.hwnd, ctypes.byref(rect)):
        logical_window = (rect.right - rect.left, rect.bottom - rect.top)
    if user32.GetClientRect(ref.hwnd, ctypes.byref(client)):
        logical_client = (client.right, client.bottom)

    with physical_pixels(user32):
        rect, client = wintypes.RECT(), wintypes.RECT()
        user32.GetWindowRect(ref.hwnd, ctypes.byref(rect))
        user32.GetClientRect(ref.hwnd, ctypes.byref(client))
        origin = wintypes.POINT(0, 0)
        user32.ClientToScreen(ref.hwnd, ctypes.byref(origin))
        physical_window = (rect.right - rect.left, rect.bottom - rect.top)
        physical_client = (client.right, client.bottom)
        screen = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))

    scale = round(window_dpi / system_dpi, 3) if system_dpi else 1.0
    width, height = physical_client
    return {
        'target': str(ref),
        'physical_client': list(physical_client),
        'physical_window': list(physical_window),
        'logical_client': list(logical_client) if logical_client else None,
        'logical_window': list(logical_window) if logical_window else None,
        'screen_physical': list(screen),
        'system_dpi': system_dpi,
        'window_dpi': window_dpi,
        'scale': scale,
        'aspect': round(width / height, 4) if height else 0,
        'known_16_9': (width, height) in COMMON_169,
        'bgi_baseline': list(BGI_BASELINE),
        'warnings': assess(client=physical_client, logical_client=logical_client, scale=scale),
        'is_active': desktop.is_active(ref),
    }


def add_arguments(p) -> None:
    p.add_argument('--target', type=WindowRef.parse, required=True,
                   help='PID:0xHWND from the windows command')


def command(a, parser) -> int:
    try:
        report = probe(a.target)
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0
