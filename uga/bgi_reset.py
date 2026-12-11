"""Press BetterGI's 运行 button, then believe nothing but the script's receipt.

``genshin.tp()`` exists only inside BetterGI's own JavaScript, and the script
group cannot be started from the command line (``--startGroups`` fails with
"Handle does not support synchronous operations"). So the one operator action
that used to be manual -- clicking 运行 -- is done here: the button is *found* by
image match inside BetterGI's window, not assumed at a fixed point, and success
is read from the script's own ``status.json`` receipt rather than from the click.

This is the only place the project clicks a window other than the game, and it is
still foreground-gated: the click goes through the same :class:`NativeInput`
guard, which refuses when BetterGI is not the active window.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .native import NativeInput
from .session import read_frame
from .windows import WindowsDesktop

DEFAULT_SCRIPT = Path(r'F:\BetterGI\User\JsScript\UgaTravel')
TEMPLATE = Path(__file__).resolve().parents[1] / 'data/ui/bgi-run.png'
TITLES = ('更好的原神', 'BetterGI')


class ResetError(RuntimeError):
    """The reset could not be started or did not report back."""


def _cv():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ResetError('button matching needs OpenCV') from exc
    return cv2


def find_bgi(desktop: WindowsDesktop):
    for window in desktop.windows():
        if window.title.strip() in TITLES or 'BetterGI' in window.title:
            return window.ref
    return None


def locate_button(frame, template_path: Path = TEMPLATE) -> tuple[float, float, float]:
    """Best match of the 运行 template, as normalized client coordinates."""
    cv2 = _cv()
    import numpy as np

    template = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
    if template is None:
        raise ResetError(f'missing button template: {template_path}')
    screen = np.asarray(frame.convert('RGB'))[:, :, ::-1]
    result = cv2.matchTemplate(screen, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, point = cv2.minMaxLoc(result)
    height, width = template.shape[:2]
    x = (point[0] + width / 2) / frame.size[0]
    y = (point[1] + height / 2) / frame.size[1]
    return x, y, float(score)


def read_status(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, json.JSONDecodeError):
        return {}


def reset(desktop: WindowsDesktop, *, script: Path = DEFAULT_SCRIPT, timeout_s: float = 90.0,
          min_score: float = 0.80, log=print) -> dict:
    """Click 运行 once and wait for the script's own start/return receipts."""
    ref = find_bgi(desktop)
    if ref is None:
        raise ResetError('BetterGI window not found')
    if not desktop.activate(ref):
        raise ResetError('BetterGI window refused to come to the foreground')
    time.sleep(0.3)
    frame = read_frame(ref, native=True)
    x, y, score = locate_button(frame)
    if score < min_score:
        raise ResetError(f'运行 button not found (best match {score:.2f} at {x:.3f},{y:.3f})')
    before = read_status(script / 'status.json')
    stamp = before.get('ts') or 0
    log(f'reset: clicking 运行 at ({x:.3f}, {y:.3f}), match {score:.2f}')
    driver = NativeInput(ref, desktop)
    try:
        driver.click_at(x, y)
    finally:
        driver.release_all()
    deadline = time.monotonic() + timeout_s
    seen_started = False
    status = {}
    while time.monotonic() < deadline:
        status = read_status(script / 'status.json')
        state = status.get('state')
        if state == 'started' and (status.get('ts') or 0) != stamp:
            seen_started = True
        if state == 'returned' and seen_started:
            return {'ok': True, 'seconds': round(timeout_s - (deadline - time.monotonic()), 1),
                    'started': seen_started, 'status': status, 'match': round(score, 3)}
        if state == 'error':
            return {'ok': False, 'reason': f'script error: {status.get("error")}',
                    'status': status, 'match': round(score, 3)}
        time.sleep(0.25)
    return {'ok': False, 'reason': f'no receipt within {timeout_s:g}s',
            'started': seen_started, 'status': status, 'match': round(score, 3)}
