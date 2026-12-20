"""BGI-style action primitives: coordinates, drags, holds and ordered macros.

Deliberately separate from ``actions.py``. That catalogue stays tiny and never
carries coordinates, arbitrary keys or sequences. This layer exists for the
things a scripted route needs — clicking a map point, dragging the map, holding
a key for a measured distance, chaining taps — and it is always opt-in,
foreground-only, bounded, and releases every key on every exit path.

Nothing here decides *what* to do. It executes a step list; the caller (a route
document, a planner, or an operator) owns the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic, sleep

from .gs_protocol import Chunk, KEY_VOCAB
from .native import LOOK_LIMIT, NativeInput, build_plan
from .movement import InputRefused, MoveStatus
from .windows import WindowRef

OPS = ('wait', 'hold', 'tap', 'click', 'double_click', 'drag', 'scroll', 'look', 'chunk')
MAX_STEPS = 40
MAX_TOTAL_MS = 20_000
_HOLD = (10, 8_000)
_WAIT = (0, 5_000)
_SCROLL = (-5, 5)


class MacroError(ValueError):
    """The step list is not a bounded, unambiguous macro."""


@dataclass(frozen=True, slots=True)
class Step:
    op: str
    keys: tuple[str, ...] = ()
    ms: int = 0
    at: tuple[float, float] | None = None
    to: tuple[float, float] | None = None
    notches: int = 0
    look: tuple[int, int] = (0, 0)
    count: int = 0
    chunk: Chunk | None = None

    @property
    def budget_ms(self) -> int:
        return self.ms if self.op in ('wait', 'hold', 'tap') else 0


def _point(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in value)):
        raise MacroError(f'{label} must be two normalized coordinates in [0, 1]')
    return float(value[0]), float(value[1])


def _keys(value):
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 4:
        raise MacroError('keys must list 1–4 training tokens')
    out = []
    for token in value:
        if type(token) is not str or token not in KEY_VOCAB:
            raise MacroError(f'unknown key token: {token!r}')
        if token not in out:
            out.append(token)
    return tuple(out)


def parse_step(raw) -> Step:
    """Validate one step. Unknown fields are rejected, never ignored."""
    if not isinstance(raw, dict):
        raise MacroError('each step must be an object')
    op = raw.get('op')
    if op not in OPS:
        raise MacroError(f'unknown op: {op!r}')
    allowed = {
        'wait': {'op', 'ms'}, 'hold': {'op', 'keys', 'ms'}, 'tap': {'op', 'keys'},
        'click': {'op', 'at'}, 'double_click': {'op', 'at'},
        'drag': {'op', 'at', 'to', 'steps'}, 'scroll': {'op', 'notches'},
        'look': {'op', 'dx', 'dy'}, 'chunk': {'op', 'action'},
    }[op]
    extra = set(raw) - allowed
    if extra:
        raise MacroError(f'{op}: unexpected field {sorted(extra)[0]}')
    if op == 'wait':
        ms = raw.get('ms', 0)
        if type(ms) is not int or not _WAIT[0] <= ms <= _WAIT[1]:
            raise MacroError('wait ms must be 0–5000')
        return Step('wait', ms=ms)
    if op == 'hold':
        ms = raw.get('ms')
        if type(ms) is not int or not _HOLD[0] <= ms <= _HOLD[1]:
            raise MacroError('hold ms must be 10–8000')
        return Step('hold', keys=_keys(raw.get('keys')), ms=ms)
    if op == 'tap':
        return Step('tap', keys=_keys(raw.get('keys')), ms=60)
    if op in ('click', 'double_click'):
        return Step(op, at=_point(raw.get('at'), 'at'))
    if op == 'drag':
        steps = raw.get('steps', 8)
        if type(steps) is not int or not 2 <= steps <= 40:
            raise MacroError('drag steps must be 2–40')
        return Step('drag', at=_point(raw.get('at'), 'at'), to=_point(raw.get('to'), 'to'),
                    count=steps)
    if op == 'scroll':
        notches = raw.get('notches')
        if type(notches) is not int or not _SCROLL[0] <= notches <= _SCROLL[1] or notches == 0:
            raise MacroError('notches must be a nonzero integer from -5 to 5')
        return Step('scroll', notches=notches)
    if op == 'look':
        dx, dy = raw.get('dx', 0), raw.get('dy', 0)
        if any(type(v) is not int or abs(v) > LOOK_LIMIT for v in (dx, dy)):
            raise MacroError(f'look dx/dy must be integers within ±{LOOK_LIMIT}')
        if not dx and not dy:
            raise MacroError('look needs a nonzero displacement')
        return Step('look', look=(dx, dy))
    action = raw.get('action')
    if type(action) is not str:
        raise MacroError('chunk action must be the model action string')
    from .gs_protocol import ProtocolError, parse_action
    try:
        return Step('chunk', chunk=parse_action(action))
    except ProtocolError as exc:
        raise MacroError(f'chunk: {exc}') from None


def load_script(path) -> list[Step]:
    """Read a JSON macro. One object, or an array of them, never code."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(data, dict):
        if data.get('schema_version') != 1:
            raise MacroError('missing "schema_version": 1')
        data = data.get('steps')
    if not isinstance(data, list) or not 1 <= len(data) <= MAX_STEPS:
        raise MacroError(f'macro must contain 1–{MAX_STEPS} steps')
    steps = [parse_step(raw) for raw in data]
    total = sum(step.budget_ms for step in steps)
    if total > MAX_TOTAL_MS:
        raise MacroError(f'macro budget {total} ms exceeds {MAX_TOTAL_MS} ms')
    return steps


def _click(driver, at) -> None:
    driver.click_at(*at)


def _client_pixels(driver) -> tuple[int, int] | None:
    """Client size, probed through the same public path click_at uses."""
    origin = driver.desktop.place_cursor_at_client(driver.target, 0.0, 0.0)
    corner = driver.desktop.place_cursor_at_client(driver.target, 1.0, 1.0)
    if origin is None or corner is None:
        return None
    width, height = corner[0] - origin[0], corner[1] - origin[1]
    return (width, height) if width > 0 and height > 0 else None


def _drag(driver, step: Step) -> dict:
    """Press, drag by relative motion, release. Relative moves are used because
    games read raw deltas for map panning; absolute warps are not a drag."""
    size = _client_pixels(driver)
    if size is None:
        raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
    if driver.desktop.place_cursor_at_client(driver.target, *step.at) is None:
        raise InputRefused(MoveStatus.POINTER_OUTSIDE_TARGET)
    dx_total = round((step.to[0] - step.at[0]) * size[0])
    dy_total = round((step.to[1] - step.at[1]) * size[1])
    driver.press('LB')
    try:
        for index in range(1, step.count + 1):
            step_dx = round(dx_total * index / step.count) - round(dx_total * (index - 1) / step.count)
            step_dy = round(dy_total * index / step.count) - round(dy_total * (index - 1) / step.count)
            if step_dx or step_dy:
                driver.apply_look(step_dx, step_dy)
            sleep(.012)
    finally:
        driver.release('LB')
    return {'from': list(step.at), 'to': list(step.to), 'pixels': [dx_total, dy_total]}


def _hold(driver, step: Step, cancel_check) -> dict:
    for token in step.keys:
        driver.press(token)
    started = monotonic()
    try:
        deadline = started + step.ms / 1000
        while (left := deadline - monotonic()) > 0:
            if cancel_check is not None:
                cancel_check()
            sleep(min(left, .05))
    finally:
        for token in reversed(step.keys):
            driver.release(token)
    return {'keys': list(step.keys), 'held_ms': round((monotonic() - started) * 1000, 1)}


def run(driver, steps, *, cancel_check=None) -> list[dict]:
    """Execute a validated macro in order. Stops at the first refusal."""
    receipts = []
    for index, step in enumerate(steps, 1):
        if cancel_check is not None:
            cancel_check()
        receipt = {'index': index, 'op': step.op}
        if step.op == 'wait':
            end = monotonic() + step.ms / 1000
            while (left := end - monotonic()) > 0:
                if cancel_check is not None:
                    cancel_check()
                sleep(min(left, .05))
        elif step.op == 'hold':
            receipt.update(_hold(driver, step, cancel_check))
        elif step.op == 'tap':
            receipt.update(_hold(driver, step, cancel_check))
        elif step.op in ('click', 'double_click'):
            _click(driver, step.at)
            if step.op == 'double_click':
                sleep(.06)
                _click(driver, step.at)
        elif step.op == 'drag':
            receipt.update(_drag(driver, step))
        elif step.op == 'scroll':
            driver.apply_wheel(step.notches)
        elif step.op == 'look':
            driver.apply_look(*step.look)
        elif step.op == 'chunk':
            plan = build_plan(step.chunk, native_keys=getattr(driver, 'native_lumine_timing', False) is True)
            receipt['input'] = driver.execute(plan, cancel_check=cancel_check, carry=False)
        receipts.append(receipt)
    return receipts


def describe(steps: list[Step]) -> list[dict]:
    """Preview: what would be sent, without a driver."""
    out = []
    for step in steps:
        row = {'op': step.op}
        if step.keys:
            row['keys'] = list(step.keys)
        if step.ms:
            row['ms'] = step.ms
        if step.at:
            row['at'] = list(step.at)
        if step.to:
            row['to'] = list(step.to)
        if step.notches:
            row['notches'] = step.notches
        if step.count:
            row['steps'] = step.count
        if step.look != (0, 0):
            row['look'] = list(step.look)
        if step.chunk is not None:
            row['action'] = step.chunk.history_text
        out.append(row)
    return out


def add_arguments(p):
    p.add_argument('--target', type=WindowRef.parse, required=True)
    p.add_argument('--file', type=Path, required=True, help='JSON macro (schema_version 1)')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--delay', type=int, choices=range(16), default=3)
    p.add_argument('--output-dir', type=Path, default=Path('artifacts'))


def command(a, parser):
    from .__main__ import _countdown
    from .session import new_run
    from .windows import WindowsDesktop

    try:
        steps = load_script(a.file)
    except (OSError, json.JSONDecodeError, MacroError) as exc:
        parser.error(str(exc))
    out = new_run(a.output_dir, 'macro')
    (out / 'macro.json').write_text(
        json.dumps({'steps': describe(steps)}, ensure_ascii=False, indent=2), encoding='utf-8')
    if not a.execute:
        print(json.dumps({'mode': 'preview', 'report': str(out / 'macro.json'),
                          'steps': describe(steps)}, ensure_ascii=False))
        return 0
    desktop = WindowsDesktop()
    if not any(w.ref == a.target and w.title.strip() in ('原神', 'Genshin Impact')
               for w in desktop.windows()):
        parser.error('select the visible Genshin Impact game client (not launcher)')
    driver = NativeInput(a.target, desktop)
    if not _countdown(driver, a.target, a.delay):
        return 130
    # The countdown only asks the operator to switch; on a high-DPI display the
    # window often stays behind the terminal, and every step would refuse. One
    # explicit foreground request keeps the run repeatable.
    if not desktop.is_active(a.target):
        desktop.activate(a.target)
        sleep(0.35)


    def guard():
        if driver.stop_requested():
            raise InputRefused(MoveStatus.CANCELLED)
        if not driver.is_target_active():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)

    try:
        receipts = run(driver, steps, cancel_check=guard)
    except (InputRefused, RuntimeError, OSError) as exc:
        print(json.dumps({'mode': 'live', 'error': str(exc), 'report': str(out / 'macro.json')},
                         ensure_ascii=False))
        return 1
    finally:
        driver.release_all()
    result = {'mode': 'live', 'report': str(out / 'macro.json'), 'receipts': receipts}
    (out / 'receipts.json').write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                       encoding='utf-8')
    print(json.dumps({'mode': 'live', 'steps': len(receipts), 'report': str(out / 'macro.json')},
                     ensure_ascii=False))
    return 0
