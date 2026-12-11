"""Draw what the lamp trials actually did: distance over time, and key duty cycle.

Reads one run directory written by ``python -m uga lamp``. The upper panel is the
measured distance to the brazier per round; the lower panel is the *physically*
held walk time from the driver's key journal, which is a different number from
the sum of per-block receipts whenever a key was carried across an inference.

A missing fix is a break in the line, never a zero: "unknown where I am" and "did
not move" are different states and the figure must not merge them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = '#152e3d'
SUB = '#4a616d'
RED = '#c0392b'
TEAL = '#007c77'
GRID = '#dfe7ea'
BG = '#f4f7f8'


def _font(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/' + ('msyhbd.ttc' if bold else 'msyh.ttc'), size)


def read_points(folder: Path, number: int) -> list[tuple[float, float | None]]:
    trace = folder / f'trace-{number}.jsonl'
    points: list[tuple[float, float | None]] = []
    if not trace.is_file():
        return points
    for line in trace.read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get('op') == 'servo' and 'remaining_px' in row:
            points.append((row['t_s'], row['remaining_px']))
        elif row.get('op') in ('cycle', 'arrive') and 'lamp_px' in row:
            points.append((row['t_s'], row['lamp_px']))
        elif row.get('op') == 'miss':
            points.append((row['t_s'], None))
    return points


def draw(run_dir: Path, out: Path, *, title='从神像到取暖灯：每次试跑的实测距离与按键占空比') -> Path:
    report = json.loads((run_dir / 'report.json').read_text(encoding='utf-8'))
    trials = [t for t in report['trials'] if t.get('start_ok')]
    stop_px = report.get('stop_px', 9)
    width, height = 1180, 880
    image = Image.new('RGB', (width, height), BG)
    pen = ImageDraw.Draw(image)
    pen.text((34, 24), title, font=_font(30, True), fill=INK)
    pen.text((35, 72), f'{report.get("model")} · {report.get("mode", "model")} 模式 · '
                        f'每次 {report.get("seconds")} s 预算 · 到达阈 {stop_px:g} 参考像素'
                        f'（神像到灯 43 px 的 {stop_px / 43 * 100:.0f}%）',
             font=_font(17), fill=SUB)

    left, top, right, bottom = 96, 150, width - 60, 470
    span = max([t.get('elapsed_s', 1) for t in trials] + [1])
    peak = max([max((p[1] for p in read_points(run_dir, t['trial']) if p[1] is not None),
                    default=1) for t in trials] + [50])
    peak = max(peak, stop_px * 2) * 1.1

    def x_of(t):
        return left + (right - left) * min(1.0, t / span)

    def y_of(d):
        return bottom - (bottom - top) * min(1.0, d / peak)

    for step in range(0, 6):
        value = peak * step / 5
        y = y_of(value)
        pen.line((left, y, right, y), fill=GRID)
        pen.text((left - 12, y - 9), f'{value:.0f}', font=_font(15), fill=SUB, anchor='ra')
    pen.text((left - 78, top - 28), '距取暖灯（参考像素）', font=_font(16), fill=SUB)
    pen.rectangle((left, y_of(stop_px), right, bottom), fill='#e8f4f2')
    pen.line((left, y_of(stop_px), right, y_of(stop_px)), fill=TEAL, width=2)
    pen.text((left + 10, y_of(stop_px) + 6), f'到达阈 {stop_px:g} px', font=_font(15), fill=TEAL)

    colours = [RED, '#2b6cb0', '#b7791f', '#6b46c1', '#2f855a', '#c05621']
    for index, trial in enumerate(trials):
        colour = colours[index % len(colours)]
        previous = None
        for stamp, distance in read_points(run_dir, trial['trial']):
            if distance is None:
                previous = None
                continue
            x, y = x_of(stamp), y_of(distance)
            if previous is not None:
                pen.line((previous[0], previous[1], x, y), fill=colour, width=3)
            pen.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=colour)
            previous = (x, y)
        label = (f"#{trial['trial']} {trial.get('stop')} · 最近 {trial.get('best_lamp_px')} px")
        pen.text((left + 12, top + 8 + index * 23), label, font=_font(16, True), fill=colour)

    pen.line((left, bottom, right, bottom), fill=SUB)
    for step in range(0, 6):
        stamp = span * step / 5
        x = x_of(stamp)
        pen.line((x, bottom, x, bottom + 4), fill=SUB)
        pen.text((x, bottom + 16), f'{stamp:.0f}s', font=_font(14), fill=SUB, anchor='ma')

    # Duty cycle: held walk time over elapsed time, from the key journal.
    pen.text((34, 520), 'W 键实际按下时长 / 整轮时长（来自驱动的按键日志，不是每轮回执里的 held_ms）',
             font=_font(19, True), fill=INK)
    bar_left, bar_top = 96, 566
    bar_width, bar_height = width - 360, 34
    for index, trial in enumerate(trials):
        y = bar_top + index * 54
        elapsed = max(1.0, trial.get('elapsed_s') or 1.0)
        held = (trial.get('walk_ms') or 0) / 1000.0
        pen.rectangle((bar_left, y, bar_left + bar_width, y + bar_height), fill='#e6edf0')
        pen.rectangle((bar_left, y, bar_left + bar_width * min(1.0, held / elapsed), y + bar_height),
                      fill=colours[index % len(colours)])
        pen.text((bar_left - 12, y + 8), f"#{trial['trial']}", font=_font(16, True),
                 fill=INK, anchor='ra')
        pen.text((bar_left + bar_width + 12, y + 8),
                 f'{held:.1f}s / {elapsed:.0f}s = {held / elapsed * 100:.0f}%',
                 font=_font(16), fill=INK)

    verdicts = report.get('summary', {}).get('verdicts', {})
    pen.text((34, bar_top + len(trials) * 54 + 16),
             f'到了 {verdicts.get("arrived", 0)} · 没到 {verdicts.get("not_arrived", 0)} · '
             f'不知道在哪 {verdicts.get("unknown", 0)}　|　'
             f'定位丢失 {sum(t.get("fix_misses", 0) for t in trials)} 轮次',
             font=_font(22, True), fill=INK)
    pen.text((34, bar_top + len(trials) * 54 + 52),
             '断口：该轮定位丢失，记作未知而不是零位移。到达判定只看定位，不看模型自报。',
             font=_font(16), fill=SUB)
    image.save(out)
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    run_dir = Path(argv[0] if argv else 'artifacts')
    out = Path(argv[1]) if len(argv) > 1 else run_dir / 'figure.png'
    print(draw(run_dir, out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
