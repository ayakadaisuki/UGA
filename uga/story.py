"""Deterministic story runner: replay a written script against one live window.

A 2B vision policy cannot read Chinese dialogue options, so dialogue is driven
by a script (like the image-recognition macros in BGI) while the model keeps
driving movement between steps. Every step is logged with the visual delta, so
"the click was accepted" is never confused with "the story advanced".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from .native import NativeInput
from .observation import capture_window
from .session import _compare, new_run
from .skills import Skills, hold
from .windows import WindowRef, WindowsDesktop

# Default click points for the dialogue list, as normalized client coordinates.
# They follow the game's usual right-hand option column and MUST be verified
# against one real dialogue before a story run is trusted.
DEFAULT_OPTIONS = ((0.66, 0.46), (0.66, 0.56), (0.66, 0.66), (0.66, 0.76))


class StoryError(RuntimeError):
    pass


def load_script(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list) or not data["steps"]:
        raise StoryError("script must contain a non-empty 'steps' list")
    return data


def load_options(path: Path | None) -> tuple[tuple[float, float], ...]:
    if path is None:
        return DEFAULT_OPTIONS
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("options") if isinstance(data, dict) else data
    points = tuple((float(x), float(y)) for x, y in raw)
    if not 1 <= len(points) <= 4 or any(not (0 <= v <= 1) for p in points for v in p):
        raise StoryError("options must be 1-4 normalized (x, y) points")
    return points


def run_script(target: WindowRef, script: dict, *, options=DEFAULT_OPTIONS, run_dir: Path | None = None,
               dry_run: bool = False, pause_s: float = 0.35) -> dict:
    desktop = WindowsDesktop()
    driver = NativeInput(target, desktop)
    skills = Skills(driver)
    started = monotonic()
    report = {"script": script.get("name", "unnamed"), "target": str(target), "dry_run": dry_run,
              "options": [list(p) for p in options], "steps": [], "stop_reason": "completed"}

    def capture():
        return capture_window(target)

    try:
        if not dry_run:
            if not desktop.activate(target):
                report["stop_reason"] = "target_inactive"
                return report
        for index, step in enumerate(script["steps"], 1):
            if not isinstance(step, dict) or not step:
                raise StoryError(f"step {index}: expected an object")
            before = capture() if not dry_run else None
            row = {"index": index, "at_s": round(monotonic() - started, 2)}
            if "note" in step:
                row["note"] = str(step["note"])[:120]
            if "wait" in step:
                sleep(float(step["wait"]))
                row["kind"] = "wait"
            elif "advance" in step:
                count = int(step["advance"])
                if not 1 <= count <= 20:
                    raise StoryError(f"step {index}: advance must be 1-20")
                row["kind"] = "advance"
                row["presses"] = count
                if not dry_run:
                    skills.advance_dialogue(presses=count)
            elif "option" in step:
                number = int(step["option"])
                if not 1 <= number <= len(options):
                    raise StoryError(f"step {index}: option {number} outside the calibrated list")
                x, y = options[number - 1]
                row.update(kind="option", option=number, at=[round(x, 3), round(y, 3)])
                if not dry_run:
                    driver.click_at(x, y)
                    sleep(pause_s)
            elif "walk" in step:
                spec = step["walk"] if isinstance(step["walk"], dict) else {}
                keys = " ".join(str(k).upper() for k in spec.get("keys", ["W"]))
                ms = int(spec.get("ms", 600))
                if not 100 <= ms <= 3000:
                    raise StoryError(f"step {index}: walk ms must be 100-3000")
                row.update(kind="walk", keys=keys, ms=ms)
                if not dry_run:
                    hold(driver, f"0 0 0 ; {keys} ; {keys} ; {keys} ; {keys} ; {keys} ; {keys}", ms)
            elif "look" in step:
                dx = int(step["look"])
                if abs(dx) > 900:
                    raise StoryError(f"step {index}: look must be within +-900")
                row.update(kind="look", dx=dx)
                if not dry_run:
                    driver.apply_look(dx, 0)
                    sleep(0.2)
            elif "jump" in step:
                row["kind"] = "jump"
                if not dry_run:
                    hold(driver, "0 0 0 ; Space ; ; ; ; ; ", 60)
                    sleep(0.25)
            elif "glide" in step:
                row["kind"] = "glide"
                if not dry_run:
                    row["ok"] = skills.deploy_glider().ok
            elif "note" not in step:
                raise StoryError(f"step {index}: unknown action {sorted(step)}")
            if not dry_run:
                if driver.stop_requested() or not driver.is_target_active():
                    report["steps"].append(row)
                    report["stop_reason"] = "f8" if driver.stop_requested() else "target_inactive"
                    return report
                after = capture()
                delta = _compare(before, after)
                row.update(visual=delta["visual_delta"], luma=delta["mean_luma_delta"])
            report["steps"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            sleep(min(pause_s, 0.25))
        return report
    finally:
        driver.release_all()
        report["elapsed_s"] = round(monotonic() - started, 2)
        if run_dir is not None:
            (run_dir / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Replay a written story script on one live window.")
    p.add_argument("script", type=Path)
    p.add_argument("--target", type=WindowRef.parse, required=True)
    p.add_argument("--options", type=Path, help="calibrated option click points (JSON)")
    p.add_argument("--delay", type=int, default=3)
    p.add_argument("--dry-run", action="store_true", help="validate and print the steps without input")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    a = p.parse_args(argv)
    try:
        script = load_script(a.script)
        options = load_options(a.options)
    except (OSError, ValueError, StoryError) as exc:
        p.error(str(exc))
    run = new_run(a.output_dir, "story")
    print(json.dumps({"run": str(run), "script": script.get("name")}), flush=True)
    if not a.dry_run:
        from .__main__ import _countdown

        if not _countdown(NativeInput(a.target, WindowsDesktop()), a.target, a.delay):
            return 130
    report = run_script(a.target, script, options=options, run_dir=run, dry_run=a.dry_run)
    print(json.dumps({k: report[k] for k in ("script", "stop_reason", "elapsed_s")}, ensure_ascii=False))
    return 0 if report["stop_reason"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
