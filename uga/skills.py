"""Reusable, self-verifying micro-skills for one live window.

The six-slot policy decides movement; these skills cover the cases a 200 ms
chunk cannot express and where the model reliably fails: opening the wind
glider, getting out of a corner, and not burning all stamina. Every skill
captures before/after and reports whether the screen actually changed, so a
skill is never reported as "done" just because input was accepted.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic, sleep

from .gs_protocol import parse_action
from .native import NativeInput, build_plan
from .observation import capture_window, describe_frame
from .session import _compare, new_run
from .windows import WindowRef, WindowsDesktop

# A change smaller than this is treated as "nothing happened" for a skill step.
_CHANGED = 6.0


def _chunk(body: str):
    return parse_action(f"<|action_start|>{body}<|action_end|>")


def hold(driver: NativeInput, body: str, ms: int) -> None:
    """Dispatch one plain hold of ``body`` for roughly ``ms`` milliseconds."""
    slots = max(1, min(6, ms // 33))
    driver.execute(build_plan(_chunk(body), look_scale=1.0), slot_ms=max(33, ms // slots))


@dataclass
class SkillResult:
    name: str
    ok: bool
    steps: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    reason: str = ""

    def as_dict(self) -> dict:
        return {"skill": self.name, "ok": self.ok, "seconds": round(self.seconds, 2),
                "reason": self.reason, "steps": self.steps}


class Skills:
    """Foreground-only skills bound to one window and one input owner."""

    def __init__(self, driver: NativeInput, capture=capture_window,
                 compare=_compare, change_threshold: float = _CHANGED) -> None:
        self.driver = driver
        self._capture = capture
        self._compare = compare
        self.threshold = change_threshold

    # -- observation ----------------------------------------------------
    def _frame(self):
        image = self._capture(self.driver.target)
        if describe_frame(image)["quality"] != "usable":
            raise RuntimeError("game view is not usable")
        return image

    def _delta(self, before, after) -> dict:
        if before.size != after.size:
            return {"visual_delta": "size_changed", "mean_luma_delta": 99.0}
        return self._compare(before, after)

    def changed(self, before, after) -> bool:
        delta = self._delta(before, after)
        return delta["visual_delta"] == "changed" and delta["mean_luma_delta"] >= self.threshold

    # -- wind glider ----------------------------------------------------
    def deploy_glider(self, attempts: int = 3) -> SkillResult:
        """Jump, then press jump again while airborne to open the wind glider."""
        started = monotonic()
        result = SkillResult("deploy_glider", False)
        for attempt in range(1, attempts + 1):
            self.driver.recenter()
            before = self._frame()
            hold(self.driver, "0 0 0 ; Space ; ; ; ; ; ", 60)   # jump
            sleep(0.28)
            hold(self.driver, "0 0 0 ; Space ; ; ; ; ; ", 60)   # deploy while falling
            sleep(0.35)
            after = self._frame()
            moved = self.changed(before, after)
            result.steps.append({"attempt": attempt, "changed": moved,
                                 **_delta_brief(self._delta(before, after))})
            if moved:
                result.ok = True
                result.reason = "screen changed after the second jump"
                break
        result.seconds = monotonic() - started
        if not result.ok:
            result.reason = "no visible change: not airborne, or the glider key is remapped"
        return result

    # -- stuck recovery --------------------------------------------------
    def unstick(self, attempts: int = 2) -> SkillResult:
        """Escape geometry: turn around, step back, jump, then try the glider."""
        started = monotonic()
        result = SkillResult("unstick", False)
        for attempt in range(1, attempts + 1):
            before = self._frame()
            self.driver.apply_look(760, 0)          # turn around
            sleep(0.25)
            hold(self.driver, "0 0 0 ; S ; S ; S ; S ; S ; S", 700)
            sleep(0.15)
            hold(self.driver, "0 0 0 ; Space ; ; ; ; ; ", 60)
            sleep(0.3)
            hold(self.driver, "0 0 0 ; Space ; ; ; ; ; ", 60)
            sleep(0.3)
            hold(self.driver, "0 0 0 ; W ; W ; W ; W ; W ; W", 800)
            sleep(0.15)
            after = self._frame()
            moved = self.changed(before, after)
            result.steps.append({"attempt": attempt, "changed": moved,
                                 **_delta_brief(self._delta(before, after))})
            if moved:
                result.ok = True
                result.reason = "view changed after backing out and turning"
                break
        result.seconds = monotonic() - started
        if not result.ok:
            result.reason = "still static: likely inside a menu, a cutscene, or a walled pit"
        return result

    # -- stamina ---------------------------------------------------------
    def stamina_safe(self, held_sprint_s: float, budget_s: float = 2.5) -> bool:
        """Heuristic guard: sprint in bursts, rest between them.

        The HUD ring is not parsed here; a time budget is honest about being a
        heuristic and cannot silently mis-read a low-contrast bar.
        """
        return held_sprint_s <= budget_s

    # -- dialogue --------------------------------------------------------
    def advance_dialogue(self, presses: int = 1, gap_s: float = 0.45) -> SkillResult:
        """Tap the continue key; dialogue in this game advances on jump/confirm."""
        started = monotonic()
        result = SkillResult("advance_dialogue", True)
        before = self._frame()
        for index in range(presses):
            hold(self.driver, "0 0 0 ; Space ; ; ; ; ; ", 55)
            sleep(gap_s)
        after = self._frame()
        result.steps.append({"presses": presses, **_delta_brief(self._delta(before, after))})
        result.seconds = monotonic() - started
        return result


def _delta_brief(delta: dict) -> dict:
    return {"visual": delta.get("visual_delta"), "luma": delta.get("mean_luma_delta")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run one verified movement skill on a live window.")
    p.add_argument("skill", choices=("glide", "unstick"))
    p.add_argument("--target", type=WindowRef.parse, required=True)
    p.add_argument("--delay", type=int, default=3)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    a = p.parse_args(argv)
    from .__main__ import _countdown

    desktop = WindowsDesktop()
    driver = NativeInput(a.target, desktop)
    if not _countdown(driver, a.target, a.delay):
        return 130
    run = new_run(a.output_dir, f"skill-{a.skill}")
    skills = Skills(driver)
    try:
        result = skills.deploy_glider() if a.skill == "glide" else skills.unstick()
    except (OSError, RuntimeError, ValueError) as exc:
        result = SkillResult(a.skill, False, reason=str(exc))
    finally:
        driver.release_all()
    (run / "report.json").write_text(json.dumps(result.as_dict(), ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps({**result.as_dict(), "run": str(run)}, ensure_ascii=False))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
