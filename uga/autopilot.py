"""Autonomous closed loop: capture -> local GameScaling chunk -> native input.

This is the "official demo" style path: the local model reads the screen and its
own short action history, then its six-slot chunk is dispatched verbatim by
``uga.native``. There is no candidate list and no intent projection, so any
control in the training vocabulary can reach the game.

Preview is the default; ``--execute`` is required to send input. The loop is
single-owner, foreground-only and always bounded by a deadline and F8.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, deque
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

from .gs_client import GameScalingClient, build_system_prompt
from .native import SLOT_MS, NativeInput, build_plan
from .observation import capture_window, describe_frame
from .session import _compare, new_run
from .windows import WindowRef, WindowsDesktop

MAX_SECONDS = 1800
_IDS = ("W", "A", "S", "D", "Space", "Shift", "LB", "RB", "E", "Q", "F", "R", "T", "V", "X", "C",
        "one", "two", "three", "four", "five", "Esc", "M", "Left", "Right", "Up", "Down")
_BINDINGS = (
    ("W", "move forward"), ("S", "move backward"), ("A", "move left"), ("D", "move right"),
    ("Space", "jump"), ("Shift", "sprint while held"), ("F", "interact, talk, pick up"),
    ("E", "elemental skill"), ("Q", "elemental burst"), ("LB", "normal attack"),
    ("one", "switch to party member 1"), ("two", "switch to party member 2"),
    ("three", "switch to party member 3"), ("four", "switch to party member 4"),
)
DEFAULT_TASK = (
    "Explore the open world on foot. Choose an open route from the image, walk or sprint around "
    "obstacles, and vary direction when blocked. Keep travelling toward unexplored ground instead of "
    "standing still; rotate the camera to look ahead. When a person or an object is right in front of "
    "you, press F to interact or pick it up. Use E, Q or LB only when something hostile is close. "
    "Do not open shop, payment or account settings pages."
)


def _chunk(body: str):
    from .gs_protocol import parse_action

    return parse_action(f"<|action_start|>{body}<|action_end|>")


# Whole legal chunks the constrained decoder may emit. Two sets, chosen by the
# caller: open ground offers forward travel, a stall offers only ways around.
_GUIDED_OPEN = (
    ("sprint-forward", "0 0 0 ; Shift W ; Shift W ; Shift W ; Shift W ; Shift W ; Shift W"),
    ("forward", "0 0 0 ; W ; W ; W ; W ; W ; W"),
    ("forward-left", "0 0 0 ; W A ; W A ; W A ; W A ; W A ; W A"),
    ("forward-right", "0 0 0 ; W D ; W D ; W D ; W D ; W D ; W D"),
    ("jump", "0 0 0 ; Space ; ; ; ; ; "),
    ("look-left", "140 0 0 ; ; ; ; ; ; "),
    ("look-right", "-140 0 0 ; ; ; ; ; ; "),
    ("wait", "0 0 0 ; ; ; ; ; ; "),
)
_GUIDED_STALL = (
    ("look-left", "150 0 0 ; ; ; ; ; ; "),
    ("look-right", "-150 0 0 ; ; ; ; ; ; "),
    ("look-left", "260 0 0 ; ; ; ; ; ; "),
    ("look-right", "-260 0 0 ; ; ; ; ; ; "),
    ("left", "0 0 0 ; A ; A ; A ; A ; A ; A"),
    ("right", "0 0 0 ; D ; D ; D ; D ; D ; D"),
    ("back", "0 0 0 ; S ; S ; S ; S ; S ; S"),
    ("jump", "0 0 0 ; Space ; ; ; ; ; "),
    ("wait", "0 0 0 ; ; ; ; ; ; "),
)


def guided_choices(stalled: bool = False) -> tuple:
    """Constrained-decoding alternatives; ``stalled`` drops pure forward travel."""
    source = _GUIDED_STALL if stalled else _GUIDED_OPEN
    return tuple(_chunk(body) for _, body in source)


def load_guide(path: Path) -> str:
    """Read the injectable part of a guide file (explicit markers win over the whole file)."""
    text = Path(path).read_text(encoding="utf-8")
    start, end = "<!-- BEGIN INJECT -->", "<!-- END INJECT -->"
    if start in text and end in text:
        text = text.split(start, 1)[1].split(end, 1)[0]
    text = "\n".join(line.rstrip() for line in text.strip().splitlines() if line.strip())
    if not text:
        raise ValueError("guide file has no injectable text")
    return text


def _guard_factory(driver: NativeInput, refocus: bool, stats: Counter):
    """One check reused for the pre-action and per-slot safety boundaries."""
    def check():
        if driver.stop_requested():
            from .movement import InputRefused, MoveStatus
            raise InputRefused(MoveStatus.CANCELLED)
        if driver.is_target_active():
            return
        if refocus and stats["refocus"] < 5:
            stats["refocus"] += 1
            try:
                WindowsDesktop().activate(driver.target)
            except (OSError, RuntimeError):
                pass
            sleep(0.35)
            if driver.is_target_active():
                return
        from .movement import InputRefused, MoveStatus
        raise InputRefused(MoveStatus.TARGET_INACTIVE)
    return check


def run(target: WindowRef, run_dir: Path, *, execute: bool, seconds: int, task: str = DEFAULT_TASK,
        base_url: str = "http://127.0.0.1:18080/v1", model: str = "GameScaling-2B-S3",
        temperature: float = 0.9, reasoning: bool = False, history: int = 2,
        slot_ms: int = SLOT_MS, look_scale: float = 0.0, refocus: bool = False,
        seed: str = "", vary: int = 0, guided: bool = False, stall_after: int = 3,
        carry: bool = True, max_hold: float = 4.0, guide: str = "") -> dict:
    from .movement import InputRefused, MoveStatus

    desktop = WindowsDesktop()
    rules = task + (("\n\n" + guide) if guide else "")
    client = GameScalingClient(
        build_system_prompt("Genshin Impact", rules=rules, key_bindings=_BINDINGS, mouse_aim=True),
        base_url=base_url, model=model, history_len=0 if guided else history, reasoning=reasoning,
        temperature=temperature, max_tokens=80 if guided else (220 if reasoning else 160), timeout_s=20,
        action_choices=guided_choices() if guided else None,
    )
    driver = NativeInput(target, desktop)
    stats: Counter = Counter()
    check = _guard_factory(driver, refocus, stats)
    last_action, repeats, same, quiet, quiet_luma = "", 0, 0, 0, 0.0
    lumas: deque[float] = deque(maxlen=12)
    variety = (("W", "A"), ("W", "D"), ("W",), ("W", "Space"), ("S",), ("W", "D"), ("W", "A"))
    started = monotonic()
    deadline = started + seconds
    report = {"target": str(target), "run": str(run_dir), "execute": execute, "budget_s": seconds,
              "model": model, "reasoning": reasoning, "slot_ms": slot_ms, "look_scale": look_scale,
              "task": task, "seed": seed, "guided": guided, "stall_after": stall_after,
              "carry": carry, "max_hold_s": max_hold, "guided_switches": 0,
              "guide_chars": len(guide),
              "held_duty_s": 0.0, "released_on_gap": 0, "steps": 0, "inputs": 0, "waits": 0, "parse_errors": 0,
              "nudges": 0, "reprimes": 0, "executed_actions": {}, "blocked_tokens": {}, "stop_reason": None}

    def finish(reason: str) -> dict:
        report["stop_reason"] = reason
        report["elapsed_s"] = round(monotonic() - started, 3)
        (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        return report

    aborted = Event()

    def watch_held_keys() -> None:
        """While keys are carried through inference, stop on focus loss or F8."""
        while not aborted.is_set():
            try:
                if driver.held and (driver.stop_requested() or not driver.is_target_active()):
                    driver.release_all()
                    aborted.set()
                    return
            except (OSError, RuntimeError):
                pass
            aborted.wait(0.03)

    watcher = Thread(target=watch_held_keys, name="uga-held-keys-guard", daemon=True)
    watcher.start()
    held_since = None

    log = (run_dir / "steps.jsonl").open("w", encoding="utf-8", buffering=1)

    def record(row: dict) -> None:
        log.write(json.dumps(row, ensure_ascii=False) + "\n")

    try:
        tokens = tuple(token for token in seed.replace(",", " ").split() if token)
        if tokens and execute:
            # Bootstrap momentum: dispatch one real seed chunk and pass the pair
            # (observed frame, dispatched action) to the model as honest history.
            from .gs_protocol import Chunk, ProtocolError

            try:
                chunk = Chunk(0, 0, 0, tuple(tokens for _ in range(6)))
            except ProtocolError as exc:
                return finish(f"bad_seed: {exc}")
            check()
            frame = capture_window(target)
            view = frame.resize((854, max(1, round(854 * frame.height / frame.width))))
            view.save(run_dir / "frame-0000.png")
            plan = build_plan(chunk, look_scale=look_scale or view.width / 1000)
            driver.recenter()
            receipt = driver.execute(plan, slot_ms=slot_ms, cancel_check=check)
            client.prime(view, chunk)
            record({"step": 0, "event": "seed", "action": chunk.history_text, **receipt})
            print(f"#000 seed {chunk.history_text} held={receipt['held_ms']}ms", flush=True)

        while monotonic() < deadline:
            if aborted.is_set():
                return finish("target_inactive")
            if held_since is not None and monotonic() - held_since > max_hold:
                # A carried key must not outlive a long stall in the loop.
                driver.release_all()
                held_since = None
                report["released_on_gap"] += 1
                record({"step": report["steps"], "event": "carry_timeout"})
            try:
                check()
            except InputRefused as exc:
                return finish("f8" if exc.status == MoveStatus.CANCELLED else "target_inactive")
            index = report["steps"] + 1
            t0 = monotonic()
            try:
                frame = capture_window(target)
            except (OSError, RuntimeError, ValueError) as exc:
                stats["capture_error"] += 1
                if stats["capture_error"] >= 3:
                    return finish("capture_error")
                sleep(0.4)
                continue
            capture_ms = round((monotonic() - t0) * 1000, 1)
            quality = describe_frame(frame)["quality"]
            if quality != "usable":
                stats["bad_frame"] += 1
                if stats["bad_frame"] >= 3:
                    return finish("unusable_frame")
                sleep(0.3)
                continue
            stats["bad_frame"] = 0
            view = frame.resize((854, max(1, round(854 * frame.height / frame.width))))
            if index in (1, 2, 3) or index % 15 == 0:
                view.save(run_dir / f"frame-{index:04}.png")
            row = {"step": index, "at_s": round(monotonic() - started, 3), "capture_ms": capture_ms,
                   "luma": round(quiet_luma, 2)}
            if guided:
                want = 1 if quiet >= stall_after else 0
                if want != stats["last_stall"]:
                    # Narrow or widen the decoder's menu; the model still chooses.
                    client.set_action_choices(guided_choices(stalled=bool(want)))
                    stats["last_stall"] = want
                    report["guided_switches"] += 1
                    record({"step": index, "event": "guided_options",
                            "set": "stall" if want else "open", "quiet": quiet})
            infer_at = monotonic()
            try:
                decision = client.act(view)
            except (OSError, RuntimeError, ValueError) as exc:
                stats["model_error"] += 1
                log.write(json.dumps({"step": index, "error": type(exc).__name__}) + "\n")
                if stats["model_error"] >= 3:
                    return finish("model_error")
                sleep(0.5)
                continue
            stats["model_error"] = 0
            infer_ms = round((monotonic() - infer_at) * 1000, 1)
            row.update({"infer_ms": infer_ms, **decision.trace()})
            if decision.chunk is None:
                report["parse_errors"] += 1
                row["event"] = "parse_error"
                log.write(json.dumps(row) + "\n")
                if report["parse_errors"] >= 6:
                    return finish("parse_error")
                continue
            report["steps"] = index
            scale = look_scale or view.width / 1000
            plan = build_plan(decision.chunk, look_scale=scale, held_before=driver.held)
            row.update(event="proposal", look=list(plan.look), wheel=plan.wheel, keys=list(plan.keys),
                       blocked=list(plan.blocked))
            if not plan.keys and not any(plan.look) and not plan.wheel:
                report["waits"] += 1
            if not execute:
                row["event"] = "preview"
                log.write(json.dumps(row) + "\n")
                print(f"#{index:03d} {infer_ms:.0f}ms {decision.chunk.history_text}", flush=True)
                continue
            if monotonic() >= deadline:
                return finish("deadline")
            try:
                driver.recenter()
                check()
                receipt = driver.execute(plan, slot_ms=slot_ms, cancel_check=check, carry=carry)
                if receipt["carried"]:
                    vk = {"W": 0x57, "A": 0x41, "S": 0x53, "D": 0x44, "Space": 0x20, "Shift": 0x10}
                    token = next((t for t in receipt["carried"] if t in vk), None)
                    receipt["held_verified"] = bool(token and desktop.key_held(vk[token]))
                held_since = monotonic() if carry and receipt["carried"] else None
                if held_since is not None:
                    report["held_duty_s"] = round(report["held_duty_s"] + receipt["held_ms"] / 1000, 2)
            except InputRefused as exc:
                row.update(event="input_refused", status=str(exc.status))
                log.write(json.dumps(row) + "\n")
                if exc.status in (MoveStatus.CANCELLED, MoveStatus.TARGET_INACTIVE):
                    return finish("f8" if exc.status == MoveStatus.CANCELLED else "target_inactive")
                sleep(0.2)
                continue
            client.remember(decision)
            report["inputs"] += 1
            if decision.chunk.history_text == last_action:
                repeats, same = repeats + 1, same + 1
            else:
                repeats, same, last_action = 0, 0, decision.chunk.history_text
            for key in plan.keys:
                report["executed_actions"][key] = report["executed_actions"].get(key, 0) + 1
            for token in plan.blocked:
                report["blocked_tokens"][token] = report["blocked_tokens"].get(token, 0) + 1
            after = None
            try:
                sleep(0.12)
                after = capture_window(target)
                delta = _compare(view, after.resize(view.size) if after.size != view.size else after)
                row["visual"] = delta["visual_delta"]
                row["luma"] = delta["mean_luma_delta"]
                quiet_luma = delta["mean_luma_delta"]
                lumas.append(quiet_luma)
                # Relative stall test: the animated scene can keep the absolute
                # delta high, so compare against this run's own recent motion.
                baseline = sorted(lumas)[len(lumas) // 2]
                quiet = quiet + 1 if quiet_luma < max(2.0, baseline * 0.45) else 0
            except (OSError, RuntimeError, ValueError):
                row["visual"] = "unobserved"
            row.update(event="sent", **{k: v for k, v in receipt.items() if k != "blocked"})
            log.write(json.dumps(row) + "\n")
            print(f"#{index:03d} {infer_ms:.0f}ms act={receipt['held_ms']}ms "
                  f"{decision.chunk.history_text} visual={row['visual']}", flush=True)
            if after is not None and index % 30 == 0:
                after.resize(view.size).save(run_dir / f"after-{index:04}.png")
            if quiet >= 6:
                # A repeated chunk that changes nothing usually means the model is
                # pressed against geometry; rotate once so the next frame differs.
                driver.apply_look(160 if report["nudges"] % 2 == 0 else -160, 0)
                report["nudges"] += 1
                quiet = 0
                record({"step": index, "event": "nudge", "reason": "no_visual_progress"})
                print(f"#{index:03d} nudge look", flush=True)
            if vary and same >= vary:
                # The 2B policy locks onto a single chunk; re-open with a varied
                # dispatched seed so the run covers more ground. Always logged.
                tokens = variety[report["reprimes"] % len(variety)]
                from .gs_protocol import Chunk

                chunk = Chunk(0, 0, 0, tuple(tokens for _ in range(6)))
                plan_v = build_plan(chunk, look_scale=scale)
                try:
                    driver.recenter()
                    check()
                    receipt_v = driver.execute(plan_v, slot_ms=slot_ms, cancel_check=check, carry=carry)
                except InputRefused as exc:
                    return finish("f8" if exc.status == MoveStatus.CANCELLED else "target_inactive")
                client.prime(view, chunk)
                report["reprimes"] += 1
                report["inputs"] += 1
                same = 0
                record({"step": index, "event": "reprime", "action": chunk.history_text, **receipt_v})
                print(f"#{index:03d} reprime {chunk.history_text}", flush=True)
        return finish("deadline")
    except KeyboardInterrupt:
        return finish("interrupted")
    finally:
        aborted.set()
        if watcher.ident is not None:
            watcher.join(timeout=.3)
        driver.release_all()
        log.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=WindowRef.parse, required=True, help="PID:0xHWND from 'uga windows'")
    p.add_argument("--seconds", type=int, default=300, help=f"hard budget, at most {MAX_SECONDS}")
    p.add_argument("--execute", action="store_true", help="send the model's chunk to the game")
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--guide", type=Path, help="markdown/text appended to the rules; BEGIN/END INJECT markers win")
    p.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    p.add_argument("--model", default="GameScaling-2B-S3")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--reasoning", action="store_true", help="allow the model to think before acting")
    p.add_argument("--history", type=int, default=2, help="recent (frame, action) pairs, 0-5")
    p.add_argument("--slot-ms", type=int, default=SLOT_MS)
    p.add_argument("--look-scale", type=float, default=0.0,
                   help="per-mille to pixel factor; 0 = client width / 1000")
    p.add_argument("--refocus", action="store_true", help="re-activate the window if focus drifts")
    p.add_argument("--no-carry", dest="carry", action="store_false",
                   help="release keys at every chunk end instead of holding them through inference")
    p.add_argument("--max-hold", type=float, default=4.0,
                   help="release a carried key if no new chunk arrives within this many seconds")
    p.add_argument("--stall-after", type=int, default=3,
                   help="consecutive low-motion steps before guided mode narrows to ways around")
    p.add_argument("--guided", action="store_true",
                   help="constrained decoding over whole legal chunks instead of free-form text")
    p.add_argument("--vary", type=int, default=0,
                   help="re-seed a varied action after N identical chunks (0 = never)")
    p.add_argument("--seed", default="W",
                   help="space-separated tokens dispatched once as bootstrap history (default W; '' to disable)")
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    a = p.parse_args(argv)
    if not 1 <= a.seconds <= MAX_SECONDS:
        p.error(f"--seconds must be 1-{MAX_SECONDS}")
    if not 0 <= a.history <= 5:
        p.error("--history must be 0-5")
    if not 0 <= a.look_scale <= 4:
        p.error("--look-scale must be in [0, 4]")
    run_dir = new_run(a.output_dir, "autopilot")
    print(json.dumps({"run": str(run_dir), "execute": a.execute, "seconds": a.seconds}), flush=True)
    if a.execute:
        from .__main__ import _countdown

        if not _countdown(NativeInput(a.target, WindowsDesktop()), a.target, 3):
            return 130
    guide = ""
    if a.guide:
        try:
            guide = load_guide(a.guide)
        except (OSError, ValueError) as exc:
            p.error(f"--guide: {exc}")
    report = run(a.target, run_dir, execute=a.execute, seconds=a.seconds, task=a.task, guide=guide,
                 base_url=a.base_url, model=a.model, temperature=a.temperature,
                 reasoning=a.reasoning, history=a.history, slot_ms=a.slot_ms,
                 look_scale=a.look_scale, refocus=a.refocus, seed=a.seed, vary=a.vary,
                 guided=a.guided, stall_after=a.stall_after, carry=a.carry, max_hold=a.max_hold)
    print(json.dumps({k: report[k] for k in
                      ("steps", "inputs", "waits", "nudges", "reprimes", "held_duty_s",
                       "released_on_gap", "stop_reason", "elapsed_s")},
                     ensure_ascii=False), flush=True)
    return 0 if report["stop_reason"] == "deadline" else 1


if __name__ == "__main__":
    raise SystemExit(main())
