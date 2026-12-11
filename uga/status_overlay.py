"""Compact BGI-style transparent click-through HUD overlay for live UGA runs.

Displays:
- Overall goal (总目标)
- Current stage goal (阶段目标)
- Model thought & latest action (模型思考 / 动作)
- Live inference latency / Hz / step counter

Runs Tkinter on the main thread of a lightweight child process (reading JSON
lines from stdin) to guarantee zero ``Tcl_AsyncDelete`` cross-thread crashes.
Uses Win32 ``WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW``
so it never steals game focus or blocks mouse input, and sets
``SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`` so captures sent to
Qwen4 remain completely unobstructed.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import json
import queue
import subprocess
import sys
import threading
import time
from typing import Any

from .windows import WindowRef

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WDA_EXCLUDEFROMCAPTURE = 0x00000011


@dataclass
class OverlayState:
    overall_goal: str = ""
    stage_goal: str = ""
    thought: str = "等待模型首次决策..."
    action_text: str = "-"
    metrics_text: str = "就绪"


def _apply_win32_overlay_styles(hwnd: int, *, exclude_from_capture: bool = True) -> None:
    try:
        user32 = ctypes.windll.user32
        ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        new_style = (
            ex_style
            | WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_TOPMOST
            | WS_EX_NOACTIVATE
            | WS_EX_TOOLWINDOW
        )
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
        if exclude_from_capture:
            user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
    except Exception:
        pass


def _target_window_rect(target_hwnd: int | None) -> tuple[int, int, int, int]:
    """Return (left, top, width, height) of the game window or primary monitor."""
    if target_hwnd:
        try:
            rect = wintypes.RECT()
            if ctypes.windll.user32.GetWindowRect(target_hwnd, ctypes.byref(rect)):
                w = max(320, rect.right - rect.left)
                h = max(240, rect.bottom - rect.top)
                return rect.left, rect.top, w, h
        except Exception:
            pass
    try:
        user32 = ctypes.windll.user32
        return 0, 0, int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 0, 0, 1920, 1080


class StatusOverlay:
    """Subprocess-backed compact floating overlay (~380x215 px, BGI-sized)."""

    def __init__(
        self,
        target: WindowRef | None = None,
        *,
        overall_goal: str = "",
        stage_goal: str = "",
        width: int = 380,
        height: int = 215,
        alpha: float = 0.84,
        exclude_from_capture: bool = True,
    ) -> None:
        self.target = target
        self.width = width
        self.height = height
        self.alpha = alpha
        self.exclude_from_capture = exclude_from_capture
        self._state = OverlayState(overall_goal=overall_goal, stage_goal=stage_goal)
        self._proc: subprocess.Popen[str] | None = None
        self._closed = False

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._closed = False
        cmd = [
            sys.executable,
            "-m",
            "uga.status_overlay",
            "--width",
            str(self.width),
            "--height",
            str(self.height),
            "--alpha",
            str(self.alpha),
            "--overall-goal",
            self._state.overall_goal,
            "--stage-goal",
            self._state.stage_goal,
        ]
        if self.target is not None:
            cmd.extend(["--target-hwnd", str(int(self.target.hwnd))])
        if not self.exclude_from_capture:
            cmd.append("--include-in-capture")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            # Wait briefly for the overlay window to finish creating & applying WS_EX_NOACTIVATE
            # BEFORE the caller focuses the game window.
            if self._proc.stdout is not None:
                ready = threading.Event()
                def _wait_ready() -> None:
                    try:
                        self._proc.stdout.readline()  # type: ignore[union-attr]
                    except Exception:
                        pass
                    finally:
                        ready.set()
                threading.Thread(target=_wait_ready, daemon=True).start()
                ready.wait(timeout=2.5)
        except Exception:
            self._proc = None

    def update(
        self,
        *,
        overall_goal: str | None = None,
        stage_goal: str | None = None,
        thought: str | None = None,
        action_text: str | None = None,
        metrics_text: str | None = None,
    ) -> None:
        if self._closed or self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
            return
        msg = {
            "overall_goal": overall_goal,
            "stage_goal": stage_goal,
            "thought": thought,
            "action_text": action_text,
            "metrics_text": metrics_text,
        }
        try:
            self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def __enter__(self) -> "StatusOverlay":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _run_overlay_process(
    *,
    target_hwnd: int | None,
    overall_goal: str,
    stage_goal: str,
    width: int,
    height: int,
    alpha: float,
    exclude_from_capture: bool,
) -> int:
    import tkinter as tk

    def _compute_geometry() -> str:
        left, top, _win_w, win_h = _target_window_rect(target_hwnd)
        x = left + 16
        y = max(top + 40, top + win_h - height - 62)
        return f"{width}x{height}+{x}+{y}"

    inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _stdin_reader() -> None:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict) and obj.get("cmd") == "close":
                    break
                if isinstance(obj, dict):
                    inbox.put(obj)
        except Exception:
            pass
        finally:
            inbox.put(None)

    reader = threading.Thread(target=_stdin_reader, name="uga-overlay-stdin", daemon=True)
    reader.start()

    root = tk.Tk()
    root.withdraw()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", alpha)
    root.configure(bg="#11161f")
    root.geometry(_compute_geometry())

    frame = tk.Frame(root, bg="#141b26", highlightbackground="#3b82f6", highlightthickness=1, padx=10, pady=8)
    frame.pack(fill="both", expand=True)

    header = tk.Frame(frame, bg="#141b26")
    header.pack(fill="x", pady=(0, 5))
    tk.Label(
        header,
        text="UGA · Qwen4 自主执行",
        font=("Microsoft YaHei UI", 9, "bold"),
        fg="#60a5fa",
        bg="#141b26",
        anchor="w",
    ).pack(side="left")
    metrics_var = tk.StringVar(value="就绪")
    tk.Label(
        header,
        textvariable=metrics_var,
        font=("Consolas", 8),
        fg="#93c5fd",
        bg="#1e293b",
        padx=5,
        pady=1,
    ).pack(side="right")

    wrap = width - 28

    def _row(title: str, color: str, init_val: str, lines: int = 2) -> tk.StringVar:
        tk.Label(
            frame,
            text=title,
            font=("Microsoft YaHei UI", 8, "bold"),
            fg=color,
            bg="#141b26",
            anchor="w",
        ).pack(fill="x")
        var = tk.StringVar(value=init_val)
        tk.Label(
            frame,
            textvariable=var,
            font=("Microsoft YaHei UI", 8),
            fg="#e5e7eb",
            bg="#141b26",
            justify="left",
            anchor="nw",
            wraplength=wrap,
            height=lines,
        ).pack(fill="x", pady=(0, 4))
        return var

    overall_var = _row("总目标", "#fbbf24", overall_goal or "-", lines=1)
    stage_var = _row("阶段目标", "#34d399", stage_goal or "-", lines=2)
    thought_var = _row("模型思考", "#c084fc", "等待模型首次决策...", lines=2)

    action_var = tk.StringVar(value="动作: -")
    tk.Label(
        frame,
        textvariable=action_var,
        font=("Consolas", 8),
        fg="#cbd5e1",
        bg="#0f172a",
        anchor="w",
        padx=6,
        pady=3,
    ).pack(fill="x", side="bottom")

    root.update_idletasks()
    try:
        hwnd = int(root.winfo_id())
        parent_hwnd = ctypes.windll.user32.GetParent(hwnd)
        target_style_hwnd = parent_hwnd if parent_hwnd else hwnd
        _apply_win32_overlay_styles(target_style_hwnd, exclude_from_capture=exclude_from_capture)
        # SW_SHOWNOACTIVATE = 4: show topmost click-through overlay without ever stealing focus
        ctypes.windll.user32.ShowWindow(target_style_hwnd, 4)
    except Exception:
        root.deiconify()
    try:
        sys.stdout.write("READY\n")
        sys.stdout.flush()
    except Exception:
        pass

    last_geo = time.monotonic()

    def poll() -> None:
        nonlocal last_geo
        stop = False
        while True:
            try:
                msg = inbox.get_nowait()
            except queue.Empty:
                break
            if msg is None:
                stop = True
                break
            if msg.get("overall_goal") is not None:
                overall_var.set(str(msg["overall_goal"])[:48])
            if msg.get("stage_goal") is not None:
                stage_var.set(str(msg["stage_goal"])[:90])
            if msg.get("thought") is not None:
                thought_var.set(str(msg["thought"])[:110])
            if msg.get("action_text") is not None:
                action_var.set(f"动作: {str(msg['action_text'])[:52]}")
            if msg.get("metrics_text") is not None:
                metrics_var.set(str(msg["metrics_text"])[:32])
        if stop:
            try:
                root.destroy()
            except Exception:
                pass
            return
        now = time.monotonic()
        if now - last_geo >= 1.5:
            last_geo = now
            try:
                root.geometry(_compute_geometry())
            except Exception:
                pass
        root.after(60, poll)

    root.after(60, poll)
    try:
        root.mainloop()
    except Exception:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="UGA BGI-style status overlay process")
    p.add_argument("--target-hwnd", type=int, default=0)
    p.add_argument("--overall-goal", default="")
    p.add_argument("--stage-goal", default="")
    p.add_argument("--width", type=int, default=380)
    p.add_argument("--height", type=int, default=215)
    p.add_argument("--alpha", type=float, default=0.84)
    p.add_argument("--include-in-capture", action="store_true")
    args = p.parse_args(argv)
    return _run_overlay_process(
        target_hwnd=args.target_hwnd or None,
        overall_goal=args.overall_goal,
        stage_goal=args.stage_goal,
        width=args.width,
        height=args.height,
        alpha=args.alpha,
        exclude_from_capture=not args.include_in_capture,
    )


if __name__ == "__main__":
    raise SystemExit(main())
