"""Exclusive OS file lock for live UGA input controllers.

Self-contained replacement for the legacy artifacts/controller_handoff helper.
No desktop imports or input calls: holds an OS file lock via msvcrt on Windows.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time


class ControllerLease:
    """Non-blocking OS file lock ensuring exclusive input ownership."""

    def __init__(self, path: str | Path, owner: str) -> None:
        self.path = Path(path)
        self.owner = owner
        self.stream = None

    def __enter__(self) -> "ControllerLease":
        import msvcrt
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.stream.write(b"\0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.stream.close()
            self.stream = None
            raise RuntimeError("Another activity input controller owns the lease") from None
        return self

    def __exit__(self, *exc) -> None:
        import msvcrt
        if self.stream is not None:
            self.stream.seek(0)
            try:
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                self.stream.close()
                self.stream = None


def requests_combat(action) -> bool:
    """A 0 anywhere in a six-slice batch requests one handoff, never raw input."""
    return any(str(key).lower() in {"0", "numpad0"} for _, keys in action for key in keys)


def validate_stopped_receipt(state: dict) -> tuple[Path, int, list[int]]:
    """Check an observed controller-stop receipt against its log boundary."""
    if state.get("status") != "stopped":
        raise RuntimeError("BGI stop has not been confirmed; model input is blocked")
    path = Path(state["log_path"])
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        identity = [stat.st_dev, stat.st_ino]
        if identity != state.get("log_identity") or stat.st_size < state["log_size"]:
            raise RuntimeError("BGI log identity changed or truncated; re-establish stopped state")
        stream.seek(state["log_size"])
        delta = stream.read().decode("utf-8", errors="replace")
        if "任务启动" in delta or "任务开始" in delta:
            raise RuntimeError("A later BGI task invalidated the stopped receipt")
    return path, stat.st_size, identity


def write_combat_request(
    path: str | Path,
    *,
    action,
    game_pid: int,
    game_hwnd: int,
    observation_count: int,
    milestone: bool = False,
) -> dict:
    record = {
        "event": "model_milestone_review_requested" if milestone else "model_combat_handoff_requested",
        "ts": time.time(),
        "controller_pid": os.getpid(),
        "game_pid": game_pid,
        "game_hwnd": game_hwnd,
        "observations_captured": observation_count,
        "raw_toggle_sent": False,
        "action": action,
        "requires_controller_exit_and_bgi_state_check": not milestone,
        "requires_visual_verification": milestone,
    }
    target = Path(path)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    return record
