"""Bounded capture and a single observe/decide/act/observe session."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, sleep
from typing import TYPE_CHECKING

from .actions import Controls, action_ids, candidate_actions, run_action
from .movement import MovementController, MoveStatus
from .windows import WindowRef

if TYPE_CHECKING:
    from PIL.Image import Image

_CAPTURE_TIMEOUT = 5
_MAX_FRAME_BYTES = 4 * 1024 * 1024
_FRAME_FRESH_S = 3


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _worker() -> int:
    from .observation import capture_window

    try:
        target = WindowRef.parse(sys.argv[1])
        frame = capture_window(target)
        frame.thumbnail((2560, 1440) if '--native' in sys.argv[2:] else (1152, 720))
        frame.save(sys.stdout.buffer, format="PNG")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        sys.stderr.write(str(exc))
        return 1


def read_frame(target: WindowRef, *, native: bool = False) -> Image:
    """Isolate PrintWindow; native mode retains HUD text up to 2560 × 1440."""
    try:
        from PIL import Image as PILImage
    except ImportError as exc:
        raise RuntimeError("Install observation dependencies with requirements-windows.txt.") from exc
    if sys.platform != "win32":
        raise RuntimeError("Window observation requires Windows.")
    command = ([sys.executable, '--uga-capture-worker', str(target)] if getattr(sys, 'frozen', False)
               else [sys.executable, '-B', '-m', 'uga.session', str(target)])
    if native:
        command.append('--native')
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL, capture_output=True, timeout=_CAPTURE_TIMEOUT,
            env={name: value for name, value in os.environ.items() if name.upper() != "UGA_REMOTE_API_KEY"},
            creationflags=subprocess.CREATE_NO_WINDOW, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Target window capture timed out.") from exc
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[:1000]
        raise RuntimeError(f"Target window capture failed: {detail or result.returncode}")
    if not result.stdout or len(result.stdout) > (_MAX_FRAME_BYTES * 4 if native else _MAX_FRAME_BYTES):
        raise RuntimeError("Missing or oversized capture payload.")
    with PILImage.open(io.BytesIO(result.stdout), formats=["PNG"]) as image:
        max_width, max_height = (2560, 1440) if native else (1152, 720)
        if not 0 < image.width <= max_width or not 0 < image.height <= max_height:
            raise RuntimeError("Invalid capture dimensions.")
        return image.convert("RGB")


def _save_frame(frame: Image, path: Path) -> dict:
    from .observation import describe_frame

    metrics = describe_frame(frame)
    frame.save(path, format="PNG")
    return {"image": str(path), "captured_at": _utc(), **metrics}


def _compare(before: Image, after: Image) -> dict:
    """Low-resolution visual difference plus conservative minimap motion cues."""
    defaults = {"minimap_shift_px": [0.0, 0.0], "player_translated": False, "camera_whip": False}
    if before.size != after.size:
        return {"visual_delta": "size_changed", "effect": "unknown", **defaults}
    first = before.convert("L").resize((96, 54))
    second = after.convert("L").resize((96, 54))
    delta = [abs(x - y) for x, y in zip(first.tobytes(), second.tobytes(), strict=True)]
    average = sum(delta) / len(delta)
    changed_ratio = sum(d >= 12 for d in delta) / len(delta)
    result = {"visual_delta": "changed" if average >= 4 or changed_ratio >= 0.1 else "similar",
              "mean_luma_delta": round(average, 2), "changed_fraction": round(changed_ratio, 3),
              "effect": "unknown", **defaults}

    width, height = before.size
    if (width >= 480 and height > 0 and abs(width / height - 16 / 9) <= 0.08):
        from .observation import inspect_hud

        if inspect_hud(before)["minimap_present"] and inspect_hud(after)["minimap_present"]:
            import numpy as np
            from PIL import Image as PILImage

            yy, xx = np.ogrid[:96, :96]
            distance = np.hypot(xx - 48, yy - 48)
            ring = (distance >= 13) & (distance <= 39)

            def minimap_features(image):
                rgb = np.asarray(image.convert("RGB"))
                center_x, center_y = 0.0881 * width, 0.1134 * height
                radius = 0.046 * width
                x0, x1 = int(np.floor(center_x - radius)), int(np.ceil(center_x + radius))
                y0, y1 = int(np.floor(center_y - radius)), int(np.ceil(center_y + radius))
                crop = rgb[max(0, y0):min(height, y1), max(0, x0):min(width, x1)].astype(np.float32)
                gray = 0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]
                patch = np.asarray(PILImage.fromarray(gray).resize(
                    (96, 96), PILImage.Resampling.BILINEAR), dtype=np.float32)
                spread = float(patch[ring].std())
                patch = patch - patch[ring].mean()
                gy, gx = np.gradient(patch)
                return np.hypot(gx, gy), spread

            first_feature, first_std = minimap_features(before)
            second_feature, second_std = minimap_features(after)
            if (min(first_std, second_std) >= 4.0
                    and min(float(first_feature[ring].std()), float(second_feature[ring].std())) >= 1.0):
                best_ncc, best_dx, best_dy = -1.0, 0, 0
                for dy in range(-14, 15):
                    for dx in range(-14, 15):
                        ax0, ax1 = max(0, -dx), min(96, 96 - dx)
                        ay0, ay1 = max(0, -dy), min(96, 96 - dy)
                        bx0, bx1 = ax0 + dx, ax1 + dx
                        by0, by1 = ay0 + dy, ay1 + dy
                        valid = ring[ay0:ay1, ax0:ax1] & ring[by0:by1, bx0:bx1]
                        left = first_feature[ay0:ay1, ax0:ax1][valid]
                        right = second_feature[by0:by1, bx0:bx1][valid]
                        left = left - left.mean()
                        right = right - right.mean()
                        denominator = float(np.sqrt(np.dot(left, left) * np.dot(right, right)))
                        if denominator <= 1e-8:
                            continue
                        ncc = float(np.dot(left, right) / denominator)
                        if ncc > best_ncc:
                            best_ncc, best_dx, best_dy = ncc, dx, dy
                if best_ncc >= 0.35 and float(np.hypot(best_dx, best_dy)) >= 1.8:
                    result["minimap_shift_px"] = [round(float(best_dx), 2), round(float(best_dy), 2)]
                    result["player_translated"] = True

    result["camera_whip"] = bool(changed_ratio >= 0.28 and not result["player_translated"])
    return result


def new_run(directory: Path, prefix: str) -> Path:
    root = directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{prefix}-", dir=root))


def observe(target: WindowRef, run: Path) -> dict:
    return {"target": str(target), "frame": _save_frame(read_frame(target), run / "observation.png")}


def step(target: WindowRef, run: Path, controls: Controls, *, action_id: str | None = None,
         planner: Callable[[bytes, list[dict[str, str]]], dict] | None = None,
         include_attack: bool = False, executor: MovementController | None = None,
         capture: Callable[[WindowRef], Image] = read_frame) -> dict:
    """Run at most one explicit action. A local model can propose but cannot send input."""
    if action_id is not None and action_id not in action_ids():
        raise ValueError("unknown action id")
    if planner is not None and (executor is not None or action_id is not None):
        raise ValueError("model proposals cannot execute or override explicit actions")
    if executor is not None and action_id is None:
        raise ValueError("live input requires an explicit action")
    candidates = candidate_actions(include_attack=include_attack or action_id == "attack")
    report = {"target": str(target), "run": str(run), "mode": "live" if executor else "preview",
              "started_at": _utc(), "accepts": [item["id"] for item in candidates],
              "execution": None, "verification": {"effect": "unknown", "visual_delta": "not_observed"}}
    try:
        before = capture(target)
        observed_at = monotonic()
        report["before"] = _save_frame(before, run / "before.png")
        quality = report["before"]["quality"]
        report["environment"] = {"frame_quality": quality, "scene": "unknown",
                                 "source": "frame_quality_only"}
        if planner is not None:
            if quality != "usable":
                report["decision"] = {"source": "failsafe", "action_id": "wait", "reason": "unusable_frame"}
                return report
            result = planner((run / "before.png").read_bytes(), candidates)
            if not isinstance(result, dict) or result.get("action_id") not in report["accepts"]:
                raise RuntimeError("Planner returned an action not available for this step.")
            report["decision"] = {**result, "source": "local_model"}
            report["environment"] = {"frame_quality": quality, "scene": result.get("scene") or "unknown",
                                     "source": "unverified_model_description"}
        elif action_id is not None:
            report["decision"] = {"source": "explicit", "action_id": action_id}
        else:
            report["decision"] = {"source": "failsafe", "action_id": "wait", "reason": "no_planner_or_action"}
        selected = report["decision"]["action_id"]
        if executor is not None and selected != "wait":
            if quality != "usable" or monotonic() - observed_at > _FRAME_FRESH_S:
                report["blocked"] = "unusable_frame" if quality != "usable" else "stale_frame"
                return report
        report["execution"] = asdict(run_action(selected, controls, executor))
        if report["execution"]["status"] != MoveStatus.SENT:
            return report
        # Release has already completed. Any failure here must not replay input.
        sleep(0.18)
        try:
            after = capture(target)
            report["after"] = _save_frame(after, run / "after.png")
            if report["after"]["quality"] == "usable":
                report["verification"] = _compare(before, after)
            else:
                report["verification"]["error"] = "unusable_after_frame"
        except (OSError, RuntimeError, ValueError) as exc:
            report["verification"]["error"] = str(exc)
        return report
    except (OSError, RuntimeError, ValueError) as exc:
        report["error"] = str(exc)
        return report
    except KeyboardInterrupt:
        report["error"] = "interrupted"
        raise
    finally:
        (run / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(_worker())
