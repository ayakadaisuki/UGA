"""Bounded foreground-only Windows controls, with no model or transport imports.

The caller must not hold the activity ControllerLease: each public operation
acquires that same lease and checks for live competing controllers itself. Native
modules are loaded only after that preflight. ``capture(..., focus=True)`` is
reserved for an explicit main-agent capture CLI request; API/model dispatch must
use the default. ``direct`` has no focus option and never restores focus.

``out`` is an image filename for capture and a fresh evidence directory for
direct. Input errors, uncertain acceptance, release errors and failed final
observations are terminal for that call. They never replay a primitive.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

from .director_protocol import DirectorControl, DirectorProtocolError, validate_decision

ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_DIR = ROOT / "artifacts" / "director-runtime"
_CAPTURE_DIR = Path(__file__).resolve().parent
_POLICY_DIR = Path(__file__).resolve().parent
CONTROLLER_LEASE_PATH = _RUNTIME_DIR / "input-controller.lock"
BGI_STATE_PATH = _RUNTIME_DIR / "bgi-control-state.json"
CHECK_INTERVAL = .01
FINAL_CAPTURE_DELAY = .7
_GAME_TITLE = "原神"


@dataclass(frozen=True, slots=True)
class GameTarget:
    """The observed process/window identity, never a window discovery query."""

    pid: int
    hwnd: int

    def __post_init__(self) -> None:
        if (type(self.pid) is not int or not 0 < self.pid <= 0xFFFFFFFF or
                type(self.hwnd) is not int or not 0 < self.hwnd < 1 << 64):
            raise ValueError("target requires a positive Windows PID and HWND")


class DirectorNativeError(RuntimeError):
    """Terminal failure; ``receipt`` records whether input may have been sent."""

    def __init__(self, code: str, receipt: dict[str, Any]):
        self.code = code
        self.receipt = dict(receipt)
        self.retry_allowed = False
        super().__init__(
            f"{code}; no retry (input_sent={receipt.get('input_sent', False)}, "
            f"inputs_released={receipt.get('inputs_released', True)})"
        )


class _Failure(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _load_file(name: str, path: Path):
    """Load only the named local helper; do not import a game/model package."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("native helper cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _running_controllers() -> list[dict[str, Any]]:
    """Inspect live competing automation processes, never historical BGI ledgers."""
    import psutil
    running = []
    for process in psutil.process_iter(["pid", "name"]):
        try:
            name = (process.info.get("name") or "").casefold()
            if any(token in name for token in ("bettergi", "better-genshin-impact", "bettergenshinimpact")):
                running.append({"pid": process.info["pid"], "name": process.info["name"]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return running


def _load_safety():
    from .controller_lease import ControllerLease
    return SimpleNamespace(ControllerLease=ControllerLease,
                           running_controllers=_running_controllers)


def _preflight(safety) -> dict[str, Any]:
    """Check current competing controllers inside the caller's OS input lease."""
    running = safety.running_controllers()
    if running:
        raise _Failure("competing_controller_running")
    return {"status": "no_competing_controller", "checked_at": time.time()}


def _load_native(*, with_inputs: bool):
    if sys.platform != "win32":
        raise RuntimeError("native director operations require Windows")
    from . import native_capture as capture_module
    inputs = None
    if with_inputs:
        from . import windows_input as inputs
    return SimpleNamespace(
        gui=capture_module.Win32GuiShim(),
        process=capture_module.Win32ProcessShim(),
        inputs=inputs,
        WindowRef=capture_module.WindowRef,
        capture_native_pil=capture_module.capture_native_pil,
        force_focus_hwnd=capture_module.force_focus_hwnd,
        physical_pixels=capture_module.physical_pixels,
        stop_requested=lambda: capture_module.async_key_held(0x77),
    )


def _target(value: GameTarget) -> GameTarget:
    if type(value) is not GameTarget:
        raise ValueError("target must be a GameTarget")
    # Revalidate even a frozen instance that was altered with object.__setattr__.
    return GameTarget(value.pid, value.hwnd)


def validate_controls(controls: Sequence[DirectorControl | Mapping[str, Any]]) -> tuple[DirectorControl, ...]:
    """Snapshot and admit the complete 1..3 primitive batch via director_protocol."""
    if (isinstance(controls, (str, bytes, bytearray)) or not isinstance(controls, Sequence) or
            not 1 <= len(controls) <= 3):
        raise DirectorProtocolError("direct requires a sequence of one to three controls")
    raw = []
    for control in controls:
        if type(control) is DirectorControl:
            raw.append(control.to_dict())
        elif isinstance(control, Mapping):
            raw.append(dict(control))
        else:
            raise DirectorProtocolError("control must be a DirectorControl or mapping")
    # These admission-only strings are never observation evidence or a model
    # decision receipt. This reuses the public protocol, including exact fields,
    # numeric bounds, boolean rejection and immutable nested key snapshots.
    decision = validate_decision({
        "action": "direct", "assessment": "bounded native request",
        "evidence": "controller admission only", "confidence": 1,
        "reason": "validate all controls before native work", "task": None,
        "controls": raw, "destination": None, "interaction": None,
        "expected": "fresh controller observation", "max_steps": None,
    })
    return decision.controls


def _identity(native, target: GameTarget) -> None:
    if (not native.gui.IsWindow(target.hwnd) or
            native.process.GetWindowThreadProcessId(target.hwnd)[1] != target.pid):
        raise _Failure("target_identity_changed")
    if native.gui.GetWindowText(target.hwnd) not in (_GAME_TITLE, "Genshin Impact"):
        raise _Failure("target_title_changed")


def _guard(native, target: GameTarget) -> None:
    if getattr(native, "stop_requested", lambda: False)():
        raise _Failure("cancelled_f8")
    _identity(native, target)
    if native.gui.IsIconic(target.hwnd) or native.gui.GetForegroundWindow() != target.hwnd:
        raise _Failure("target_not_foreground")


def _image_path(out: Path) -> tuple[Path, str]:
    path = Path(out)
    formats = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
    if path.suffix.lower() not in formats:
        raise ValueError("capture output must be a PNG or JPEG filename")
    return path, formats[path.suffix.lower()]


def _observe(native, target: GameTarget, path: Path, image_format: str = "PNG") -> dict[str, Any]:
    _guard(native, target)
    image = native.capture_native_pil(native.WindowRef(target.pid, target.hwnd))
    try:
        _guard(native, target)
        observed_at = time.time()
        size = list(image.size)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Preserve previous evidence rather than silently replacing it.
        with path.open("xb") as stream:
            image.save(stream, format=image_format)
        contents = path.read_bytes()
        return {"path": str(path), "pid": target.pid, "hwnd": target.hwnd,
                "observed_at": observed_at, "sha256": hashlib.sha256(contents).hexdigest(),
                "size": size, "byte_size": len(contents)}
    finally:
        image.close()


def capture(target: GameTarget, out: Path, *, focus: bool = False) -> dict[str, Any]:
    """Save an observation; only an explicit main-agent request may set focus.

    No key, mouse or release event is sent, including on failure. API/model
    callers must omit ``focus``. The protocol exposes no focus control.
    """
    target = _target(target)
    if type(focus) is not bool:
        raise ValueError("focus must be an explicit boolean")
    path, image_format = _image_path(out)
    receipt = {"source": "main_agent_capture" if focus else "api_director_capture",
               "pid": target.pid, "hwnd": target.hwnd, "path": str(path),
               "input_sent": False, "focus_requested": focus, "retry_allowed": False}
    stage = "safety_load"
    try:
        safety = _load_safety()
        stage = "lease"
        with safety.ControllerLease(CONTROLLER_LEASE_PATH, "api-director-capture"):
            stage = "handoff_preflight"
            receipt["bgi_handoff"] = _preflight(safety)
            stage = "native_load"
            native = _load_native(with_inputs=False)
            stage = "capture"
            _identity(native, target)
            if focus and (native.gui.IsIconic(target.hwnd) or
                          native.gui.GetForegroundWindow() != target.hwnd):
                if native.force_focus_hwnd(target.hwnd) is not True:
                    raise _Failure("focus_not_accepted")
            receipt.update(_observe(native, target, path, image_format))
        return receipt
    except Exception as exc:
        receipt.update(accepted=False, stage=stage)
        code = exc.code if isinstance(exc, _Failure) else f"{stage}_failed"
        raise DirectorNativeError(code, receipt) from exc


def _wait_until(native, target: GameTarget, deadline: float) -> None:
    while True:
        _guard(native, target)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(CHECK_INTERVAL, remaining))


class _InputSession:
    """Release only this call's attempted downs, once per release attempt."""

    def __init__(self, native, target: GameTarget):
        self.native = native
        self.target = target
        self.pending: list[str] = []
        self.release_errors: list[str] = []
        self.input_sent = False

    def press(self, key: str) -> None:
        _guard(self.native, self.target)
        # Reserve cleanup before the OS call: a thrown exception does not prove
        # that Windows failed to receive the keydown.
        self.pending.append(key)
        self.input_sent = True
        if self.native.inputs.set_key(key, True) is not True:
            raise _Failure("keydown_not_accepted")

    def move(self, dx: int, dy: int) -> None:
        _guard(self.native, self.target)
        self.input_sent = True
        if self.native.inputs.move_mouse(dx, dy) is not True:
            raise _Failure("move_not_accepted")

    def release(self, key: str) -> bool:
        if key not in self.pending:
            return True
        # Remove before attempting release, so a failed/uncertain release is
        # recorded as failed and never retried by an outer finally.
        self.pending.remove(key)
        try:
            if self.native.inputs.set_key(key, False) is not True:
                self.release_errors.append(f"{key}:not_accepted")
                return False
        except BaseException as exc:
            self.release_errors.append(f"{key}:{type(exc).__name__}")
            return False
        return True

    def release_all(self) -> None:
        for key in tuple(reversed(self.pending)):
            self.release(key)

    @property
    def inputs_released(self) -> bool:
        return not self.pending and not self.release_errors


def _execute(native, target: GameTarget, control: DirectorControl, session: _InputSession) -> None:
    started = time.monotonic()
    try:
        if control.op == "walk":
            for key in control.walk_keys:
                session.press(key)
            _wait_until(native, target, started + control.seconds)
        elif control.op == "jump_forward":
            session.press("w")
            session.press("space")
            _wait_until(native, target, started + control.jump_seconds)
            if not session.release("space"):
                raise _Failure("input_release_failed")
            _wait_until(native, target, started + control.seconds)
        else:  # Protocol validation admits only look here.
            # At least five slices for the minimum look duration. Every actual
            # move has its own fresh identity/foreground guard.
            slices = max(1, round(control.seconds / CHECK_INTERVAL))
            last_dx = last_dy = 0
            for index in range(1, slices + 1):
                dx = round(control.dx * index / slices)
                dy = round(control.dy * index / slices)
                if dx != last_dx or dy != last_dy:
                    session.move(dx - last_dx, dy - last_dy)
                last_dx, last_dy = dx, dy
                _wait_until(native, target, started + control.seconds * index / slices)
    finally:
        session.release_all()
        if session.release_errors:
            raise _Failure("input_release_failed")


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def direct(target: GameTarget, controls: Sequence[DirectorControl | Mapping[str, Any]],
           out: Path) -> dict[str, Any]:
    """Execute one fully admitted batch and save before.png, after.png, receipt.json.

    Timings are bounded requests, not hard real-time guarantees from Windows.
    On failure ``DirectorNativeError.receipt`` preserves input/release status;
    a local failure receipt is attempted once without masking that failure.
    """
    target = _target(target)
    bounded = validate_controls(controls)  # Before imports, lease, capture or ANY input.
    out = Path(out)
    receipt_path = out / "receipt.json"
    receipt: dict[str, Any] = {
        "source": "api_director_direct", "pid": target.pid, "hwnd": target.hwnd,
        "controls": [control.to_dict() for control in bounded],
        "input_sent": False, "inputs_released": True, "accepted": False,
        "completed_controls": 0, "before": None, "after": None,
        "retry_allowed": False, "receipt_path": str(receipt_path),
    }
    evidence_ready = False
    session = None
    stage = "safety_load"
    try:
        safety = _load_safety()
        stage = "lease"
        with safety.ControllerLease(CONTROLLER_LEASE_PATH, "api-director-direct"):
            stage = "handoff_preflight"
            receipt["bgi_handoff"] = _preflight(safety)
            stage = "native_load"
            native = _load_native(with_inputs=True)
            stage = "evidence_prepare"
            out.mkdir(parents=True, exist_ok=True)
            if any((out / name).exists() for name in ("before.png", "after.png", "receipt.json")):
                raise _Failure("evidence_already_exists")
            evidence_ready = True
            session = _InputSession(native, target)
            try:
                stage = "before_capture"
                receipt["before"] = _observe(native, target, out / "before.png")
                stage = "controls"
                with native.physical_pixels():
                    for index, control in enumerate(bounded):
                        receipt["control_index"] = index
                        _execute(native, target, control, session)
                        receipt["completed_controls"] += 1
                stage = "after_wait"
                _wait_until(native, target, time.monotonic() + FINAL_CAPTURE_DELAY)
                stage = "after_capture"
                receipt["after"] = _observe(native, target, out / "after.png")
            finally:
                # This outer finally also covers context-manager/capture errors.
                # All releases happen while this operation still owns the lease.
                session.release_all()
                receipt["input_sent"] = session.input_sent
                receipt["inputs_released"] = session.inputs_released
                if session.release_errors:
                    receipt["release_errors"] = list(session.release_errors)
                    raise _Failure("input_release_failed")
        receipt.update(accepted=True, stage="complete", recorded_at=time.time())
    except BaseException as exc:
        code = exc.code if isinstance(exc, _Failure) else f"{stage}_failed"
        receipt.update(accepted=False, stage=stage, error=code, recorded_at=time.time())
        if evidence_ready:
            try:
                _write_receipt(receipt_path, receipt)
            except Exception as write_error:
                receipt["receipt_write_error"] = type(write_error).__name__
        if not isinstance(exc, Exception):
            # Preserve cancellation/interrupt semantics after the complete cleanup.
            exc.add_note(f"native direct failed; receipt={receipt_path}; no retry")
            raise
        raise DirectorNativeError(code, receipt) from exc
    try:
        _write_receipt(receipt_path, receipt)
    except Exception as exc:
        receipt.update(accepted=False, stage="receipt_write", error="receipt_write_failed")
        raise DirectorNativeError("receipt_write_failed", receipt) from exc
    return receipt


__all__ = ["GameTarget", "DirectorNativeError", "capture", "direct", "validate_controls"]
