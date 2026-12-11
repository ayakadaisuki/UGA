"""Executable, evidence-gated follow-child -> BGI handoff boundary.

This module binds the offline guardian contracts to the existing supervisor.
BGI starts only through an explicit ``execute=True`` handoff. CLI preview may
capture the verified game window but never starts BGI. Development tests use
fakes for every platform dependency. No JSON field becomes a key command.

The required Runner fields are:

* ``follow_exit_report``: exact ``event/source/request_id/controller_pid/game_pid/game_hwnd/last_frame_id/reported_at``;
* ``before_proof`` and ``after_proof``: screenshot path, digest, frame identity,
  timestamp, and both normalized ``enemy_roi`` and ``combat_task_roi`` boxes;
* ``roi_verifier(proof, stage)``: independently verifies enemy + left-side combat task ROIs before BGI, and world HUD after BGI;
* ``recovery_capture()``: captures a *new* proof after the supervisor callback
  returns a terminal, naturally stopped receipt;
* ``recovery_witness`` is folded into ``roi_verifier(proof, 'after_bgi')``;
* ``identity_checker(game_pid, game_hwnd)``: verifies the exact target pair;
* ``reacquire(receipt)``: proves the controller lease is restored.

A fake dependency can implement the same signatures in tests. The CLI uses the built-in
Windows desktop, process identity, reviewed-template NCC, native capture and
controller lease adapter; it never imports arbitrary callables from CLI text.

One-shot parent-process example (documentation only; never run by tests): after
its actual follow child has returned, the main agent reviews the recorded RGB
capture and review-pack ROIs, then builds the request with the existing builder.
All IDs and the observation timestamp below come from the Runner record; never
substitute a current timestamp for an older image or invent PID/HWND/exit facts.
The CLI independently rechecks PID absence and fresh current-frame evidence::

    import hashlib, json, subprocess, sys
    from pathlib import Path
    from uga.director_native import ROOT, _load_file
    from uga.follow_bgi_live import _read_exit_record

    child_record = Path("ACTUAL_CHILD_RUN/child-exit-record.json")
    report, capture = _read_exit_record(child_record)
    image = Path(capture["image_path"])
    image_bytes = image.read_bytes()
    if hashlib.sha256(image_bytes).hexdigest() != capture["image_sha256"]:
        raise RuntimeError("recorded image changed; observe again")
    schema = _load_file("uga._follow_request_example",
        ROOT / "artifacts/lumine2-photo-event-20261205/bgi_main_request.py")
    request = schema.make_main_agent_request(
        request_id=report.request_id, observed_at=capture["observed_at"],
        reason="Main agent reviewed enemy and left-side combat-task evidence",
        game_pid=report.game_pid, game_hwnd=report.game_hwnd,
        stopped_controller_pid=report.controller_pid,
        evidence_path=image, evidence_bytes=image_bytes)
    request_path = child_record.parent / "main-agent-request.json"
    with request_path.open("x", encoding="utf-8") as stream:
        json.dump(request, stream, ensure_ascii=False)
    subprocess.run([sys.executable, "-m", "uga.follow_bgi_live",
        "--request", str(request_path), "--report", str(child_record),
        "--review-pack", "ACTUAL_REVIEWED_PACK.json",
        "--run-root", "ACTUAL_HANDOFF_OUTPUT", "--execute"], check=True)

Only run this after the stated visual review actually happened. The reason is
attribution, not visual proof. Stale captures are refused; the program generates
all new capture timestamps itself. Omit --execute for the same read-only capture
and validation path without starting BGI. A failed/unknown handoff is never
replayed by generating a new request ID.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Mapping

from .follow_guardian import FollowExitReport, read_validated_request
from .follow_late_backend import make_bgi_supervisor_backend


MAX_PROOF_BYTES = 20 * 1024 * 1024
_ALLOWED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_TERMINAL_STATES = frozenset({"stopped", "error", "cancelled", "budget_exceeded"})
_FORBIDDEN_SOURCES = frozenset({"model", "llm", "assistant", "model_output"})


class FollowBGILiveError(RuntimeError, ValueError):
    """Configuration, evidence, or handoff validation failed closed."""


@dataclass(frozen=True, slots=True)
class FrameProof:
    """A local screenshot plus two explicit semantic ROI declarations.

    ROI boxes are normalized ``(x, y, width, height)`` values.  The boxes are
    only locations; ``roi_verifier`` must independently prove that the enemy
    and combat-task UI are present in each supplied image.
    """

    frame_id: str
    image_path: str
    observed_at: float
    image_sha256: str
    enemy_roi: tuple[float, float, float, float]
    combat_task_roi: tuple[float, float, float, float]
    source: str = "runner_visual"

    @staticmethod
    def _roi(value: Any, name: str) -> tuple[float, float, float, float]:
        if isinstance(value, Mapping):
            keys = {"x", "y", "width", "height"}
            if set(value) != keys:
                raise FollowBGILiveError(f"{name} must specify x,y,width,height")
            value = (value["x"], value["y"], value["width"], value["height"])
        if type(value) not in (tuple, list) or len(value) != 4:
            raise FollowBGILiveError(f"{name} must be a normalized ROI")
        if any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in value):
            raise FollowBGILiveError(f"{name} contains invalid coordinates")
        x, y, width, height = map(float, value)
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < width <= 1 - x and 0 < height <= 1 - y):
            raise FollowBGILiveError(f"{name} is outside normalized image bounds")
        return x, y, width, height

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], *, verify_image: bool = True) -> "FrameProof":
        if not isinstance(value, Mapping):
            raise FollowBGILiveError("frame proof must be an object")
        allowed = {"frame_id", "image_path", "observed_at", "image_sha256",
                   "enemy_roi", "combat_task_roi", "source"}
        if set(value) != allowed:
            raise FollowBGILiveError("frame proof has missing or unknown fields")
        frame_id = value.get("frame_id")
        if type(frame_id) is not str or not frame_id.strip() or len(frame_id) > 128:
            raise FollowBGILiveError("frame proof frame_id is invalid")
        image_path = value.get("image_path")
        if type(image_path) is not str or not image_path or "\x00" in image_path:
            raise FollowBGILiveError("frame proof image_path is invalid")
        path = Path(image_path)
        if not path.is_absolute() or path.is_symlink() or path.suffix.lower() not in _ALLOWED_IMAGE_SUFFIXES:
            raise FollowBGILiveError("frame proof image_path must be an absolute regular PNG/JPEG/WebP")
        observed_at = value.get("observed_at")
        if type(observed_at) not in (int, float) or not math.isfinite(float(observed_at)) or observed_at <= 0:
            raise FollowBGILiveError("frame proof observed_at is invalid")
        digest = value.get("image_sha256")
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise FollowBGILiveError("frame proof image_sha256 must be lowercase SHA-256")
        source = value.get("source")
        if type(source) is not str or not source.strip() or len(source) > 128 or source.strip().casefold() in _FORBIDDEN_SOURCES:
            raise FollowBGILiveError("frame proof source is invalid")
        proof = cls(frame_id, str(path), float(observed_at), digest,
                    cls._roi(value["enemy_roi"], "enemy_roi"),
                    cls._roi(value["combat_task_roi"], "combat_task_roi"), source)
        if verify_image:
            proof.verify_image()
        return proof

    def verify_image(self) -> None:
        path = Path(self.image_path)
        if not path.is_file() or path.is_symlink():
            raise FollowBGILiveError("frame proof screenshot is not a regular file")
        try:
            if path.stat().st_size > MAX_PROOF_BYTES:
                raise FollowBGILiveError("frame proof screenshot exceeds size limit")
            data = path.read_bytes()
        except OSError as exc:
            raise FollowBGILiveError("frame proof screenshot cannot be read") from exc
        if hashlib.sha256(data).hexdigest() != self.image_sha256:
            raise FollowBGILiveError("frame proof screenshot digest changed; observe again")
        try:
            from PIL import Image
            from PIL import UnidentifiedImageError
            from io import BytesIO
            with Image.open(BytesIO(data)) as image:
                image.load()
                if not (0 < image.width <= 8192 and 0 < image.height <= 8192 and image.width * image.height <= 16_777_216):
                    raise FollowBGILiveError("frame proof screenshot dimensions are outside limits")
        except FollowBGILiveError:
            raise
        except (ImportError, UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise FollowBGILiveError("frame proof screenshot is not a decodable raster") from exc

    def public(self) -> dict[str, Any]:
        return {"frame_id": self.frame_id, "image_path": self.image_path,
                "observed_at": self.observed_at, "image_sha256": self.image_sha256,
                "enemy_roi": {"x": self.enemy_roi[0], "y": self.enemy_roi[1], "width": self.enemy_roi[2], "height": self.enemy_roi[3]},
                "combat_task_roi": {"x": self.combat_task_roi[0], "y": self.combat_task_roi[1], "width": self.combat_task_roi[2], "height": self.combat_task_roi[3]},
                "source": self.source}


@dataclass(frozen=True, slots=True)
class LiveDependencies:
    """Explicit seams; every callable is mandatory for execution."""

    pid_exists: Callable[[int], bool] | None = None
    identity_checker: Callable[[int, int], bool] | None = None
    roi_verifier: Callable[[FrameProof, str], Mapping[str, Any]] | None = None
    bgi_backend: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None
    recovery_capture: Callable[[], FrameProof | Mapping[str, Any]] | None = None
    reacquire: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None
    request_validator: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None


@dataclass(frozen=True, slots=True)
class LiveHandoffReceipt:
    state: str
    request_id: str | None = None
    controller_pid: int | None = None
    game_pid: int | None = None
    game_hwnd: int | None = None
    input_sent: bool = False
    toggle_count: int = 0
    controller_exited: bool = False
    supervisor_exited: bool = False
    inputs_released: bool = False
    ownership_reacquired: bool = False
    visual_verified: bool = False
    backend_called: bool = False
    ownership_blocked: bool = False
    evidence: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.state == "stopped_recovered" and self.visual_verified and self.ownership_reacquired

    def public(self) -> dict[str, Any]:
        return {"state": self.state, "request_id": self.request_id,
                "controller_pid": self.controller_pid, "game_pid": self.game_pid,
                "game_hwnd": self.game_hwnd, "input_sent": self.input_sent,
                "toggle_count": self.toggle_count, "controller_exited": self.controller_exited,
                "supervisor_exited": self.supervisor_exited, "inputs_released": self.inputs_released,
                "ownership_reacquired": self.ownership_reacquired,
                "visual_verified": self.visual_verified, "backend_called": self.backend_called,
                "ownership_blocked": self.ownership_blocked, "evidence": self.evidence,
                "details": dict(self.details)}

    as_dict = public


def _real_pid_exists(pid: int) -> bool:
    try:
        import psutil
    except ImportError as exc:
        raise FollowBGILiveError("psutil is required for live PID verification") from exc
    return bool(psutil.pid_exists(pid))


class FollowBGILive:
    """One durable, no-kill handoff with post-terminal recovery capture."""

    def __init__(self, dependencies: LiveDependencies, *, ownership_block_path: str | Path | None = None,
                 clock: Callable[[], float] = time.time, max_proof_age_s: float = 30.0):
        if not isinstance(dependencies, LiveDependencies):
            raise FollowBGILiveError("dependencies must be LiveDependencies")
        if not callable(clock):
            raise FollowBGILiveError("clock must be callable")
        if type(max_proof_age_s) not in (int, float) or not math.isfinite(float(max_proof_age_s)) or not 0 < max_proof_age_s <= 120:
            raise FollowBGILiveError("max_proof_age_s must be finite in (0,120]")
        self.dependencies = dependencies
        self.clock = clock
        self.max_proof_age_s = float(max_proof_age_s)
        self.ownership_block_path = Path(ownership_block_path).resolve() if ownership_block_path else None
        self._consumed: set[str] = set()
        self._blocked = bool(self.ownership_block_path and self.ownership_block_path.exists())
        self._lock = threading.Lock()

    def _receipt(self, state: str, report: FollowExitReport | None = None, *, evidence: str = "",
                 details: Mapping[str, Any] | None = None, backend_called: bool = False,
                 ownership_blocked: bool = False, **fields: Any) -> LiveHandoffReceipt:
        return LiveHandoffReceipt(state, report.request_id if report else None,
                                  report.controller_pid if report else None,
                                  report.game_pid if report else None,
                                  report.game_hwnd if report else None,
                                  evidence=evidence, details=details or {},
                                  backend_called=backend_called, ownership_blocked=ownership_blocked,
                                  **fields)

    def _block(self, report: FollowExitReport, reason: str, *, backend_called: bool, details: Mapping[str, Any] | None = None) -> LiveHandoffReceipt:
        self._blocked = True
        if self.ownership_block_path is not None:
            try:
                self.ownership_block_path.parent.mkdir(parents=True, exist_ok=True)
                record = {"reason": reason, "request_id": report.request_id,
                          "controller_pid": report.controller_pid, "game_pid": report.game_pid,
                          "game_hwnd": report.game_hwnd, "blocked_at": self.clock()}
                # Exclusive creation preserves the first block even when a
                # separate guardian process races to write its own evidence.
                try:
                    with self.ownership_block_path.open("x", encoding="utf-8") as stream:
                        json.dump(record, stream, ensure_ascii=False, sort_keys=True)
                        stream.flush()
                        os.fsync(stream.fileno())
                except FileExistsError:
                    pass
            except OSError:
                pass
        return self._receipt("ownership_blocked", report, evidence=reason, details=details,
                             backend_called=backend_called, ownership_blocked=True)

    @staticmethod
    def _fresh(proof: FrameProof, clock: Callable[[], float], max_age_s: float) -> None:
        if not isinstance(proof, FrameProof):
            raise FollowBGILiveError("frame proof is required")
        proof = FrameProof.from_mapping(proof.public())
        if not math.isfinite(proof.observed_at) or clock() - proof.observed_at < -1.0 or clock() - proof.observed_at > max_age_s:
            raise FollowBGILiveError("frame proof is stale")
        proof.verify_image()

    def _verify_rois(self, proof: FrameProof, stage: str) -> Mapping[str, Any]:
        verifier = self.dependencies.roi_verifier
        if not callable(verifier):
            raise FollowBGILiveError("independent dual-ROI verifier is required")
        result = verifier(proof, stage)
        if not isinstance(result, Mapping):
            raise FollowBGILiveError("ROI verifier returned a non-object")
        if stage == "after_bgi":
            if result.get("world_hud_verified") is not True:
                raise FollowBGILiveError("post-BGI recovery must verify controllable world HUD")
        elif result.get("enemy_verified") is not True or result.get("combat_task_verified") is not True:
            raise FollowBGILiveError(f"{stage} must independently verify enemy and combat task ROIs")
        source = result.get("source")
        if type(source) is not str or not source.strip() or source.strip().casefold() in _FORBIDDEN_SOURCES:
            raise FollowBGILiveError("ROI verifier source is not independent")
        return dict(result)

    def _request(self, request: Mapping[str, Any], report: FollowExitReport) -> dict[str, Any]:
        if not isinstance(request, Mapping):
            raise FollowBGILiveError("BGI request must be an object")
        validator = self.dependencies.request_validator
        if not callable(validator):
            raise FollowBGILiveError("strict BGI request validator is required")
        checked = validator(dict(request))
        if not isinstance(checked, Mapping):
            raise FollowBGILiveError("strict BGI request validator returned an invalid object")
        checked = dict(checked)
        if (checked.get("request_id") != report.request_id or checked.get("controller_context") != "stopped_controller" or
                checked.get("stopped_controller_pid") != report.controller_pid or checked.get("game_pid") != report.game_pid or
                checked.get("game_hwnd") != report.game_hwnd):
            raise FollowBGILiveError("request and follow report PID/HWND identity do not match")
        return checked

    def handoff(self, report: FollowExitReport | Mapping[str, Any], request: Mapping[str, Any],
                before_proof: FrameProof | Mapping[str, Any], after_proof: FrameProof | Mapping[str, Any],
                *, execute: bool = False) -> LiveHandoffReceipt:
        try:
            report = FollowExitReport.from_mapping(report.public() if isinstance(report, FollowExitReport) else report)
            before = before_proof if isinstance(before_proof, FrameProof) else FrameProof.from_mapping(before_proof)
            after = after_proof if isinstance(after_proof, FrameProof) else FrameProof.from_mapping(after_proof)
            request = self._request(request, report)
            self._fresh(before, self.clock, self.max_proof_age_s)
            self._fresh(after, self.clock, self.max_proof_age_s)
            if before.frame_id != report.last_frame_id or after.frame_id == before.frame_id or after.observed_at < before.observed_at:
                raise FollowBGILiveError("proof frame identity/order is invalid")
            identity = self.dependencies.identity_checker
            if not callable(identity) or identity(report.game_pid, report.game_hwnd) is not True:
                raise FollowBGILiveError("exact game PID/HWND identity was not independently verified")
            before_roi = self._verify_rois(before, "before_exit")
            after_roi = self._verify_rois(after, "after_exit")
        except Exception as exc:
            return self._receipt("evidence_invalid", report if isinstance(report, FollowExitReport) else None, evidence=str(exc))
        pid_exists = self.dependencies.pid_exists
        if not callable(pid_exists):
            return self._receipt("manual_required", report, evidence="real read-only psutil.pid_exists dependency is required")
        try:
            running = pid_exists(report.controller_pid)
        except Exception:
            running = None
        if type(running) is not bool:
            return self._receipt("unknown", report, evidence="controller PID lookup was indeterminate")
        if running:
            return self._receipt("controller_running", report, evidence="exact follow child PID is still alive")
        if self._blocked or (self.ownership_block_path and self.ownership_block_path.exists()):
            return self._receipt("ownership_blocked", report, evidence="global ownership-block is active", ownership_blocked=True)
        if not execute:
            return self._receipt("preview", report, controller_exited=True, visual_verified=True,
                                 evidence="child PID absent and both before/after dual-ROI proofs verified; no BGI call",
                                 details={"before_roi": before_roi, "after_roi": after_roi})
        with self._lock:
            if report.request_id in self._consumed:
                return self._receipt("already_consumed", report, evidence="durable handoff already consumed; no retry")
            self._consumed.add(report.request_id)
        backend, reacquire, recovery_capture = self.dependencies.bgi_backend, self.dependencies.reacquire, self.dependencies.recovery_capture
        if not callable(backend) or not callable(reacquire) or not callable(recovery_capture):
            return self._block(report, "one-shot backend, post-terminal recovery_capture, and reacquire are all required", backend_called=False)
        try:
            receipt = backend(dict(request))
            if not isinstance(receipt, Mapping):
                raise FollowBGILiveError("BGI backend returned a non-object")
            receipt = dict(receipt)
        except Exception:
            return self._block(report, "BGI backend outcome unknown; no kill and no retry", backend_called=True)
        state, toggle_count = receipt.get("state"), receipt.get("toggle_count")
        terminal = state in _TERMINAL_STATES and receipt.get("terminal") is True
        if not (terminal and type(toggle_count) is int and toggle_count == 1 and receipt.get("stopped") is True and
                receipt.get("inputs_released") is True and receipt.get("supervisor_exited") is True):
            return self._block(report, "BGI receipt does not prove one natural terminal supervisor run", backend_called=True, details=receipt)
        # Record the terminal return boundary so a capture callback cannot hand
        # back an otherwise fresh image from before the BGI run finished.
        terminal_returned_at = self.clock()
        # Crucial ordering: the fresh screenshot is captured only now, after the
        # backend returned a terminal/exited receipt. No pre-supplied recovery
        # frame is accepted.
        try:
            recovery_value = recovery_capture()
            recovery = recovery_value if isinstance(recovery_value, FrameProof) else FrameProof.from_mapping(recovery_value)
            self._fresh(recovery, self.clock, self.max_proof_age_s)
            if (recovery.frame_id in {before.frame_id, after.frame_id} or
                    recovery.observed_at <= after.observed_at or recovery.observed_at < terminal_returned_at):
                raise FollowBGILiveError("post-terminal recovery proof must be a fresh later screenshot")
            recovery_roi = self._verify_rois(recovery, "after_bgi")
        except Exception as exc:
            return self._block(report, f"post-terminal recovery proof failed: {exc}", backend_called=True, details=receipt)
        try:
            reacquired = reacquire(receipt)
            if not isinstance(reacquired, Mapping) or reacquired.get("reacquired") is not True:
                raise FollowBGILiveError("controller reacquire was not proven")
        except Exception:
            return self._block(report, "controller reacquire outcome unknown; input remains blocked", backend_called=True, details=receipt)
        return self._receipt("stopped_recovered", report, input_sent=receipt.get("input_sent") is True,
                             toggle_count=1, controller_exited=True, supervisor_exited=True,
                             inputs_released=True, ownership_reacquired=True, visual_verified=True,
                             backend_called=True, evidence="post-terminal world HUD verified and controller lease available; no victory claim",
                             details={"before_roi": before_roi, "after_roi": after_roi,
                                      "recovery_roi": recovery_roi, "bgi_outcome": receipt.get("outcome"),
                                      "recovery_frame_id": recovery.frame_id})


def load_frame_proof(path: str | Path) -> FrameProof:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise FollowBGILiveError("proof descriptor must be an existing regular file")
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FollowBGILiveError("proof descriptor JSON cannot be read") from exc
    return FrameProof.from_mapping(value)


def run_live_from_files(*, request_path: str | Path, report_path: str | Path,
                        before_proof_path: str | Path, after_proof_path: str | Path,
                        python_executable: str | Path, supervisor_path: str | Path,
                        run_root: str | Path, main_request_path: str | Path | None,
                        roi_verifier: Callable[[FrameProof, str], Mapping[str, Any]],
                        identity_checker: Callable[[int, int], bool],
                        recovery_capture: Callable[[], FrameProof | Mapping[str, Any]],
                        reacquire: Callable[[Mapping[str, Any]], Mapping[str, Any]],
                        request_validator: Callable[[Mapping[str, Any]], Mapping[str, Any]],
                        ownership_block_path: str | Path | None = None,
                        execute: bool = False, max_seconds: float = 150,
                        wait_timeout_s: float | None = None,
                        controller_exit_timeout_s: float = 8) -> LiveHandoffReceipt:
    report = FollowExitReport.from_mapping(json.loads(Path(report_path).read_text(encoding="utf-8-sig")))
    request = read_validated_request(request_path, validator=request_validator)
    backend = make_bgi_supervisor_backend(
        python_executable=python_executable, supervisor_path=supervisor_path,
        run_root=run_root, main_request_path=main_request_path,
        max_seconds=max_seconds, wait_timeout_s=wait_timeout_s,
        controller_exit_timeout_s=controller_exit_timeout_s,
    )
    pid_exists = _real_pid_exists
    dependencies = LiveDependencies(pid_exists=pid_exists, identity_checker=identity_checker,
                                    roi_verifier=roi_verifier, bgi_backend=backend,
                                    recovery_capture=recovery_capture, reacquire=reacquire,
                                    request_validator=request_validator)
    return FollowBGILive(dependencies, ownership_block_path=ownership_block_path).handoff(
        report, request, load_frame_proof(before_proof_path), load_frame_proof(after_proof_path), execute=execute)


def _load_review_pack(path: str | Path) -> dict[str, Any]:
    """Load explicit, human-reviewed reference patches and normalized live ROIs.

    Schema: {schema, enemy:{image,roi,live_roi}, combat_task:{image,roi,live_roi},
    world_hud:{image,roi,live_roi}}. Each image is an unmarked RGB sample.
    """
    p = Path(path)
    if not p.is_file() or p.is_symlink():
        raise FollowBGILiveError("review-pack must be a regular local JSON file")
    try:
        pack = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FollowBGILiveError("review-pack JSON cannot be read") from exc
    if not isinstance(pack, Mapping) or set(pack) != {"schema", "game_image_names", "enemy", "combat_task", "world_hud"}:
        raise FollowBGILiveError("review-pack has missing or unknown fields")
    if pack.get("schema") != "uga.follow-bgi-review-pack/v1":
        raise FollowBGILiveError("unsupported review-pack schema")
    names = pack.get("game_image_names")
    if names != ["YuanShen.exe", "GenshinImpact.exe"]:
        raise FollowBGILiveError("review-pack game image whitelist must be exact")
    for key in ("enemy", "combat_task", "world_hud"):
        entry = pack[key]
        if not isinstance(entry, Mapping) or set(entry) != {"image", "roi", "live_roi"}:
            raise FollowBGILiveError(f"review-pack {key} must contain image, roi, live_roi")
        image = Path(entry["image"])
        if not image.is_absolute() or not image.is_file() or image.is_symlink():
            raise FollowBGILiveError(f"review-pack {key} image must be an absolute regular file")
        entry = dict(entry)
        entry["image"] = str(image)
        entry["roi"] = FrameProof._roi(entry["roi"], f"{key}.roi")
        entry["live_roi"] = FrameProof._roi(entry["live_roi"], f"{key}.live_roi")
        pack = dict(pack)
        pack[key] = entry
    e, t = pack["enemy"]["live_roi"], pack["combat_task"]["live_roi"]
    if max(e[0], t[0]) < min(e[0]+e[2], t[0]+t[2]) and max(e[1], t[1]) < min(e[1]+e[3], t[1]+t[3]):
        raise FollowBGILiveError("enemy and combat-task live ROIs must be independent and disjoint")
    return dict(pack)


def _ncc_verify(image, pack: Mapping[str, Any], *, stage: str) -> dict[str, Any]:
    """Compare reviewed template ROIs against current image ROIs using NCC."""
    import numpy as np
    from PIL import Image
    keys = ("enemy", "combat_task") if stage != "after_bgi" else ("world_hud",)
    result: dict[str, Any] = {"source": "reviewed-template-ncc"}
    for key in keys:
        entry = pack[key]
        with Image.open(entry["image"]) as original:
            if original.mode != "RGB" or original.width * original.height > 16_777_216:
                raise FollowBGILiveError("review template must be an unmarked bounded RGB image")
            sample = original.copy()
        sw, sh = sample.size
        sx, sy, sww, shh = entry["roi"]
        x, y, w, h = entry["live_roi"]
        sample_crop = sample.crop((round(sx*sw), round(sy*sh), round((sx+sww)*sw), round((sy+shh)*sh)))
        iw, ih = image.size
        current_crop = image.crop((round(x*iw), round(y*ih), round((x+w)*iw), round((y+h)*ih)))
        if min(*sample_crop.size, *current_crop.size) < 8:
            raise FollowBGILiveError("review ROI is too small")
        sr = sample_crop.width / sample_crop.height
        cr = current_crop.width / current_crop.height
        if abs(sr / cr - 1) > .1:
            raise FollowBGILiveError("review/current ROI aspect mismatch; cross-domain reference refused")
        # Resize only to compare equal-sized RGB crops; no overlay or annotation.
        current_crop = current_crop.resize(sample_crop.size, Image.Resampling.BILINEAR)
        a = np.asarray(sample_crop, dtype=np.float32).reshape(-1, 3)
        b = np.asarray(current_crop, dtype=np.float32).reshape(-1, 3)
        a -= a.mean(axis=0); b -= b.mean(axis=0)
        if min(float(a.std()), float(b.std())) < 3:
            raise FollowBGILiveError("review/current ROI has insufficient spatial detail")
        a = a.reshape(-1); b = b.reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        ncc = float(np.dot(a, b) / denom) if denom > 1e-8 else -1.0
        if ncc < 0.90:
            raise FollowBGILiveError(f"{key} review template NCC below 0.90 ({ncc:.3f})")
        result[key + "_ncc"] = round(ncc, 4)
    if stage == "after_bgi":
        result["world_hud_verified"] = True
    else:
        result["enemy_verified"] = True
        result["combat_task_verified"] = True
    return result


class WindowsLiveBinding:
    """Built-in Windows identity/capture/NCC/lease adapter; never sends input."""
    def __init__(self, report: FollowExitReport, pack: Mapping[str, Any], *, artifact_dir: Path):
        if sys.platform != "win32":
            raise FollowBGILiveError("live Windows handoff requires Windows")
        from .windows import WindowsDesktop, WindowRef
        self.report, self.pack, self.artifact_dir = report, pack, artifact_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.target = WindowRef(report.game_pid, report.game_hwnd)
        self.desktop = WindowsDesktop()
        self.frame_counter = 0

    def identity(self, game_pid: int, game_hwnd: int) -> bool:
        import psutil
        from .windows import WindowRef
        target = WindowRef(game_pid, game_hwnd)
        rows = [w for w in self.desktop.windows() if w.ref == target]
        if len(rows) != 1 or rows[0].title.strip() not in {"原神", "Genshin Impact"}:
            return False
        try:
            name = psutil.Process(game_pid).name()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
        return name in self.pack["game_image_names"] and self.desktop.is_active(target)

    def _capture(self, label: str) -> FrameProof:
        from .session import read_frame
        if not self.identity(self.report.game_pid, self.report.game_hwnd):
            raise FollowBGILiveError("exact game window is not the active foreground window")
        image = read_frame(self.target, native=True).convert("RGB")
        if not self.identity(self.report.game_pid, self.report.game_hwnd):
            raise FollowBGILiveError("target identity changed while capturing")
        self.frame_counter += 1
        stamp = time.time()
        path = self.artifact_dir / f"{label}-{self.frame_counter:02d}.png"
        with path.open("xb") as stream:
            image.save(stream, format="PNG")
        data = path.read_bytes()
        return FrameProof(
            f"{label}-{self.frame_counter}-{hashlib.sha256(data).hexdigest()[:12]}",
            str(path.resolve()), stamp, hashlib.sha256(data).hexdigest(),
            self.pack["enemy"]["live_roi"], self.pack["combat_task"]["live_roi"], "windows-read-frame-native")

    def roi(self, proof: FrameProof, stage: str) -> Mapping[str, Any]:
        from PIL import Image
        image = Image.open(proof.image_path).convert("RGB")
        from .observation import inspect_hud
        if stage == "after_bgi":
            self._assert_stopped()
            hud = inspect_hud(image)
            if hud.get("ui_mode") != "world_gameplay" or hud.get("minimap_present") is not True:
                raise FollowBGILiveError("recovery HUD is not controllable world gameplay")
        return _ncc_verify(image, self.pack, stage=stage)

    def capture_after_child(self) -> FrameProof:
        return self._capture("handoff-after-child")

    def _assert_stopped(self) -> None:
        from .director_native import BGI_STATE_PATH, _load_file
        state = json.loads(BGI_STATE_PATH.read_text(encoding="utf-8-sig"))
        helper = _load_file("uga._director_controller_handoff", BGI_STATE_PATH.with_name("controller_handoff.py"))
        helper.validate_stopped_receipt(state)

    def capture_recovery(self) -> FrameProof:
        self._assert_stopped()
        return self._capture("handoff-after-bgi")

    def reacquire(self, _receipt: Mapping[str, Any]) -> Mapping[str, Any]:
        from .director_native import CONTROLLER_LEASE_PATH, _load_safety
        from .director_native import ROOT
        safety = _load_safety()
        # Acquire both guards briefly then release atomically before the new runner starts.
        with safety.ControllerLease(ROOT / "artifacts/director-runtime/api-session.lock", "follow-bgi-reacquire"):
            with safety.ControllerLease(CONTROLLER_LEASE_PATH, "follow-bgi-reacquire"):
                self._assert_stopped()
                if not self.identity(self.report.game_pid, self.report.game_hwnd):
                    raise FollowBGILiveError("target identity changed during controller reacquisition")
        return {"reacquired": True, "released_for_new_runner": True}


def _read_exit_record(path: str | Path) -> tuple[FollowExitReport, Mapping[str, Any]]:
    p = Path(path)
    if not p.is_file() or p.is_symlink():
        raise FollowBGILiveError("follow child-exit record must be a regular local JSON file")
    try:
        value = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FollowBGILiveError("follow child-exit record cannot be read") from exc
    if not isinstance(value, Mapping):
        raise FollowBGILiveError("follow child-exit record must be an object")
    handoff = value.get("handoff", {})
    record = value.get("child_record", value.get("follow_exit_report", handoff.get("child_record", value) if isinstance(handoff, Mapping) else value))
    report = FollowExitReport.from_mapping(record)
    handoff = value.get("handoff", {})
    before = handoff.get("before_capture") if isinstance(handoff, Mapping) else None
    if before is None:
        before = value.get("before_capture")
    if not isinstance(before, Mapping):
        # Runner writes the strict intent-only child record separately; read its
        # sibling report for the immutable before-capture descriptor.
        sibling = p.with_name("report.json")
        if sibling == p or not sibling.is_file() or sibling.is_symlink():
            raise FollowBGILiveError("Runner report.json with handoff.before_capture is required")
        sibling_value = json.loads(sibling.read_text(encoding="utf-8-sig"))
        handoff = sibling_value.get("handoff", {})
        if handoff.get("child_record") != report.public():
            raise FollowBGILiveError("Runner child record does not match sibling report")
        before = handoff.get("before_capture")
    if not isinstance(before, Mapping):
        raise FollowBGILiveError("Runner handoff.before_capture is required")
    return report, before


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline-validated Windows follow/BGI handoff. Preview by default; BGI requires --execute.")
    parser.add_argument("--request", required=True, help="strict BGI request JSON")
    parser.add_argument("--report", required=True, help="Runner child-exit-record.json")
    parser.add_argument("--review-pack", required=True, help="human-reviewed templates + ROI JSON")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--max-seconds", type=float, default=150)
    parser.add_argument("--wait-timeout-s", type=float)
    parser.add_argument("--controller-exit-timeout-s", type=float, default=8)
    parser.add_argument("--execute", action="store_true", help="execute exactly one existing BGI supervisor handoff")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report, before_desc = _read_exit_record(args.report)
        pack = _load_review_pack(args.review_pack)
        request = read_validated_request(args.request)
        if request.get("request_id") != report.request_id:
            raise FollowBGILiveError("request id does not match the Runner child-exit record")
        if _real_pid_exists(report.controller_pid) is not False:
            raise FollowBGILiveError("exact follow child PID has not exited; no capture or BGI")
        from .director_native import ROOT
        block_path = ROOT / "artifacts/director-runtime/ownership-block.json"
        if block_path.exists():
            raise FollowBGILiveError("global ownership block is active")
        output = Path(args.run_root).resolve() / ("evidence-" + os.urandom(12).hex())
        binding = WindowsLiveBinding(report, pack, artifact_dir=output)
        if not binding.identity(report.game_pid, report.game_hwnd):
            raise FollowBGILiveError("must identify the real PID/HWND, allowed image and active game window")
        before = FrameProof.from_mapping({**dict(before_desc),
            "enemy_roi": pack["enemy"]["live_roi"], "combat_task_roi": pack["combat_task"]["live_roi"],
            "source": before_desc.get("source", "runner-before-capture")})
        after = binding.capture_after_child()
        from .director_native import ROOT
        supervisor_path = ROOT / "artifacts/lumine2-photo-event-20261205/bgi_supervisor.py"
        request_schema = ROOT / "artifacts/lumine2-photo-event-20261205/bgi_main_request.py"
        if not supervisor_path.is_file() or not request_schema.is_file():
            raise FollowBGILiveError("pinned existing BGI supervisor/request schema is unavailable")
        backend = make_bgi_supervisor_backend(
            python_executable=sys.executable, supervisor_path=supervisor_path,
            run_root=args.run_root, main_request_path=request_schema,
            max_seconds=args.max_seconds, wait_timeout_s=args.wait_timeout_s,
            controller_exit_timeout_s=args.controller_exit_timeout_s)
        dependencies = LiveDependencies(
            pid_exists=_real_pid_exists, identity_checker=binding.identity, roi_verifier=binding.roi,
            bgi_backend=backend, recovery_capture=binding.capture_recovery, reacquire=binding.reacquire,
            request_validator=read_validated_request_from_mapping)
        guardian = FollowBGILive(dependencies, ownership_block_path=block_path)
        receipt = guardian.handoff(report, request, before, after, execute=args.execute)
    except Exception as exc:
        sys.stderr.write(json.dumps({"state": "error", "error": str(exc)}, ensure_ascii=False) + "\n")
        return 2
    sys.stdout.write(json.dumps(receipt.public(), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    return 0 if receipt.state in {"preview", "stopped_recovered"} else 3


def read_validated_request_from_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    from .follow_guardian import _load_validator
    checked = _load_validator()(dict(value))
    if not isinstance(checked, Mapping):
        raise FollowBGILiveError("existing strict request validator returned invalid data")
    return dict(checked)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["FollowBGILiveError", "FrameProof", "LiveDependencies", "LiveHandoffReceipt",
           "FollowBGILive", "load_frame_proof", "run_live_from_files", "main", "WindowsLiveBinding"]
