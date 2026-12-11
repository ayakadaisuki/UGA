"""Offline, bounded local movement toward a visible frame-bound target.

Only the injected ``capture`` and ``prompt`` functions are called here.  No
screen capture, model request, focus activation, or key outside W/A/S/D/Shift
is performed by this module.  Key release is owned by a daemon watchdog so a
blocked image callback cannot extend an input hold past its deadline.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable


MIN_DURATION_MS = 20
MAX_DURATION_MS = 2_000
ALLOWED_DIRECTIONS = frozenset(("W", "A", "S", "D"))
ALLOWED_SPEEDS = frozenset(("normal", "sprint", "walk"))


class FollowMotorError(RuntimeError):
    """The request was unsafe or the input could not be reset."""


@dataclass(frozen=True, slots=True)
class ApproachResult:
    """Stable, JSON-friendly result of one bounded approach."""

    ok: bool
    reason: str
    requested_ms: int
    actual_ms: int
    speed: str
    direction: str
    frames: int = 0
    last_frame_id: str | None = None
    point: tuple[float, float] | None = None
    confidence: float | None = None
    keys: tuple[str, ...] = ()
    release_confirmed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "reason": self.reason,
            "requested_ms": self.requested_ms, "actual_ms": self.actual_ms,
            "speed": self.speed, "direction": self.direction,
            "frames": self.frames, "last_frame_id": self.last_frame_id,
            "point": list(self.point) if self.point is not None else None,
            "confidence": self.confidence, "keys": list(self.keys),
            "release_confirmed": self.release_confirmed,
        }


class _CallTimeout(Exception):
    pass


def _finite_norm_point(value: Any, name: str = "point") -> tuple[float, float]:
    if (not isinstance(value, (tuple, list)) or len(value) != 2 or
            any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                for v in value)):
        raise ValueError(f"{name} must be a finite normalized (x, y)")
    return float(value[0]), float(value[1])


def _confidence_ok(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _with_timeout(fn: Callable, args: tuple, timeout_s: float):
    """Run an injected callback on a daemon thread with a hard caller deadline."""
    box: list[tuple[str, Any]] = []
    done = threading.Event()

    def run():
        try:
            box.append(("ok", fn(*args)))
        except BaseException as exc:  # callback errors are data for the caller
            box.append(("error", exc))
        finally:
            done.set()

    worker = threading.Thread(target=run, name="uga-follow-callback", daemon=True)
    worker.start()
    if not done.wait(max(0.0, timeout_s)):
        raise _CallTimeout
    kind, value = box[0]
    if kind == "error":
        raise value
    return value


class SeedPatchTracker:
    """Small local template tracker created from one seed frame.

    Frames may expose a test-friendly ``follow_target`` attribute/key.  PIL-like
    images are otherwise matched by a downsampled grayscale patch in a bounded
    search window.  The result is always a point in the *current* frame.
    """

    def __init__(self, seed_frame, point, *, patch_fraction: float = .08,
                 search_fraction: float = .30, min_confidence: float = .52):
        self.seed = seed_frame
        self.point = _finite_norm_point(point)
        if not 0.02 <= patch_fraction <= .30:
            raise ValueError("patch_fraction must be in [.02, .30]")
        if not .05 <= search_fraction <= .5:
            raise ValueError("search_fraction must be in [.05, .5]")
        if type(min_confidence) not in (int, float) or not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be finite and in [0, 1]")
        self.patch_fraction, self.search_fraction = patch_fraction, search_fraction
        self.min_confidence = float(min_confidence)
        self._template = self._extract(seed_frame, self.point)
        self._last = self.point

    @staticmethod
    def _size(frame):
        size = getattr(frame, "size", None)
        if isinstance(size, (tuple, list)) and len(size) == 2:
            try:
                w, h = int(size[0]), int(size[1])
                if w > 0 and h > 0:
                    return w, h
            except (TypeError, ValueError):
                pass
        return None

    def _extract(self, frame, point):
        # This hook is intentionally data-only: tests and existing observation
        # adapters can attach a deterministic patch without opening a screen.
        if isinstance(frame, dict) and "follow_patch" in frame:
            return frame["follow_patch"]
        if hasattr(frame, "follow_patch"):
            return getattr(frame, "follow_patch")
        size = self._size(frame)
        crop = getattr(frame, "crop", None)
        if size is None or not callable(crop):
            return None
        w, h = size
        side = max(4, round(min(w, h) * self.patch_fraction))
        cx, cy = point[0] * w, point[1] * h
        box = (max(0, round(cx - side / 2)), max(0, round(cy - side / 2)),
               min(w, round(cx + side / 2)), min(h, round(cy + side / 2)))
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        try:
            patch = crop(box)
            convert = getattr(patch, "convert", None)
            resize = getattr(patch, "resize", None)
            if callable(convert):
                patch = convert("L")
            if callable(resize):
                patch = resize((16, 16))
            return bytes(patch.tobytes()) if callable(getattr(patch, "tobytes", None)) else patch
        except Exception:
            return None

    @staticmethod
    def _score(a, b):
        if a is None or b is None:
            return None
        try:
            aa, bb = bytes(a), bytes(b)
            if not aa or len(aa) != len(bb):
                return None
            return sum(abs(x - y) for x, y in zip(aa, bb)) / (255.0 * len(aa))
        except Exception:
            return None

    def __call__(self, frame, _anchor, _target_frame_id):
        explicit = frame.get("follow_target") if isinstance(frame, dict) else getattr(frame, "follow_target", None)
        if explicit is not None:
            if isinstance(explicit, dict):
                point = explicit.get("point")
                confidence = explicit.get("confidence", 1.0)
            else:
                point, confidence = explicit, 1.0
            try:
                self._last = _finite_norm_point(point)
                return {"point": self._last, "confidence": float(confidence)}
            except (TypeError, ValueError):
                return None
        size = self._size(frame)
        crop = getattr(frame, "crop", None)
        if self._template is None or size is None or not callable(crop):
            return None
        w, h = size
        side = max(4, round(min(w, h) * self.patch_fraction))
        cx, cy = self._last[0] * w, self._last[1] * h
        radius_x, radius_y = self.search_fraction * w, self.search_fraction * h
        best = None
        # A bounded grid keeps local tracking cheap and deterministic.
        for iy in range(-4, 5):
            for ix in range(-4, 5):
                x, y = cx + ix * radius_x / 4, cy + iy * radius_y / 4
                point = (min(1., max(0., x / w)), min(1., max(0., y / h)))
                patch = self._extract(frame, point)
                score = self._score(self._template, patch)
                if score is not None and (best is None or score < best[0]):
                    best = (score, point)
        if best is None:
            return None
        confidence = max(0., 1. - best[0])
        if confidence < self.min_confidence:
            return {"point": best[1], "confidence": confidence}
        self._last = best[1]
        return {"point": best[1], "confidence": confidence}


class LocalMotionController:
    """A bounded approach loop with release independent of frame callbacks."""

    def __init__(self, driver, *, clock=time.monotonic, max_frame_age_s=.5,
                 callback_timeout_s=.20, watchdog_poll_s=.01,
                 walk_adapter=None):
        for name in ("press", "release", "release_all", "is_target_active", "stop_requested"):
            if not callable(getattr(driver, name, None)):
                raise TypeError(f"driver must implement {name}()")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if not math.isfinite(max_frame_age_s) or max_frame_age_s <= 0:
            raise ValueError("max_frame_age_s must be positive")
        self.driver, self.clock = driver, clock
        self.max_frame_age_s = float(max_frame_age_s)
        self.callback_timeout_s = float(callback_timeout_s)
        self.watchdog_poll_s = float(watchdog_poll_s)
        self.walk_adapter = walk_adapter
        self._state_lock = threading.Lock()
        # A watchdog and the approach thread may both request the same release.
        # Serialize the physical key-up and its duration publication as one owner.
        self._release_lock = threading.Lock()
        self._held: tuple[str, ...] = ()
        self._deadline = 0.0
        self._started = 0.0
        self._timer: threading.Timer | None = None
        self._walk_active = False
        self._approach_lock = threading.Lock()
        self._cancel_event = None
        self._manual_stop = threading.Event()
        self._watchdog_reason: str | None = None
        self._stopped_reason: str | None = None
        self._last_actual_ms = 0
        self._last_release_confirmed = True
        self._release_error: BaseException | None = None

    def _release(self, *, reason: str, emergency: bool = False) -> tuple[int, bool]:
        # The watchdog and foreground loop can both arrive here.  Keep the
        # physical key-up and the recorded duration in one serialized section;
        # otherwise the second caller observes an empty _held tuple and returns
        # zero before the first caller publishes the true elapsed hold time.
        with self._release_lock:
            with self._state_lock:
                held = self._held
                started = self._started
                timer = self._timer
                walk_active = self._walk_active
                self._held, self._timer, self._walk_active = (), None, False
                self._cancel_event = None
                if reason in {"timeout", "cancelled", "watchdog_error", "focus_lost", "manual_stop"}:
                    self._watchdog_reason = reason
            if timer is not None and timer is not threading.current_thread():
                timer.cancel()
            if not held and not walk_active:
                # A duplicate release observes the owning release's receipt.
                return self._last_actual_ms, self._last_release_confirmed
            error = None
            try:
                if walk_active:
                    self.walk_adapter.stop()
                    if self.walk_adapter.is_active():
                        raise FollowMotorError("walk adapter did not reset")
                for key in held:
                    self.driver.release(key)
                if emergency:
                    self.driver.release_all()
            except BaseException as exc:
                error = exc
                self._release_error = exc
                try:
                    self.driver.release_all()
                except BaseException:
                    pass
            elapsed = max(0, round((self.clock() - started) * 1000))
            self._last_actual_ms, self._last_release_confirmed = elapsed, error is None
            return elapsed, error is None

    def _watchdog(self):
        with self._state_lock:
            if not self._held and not self._walk_active:
                return
            deadline = self._deadline
        try:
            if self.clock() >= deadline:
                self._release(reason="timeout", emergency=True)
                return
            cancel = self._cancel_event
            if cancel is not None and cancel.is_set():
                self._release(reason="cancelled", emergency=True)
                return
            if self._manual_stop.is_set():
                self._release(reason="manual_stop", emergency=True)
                return
            if self.driver.stop_requested():
                self._release(reason="cancelled", emergency=True)
                return
            if not self.driver.is_target_active():
                self._release(reason="focus_lost", emergency=True)
                return
            timer = threading.Timer(min(self.watchdog_poll_s, max(.001, deadline - self.clock())), self._watchdog)
            timer.daemon = True
            with self._state_lock:
                if self._held or self._walk_active:
                    self._timer = timer
                    timer.start()
        except BaseException:
            self._release(reason="watchdog_error", emergency=True)

    def _start(self, keys: tuple[str, ...], duration_ms: int):
        if not self.driver.is_target_active() or self.driver.stop_requested():
            raise FollowMotorError("target inactive or stop requested")
        with self._state_lock:
            if self._held:
                raise FollowMotorError("concurrent movement is not allowed")
            self._started = self.clock()
            self._deadline = self._started + duration_ms / 1000
            self._held = keys
        try:
            for key in keys:
                self.driver.press(key)
        except BaseException:
            self._release(reason="exception", emergency=True)
            raise
        timer = threading.Timer(self.watchdog_poll_s, self._watchdog)
        timer.daemon = True
        with self._state_lock:
            self._timer = timer
        timer.start()

    def stop(self, reason: str = "manual_stop") -> dict[str, Any]:
        self._manual_stop.set()
        actual, released = self._release(reason=reason, emergency=True)
        return {"ok": False, "reason": reason, "actual_ms": actual, "release_confirmed": released}

    close = stop

    def approach(self, seed_frame, point, *, capture: Callable[[], Any], prompt: Callable[[Any], bool],
                 direction: str = "W", duration_ms: int = 200, speed: str = "normal", **options):
        """Serialize a whole approach; a concurrent call fails closed and releases."""
        if not self._approach_lock.acquire(blocking=False):
            self.stop("concurrent_call")
            return {"ok": False, "reason": "concurrent_call", "requested_ms": duration_ms,
                    "actual_ms": 0, "speed": speed, "direction": direction,
                    "frames": 0, "last_frame_id": None, "point": None,
                    "confidence": None, "keys": [], "release_confirmed": True}
        try:
            self._manual_stop.clear()
            return self._approach_impl(seed_frame, point, capture=capture, prompt=prompt,
                                       direction=direction, duration_ms=duration_ms,
                                       speed=speed, **options)
        finally:
            self._approach_lock.release()

    def _approach_impl(self, seed_frame, point, *, capture: Callable[[], Any],
                 prompt: Callable[[Any], bool], direction: str = "W",
                 duration_ms: int = 200, speed: str = "normal", cancel=None,
                 frame_id: Callable[[int, Any], str] | None = None,
                 tracker: Callable | None = None, max_jump: float = .35,
                 target_frame_id: str = "seed", callback_timeout_s: float | None = None) -> dict[str, Any]:
        """Approach a visible target and stop on prompt/loss/deadline.

        ``capture`` returns the next frame; ``prompt(frame)`` is a local visual
        predicate.  Both callbacks are bounded by ``callback_timeout_s``.  The
        seed point and every tracked point are normalized to 0..1. ``frame_id``
        is optional metadata (default ``approach-N``), never a live coordinate.
        """
        if type(duration_ms) is not int or not MIN_DURATION_MS <= duration_ms <= MAX_DURATION_MS:
            raise ValueError(f"duration_ms must be an integer in [{MIN_DURATION_MS}, {MAX_DURATION_MS}]")
        point = _finite_norm_point(point)
        if direction not in ALLOWED_DIRECTIONS:
            raise ValueError("direction must be one of W/A/S/D")
        if speed not in ALLOWED_SPEEDS:
            raise ValueError("speed must be normal, sprint, or walk")
        if speed == "walk":
            adapter = self.walk_adapter
            if (adapter is None or getattr(adapter, "supports_hold", False) is not True or
                    not callable(getattr(adapter, "start", None)) or
                    not callable(getattr(adapter, "stop", None)) or
                    not callable(getattr(adapter, "is_active", None))):
                return ApproachResult(False, "unsupported_speed", duration_ms, 0, speed, direction).as_dict()
        if not self.driver.is_target_active() or self.driver.stop_requested():
            return ApproachResult(False, "focus_lost" if not self.driver.is_target_active() else "cancelled",
                                  duration_ms, 0, speed, direction).as_dict()
        if cancel is not None and cancel.is_set():
            return ApproachResult(False, "cancelled", duration_ms, 0, speed, direction).as_dict()
        if self._manual_stop.is_set():
            return ApproachResult(False, "manual_stop", duration_ms, 0, speed, direction).as_dict()
        if not callable(capture) or not callable(prompt):
            raise TypeError("capture and prompt must be callable")
        if not math.isfinite(max_jump) or not 0 < max_jump <= 1:
            raise ValueError("max_jump must be in (0, 1]")
        timeout_s = self.callback_timeout_s if callback_timeout_s is None else float(callback_timeout_s)
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            raise ValueError("callback_timeout_s must be positive")
        if tracker is None:
            tracker = SeedPatchTracker(seed_frame, point)
        if not callable(tracker):
            raise TypeError("tracker must be callable")
        keys = (direction,) if speed == "normal" else (direction, "Shift")
        started = self.clock()
        try:
            with self._state_lock:
                self._watchdog_reason = None
                self._last_actual_ms = 0
                self._last_release_confirmed = True
            # Preflight prompts must run before the first key-down.
            try:
                seed_prompt = _with_timeout(prompt, (seed_frame,), timeout_s)
            except _CallTimeout:
                return ApproachResult(False, "timeout", duration_ms, 0, speed, direction,
                                      release_confirmed=True).as_dict()
            if seed_prompt:
                return ApproachResult(False, "prompt", duration_ms, 0, speed, direction,
                                      point=point, keys=keys, release_confirmed=True).as_dict()
            if cancel is not None and cancel.is_set():
                return ApproachResult(False, "cancelled", duration_ms, 0, speed, direction).as_dict()
            if self._manual_stop.is_set():
                return ApproachResult(False, "manual_stop", duration_ms, 0, speed, direction).as_dict()
            if self.driver.stop_requested():
                return ApproachResult(False, "cancelled", duration_ms, 0, speed, direction).as_dict()
            if not self.driver.is_target_active():
                return ApproachResult(False, "focus_lost", duration_ms, 0, speed, direction).as_dict()
            capture_started = self.clock()
            try:
                first = _with_timeout(capture, (), timeout_s)
            except _CallTimeout:
                return ApproachResult(False, "timeout", duration_ms, 0, speed, direction).as_dict()
            captured_at = capture_started
            if isinstance(first, (tuple, list)) and len(first) == 2 and type(first[1]) in (int, float):
                first, captured_at = first
            if self.clock() - captured_at > self.max_frame_age_s:
                return ApproachResult(False, "stale_frame", duration_ms, 0, speed, direction).as_dict()
            first_id = frame_id(0, first) if frame_id else "approach-0"
            try:
                first_prompt = _with_timeout(prompt, (first,), timeout_s)
            except _CallTimeout:
                return ApproachResult(False, "timeout", duration_ms, 0, speed, direction,
                                      frames=1, last_frame_id=first_id, release_confirmed=True).as_dict()
            if first_prompt:
                return ApproachResult(False, "prompt", duration_ms, 0, speed, direction,
                                      frames=1, last_frame_id=first_id, point=point,
                                      keys=keys, release_confirmed=True).as_dict()
            try:
                first_track = _with_timeout(tracker, (first, point, target_frame_id), timeout_s)
            except _CallTimeout:
                return ApproachResult(False, "timeout", duration_ms, 0, speed, direction,
                                      frames=1, last_frame_id=first_id, release_confirmed=True).as_dict()
            first_confidence = first_track.get("confidence", 1.0) if isinstance(first_track, dict) else 1.0
            first_point = first_track.get("point") if isinstance(first_track, dict) else first_track
            if first_point is None or not _confidence_ok(first_confidence) or first_confidence < .5:
                return ApproachResult(False, "target_lost", duration_ms, 0, speed, direction,
                                      frames=1, last_frame_id=first_id, keys=keys,
                                      release_confirmed=True).as_dict()
            point = _finite_norm_point(first_point)
            if self._manual_stop.is_set() or (cancel is not None and cancel.is_set()):
                return ApproachResult(False, "manual_stop" if self._manual_stop.is_set() else "cancelled",
                                      duration_ms, 0, speed, direction,
                                      frames=1, last_frame_id=first_id, point=point,
                                      confidence=first_confidence, keys=keys,
                                      release_confirmed=True).as_dict()
            if speed == "walk":
                with self._state_lock:
                    started = self.clock()
                    self._started, self._deadline, self._held = started, started + duration_ms / 1000, ()
                    self._walk_active = True
                    self._cancel_event = cancel
                self.walk_adapter.start(direction)
                if not self.walk_adapter.is_active():
                    raise FollowMotorError("walk adapter failed to start")
                timer = threading.Timer(self.watchdog_poll_s, self._watchdog)
                timer.daemon = True
                with self._state_lock:
                    self._timer = timer
                timer.start()
            else:
                self._start(keys, duration_ms)
                with self._state_lock:
                    started = self._started
                    self._cancel_event = cancel
            count, last_id, last_point, confidence = 1, first_id, point, first_confidence
            deadline = started + duration_ms / 1000
            while self.clock() < deadline:
                if self._manual_stop.is_set():
                    reason = "manual_stop"; break
                with self._state_lock:
                    watchdog_reason = self._watchdog_reason
                if watchdog_reason is not None:
                    reason = watchdog_reason; break
                if cancel is not None and cancel.is_set():
                    reason = "cancelled"; break
                if self.driver.stop_requested():
                    reason = "cancelled"; break
                if not self.driver.is_target_active():
                    reason = "focus_lost"; break
                remaining = min(deadline - self.clock(), timeout_s)
                if remaining <= 0:
                    reason = "timeout"; break
                capture_started = self.clock()
                try:
                    frame = _with_timeout(capture, (), remaining)
                except _CallTimeout:
                    reason = "timeout"; break
                captured_at = capture_started
                if isinstance(frame, (tuple, list)) and len(frame) == 2 and type(frame[1]) in (int, float):
                    frame, captured_at = frame
                count += 1
                last_id = frame_id(count, frame) if frame_id else f"approach-{count}"
                if self.clock() - captured_at > self.max_frame_age_s:
                    reason = "stale_frame"; break
                try:
                    seen = _with_timeout(prompt, (frame,), min(timeout_s, max(.001, deadline - self.clock())))
                except _CallTimeout:
                    reason = "timeout"; break
                if seen:
                    reason = "prompt"; break
                try:
                    tracked = _with_timeout(tracker, (frame, point, target_frame_id), min(timeout_s, max(.001, deadline - self.clock())))
                except _CallTimeout:
                    reason = "timeout"; break
                if isinstance(tracked, dict):
                    confidence = tracked.get("confidence", 1.0)
                    tracked = tracked.get("point")
                if tracked is None:
                    reason = "target_lost"; break
                last_point = _finite_norm_point(tracked)
                if confidence is not None and (not _confidence_ok(confidence) or confidence < .5):
                    reason = "target_lost"; break
                if math.dist(point, last_point) > max_jump:
                    reason = "deviated"; break
                # A freshly observed frame is the binding for the next iteration.
                point = last_point
            else:
                reason = "timeout"
            actual, released = self._release(reason=reason, emergency=True)
            with self._state_lock:
                watchdog_reason = self._watchdog_reason
                watchdog_ms = self._last_actual_ms
                watchdog_released = self._last_release_confirmed
            if watchdog_reason is not None:
                reason = "timeout" if watchdog_reason == "timeout" else watchdog_reason
                actual = max(actual, watchdog_ms)
                released = released and watchdog_released
            return ApproachResult(reason in {"prompt"}, reason, duration_ms, actual, speed,
                                  direction, count, last_id, last_point, confidence, keys, released).as_dict()
        except BaseException:
            self._release(reason="exception", emergency=True)
            raise


def approach(controller: LocalMotionController, seed_frame, point, *, capture, prompt,
             direction="W", duration_ms=200, speed="normal", **options) -> dict[str, Any]:
    """Functional entry point for callers that do not need a bound method."""
    return controller.approach(seed_frame, point, capture=capture, prompt=prompt,
                               direction=direction, duration_ms=duration_ms,
                               speed=speed, **options)
