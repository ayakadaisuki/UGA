"""Flight reflexes and shared input ownership; capture and injection are injectable."""
from __future__ import annotations

import threading
import time
from typing import NamedTuple

from .player_state import get_physical_state, is_gliding_state
from .timing import ActionTimer


class InputInterrupted(RuntimeError):
    """An action's input lease was superseded."""


class InputLease(NamedTuple):
    owner: str
    generation: int


class InputCoordinator:
    def __init__(self, *, set_key=None, set_mouse_button=None, guard=None):
        if set_key is None or set_mouse_button is None:
            from . import windows_input
            set_key = set_key or windows_input.set_key
            set_mouse_button = set_mouse_button or windows_input.set_mouse_button
        self.lock = threading.RLock()
        self.active_keys: set[str] = set()
        self.active_buttons: set[str] = set()
        self.cancel_event = threading.Event()
        self.generation = 0
        self.owner = 'slow'
        self.reason = None
        self._stopped = False
        self._guard = guard
        self._held = {}
        self.release_all_calls = 0
        self.release_all_released = 0
        self._send = {False: set_key, True: set_mouse_button}

    def check(self, lease=None):
        with self.lock:
            if self._stopped:
                raise RuntimeError(self.reason)
            try:
                if self._guard is not None and self._guard() is False:
                    raise RuntimeError('input_guard_rejected')
            except Exception as exc:
                self.stop(str(exc))
                raise
            if lease is not None and lease != InputLease(self.owner, self.generation):
                raise InputInterrupted(self.reason or 'input_preempted')

    def begin(self, owner='slow'):
        with self.lock:
            self.check()
            if self.owner != owner:
                raise InputInterrupted('input_owned_by_reflex')
            self.cancel_event.clear()
            return InputLease(owner, self.generation)

    def preempt(self, owner, reason):
        with self.lock:
            self.check()
            self.generation += 1
            self.cancel_event.set()
            self.reason = reason
            self.release_all()
            if self._held:
                self.stop('input_release_failed')
                raise RuntimeError('input_release_failed')
            self.owner = owner
            return InputLease(owner, self.generation)

    def finish(self, lease):
        with self.lock:
            self.release_all(lease)
            if lease == InputLease(self.owner, self.generation) and lease.owner != 'slow':
                self.owner = 'slow'
                self.generation += 1

    def stop(self, reason='input_stopped'):
        with self.lock:
            self._stopped = True
            self.reason = reason
            self.generation += 1
            self.cancel_event.set()
            self.release_all()

    def press(self, key, lease, *, mouse=False):
        with self.lock:
            self.check(lease)
            token = (mouse, key)
            if self._held.get(token) == lease:
                return
            self._held[token] = lease
            (self.active_buttons if mouse else self.active_keys).add(key)
            try:
                if self._send[mouse](key, True) is False:
                    raise RuntimeError(f'input_down_failed:{key}')
            except Exception:
                self.stop(f'input_down_failed:{key}')
                raise

    def _release(self, token):
        mouse, key = token
        try:
            if self._send[mouse](key, False) is False:
                raise RuntimeError(f'input_up_failed:{key}')
        except Exception:
            # Retain failed releases for subsequent cleanup; no further input is permitted.
            self._stopped = True
            self.reason = f'input_up_failed:{key}'
            self.cancel_event.set()
            return
        del self._held[token]
        (self.active_buttons if mouse else self.active_keys).discard(key)

    def release(self, key, lease, *, mouse=False):
        with self.lock:
            token = (mouse, key)
            if token in self._held and self._held[token] == lease:
                self._release(token)
                if token in self._held:
                    self.stop(self.reason)
                    raise RuntimeError(self.reason)

    def release_all(self, lease=None):
        with self.lock:
            self.release_all_calls += 1
            before = len(self._held)
            for token, holder in list(self._held.items()):
                if lease is None or holder == lease:
                    self._release(token)
            self.release_all_released += before - len(self._held)

    def cleanup_snapshot(self):
        with self.lock:
            return dict(release_all_calls=self.release_all_calls,
                        release_all_released=self.release_all_released,
                        remaining_keys=sorted(self.active_keys), remaining_buttons=sorted(self.active_buttons))

    def perform(self, lease, call, *args):
        with self.lock:
            self.check(lease)
            return call(*args)


class AirborneReflexGuard:
    """One observation per tick; callers may drive the same loop with a fake clock.

    Capture returns a frame, classifier receives that frame and returns a state dict.
    ``sample`` never injects. ``tick`` may preempt the current slow action; a
    pending deployment stays bounded to the same uninterrupted flight episode.
    """

    def __init__(self, capture_frame, classify_frame, input_coordinator, *, frame_hz=15,
                 clock=time.monotonic, sleep=time.sleep, falling_trigger_frames=3,
                 space_press_ms=55, retry_interval_ms=200, max_deploy_attempts=3,
                 enable_low_stamina_plunge=True, on_event=None):
        self.capture_frame = capture_frame
        self.classify_frame = classify_frame
        self.inputs = input_coordinator
        self.clock = clock
        self.sleep = sleep
        self.timer = ActionTimer()
        self.period = 1 / frame_hz
        self.falling_trigger_frames = max(3, falling_trigger_frames)
        self.space_press_ms = space_press_ms
        self.retry_interval = max(200, retry_interval_ms) / 1000
        self.max_deploy_attempts = min(3, max(1, max_deploy_attempts))
        self.enable_low_stamina_plunge = enable_low_stamina_plunge
        self.on_event = on_event
        self.latest_frame = None
        self.latest_state = {}
        self.physical_state_counts = {}
        self._sampled = float('-inf')
        self._attempts = 0
        self._last_press = float('-inf')
        self._pending = None
        self._falling = self._ground = 0
        self._seen_glide = self._reported_forced = self._emergency = False
        self._forced_rising_at = None
        self._forced_apex = False
        self._plunging = False
        self.deploy_not_before = float('-inf')
        self._monitor_stop = threading.Event()
        self._monitor_mode = None
        self._monitor_thread = None
        self._monitor_token = None
        self.scene_epoch = 0
        self._pending_event = None

    @property
    def deployment_pending(self):
        return self._pending is not None

    def close(self):
        self.stop_background_monitor()
        self.timer.close()

    def mark_plunge(self):
        self._plunging = True
        self._pending = None

    def mark_active(self, kind="jump_glide", timestamp=None):
        """Propagate player-generated launch intent to a shared state context."""
        classifier = self.classify_frame
        for cell in getattr(classifier, "__closure__", ()) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if hasattr(value, "mark_active") and hasattr(value, "previous_physical_state"):
                value.mark_active(kind, timestamp)
        context = getattr(classifier, "context", None)
        if context is not None and hasattr(context, "mark_active"):
            context.mark_active(kind, timestamp)

    def monitor_pending(self):
        """Continue bounded fall verification/retries until terminal or cancelled."""
        event = None
        while self._pending is not None and self._attempts < self.max_deploy_attempts:
            self.timer.wait(self.period, clock=self.clock, sleep=self.sleep)
            event = self.tick() or event
        return event

    def stop_background_monitor(self, *, join=True):
        token = self._monitor_token
        if token is not None:
            token.set()
        thread = self._monitor_thread
        if join and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(.25, self.period * 3))
        if thread is not None and thread.is_alive():
            # Do not allow a replacement worker to overlap an unresponsive one.
            return False
        self._monitor_thread = None
        self._monitor_token = None
        self._monitor_mode = None
        return True

    def consume_scene_event(self):
        event = self._pending_event
        self._pending_event = None
        return event

    def _record_scene_event(self, event):
        self.scene_epoch += 1
        self._pending_event = dict(event)
        return event

    def start_background_monitor(self, mode="airborne"):
        """Monitor flight safety during slow-loop inference until takeover or landing."""
        if mode not in {"pending", "airborne"}:
            raise ValueError("monitor mode must be pending or airborne")
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            self._monitor_mode = "airborne" if mode == "airborne" else self._monitor_mode
            return
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        stop_token = threading.Event()
        self._monitor_token = stop_token
        self._monitor_stop = stop_token
        self._monitor_mode = mode
        def active():
            if self._monitor_mode == "pending":
                # Retry budget gates Space injection in tick(); it must not stop
                # observation, because deployment may succeed after the final pulse.
                return self._pending is not None
            return True
        def terminal():
            posture = get_physical_state(self.latest_state)
            if posture in {"ui_or_cutscene", "dialog_or_confirm", "map", "device_aim", "climbing"}:
                return True
            return posture == "on_ground" and self._ground >= 2
        def run():
            try:
                while not stop_token.is_set() and active():
                    self.timer.wait(self.period, clock=self.clock, sleep=self.sleep)
                    if stop_token.is_set():
                        return
                    try:
                        event = self.tick()
                    except (InputInterrupted, RuntimeError):
                        return
                    if event and event.get("reflex_event") in {"auto_deploy_glider", "forced_launch_auto_deploy", "forced_launch_gliding", "low_stamina_emergency", "landed_early"}:
                        self._record_scene_event(event)
                    if event and event.get("reflex_event") == "landed_early":
                        return
                    if terminal():
                        return
                    if self._monitor_mode == "pending" and self._pending is None and self._seen_glide:
                        self._monitor_mode = "airborne"
                    if self._monitor_mode == "pending" and self._pending is None and self._seen_glide:
                        self._monitor_mode = "airborne"
            finally:
                stop_token.set()
        # A virtual clock advances only through its injected sleep method. Hook that
        # boundary so offline callers can deterministically drive the background loop.
        clock_owner = getattr(self.sleep, "__self__", None)
        owner_sleep = getattr(clock_owner, "sleep", None) if clock_owner is not None else None
        if owner_sleep is not None:
            self._monitor_thread = None
            self._clock_hook_active = False
            def advance_and_tick(seconds):
                active_token = self._monitor_token
                if self._clock_hook_active or active_token is None or active_token.is_set():
                    owner_sleep(seconds)
                    return
                self._clock_hook_active = True
                try:
                    remaining = max(0.0, seconds)
                    while remaining > 0 and self._monitor_token is active_token and not active_token.is_set() and active():
                        delta = min(self.period, remaining)
                        owner_sleep(delta)
                        remaining -= delta
                        try:
                            event = self.tick()
                        except (InputInterrupted, RuntimeError):
                            break
                        if event and event.get("reflex_event") in {"auto_deploy_glider", "forced_launch_auto_deploy", "forced_launch_gliding", "low_stamina_emergency", "landed_early"}:
                            self._record_scene_event(event)
                        if (event and event.get("reflex_event") == "landed_early") or terminal():
                            break
                        if self._monitor_mode == "pending" and self._pending is None and self._seen_glide:
                            self._monitor_mode = "airborne"
                    if remaining > 0:
                        owner_sleep(remaining)
                finally:
                    self._clock_hook_active = False
            if not getattr(self, "_clock_hook_installed", False):
                self._clock_hook_installed = True
                clock_owner.sleep = advance_and_tick
            return
        self._monitor_thread = threading.Thread(target=run, name="uga-airborne-reflex", daemon=True)
        self._monitor_thread.start()

    def sample(self):
        with self.inputs.lock:
            self.inputs.check()
            frame = self.capture_frame()
            state = self.classify_frame(frame)
            self.inputs.check()
            physical = get_physical_state(state) or 'unknown'
            self.physical_state_counts[physical] = self.physical_state_counts.get(physical, 0) + 1
            self.latest_frame, self.latest_state = frame, state
            self._sampled = self.clock()
            return state

    def _event(self, name, *, forced=False):
        event = dict(reflex_event=name, forced_launch=forced, latest_frame=self.latest_frame,
                     player_state=self.latest_state)
        if self.on_event is not None:
            self.on_event(event)
        if name in {"landed_early", "forced_launch_gliding", "auto_deploy_glider", "forced_launch_auto_deploy", "low_stamina_emergency"}:
            self._record_scene_event(event)
        return event

    def _pulse(self, key, lease, ms, *, mouse=False):
        try:
            self.inputs.press(key, lease, mouse=mouse)
            end = self.clock() + ms / 1000
            while (remaining := end - self.clock()) > 0:
                self.inputs.check(lease)
                self.timer.wait(min(0.015, remaining), clock=self.clock, sleep=self.sleep)
            self.inputs.check(lease)
        finally:
            self.inputs.finish(lease)

    def tick(self):
        """Process a fresh frame at most once per period; return an event or None."""
        with self.inputs.lock:
            self.inputs.check()
            now = self.clock()
            if now - self._sampled < self.period - 1e-9:
                return None
            state = self.sample()
            now = self._sampled
            posture = get_physical_state(state)
            gliding = is_gliding_state(state)
            grounded = posture == 'on_ground' and state.get('is_grounded', True)
            forced = posture == 'gliding_forced' or bool(state.get('forced_launch'))
            if gliding:
                self._seen_glide = True
                self._falling = self._ground = 0
                self._attempts = 0
                self._forced_rising_at = None
                self._forced_apex = False
                if self._pending or (forced and not self._reported_forced):
                    name = self._pending or 'forced_launch_gliding'
                    self._pending = None
                    self._reported_forced = forced or name.startswith('forced_launch')
                    lease = self.inputs.preempt('reflex', name)
                    self.inputs.finish(lease)
                    return self._event(name, forced=self._reported_forced)
                if state.get('stamina_level') == 'critical' and not self._emergency and not self._plunging:
                    self._emergency = True
                    lease = self.inputs.preempt('reflex', 'low_stamina_emergency')
                    pulse = ('left', lease, 55, True) if self.enable_low_stamina_plunge else None
                    if pulse:
                        self.mark_plunge()
                    else:
                        self.inputs.finish(lease)
                    name = 'low_stamina_emergency'
                else:
                    return None
            elif grounded:
                self._ground += 1
                self._falling = 0
                if self._ground < 2:
                    return None
                landed = self._seen_glide
                self._pending = self._forced_rising_at = None
                self._forced_apex = False
                self._attempts = 0
                self._seen_glide = self._reported_forced = self._emergency = self._plunging = False
                self.deploy_not_before = float('-inf')
                if landed:
                    self.inputs.finish(self.inputs.preempt('reflex', 'landed_early'))
                    return self._event('landed_early')
                return None
            else:
                self._ground = 0
                if posture != 'falling':
                    self._falling = 0
                    if posture == 'airborne_rising' and forced and self._forced_rising_at is None:
                        now = self._forced_rising_at = now
                    elif posture != 'airborne_rising':
                        self._forced_rising_at = None
                        self._forced_apex = False
                        self._pending = None
                    return None
                self._falling += 1
                forced = forced or self._forced_rising_at is not None
                if forced and self._falling == 1 and self._forced_rising_at is not None:
                    self._forced_apex = True
                ready = self._falling >= self.falling_trigger_frames or self._forced_apex
                if (not ready or self._plunging or state.get('plunging')
                        or now < self.deploy_not_before or now - self._last_press < self.retry_interval
                        or self._attempts >= self.max_deploy_attempts):
                    return None
                name = 'forced_launch_auto_deploy' if forced else 'auto_deploy_glider'
                lease = self.inputs.preempt('reflex', name)
                # The current falling observation and the key-down share the same lock.
                # Each retry passes through capture/classification again before reaching here.
                self._attempts += 1
                self._last_press = now
                self._pending = name
                self.inputs.press('space', lease)
                pulse = ('space', lease, self.space_press_ms, False)
        if pulse is not None:
            key, lease, ms, mouse = pulse
            self._pulse(key, lease, ms, mouse=mouse)
        if name == 'low_stamina_emergency':
            return self._event(name)
        return self._event(f'{name}_pending', forced=forced)
