"""Phase 4 offline acceptance: fake time, injected input, no live game access.

Run explicitly with .venv/Scripts/python.exe -m unittest tests.test_airborne_reflex.
Safety-contract failures are deliberately ordinary failures, never expectedFailure.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
import json
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from uga.airborne_reflex import AirborneReflexGuard, InputCoordinator, InputInterrupted
from uga.player_state import (
    PlayerStateContext, detect_player_state, get_physical_state, is_gliding_state,
)
from uga.qwen4_agent import (
    AsyncPipeline, GameActuator, format_action_brief, run_qwen4_loop, validate_action,
)
from uga.route_controller import VideoGuideRouteController


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        if seconds < 0:
            raise AssertionError("negative sleep")
        self.now += seconds


class StateFeed:
    def __init__(self, states):
        self.states = list(states)
        if not self.states:
            raise ValueError("a state is required")
        self.index = 0

    def __call__(self, *_args, **_kwargs):
        result = self.states[min(self.index, len(self.states) - 1)]
        self.index += 1
        return dict(result)


def posture(name, **fields):
    legacy = "gliding" if name.startswith("gliding_") else name
    return dict(state=legacy, physical_state=name, **fields)


def hud_image(name):
    """Pixel-only HUD fixture; no patched physical state decision."""
    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes = []
    if name == "on_ground":
        boxes = [(.936, .948, .956, .978)]
    elif name == "gliding":
        boxes = [(.903, .948, .912, .978)]
    elif name == "climbing":
        boxes = [(.828, .948, .850, .978), (.903, .948, .912, .978)]
    for x1, y1, x2, y2 in boxes:
        rgb[int(720 * y1):int(720 * y2), int(1280 * x1):int(1280 * x2)] = 255
    return Image.fromarray(rgb)


class OfflineCase(unittest.TestCase):
    def setUp(self):
        # A missed injection must fail before reaching any real native input/capture.
        for name in ("set_key", "set_mouse_button", "move_mouse"):
            self.enterContext(patch("uga.windows_input." + name,
                                    side_effect=AssertionError("native input forbidden")))
        self.enterContext(patch("uga.qwen4_agent.capture_window",
                                side_effect=AssertionError("live capture forbidden")))
        self.enterContext(patch("uga.qwen4_agent.async_key_held", return_value=False))
        self.clock = FakeClock()
        self.events = []
        self.coord = self.make_coordinator()

    def make_coordinator(self, guard=None):
        def key(key, down):
            self.events.append((self.clock(), "key", key, down))
            return True

        def button(key, down):
            self.events.append((self.clock(), "mouse", key, down))
            return True

        return InputCoordinator(set_key=key, set_mouse_button=button, guard=guard)

    def guard_for(self, states, **kwargs):
        feed = StateFeed(states)
        guard = AirborneReflexGuard(feed, lambda frame: frame, self.coord,
                                   clock=self.clock, sleep=self.clock.sleep, **kwargs)
        return guard, feed

    def tick(self, guard):
        self.clock.sleep(1 / 15 + .000001)
        return guard.tick()

    def downs(self, key, channel="key"):
        return [e for e in self.events if e[1:] == (channel, key, True)]

    def assert_released(self):
        self.assertEqual(self.coord.active_keys, set())
        self.assertEqual(self.coord.active_buttons, set())

    def actuator(self, states, *, reflex_states=None, live_reflex=False):
        feed = StateFeed(states)
        self.enterContext(patch("uga.qwen4_agent.capture_window", side_effect=feed))
        self.enterContext(patch("uga.qwen4_agent.detect_player_state", side_effect=lambda frame, **_: frame))
        self.enterContext(patch("uga.qwen4_agent.time",
                                SimpleNamespace(monotonic=self.clock, sleep=self.clock.sleep)))
        if live_reflex:
            reflex, _ = self.guard_for(reflex_states if reflex_states is not None else states)
        else:
            reflex = SimpleNamespace(tick=lambda: None)
        desktop = Mock()
        desktop.is_active.return_value = True
        act = GameActuator(object(), desktop=desktop, ledge_guard=False,
                           input_coordinator=self.coord, reflex_guard=reflex)
        self.coord._guard = act.guard
        return act, feed


class InputCoordinatorTests(OfflineCase):
    def test_telemetry_counts_samples_and_only_confirmed_cleanup(self):
        guard, _ = self.guard_for([posture("on_ground"), posture("gliding_forced")])
        guard.sample()
        guard.sample()
        self.assertEqual(guard.physical_state_counts, {"on_ground": 1, "gliding_forced": 1})
        lease = self.coord.begin()
        self.coord.press("w", lease)
        self.coord.press("left", lease, mouse=True)
        self.coord._send[True] = lambda key, down: False
        self.coord.release_all()
        self.assertEqual(self.coord.cleanup_snapshot(), dict(release_all_calls=1, release_all_released=1,
                                                           remaining_keys=[], remaining_buttons=["left"]))
        self.coord._send[True] = lambda key, down: True
        self.coord.release_all()
        self.assertEqual(self.coord.cleanup_snapshot()["release_all_released"], 2)
        self.assert_released()

    def test_state_tables_and_duplicate_down_are_atomic_under_the_shared_lock(self):
        lease = self.coord.begin()
        ownership = []
        send = self.coord._send[False]

        def checked_send(key, down):
            ownership.append(self.coord.lock._is_owned())
            self.assertEqual(key in self.coord.active_keys, True)
            return send(key, down)

        self.coord._send[False] = checked_send
        self.coord.press("w", lease)
        self.coord.press("w", lease)
        self.coord.press("left", lease, mouse=True)
        self.assertEqual(self.coord.active_keys, {"w"})
        self.assertEqual(self.coord.active_buttons, {"left"})
        self.assertEqual(len(self.downs("w")), 1)
        self.coord.release_all(lease)
        self.assertTrue(all(ownership))
        self.assert_released()

    def test_preempt_cancels_slow_and_stale_finally_cannot_release_reflex_input(self):
        slow = self.coord.begin()
        self.coord.press("w", slow)
        self.coord.press("left", slow, mouse=True)
        fast = self.coord.preempt("reflex", "falling")
        self.assertGreater(fast.generation, slow.generation)
        self.assertTrue(self.coord.cancel_event.is_set())
        self.assert_released()
        self.coord.press("space", fast)
        self.coord.release_all(slow)
        self.coord.finish(slow)
        self.assertEqual(self.coord.active_keys, {"space"})
        with self.assertRaises(InputInterrupted):
            self.coord.press("w", slow)
        self.coord.finish(fast)
        self.assert_released()
        self.assertEqual(self.coord.owner, "slow")

    def test_lock_serializes_an_actual_slow_worker_and_fast_preemption(self):
        lease = self.coord.begin()
        self.coord.press("w", lease)
        started, done = threading.Event(), threading.Event()
        errors = []

        def worker():
            started.set()
            try:
                self.coord.press("a", lease)
            except BaseException as exc:
                errors.append(exc)
            finally:
                done.set()

        with self.coord.lock:
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            self.assertTrue(started.wait(1))
            self.assertFalse(done.is_set())
            fast = self.coord.preempt("reflex", "forced_launch")
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], InputInterrupted)
        self.assertEqual(self.downs("a"), [])
        self.coord.finish(fast)
        self.assert_released()

    def test_guard_rejection_releases_all_and_remains_fail_closed(self):
        allowed = [True]
        self.coord._guard = lambda: allowed[0]
        slow = self.coord.begin()
        self.coord.press("w", slow)
        self.coord.press("left", slow, mouse=True)
        allowed[0] = False
        with self.assertRaisesRegex(RuntimeError, "input_guard_rejected"):
            self.coord.check()
        self.assert_released()
        allowed[0] = True
        with self.assertRaises(RuntimeError):
            self.coord.begin()

    def test_f8_and_foreground_loss_release_all_owners_and_fail_closed(self):
        for reason in ("cancelled_f8", "target_not_foreground"):
            with self.subTest(reason=reason):
                self.coord = self.make_coordinator()
                act, _ = self.actuator([posture("on_ground")])
                fast = self.coord.preempt("reflex", "test")
                self.coord.press("w", fast)
                self.coord.press("left", fast, mouse=True)
                act.desktop.is_active.return_value = reason != "target_not_foreground"
                with patch("uga.qwen4_agent.async_key_held", return_value=reason == "cancelled_f8"):
                    with self.assertRaisesRegex(RuntimeError, reason):
                        act.guard()
                self.assert_released()
                act.desktop.is_active.return_value = True
                with self.assertRaises(RuntimeError):
                    self.coord.begin()

    def test_input_down_failure_releases_partial_state_and_stops(self):
        lease = self.coord.begin()
        self.coord._send[False] = Mock(side_effect=[False, True])
        with self.assertRaisesRegex(RuntimeError, "input_down_failed"):
            self.coord.press("space", lease)
        self.assert_released()
        with self.assertRaises(RuntimeError):
            self.coord.begin()

    def test_failed_up_is_retained_for_cleanup_and_blocks_future_input(self):
        lease = self.coord.begin()
        self.coord.press("w", lease)
        self.coord._send[False] = Mock(return_value=False)
        with self.assertRaisesRegex(RuntimeError, "input_up_failed"):
            self.coord.release("w", lease)
        self.assertEqual(self.coord.active_keys, {"w"})
        with self.assertRaises(RuntimeError):
            self.coord.begin()
        self.coord._send[False] = Mock(return_value=True)
        self.coord.release_all()
        self.assert_released()


class AirborneGuardTests(OfflineCase):
    def test_three_falling_frames_trigger_exactly_one_55ms_space(self):
        guard, _ = self.guard_for([posture("falling")])
        slow = self.coord.begin()
        self.coord.press("w", slow)
        self.assertIsNone(self.tick(guard))
        self.assertIsNone(self.tick(guard))
        event = self.tick(guard)
        self.assertEqual(event["reflex_event"], "auto_deploy_glider_pending")
        self.assertEqual(len(self.downs("space")), 1)
        down = self.downs("space")[0][0]
        up = [e[0] for e in self.events if e[1:] == ("key", "space", False)][0]
        self.assertAlmostEqual(up - down, .055, places=6)
        self.assert_released()
        self.assertTrue(self.coord.cancel_event.is_set())

    def test_15hz_gate_does_not_count_the_same_frame_again(self):
        guard, feed = self.guard_for([posture("falling")])
        self.tick(guard)
        for _ in range(10):
            self.assertIsNone(guard.tick())
        self.assertEqual(feed.index, 1)
        self.assertEqual(self.downs("space"), [])

    def test_falling_must_be_consecutive(self):
        guard, _ = self.guard_for([posture("falling"), posture("falling"), posture("climbing"),
                                   posture("falling"), posture("falling"), posture("falling")])
        for _ in range(5):
            self.assertIsNone(self.tick(guard))
        self.assertEqual(self.downs("space"), [])
        self.assertIsNotNone(self.tick(guard))
        self.assertEqual(len(self.downs("space")), 1)

    def test_retry_bound_three_attempts_and_200ms_spacing(self):
        guard, _ = self.guard_for([posture("falling")], max_deploy_attempts=99, retry_interval_ms=1)
        for _ in range(35):
            self.tick(guard)
        downs = self.downs("space")
        self.assertEqual(len(downs), 3)
        self.assertTrue(all(b[0] - a[0] >= .2 for a, b in zip(downs, downs[1:])))

    def test_open_glider_before_retry_is_rechecked_and_never_folded(self):
        events = []
        guard, feed = self.guard_for([posture("falling")] * 3 + [posture("gliding_voluntary")],
                                     on_event=events.append)
        for _ in range(14):
            self.tick(guard)
        self.assertGreater(feed.index, 3)
        self.assertEqual(len(self.downs("space")), 1)
        self.assertEqual([e["reflex_event"] for e in events],
                         ["auto_deploy_glider_pending", "auto_deploy_glider"])
        self.assertTrue(is_gliding_state(events[-1]["player_state"]))
        self.assertIsNotNone(events[-1]["latest_frame"])

    def test_existing_voluntary_or_forced_glider_gets_no_space(self):
        for name in ("gliding_voluntary", "gliding_forced"):
            with self.subTest(name=name):
                self.events.clear()
                guard, _ = self.guard_for([posture(name)])
                for _ in range(10):
                    self.tick(guard)
                self.assertEqual(self.downs("space"), [])

    def test_forced_glider_preempts_ground_movement_once_and_releases_yaw(self):
        guard, _ = self.guard_for([posture("gliding_forced", forced_launch=True)])
        slow = self.coord.begin()
        self.coord.press("w", slow)
        self.coord.press("a", slow)
        event = self.tick(guard)
        self.assertEqual(event["reflex_event"], "forced_launch_gliding")
        self.assertTrue(event["forced_launch"])
        self.assert_released()
        for _ in range(4):
            self.assertIsNone(self.tick(guard))

    def test_forced_high_launch_opens_at_apex_without_waiting_three_falls(self):
        guard, _ = self.guard_for([posture("airborne_rising", forced_launch=True), posture("falling")])
        self.assertIsNone(self.tick(guard))
        event = self.tick(guard)
        self.assertEqual(event["reflex_event"], "forced_launch_auto_deploy_pending")
        self.assertTrue(event["forced_launch"])
        self.assertEqual(len(self.downs("space")), 1)

    def test_ground_after_glide_requires_two_consecutive_frames_and_releases_w(self):
        guard, _ = self.guard_for([posture("gliding_voluntary"), posture("on_ground"), posture("on_ground")])
        slow = self.coord.begin()
        self.coord.press("w", slow)
        self.tick(guard)
        self.assertIsNone(self.tick(guard))
        self.assertEqual(self.coord.active_keys, {"w"})
        event = self.tick(guard)
        self.assertEqual(event["reflex_event"], "landed_early")
        self.assert_released()

    def test_climbing_ui_and_one_ground_frame_do_not_count_as_landing(self):
        guard, _ = self.guard_for([posture("gliding_voluntary"), posture("on_ground"), posture("climbing"),
                                   posture("on_ground"), posture("ui_or_cutscene"), posture("on_ground")])
        for _ in range(6):
            self.assertIsNone(self.tick(guard))

    def test_low_stamina_emergency_plunge_and_opt_out_both_release_movement(self):
        for enable in (True, False):
            with self.subTest(enable=enable):
                self.events.clear()
                guard, _ = self.guard_for([posture("gliding_voluntary", stamina_level="critical")],
                                         enable_low_stamina_plunge=enable)
                self.coord.press("w", self.coord.begin())
                event = self.tick(guard)
                self.assertEqual(event["reflex_event"], "low_stamina_emergency")
                self.assertEqual(len(self.downs("left", "mouse")), int(enable))
                self.assert_released()
                self.assertIsNone(self.tick(guard))

    def test_normal_low_unknown_stamina_and_ground_critical_do_not_plunge(self):
        guard, _ = self.guard_for([posture("gliding_voluntary", stamina_level=level)
                                   for level in ("normal", "low", "unknown")] +
                                  [posture("on_ground", stamina_level="critical")])
        for _ in range(4):
            self.tick(guard)
        self.assertEqual(self.downs("left", "mouse"), [])

    def test_deliberate_plunge_suppresses_auto_deploy(self):
        guard, _ = self.guard_for([posture("falling")])
        guard.mark_plunge()
        for _ in range(15):
            self.tick(guard)
        self.assertEqual(self.downs("space"), [])

    def test_pulse_wait_does_not_hold_input_lock(self):
        guard, _ = self.guard_for([posture("falling")])
        lock_held = []

        def sleep(seconds):
            lock_held.append(self.coord.lock._is_owned())
            self.clock.sleep(seconds)

        guard.sleep = sleep
        for _ in range(3):
            self.tick(guard)
        self.assertTrue(lock_held)
        self.assertFalse(any(lock_held))

    def test_critical_forced_glide_does_not_lose_emergency_after_takeover(self):
        guard, _ = self.guard_for([posture("gliding_forced", forced_launch=True, stamina_level="critical")])
        self.assertEqual(self.tick(guard)["reflex_event"], "forced_launch_gliding")
        self.assertEqual(self.tick(guard)["reflex_event"], "low_stamina_emergency")


class PhysicalStateTests(OfflineCase):
    def test_world_cyan_lighting_does_not_trigger_build_mode(self):
        root = Path(__file__).resolve().parents[1]
        live_frames = (
            root / "artifacts/phase4-live-check/live_scene.png",
            root / "artifacts/phase4-live-check/live_scene_check_last.png",
        )
        for path in live_frames:
            if not path.is_file():
                continue
            with Image.open(path) as source:
                frame = source.convert("RGB")
            for fast in (False, True):
                result = detect_player_state(frame, fast_mode=fast)
                self.assertEqual(result["state"], "on_ground", f"{path.name} fast={fast}: {result}")
                self.assertNotEqual(result["physical_state"], "build_mode")

        positives = (
            root / "artifacts/follow-validation-20261210/placement-still/still-qa4v32l4/4.jpg",
            root / "artifacts/follow-validation-20261210/surveys/scan-4hbhnv5w/02.jpg",
        )
        for path in positives:
            if not path.is_file():
                continue
            with Image.open(path) as source:
                frame = source.convert("RGB")
            result = detect_player_state(frame, fast_mode=True)
            self.assertEqual(result["physical_state"], "build_mode", f"{path.name}: {result}")

    def test_legacy_and_new_gliding_helpers(self):
        for state in ({"state": "gliding"}, {"state": "gliding_forced"},
                      {"physical_state": "gliding_voluntary"}, posture("gliding_forced")):
            self.assertTrue(is_gliding_state(state))
        for name in ("on_ground", "airborne_rising", "falling", "climbing", "map"):
            self.assertFalse(is_gliding_state(posture(name)))
            self.assertEqual(get_physical_state(posture(name)), name)

    def test_context_detects_forced_glide_but_recent_active_jump_is_voluntary(self):
        for active in (False, True):
            with self.subTest(active=active), \
                 patch("uga.player_state.time.monotonic", side_effect=[100.0, 100.1]), \
                 patch("uga.player_state._flight_signals", return_value={}):
                context = PlayerStateContext()
                detect_player_state(hud_image("on_ground"), hud={"hp_bar_present": True}, context=context, fast_mode=True)
                if active:
                    context.mark_active("jump_glide", timestamp=100.05)
                result = detect_player_state(hud_image("gliding"), hud={"hp_bar_present": True}, context=context, fast_mode=True)
                self.assertEqual(result["state"], "gliding")
                self.assertEqual(result["physical_state"], "gliding_voluntary" if active else "gliding_forced")
                self.assertEqual(result["forced_launch"], not active)
                self.assertEqual(result["glide_origin"], None if active else "environmental_mechanism")

    def test_unopened_forced_rising_is_airborne_not_falsely_gliding(self):
        # World parallax rises but no flight HUD is present: do not invent wings.
        context = PlayerStateContext(previous_thumbnail=np.zeros((45, 80), np.uint8),
                                     previous_time=99.9, previous_physical_state="on_ground")
        image = Image.fromarray(np.full((720, 1280, 3), 80, np.uint8))
        with patch("uga.player_state.time.monotonic", return_value=100.0), \
             patch("uga.player_state.cv2.phaseCorrelate", return_value=((0, -2), .9)), \
             patch("uga.player_state._flight_signals", return_value={}):
            result = detect_player_state(image, hud={"hp_bar_present": True}, context=context, fast_mode=True)
        self.assertEqual(result["physical_state"], "airborne_rising")
        self.assertTrue(result["forced_launch"])
        self.assertFalse(is_gliding_state(result))

    def test_fast_mode_skips_blocking_f_prompt_ocr(self):
        with patch("uga.observation._find_f_prompt_box", return_value=(750, 340, 18)), \
             patch("uga.observation.read_f_prompt_text", side_effect=AssertionError("OCR forbidden")) as ocr, \
             patch("uga.player_state._flight_signals", return_value={}):
            result = detect_player_state(hud_image("on_ground"), fast_mode=True)
        ocr.assert_not_called()
        self.assertIn("physical_state", result)

    def test_supplied_hud_fast_mode_does_not_inspect_again(self):
        with patch("uga.player_state.inspect_hud", side_effect=AssertionError("HUD reinspection")), \
             patch("uga.player_state._flight_signals", return_value={}):
            result = detect_player_state(hud_image("on_ground"), hud={"hp_bar_present": True}, fast_mode=True)
        self.assertTrue(result["is_grounded"])
        for field in ("state", "label_zh", "map_info", "party_health", "signals", "guidance",
                      "stamina_level", "stamina_ratio", "stamina_visible", "is_airborne"):
            self.assertIn(field, result)

    def test_red_only_stamina_arc_is_critical_not_unknown(self):
        from uga.player_state import _stamina_status
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        rgb[300:330, 700:704] = (255, 0, 0)
        result = _stamina_status(rgb)
        self.assertEqual(result["level"], "critical")
        self.assertTrue(result["visible"])


class RouteSafetyTests(OfflineCase):
    def route(self):
        route = VideoGuideRouteController(steps_path="missing-phase4-offline-steps.jsonl")
        self.assertFalse(route.stage.allow_glide)
        return route

    def test_all_glide_states_bypass_danger_or_missing_ground_safety(self):
        for name in ("gliding", "gliding_voluntary", "gliding_forced"):
            for safety in (None, {"risk_level": "danger", "walkable": False}):
                for kind in ("glide_steer", "glide_cancel_land"):
                    with self.subTest(state=name, safety=safety, kind=kind):
                        action = {"kind": kind, "mode": "plunge"}
                        result, reason = self.route().enforce_decision(action, pstate=posture(name), ground_safety=safety)
                        self.assertEqual(result, action)
                        self.assertIsNone(reason)

    def test_airborne_walk_converts_to_steering_without_ground_gate(self):
        for safety in (None, {"risk_level": "danger", "walkable": False}):
            result, _ = self.route().enforce_decision({"kind": "walk", "keys": ["w", "a"], "duration_ms": 300},
                                                     pstate=posture("gliding_forced"), ground_safety=safety)
            self.assertEqual(result["kind"], "glide_steer")
            self.assertEqual(result["keys"], ["w", "a"])

    def test_stale_ledge_recovery_cannot_override_forced_airborne_walk(self):
        route = self.route()
        route.record_exec_result({"ok": False, "reason": "ledge_ahead"})
        result, _ = route.enforce_decision({"kind": "walk", "mode": "short"},
                                           pstate=posture("gliding_forced"), ground_safety=None)
        self.assertEqual(result["kind"], "glide_steer")

    def test_ground_walk_still_fails_closed_on_missing_or_danger_safety(self):
        for safety in (None, {"risk_level": "danger", "walkable": False}):
            result, reason = self.route().enforce_decision({"kind": "walk", "mode": "short"},
                                                          pstate=posture("on_ground"), ground_safety=safety)
            self.assertNotEqual(result["kind"], "walk")
            self.assertTrue(reason)

    def test_non_device_long_space_is_blocked_including_gliding(self):
        for name in ("on_ground", "gliding_forced", "climbing", "ui_or_cutscene"):
            result, _ = self.route().enforce_decision({"kind": "key_tap", "key": "space", "hold_ms": 400},
                                                     pstate=posture(name), ground_safety=None)
            self.assertEqual(result["kind"], "wait")

    def test_ui_and_climbing_keep_priority_over_airborne_steering(self):
        for name, expected in (("climbing", "key_tap"), ("ui_or_cutscene", "wait")):
            result, _ = self.route().enforce_decision({"kind": "glide_steer"}, pstate=posture(name), ground_safety=None)
            self.assertEqual(result["kind"], expected)


class ClosedLoopActuatorTests(OfflineCase):
    def test_jump_ascent_timeout_sends_only_initial_space_and_releases_w(self):
        act, _ = self.actuator([posture("on_ground")])
        result = act.execute({"k": "jump_glide", "ms": 1000})
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "ascent_unconfirmed")
        self.assertEqual(len(self.downs("space")), 1)
        self.assertLess(self.clock.now - 100, .9)
        self.assert_released()

    def test_jump_two_wing_confirmations_then_early_landing_brakes(self):
        act, feed = self.actuator([posture("airborne_rising"), posture("falling"),
                                  posture("gliding_voluntary"), posture("gliding_voluntary"),
                                  posture("on_ground"), posture("on_ground")])
        result = act.execute({"k": "jump_glide", "ms": 5000})
        self.assertEqual(result.get("reason"), "landed_early")
        self.assertEqual(len(self.downs("space")), 2)
        self.assertEqual(feed.index, 6)
        self.assertLess(self.clock.now - 100, 1)
        self.assert_released()

    def test_jump_already_open_on_phase2_is_not_folded(self):
        act, _ = self.actuator([posture("airborne_rising")] + [posture("gliding_voluntary")] * 3 +
                               [posture("on_ground")] * 2)
        result = act.execute({"k": "jump_glide", "ms": 1000})
        self.assertTrue(result["ok"])
        self.assertEqual(len(self.downs("space")), 1)
        self.assert_released()

    def test_jump_climbing_during_phase2_aborts_without_another_space(self):
        act, _ = self.actuator([posture("airborne_rising"), posture("climbing")])
        result = act.execute({"k": "jump_glide"})
        self.assertEqual(result["reason"], "climbing_not_gliding")
        self.assertEqual(len(self.downs("space")), 1)
        self.assert_released()

    def test_jump_retry_rechecks_open_glider_before_space(self):
        act, _ = self.actuator([posture("airborne_rising"), posture("falling"), posture("falling"),
                               posture("gliding_voluntary"), posture("gliding_voluntary"),
                               posture("gliding_voluntary"), posture("on_ground"), posture("on_ground")])
        result = act.execute({"k": "jump_glide"})
        self.assertEqual(result.get("reason"), "landed_early")
        self.assertEqual(len(self.downs("space")), 2)

    def test_jump_failed_deploy_is_bounded_to_one_retry(self):
        act, _ = self.actuator([posture("falling")])
        result = act.execute({"k": "jump_glide"})
        self.assertEqual(result.get("reason"), "glider_unconfirmed")
        self.assertEqual(len(self.downs("space")), 3)
        self.assert_released()

    def test_jump_climbing_ui_interrupt_ground_confirmation(self):
        act, _ = self.actuator([posture("airborne_rising"), posture("gliding_voluntary"),
                               posture("gliding_voluntary"), posture("gliding_voluntary"), posture("on_ground"),
                               posture("climbing"), posture("on_ground"), posture("ui_or_cutscene"),
                               posture("on_ground"), posture("on_ground")])
        result = act.execute({"k": "jump_glide", "ms": 3000})
        self.assertEqual(result.get("reason"), "landed_early")
        self.assertGreater(self.clock.now - 100, .65)
        self.assert_released()

    def test_real_glide_steer_guard_ends_remaining_3s_at_landing(self):
        act, _ = self.actuator([posture("on_ground")], live_reflex=True,
                               reflex_states=[posture("gliding_voluntary"), posture("on_ground"), posture("on_ground")])
        result = act.execute({"k": "glide_steer", "ms": 3000, "keys": ["w"]})
        self.assertEqual(result.get("reflex_event"), "landed_early")
        self.assertLess(self.clock.now - 100, .5)
        self.assert_released()

    def test_background_preempt_cannot_resume_slow_macro_with_a_new_lease(self):
        act, _ = self.actuator([posture("on_ground")])
        key_down = act._key_down

        def intercept(key):
            key_down(key)
            if key == "w":
                # Interleave at a macro boundary, as an independently driven fast loop can.
                fast = self.coord.preempt("reflex", "forced_launch_gliding")
                self.coord.finish(fast)

        with patch.object(act, "_key_down", side_effect=intercept):
            result = act.execute({"k": "jump_glide", "ms": 300})
        self.assertEqual(self.downs("space"), [],
                         "cancelled slow macro reacquired ownership and sent Space")
        self.assertEqual(result.get("reflex_event"), "forced_launch_gliding")
        self.assert_released()

    def test_fall_monitor_remains_active_after_first_pending_event_handoff(self):
        # The updated monitor stays active after retry exhaustion. Give the virtual
        # clock a real terminal scene instead of an endlessly repeated falling frame.
        states = [posture("falling")] * 15 + [posture("gliding_voluntary"),
                                              posture("on_ground"), posture("on_ground")]
        act, _ = self.actuator([posture("falling")], live_reflex=True, reflex_states=states)
        self.addCleanup(act.close)
        seen = []
        act.reflex_guard.on_event = lambda event: seen.append(event["reflex_event"])
        first = act.execute({"k": "walk", "mode": "long"})
        self.assertEqual(first.get("reflex_event"), "auto_deploy_glider_pending")
        self.assertEqual(len(self.downs("space")), 1)
        # The actual run loop now blocks on the slow VLM; allow enough virtual
        # 15Hz samples to observe the delayed wing opening and two-frame landing.
        self.clock.sleep(1.1)
        self.assertEqual(len(self.downs("space")), 3,
                         "15Hz fast monitor stopped during slow-loop handoff; retries did not run")
        self.assertIn("auto_deploy_glider", seen)
        self.assertIn("landed_early", seen)
        self.assert_released()

    def test_new_primitive_validation_modes_limits_and_brief(self):
        for mode in ("fold_reopen", "plunge"):
            result = validate_action({"k": "glide_cancel_land", "mode": mode, "fall_ms": 99999})
            self.assertEqual(result["fall_ms"], 1800)
            self.assertIn(mode, format_action_brief(result))
        for mode in ("climb", "drop"):
            result = validate_action({"k": "climb_control", "mode": mode, "ms": 99999, "keys": ["W", "alt"]})
            self.assertEqual(result["duration_ms"], 3000)
            self.assertEqual(result["keys"], ["w"])
            self.assertIn(mode, format_action_brief(result))
        for kind in ("glide_cancel_land", "climb_control"):
            with self.assertRaises(ValueError):
                validate_action({"k": kind, "mode": "unsupported"})

    def test_fold_reopen_two_falling_witnesses_then_short_space(self):
        act, _ = self.actuator([posture("falling"), posture("falling")])
        result = act.execute({"k": "glide_cancel_land", "mode": "fold_reopen"})
        self.assertTrue(result["reopened"])
        self.assertEqual(len(self.downs("space")), 2)
        self.assert_released()

    def test_fold_reopen_never_reopens_if_latest_frame_already_gliding(self):
        act, _ = self.actuator([posture("falling"), posture("gliding_voluntary")])
        result = act.execute({"k": "glide_cancel_land", "mode": "fold_reopen", "fall_ms": 150})
        self.assertFalse(result["reopened"])
        self.assertEqual(len(self.downs("space")), 1)
        self.assert_released()

    def test_fold_reopen_ground_does_not_send_reopen(self):
        act, _ = self.actuator([posture("on_ground")])
        result = act.execute({"k": "glide_cancel_land", "mode": "fold_reopen"})
        self.assertFalse(result["reopened"])
        self.assertEqual(len(self.downs("space")), 1)

    def test_plunge_short_lmb_and_drop_short_x(self):
        act, _ = self.actuator([posture("climbing")])
        act.execute({"k": "glide_cancel_land", "mode": "plunge"})
        self.assertEqual(len(self.downs("left", "mouse")), 1)
        act.execute({"k": "climb_control", "mode": "drop"})
        self.assertEqual(len(self.downs("x")), 1)
        mouse_up = [e[0] for e in self.events if e[1:] == ("mouse", "left", False)][0]
        x_up = [e[0] for e in self.events if e[1:] == ("key", "x", False)][0]
        self.assertAlmostEqual(mouse_up - self.downs("left", "mouse")[0][0], .055)
        self.assertAlmostEqual(x_up - self.downs("x")[0][0], .08)
        self.assert_released()

    def test_climb_stops_w_immediately_on_reaching_ground(self):
        act, feed = self.actuator([posture("climbing"), posture("on_ground")])
        result = act.execute({"k": "climb_control", "mode": "climb", "ms": 3000})
        self.assertTrue(result["ok"])
        self.assertEqual(feed.index, 2)
        self.assertLess(self.clock.now - 100, .2)
        self.assert_released()

    def test_explicit_plunge_on_confirmed_glide_marks_guard_and_prevents_reopen(self):
        act, _ = self.actuator([posture("gliding_voluntary")], live_reflex=True,
                               reflex_states=[posture("gliding_voluntary"), posture("falling")])
        result = act.execute({"k": "glide_cancel_land", "mode": "plunge"})
        self.assertTrue(result["ok"])
        self.assertEqual(len(self.downs("left", "mouse")), 1)
        self.assertTrue(act.reflex_guard._plunging)
        wait = act.execute({"k": "wait", "ms": 1000})
        self.assertNotIn("reflex_event", wait)
        self.assertEqual(self.downs("space"), [])
        self.assert_released()

    def test_rejected_plunge_does_not_poison_falling_auto_deploy(self):
        for initial in ("falling", "on_ground"):
            with self.subTest(initial=initial):
                self.clock = FakeClock()
                self.events.clear()
                self.coord = self.make_coordinator()
                act, _ = self.actuator([posture(initial)], live_reflex=True,
                                       reflex_states=[posture(initial)])
                self.addCleanup(act.close)
                result = act.execute({"k": "glide_cancel_land", "mode": "plunge"})
                self.assertFalse(result["ok"])
                self.assertEqual(result["reason"], "glide_cancel_requires_confirmed_gliding")
                self.assertEqual(self.downs("left", "mouse"), [])
                self.assertFalse(act.reflex_guard._plunging)
                feed = act.reflex_guard.capture_frame
                feed.states = [posture("falling")]
                feed.index = 0
                resumed = act.execute({"k": "wait", "ms": 1000})
                self.assertEqual(resumed["reflex_event"], "auto_deploy_glider_pending")
                self.assertEqual(len(self.downs("space")), 1)
                self.assertFalse(act.reflex_guard._plunging)
                self.assert_released()

    def test_jump_marks_shared_context_as_active_not_environmental_takeoff(self):
        self.enterContext(patch("uga.player_state.time.monotonic", side_effect=self.clock))
        self.enterContext(patch("uga.player_state._flight_signals", return_value={}))
        self.enterContext(patch("uga.qwen4_agent.time", SimpleNamespace(monotonic=self.clock, sleep=self.clock.sleep)))
        context = PlayerStateContext()
        seen = []
        images = StateFeed([{"image": hud_image("on_ground")}] * 2 + [{"image": hud_image("gliding")}])
        self.enterContext(patch("uga.qwen4_agent.capture_window", side_effect=lambda _: images()["image"]))

        def classify(frame):
            state = detect_player_state(frame, hud={"hp_bar_present": True}, context=context, fast_mode=True)
            seen.append(state)
            return state

        guard = AirborneReflexGuard(lambda: images()["image"], classify, self.coord,
                                   clock=self.clock, sleep=self.clock.sleep)
        # Production jump_glide also observes; use the same real state classifier.
        self.enterContext(patch("uga.qwen4_agent.detect_player_state", side_effect=lambda frame, **_: classify(frame)))
        desktop = Mock()
        desktop.is_active.return_value = True
        act = GameActuator(object(), desktop=desktop, ledge_guard=False,
                           input_coordinator=self.coord, reflex_guard=guard)
        result = act.execute({"k": "jump_glide", "ms": 300})
        self.assertNotEqual(result.get("reflex_event"), "forced_launch_gliding")
        self.assertFalse(any(s.get("forced_launch") for s in seen))


class OverlapTests(OfflineCase):
    def test_invalidate_pipeline_discards_even_already_completed_prefetch(self):
        pipe = AsyncPipeline(lambda *a, **k: ({"action": {"kind": "wait"}}, 0))
        try:
            pipe.submit(object(), objective="offline", history=[], hud={})
            self.assertTrue(pipe.has_pending())
            pipe.invalidate_pending()
            self.assertFalse(pipe.has_pending())
            self.assertIsNone(pipe.consume())
        finally:
            pipe.close()

    def test_run_loop_invalidates_overlap_and_decides_again_after_reflex(self):
        image = Image.new("RGB", (64, 36))
        brain = Mock()
        brain.config.public.return_value = {"model": "offline"}
        brain.route_controller = None
        brain.decide.side_effect = [
            ({"state": "world", "action": {"kind": "walk", "mode": "long", "keys": ["w"], "duration_ms": 1000}}, 1),
            ({"state": "world", "action": {"kind": "wait", "ms": 100}}, 1),
        ]
        pending = [False]
        pipe = Mock()
        pipe.has_pending.side_effect = lambda: pending[0]
        pipe.submit.side_effect = lambda *a, **k: pending.__setitem__(0, True)
        pipe.invalidate_pending.side_effect = lambda: pending.__setitem__(0, False)
        actuator = Mock()
        actuator.ensure_foreground.return_value = True

        def execute(_action, **kwargs):
            callback = kwargs.get("on_overlap_trigger")
            if callback:
                callback()
                return {"ok": True, "reflex_event": "forced_launch_gliding", "forced_launch": True}
            return {"ok": True}

        actuator.execute.side_effect = execute
        with tempfile.TemporaryDirectory() as folder, \
             patch("uga.qwen4_agent.ProviderConfig.from_settings"), \
             patch("uga.qwen4_agent.Qwen4Brain", return_value=brain), \
             patch("uga.qwen4_agent.GameActuator", return_value=actuator), \
             patch("uga.qwen4_agent.AsyncPipeline", return_value=pipe), \
             patch("uga.qwen4_agent.ControllerLease", return_value=nullcontext()), \
             patch("uga.qwen4_agent.query_kb_context", return_value=""), \
             patch("uga.qwen4_agent.capture_window", return_value=image), \
             patch("uga.qwen4_agent.inspect_hud", return_value={"hp_bar_present": True}):
            report = run_qwen4_loop(object(), "offline", max_steps=2, execute=True,
                                    async_overlap=True, settle_s=0, output_dir=Path(folder))
        self.assertEqual(report["stop_reason"], "max_steps")
        pipe.submit.assert_called_once()
        pipe.invalidate_pending.assert_called_once()
        pipe.consume.assert_not_called()
        self.assertEqual(brain.decide.call_count, 2)
        self.assertFalse(report["steps"][1]["prefetched"])
        self.assertEqual(report["steps"][0]["reflex_event"], "forced_launch_gliding")


class ReviewPreemptionTests(OfflineCase):
    def preempt_after_key(self, act, first_key):
        original = act._key_down

        def inject(key):
            original(key)
            if key == first_key:
                fast = self.coord.preempt("reflex", "forced_launch_gliding")
                self.coord.finish(fast)

        return patch.object(act, "_key_down", side_effect=inject)

    def test_multikey_walk_preempt_between_w_and_a_sends_no_later_input(self):
        act, _ = self.actuator([posture("on_ground")])
        with patch.object(self.coord, "begin", wraps=self.coord.begin) as begin, \
             self.preempt_after_key(act, "w"):
            result = act.execute({"k": "walk", "keys": ["w", "a"], "mode": "short"})
        self.assertEqual(result.get("reflex_event"), "forced_launch_gliding")
        self.assertEqual(len(self.downs("w")), 1)
        self.assertEqual(self.downs("a"), [])
        begin.assert_called_once_with("slow")
        self.assert_released()

    def test_glide_preempt_before_yaw_blocks_mouse_move_and_macro_resume(self):
        act, _ = self.actuator([posture("gliding_voluntary")])
        with patch("uga.windows_input.move_mouse", return_value=True) as move, \
             patch.object(self.coord, "begin", wraps=self.coord.begin) as begin, \
             self.preempt_after_key(act, "w"):
            result = act.execute({"k": "glide_steer", "keys": ["w"], "dx": 100, "ms": 300})
        self.assertEqual(result.get("reflex_event"), "forced_launch_gliding")
        move.assert_not_called()
        begin.assert_called_once_with("slow")
        self.assert_released()

    def test_drag_preempt_after_first_cursor_place_blocks_lmb_and_later_moves(self):
        act, _ = self.actuator([posture("on_ground")])
        placements = []

        def place(*args):
            placements.append(args)
            fast = self.coord.preempt("reflex", "forced_launch_gliding")
            self.coord.finish(fast)
            return (10, 20)

        act.desktop.place_cursor_at_client.side_effect = place
        result = act.execute({"k": "drag_client", "x1": .2, "y1": .3, "x2": .4, "y2": .5})
        self.assertEqual(result.get("reflex_event"), "forced_launch_gliding")
        self.assertEqual(len(placements), 1)
        self.assertEqual(self.downs("left", "mouse"), [])
        self.assert_released()


class ReviewPrimitiveStateGateTests(OfflineCase):
    def test_route_glide_cancel_fail_closed_matrix_both_modes(self):
        illegal = ("on_ground", "climbing", "falling", "ui_or_cutscene", "map",
                   "dialog_or_confirm", "device_aim")
        for name in illegal + ("gliding_voluntary", "gliding_forced"):
            for mode in ("fold_reopen", "plunge"):
                with self.subTest(state=name, mode=mode):
                    route = VideoGuideRouteController(steps_path="missing-phase4-review.jsonl")
                    action = {"kind": "glide_cancel_land", "mode": mode}
                    result, reason = route.enforce_decision(action, pstate=posture(name), ground_safety=None)
                    if name in illegal:
                        self.assertEqual(result["kind"], "wait")
                        self.assertTrue(reason)
                    else:
                        self.assertEqual(result, action)
                        self.assertIsNone(reason)

    def test_route_climb_control_only_allows_confirmed_climbing(self):
        for name in ("on_ground", "gliding_forced", "ui_or_cutscene", "device_aim", "map",
                     "dialog_or_confirm", "falling", "climbing"):
            for mode in ("climb", "drop"):
                with self.subTest(state=name, mode=mode):
                    route = VideoGuideRouteController(steps_path="missing-phase4-review.jsonl")
                    action = {"kind": "climb_control", "mode": mode}
                    result, reason = route.enforce_decision(action, pstate=posture(name), ground_safety=None)
                    if name == "climbing":
                        self.assertEqual(result, action)
                        self.assertIsNone(reason)
                    else:
                        self.assertEqual(result["kind"], "wait")
                        self.assertTrue(reason)

    def test_executor_rejects_illegal_realtime_states_without_any_key_or_button_down(self):
        matrices = (
            ("glide_cancel_land", ("fold_reopen", "plunge"),
             ("on_ground", "climbing", "falling", "ui_or_cutscene", "map", "dialog_or_confirm", "device_aim")),
            ("climb_control", ("climb", "drop"),
             ("on_ground", "gliding_forced", "ui_or_cutscene", "device_aim", "map", "dialog_or_confirm")),
        )
        act, _ = self.actuator([posture("on_ground")])
        for kind, modes, states in matrices:
            for mode in modes:
                for name in states:
                    with self.subTest(kind=kind, mode=mode, state=name):
                        self.events.clear()
                        act.state_classifier = Mock(return_value=posture(name))
                        result = act.execute({"k": kind, "mode": mode})
                        self.assertFalse(result["ok"])
                        self.assertIn("requires_confirmed", result["reason"])
                        act.state_classifier.assert_called_once()
                        self.assertFalse(any(e[3] for e in self.events))
                        self.assert_released()

    def test_executor_real_reflex_sample_rejects_illegal_state(self):
        act, _ = self.actuator([posture("on_ground")], live_reflex=True,
                               reflex_states=[posture("on_ground")])
        result = act.execute({"k": "glide_cancel_land", "mode": "fold_reopen"})
        self.assertFalse(result["ok"])
        self.assertEqual(self.downs("space"), [])
        self.assert_released()

    def test_executor_legal_gliding_and_climbing_still_allow_new_primitives(self):
        act, _ = self.actuator([posture("on_ground")])
        for name in ("gliding_voluntary", "gliding_forced"):
            with self.subTest(state=name):
                act.state_classifier = lambda _frame, state=name: posture(state)
                before = len(self.downs("left", "mouse"))
                result = act.execute({"k": "glide_cancel_land", "mode": "plunge"})
                self.assertTrue(result["ok"])
                self.assertEqual(len(self.downs("left", "mouse")), before + 1)
        act.state_classifier = lambda _frame: posture("climbing")
        result = act.execute({"k": "climb_control", "mode": "drop"})
        self.assertTrue(result["ok"])
        self.assertEqual(len(self.downs("x")), 1)
        self.assert_released()


class ReviewBackgroundMonitorTests(OfflineCase):
    def handoff(self, initial="forced"):
        """Start the real daemon, with a queue controlling only its frame-period waits."""
        step_requests = Queue()
        waiting = threading.Event()
        stopped_by_test = threading.Event()
        forced = posture("gliding_forced", forced_launch=True)
        states = [posture("falling") if initial == "pending" else forced]
        seen = []

        def sleep(seconds):
            if seconds < .06:  # 55ms key pulses must not need an external step.
                self.clock.sleep(seconds)
                return
            waiting.set()
            request = step_requests.get(timeout=2)
            waiting.clear()
            if stopped_by_test.is_set():
                return
            states[0] = request
            self.clock.sleep(seconds + .000001)

        guard = AirborneReflexGuard(lambda: dict(states[0]), lambda frame: frame, self.coord,
                                   clock=self.clock, sleep=sleep,
                                   on_event=lambda event: seen.append(event["reflex_event"]))
        desktop = Mock()
        desktop.is_active.return_value = True
        act = GameActuator(object(), desktop=desktop, ledge_guard=False,
                           input_coordinator=self.coord, reflex_guard=guard)
        self.coord._guard = act.guard
        self.enterContext(patch("uga.qwen4_agent.time", SimpleNamespace(monotonic=self.clock, sleep=self.clock.sleep)))
        result = act.execute({"k": "walk", "mode": "long"})
        self.assertEqual(result.get("reflex_event"),
                         "auto_deploy_glider_pending" if initial == "pending" else "forced_launch_gliding")
        thread = guard._monitor_thread
        self.assertIsNotNone(thread)

        def cleanup():
            stopped_by_test.set()
            guard._monitor_stop.set()
            step_requests.put(forced)
            thread.join(2)
            guard.stop_background_monitor()
            self.assertFalse(thread.is_alive(), "test-created reflex thread leaked")

        self.addCleanup(cleanup)
        self.assertTrue(waiting.wait(1), "background monitor did not wait for another frame")
        return act, guard, thread, step_requests, waiting, seen

    def step(self, requests, waiting, state):
        self.assertTrue(waiting.wait(1), "background monitor is not waiting")
        waiting.clear()
        requests.put(state)
        self.assertTrue(waiting.wait(1), "background monitor did not process the frame")

    def test_forced_handoff_monitors_low_stamina_and_landing_during_slow_wait(self):
        act, guard, thread, requests, waiting, seen = self.handoff()
        self.step(requests, waiting, posture("gliding_voluntary", stamina_level="critical"))
        self.assertIn("low_stamina_emergency", seen)
        self.assertEqual(len(self.downs("left", "mouse")), 1)
        self.step(requests, waiting, posture("on_ground"))
        requests.put(posture("on_ground"))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIn("landed_early", seen)
        self.assert_released()
        act.close()

    def test_forced_handoff_reopens_after_three_falls_without_another_slow_action(self):
        act, guard, thread, requests, waiting, seen = self.handoff()
        for _ in range(3):
            self.step(requests, waiting, posture("falling"))
        self.assertIn("auto_deploy_glider_pending", seen)
        self.assertEqual(len(self.downs("space")), 1)
        self.step(requests, waiting, posture("gliding_voluntary"))
        self.assertIn("auto_deploy_glider", seen)
        self.assertTrue(thread.is_alive())
        self.assert_released()

    def stop_during_wait(self, act, thread, requests, operation):
        # Wake the queue-blocked injected sleeper only after production requests stop.
        complete = threading.Event()
        original = act.reflex_guard.stop_background_monitor

        def stop(*args, **kwargs):
            act.reflex_guard._monitor_stop.set()
            requests.put(posture("gliding_voluntary"))
            result = original(*args, **kwargs)
            complete.set()
            return result

        with patch.object(act.reflex_guard, "stop_background_monitor", side_effect=stop):
            result = operation()
        self.assertTrue(complete.is_set())
        self.assertFalse(thread.is_alive())
        return result

    def test_next_action_stops_background_monitor_before_new_input_lease(self):
        act, guard, thread, requests, waiting, seen = self.handoff()
        before = len(seen)
        result = self.stop_during_wait(act, thread, requests, lambda: act.execute({"k": "wait", "ms": 100}))
        self.assertTrue(result["ok"])
        self.assertEqual(len(seen), before)
        self.assertIsNone(guard._monitor_thread)
        self.assert_released()

    def test_close_stops_background_monitor_without_residual_thread(self):
        act, guard, thread, requests, waiting, seen = self.handoff()
        self.stop_during_wait(act, thread, requests, act.close)
        self.assertIsNone(guard._monitor_thread)
        self.assertTrue(guard._monitor_stop.is_set())
        self.assert_released()

    def test_f8_and_focus_loss_stop_background_and_release_all_input(self):
        for reason in ("cancelled_f8", "target_not_foreground"):
            with self.subTest(reason=reason):
                self.coord = self.make_coordinator()
                act, guard, thread, requests, waiting, seen = self.handoff()
                self.coord.press("w", self.coord.begin())
                act.desktop.is_active.return_value = reason != "target_not_foreground"
                with patch("uga.qwen4_agent.async_key_held", return_value=reason == "cancelled_f8"):
                    requests.put(posture("gliding_voluntary"))
                    thread.join(1)
                self.assertFalse(thread.is_alive())
                self.assert_released()
                with self.assertRaisesRegex(RuntimeError, reason):
                    self.coord.begin()
                act.close()


    def test_pending_monitor_promotes_to_airborne_then_handles_low_stamina_and_landing(self):
        act, guard, thread, requests, waiting, seen = self.handoff(initial="pending")
        self.assertEqual(guard._monitor_mode, "pending")
        self.step(requests, waiting, posture("gliding_voluntary"))
        self.assertIn("auto_deploy_glider", seen)
        self.assertFalse(guard.deployment_pending)
        self.assertEqual(guard._monitor_mode, "airborne")
        self.assertTrue(thread.is_alive())
        self.step(requests, waiting, posture("gliding_voluntary", stamina_level="critical"))
        self.assertIn("low_stamina_emergency", seen)
        self.assertEqual(len(self.downs("left", "mouse")), 1)
        self.step(requests, waiting, posture("on_ground"))
        requests.put(posture("on_ground"))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIn("landed_early", seen)
        self.assert_released()
        act.close()

    def test_pending_success_keeps_monitor_for_second_fall_during_slow_wait(self):
        act, guard, thread, requests, waiting, seen = self.handoff(initial="pending")
        self.step(requests, waiting, posture("gliding_voluntary"))
        self.assertEqual(guard._monitor_mode, "airborne")
        for _ in range(3):
            self.step(requests, waiting, posture("falling"))
        self.assertEqual(seen.count("auto_deploy_glider_pending"), 2)
        self.assertEqual(len(self.downs("space")), 2)
        self.assertTrue(thread.is_alive())
        self.step(requests, waiting, posture("gliding_voluntary"))
        self.assertEqual(seen.count("auto_deploy_glider"), 2)
        self.assert_released()

    def test_pending_retry_limit_keeps_monitor_alive_for_delayed_wings_and_landing(self):
        act, guard, thread, requests, waiting, seen = self.handoff(initial="pending")
        self.assertEqual(guard._monitor_mode, "pending")
        self.assertEqual(len(self.downs("space")), 1)
        for _ in range(18):
            self.step(requests, waiting, posture("falling"))
            if len(self.downs("space")) == 3:
                break
        self.assertEqual(len(self.downs("space")), 3)
        self.assertEqual(guard._attempts, guard.max_deploy_attempts)
        self.assertTrue(guard.deployment_pending)
        self.assertTrue(thread.is_alive(), "retry exhaustion must not stop observation")
        for _ in range(5):
            self.step(requests, waiting, posture("falling"))
        self.assertEqual(len(self.downs("space")), 3, "retry limit must prevent a fourth pulse")
        self.assertTrue(thread.is_alive())
        self.step(requests, waiting, posture("gliding_voluntary"))
        self.assertIn("auto_deploy_glider", seen)
        self.assertEqual(guard._monitor_mode, "airborne")
        self.assertFalse(guard.deployment_pending)
        self.assertTrue(thread.is_alive())
        self.step(requests, waiting, posture("gliding_voluntary", stamina_level="critical"))
        self.assertIn("low_stamina_emergency", seen)
        self.assertEqual(len(self.downs("left", "mouse")), 1)
        self.assertEqual(len(self.downs("space")), 3)
        self.step(requests, waiting, posture("on_ground"))
        requests.put(posture("on_ground"))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIn("landed_early", seen)
        self.assert_released()
        act.close()
        self.assertIsNone(guard._monitor_thread)

    def test_stopped_but_blocked_worker_prevents_replacement_and_new_token_is_independent(self):
        act, guard, old_thread, requests, waiting, seen = self.handoff()
        old_token = guard._monitor_token
        before = list(seen)
        self.assertFalse(guard.stop_background_monitor())
        self.assertTrue(old_thread.is_alive())
        self.assertTrue(old_token.is_set())
        with patch("uga.airborne_reflex.threading.Thread", wraps=threading.Thread) as factory:
            guard.start_background_monitor(mode="airborne")
            factory.assert_not_called()
        self.assertIs(guard._monitor_thread, old_thread)
        self.assertIs(guard._monitor_token, old_token)
        self.assertTrue(old_token.is_set(), "restart must not clear the old worker stop token")
        requests.put(posture("gliding_voluntary"))
        old_thread.join(1)
        self.assertFalse(old_thread.is_alive())
        self.assertEqual(seen, before, "old worker must not tick after its stop request")
        self.assertTrue(guard.stop_background_monitor())
        self.assertIsNone(guard._monitor_thread)
        waiting.clear()
        guard.start_background_monitor(mode="airborne")
        new_thread = guard._monitor_thread

        def cleanup_new():
            guard._monitor_stop.set()
            requests.put(posture("gliding_voluntary"))
            new_thread.join(2)
            guard.stop_background_monitor()
            self.assertFalse(new_thread.is_alive())

        self.addCleanup(cleanup_new)
        self.assertIsNot(new_thread, old_thread)
        self.assertIsNot(guard._monitor_token, old_token)
        self.assertTrue(old_token.is_set())
        self.assertTrue(waiting.wait(1))
        self.assertTrue(new_thread.is_alive())
        self.stop_during_wait(act, new_thread, requests, act.close)
        self.assertIsNone(guard._monitor_thread)
        self.assert_released()


class ReviewPhysicalStateSampleTests(OfflineCase):
    def test_flight_hud_template_output_participates_in_physical_state_decision(self):
        image = hud_image("on_ground")
        cases = ((True, False, "gliding_voluntary"), (False, True, "climbing"),
                 (False, False, "on_ground"))
        for gliding, climbing, expected in cases:
            with self.subTest(expected=expected):
                flight = {"person": .95, "space": .96, "climb_x": .95 if climbing else .2,
                          "gliding": gliding, "climbing": climbing, "stamina_visible": False}
                with patch("uga.follow_flight.flight_hud", return_value=flight) as classifier:
                    result = detect_player_state(image, hud={"hp_bar_present": True}, fast_mode=True)
                self.assertTrue(classifier.called)
                self.assertEqual(result["physical_state"], expected)
                self.assertEqual(result["signals"]["flight_gliding"], gliding)
                self.assertEqual(result["signals"]["flight_climbing"], climbing)

    def sample(self, relative, expected):
        path = Path(__file__).resolve().parents[1] / relative
        if not path.is_file():
            self.skipTest("archived sample unavailable: " + relative)
        with Image.open(path) as source:
            result = detect_player_state(source.convert("RGB"), fast_mode=True)
        self.assertEqual(result["physical_state"], expected, f"{relative}: {result}")
        self.assertEqual(result["state"], expected)

    def test_build_preview_existing_placement_sample(self):
        self.sample("artifacts/follow-validation-20261210/placement-still/still-qa4v32l4/4.jpg", "build_mode")

    def test_build_preview_existing_survey_sample(self):
        self.sample("artifacts/follow-validation-20261210/surveys/scan-4hbhnv5w/02.jpg", "build_mode")

    def test_combat_existing_enemy_health_bar_sample(self):
        self.sample("artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/current_1055000.jpg", "combat_active")

    def test_existing_ground_sample_not_misclassified_as_build_or_combat(self):
        self.sample("artifacts/follow-validation-20261210/setup/pose-7ts7dhh7/after.jpg", "on_ground")

    def test_synthetic_dialog_confirm_is_distinct_from_black_cutscene(self):
        rgb = np.zeros((720, 1280, 3), np.uint8)
        rgb[510:610, 350:950] = 235
        with patch("uga.player_state.is_map_open", return_value={"open": False}):
            dialog = detect_player_state(Image.fromarray(rgb), hud={"hp_bar_present": False}, fast_mode=False)
            cutscene = detect_player_state(Image.new("RGB", (1280, 720)), hud={"hp_bar_present": False}, fast_mode=False)
        self.assertEqual(dialog["physical_state"], "dialog_or_confirm")
        self.assertEqual(dialog["state"], "ui_or_cutscene")
        self.assertEqual(cutscene["physical_state"], "ui_or_cutscene")


class ReviewReportSerializationTests(OfflineCase):
    def test_real_pil_reflex_event_survives_execute_and_json_cleanup(self):
        from uga.qwen4_agent import _json_safe
        image = Image.new("RGB", (64, 36), "blue")
        event = {"reflex_event": "forced_launch_gliding", "forced_launch": True, "latest_frame": image}
        act, _ = self.actuator([posture("on_ground")])
        act.reflex_guard = SimpleNamespace(tick=lambda: event)
        result = act.execute({"k": "walk", "mode": "long"})
        self.assertIs(result["latest_frame"], image)
        serialized = json.loads(json.dumps(_json_safe({"exec_result": result})))
        self.assertTrue(serialized["exec_result"]["has_latest_frame"])
        self.assertNotIn("latest_frame", serialized["exec_result"])
        self.assertTrue(serialized["exec_result"]["forced_launch"])

    def test_step_report_events_and_report_file_serialize_real_pil_reflex_frame(self):
        image = Image.new("RGB", (64, 36), "blue")
        brain = Mock()
        brain.config.public.return_value = {"model": "offline"}
        brain.route_controller = None
        brain.decide.return_value = ({"state": "world", "action": {"kind": "walk", "mode": "long"}}, 1)
        actuator = Mock()
        actuator.ensure_foreground.return_value = True
        actuator.execute.return_value = {"ok": True, "reflex_event": "forced_launch_gliding",
                                         "forced_launch": True, "latest_frame": image}
        with tempfile.TemporaryDirectory() as folder, \
             patch("uga.qwen4_agent.ProviderConfig.from_settings"), \
             patch("uga.qwen4_agent.Qwen4Brain", return_value=brain), \
             patch("uga.qwen4_agent.GameActuator", return_value=actuator), \
             patch("uga.qwen4_agent.ControllerLease", return_value=nullcontext()), \
             patch("uga.qwen4_agent.query_kb_context", return_value=""), \
             patch("uga.qwen4_agent.capture_window", return_value=image), \
             patch("uga.qwen4_agent.inspect_hud", return_value={"hp_bar_present": True}):
            report = run_qwen4_loop(object(), "offline", max_steps=1, execute=True, async_overlap=False,
                                    settle_s=0, output_dir=Path(folder))
            json.dumps(report)
            reports = list(Path(folder).rglob("report.json"))
            events = list(Path(folder).rglob("events.jsonl"))
            self.assertEqual(len(reports), 1)
            self.assertEqual(len(events), 1)
            persisted = json.loads(reports[0].read_text(encoding="utf-8"))
            event = json.loads(events[0].read_text(encoding="utf-8").strip())
        self.assertEqual(report["stop_reason"], "max_steps")
        for row in (report["steps"][0], persisted["steps"][0], event):
            self.assertTrue(row["exec_result"]["has_latest_frame"])
            self.assertNotIn("latest_frame", row["exec_result"])
            self.assertTrue(row["forced_launch"])
        actuator.close.assert_called_once()


class ReviewLandingDecisionTests(OfflineCase):
    def test_confirmed_landing_rejects_stale_glide_steer_without_w_down(self):
        act, _ = self.actuator([posture("on_ground")], live_reflex=True,
                               reflex_states=[posture("gliding_voluntary"), posture("on_ground"),
                                              posture("on_ground")])
        guard = act.reflex_guard
        self.assertIsNone(self.tick(guard))
        self.assertIsNone(self.tick(guard))
        landed = self.tick(guard)
        self.assertEqual(landed["reflex_event"], "landed_early")
        self.assertGreater(act.get_scene_epoch(), 0)
        self.events.clear()
        result = act.execute({"k": "glide_steer", "ms": 1000, "keys": ["w"]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "glide_steer_requires_confirmed_gliding")
        self.assertEqual(self.downs("w"), [])
        self.assert_released()

    def test_inflight_decision_invalidated_on_landing_or_takeover_uses_event_frame(self):
        for event_name in ("landed_early", "forced_launch_gliding"):
            with self.subTest(event=event_name):
                stale_image = Image.new("RGB", (64, 36), "blue")
                fresh_image = Image.new("RGB", (64, 36), "green")
                current = [posture("gliding_voluntary")]
                guard = AirborneReflexGuard(lambda: fresh_image, lambda _: dict(current[0]), self.coord,
                                           clock=self.clock, sleep=self.clock.sleep)
                if event_name == "landed_early":
                    self.tick(guard)
                epoch_before = guard.scene_epoch
                actuator = Mock()
                actuator.get_scene_epoch.side_effect = lambda: guard.scene_epoch
                actuator.consume_scene_event.side_effect = guard.consume_scene_event
                actuator.ensure_foreground.return_value = True
                actuator.execute.return_value = {"ok": True}
                brain = Mock()
                brain.route_controller = None
                brain.config.public.return_value = {"model": "offline"}
                stale = {"kind": "glide_steer", "keys": ["w"], "duration_ms": 1000, "dx": 0}
                fresh = {"kind": "wait", "ms": 100}

                def decide(image, **kwargs):
                    if brain.decide.call_count == 1:
                        self.assertIs(image, stale_image)
                        current[0] = posture("on_ground") if event_name == "landed_early" else posture("gliding_forced")
                        event = self.tick(guard)
                        if event_name == "landed_early":
                            self.assertIsNone(event)
                            event = self.tick(guard)
                        self.assertEqual(event["reflex_event"], event_name)
                        return {"state": "world", "action": stale}, 1
                    self.assertIs(image, fresh_image)
                    return {"state": "world", "action": fresh}, 1

                brain.decide.side_effect = decide
                with tempfile.TemporaryDirectory() as folder, \
                     patch("uga.qwen4_agent.ProviderConfig.from_settings"), \
                     patch("uga.qwen4_agent.Qwen4Brain", return_value=brain), \
                     patch("uga.qwen4_agent.GameActuator", return_value=actuator), \
                     patch("uga.qwen4_agent.ControllerLease", return_value=nullcontext()), \
                     patch("uga.qwen4_agent.query_kb_context", return_value=""), \
                     patch("uga.qwen4_agent.capture_window", return_value=stale_image), \
                     patch("uga.qwen4_agent.inspect_hud", return_value={"hp_bar_present": True}):
                    report = run_qwen4_loop(object(), "offline", max_steps=1, execute=True,
                                            async_overlap=False, settle_s=0, output_dir=Path(folder))
                self.assertGreater(guard.scene_epoch, epoch_before)
                self.assertEqual(brain.decide.call_count, 2)
                actuator.execute.assert_called_once()
                self.assertEqual(actuator.execute.call_args.args[0], fresh)
                self.assertEqual(report["steps"][0]["decision"]["action"], fresh)
                self.assertEqual(report["stop_reason"], "max_steps")

    def test_scene_change_during_retry_reinference_never_executes_second_stale_decision(self):
        initial_image = Image.new("RGB", (64, 36), "blue")
        first_event_image = Image.new("RGB", (64, 36), "green")
        second_event_image = Image.new("RGB", (64, 36), "red")
        after_image = Image.new("RGB", (64, 36), "white")
        epoch = [0]
        pending_event = [None]
        def consume_event():
            event = pending_event[0]
            pending_event[0] = None
            return event

        actuator = Mock()
        actuator.get_scene_epoch.side_effect = lambda: epoch[0]
        actuator.consume_scene_event.side_effect = consume_event
        actuator.ensure_foreground.return_value = True
        actuator.execute.return_value = {"ok": True}

        brain = Mock()
        brain.route_controller = None
        brain.config.public.return_value = {"model": "offline"}
        stale_first = {"state": "glide", "action": {"kind": "glide_steer", "keys": ["w"],
                                                        "duration_ms": 1000, "dx": 0}}
        stale_second = {"state": "world", "action": {"kind": "walk", "mode": "short"}}
        fresh_final = {"state": "world", "action": {"kind": "wait", "ms": 100}}
        calls = []

        def decide(image, **kwargs):
            calls.append(image)
            if len(calls) == 1:
                self.assertIs(image, initial_image)
                epoch[0] = 1
                pending_event[0] = {"reflex_event": "landed_early", "latest_frame": first_event_image}
                return stale_first, 1
            if len(calls) == 2:
                self.assertIs(image, first_event_image)
                # A second state transition lands while the retry inference is in flight.
                epoch[0] = 2
                pending_event[0] = {"reflex_event": "forced_launch_gliding", "latest_frame": second_event_image}
                return stale_second, 1
            self.assertIs(image, second_event_image)
            return fresh_final, 1

        brain.decide.side_effect = decide
        images = iter((initial_image, second_event_image, after_image))
        with tempfile.TemporaryDirectory() as folder, \
             patch("uga.qwen4_agent.ProviderConfig.from_settings"), \
             patch("uga.qwen4_agent.Qwen4Brain", return_value=brain), \
             patch("uga.qwen4_agent.GameActuator", return_value=actuator), \
             patch("uga.qwen4_agent.ControllerLease", return_value=nullcontext()), \
             patch("uga.qwen4_agent.query_kb_context", return_value=""), \
             patch("uga.qwen4_agent.capture_window", side_effect=lambda *_: next(images)), \
             patch("uga.qwen4_agent.inspect_hud", return_value={"hp_bar_present": True}):
            report = run_qwen4_loop(object(), "offline", max_steps=2, execute=True,
                                    async_overlap=False, settle_s=0, output_dir=Path(folder))

        self.assertEqual(epoch[0], 2)
        self.assertEqual(len(calls), 3)
        actuator.consume_scene_event.assert_called()
        actuator.execute.assert_called_once()
        self.assertEqual(actuator.execute.call_args.args[0], fresh_final["action"])
        self.assertNotEqual(actuator.execute.call_args.args[0], stale_second["action"])
        self.assertEqual(len(report["steps"]), 1)
        self.assertEqual(report["steps"][0]["decision"]["action"], fresh_final["action"])
        self.assertEqual(report["stop_reason"], "max_steps")
