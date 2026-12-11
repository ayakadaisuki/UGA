"""Offline tests for the bounded visual follow motor (no desktop/game input)."""
from __future__ import annotations

from pathlib import Path
import threading
import time
import unittest

from uga.follow_motor import LocalMotionController, SeedPatchTracker

ROOT = Path(__file__).resolve().parents[1]


class FakeDriver:
    def __init__(self):
        self.active = True
        self.stop = False
        self.events = []
        self.held = set()

    def press(self, key):
        self.events.append(("down", key, time.monotonic()))
        self.held.add(key)

    def release(self, key):
        self.events.append(("up", key, time.monotonic()))
        self.held.discard(key)

    def release_all(self):
        self.events.append(("release_all", tuple(sorted(self.held)), time.monotonic()))
        self.held.clear()

    def is_target_active(self):
        return self.active

    def stop_requested(self):
        return self.stop


class HoldAdapter:
    supports_hold = True

    def __init__(self):
        self.active = False
        self.events = []

    def start(self, direction):
        self.active = True
        self.events.append(("start", direction))

    def stop(self):
        self.active = False
        self.events.append(("stop",))

    def is_active(self):
        return self.active


class FollowMotorTests(unittest.TestCase):
    def make(self, driver=None, **kwargs):
        options = dict(watchdog_poll_s=.005, callback_timeout_s=.05)
        options.update(kwargs)
        return LocalMotionController(driver or FakeDriver(), **options)

    def test_prompt_is_checked_before_first_key_down(self):
        d = FakeDriver(); c = self.make(d)
        result = c.approach({}, (.5, .5), capture=lambda: {}, prompt=lambda _f: True,
                            duration_ms=200)
        self.assertEqual(result["reason"], "prompt")
        self.assertEqual(d.events, [])

    def test_current_frame_tracker_and_prompt_stop_release(self):
        d = FakeDriver(); c = self.make(d)
        count = 0
        def capture():
            nonlocal count
            count += 1
            return {"follow_target": {"point": (.52, .5) if count == 1 else (.53, .5),
                                      "confidence": .9, "prompt": count > 1}}
        result = c.approach({}, (.5, .5), capture=capture,
                            prompt=lambda f: f.get("follow_target", {}).get("prompt", False),
                            tracker=lambda f, _p, _id: f["follow_target"], duration_ms=80)
        self.assertEqual(result["reason"], "prompt")
        self.assertTrue(result["release_confirmed"])
        self.assertFalse(d.held)
        self.assertTrue(any(e[0] == "down" for e in d.events))
        self.assertTrue(any(e[0] == "up" for e in d.events))

    def test_sprint_adds_shift_and_walk_requires_explicit_resettable_adapter(self):
        d = FakeDriver(); c = self.make(d)
        result = c.approach({}, (.5, .5), capture=lambda: {"follow_target": (.5, .5)},
                            prompt=lambda _f: True, speed="walk", duration_ms=100)
        self.assertEqual(result["reason"], "unsupported_speed")
        self.assertFalse(d.events)
        d = FakeDriver(); c = self.make(d)
        count = 0
        def capture():
            nonlocal count
            count += 1
            return {"follow_target": (.5, .5)}
        result = c.approach({}, (.5, .5), capture=capture, prompt=lambda _f: False,
                            tracker=lambda f, _p, _id: f["follow_target"], speed="sprint", duration_ms=45)
        self.assertEqual(result["keys"], ["W", "Shift"])
        self.assertFalse(d.held)
        adapter = HoldAdapter(); d = FakeDriver(); c = self.make(d, walk_adapter=adapter)
        count = 0
        def walk_capture():
            nonlocal count
            count += 1
            return {"follow_target": (.5, .5), "prompt": count > 1}
        result = c.approach({}, (.5, .5), capture=walk_capture,
                            prompt=lambda f: f.get("prompt", False),
                            tracker=lambda f, _p, _id: f["follow_target"],
                            speed="walk", duration_ms=100)
        self.assertEqual(result["reason"], "prompt")
        self.assertEqual(adapter.events, [("start", "W"), ("stop",)])
        self.assertFalse(adapter.active)

    def test_watchdog_releases_when_capture_blocks(self):
        d = FakeDriver(); c = self.make(d, callback_timeout_s=.2)
        started = threading.Event()
        count = 0
        def capture():
            nonlocal count
            count += 1
            if count > 1:
                started.set(); time.sleep(.5)
            return {"follow_target": (.5, .5)}
        began = time.monotonic()
        result = c.approach({}, (.5, .5), capture=capture, prompt=lambda _f: False,
                            tracker=lambda f, _p, _id: f["follow_target"], duration_ms=70)
        elapsed = time.monotonic() - began
        self.assertEqual(result["reason"], "timeout")
        self.assertTrue(started.is_set())
        self.assertLess(elapsed, .25)
        self.assertLessEqual(result["actual_ms"], 150)
        self.assertFalse(d.held)
        self.assertTrue(any(e[0] == "release_all" for e in d.events))

    def test_watchdog_release_duration_is_latched_for_late_duplicate_release(self):
        d = FakeDriver()
        now = [100.0]
        c = self.make(d, clock=lambda: now[0], watchdog_poll_s=10.0)
        c._start(("W",), 2_000)
        self.assertEqual(d.held, {"W"})
        # Simulate an early watchdog focus-loss release 609ms after key-down
        # without wall-clock sleeps, then force the branch deterministically.
        now[0] = 100.609
        d.active = False
        c._watchdog()
        self.assertFalse(d.held)
        self.assertEqual(c._last_actual_ms, 609)
        # The approach thread can arrive after the watchdog has already removed
        # _held; it must get the latched owner duration, never a false zero.
        self.assertEqual(c._release(reason="timeout", emergency=True), (609, True))
        self.assertEqual(c._last_actual_ms, 609)

    def test_no_key_down_means_reported_actual_duration_is_zero(self):
        d = FakeDriver(); c = self.make(d)
        result = c.approach({}, (.5, .5), capture=lambda: {}, prompt=lambda _f: True,
                            duration_ms=200)
        self.assertEqual(result["reason"], "prompt")
        self.assertEqual(result["actual_ms"], 0)
        self.assertEqual(d.events, [])

    def test_manual_stop_interrupts_approach_and_releases(self):
        d = FakeDriver(); c = self.make(d, callback_timeout_s=.5)
        entered = threading.Event()
        release_capture = threading.Event()
        count = 0
        def capture():
            nonlocal count
            count += 1
            if count > 1:
                entered.set()
                release_capture.wait(.3)
            return {"follow_target": (.5, .5)}
        result_box = []
        worker = threading.Thread(target=lambda: result_box.append(c.approach(
            {}, (.5, .5), capture=capture, prompt=lambda _f: False,
            tracker=lambda f, _p, _id: f["follow_target"], duration_ms=500)))
        worker.start()
        self.assertTrue(entered.wait(.2))
        time.sleep(.03)
        stopped = c.stop()
        release_capture.set()
        worker.join(.3)
        self.assertFalse(worker.is_alive())
        self.assertFalse(d.held)
        self.assertTrue(stopped["release_confirmed"])
        self.assertEqual(result_box[0]["reason"], "manual_stop")

    def test_duration_starts_after_preflight_before_key_down(self):
        d = FakeDriver(); c = self.make(d, callback_timeout_s=.3)
        prompts = 0
        def prompt(_frame):
            nonlocal prompts
            prompts += 1
            if prompts == 1:
                time.sleep(.06)
            return False
        result = c.approach({}, (.5, .5), capture=lambda: {"follow_target": (.5, .5)},
                            prompt=prompt, tracker=lambda f, _p, _id: f["follow_target"],
                            duration_ms=60)
        self.assertEqual(result["reason"], "timeout")
        self.assertGreaterEqual(result["actual_ms"], 45)
        self.assertLess(result["actual_ms"], 150)
        self.assertFalse(d.held)

    def test_capture_tuple_timestamp_is_age_checked(self):
        d = FakeDriver(); c = self.make(d, max_frame_age_s=.01)
        old = time.monotonic() - .2
        result = c.approach({}, (.5, .5), capture=lambda: ({"follow_target": (.5, .5)}, old),
                            prompt=lambda _f: False, duration_ms=100)
        self.assertEqual(result["reason"], "stale_frame")
        self.assertFalse(d.events)

    def test_seed_patch_tracker_real_near_frames_is_fast_and_stable(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        first = ROOT / "artifacts/p28-navigation/pilot/move-erscumat/inspection-1.jpg"
        second = ROOT / "artifacts/p28-navigation/pilot/move-erscumat/inspection-2.jpg"
        if not first.exists() or not second.exists():
            self.skipTest("recorded frames unavailable")
        seed, current = Image.open(first), Image.open(second)
        tracker = SeedPatchTracker(seed, (.28, .25))
        began = time.perf_counter()
        found = tracker(current, (.28, .25), "inspection-1")
        elapsed = time.perf_counter() - began
        self.assertLess(elapsed, .2)
        self.assertIsNotNone(found)
        self.assertGreaterEqual(found["confidence"], .52)
        self.assertLessEqual(abs(found["point"][0] - .28), .08)
        self.assertLessEqual(abs(found["point"][1] - .25), .08)


if __name__ == "__main__":
    unittest.main()
