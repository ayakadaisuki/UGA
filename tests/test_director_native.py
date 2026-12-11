"""Offline native-director tests: injected Win32, input, capture, policy and clocks."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest import mock

from uga import director_native as director
from uga.director_protocol import DirectorControl, DirectorProtocolError


TARGET = director.GameTarget(4242, 7007)
WALK = {"op": "walk", "keys": ["w"], "seconds": .05}
LOOK = {"op": "look", "dx": 137, "dy": -53, "seconds": .05}
JUMP = {"op": "jump_forward", "seconds": .1, "jump_seconds": .05}


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []
        self.on_sleep = None

    def time(self):
        return 1_800_000_000 + self.now

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        if not 0 < seconds <= director.CHECK_INTERVAL:
            raise AssertionError(f"unbounded sleep: {seconds}")
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.now)


class FakeImage:
    size = (1280, 720)

    def __init__(self, native, number):
        self.native = native
        self.number = number

    def save(self, stream, *, format):
        self.native.assert_safe()
        self.native.events.append(("save", self.number, format))
        stream.write(f"offline-image-{self.number}-{format}".encode("ascii"))

    def close(self):
        self.native.events.append(("close_image", self.number))


class FakePolicy:
    def __init__(self, events, directory):
        self.events = events
        self.held = False
        self.checked = False
        self.auto_skip_checked = False
        self.preflight_error = None
        self.state_path = directory / "bgi-control-state.json"
        self.log_path = directory / "better-genshin-impact20261206.log"
        self.log_path.write_bytes('→ "任务启动！"\n→ "任务结束"\n'.encode("utf-8"))
        stat = self.log_path.stat()
        self.state = {"status": "stopped", "log_path": str(self.log_path),
                      "log_size": stat.st_size, "log_identity": [stat.st_dev, stat.st_ino]}
        self.save_state()
        from uga import controller_lease as handoff
        self.real_validate_stopped_receipt = handoff.validate_stopped_receipt

    def save_state(self):
        self.state_path.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")

    @contextmanager
    def ControllerLease(self, path, owner):
        if self.held:
            raise RuntimeError("lease already held")
        if path != director.CONTROLLER_LEASE_PATH:
            raise AssertionError("must share the established activity controller lock")
        self.events.append(("lease_enter", owner))
        self.held = True
        self.checked = False
        self.auto_skip_checked = False
        try:
            yield
        finally:
            self.events.append(("lease_exit", owner))
            self.held = False

    def running_controllers(self):
        if not self.held:
            raise AssertionError("runtime check must be inside the lease")
        self.events.append(("runtime_preflight",))
        if self.preflight_error is not None:
            raise self.preflight_error
        self.checked = True
        return []


class FakeNative:
    def __init__(self, policy, clock, events):
        self.policy = policy
        self.clock = clock
        self.events = events
        self.valid = True
        self.pid = TARGET.pid
        self.title = "原神"
        self.foreground = TARGET.hwnd
        self.iconic = False
        self.focus_accepted = True
        self.capture_count = 0
        self.capture_hook = None
        self.key_hook = None
        self.move_hook = None
        self.last_guard = []
        self.physically_down = set()
        self.inputs = SimpleNamespace(set_key=self.set_key, move_mouse=self.move_mouse)
        self.gui = SimpleNamespace(IsWindow=self.IsWindow, IsIconic=self.IsIconic,
                                   GetWindowText=self.GetWindowText,
                                   GetForegroundWindow=self.GetForegroundWindow)
        self.process = SimpleNamespace(GetWindowThreadProcessId=self.GetWindowThreadProcessId)
        self.WindowRef = director.GameTarget

    def assert_safe(self):
        if not self.policy.held or not self.policy.checked:
            raise AssertionError("native work outside the lease/preflight")

    def note_guard(self, name):
        self.assert_safe()
        self.last_guard.append(name)
        self.events.append(("guard", name, self.clock.now))

    def IsWindow(self, hwnd):
        self.note_guard("hwnd")
        return self.valid and hwnd == TARGET.hwnd

    def GetWindowThreadProcessId(self, hwnd):
        self.note_guard("pid")
        return 10, self.pid

    def GetWindowText(self, hwnd):
        self.note_guard("title")
        return self.title

    def IsIconic(self, hwnd):
        self.note_guard("iconic")
        return self.iconic

    def GetForegroundWindow(self):
        self.note_guard("foreground")
        return self.foreground

    def force_focus_hwnd(self, hwnd):
        self.assert_safe()
        self.events.append(("focus", hwnd))
        if self.focus_accepted:
            self.foreground = hwnd
            self.iconic = False
        return self.focus_accepted

    def capture_native_pil(self, ref):
        self.assert_safe()
        if ref != TARGET:
            raise AssertionError("wrong observed target")
        self.capture_count += 1
        self.events.append(("capture", self.capture_count, self.clock.now))
        if self.capture_hook is not None:
            self.capture_hook(self.capture_count)
        return FakeImage(self, self.capture_count)

    def assert_immediate_guard(self):
        expected = ["hwnd", "pid", "title", "iconic", "foreground"]
        if self.last_guard[-5:] != expected:
            raise AssertionError("each input needs fresh complete target/foreground checks")
        self.last_guard.clear()
        if (not self.valid or self.pid != TARGET.pid or self.title != "原神" or
                self.iconic or self.foreground != TARGET.hwnd):
            raise AssertionError("input sent to an invalid/inactive target")

    def set_key(self, key, down):
        self.assert_safe()
        if key not in {"w", "a", "s", "d", "space"}:
            raise AssertionError(f"forbidden key: {key}")
        if down:
            self.assert_immediate_guard()
            self.physically_down.add(key)
        else:
            self.physically_down.discard(key)
        self.events.append(("key", key, down, self.clock.now))
        if self.key_hook is not None:
            return self.key_hook(key, down)
        return True

    def move_mouse(self, dx, dy):
        self.assert_safe()
        self.assert_immediate_guard()
        self.events.append(("move", dx, dy, self.clock.now))
        if self.move_hook is not None:
            return self.move_hook(dx, dy)
        return True

    @contextmanager
    def physical_pixels(self):
        self.assert_safe()
        self.events.append(("physical_enter",))
        try:
            yield
        finally:
            self.events.append(("physical_exit",))


class PureTests(unittest.TestCase):
    def test_target_is_frozen_and_rejects_boolean_zero_and_out_of_range_identity(self):
        with self.assertRaises(FrozenInstanceError):
            TARGET.pid = 1
        for pid, hwnd in ((True, 1), (1, False), (0, 1), (1, 0), (-1, 1),
                          (1.0, 1), (1, "1"), (1 << 32, 1), (1, 1 << 64)):
            with self.subTest(pid=pid, hwnd=hwnd), self.assertRaises(ValueError):
                director.GameTarget(pid, hwnd)

    def test_full_protocol_validation_accepts_only_one_to_three_bounded_primitives(self):
        control = DirectorControl("walk", .05, walk_keys=("w", "a"))
        immutable = MappingProxyType(LOOK)
        result = director.validate_controls((control, immutable, JUMP))
        self.assertEqual([item.op for item in result], ["walk", "look", "jump_forward"])
        self.assertIsNot(result[0], control)
        self.assertEqual(result[0].walk_keys, ("w", "a"))
        for value in ([], [WALK] * 4, "walk", {"op": "walk"}, None, iter([WALK]), [object()]):
            with self.subTest(value=value), self.assertRaises(DirectorProtocolError):
                director.validate_controls(value)

    def test_forged_frozen_control_is_revalidated(self):
        forged = DirectorControl("walk", .1, walk_keys=("w",))
        object.__setattr__(forged, "seconds", 4)
        with self.assertRaises(DirectorProtocolError):
            director.validate_controls([forged])

    def test_safety_loader_exposes_live_controller_probe_and_os_lease(self):
        safety = director._load_safety()
        self.assertTrue(callable(safety.ControllerLease))
        self.assertTrue(callable(safety.running_controllers))
        self.assertFalse(hasattr(safety, 'state_path'))

    def test_import_needs_no_native_model_api_or_credentials(self):
        code = r'''
import importlib.abc
import sys
class BlockDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        prefixes = ("win32", "numpy", "PIL", "lumine2_client", "msvcrt", "requests", "openai",
                    "uga.director_config", "uga.director_client", "uga.windows")
        if fullname.startswith(prefixes):
            raise AssertionError("side effect during offline import: " + fullname)
sys.meta_path.insert(0, BlockDependencies())
from uga.director_native import GameTarget, validate_controls
assert GameTarget(1, 2).hwnd == 2
assert validate_controls([{"op":"walk", "keys":["w"], "seconds":.05}])[0].op == "walk"
print("offline import passed")
'''
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=director.ROOT,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("offline import passed", result.stdout)


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.events = []
        self.clock = FakeClock()
        self.policy = FakePolicy(self.events, self.tmp)
        self.native = FakeNative(self.policy, self.clock, self.events)
        self.stack.enter_context(mock.patch.object(director, "time", self.clock))
        self.stack.enter_context(mock.patch.object(director, "_load_safety", return_value=self.policy))
        self.loader = self.stack.enter_context(mock.patch.object(director, "_load_native", side_effect=self.load_native))

    def load_native(self, *, with_inputs):
        self.native.assert_safe()
        self.events.append(("native_load", with_inputs))
        return self.native

    def key_events(self):
        return [(event[1], event[2]) for event in self.events if event[0] == "key"]

    def input_events(self):
        return [event for event in self.events if event[0] in {"key", "move", "focus"}]

    def read_receipt(self, directory="direct"):
        return json.loads((self.tmp / directory / "receipt.json").read_text(encoding="utf-8"))

    def assert_stopped_receipt_refuses_both_entries(self, code="bgi_stopped_receipt_invalid"):
        for name in ("capture", "direct"):
            with self.subTest(entry=name), self.assertRaises(director.DirectorNativeError) as caught:
                if name == "capture":
                    director.capture(TARGET, self.tmp / "blocked.png", focus=True)
                else:
                    director.direct(TARGET, [WALK], self.tmp / "blocked-direct")
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(caught.exception.receipt["stage"], "handoff_preflight")
            self.assertFalse(caught.exception.receipt["input_sent"])
            self.assertFalse(self.policy.held)
        self.loader.assert_not_called()
        self.assertEqual(self.input_events(), [])
        self.assertEqual(self.native.capture_count, 0)

    def test_capture_receipt_records_metadata_and_never_sends_input_or_release(self):
        path = self.tmp / "capture.png"
        result = director.capture(TARGET, path)
        self.assertFalse(result["input_sent"])
        self.assertFalse(result["focus_requested"])
        self.assertEqual(result["pid"], TARGET.pid)
        self.assertEqual(result["hwnd"], TARGET.hwnd)
        self.assertEqual(result["path"], str(path))
        self.assertEqual(result["size"], [1280, 720])
        self.assertEqual(result["observed_at"], self.clock.time())
        self.assertEqual(result["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(result["byte_size"], path.stat().st_size)
        self.assertEqual(self.input_events(), [])
        self.loader.assert_called_once_with(with_inputs=False)
        self.assertEqual(self.events[0][0], "lease_enter")
        self.assertEqual(self.events[1], ("runtime_preflight",))
        self.assertEqual(self.events[-1][0], "lease_exit")
        self.assertFalse(self.policy.held)

    def test_capture_jpeg_has_no_model_dependency(self):
        result = director.capture(TARGET, self.tmp / "capture.jpg")
        self.assertEqual(result["size"], [1280, 720])
        self.assertIn(("save", 1, "JPEG"), self.events)
        self.assertFalse(result["input_sent"])

    def test_capture_focus_loss_refuses_without_focus_or_unrelated_releases(self):
        self.native.foreground = 999
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.capture(TARGET, self.tmp / "capture.png")
        self.assertEqual(caught.exception.code, "target_not_foreground")
        self.assertFalse(caught.exception.receipt["input_sent"])
        self.assertEqual(self.input_events(), [])
        self.assertEqual(self.native.capture_count, 0)

    def test_only_explicit_capture_focus_can_restore_foreground(self):
        self.native.foreground = 999
        self.native.iconic = True
        result = director.capture(TARGET, self.tmp / "capture.png", focus=True)
        self.assertEqual([event for event in self.events if event[0] == "focus"], [("focus", TARGET.hwnd)])
        self.assertFalse(result["input_sent"])
        self.assertEqual(self.key_events(), [])
        self.assertTrue(result["focus_requested"])
        self.assertEqual(result["source"], "main_agent_capture")

    def test_failed_focus_is_terminal_and_cannot_bypass_identity(self):
        self.native.foreground = 999
        self.native.focus_accepted = False
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.capture(TARGET, self.tmp / "capture.png", focus=True)
        self.assertEqual(caught.exception.code, "focus_not_accepted")
        self.assertEqual(self.native.capture_count, 0)
        self.events.clear()
        self.native.pid += 1
        with self.assertRaises(director.DirectorNativeError):
            director.capture(TARGET, self.tmp / "capture.png", focus=True)
        self.assertEqual(self.input_events(), [])

    def test_capture_revalidates_identity_after_native_capture(self):
        self.native.capture_hook = lambda _number: setattr(self.native, "title", "Other window")
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.capture(TARGET, self.tmp / "capture.png")
        self.assertEqual(caught.exception.code, "target_title_changed")
        self.assertFalse(caught.exception.receipt["input_sent"])
        self.assertFalse((self.tmp / "capture.png").exists())
        self.assertIn(("close_image", 1), self.events)

    def test_capture_rejects_implicit_truthy_focus_and_non_image_paths(self):
        for focus in (1, "yes", None):
            with self.subTest(focus=focus), self.assertRaises(ValueError):
                director.capture(TARGET, self.tmp / "capture.png", focus=focus)
        with self.assertRaises(ValueError):
            director.capture(TARGET, self.tmp / "capture.bin")
        self.assertEqual(self.events, [])

    def test_each_entry_owns_its_lease_and_preflights_before_native_load(self):
        self.policy.preflight_error = RuntimeError("auto skip is enabled")
        for name in ("capture", "direct"):
            with self.subTest(entry=name), self.assertRaises(director.DirectorNativeError) as caught:
                if name == "capture":
                    director.capture(TARGET, self.tmp / "capture.png", focus=True)
                else:
                    director.direct(TARGET, [WALK], self.tmp / "direct")
            self.assertEqual(caught.exception.receipt["stage"], "handoff_preflight")
            self.assertFalse(caught.exception.receipt["input_sent"])
            self.assertFalse(self.policy.held)
        self.loader.assert_not_called()
        self.assertEqual(self.input_events(), [])
        self.assertEqual(Counter(event[0] for event in self.events)["lease_enter"], 2)
        self.assertEqual(Counter(event[0] for event in self.events)["lease_exit"], 2)

    def test_live_competing_controller_blocks_before_native_loading(self):
        self.policy.running_controllers = lambda: [{"pid":99,"name":"BetterGI.exe"}]
        self.assert_stopped_receipt_refuses_both_entries("competing_controller_running")

    def test_missing_malformed_stale_bgi_receipts_and_logs_do_not_gate_execution(self):
        self.policy.state_path.write_text("invalid historic receipt", encoding="utf-8")
        self.policy.log_path.unlink()
        captured = director.capture(TARGET, self.tmp / "capture.png")
        executed = director.direct(TARGET, [WALK], self.tmp / "direct")
        self.assertFalse(captured["input_sent"])
        self.assertTrue(executed["accepted"])
        self.assertEqual(executed["bgi_handoff"]["status"], "no_competing_controller")

    def test_f8_during_hold_cancels_and_releases_owned_keys(self):
        self.native.stop_requested = lambda: self.clock.now >= .02
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [WALK], self.tmp / "direct")
        self.assertEqual(caught.exception.code, "cancelled_f8")
        self.assertTrue(caught.exception.receipt["inputs_released"])
        self.assertEqual(self.native.physically_down, set())

    def test_parent_held_lease_is_rejected_without_native_loading(self):
        self.policy.held = True
        for name in ("capture", "direct"):
            with self.subTest(entry=name), self.assertRaises(director.DirectorNativeError) as caught:
                if name == "capture":
                    director.capture(TARGET, self.tmp / "capture.png")
                else:
                    director.direct(TARGET, [WALK], self.tmp / "direct")
            self.assertEqual(caught.exception.receipt["stage"], "lease")
        self.loader.assert_not_called()
        self.assertEqual(self.events, [])

    def test_later_invalid_primitive_prevents_all_native_work(self):
        invalid = [
            {"op": "walk", "keys": ["0"], "seconds": .1},
            {"op": "walk", "keys": ["esc"], "seconds": .1},
            {"op": "walk", "keys": ["f"], "seconds": .1},
            {"op": "walk", "keys": ["w"], "seconds": 1.001},
            {"op": "walk", "keys": ["w"], "seconds": True},
            {"op": "walk", "keys": ["w"], "seconds": float("nan")},
            {"op": "look", "dx": 901, "dy": 0, "seconds": .1},
            {"op": "look", "dx": True, "dy": 0, "seconds": .1},
            {"op": "jump_forward", "seconds": .1, "jump_seconds": .2},
            {"op": "attack", "seconds": .1},
            {"op": "menu", "seconds": .1},
            {**WALK, "focus": True},
        ]
        for control in invalid:
            with self.subTest(control=control), self.assertRaises(DirectorProtocolError):
                director.direct(TARGET, [WALK, LOOK, control], self.tmp / "direct")
        self.assertEqual(self.events, [])
        self.loader.assert_not_called()
        self.assertFalse((self.tmp / "direct").exists())

    def test_direct_saves_both_images_and_bounded_receipt_with_final_delay(self):
        before_controls = [dict(WALK), MappingProxyType(LOOK), DirectorControl("jump_forward", .1, jump_seconds=.05)]
        result = director.direct(TARGET, before_controls, self.tmp / "direct")
        self.assertTrue(result["accepted"])
        self.assertTrue(result["input_sent"])
        self.assertTrue(result["inputs_released"])
        self.assertFalse(result["retry_allowed"])
        self.assertEqual(result["source"], "api_director_direct")
        self.assertEqual(result["controls"], [WALK, LOOK, JUMP])
        self.assertEqual(result["completed_controls"], 3)
        self.assertEqual(result, self.read_receipt())
        self.assertEqual(Path(result["before"]["path"]).name, "before.png")
        self.assertEqual(Path(result["after"]["path"]).name, "after.png")
        for image in (result["before"], result["after"]):
            self.assertEqual(image["sha256"], hashlib.sha256(Path(image["path"]).read_bytes()).hexdigest())
        self.assertAlmostEqual(result["after"]["observed_at"] - result["before"]["observed_at"], .9, places=5)
        self.assertEqual(self.key_events(), [("w", True), ("w", False), ("w", True),
                                           ("space", True), ("space", False), ("w", False)])
        self.assertEqual(self.native.physically_down, set())
        self.assertEqual(sum(event[1] for event in self.events if event[0] == "move"), LOOK["dx"])
        self.assertEqual(sum(event[2] for event in self.events if event[0] == "move"), LOOK["dy"])
        self.assertFalse(any(event[0] == "focus" for event in self.events))
        self.loader.assert_called_once_with(with_inputs=True)
        self.assertFalse(self.policy.held)

    def test_inclusive_maximum_durations_and_displacements_stay_bounded(self):
        controls = [{"op": "walk", "keys": ["w", "a", "s", "d"], "seconds": 1},
                    {"op": "look", "dx": -900, "dy": 450, "seconds": .5},
                    {"op": "jump_forward", "seconds": 1, "jump_seconds": .2}]
        result = director.direct(TARGET, controls, self.tmp / "direct")
        self.assertEqual(result["controls"], controls)
        downs = {}
        durations = []
        for event in self.events:
            if event[0] != "key":
                continue
            _, key, pressed, at = event
            if pressed:
                downs[key] = at
            else:
                duration = at - downs.pop(key)
                durations.append(duration)
                self.assertLessEqual(duration, 1 + 1e-9)
                if key == "space":
                    self.assertAlmostEqual(duration, .2)
        self.assertEqual(downs, {})
        self.assertEqual(len(durations), 6)
        self.assertEqual(sum(event[1] for event in self.events if event[0] == "move"), -900)
        self.assertEqual(sum(event[2] for event in self.events if event[0] == "move"), 450)
        self.assertAlmostEqual(self.clock.now, 3.2)
        self.assertLessEqual(max(self.clock.sleeps), .01)

    def test_mutating_original_controls_after_preflight_does_not_change_inputs(self):
        raw = {"op": "walk", "keys": ["w"], "seconds": .05}
        self.native.capture_hook = lambda _number: raw["keys"].append("esc")
        result = director.direct(TARGET, [raw], self.tmp / "direct")
        self.assertEqual(result["controls"], [WALK])
        self.assertEqual(self.key_events(), [("w", True), ("w", False)])

    def test_identity_and_foreground_changes_during_walk_stop_and_release_own_keys(self):
        for field, value, error in (("valid", False, "target_identity_changed"),
                                    ("pid", TARGET.pid + 1, "target_identity_changed"),
                                    ("title", "Other", "target_title_changed"),
                                    ("foreground", 999, "target_not_foreground"),
                                    ("iconic", True, "target_not_foreground")):
            with self.subTest(field=field):
                defaults = {"valid": True, "pid": TARGET.pid, "title": "原神",
                            "foreground": TARGET.hwnd, "iconic": False}
                setattr(self.native, field, defaults[field])
                self.events.clear()
                self.clock.now = 0
                self.native.capture_count = 0
                self.clock.on_sleep = lambda now, f=field, v=value: setattr(self.native, f, v) if now >= .02 else None
                directory = self.tmp / field
                with self.assertRaises(director.DirectorNativeError) as caught:
                    director.direct(TARGET, [{"op": "walk", "keys": ["w", "a"], "seconds": .1}], directory)
                self.assertEqual(caught.exception.code, error)
                self.assertTrue(caught.exception.receipt["input_sent"])
                self.assertTrue(caught.exception.receipt["inputs_released"])
                self.assertFalse(caught.exception.receipt["accepted"])
                self.assertEqual(self.key_events(), [("w", True), ("a", True), ("a", False), ("w", False)])
                self.assertLessEqual(self.clock.now, .03)
                self.assertEqual(self.native.physically_down, set())
                persisted = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
                self.assertEqual(persisted, caught.exception.receipt)
                setattr(self.native, field, defaults[field])
        self.clock.on_sleep = None

    def test_guard_exception_during_hold_releases_only_attempted_keys(self):
        original_foreground = self.native.gui.GetForegroundWindow
        def failing_foreground():
            if self.clock.now >= .02:
                raise OSError("foreground query failed")
            return original_foreground()
        self.native.gui.GetForegroundWindow = failing_foreground
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [{"op": "walk", "keys": ["s", "d"], "seconds": .1}], self.tmp / "direct")
        self.assertEqual(caught.exception.receipt["stage"], "controls")
        self.assertTrue(caught.exception.receipt["input_sent"])
        self.assertTrue(caught.exception.receipt["inputs_released"])
        self.assertEqual(self.key_events(), [("s", True), ("d", True), ("d", False), ("s", False)])
        self.assertEqual(self.native.physically_down, set())
        self.assertFalse(self.policy.held)

    def test_every_keydown_is_guarded_even_between_keys_of_the_same_primitive(self):
        def lose_focus_after_w(key, down):
            if key == "w" and down:
                self.native.foreground = 999
            return True
        self.native.key_hook = lose_focus_after_w
        with self.assertRaises(director.DirectorNativeError):
            director.direct(TARGET, [{"op": "walk", "keys": ["w", "a"], "seconds": .1}], self.tmp / "direct")
        self.assertEqual(self.key_events(), [("w", True), ("w", False)])
        self.assertEqual(self.native.physically_down, set())

    def test_every_mouse_move_checks_identity_and_stops_without_replay(self):
        def change_identity(_dx, _dy):
            self.native.pid += 1
            return True
        self.native.move_hook = change_identity
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [LOOK, WALK], self.tmp / "direct")
        self.assertEqual(caught.exception.code, "target_identity_changed")
        self.assertEqual(len([event for event in self.events if event[0] == "move"]), 1)
        self.assertEqual(self.key_events(), [])
        self.assertTrue(caught.exception.receipt["inputs_released"])

    def test_unaccepted_and_raised_keydowns_release_attempted_keys_without_retry(self):
        for mode in ("false", "raise"):
            with self.subTest(mode=mode):
                self.events.clear()
                def reject(key, down):
                    if key == "a" and down:
                        if mode == "raise":
                            raise OSError("unknown OS acceptance")
                        return False
                    return True
                self.native.key_hook = reject
                directory = self.tmp / mode
                with self.assertRaises(director.DirectorNativeError) as caught:
                    director.direct(TARGET, [{"op": "walk", "keys": ["w", "a"], "seconds": .1}, WALK], directory)
                self.assertTrue(caught.exception.receipt["input_sent"])
                self.assertTrue(caught.exception.receipt["inputs_released"])
                self.assertEqual(caught.exception.receipt["completed_controls"], 0)
                self.assertEqual(self.key_events(), [("w", True), ("a", True), ("a", False), ("w", False)])
                self.assertEqual(self.native.physically_down, set())

    def test_unaccepted_move_is_terminal_and_sends_no_keyup_for_unowned_keys(self):
        self.native.move_hook = lambda _dx, _dy: False
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [LOOK, WALK], self.tmp / "direct")
        self.assertEqual(caught.exception.code, "move_not_accepted")
        self.assertTrue(caught.exception.receipt["input_sent"])
        self.assertTrue(caught.exception.receipt["inputs_released"])
        self.assertEqual(len([event for event in self.events if event[0] == "move"]), 1)
        self.assertEqual(self.key_events(), [])

    def test_release_failure_attempts_all_own_keys_once_and_never_next_control(self):
        for mode in ("false", "raise", "interrupt"):
            with self.subTest(mode=mode):
                self.events.clear()
                def reject_release(key, down):
                    if key == "a" and not down:
                        if mode == "raise":
                            raise OSError("release failed")
                        if mode == "interrupt":
                            raise KeyboardInterrupt
                        return False
                    return True
                self.native.key_hook = reject_release
                with self.assertRaises(director.DirectorNativeError) as caught:
                    director.direct(TARGET, [{"op": "walk", "keys": ["w", "a"], "seconds": .05}, JUMP], self.tmp / mode)
                self.assertEqual(caught.exception.code, "input_release_failed")
                self.assertFalse(caught.exception.receipt["inputs_released"])
                self.assertFalse(caught.exception.receipt["accepted"])
                self.assertEqual(self.key_events(), [("w", True), ("a", True), ("a", False), ("w", False)])
                self.assertEqual(self.native.physically_down, set())
                self.assertTrue(caught.exception.receipt["release_errors"])

    def test_early_jump_release_failure_is_not_retried_by_finally(self):
        self.native.key_hook = lambda key, down: not (key == "space" and not down)
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [JUMP], self.tmp / "direct")
        self.assertEqual(caught.exception.code, "input_release_failed")
        self.assertEqual(self.key_events(), [("w", True), ("space", True), ("space", False), ("w", False)])
        self.assertFalse(caught.exception.receipt["inputs_released"])

    def test_interrupt_keeps_its_exception_after_full_cleanup_and_failure_receipt(self):
        def interrupt(key, down):
            if key == "a" and down:
                raise KeyboardInterrupt
            return True
        self.native.key_hook = interrupt
        with self.assertRaises(KeyboardInterrupt):
            director.direct(TARGET, [{"op": "walk", "keys": ["w", "a"], "seconds": .1}], self.tmp / "direct")
        self.assertEqual(self.key_events(), [("w", True), ("a", True), ("a", False), ("w", False)])
        self.assertTrue(self.read_receipt()["inputs_released"])
        self.assertFalse(self.policy.held)

    def test_final_screenshot_failure_does_not_replay_completed_inputs(self):
        def lose_focus_in_final_capture(number):
            if number == 2:
                self.native.foreground = 999
                raise RuntimeError("game lost foreground during final screenshot")
        self.native.capture_hook = lose_focus_in_final_capture
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [WALK], self.tmp / "direct")
        receipt = caught.exception.receipt
        self.assertEqual(caught.exception.code, "after_capture_failed")
        self.assertEqual(receipt["stage"], "after_capture")
        self.assertTrue(receipt["input_sent"])
        self.assertTrue(receipt["inputs_released"])
        self.assertFalse(receipt["retry_allowed"])
        self.assertFalse(receipt["accepted"])
        self.assertEqual(receipt["completed_controls"], 1)
        self.assertIsNotNone(receipt["before"])
        self.assertIsNone(receipt["after"])
        self.assertEqual(self.key_events(), [("w", True), ("w", False)])
        self.assertEqual(self.native.capture_count, 2)
        self.assertAlmostEqual(self.clock.now, .75)
        self.assertEqual(self.read_receipt(), receipt)
        self.assertFalse(any(event[0] == "focus" for event in self.events))

    def test_focus_loss_during_final_wait_never_refocuses_or_replays(self):
        self.clock.on_sleep = lambda now: setattr(self.native, "foreground", 999) if now >= .1 else None
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [WALK], self.tmp / "direct")
        self.assertEqual(caught.exception.receipt["stage"], "after_wait")
        self.assertEqual(self.key_events(), [("w", True), ("w", False)])
        self.assertTrue(caught.exception.receipt["inputs_released"])
        self.assertFalse(any(event[0] == "focus" for event in self.events))

    def test_initial_invalid_identity_sends_no_input(self):
        self.native.title = "Fake game"
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [WALK], self.tmp / "direct")
        self.assertEqual(caught.exception.code, "target_title_changed")
        self.assertFalse(caught.exception.receipt["input_sent"])
        self.assertTrue(caught.exception.receipt["inputs_released"])
        self.assertEqual(self.input_events(), [])
        self.assertEqual(self.native.capture_count, 0)

    def test_existing_evidence_is_never_overwritten_or_replayed(self):
        out = self.tmp / "direct"
        director.direct(TARGET, [WALK], out)
        saved = (out / "receipt.json").read_bytes()
        self.events.clear()
        with self.assertRaises(director.DirectorNativeError) as caught:
            director.direct(TARGET, [WALK], out)
        self.assertEqual(caught.exception.code, "evidence_already_exists")
        self.assertEqual(self.input_events(), [])
        self.assertEqual((out / "receipt.json").read_bytes(), saved)

    def test_failure_receipt_io_error_never_masks_input_failure(self):
        self.native.move_hook = lambda _dx, _dy: False
        with mock.patch.object(director, "_write_receipt", side_effect=OSError("disk failure")) as writer:
            with self.assertRaises(director.DirectorNativeError) as caught:
                director.direct(TARGET, [LOOK], self.tmp / "direct")
        self.assertEqual(caught.exception.code, "move_not_accepted")
        self.assertEqual(caught.exception.receipt["receipt_write_error"], "OSError")
        self.assertTrue(caught.exception.receipt["input_sent"])
        self.assertTrue(caught.exception.receipt["inputs_released"])
        self.assertIsNotNone(caught.exception.__cause__)
        writer.assert_called_once()

    def test_success_receipt_io_error_is_explicit_failure_without_replay(self):
        with mock.patch.object(director, "_write_receipt", side_effect=OSError("disk failure")) as writer:
            with self.assertRaises(director.DirectorNativeError) as caught:
                director.direct(TARGET, [WALK], self.tmp / "direct")
        self.assertEqual(caught.exception.code, "receipt_write_failed")
        self.assertFalse(caught.exception.receipt["accepted"])
        self.assertTrue(caught.exception.receipt["input_sent"])
        self.assertTrue(caught.exception.receipt["inputs_released"])
        self.assertEqual(self.key_events(), [("w", True), ("w", False)])
        writer.assert_called_once()

    def test_direct_exposes_no_focus_option(self):
        with self.assertRaises(TypeError):
            director.direct(TARGET, [WALK], self.tmp / "direct", focus=True)
        self.assertEqual(self.events, [])


if __name__ == "__main__":
    unittest.main()
