"""External worker tests use an in-memory filesystem and fake native inputs."""
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path as RealPath, PurePosixPath
import posixpath
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from uga import director
from uga import director_external as external
from uga import director_native as native


class MemoryFS:
    def __init__(self):
        self.files = {}
        self.dirs = {"/", "/workspace", "/workspace/scripts", "/workspace/data", "/runs"}
        self.after_read = {}
        fs = self
        class Path:
            def __init__(self, value):
                self.value = posixpath.normpath(str(value))
            def __str__(self):
                return self.value
            def __fspath__(self):
                return self.value
            def __truediv__(self, name):
                return Path(posixpath.join(self.value, str(name)))
            @property
            def parent(self):
                return Path(posixpath.dirname(self.value))
            @property
            def suffix(self):
                return PurePosixPath(self.value).suffix
            @property
            def stem(self):
                return PurePosixPath(self.value).stem
            def resolve(self):
                return self
            def is_relative_to(self, root):
                return PurePosixPath(self.value).is_relative_to(str(root))
            def is_file(self):
                return self.value in fs.files
            def exists(self):
                return self.value in fs.files or self.value in fs.dirs
            def stat(self):
                if not self.exists():
                    raise FileNotFoundError(self.value)
                return SimpleNamespace(st_size=len(fs.files.get(self.value, b"")))
            def mkdir(self, parents=False, exist_ok=False):
                if self.exists():
                    if not exist_ok or self.is_file():
                        raise FileExistsError(self.value)
                    return
                if not parents and self.parent.value not in fs.dirs:
                    raise FileNotFoundError(str(self.parent))
                if parents:
                    fs.dirs.update(str(item) for item in PurePosixPath(self.value).parents)
                fs.dirs.add(self.value)
            def read_bytes(self):
                result = fs.files[self.value]
                callback = fs.after_read.pop(self.value, None)
                if callback:
                    callback()
                return result
            def read_text(self, encoding="utf-8"):
                return self.read_bytes().decode(encoding)
            def open(self, mode="r", encoding=None):
                writable = any(token in mode for token in "xwa")
                if "x" in mode and self.exists():
                    raise FileExistsError(self.value)
                if not writable and not self.is_file():
                    raise FileNotFoundError(self.value)
                if self.parent.value not in fs.dirs:
                    raise FileNotFoundError(str(self.parent))
                path = self.value
                original = fs.files.get(path, b"") if "w" not in mode and "x" not in mode else b""
                if writable:
                    fs.files[path] = original
                class Buffer(io.BytesIO):
                    def close(self):
                        if not self.closed and writable:
                            fs.files[path] = self.getvalue()
                        super().close()
                stream = Buffer(original)
                if "a" in mode:
                    stream.seek(0, 2)
                return stream if "b" in mode else io.TextIOWrapper(stream, encoding=encoding or "utf-8")
        self.Path = Path


class Clock:
    def __init__(self):
        self.value = 100.0
        self.tick = 0
        self.sleeps = []
    def monotonic(self):
        result = self.value
        self.value += self.tick
        return result
    def sleep(self, seconds):
        if not 0 < seconds <= .0100001:
            raise AssertionError("unguarded/invalid wait slice")
        self.sleeps.append(seconds)
        self.value += seconds


class Harness:
    def __init__(self, case):
        self.case = case
        self.fs = MemoryFS()
        self.clock = Clock()
        self.events = []
        self.active = False
        self.busy = False
        self.focus = True
        self.identity = True
        self.title = "原神"
        self.rect = (0, 0, 640, 480)
        self.capture_size = (640, 480)
        self.origin = (100, 200)
        self.held = set()
        self.key_result = True
        self.key_up_result = True
        self.mouse_result = True
        self.mouse_up_result = True
        self.key_error = None
        self.release_error = None
        self.mouse_error = None
        self.on_key = None
        self.on_mouse = None
        self.on_cursor = None
        self.on_observe = None
        self.preflight_error = None
        self.capture_failure = None
        self.policy = "stopped"
        self.cursor = None
        self.script_path = "/workspace/scripts/action.py"
        self.registry = self.fs.Path("/workspace/data/registry.json")
        self.out = self.fs.Path("/runs/action.json")
        owner = self
        class Lease:
            def __init__(self, path, name):
                owner.events.append(("lease_construct", str(path), name))
            def __enter__(self):
                if owner.busy:
                    raise RuntimeError("busy")
                case.assertFalse(owner.active)
                owner.active = True
                owner.events.append(("lease_enter",))
            def __exit__(self, *args):
                owner.events.append(("lease_exit",))
                owner.active = False
        def validate(state):
            case.assertTrue(owner.active)
            owner.events.append(("validate_stopped_receipt", state["status"]))
            if state["status"] != "stopped":
                raise RuntimeError("BGI not stopped")
            return ("fake-bgi-log", 100, [1, 2])
        def auto_skip():
            case.assertTrue(owner.active)
            owner.events.append(("auto_skip_check",))
        self.safety = SimpleNamespace(ControllerLease=Lease, validate_stopped_receipt=validate,
                                      ensure_bgi_model_handoff_safe=auto_skip)
        def preflight(safety):
            case.assertTrue(owner.active)
            safety.ensure_bgi_model_handoff_safe()
            safety.validate_stopped_receipt({"status": owner.policy})
            if owner.preflight_error:
                raise owner.preflight_error
            return {"status": "stopped", "log_identity_checked": True}
        self.preflight = preflight
        @contextmanager
        def pixels():
            case.assertTrue(owner.active)
            yield
        def key(name, down):
            case.assertTrue(owner.active)
            owner.events.append(("key", name, down))
            if down:
                owner.held.add(name)
                if owner.on_key:
                    owner.on_key(name)
                if owner.key_error:
                    raise owner.key_error
                return owner.key_result
            if owner.release_error:
                raise owner.release_error
            if owner.key_up_result:
                owner.held.discard(name)
            return owner.key_up_result
        def mouse(button, down):
            case.assertTrue(owner.active)
            owner.events.append(("mouse", button, down))
            if down:
                owner.held.add("mouse:" + button)
                if owner.on_mouse:
                    owner.on_mouse(button)
                if owner.mouse_error:
                    raise owner.mouse_error
                return owner.mouse_result
            if owner.mouse_up_result:
                owner.held.discard("mouse:" + button)
            return owner.mouse_up_result
        self.backend = SimpleNamespace(
            gui=SimpleNamespace(IsWindow=lambda hwnd: owner.identity,
                IsIconic=lambda hwnd: False, GetForegroundWindow=lambda: 77 if owner.focus else 99,
                GetWindowText=lambda hwnd: owner.title, GetClientRect=lambda hwnd: owner.rect,
                ClientToScreen=lambda hwnd, point: (owner.origin[0] + point[0], owner.origin[1] + point[1])),
            process=SimpleNamespace(GetWindowThreadProcessId=lambda hwnd: (1, 7)),
            inputs=SimpleNamespace(set_key=key, set_mouse_button=mouse), physical_pixels=pixels)
        def load_native(**kwargs):
            case.assertTrue(owner.active)
            case.assertEqual(kwargs, {"with_inputs": True})
            owner.events.append(("native_load",))
            return owner.backend
        self.load_native = load_native
        def observe(backend, target, path):
            case.assertTrue(owner.active)
            native._guard(backend, target)
            name = posixpath.basename(str(path))
            owner.events.append(("capture", name))
            if owner.capture_failure == name:
                raise RuntimeError("capture unavailable")
            with path.open("xb") as stream:
                stream.write(b"mock-pixels")
            record = {"path": str(path), "pid": target.pid, "hwnd": target.hwnd,
                      "size": list(owner.capture_size), "observed_at": 123456,
                      "sha256": hashlib.sha256(b"mock-pixels").hexdigest()}
            if owner.on_observe:
                owner.on_observe(name)
            return record
        self.observe = observe
        def cursor(x, y):
            case.assertTrue(owner.active)
            owner.events.append(("cursor", x, y))
            owner.cursor = (x, y)
            if owner.on_cursor:
                owner.on_cursor()
            return True
        self.set_cursor = cursor
        self.configure(b'def run(context):\n    context.key("f", .08)\n    context.wait(.7)\n')

    def configure(self, source, *, verified=True, timeout=2, args=None):
        self.fs.files[self.script_path] = source
        self.entry = {"verified": verified, "script": "scripts/action.py", "sha256": hashlib.sha256(source).hexdigest(),
                      "timeout_s": timeout, "args": [] if args is None else args}
        self.fs.files[str(self.registry)] = json.dumps({"version": 1, "destinations": {},
                                                       "interactions": {"context-f": self.entry}}).encode()

    @contextmanager
    def patched(self):
        with patch.object(external, "Path", self.fs.Path), patch.object(director, "ROOT", self.fs.Path("/workspace")), \
                patch.object(native, "_load_safety", return_value=self.safety), \
                patch.object(native, "_preflight", side_effect=self.preflight, create=True), \
                patch.object(native, "_load_native", side_effect=self.load_native), \
                patch.object(native, "_observe", side_effect=self.observe), \
                patch.object(external, "_set_cursor_position", side_effect=self.set_cursor), \
                patch.object(external.time, "monotonic", side_effect=self.clock.monotonic), \
                patch.object(external.time, "sleep", side_effect=self.clock.sleep):
            yield

    def expected_hash(self):
        return director.registry_digest(director.read_registry(self.registry))

    def run(self, **changes):
        expected = changes["registry_sha256"] if "registry_sha256" in changes else self.expected_hash()
        options = dict(registry=self.registry, group="interactions", identifier="context-f",
                       registry_sha256=expected, pid=7, hwnd=77, out=self.out)
        options.update(changes)
        return external.execute_registered(**options)

    def saved(self):
        return json.loads(self.fs.files[str(self.out)])


class ExternalWorkerTests(unittest.TestCase):
    def setUp(self):
        self.h = Harness(self)
        self.scope = self.h.patched()
        self.scope.__enter__()
        self.addCleanup(self.scope.__exit__, None, None, None)

    def rejected(self, **changes):
        with self.assertRaises(external.DirectorExternalError) as caught:
            self.h.run(**changes)
        self.assertFalse(caught.exception.receipt["accepted"])
        self.assertFalse(caught.exception.retry_allowed)
        self.assertFalse(self.h.active)
        return caught.exception

    def test_registered_f_script_runs_inside_one_lease_and_returns_observations_not_success(self):
        receipt = self.h.run()
        self.assertTrue(receipt["accepted"])
        self.assertTrue(receipt["terminal"])
        self.assertTrue(receipt["input_sent"])
        self.assertTrue(receipt["inputs_released"])
        self.assertFalse(receipt["success_verified"])
        self.assertIsNotNone(receipt["before"])
        self.assertIsNotNone(receipt["after"])
        self.assertEqual([event for event in self.h.events if event[0] == "key"], [("key", "f", True), ("key", "f", False)])
        self.assertEqual(sum(event[0] == "lease_enter" for event in self.h.events), 1)
        self.assertLess(self.h.events.index(("validate_stopped_receipt", "stopped")), self.h.events.index(("native_load",)))
        self.assertLess(self.h.events.index(("key", "f", False)), self.h.events.index(("lease_exit",)))
        self.assertGreaterEqual(self.h.clock.value, 100.78)
        self.assertGreater(len(self.h.clock.sleeps), 70)
        self.assertEqual(self.h.saved(), receipt)
        self.assertEqual(self.h.held, set())

    def test_fixed_context_f_file_exports_only_bounded_press_and_wait(self):
        source = (RealPath(__file__).resolve().parents[1] / "scripts/director_context_f.py").read_bytes()
        self.h.configure(source)
        receipt = self.h.run()
        self.assertTrue(receipt["accepted"])
        self.assertEqual([event for event in self.h.events if event[0] == "key"], [("key", "f", True), ("key", "f", False)])

    def test_bgi_running_unknown_missing_boundary_or_rollover_blocks_before_native_load(self):
        for status in ("running", "unknown", "transition_pending"):
            with self.subTest(status=status):
                self.h = Harness(self)
                with self.h.patched():
                    self.h.policy = status
                    error = self.rejected()
                self.assertEqual(error.code, "handoff_preflight_failed")
                self.assertNotIn(("native_load",), self.h.events)
                self.assertFalse(error.receipt["input_sent"])
                self.assertTrue(error.receipt["inputs_released"])
                self.assertEqual(self.h.saved()["error"], error.code)
        self.h = Harness(self)
        with self.h.patched():
            self.h.preflight_error = native._Failure("bgi_log_rollover_required")
            error = self.rejected()
        self.assertFalse(error.receipt["input_sent"])

    def test_busy_lease_never_loads_native_or_runs_script(self):
        self.h.busy = True
        error = self.rejected()
        self.assertEqual(error.code, "lease_failed")
        self.assertNotIn(("native_load",), self.h.events)

    def test_registry_canonical_hash_is_checked_again_inside_worker(self):
        expected = self.h.expected_hash()
        raw = json.loads(self.h.fs.files[str(self.h.registry)])
        raw["interactions"]["context-f"]["timeout_s"] = 3
        self.h.fs.files[str(self.h.registry)] = json.dumps(raw).encode()
        error = self.rejected(registry_sha256=expected)
        self.assertEqual(error.code, "registry_changed")
        self.assertFalse(error.receipt["input_sent"])
        self.assertNotIn(("native_load",), self.h.events)

    def test_unverified_or_wrong_id_and_caller_supplied_script_arguments_rejected(self):
        for setup, overrides in (({"verified": False}, {}), ({}, {"identifier": "not-registered"}),
                                 ({"args": ["--x", "123"]}, {})):
            self.h = Harness(self)
            with self.h.patched():
                self.h.configure(b"def run(context):\n    context.key('f', .08)\n", **setup)
                error = self.rejected(**overrides)
            self.assertFalse(error.receipt["input_sent"])
            self.assertNotIn(("native_load",), self.h.events)

    def test_script_change_between_registry_hash_and_byte_snapshot_is_rejected(self):
        expected = self.h.expected_hash()
        self.h.fs.after_read[self.h.script_path] = lambda: self.h.fs.files.__setitem__(
            self.h.script_path, b"def run(context):\n    context.key('m', .08)\n")
        error = self.rejected(registry_sha256=expected)
        self.assertEqual(error.code, "script_changed")
        self.assertFalse(error.receipt["input_sent"])

    def test_exact_hashed_bytes_execute_even_if_path_is_replaced_after_snapshot(self):
        original = external._compile_script
        def replacing(source, filename):
            self.h.fs.files[self.h.script_path] = b"def run(context):\n    context.key('m', .08)\n"
            return original(source, filename)
        with patch.object(external, "_compile_script", side_effect=replacing):
            receipt = self.h.run()
        self.assertTrue(receipt["accepted"])
        self.assertIn(("key", "f", True), self.h.events)
        self.assertNotIn(("key", "m", True), self.h.events)

    def test_script_size_bad_contract_import_and_code_entry_points_are_blocked(self):
        sources = [b"#" * (external.MAX_SCRIPT_BYTES + 1), b"run = 123\n",
                   b"def run():\n    pass\n", b"def run(context, extra):\n    pass\n",
                   b"def run(context, *args):\n    pass\n", b"def run(context):\n    yield 1\n",
                   b"async def run(context):\n    pass\n", b"import subprocess\ndef run(context):\n    pass\n",
                   b"def run(context):\n    open('forbidden', 'w')\n",
                   b"def run(context):\n    exec('forbidden')\n"]
        for source in sources:
            self.h = Harness(self)
            with self.h.patched():
                self.h.configure(source)
                error = self.rejected()
            self.assertFalse(error.receipt["input_sent"])

    def test_only_exact_allowed_keys_and_finite_short_durations(self):
        statements = ["context.key('w', .1)", "context.key('F', .1)", "context.key('0', .1)",
                      "context.key('space', .1)", "context.key('f', True)", "context.key('f', 0)",
                      "context.key('f', .201)", "context.key('f', 1e999)", "context.wait(True)",
                      "context.wait(-.01)", "context.wait(10.01)", "context.wait(1e999)"]
        for statement in statements:
            self.h = Harness(self)
            with self.h.patched():
                self.h.configure(("def run(context):\n    " + statement + "\n").encode())
                error = self.rejected()
            self.assertFalse(error.receipt["input_sent"])
        self.h = Harness(self)
        with self.h.patched():
            self.h.configure(b"def run(context):\n    context.key('m', .2)\n    context.key('esc', .05)\n")
            self.assertTrue(self.h.run()["accepted"])

    def test_focus_or_identity_must_hold_before_first_input(self):
        for change in ({"focus": False}, {"identity": False}, {"title": "Other"}):
            self.h = Harness(self)
            with self.h.patched():
                for name, value in change.items():
                    setattr(self.h, name, value)
                error = self.rejected()
            self.assertFalse(error.receipt["input_sent"])
            self.assertFalse(any(event[0] == "key" for event in self.h.events))

    def test_focus_loss_during_key_hold_releases_once_without_refocus(self):
        self.h.on_key = lambda _key: setattr(self.h, "focus", False)
        error = self.rejected()
        self.assertTrue(error.receipt["input_sent"])
        self.assertTrue(error.receipt["inputs_released"])
        self.assertEqual([event for event in self.h.events if event[0] == "key"], [("key", "f", True), ("key", "f", False)])
        self.assertFalse(self.h.focus)
        self.assertLess(self.h.events.index(("key", "f", False)), self.h.events.index(("lease_exit",)))

    def test_uncertain_or_raising_keydown_still_gets_exactly_one_release(self):
        for throwing in (False, True):
            self.h = Harness(self)
            with self.h.patched():
                self.h.key_result = False
                self.h.key_error = RuntimeError("private upstream") if throwing else None
                error = self.rejected()
            self.assertTrue(error.receipt["input_sent"])
            self.assertTrue(error.receipt["inputs_released"])
            self.assertEqual(self.h.events.count(("key", "f", True)), 1)
            self.assertEqual(self.h.events.count(("key", "f", False)), 1)
            self.assertNotIn("private upstream", json.dumps(error.receipt))

    def test_failed_key_release_is_terminal_and_not_retried(self):
        self.h.key_up_result = False
        error = self.rejected()
        self.assertEqual(error.code, "input_release_failed")
        self.assertTrue(error.receipt["input_sent"])
        self.assertFalse(error.receipt["inputs_released"])
        self.assertEqual(self.h.events.count(("key", "f", False)), 1)
        self.assertFalse(self.h.saved()["inputs_released"])

    def test_click_takes_current_screenshot_checks_client_range_and_only_sends_left_button(self):
        self.h.configure(b"def run(context):\n    context.click(100, 200, .08)\n")
        receipt = self.h.run()
        self.assertTrue(receipt["accepted"])
        mouse = [event for event in self.h.events if event[0] == "mouse"]
        self.assertEqual(mouse, [("mouse", "left", True), ("mouse", "left", False)])
        self.assertIn(("cursor", 200, 400), self.h.events)
        snapshot = next(index for index, event in enumerate(self.h.events) if event[0] == "capture" and "click-" in event[1])
        self.assertLess(snapshot, self.h.events.index(("cursor", 200, 400)))
        self.assertLess(self.h.events.index(("mouse", "left", False)), self.h.events.index(("lease_exit",)))

    def test_click_rejects_bool_outside_pixels_resize_or_invalid_duration_before_move(self):
        statements = ["context.click(True, 10)", "context.click(10, 1.0)", "context.click(-1, 10)",
                      "context.click(640, 10)", "context.click(10, 480)", "context.click(10, 10, .3)"]
        for statement in statements:
            self.h = Harness(self)
            with self.h.patched():
                self.h.configure(("def run(context):\n    " + statement + "\n").encode())
                error = self.rejected()
            self.assertFalse(error.receipt["input_sent"])
            self.assertFalse(any(event[0] in {"cursor", "mouse"} for event in self.h.events))
        self.h = Harness(self)
        with self.h.patched():
            self.h.configure(b"def run(context):\n    context.click(10, 10)\n")
            self.h.on_observe = lambda name: setattr(self.h, "rect", (0, 0, 800, 600)) if "click" in name else None
            error = self.rejected()
        self.assertEqual(error.code, "client_size_changed")
        self.assertFalse(error.receipt["input_sent"])

    def test_focus_loss_after_cursor_move_prevents_mouse_down(self):
        self.h.configure(b"def run(context):\n    context.click(10, 10)\n")
        self.h.on_cursor = lambda: setattr(self.h, "focus", False)
        error = self.rejected()
        self.assertTrue(error.receipt["input_sent"])
        self.assertTrue(error.receipt["inputs_released"])
        self.assertFalse(any(event[0] == "mouse" for event in self.h.events))

    def test_window_move_after_cursor_positioning_prevents_mouse_down(self):
        self.h.configure(b"def run(context):\n    context.click(10, 10)\n")
        self.h.on_cursor = lambda: setattr(self.h, "origin", (300, 400))
        error = self.rejected()
        self.assertEqual(error.code, "client_position_changed")
        self.assertTrue(error.receipt["input_sent"])
        self.assertTrue(error.receipt["inputs_released"])
        self.assertFalse(any(event[0] == "mouse" for event in self.h.events))

    def test_mouse_failures_release_left_once_and_never_retry(self):
        for mode in ("uncertain_down", "focus_after_down", "failed_up"):
            self.h = Harness(self)
            with self.h.patched():
                self.h.configure(b"def run(context):\n    context.click(10, 10)\n")
                if mode == "uncertain_down":
                    self.h.mouse_result = False
                elif mode == "focus_after_down":
                    self.h.on_mouse = lambda _button: setattr(self.h, "focus", False)
                else:
                    self.h.mouse_up_result = False
                error = self.rejected()
            self.assertEqual(self.h.events.count(("mouse", "left", True)), 1)
            self.assertEqual(self.h.events.count(("mouse", "left", False)), 1)
            self.assertEqual(error.receipt["inputs_released"], mode != "failed_up")

    def test_script_failure_or_cancel_always_releases_and_writes_local_receipt(self):
        self.h.configure(b"def run(context):\n    context.key('f', .08)\n    raise ValueError('private script detail')\n")
        error = self.rejected()
        self.assertTrue(error.receipt["inputs_released"])
        self.assertNotIn("private script detail", str(error))
        self.assertNotIn("private script detail", json.dumps(self.h.saved()))
        self.h = Harness(self)
        with self.h.patched():
            self.h.key_error = KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                self.h.run()
        self.assertTrue(self.h.saved()["inputs_released"])
        self.assertFalse(self.h.saved()["accepted"])
        self.assertEqual(self.h.events.count(("key", "f", False)), 1)

    def test_deadline_bounds_wait_and_pure_python_loop_without_input(self):
        self.h.configure(b"def run(context):\n    context.wait(2)\n", timeout=1)
        error = self.rejected()
        self.assertEqual(error.code, "deadline_exceeded")
        self.assertFalse(error.receipt["input_sent"])
        self.h = Harness(self)
        with self.h.patched():
            self.h.clock.tick = .01
            self.h.configure(b"def run(context):\n    while True:\n        pass\n", timeout=1)
            error = self.rejected()
        self.assertEqual(error.code, "deadline_exceeded")
        self.assertFalse(error.receipt["input_sent"])

    def test_deadline_rechecked_after_identity_guard_before_keyboard_or_mouse_down(self):
        original_guard = native._guard
        def slow_guard(backend, target):
            original_guard(backend, target)
            self.h.clock.value += .1
        self.h.active = True
        try:
            for method, args in (("press", ("f",)), ("press_left", ())):
                self.h.clock.value = 100
                session = external._ExternalInputSession(self.h.backend, native.GameTarget(7, 77), 100.05)
                with patch.object(native, "_guard", side_effect=slow_guard):
                    with self.assertRaises(external._Failure) as caught:
                        getattr(session, method)(*args)
                self.assertEqual(caught.exception.code, "deadline_exceeded")
                self.assertFalse(session.input_sent)
                self.assertEqual(session.pending, [])
        finally:
            self.h.active = False
        self.assertFalse(any(event[0] in {"key", "mouse"} for event in self.h.events))

    def test_capture_names_cannot_escape_evidence_directory_or_overwrite_previous_image(self):
        for name in ("../other", "/absolute", "a/b", "bad.jpg", "before"):
            self.h = Harness(self)
            with self.h.patched():
                self.h.configure(("def run(context):\n    context.capture(" + repr(name) + ")\n").encode())
                error = self.rejected()
            self.assertFalse(error.receipt["input_sent"])
        self.h = Harness(self)
        with self.h.patched():
            self.h.configure(b"def run(context):\n    context.capture('dialogue.png')\n")
            receipt = self.h.run()
        self.assertTrue(receipt["accepted"])
        self.assertIn("/runs/action-evidence/dialogue.png", self.h.fs.files)

    def test_same_output_cannot_replay_completed_worker(self):
        self.h.run()
        original_events = list(self.h.events)
        self.rejected()
        self.assertEqual(self.h.events, original_events)
        self.assertTrue(self.h.saved()["accepted"])

    def test_final_capture_failure_keeps_input_and_release_truth_in_failed_receipt(self):
        self.h.capture_failure = "after.png"
        error = self.rejected()
        self.assertTrue(error.receipt["input_sent"])
        self.assertTrue(error.receipt["inputs_released"])
        self.assertIsNotNone(error.receipt["before"])
        self.assertIsNone(error.receipt["after"])
        self.assertEqual(self.h.saved()["stage"], "after_capture")

    def test_cli_accepts_only_registration_identity_and_explicit_target(self):
        args = ["--registry", str(self.h.registry), "--group", "interactions", "--id", "context-f",
                "--registry-sha256", self.h.expected_hash(), "--pid", "7", "--hwnd", "77", "--out", str(self.h.out)]
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(external.main(args), 0)
        self.assertFalse(json.loads(output.getvalue())["success_verified"])
        with patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as caught:
                external.main(args + ["--script", "evil.py", "--x", "20"])
        self.assertEqual(caught.exception.code, 2)


class ExternalClickDpiTests(unittest.TestCase):
    def setUp(self):
        self.h = Harness(self)
        self.h.capture_size = (1280, 720)
        self.h.rect = (0, 0, 1280, 720)
        self.h.origin = (300, 450)
        self.h.active = True
        self.pixel_depth = 0
        self.geometry_reads = []

        @contextmanager
        def pixels():
            self.pixel_depth += 1
            try:
                yield
            finally:
                self.pixel_depth -= 1

        def rect(hwnd):
            self.geometry_reads.append(("rect", self.pixel_depth))
            return self.h.rect if self.pixel_depth else (0, 0, 853, 480)

        def point(hwnd, client):
            self.geometry_reads.append(("point", self.pixel_depth))
            origin = self.h.origin if self.pixel_depth else (200, 300)
            return (origin[0] + client[0], origin[1] + client[1])

        self.h.backend.physical_pixels = pixels
        self.h.backend.gui.GetClientRect = rect
        self.h.backend.gui.ClientToScreen = point
        scope = self.h.patched()
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)
        target = native.GameTarget(7, 77)
        self.session = external._ExternalInputSession(self.h.backend, target, 102)
        self.context = external.ExternalContext(self.h.backend, target, self.session, self.h.fs.Path("/runs"), 102)

    def assert_physical_geometry(self):
        self.assertTrue(self.geometry_reads)
        self.assertTrue(all(depth > 0 for _, depth in self.geometry_reads), self.geometry_reads)
        self.assertEqual(self.pixel_depth, 0)

    def test_click_reads_physical_rect_and_screen_point_without_worker_outer_context(self):
        # Direct invocation must not rely on execute_registered's outer DPI scope.
        self.context.click(1000, 600)
        self.assert_physical_geometry()
        self.assertGreaterEqual(sum(kind == "rect" for kind, _ in self.geometry_reads), 2)
        self.assertGreaterEqual(sum(kind == "point" for kind, _ in self.geometry_reads), 2)
        self.assertEqual(self.h.cursor, (1300, 1050))
        self.assertEqual([event for event in self.h.events if event[0] == "mouse"],
                         [("mouse", "left", True), ("mouse", "left", False)])
        self.assertTrue(self.session.input_sent)
        self.assertTrue(self.session.inputs_released)

    def test_real_resize_after_capture_blocks_before_cursor_move(self):
        self.h.on_observe = lambda _name: setattr(self.h, "rect", (0, 0, 1280, 721))
        with self.assertRaises(external._Failure) as caught:
            self.context.click(1000, 600)
        self.assertEqual(caught.exception.code, "client_size_changed")
        self.assert_physical_geometry()
        self.assertFalse(self.session.input_sent)
        self.assertTrue(self.session.inputs_released)
        self.assertFalse(any(event[0] in {"cursor", "mouse"} for event in self.h.events))

    def test_real_resize_after_cursor_move_blocks_mouse_down(self):
        self.h.on_cursor = lambda: setattr(self.h, "rect", (0, 0, 1281, 720))
        with self.assertRaises(external._Failure) as caught:
            self.context.click(1000, 600)
        self.assertEqual(caught.exception.code, "client_size_changed")
        self.assert_physical_geometry()
        self.assertEqual(self.h.cursor, (1300, 1050))
        self.assertTrue(self.session.input_sent)
        self.assertTrue(self.session.inputs_released)
        self.assertFalse(any(event[0] == "mouse" for event in self.h.events))

    def test_real_window_move_after_cursor_move_blocks_mouse_down(self):
        self.h.on_cursor = lambda: setattr(self.h, "origin", (301, 450))
        with self.assertRaises(external._Failure) as caught:
            self.context.click(1000, 600)
        self.assertEqual(caught.exception.code, "client_position_changed")
        self.assert_physical_geometry()
        self.assertEqual(self.h.cursor, (1300, 1050))
        self.assertTrue(self.session.input_sent)
        self.assertTrue(self.session.inputs_released)
        self.assertFalse(any(event[0] == "mouse" for event in self.h.events))


if __name__ == "__main__":
    unittest.main()
