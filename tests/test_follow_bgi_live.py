from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from unittest.mock import patch

from uga.follow_bgi_live import (
    FollowBGILive,
    FollowBGILiveError,
    FrameProof,
    LiveDependencies,
    load_frame_proof,
    main,
    WindowsLiveBinding,
    _load_review_pack,
    _ncc_verify,
    _read_exit_record,
)
from uga.follow_guardian import FollowExitReport


class FollowBGILiveTests(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        self.image_bytes = None
        image_path = self.root / "before.png"
        Image.new("RGB", (16, 16), (20, 30, 40)).save(image_path, format="PNG")
        self.image_path = image_path
        self.digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        self.before = self.proof("before", image_path, self.now)
        after_path = self.root / "after.png"
        Image.new("RGB", (16, 16), (30, 40, 50)).save(after_path, format="PNG")
        self.after = self.proof("after", after_path, self.now + 1)
        recovery_path = self.root / "recovery.png"
        Image.new("RGB", (16, 16), (40, 50, 60)).save(recovery_path, format="PNG")
        self.recovery = self.proof("recovery", recovery_path, self.now + 4)
        self.report = FollowExitReport("req-1", 7654, 1234, 5678, "before", self.now)
        self.request = {"request_id": "req-1", "controller_context": "stopped_controller",
                        "stopped_controller_pid": 7654, "game_pid": 1234, "game_hwnd": 5678}

    def tearDown(self):
        self.temp.cleanup()

    def proof(self, frame_id, path, observed_at):
        return FrameProof(frame_id, str(path), observed_at,
                          hashlib.sha256(path.read_bytes()).hexdigest(),
                          (0.05, 0.05, 0.30, 0.30), (0.60, 0.60, 0.35, 0.35),
                          "native-vision")

    def validate(self, request):
        expected = set(self.request)
        if set(request) != expected or request.get("request_id") != "req-1":
            raise ValueError("strict fake request schema rejected object")
        return dict(request)

    def roi(self, proof, stage):
        return {"enemy_verified": True, "combat_task_verified": True,
                "world_hud_verified": True, "source": "native-roi-detector", "stage": stage}

    def identity(self, pid, hwnd):
        return pid == 1234 and hwnd == 5678

    def make(self, *, backend=None, recovery_capture=None, reacquire=None,
             pid_exists=lambda _pid: False, block=None, identity=None, roi=None):
        return FollowBGILive(LiveDependencies(
            pid_exists=pid_exists, identity_checker=identity or self.identity,
            roi_verifier=roi or self.roi, bgi_backend=backend,
            recovery_capture=recovery_capture, reacquire=reacquire,
            request_validator=self.validate,
        ), ownership_block_path=block, clock=lambda: self.now + 3)

    def test_review_pack_requires_disjoint_roi_and_ncc_matches_only_reviewed_rgb_patches(self):
        from PIL import Image, ImageDraw
        image = Image.new("RGB", (120, 80), (12, 12, 12))
        draw = ImageDraw.Draw(image)
        # Textured independent patches avoid a constant-color NCC false positive.
        for x0, y0, color in ((4, 4, (200, 30, 10)), (44, 4, (10, 200, 30)), (84, 4, (30, 10, 200))):
            for y in range(20):
                for x in range(24):
                    draw.point((x0+x, y0+y), fill=((color[0]+x*2+y)%255, (color[1]+y*3)%255, (color[2]+x*5)%255))
        sample = self.root / "review.png"
        image.save(sample)
        pack = {"schema": "uga.follow-bgi-review-pack/v1", "game_image_names": ["YuanShen.exe", "GenshinImpact.exe"]}
        rois = ((4/120, 4/80, 24/120, 20/80), (44/120, 4/80, 24/120, 20/80), (84/120, 4/80, 24/120, 20/80))
        for key, roi in zip(("enemy", "combat_task", "world_hud"), rois):
            pack[key] = {"image": str(sample.resolve()), "roi": roi, "live_roi": roi}
        pack_path = self.root / "review.json"
        pack_path.write_text(json.dumps(pack), encoding="utf-8")
        loaded = _load_review_pack(pack_path)
        self.assertTrue(_ncc_verify(image, loaded, stage="before_exit")["enemy_verified"])
        self.assertTrue(_ncc_verify(image, loaded, stage="after_bgi")["world_hud_verified"])
        with self.assertRaises(FollowBGILiveError):
            _ncc_verify(Image.new("RGB", image.size, "black"), loaded, stage="before_exit")
        bad = json.loads(json.dumps(pack))
        bad["combat_task"]["live_roi"] = bad["enemy"]["live_roi"]
        pack_path.write_text(json.dumps(bad), encoding="utf-8")
        with self.assertRaises(FollowBGILiveError):
            _load_review_pack(pack_path)

    def test_cli_only_accepts_builtin_review_pack_dependencies(self):
        help_text = __import__("uga.follow_bgi_live", fromlist=["_parser"])._parser().format_help()
        self.assertIn("--review-pack", help_text)
        self.assertNotIn("module:function", help_text)
        self.assertNotIn("--roi-verifier", help_text)

    def test_runner_child_record_loads_before_capture_from_sibling_report(self):
        record_path = self.root / "child-exit-record.json"
        report_path = self.root / "report.json"
        child = self.report.public()
        before = {"frame_id": "before", "image_path": str(self.before.image_path),
                  "image_sha256": self.before.image_sha256, "observed_at": self.before.observed_at}
        record_path.write_text(json.dumps(child), encoding="utf-8")
        report_path.write_text(json.dumps({"inputs_released": True, "handoff": {
            "child_record": child, "before_capture": before}}), encoding="utf-8")
        loaded, descriptor = _read_exit_record(record_path)
        self.assertEqual(loaded.request_id, "req-1")
        self.assertEqual(descriptor["frame_id"], "before")

    def test_recovery_rejects_preterminal_timestamp_even_when_callback_runs_after(self):
        reused = FrameProof("old-recovery", self.recovery.image_path, self.now + 2,
                            self.recovery.image_sha256, self.recovery.enemy_roi,
                            self.recovery.combat_task_roi, self.recovery.source)
        bridge = self.make(
            backend=lambda _: {"state": "stopped", "terminal": True, "stopped": True,
                               "toggle_count": 1, "inputs_released": True, "supervisor_exited": True},
            recovery_capture=lambda: reused, reacquire=lambda _: {"reacquired": True})
        self.assertEqual(bridge.handoff(self.report, self.request, self.before, self.after, execute=True).state,
                         "ownership_blocked")

    def test_cli_preview_and_execute_use_real_file_boundary_with_only_fake_platform_dependencies(self):
        from uga import director_native
        order = []
        before = self.before.public()
        before["observed_at"] = self.now - 2
        before = FrameProof.from_mapping(before)
        after = self.after.public()
        after["observed_at"] = self.now - 1
        after = FrameProof.from_mapping(after)
        request_path = self.root / "request.json"
        request_path.write_text(json.dumps(self.request), encoding="utf-8")
        record_path = self.root / "child-exit-record.json"
        record_path.write_text(json.dumps(self.report.public()), encoding="utf-8")
        desc = before.public()
        desc.pop("enemy_roi"); desc.pop("combat_task_roi"); desc.pop("source")
        (self.root / "report.json").write_text(json.dumps({"handoff": {
            "child_record": self.report.public(), "before_capture": desc}}), encoding="utf-8")
        pinned = self.root / "artifacts/lumine2-photo-event-20261205"
        pinned.mkdir(parents=True)
        for name in ("bgi_supervisor.py", "bgi_main_request.py"):
            (pinned / name).write_text("# fake, never executed", encoding="utf-8")
        pack = {"enemy": {"live_roi": before.enemy_roi}, "combat_task": {"live_roi": before.combat_task_roi}}
        test = self
        class FakeBinding:
            def __init__(self, *_args, **_kwargs): pass
            def identity(self, pid, hwnd): return test.identity(pid, hwnd)
            def capture_after_child(self): order.append("after_child"); return after
            def capture_recovery(self):
                order.append("recovery")
                value = test.recovery.public()
                value["observed_at"] = time.time()
                return FrameProof.from_mapping(value)
            def roi(self, proof, stage): return test.roi(proof, stage)
            def reacquire(self, receipt): order.append("lease"); return {"reacquired": True}
        def backend(_request):
            order.append("backend")
            return {"state": "stopped", "terminal": True, "stopped": True, "toggle_count": 1,
                    "inputs_released": True, "supervisor_exited": True, "input_sent": True}
        argv = ["--request", str(request_path), "--report", str(record_path),
                "--review-pack", str(self.root / "review.json"), "--run-root", str(self.root / "runs")]
        with patch.object(director_native, "ROOT", self.root), \
             patch("uga.follow_bgi_live._load_review_pack", return_value=pack), \
             patch("uga.follow_bgi_live.WindowsLiveBinding", FakeBinding), \
             patch("uga.follow_bgi_live._real_pid_exists", return_value=False), \
             patch("uga.follow_bgi_live.read_validated_request", return_value=self.request), \
             patch("uga.follow_bgi_live.read_validated_request_from_mapping", side_effect=self.validate), \
             patch("uga.follow_bgi_live.make_bgi_supervisor_backend", return_value=backend) as factory:
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(argv)
            self.assertEqual(code, 0, stderr.getvalue())
            self.assertEqual(json.loads(stdout.getvalue())["state"], "preview")
            self.assertEqual(order, ["after_child"])
            order.clear()
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(argv + ["--execute"])
            self.assertEqual(code, 0, stderr.getvalue())
            self.assertEqual(json.loads(stdout.getvalue())["state"], "stopped_recovered")
            self.assertEqual(order, ["after_child", "backend", "recovery", "lease"])
            self.assertEqual(factory.call_args.kwargs["supervisor_path"], pinned / "bgi_supervisor.py")

    def test_builtin_identity_requires_pid_hwnd_title_image_and_foreground(self):
        from types import SimpleNamespace
        from uga.windows import WindowRef, WindowInfo
        adapter = object.__new__(WindowsLiveBinding)
        target = WindowRef(1234, 5678)
        adapter.pack = {"game_image_names": ["YuanShen.exe", "GenshinImpact.exe"]}
        adapter.desktop = SimpleNamespace(windows=lambda: [WindowInfo(target, "原神")], is_active=lambda _target: True)
        with patch("psutil.Process") as process:
            process.return_value.name.return_value = "YuanShen.exe"
            self.assertTrue(adapter.identity(1234, 5678))
            self.assertFalse(adapter.identity(9999, 5678))
            process.return_value.name.return_value = "launcher.exe"
            self.assertFalse(adapter.identity(1234, 5678))
            process.return_value.name.return_value = "YuanShen.exe"
            adapter.desktop.is_active = lambda _target: False
            self.assertFalse(adapter.identity(1234, 5678))

    def test_builtin_reacquire_takes_both_leases_checks_stopped_then_releases(self):
        from types import SimpleNamespace
        from uga import director_native
        order = []
        class Lease:
            def __init__(self, path, owner): self.name = Path(path).name
            def __enter__(self): order.append("acquire:" + self.name); return self
            def __exit__(self, *_exc): order.append("release:" + self.name)
        binding = object.__new__(WindowsLiveBinding)
        binding.report = self.report
        binding.identity = lambda *_ids: order.append("identity") or True
        binding._assert_stopped = lambda: order.append("stopped_log")
        with patch.object(director_native, "_load_safety", return_value=SimpleNamespace(ControllerLease=Lease)):
            result = binding.reacquire({})
        self.assertTrue(result["released_for_new_runner"])
        self.assertEqual(order, ["acquire:api-session.lock", "acquire:input-controller.lock",
                                 "stopped_log", "identity", "release:input-controller.lock", "release:api-session.lock"])

    def test_recovery_requires_world_hud_but_not_surviving_enemy(self):
        def roi(proof, stage):
            if stage == "after_bgi":
                return {"world_hud_verified": True, "source": "native-hud"}
            return self.roi(proof, stage)
        bridge = self.make(
            backend=lambda _: {"state": "error", "terminal": True, "stopped": True,
                               "toggle_count": 1, "inputs_released": True, "supervisor_exited": True},
            recovery_capture=lambda: self.recovery, reacquire=lambda _: {"reacquired": True}, roi=roi)
        result = bridge.handoff(self.report, self.request, self.before, self.after, execute=True)
        self.assertEqual(result.state, "stopped_recovered")
        self.assertIsNone(result.details["bgi_outcome"])

    def test_frame_proof_requires_real_digest_and_dual_rois(self):
        value = self.before.public()
        value["image_sha256"] = "0" * 64
        with self.assertRaises(FollowBGILiveError):
            FrameProof.from_mapping(value)
        value = self.before.public()
        value.pop("combat_task_roi")
        with self.assertRaises(FollowBGILiveError):
            FrameProof.from_mapping(value)
        loaded_path = self.root / "proof.json"
        loaded_path.write_text(json.dumps(self.before.public()), encoding="utf-8")
        loaded = load_frame_proof(loaded_path)
        self.assertEqual(loaded.frame_id, "before")

    def test_preview_uses_real_pid_checker_identity_and_both_roi_proofs_without_backend(self):
        calls = []
        bridge = self.make(backend=lambda _: calls.append("backend"), pid_exists=lambda pid: calls.append(pid) or False)
        result = bridge.handoff(self.report, self.request, self.before, self.after, execute=False)
        self.assertEqual(result.state, "preview")
        self.assertFalse(result.input_sent)
        self.assertTrue(result.controller_exited)
        self.assertFalse(result.supervisor_exited)
        self.assertEqual(calls, [7654])

        running = self.make(pid_exists=lambda _pid: True).handoff(self.report, self.request, self.before, self.after)
        self.assertEqual(running.state, "controller_running")
        mismatch = self.make(identity=lambda _pid, _hwnd: False).handoff(self.report, self.request, self.before, self.after)
        self.assertEqual(mismatch.state, "evidence_invalid")

    def test_execute_calls_backend_once_and_captures_recovery_only_after_terminal(self):
        order = []
        def backend(request):
            order.append("backend")
            self.assertEqual(request, self.request)
            return {"state": "stopped", "terminal": True, "stopped": True,
                    "toggle_count": 1, "inputs_released": True,
                    "supervisor_exited": True, "input_sent": True,
                    "outcome": "ended_without_logged_error"}
        def capture():
            order.append("recovery_capture")
            self.assertEqual(order, ["backend", "recovery_capture"])
            return self.recovery
        def reacquire(receipt):
            order.append("reacquire")
            return {"reacquired": True}
        bridge = self.make(backend=backend, recovery_capture=capture, reacquire=reacquire)
        result = bridge.handoff(self.report, self.request, self.before, self.after, execute=True)
        self.assertEqual(result.state, "stopped_recovered")
        self.assertTrue(result.ok)
        self.assertEqual(result.toggle_count, 1)
        self.assertEqual(order, ["backend", "recovery_capture", "reacquire"])
        self.assertEqual(result.details["recovery_frame_id"], "recovery")

        again = bridge.handoff(self.report, self.request, self.before, self.after, execute=True)
        self.assertEqual(again.state, "already_consumed")
        self.assertEqual(order, ["backend", "recovery_capture", "reacquire"])

    def test_recovery_frame_cannot_be_preprovided_and_capture_failure_blocks_globally(self):
        order = []
        bridge = self.make(
            backend=lambda _: order.append("backend") or {
                "state": "stopped", "terminal": True, "stopped": True,
                "toggle_count": 1, "inputs_released": True,
                "supervisor_exited": True, "input_sent": True,
            },
            recovery_capture=lambda: order.append("capture") or (_ for _ in ()).throw(RuntimeError("no fresh frame")),
            reacquire=lambda _: order.append("reacquire") or {"reacquired": True},
        )
        result = bridge.handoff(self.report, self.request, self.before, self.after, execute=True)
        self.assertEqual(result.state, "ownership_blocked")
        self.assertTrue(result.ownership_blocked)
        self.assertEqual(order, ["backend", "capture"])
        self.assertEqual(bridge.handoff(self.report, self.request, self.before, self.after, execute=True).state,
                         "ownership_blocked")

    def test_invalid_terminal_receipt_never_calls_recovery_or_reacquire(self):
        calls = []
        bridge = self.make(
            backend=lambda _: calls.append("backend") or {
                "state": "stopped", "terminal": True, "stopped": True,
                "toggle_count": 2, "inputs_released": True,
                "supervisor_exited": True, "input_sent": True,
            },
            recovery_capture=lambda: calls.append("capture") or self.recovery,
            reacquire=lambda _: calls.append("reacquire") or {"reacquired": True},
        )
        result = bridge.handoff(self.report, self.request, self.before, self.after, execute=True)
        self.assertEqual(result.state, "ownership_blocked")
        self.assertEqual(calls, ["backend"])

    def test_backend_exception_writes_global_block_and_never_kills_or_retries(self):
        block = self.root / "ownership-block.json"
        calls = []
        bridge = self.make(
            block=block,
            backend=lambda _: calls.append("backend") or (_ for _ in ()).throw(RuntimeError("uncertain")),
            recovery_capture=lambda: self.recovery, reacquire=lambda _: {"reacquired": True},
        )
        result = bridge.handoff(self.report, self.request, self.before, self.after, execute=True)
        self.assertEqual(result.state, "ownership_blocked")
        self.assertTrue(block.is_file())
        self.assertEqual(calls, ["backend"])
        self.assertEqual(bridge.handoff(self.report, self.request, self.before, self.after, execute=True).state,
                         "ownership_blocked")

    def test_roi_verifier_must_prove_enemy_and_combat_task_and_reject_model_source(self):
        bad = self.make(roi=lambda _proof, _stage: {"enemy_verified": True, "combat_task_verified": False, "source": "native"})
        self.assertEqual(bad.handoff(self.report, self.request, self.before, self.after).state, "evidence_invalid")
        model = self.make(roi=lambda _proof, _stage: {"enemy_verified": True, "combat_task_verified": True, "source": "model"})
        self.assertEqual(model.handoff(self.report, self.request, self.before, self.after).state, "evidence_invalid")

    def test_reacquire_failure_blocks_after_terminal_and_no_success_claim(self):
        bridge = self.make(
            backend=lambda _: {"state": "stopped", "terminal": True, "stopped": True,
                               "toggle_count": 1, "inputs_released": True,
                               "supervisor_exited": True, "input_sent": True},
            recovery_capture=lambda: self.recovery,
            reacquire=lambda _: {"reacquired": False},
        )
        result = bridge.handoff(self.report, self.request, self.before, self.after, execute=True)
        self.assertEqual(result.state, "ownership_blocked")
        self.assertFalse(result.ok)
        self.assertFalse(result.ownership_reacquired)


if __name__ == "__main__":
    unittest.main()
