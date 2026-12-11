from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from uga.follow_guardian import (
    FollowExitReport,
    FollowGuardian,
    FollowGuardianError,
    GuardianDependencies,
    read_validated_request,
)
from uga.follow_tools import CurrentFrame, FrameWitness


class FollowGuardianTests(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.report = FollowExitReport(
            request_id="combat-guardian-001", controller_pid=8765,
            game_pid=1234, game_hwnd=5678, last_frame_id="before",
            reported_at=self.now,
        )
        self.request = {
            "request_id": self.report.request_id,
            "controller_context": "stopped_controller",
            "stopped_controller_pid": self.report.controller_pid,
            "game_pid": self.report.game_pid,
            "game_hwnd": self.report.game_hwnd,
            "event": "main_agent_combat_handoff_requested",
            "source": "main_agent",
        }
        self.before = CurrentFrame("before", payload=b"before", observed_at=self.now)
        self.after = CurrentFrame("after", payload=b"after", observed_at=self.now + 1)
        self.recovery = CurrentFrame("recovery", payload=b"recovery", observed_at=self.now + 2)

    def check_request(self, value):
        # Test seam representing the existing strict bgi_main_request validator.
        required = set(self.request)
        if set(value) != required or value.get("request_id") != self.report.request_id:
            raise ValueError("strict request mismatch")
        return dict(value)

    def witness(self, frame, condition):
        return FrameWitness(frame.frame_id, condition, True, "independent-vision", f"fresh {condition}")

    def task_witness(self, frame, condition):
        return FrameWitness(frame.frame_id, condition, True, "task-vision", f"fresh {condition}")

    def make_guardian(self, *, backend=None, reacquire=None, pid_exists=lambda _pid: False):
        return FollowGuardian(GuardianDependencies(
            pid_exists=pid_exists, bgi_backend=backend, reacquire=reacquire,
            request_validator=self.check_request,
        ), clock=lambda: self.now + 2)

    def test_exit_report_rejects_self_asserted_exited_and_unknown_fields(self):
        value = self.report.public()
        value["exited"] = True
        with self.assertRaises(FollowGuardianError):
            FollowExitReport.from_mapping(value)
        value = self.report.public()
        value["source"] = "model"
        with self.assertRaises(FollowGuardianError):
            FollowExitReport.from_mapping(value)

    def test_preview_requires_exact_pid_absence_and_visual_before_after_evidence(self):
        calls = []
        guardian = self.make_guardian(pid_exists=lambda pid: calls.append(pid) or False)
        preview = guardian.handoff(
            self.report, self.request, self.before, self.after,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
        )
        self.assertEqual(preview.state, "preview")
        self.assertFalse(preview.input_sent)
        self.assertFalse(preview.supervisor_exited)
        self.assertEqual(calls, [self.report.controller_pid])

        running = self.make_guardian(pid_exists=lambda _pid: True).handoff(
            self.report, self.request, self.before, self.after,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
        )
        self.assertEqual(running.state, "controller_running")
        self.assertFalse(running.backend_called)

        missing = self.make_guardian().handoff(self.report, self.request, self.before, self.after)
        self.assertEqual(missing.state, "evidence_missing")

    def test_no_controller_context_or_pid_mismatch_is_refused(self):
        guardian = self.make_guardian()
        no_controller = dict(self.request, controller_context="no_controller", stopped_controller_pid=None)
        result = guardian.handoff(
            self.report, no_controller, self.before, self.after,
            before_task_witness=self.task_witness, after_task_witness=self.task_witness,
        )
        self.assertEqual(result.state, "evidence_missing")
        mismatched = dict(self.request, stopped_controller_pid=9999)
        result = guardian.handoff(
            self.report, mismatched, self.before, self.after,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
        )
        self.assertEqual(result.state, "evidence_missing")

    def test_execute_calls_fake_backend_once_then_requires_new_recovery_before_reacquire(self):
        backend_calls = []
        reacquire_calls = []
        def backend(request):
            backend_calls.append(request)
            return {
                "state": "stopped", "terminal": True, "stopped": True,
                "toggle_count": 1, "inputs_released": True,
                "input_sent": True, "supervisor_exited": True,
                "outcome": "ended_without_logged_error",
            }
        def reacquire(receipt):
            reacquire_calls.append(receipt)
            return {"reacquired": True}
        guardian = self.make_guardian(backend=backend, reacquire=reacquire)
        result = guardian.handoff(
            self.report, self.request, self.before, self.after, execute=True,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
            recovery_capture=lambda: self.recovery, recovery_witness=self.witness,
        )
        self.assertEqual(result.state, "stopped_recovered")
        self.assertTrue(result.ok)
        self.assertEqual(result.toggle_count, 1)
        self.assertEqual(len(backend_calls), 1)
        self.assertEqual(len(reacquire_calls), 1)
        self.assertEqual(result.details["recovery_frame_id"], "recovery")

        again = guardian.handoff(
            self.report, self.request, self.before, self.after, execute=True,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
            recovery_capture=lambda: self.recovery, recovery_witness=self.witness,
        )
        self.assertEqual(again.state, "already_consumed")
        self.assertEqual(len(backend_calls), 1)

    def test_invalid_backend_receipt_blocks_retry_and_never_claims_process_exit(self):
        backend_calls = []
        def backend(request):
            backend_calls.append(request)
            return {"state": "stopped", "terminal": True, "stopped": True,
                    "toggle_count": 1, "inputs_released": True,
                    "input_sent": True, "supervisor_exited": False}
        guardian = self.make_guardian(backend=backend, reacquire=lambda _: {"reacquired": True})
        result = guardian.handoff(
            self.report, self.request, self.before, self.after, execute=True,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
            recovery_capture=lambda: self.recovery, recovery_witness=self.witness,
        )
        self.assertEqual(result.state, "unknown")
        self.assertFalse(result.supervisor_exited)
        self.assertFalse(result.ok)
        self.assertEqual(len(backend_calls), 1)
        again = guardian.handoff(
            self.report, self.request, self.before, self.after, execute=True,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
            recovery_capture=lambda: self.recovery, recovery_witness=self.witness,
        )
        self.assertEqual(again.state, "already_consumed")
        self.assertEqual(len(backend_calls), 1)

    def test_backend_exception_is_unknown_and_no_replay(self):
        calls = []
        def backend(_request):
            calls.append(1)
            raise RuntimeError("fake uncertain launch")
        guardian = self.make_guardian(backend=backend, reacquire=lambda _: {"reacquired": True})
        result = guardian.handoff(
            self.report, self.request, self.before, self.after, execute=True,
            before_task_witness=self.task_witness, after_task_witness=self.task_witness,
            recovery_capture=lambda: self.recovery, recovery_witness=self.witness,
        )
        self.assertEqual(result.state, "unknown")
        self.assertTrue(result.backend_called)
        again = guardian.handoff(
            self.report, self.request, self.before, self.after, execute=True,
            before_task_witness=self.task_witness, after_task_witness=self.task_witness,
            recovery_capture=lambda: self.recovery, recovery_witness=self.witness,
        )
        self.assertEqual(again.state, "already_consumed")
        self.assertEqual(calls, [1])

    def test_recovery_is_required_and_process_state_is_not_success(self):
        backend = lambda _request: {
            "state": "stopped", "terminal": True, "stopped": True,
            "toggle_count": 1, "inputs_released": True,
            "input_sent": True, "supervisor_exited": True,
        }
        guardian = self.make_guardian(backend=backend, reacquire=lambda _: {"reacquired": True})
        result = guardian.handoff(
            self.report, self.request, self.before, self.after, execute=True,
            before_enemy_witness=self.witness, after_enemy_witness=self.witness,
        )
        self.assertEqual(result.state, "recovery_required")
        self.assertFalse(result.ok)
        self.assertFalse(result.ownership_reacquired)

    def test_request_file_reader_uses_injected_strict_validator_without_live_side_effects(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "request.json"
            path.write_text(json.dumps(self.request), encoding="utf-8")
            loaded = read_validated_request(path, validator=self.check_request)
            self.assertEqual(loaded, self.request)
            path.write_text(json.dumps(dict(self.request, unknown=True)), encoding="utf-8")
            with self.assertRaises(FollowGuardianError):
                read_validated_request(path, validator=self.check_request)


if __name__ == "__main__":
    unittest.main()
