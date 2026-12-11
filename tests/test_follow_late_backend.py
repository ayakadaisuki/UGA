from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

from uga.follow_late_backend import (
    make_bgi_supervisor_backend,
    make_teleport_backend,
    transfer_teleport,
)

ROOT = Path(__file__).resolve().parents[1]
INFRA = ROOT / "artifacts" / "lumine2-photo-event-20261205"


def main_request(request_id="combat-test-001", *, context="stopped_controller", pid=7654321):
    return {
        "event": "main_agent_combat_handoff_requested",
        "source": "main_agent",
        "request_id": request_id,
        "ts": time.time(),
        "reason": "offline fake-only integration test",
        "raw_toggle_sent": False,
        "model_request_observed": False,
        "requires_controller_exit_and_bgi_state_check": True,
        "controller_context": context,
        "stopped_controller_pid": pid if context == "stopped_controller" else None,
        "game_pid": 123456,
        "game_hwnd": 1234567,
        "evidence_path": str((ROOT / "artifacts" / "director-20261207" / "fake-evidence.png").resolve()),
        "evidence_sha256": "0" * 64,
    }


def successful_report(request_id, *, toggles=1, status="ended"):
    return {
        "event": "supervised_bgi_handoff",
        "request_id": request_id,
        "toggles": [{"down_accepted": True, "up_accepted": True} for _ in range(toggles)],
        "parser": {"status": status, "started": True, "task_confirmed": True,
                   "stopped": True, "ignored_later_tasks": 0,
                   "outcome": "ended_without_logged_error" if status == "ended" else status},
    }


class FakeProcess:
    def __init__(self, polls):
        self.polls = list(polls)
        self.terminated = False

    def poll(self):
        if len(self.polls) > 1:
            return self.polls.pop(0)
        return self.polls[0]

    def terminate(self):
        self.terminated = True
        raise AssertionError("backend must not kill an uncertain supervisor")


class Handoff:
    def __init__(self, release=None, reacquire=None):
        self.release_result = release or {"released": True, "inputs_released": True, "owner_after": "none"}
        self.reacquire_result = reacquire or {"reacquired": True, "owner": "live_io"}
        self.calls = []

    def release(self):
        self.calls.append("release")
        return self.release_result

    def reacquire(self, receipt):
        self.calls.append(("reacquire", receipt.get("state")))
        return self.reacquire_result


class FollowLateBackendTests(unittest.TestCase):
    def create_supervisor_files(self, directory):
        supervisor_dir = directory / "infra"
        supervisor_dir.mkdir()
        supervisor = supervisor_dir / "bgi_supervisor.py"
        supervisor.write_text("# fake command target; never executed by these tests\n", encoding="utf-8")
        python = directory / "python.exe"
        python.write_bytes(b"fake executable placeholder")
        return supervisor_dir, supervisor, python

    def test_bgi_callback_waits_for_exited_controller_then_normalizes_one_terminal_toggle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            supervisor_dir, supervisor, python = self.create_supervisor_files(root)
            polls = []
            fake_clock = [0.0]
            def pid_exists(pid):
                polls.append(pid)
                return len(polls) == 1
            def sleep(seconds):
                fake_clock[0] += seconds
            def clock():
                return fake_clock[0]
            child = FakeProcess([None, 0])
            commands = []
            def popen(command, **kwargs):
                commands.append((command, kwargs))
                run_id = command[command.index("--run-id") + 1]
                (supervisor_dir / f"{run_id}.bgi.json").write_text(
                    json.dumps(successful_report("combat-test-001")), encoding="utf-8")
                return child
            callback = make_bgi_supervisor_backend(
                python_executable=python, supervisor_path=supervisor,
                run_root=root / "runs", main_request_path=INFRA / "bgi_main_request.py",
                pid_exists=pid_exists, popen=popen, clock=clock, sleep=sleep,
                controller_exit_timeout_s=1, wait_timeout_s=5, poll_s=.1)
            result = callback(main_request())
            self.assertEqual(polls, [7654321, 7654321])
            self.assertEqual(len(commands), 1)
            self.assertIn("--allow-main-agent-request", commands[0][0])
            self.assertEqual(result["state"], "stopped")
            self.assertTrue(result["stopped"])
            self.assertEqual(result["toggle_count"], 1)
            self.assertTrue(result["inputs_released"])
            self.assertTrue(result["supervisor_exited"])
            self.assertFalse(child.terminated)

    def test_live_or_self_controller_never_launches_supervisor_and_no_controller_needs_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            supervisor_dir, supervisor, python = self.create_supervisor_files(root)
            calls = []
            fake_clock = [0.0]
            def sleep(seconds):
                fake_clock[0] += seconds
            callback = make_bgi_supervisor_backend(
                python_executable=python, supervisor_path=supervisor,
                run_root=root / "runs", main_request_path=INFRA / "bgi_main_request.py",
                pid_exists=lambda _pid: True, popen=lambda *_a, **_k: calls.append("spawn"),
                clock=lambda: fake_clock[0], sleep=sleep,
                controller_exit_timeout_s=.2, wait_timeout_s=5, poll_s=.1)
            result = callback(main_request("combat-live-001"))
            self.assertEqual(result["state"], "unknown")
            self.assertFalse(calls)
            # No-controller is not a bypass: without an independent witness it is refused.
            result2 = callback(main_request("combat-none-001", context="no_controller"))
            self.assertEqual(result2["state"], "unknown")
            self.assertFalse(calls)
            raising = make_bgi_supervisor_backend(
                python_executable=python, supervisor_path=supervisor,
                run_root=root / "runs-raising", main_request_path=INFRA / "bgi_main_request.py",
                verify_no_controller=lambda: (_ for _ in ()).throw(RuntimeError("indeterminate")),
                popen=lambda *_a, **_k: calls.append("raising"),
                controller_exit_timeout_s=.2, wait_timeout_s=5, poll_s=.1)
            result3 = raising(main_request("combat-none-raising-001", context="no_controller"))
            self.assertEqual(result3["state"], "unknown")
            self.assertFalse(calls)

    def test_bgi_bad_report_and_wait_timeout_are_unknown_never_replayed_or_killed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            supervisor_dir, supervisor, python = self.create_supervisor_files(root)
            child = FakeProcess([None])
            calls = []
            def popen(command, **kwargs):
                calls.append(command)
                run_id = command[command.index("--run-id") + 1]
                (supervisor_dir / f"{run_id}.bgi.json").write_text(
                    json.dumps(successful_report("combat-bad-001", toggles=2)), encoding="utf-8")
                return child
            fake_clock = [0.0]
            callback = make_bgi_supervisor_backend(
                python_executable=python, supervisor_path=supervisor,
                run_root=root / "runs", main_request_path=INFRA / "bgi_main_request.py",
                pid_exists=lambda _pid: False, popen=popen,
                clock=lambda: fake_clock[0], sleep=lambda s: fake_clock.__setitem__(0, fake_clock[0] + s),
                controller_exit_timeout_s=.1, wait_timeout_s=.2, poll_s=.1)
            timed = callback(main_request("combat-wait-001"))
            self.assertEqual(timed["state"], "unknown")
            self.assertFalse(child.terminated)
            # It is consumed even though the first outcome was uncertain.
            again = callback(main_request("combat-wait-001"))
            self.assertEqual(again["state"], "unknown")
            self.assertEqual(len(calls), 1)
            # A fresh callback instance is also blocked by the durable claim.
            fresh_callback = make_bgi_supervisor_backend(
                python_executable=python, supervisor_path=supervisor,
                run_root=root / "runs-fresh", main_request_path=INFRA / "bgi_main_request.py",
                pid_exists=lambda _pid: False, popen=lambda *_a, **_k: calls.append("replay"),
                controller_exit_timeout_s=.1, wait_timeout_s=1, poll_s=.1)
            fresh = fresh_callback(main_request("combat-wait-001"))
            self.assertEqual(fresh["state"], "unknown")
            self.assertEqual(len(calls), 1)
            # A different request whose supervisor exited but report is invalid is also unknown.
            child2 = FakeProcess([0])
            def bad_report(command, **kwargs):
                calls.append(command)
                run_id = command[command.index("--run-id") + 1]
                (supervisor_dir / f"{run_id}.bgi.json").write_text(
                    json.dumps(successful_report("wrong-id", toggles=2)), encoding="utf-8")
                return child2
            callback2 = make_bgi_supervisor_backend(
                python_executable=python, supervisor_path=supervisor,
                run_root=root / "runs2", main_request_path=INFRA / "bgi_main_request.py",
                pid_exists=lambda _pid: False, popen=bad_report,
                clock=lambda: 0.0, sleep=lambda _s: None,
                controller_exit_timeout_s=.1, wait_timeout_s=1, poll_s=.1)
            invalid = callback2(main_request("combat-bad-002"))
            self.assertEqual(invalid["state"], "unknown")

    def test_transfer_teleport_release_backend_terminal_reacquire_once(self):
        calls = []
        handoff = Handoff()
        def backend(destination):
            calls.append(destination)
            return {"state": "returned", "terminal": True, "input_sent": True,
                    "inputs_released": True, "arrival_verified": False}
        transfer = transfer_teleport(backend, handoff)
        first = transfer("Test Point")
        second = transfer("Test Point")
        self.assertEqual(first["state"], "returned")
        self.assertTrue(first["ownership_reacquired"])
        self.assertEqual(calls, ["Test Point"])
        self.assertEqual(handoff.calls, ["release", ("reacquire", "returned")])
        self.assertFalse(second["ownership_reacquired"])

    def test_transfer_teleport_unknown_release_and_reacquire_fail_closed(self):
        calls = []
        blocked = Handoff(release={"released": False, "inputs_released": False, "owner_after": "live_io"})
        wrapped = transfer_teleport(lambda dest: calls.append(dest) or {
            "state": "returned", "terminal": True, "input_sent": True, "inputs_released": True}, blocked)
        result = wrapped("Test")
        self.assertEqual(result["state"], "ownership_unknown")
        self.assertFalse(calls)
        self.assertEqual(blocked.calls, ["release"])

        no_release = Handoff()
        wrapped = transfer_teleport(lambda dest: calls.append(dest) or {
            "state": "wait_timeout", "terminal": False, "input_sent": True, "inputs_released": False}, no_release)
        result = wrapped("Test")
        self.assertEqual(result["state"], "unknown")
        self.assertEqual(no_release.calls, ["release"])
        self.assertEqual(calls, ["Test"])

        failed_reacquire = Handoff(reacquire={"reacquired": False})
        wrapped = transfer_teleport(lambda _dest: {
            "state": "error", "terminal": True, "input_sent": True, "inputs_released": True}, failed_reacquire)
        result = wrapped("Test")
        self.assertEqual(result["state"], "ownership_unknown")
        self.assertFalse(result["ownership_reacquired"])
        self.assertEqual(failed_reacquire.calls, ["release", ("reacquire", "error")])

    def test_existing_bgi_teleport_adapter_requires_terminal_inactive_native_step(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "script"
            script.mkdir()
            (script / "manifest.json").write_text(json.dumps({"name": "UGA BetterGI Harness", "version": "0.2.0"}), encoding="utf-8")
            waypoint_file = root / "tp.json"
            waypoint_file.write_text(json.dumps({"data": [{"mapName": "Map", "points": [
                {"name": "Test Point", "type": "TeleportWaypoint", "country": "Test",
                 "areas": ["Area"], "position": [1, 2, 3], "tranPosition": [1, 2, 3]}
            ]}]}), encoding="utf-8")
            class Bridge:
                def __init__(self, state):
                    self.script = script
                    self.state = state
                    self.sent = []
                def submit(self, operations, **kwargs):
                    self.sent.append((operations, kwargs))
                    return {"state": "queued", "request_id": "teleport-0001"}
                def start(self, request_id):
                    self.sent.append(("start", request_id))
                    return {"state": "launch_requested", "request_id": request_id}
                def wait(self, request_id, timeout_s):
                    return {"state": self.state, "request_id": request_id,
                            "steps": [{"op": "teleport_point", "state": "returned",
                                       "native_call_active": False, "native_returned_at_ms": 1000}]}
            bridge = Bridge("returned")
            backend = make_teleport_backend(bridge, waypoint_path=waypoint_file)
            result = backend("Test Point")
            self.assertEqual(result["state"], "returned")
            self.assertTrue(result["terminal"])
            self.assertTrue(result["input_sent"])
            self.assertTrue(result["inputs_released"])
            self.assertFalse(result["arrival_verified"])
            self.assertEqual(len(bridge.sent), 2)
            self.assertEqual(bridge.sent[0][0][0]["op"], "teleport_point")

            timeout_bridge = Bridge("wait_timeout")
            result = make_teleport_backend(timeout_bridge, waypoint_path=waypoint_file)("Test Point")
            self.assertEqual(result["state"], "unknown")
            self.assertFalse(result["terminal"])
            self.assertFalse(result["inputs_released"])


if __name__ == "__main__":
    unittest.main()
