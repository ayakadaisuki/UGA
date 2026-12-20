"""Offline tests: mocked processes/models/native input; in-process MCP dispatch only."""
import base64
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import director_newapi_lumine2 as director
from scripts import mcp_follow as follow
from uga.mcp_server import MCPController, MCPServer

TARGET = "123:0xABC"
OBSERVATION = {"target": TARGET, "capture_id": "a" * 32, "hud": {"ui_mode": "world_gameplay", "hp_ratio": 0.9, "low_hp": False},
               "map": {"open": False}}
DEVICE_OBSERVATION = {"target": TARGET, "capture_id": "b" * 32, "hud": {"ui_mode": "device_aim", "hp_ratio": None, "low_hp": False},
                      "map": {"open": False, "reason": "device_aim_hud"}}
NATIVE = {"target": TARGET, "foreground": True, "held_inputs": [], "competing_controllers": []}
DELEGATION = {"ok": True, "stop_reason": "step_budget", "inputs_released": True,
              "actions_rejected": 0, "actions_uncertain": 0, "recoverable_stop": False,
              "handoff": False, "observation": OBSERVATION, "success_verified": False}


class FakeClient:
    """Use the actual server dispatcher/schema, with an entirely mocked controller."""

    def __init__(self, evidence, effects=None):
        self.evidence, self.effects = evidence, effects or {}
        self.calls, self.tools, self.closed, self.active = [], {}, False, False
        controller = self.controller = Mock()
        controller.inspect_follow_guide.side_effect = self.inspect
        controller.list_game_windows.return_value = {"windows": [{"target": TARGET}]}
        controller.select_game_target.side_effect = lambda target: {"selected": target}
        controller.observe_game.return_value = (deepcopy(OBSERVATION), None)
        controller.start_lumine2.side_effect = self.start
        controller.status.side_effect = self.status
        controller.stop_lumine2.side_effect = self.stop
        controller.delegate_lumine2.return_value = (deepcopy(DELEGATION), None)
        controller.execute_uga_action.return_value = ({"result": {"ok": True}, "observation": deepcopy(OBSERVATION)}, None)
        self.server = MCPServer(controller)

    def initialize(self):
        result = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})["result"]
        self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = self.server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]
        self.tools = {tool["name"]: tool for tool in deepcopy(listed["tools"])}
        return result

    def inspect(self, guide=None, block=None, reference=None):
        if guide is None:
            return {"available": False, "guide_ids": [follow.DEFAULT_GUIDE, "grinn-npc-short"]}, None
        data = {"available": True, "guide_id": guide}
        if block:
            data["block"] = {"id": block, "runnable": True, "blocked": False, "blocked_prerequisites": []}
        else:
            data["stages"] = [{"id": "start"}, {"id": "next"}]
        return data, None

    def start(self, focus, task, guide):
        self.active = True
        return {"started": True, "target": TARGET, "follow_guide_id": guide,
                "runtime_controller_state": {"status": "no_competing_controller"},
                "server_reset": [{"success": True}]}

    def status(self):
        return {"active": self.active, "target": TARGET, "foreground": True, "held_inputs": []}

    def stop(self):
        self.active = False
        return {"stopped": True, "inputs_released": True, "release_error": None}

    def call(self, name, **arguments):
        self.calls.append((name, deepcopy(arguments)))
        message = {"jsonrpc": "2.0", "id": len(self.calls), "method": "tools/call",
                   "params": {"name": name, "arguments": arguments}}
        self.evidence.save(f"fake-{len(self.calls):03}-request", message)
        if name in self.effects:
            effect = self.effects[name]
            if isinstance(effect, BaseException):
                self.evidence.save(f"fake-{len(self.calls):03}-error", {"error": str(effect)})
                raise effect
            data = effect(self, arguments) if callable(effect) else deepcopy(effect)
            self.evidence.save(f"fake-{len(self.calls):03}-result", data)
            return data
        reply = self.server.handle(message)
        self.evidence.save(f"fake-{len(self.calls):03}-reply", reply)
        result = reply["result"]
        if result.get("isError"):
            raise follow.FollowError(result["content"][0]["text"])
        return result["structuredContent"]

    def close(self):
        self.closed = True
        return {"returncode": 0, "forced": False}


class FollowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="uga-mcp-follow-test-")
        self.addCleanup(self.temp.cleanup)
        self.index = 0

    def run_follow(self, request, execute=False, effects=None, native=None):
        self.index += 1
        directory = Path(self.temp.name) / f"run-{self.index}"
        clients = []

        def factory(evidence):
            client = FakeClient(evidence, effects)
            clients.append(client)
            return client

        with patch.object(follow, "native_state", side_effect=native or (lambda target: deepcopy(NATIVE))) as probe:
            summary = follow.run(request, execute=execute, run_dir=directory, client_factory=factory)
        self.assertTrue(clients[0].closed)
        self.assertEqual(json.loads((directory / "summary.json").read_text("utf-8")), summary)
        return summary, clients[0], probe

    def execution(self, **updates):
        request = {"target": TARGET, "ops": [{"objective": "当前地标", "max_batches": 1},
                                             {"kind": "wait", "ms": 100}]}
        request.update(updates)
        return request

    def names(self, client):
        return [name for name, _ in client.calls]

    def assert_cleaned(self, summary, client):
        self.assertEqual(self.names(client)[-2:], ["stop_lumine2", "lumine2_status"])
        self.assertTrue(summary["release_verified"])
        self.assertFalse(client.active)

    def test_default_is_observation_only_even_with_legacy_ops(self):
        summary, client, probe = self.run_follow(self.execution(reference=0))
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["ignored_ops"], 2)
        self.assertEqual(summary["operations_attempted"], 0)
        self.assertEqual(self.names(client), ["inspect_follow_guide", "list_game_windows",
                                            "select_game_target", "observe_game"])
        self.assertEqual(client.calls[0][1], {"follow_guide": follow.DEFAULT_GUIDE,
                                             "follow_block": follow.DEFAULT_BLOCK, "reference_index": 0})
        probe.assert_not_called()
        client.controller.start_lumine2.assert_not_called()
        client.controller.delegate_lumine2.assert_not_called()
        client.controller.stop_lumine2.assert_not_called()

    def test_other_guide_without_target_is_a_pure_local_query(self):
        summary, client, probe = self.run_follow({"guide": "grinn-npc-short"})
        self.assertTrue(summary["ok"])
        self.assertEqual(client.calls, [("inspect_follow_guide", {"follow_guide": "grinn-npc-short"})])
        self.assertIn("stages", summary["guide"])
        probe.assert_not_called()

    def test_no_guide_never_uses_legacy_guide_or_block(self):
        for guide in (None, ""):
            for execute in (False, True):
                with self.subTest(guide=guide, execute=execute):
                    summary, client, probe = self.run_follow(self.execution(guide=guide), execute=execute)
                    self.assertTrue(summary["ok"], summary["errors"])
                    self.assertNotIn("inspect_follow_guide", self.names(client))
                    for _, args in client.calls:
                        self.assertNotIn("follow_guide", args)
                        self.assertNotIn("follow_block", args)
                    if execute:
                        self.assertEqual(summary["operations_completed"], 2)
                        self.assertGreaterEqual(probe.call_count, 4)
                        self.assert_cleaned(summary, client)
                    else:
                        probe.assert_not_called()

    def test_no_target_and_no_guide_only_discovers_guides(self):
        summary, client, probe = self.run_follow({"guide": None})
        self.assertTrue(summary["ok"])
        self.assertEqual(client.calls, [("inspect_follow_guide", {})])
        probe.assert_not_called()

    def test_execute_without_ops_does_not_start_or_stop_a_controller(self):
        summary, client, probe = self.run_follow({"guide": "grinn-npc-short", "target": TARGET}, execute=True)
        self.assertTrue(summary["ok"])
        self.assertNotIn("start_lumine2", self.names(client))
        self.assertNotIn("stop_lumine2", self.names(client))
        probe.assert_not_called()

    def test_focus_once_is_strictly_boolean_and_defaults_to_false(self):
        self.assertIs(follow.normalize_request({})["focus_once"], False)
        for value in (None, 0, 1, "true", [], {}):
            with self.subTest(value=value), patch.object(follow, "StdioMCP") as launch:
                with self.assertRaisesRegex(follow.FollowError, "focus_once must be a boolean"):
                    follow.run({"focus_once": value}, execute=True)
                launch.assert_not_called()

    def test_read_only_and_empty_ops_ignore_startup_focus(self):
        summary, client, probe = self.run_follow(self.execution(focus_once=True))
        self.assertTrue(summary["ok"])
        self.assertNotIn("start_lumine2", self.names(client))
        probe.assert_not_called()
        summary, client, probe = self.run_follow(self.execution(focus_once=True, ops=[]), True)
        self.assertTrue(summary["ok"])
        self.assertNotIn("start_lumine2", self.names(client))
        self.assertNotIn("stop_lumine2", self.names(client))
        probe.assert_not_called()

    def test_startup_focus_is_forwarded_once_and_all_ops_explicitly_disable_it(self):
        for focus_once in (False, True):
            native = [{**NATIVE, "foreground": not focus_once}, NATIVE, NATIVE, NATIVE]
            with self.subTest(focus_once=focus_once):
                summary, client, probe = self.run_follow(
                    self.execution(focus_once=focus_once), True, native=native)
                self.assertTrue(summary["ok"], summary["errors"])
                self.assertEqual(probe.call_count, 4)
                starts = [args for name, args in client.calls if name == "start_lumine2"]
                self.assertEqual(len(starts), 1)
                self.assertIs(starts[0]["focus_once"], focus_once)
                for name, args in client.calls:
                    if name in {"delegate_lumine2", "execute_uga_action"}:
                        self.assertIs(args["focus_once"], False)
                self.assert_cleaned(summary, client)

    def test_startup_focus_never_bypasses_target_keys_or_competing_checks(self):
        for unsafe in ({"target": "999:0x1"}, {"foreground": None}, {"held_inputs": [87]},
                       {"held_inputs": None}, {"competing_controllers": [{"pid": 1}]},
                       {"competing_controllers": None}):
            with self.subTest(unsafe=unsafe):
                summary, client, _ = self.run_follow(
                    self.execution(focus_once=True), True,
                    native=lambda target: {**NATIVE, "foreground": False, **unsafe})
                self.assertFalse(summary["ok"])
                self.assertNotIn("start_lumine2", self.names(client))
                self.assertNotIn("stop_lumine2", self.names(client))

    def test_startup_focus_does_not_allow_mid_session_refocus_or_unsafe_input(self):
        for unsafe in ({"foreground": False}, {"held_inputs": [87]},
                       {"competing_controllers": [{"pid": 1}]}):
            with self.subTest(unsafe=unsafe):
                summary, client, _ = self.run_follow(
                    self.execution(focus_once=True), True,
                    native=[{**NATIVE, "foreground": False}, NATIVE, {**NATIVE, **unsafe}, NATIVE])
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_completed"], 1)
                self.assertNotIn("execute_uga_action", self.names(client))
                self.assertEqual(self.names(client).count("start_lumine2"), 1)
                self.assert_cleaned(summary, client)

    def test_mcp_must_confirm_foreground_after_startup_focus(self):
        def status(client, arguments):
            return {**client.status(), "foreground": not client.active}

        summary, client, _ = self.run_follow(
            self.execution(focus_once=True), True, {"lumine2_status": status})
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["operations_attempted"], 0)
        self.assertEqual(self.names(client).count("start_lumine2"), 1)
        self.assert_cleaned(summary, client)

    def test_handoff_blocks_all_remaining_ops_and_goes_directly_to_cleanup(self):
        receipt = {**deepcopy(DELEGATION), "handoff": True, "stop_reason": "movement_landmark_handoff"}
        summary, client, _ = self.run_follow(self.execution(), True, {"delegate_lumine2": receipt})
        self.assertTrue(summary["ok"], summary["errors"])
        self.assertTrue(summary["handoff"])
        self.assertEqual(summary["operations_attempted"], 1)
        self.assertNotIn("execute_uga_action", self.names(client))
        self.assertEqual(self.names(client)[-3:], ["delegate_lumine2", "stop_lumine2", "lumine2_status"])
        self.assertFalse(summary["success_verified"])
        self.assert_cleaned(summary, client)

    def test_unverified_model_stop_does_not_advance_to_the_next_op(self):
        receipt = {**deepcopy(DELEGATION), "stop_reason": "model_requested_stop_unverified"}
        summary, client, _ = self.run_follow(self.execution(), True, {"delegate_lumine2": receipt})
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["operations_attempted"], 1)
        self.assert_cleaned(summary, client)

    def test_device_aim_allows_only_look_wait_and_space_with_hidden_hp(self):
        request = self.execution(ops=[{"kind": "look", "dx": 350, "dy": -310},
                                      {"kind": "wait", "ms": 100},
                                      {"kind": "key_tap", "key": "space", "ms": 1000}])
        effects = {"observe_game": DEVICE_OBSERVATION,
                   "execute_uga_action": {"result": {"ok": True}, "observation": DEVICE_OBSERVATION}}
        summary, client, _ = self.run_follow(request, True, effects)
        self.assertTrue(summary["ok"], summary["errors"])
        self.assertEqual(summary["operations_completed"], 3)
        self.assertNotIn("delegate_lumine2", self.names(client))
        self.assertFalse(summary["success_verified"])
        self.assert_cleaned(summary, client)

    def test_device_aim_rejects_every_other_action_before_dispatch(self):
        invalid_ops = [{"objective": "camera only", "walk_keys": []},
                       {"objective": "walk", "walk_keys": ["W"]},
                       {"kind": "walk", "direction": "w"}, {"kind": "turn", "deg": 10},
                        {"kind": "key_tap", "key": "f"}, {"kind": "key_tap", "key": "w"},
                        {"kind": "combat_round"}, {"kind": "teleport_waypoint", "target": "test"},
                        {"kind": "look"}, {"kind": "wait", "ms": 40},
                        {"kind": "look", "dx": 10, "key": "w"},
                        {"kind": "key_tap", "key": "space", "ms": 1501}]
        for op in invalid_ops:
            with self.subTest(op=op):
                summary, client, _ = self.run_follow(
                    self.execution(ops=[op]), True, {"observe_game": DEVICE_OBSERVATION})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_attempted"], 0)
                self.assertNotIn("delegate_lumine2", self.names(client))
                self.assertNotIn("execute_uga_action", self.names(client))
                self.assert_cleaned(summary, client)

    def test_device_aim_camera_limit_is_400_pixels_per_axis(self):
        follow.check_operation("device_aim", "execute_uga_action",
                               {"kind": "look", "dx": 400, "dy": -400})
        with self.assertRaises(follow.FollowError):
            follow.check_operation("device_aim", "execute_uga_action",
                                   {"kind": "look", "dx": 401, "dy": 0})
        with self.assertRaises(follow.FollowError):
            follow.check_operation("device_aim", "execute_uga_action",
                                   {"kind": "look", "dx": 0, "dy": -401})

    def test_device_entry_exit_are_observed_not_assumed_from_keys(self):
        current = deepcopy(OBSERVATION)

        def observe(client, arguments):
            return deepcopy(current)

        def action(client, arguments):
            nonlocal current
            if arguments.get("key") == "f":
                current = deepcopy(DEVICE_OBSERVATION)
            elif arguments.get("key") == "space":
                current = deepcopy(OBSERVATION)
            return {"result": {"ok": True}, "observation": deepcopy(current)}

        request = self.execution(ops=[{"kind": "key_tap", "key": "f"},
                                      {"kind": "look", "dx": 10},
                                      {"kind": "key_tap", "key": "space", "ms": 1000},
                                      {"kind": "walk", "direction": "w"}])
        summary, client, _ = self.run_follow(
            request, True, {"observe_game": observe, "execute_uga_action": action})
        self.assertTrue(summary["ok"], summary["errors"])
        self.assertEqual(summary["operations_completed"], 4)
        self.assert_cleaned(summary, client)

    def test_space_receipt_or_stale_world_receipt_cannot_authorize_walking(self):
        for initial, ops, receipt_observation in (
                (DEVICE_OBSERVATION, [{"kind": "key_tap", "key": "space", "ms": 1000}], DEVICE_OBSERVATION),
                (OBSERVATION, [{"kind": "wait", "ms": 100}], OBSERVATION)):
            observations = iter([initial, initial, DEVICE_OBSERVATION])
            with self.subTest(initial=initial["hud"]["ui_mode"]):
                summary, client, _ = self.run_follow(
                    self.execution(ops=ops + [{"kind": "walk", "direction": "w"}]), True,
                    {"observe_game": lambda client, args: deepcopy(next(observations)),
                     "execute_uga_action": {"result": {"ok": True}, "observation": receipt_observation}})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_completed"], 1)
                self.assertEqual(self.names(client).count("execute_uga_action"), 1)
                self.assert_cleaned(summary, client)

    def test_device_aim_map_and_known_bad_hp_are_not_exempt_from_safety(self):
        invalid = [{**DEVICE_OBSERVATION, "map": {"open": value}} for value in (True, None, 0)]
        invalid += [{**DEVICE_OBSERVATION, "hud": {**DEVICE_OBSERVATION["hud"], **fields}}
                    for fields in ({"low_hp": True}, {"low_hp": None}, {"hp_ratio": 0.2},
                                   {"hp_ratio": float("nan")}, {"hp_ratio": True}, {"hp_ratio": "0.9"},
                                   {"ui_mode": "unknown"}, {"ui_mode": "menu_or_overlay"})]
        invalid += [{**DEVICE_OBSERVATION, "target": "999:0x1"}]
        for observation in invalid:
            with self.subTest(observation=observation), self.assertRaises(follow.FollowError):
                follow.check_observation(observation, TARGET)

    def test_device_exit_requires_fresh_verified_world_hp(self):
        for observation in ({**OBSERVATION, "hud": {"ui_mode": "world_gameplay", "hp_ratio": None, "low_hp": False}},
                            {**OBSERVATION, "hud": {"ui_mode": "world_gameplay", "hp_ratio": 0.2, "low_hp": True}},
                            {**OBSERVATION, "hud": {"ui_mode": "unknown", "low_hp": False}}):
            with self.subTest(observation=observation):
                summary, client, _ = self.run_follow(
                    self.execution(ops=[{"kind": "key_tap", "key": "space", "ms": 1000},
                                        {"kind": "walk", "direction": "w"}]), True,
                    {"observe_game": DEVICE_OBSERVATION,
                     "execute_uga_action": {"result": {"ok": True}, "observation": observation}})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_attempted"], 1)
                self.assertEqual(self.names(client)[-3:], ["execute_uga_action", "stop_lumine2", "lumine2_status"])
                self.assert_cleaned(summary, client)

    def test_errors_rejections_and_uncertainty_cannot_continue(self):
        errors = [follow.FollowError("tool isError"), RuntimeError("JSON-RPC error"),
                  {**DELEGATION, "ok": False}, {**DELEGATION, "inputs_released": False},
                  {**DELEGATION, "actions_rejected": 1}, {**DELEGATION, "actions_uncertain": 1},
                  {**DELEGATION, "recoverable_stop": True, "stop_reason": "model_error"},
                  {**DELEGATION, "stop_reason": "model_error"},
                  {**DELEGATION, "stop_reason": "unexpected_stop"},
                  {**DELEGATION, "observation": {**OBSERVATION, "hud": {"low_hp": True}}}]
        for error in errors:
            with self.subTest(error=error):
                summary, client, _ = self.run_follow(self.execution(), True, {"delegate_lumine2": error})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_attempted"], 1)
                self.assertNotIn("execute_uga_action", self.names(client))
                self.assert_cleaned(summary, client)

    def director_receipt(self, rejected_steps=(1,), model_calls=2, stop_reason="step_budget"):
        """Exercise the real director/MCP wrappers, replacing every runtime collaborator."""
        events = []
        for step in range(1, model_calls + 1):
            events.append({"event": "decision", "step": step, "tool": "uga_look", "arguments": {"dx": 10}})
            if step in rejected_steps:
                events.append({"event": "tool_rejected", "step": step,
                               "result": {"ok": False, "error": "camera delta; validation"}})
            else:
                events.append({"event": "post_action_observation", "step": step, "player_translated": False})
        report = {"stop_reason": stop_reason, "model_calls": model_calls,
                  "actions_sent": model_calls - len(rejected_steps), "actions_uncertain": 0, "events": events}
        controller = MCPController()
        controller.target = director.WindowRef.parse(TARGET)
        driver = Mock(held=set(), journal=[])
        delegate = director.Lumine2Delegate(
            target=controller.target, driver=driver,
            route=director.Route("http://127.0.0.1:18101/v1", "Lumine2", "lumine2_native_movement", 9),
            run_dir=Path(self.temp.name), action_lease=None, guard=Mock())
        controller.session = {"driver": driver, "delegate": delegate}
        with patch.object(director, "run_agent", return_value=report), \
             patch.object(director, "_adapter", return_value=Mock()), \
             patch.object(controller, "_focus_target"), \
             patch("uga.mcp_server._observation", return_value=(deepcopy(OBSERVATION), None)):
            receipt, _ = controller.delegate_lumine2("offline fixture", model_calls, focus_once=False)
        return receipt

    def test_real_flattened_receipt_allows_confirmed_historical_rejections(self):
        for rejected_steps, model_calls in (((1,), 2), ((1, 3), 4)):
            with self.subTest(rejected_steps=rejected_steps):
                receipt = self.director_receipt(rejected_steps, model_calls)
                self.assertNotIn("result", receipt)
                self.assertEqual(receipt["actions_rejected"], len(rejected_steps))
                self.assertEqual(receipt["progress"], "camera_or_key_only")
                summary, client, _ = self.run_follow(self.execution(), True, {"delegate_lumine2": receipt})
                self.assertTrue(summary["ok"], summary["errors"])
                self.assertEqual(summary["operations_completed"], 2)
                self.assertIn("execute_uga_action", self.names(client))
                self.assertFalse(summary["success_verified"])
                self.assert_cleaned(summary, client)

    def test_last_batch_rejection_cannot_be_cleared_by_earlier_success_or_movement(self):
        for stop_reason in ("step_budget", "movement_rejected_handoff"):
            for progress in ("camera_or_key_only", "moved"):
                with self.subTest(stop_reason=stop_reason, progress=progress):
                    receipt = self.director_receipt((2,), 2, stop_reason)
                    receipt.update(progress=progress, player_translated=progress == "moved")
                    summary, client, _ = self.run_follow(self.execution(), True, {"delegate_lumine2": receipt})
                    self.assertFalse(summary["ok"])
                    self.assertEqual(summary["operations_completed"], 0)
                    self.assertEqual(self.names(client)[-3:], ["delegate_lumine2", "stop_lumine2", "lumine2_status"])
                    self.assert_cleaned(summary, client)

    def test_historical_rejections_require_complete_consistent_recovery_evidence(self):
        recovered = self.director_receipt()
        for fields in ({"rejections": None}, {"rejections": []}, {"actions_rejected": 2},
                       {"actions_rejected": 0}, {"actions_rejected": True}, {"actions_rejected": -1},
                       {"model_calls": None}, {"model_calls": True}, {"model_calls": 0},
                       {"actions_sent": None}, {"actions_sent": 0}, {"actions_sent": True}, {"actions_sent": 2},
                       {"rejections": ["unknown"]},
                       {"rejections": [{"error": "camera delta"}]}, {"rejections": [{"step": True}]},
                       {"rejections": [{"step": 0}]}, {"rejections": [{"step": 3}]},
                       {"stop_reason": "model_requested_stop_unverified"},
                       {"stop_reason": "model_error", "recoverable_stop": True},
                       {"inputs_released": False}, {"inputs_released": None}, {"release_error": "OSError"},
                       {"actions_uncertain": 1}, {"actions_uncertain": None}, {"actions_uncertain": True},
                       {"progress": "action_rejected"}, {"error": "runtime failure"}, {"ok": False}):
            with self.subTest(fields=fields):
                summary, client, _ = self.run_follow(
                    self.execution(), True, {"delegate_lumine2": {**recovered, **fields}})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_attempted"], 1)
                self.assertNotIn("execute_uga_action", self.names(client))
                self.assert_cleaned(summary, client)
        receipt = deepcopy(recovered)
        del receipt["inputs_released"]
        with self.assertRaises(follow.FollowError):
            follow.receipt_stop(receipt, "delegate_lumine2")

    def test_recovered_handoff_still_goes_directly_to_cleanup(self):
        receipt = {**self.director_receipt(), "handoff": True,
                   "handoff_evidence": {"reason": "inspect current view"}}
        summary, client, _ = self.run_follow(self.execution(), True, {"delegate_lumine2": receipt})
        self.assertTrue(summary["ok"], summary["errors"])
        self.assertTrue(summary["handoff"])
        self.assertEqual(summary["operations_completed"], 1)
        self.assertEqual(self.names(client)[-3:], ["delegate_lumine2", "stop_lumine2", "lumine2_status"])
        self.assert_cleaned(summary, client)

    def test_interrupt_and_mid_session_status_error_still_cleanup(self):
        for error in (KeyboardInterrupt(), RuntimeError("status unavailable")):
            def status(client, arguments):
                if not client.active:
                    return client.status()
                raise error

            with self.subTest(error=type(error).__name__):
                summary, client, _ = self.run_follow(self.execution(), True, {"lumine2_status": status})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_attempted"], 0)
                self.assert_cleaned(summary, client)

    def test_guide_is_rechecked_after_start_and_cannot_be_advanced_when_blocked(self):
        def inspect(client, arguments):
            data, _ = client.inspect(arguments["follow_guide"], arguments.get("follow_block"))
            if client.active:
                data["block"].update(runnable=False, blocked=True, blocked_prerequisites=["prior-stage"])
            return data

        summary, client, _ = self.run_follow(self.execution(), True, {"inspect_follow_guide": inspect})
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["operations_attempted"], 0)
        self.assert_cleaned(summary, client)

    def test_cli_consumes_stdin_and_stays_read_only_without_execute_flag(self):
        evidence = follow.Evidence(Path(self.temp.name) / "cli")
        clients, output = [], io.StringIO()

        def factory(store):
            client = FakeClient(store)
            clients.append(client)
            return client

        with patch.object(follow, "Evidence", return_value=evidence), \
             patch.object(follow, "StdioMCP", side_effect=factory), \
             patch.object(follow, "native_state", side_effect=AssertionError("native access forbidden")), \
             patch("sys.stdin", io.StringIO(json.dumps(self.execution()))), \
             patch("sys.stdout", output), patch("sys.argv", ["scripts.mcp_follow"]):
            code = follow.main()
        summary = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(summary["mode"], "read_only")
        self.assertEqual(summary["operations_attempted"], 0)
        self.assertNotIn("start_lumine2", self.names(clients[0]))

    def test_nested_action_failure_stops_before_next_action(self):
        request = self.execution(ops=[{"kind": "wait", "ms": 100}, {"objective": "must not run"}])
        summary, client, _ = self.run_follow(request, True, {"execute_uga_action": {"result": {"ok": False}}})
        self.assertFalse(summary["ok"])
        self.assertNotIn("delegate_lumine2", self.names(client))
        self.assert_cleaned(summary, client)

    def test_action_uncertainty_release_errors_and_missing_confirmation_stop_immediately(self):
        errors = [{"inputs_released": False}, {"inputs_released": None}, {"release_error": "OSError"},
                  {"ok": False}, {"error": "input failure"}, {"actions_uncertain": 1},
                  {"recoverable_stop": True}, {"actions_rejected": 1}, {"stop_reason": "input_error"}]
        receipts = [{"result": {}}, {}]
        for fields in errors:
            receipts.extend(({"result": {"ok": True}, **fields}, {"result": {"ok": True, **fields}}))
        for receipt in receipts:
            with self.subTest(receipt=receipt):
                summary, client, _ = self.run_follow(
                    self.execution(ops=[{"kind": "wait", "ms": 100}, {"objective": "must not run"}]),
                    True, {"execute_uga_action": {**receipt, "observation": OBSERVATION}})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_attempted"], 1)
                self.assertNotIn("delegate_lumine2", self.names(client))
                self.assertEqual(self.names(client)[-3:], ["execute_uga_action", "stop_lumine2", "lumine2_status"])
                self.assert_cleaned(summary, client)

    def test_action_handoff_does_not_observe_or_send_a_followup(self):
        for handoff in ({"handoff": True}, {"handoff_evidence": {"reason": "inspect"}},
                        {"stop_reason": "movement_landmark_handoff"}):
            with self.subTest(handoff=handoff):
                summary, client, _ = self.run_follow(
                    self.execution(ops=[{"kind": "wait", "ms": 100}, {"objective": "must not run"}]),
                    True, {"execute_uga_action": {"result": {"ok": True, **handoff}}})
                self.assertTrue(summary["ok"], summary["errors"])
                self.assertTrue(summary["handoff"])
                self.assertEqual(summary["operations_completed"], 1)
                self.assertEqual(self.names(client)[-3:], ["execute_uga_action", "stop_lumine2", "lumine2_status"])
                self.assert_cleaned(summary, client)

    def test_actual_server_tool_error_is_not_recoverable(self):
        def error(client, arguments):
            client.controller.delegate_lumine2.side_effect = ValueError("invalid action")
            del client.effects["delegate_lumine2"]
            return client.call("delegate_lumine2", **arguments)

        summary, client, _ = self.run_follow(self.execution(), True, {"delegate_lumine2": error})
        self.assertFalse(summary["ok"])
        self.assertIn("invalid action", summary["errors"][0])
        self.assertNotIn("execute_uga_action", self.names(client))
        self.assert_cleaned(summary, client)

    def test_start_error_or_unverified_receipt_still_stops_and_checks_release(self):
        for receipt in (RuntimeError("start failed after acquiring lease"), {"started": False},
                        {"started": True, "target": TARGET, "runtime_controller_state": {"status": "unknown"}}):
            with self.subTest(receipt=receipt):
                summary, client, _ = self.run_follow(self.execution(), True, {"start_lumine2": receipt})
                self.assertFalse(summary["ok"])
                self.assertEqual(summary["operations_attempted"], 0)
                self.assert_cleaned(summary, client)

    def test_implicit_guide_binding_is_rejected_in_no_guide_mode(self):
        def implicit(client, arguments):
            result = client.start(False, arguments["task"], follow.DEFAULT_GUIDE)
            return result

        summary, client, _ = self.run_follow(self.execution(guide=None), True, {"start_lumine2": implicit})
        self.assertFalse(summary["ok"])
        self.assertIn("implicitly changed guide", summary["errors"][0])
        self.assertEqual(summary["operations_attempted"], 0)
        self.assert_cleaned(summary, client)

    def test_window_hud_controller_and_guide_preconditions_fail_before_start(self):
        blocked = {"available": True, "guide_id": follow.DEFAULT_GUIDE,
                   "block": {"id": follow.DEFAULT_BLOCK, "runnable": False,
                             "blocked": True, "blocked_prerequisites": ["start-check"]}}
        effects = [{"list_game_windows": {"windows": []}},
                   {"list_game_windows": {"windows": [{"target": TARGET}, {"target": TARGET}]}},
                   {"select_game_target": {"selected": "999:0xAAA"}},
                   {"observe_game": {**OBSERVATION, "hud": {"ui_mode": "unknown"}}},
                   {"lumine2_status": {"active": True, "target": TARGET}},
                   {"inspect_follow_guide": blocked}]
        for effect in effects:
            with self.subTest(effect=effect):
                summary, client, _ = self.run_follow(self.execution(), True, effect)
                self.assertFalse(summary["ok"])
                self.assertNotIn("start_lumine2", self.names(client))
                self.assertNotIn("stop_lumine2", self.names(client))
        for unsafe in ({"held_inputs": [87]}, {"foreground": False}, {"competing_controllers": [{"pid": 1}]}):
            with self.subTest(unsafe=unsafe):
                summary, client, _ = self.run_follow(self.execution(), True, native=lambda target: {**NATIVE, **unsafe})
                self.assertFalse(summary["ok"])
                self.assertNotIn("start_lumine2", self.names(client))
                self.assertNotIn("stop_lumine2", self.names(client))

    def test_all_ops_are_validated_before_start_using_current_tool_schema(self):
        for invalid in ({"objective": "x", "max_batches": 9}, {"objective": "x", "max_batches": True},
                        {"objective": "x", "walk_keys": ["W", "W"]}, {"kind": "not-allowlisted"},
                        {"kind": "wait", "ms": 100, "extra": 1}, {"objective": "x", "focus_once": True}):
            with self.subTest(invalid=invalid):
                summary, client, _ = self.run_follow(self.execution(ops=[{"kind": "wait", "ms": 100}, invalid]), True)
                self.assertFalse(summary["ok"])
                self.assertNotIn("start_lumine2", self.names(client))
                self.assertEqual(summary["operations_attempted"], 0)

    def test_cleanup_failure_does_not_skip_status_or_claim_release(self):
        for effect in (RuntimeError("stop error"), {"stopped": True, "inputs_released": False},
                       {"stopped": True, "inputs_released": True, "release_error": "OSError"}):
            with self.subTest(effect=effect):
                summary, client, probe = self.run_follow(self.execution(), True, {"stop_lumine2": effect})
                self.assertFalse(summary["ok"])
                self.assertFalse(summary["release_verified"])
                self.assertEqual(self.names(client)[-2:], ["stop_lumine2", "lumine2_status"])
                self.assertGreater(probe.call_count, 1)

    def test_physical_release_is_checked_separately_from_mcp_stop_receipt(self):
        count = 0

        def native(target):
            nonlocal count
            count += 1
            return {**NATIVE, "held_inputs": [87] if count == 4 else []}

        summary, client, _ = self.run_follow(self.execution(), True, native=native)
        self.assertFalse(summary["ok"])
        self.assertFalse(summary["release_verified"])
        self.assertEqual(self.names(client)[-2:], ["stop_lumine2", "lumine2_status"])

    def test_invalid_requests_cannot_launch_any_process(self):
        for request in ([], {"guide": "../secret"}, {"guide": None, "block": "x"},
                        {"reference": True}, {"reference": 0, "block": None},
                        {"target": "0:0xABC"}, {"ops": ["stop_lumine2"]}, {"command": "other.exe"}):
            with self.subTest(request=request), patch.object(follow, "StdioMCP") as launch:
                with self.assertRaises(follow.FollowError):
                    follow.run(request)
                launch.assert_not_called()


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="uga-mcp-wire-test-")
        self.addCleanup(self.temp.cleanup)
        self.evidence = follow.Evidence(Path(self.temp.name) / "evidence")

    def make_client(self, replies):
        process = Mock()
        process.stdin = io.StringIO()
        process.stdout = io.StringIO("".join(json.dumps(reply) + "\n" for reply in replies))
        process.wait.return_value = 0
        launch = patch.object(follow.subprocess, "Popen", return_value=process)
        self.launch = launch.start()
        self.addCleanup(launch.stop)
        client = follow.StdioMCP(self.evidence, timeout=0.2)
        self.addCleanup(client.close)
        return client, process

    def test_newline_wire_fixed_command_and_notification_has_no_id(self):
        client, process = self.make_client([
            {"jsonrpc": "2.0", "method": "notifications/message", "params": {}},
            {"jsonrpc": "2.0", "id": 1, "result": {"pong": True}}])
        result = client.rpc("ping")
        client.rpc("notifications/initialized", notification=True)
        self.assertTrue(result["pong"])
        messages = [json.loads(line) for line in process.stdin.getvalue().splitlines()]
        self.assertEqual(messages[0]["id"], 1)
        self.assertNotIn("id", messages[1])
        self.assertTrue(process.stdin.getvalue().endswith("\n"))
        args, kwargs = self.launch.call_args
        self.assertEqual(args[0], [str(follow.ROOT / ".venv" / "Scripts" / "python.exe"),
                                   "-B", "-X", "utf8", "-m", "uga.mcp_server"])
        self.assertEqual(kwargs["cwd"], str(follow.ROOT))
        self.assertIs(kwargs["shell"], False)
        self.assertNotIn("PYTHONPATH", kwargs["env"])

    def test_tool_error_is_saved_before_raising(self):
        result = {"isError": True, "content": [{"type": "text", "text": "model failed"}]}
        client, _ = self.make_client([{"jsonrpc": "2.0", "id": 1, "result": result}])
        client.tools = {"delegate_lumine2": {}}
        with self.assertRaisesRegex(follow.FollowError, "model failed"):
            client.call("delegate_lumine2", objective="do not retry")
        receipt = json.loads(next(self.evidence.path.glob("*-reply-1.json")).read_text("utf-8"))
        self.assertTrue(receipt["result"]["isError"])

    def test_images_and_structured_receipts_are_retained(self):
        raw = b"offline-image-payload"
        result = {"structuredContent": {"available": True}, "content": [
            {"type": "text", "text": "{}"},
            {"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(raw).decode("ascii")}]}
        client, _ = self.make_client([{"jsonrpc": "2.0", "id": 1, "result": result}])
        client.tools = {"inspect_follow_guide": {}}
        self.assertTrue(client.call("inspect_follow_guide")["available"])
        self.assertEqual(next(self.evidence.path.glob("*.jpg")).read_bytes(), raw)
        self.assertTrue(list(self.evidence.path.glob("*-reply-1.json")))

    def test_rpc_errors_eof_and_mismatched_ids_are_not_accepted(self):
        cases = [({"jsonrpc": "2.0", "id": 1, "error": {"code": -32601}}, "JSON-RPC error"),
                 ({"jsonrpc": "2.0", "id": 99, "result": {}}, "id mismatch")]
        # Each case needs its own evidence directory since receipts are exclusive.
        for index, (reply, message) in enumerate(cases):
            self.evidence = follow.Evidence(Path(self.temp.name) / f"rpc-{index}")
            client, _ = self.make_client([reply])
            with self.assertRaisesRegex(follow.FollowError, message):
                client.rpc("ping")
        self.evidence = follow.Evidence(Path(self.temp.name) / "eof")
        client, _ = self.make_client([])
        with self.assertRaisesRegex(follow.FollowError, "EOF"):
            client.rpc("ping")

    def test_timeout_fails_closed_and_late_reply_is_retained_before_cleanup(self):
        import queue

        client, _ = self.make_client([])
        client._lines = Mock()
        client._lines.get.side_effect = queue.Empty
        with self.assertRaisesRegex(follow.FollowError, "timeout"):
            client.rpc("tools/call", {"name": "delegate_lumine2", "arguments": {}})
        self.assertEqual(client._late, {1})
        client._lines = queue.Queue()
        client._lines.put(json.dumps({"jsonrpc": "2.0", "id": 1, "result": DELEGATION}) + "\n")
        client._lines.put(json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"stopped": True}}) + "\n")
        result = client.rpc("tools/call", {"name": "stop_lumine2", "arguments": {}})
        self.assertTrue(result["stopped"])
        self.assertEqual(client._late, set())
        self.assertEqual(len(list(self.evidence.path.glob("002-stop_lumine2-reply-*.json"))), 2)

    def test_close_terminates_only_owned_stuck_child(self):
        client, process = self.make_client([])
        process.wait.side_effect = [subprocess.TimeoutExpired("server", 10),
                                    subprocess.TimeoutExpired("server", 5), -9, -9]
        result = client.close()
        self.assertTrue(result["forced"])
        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()


class OfflineDispatchTests(unittest.TestCase):
    def test_real_local_guide_dispatch_without_any_server_process(self):
        with tempfile.TemporaryDirectory(prefix="uga-mcp-guide-dispatch-") as temp:
            for index, request in enumerate((
                    {"guide": "inexhaustible-rivers", "block": "river-upper-79m-start"},
                    {"guide": "grinn-npc-short", "block": "grinn-talk", "reference": 0},
                    {"guide": None})):
                clients = []

                def factory(evidence):
                    client = FakeClient(evidence)
                    client.controller.inspect_follow_guide.side_effect = MCPController().inspect_follow_guide
                    clients.append(client)
                    return client

                with self.subTest(request=request), \
                     patch.object(follow.subprocess, "Popen", side_effect=AssertionError("process launch forbidden")), \
                     patch.object(follow, "native_state", side_effect=AssertionError("native access forbidden")):
                    summary = follow.run(request, run_dir=Path(temp) / f"query-{index}", client_factory=factory)
                    self.assertTrue(summary["ok"], summary["errors"])
                    self.assertEqual(summary["server_exit"], {"returncode": 0, "forced": False})
                    self.assertTrue(clients[0].closed)
                    self.assertEqual([name for name, _ in clients[0].calls], ["inspect_follow_guide"])
                    evidence = Path(summary["run_dir"])
                    if "reference" in request:
                        reply = json.loads(next(evidence.glob("*-reply.json")).read_text("utf-8"))
                        self.assertTrue(any(item["type"] == "image" for item in reply["result"]["content"]))
                        self.assertIn("不能证明", summary["guide"]["reference_notice"])
                    if request["guide"] is None:
                        self.assertIn("grinn-npc-short", summary["guide"]["guide_ids"])


if __name__ == "__main__":
    unittest.main()
