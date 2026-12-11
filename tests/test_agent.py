"""Tests for the autonomous decision loop and action admission boundary."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from uga.agent import _normalize_macro_steps, _validate_macro, dispatch_tool, run_agent
from uga.executor import Executor, ToolResult
from uga.model_adapter import ToolCall
from uga.movement import InputRefused, MoveStatus
from uga.windows import WindowRef


def frame(seed=0):
    image = Image.new("RGB", (320, 180))
    pixels = image.load()
    for y in range(image.height):
        for x in range(image.width):
            pixels[x, y] = ((x * 3 + seed) % 256, (y * 5 + seed) % 256, ((x + y) * 7 + seed) % 256)
    return image


def _jpeg(image):
    from uga.agent import _jpeg_bytes
    return _jpeg_bytes(image)


class ToolDispatchTests(TestCase):
    def test_teleport_preview_is_explicit_and_does_not_call_backend(self):
        backend = Mock(return_value={"state": "returned"})
        executor = Executor(teleport=backend)
        result = dispatch_tool(executor, ToolCall("uga_teleport", {"destination": "Port Ormos"}), preview=True)
        self.assertTrue(result.ok)
        self.assertTrue(result.data["preview"])
        self.assertFalse(result.data["arrival_verified"])
        backend.assert_not_called()

    def test_no_direct_backend_advertises_visual_map_fallback(self):
        result = dispatch_tool(Executor(), ToolCall("uga_teleport", {"destination": "Port Ormos"}), preview=False)
        self.assertFalse(result.ok)
        self.assertTrue(result.data["map_ui_fallback_available"])
        self.assertIn("uga_macro", result.error)

    def test_survey_aim_uses_raw_coordinates_before_rounding_receipt(self):
        result = dispatch_tool(Executor(capture=lambda: frame()), ToolCall("uga_survey", {
            "landmarks": [{"name": "gate", "at": [0.50049, 0.5],
                           "screen_bearing": "center", "est_distance_m": 5}],
            "chosen_target": "gate"}), preview=True)
        self.assertTrue(result.ok)
        self.assertEqual(result.data["target_at"], [0.5, 0.5])
        self.assertEqual(result.data["computed_aim_dx_px"], 1)

    def test_macro_allows_full_supported_game_controls_and_blocks_os_shortcuts(self):
        self.assertEqual(_validate_macro([{"op": "tap", "keys": ["M"]}]),
                         [{"op": "tap", "keys": ["M"]}])
        self.assertEqual(_validate_macro([{"op": "hold", "keys": ["M"], "ms": 120}]),
                         [{"op": "hold", "keys": ["M"], "ms": 120}])
        # A development build allows M in a chord and Ctrl (e.g. map zoom/pan).
        self.assertEqual(_validate_macro([{"op": "hold", "keys": ["M", "F"], "ms": 120}]),
                         [{"op": "hold", "keys": ["M", "F"], "ms": 120}])
        self.assertEqual(_validate_macro([{"op": "tap", "keys": ["Ctrl", "W"]}]),
                         [{"op": "tap", "keys": ["Ctrl", "W"]}])
        self.assertEqual(_validate_macro([{"op": "tap", "keys": ["Shift", "RB"]}]),
                         [{"op": "tap", "keys": ["Shift", "RB"]}])
        for key in ("Alt", "Tab", "Caps", "Pause", "Win"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _validate_macro([{"op": "tap", "keys": [key]}])

    def test_model_macro_single_operation_shorthand_is_normalized_and_still_validated(self):
        executor = Executor()
        accepted = dispatch_tool(
            executor, ToolCall("uga_macro", {"steps": [{"tap": {"keys": ["M", "F"]}}]}), preview=True)
        self.assertTrue(accepted.ok, accepted.error)
        denied = dispatch_tool(
            executor, ToolCall("uga_macro", {"steps": [{"tap": {"keys": ["Tab"]}}]}), preview=True)
        self.assertFalse(denied.ok)

    def test_chunk_uses_full_game_protocol_bounds_and_blocks_os_shortcuts(self):
        valid = "<|action_start|>501 0 0 ; M ; F ; ; ; ;<|action_end|>"
        self.assertEqual(len(_validate_macro([{"op": "chunk", "action": valid}])), 1)
        combined = "<|action_start|>0 0 0 ; M F ; ; ; ; ;<|action_end|>"
        self.assertEqual(len(_validate_macro([{"op": "chunk", "action": combined}])), 1)
        with self.assertRaises(ValueError):
            _validate_macro([{"op": "chunk", "action": "<|action_start|>1100 0 0 ; ; ; ; ; ;<|action_end|>"}])
        blocked = "<|action_start|>0 0 0 ; Alt ; ; ; ; ;<|action_end|>"
        with self.assertRaises(ValueError):
            _validate_macro([{"op": "chunk", "action": blocked}])
        with self.assertRaises(ValueError):
            _validate_macro([{"op": "chunk", "action":
                              "<|action_start|>0 0 0 ; W W ; ; ; ; ;<|action_end|>"}])


class AgentLoopTests(TestCase):
    class Adapter:
        model = "synthetic-model"
        protocol = "tools"
        timeout_s = 5.0
        endpoint = type("EndpointStub", (), {"api_url": "http://127.0.0.1:9/v1/chat/completions"})()

        def __init__(self, call, delay_s=0.0):
            self.call = call
            self.calls = 0
            self.delay_s = delay_s

        def choose(self, goal, image, *, history, timeout_s):
            self.calls += 1
            if self.delay_s:
                sleep(self.delay_s)
            return self.call

    @staticmethod
    def _live_guard(driver):
        def guard():
            if driver.stop_requested():
                raise InputRefused(MoveStatus.CANCELLED)
            if not driver.is_target_active():
                raise InputRefused(MoveStatus.TARGET_INACTIVE)
        return guard

    @staticmethod
    def _driver():
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        return driver

    def test_preview_loop_observes_and_never_sends_input(self):
        driver = Mock()
        executor = Executor(driver=driver)
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "pace": "short"}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=2,
                               capture=lambda _target: frame(), execute=False, settle_s=0)
            saved = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_previewed"], 1)
        self.assertFalse(report["objective_verified"])
        self.assertEqual(saved["stop_reason"], "step_budget")
        driver.press.assert_not_called()
        driver.execute.assert_not_called()

    def test_launch_error_stops_without_followup_input(self):
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        calls = []

        def teleport(destination):
            calls.append(destination)
            return {"state": "launch_error", "request_id": "offline1234"}

        executor = Executor(driver=driver, teleport=teleport)
        adapter = self.Adapter(ToolCall("uga_teleport", {"destination": "Port Ormos"}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="teleport to Port Ormos", max_steps=4,
                               seconds=10, capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "teleport_outcome_unknown")
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(calls, ["Port Ormos"])
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_uncertain"], 1)

    def test_uncertain_direct_teleport_stops_without_replay(self):
        driver = Mock()
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        executor = Executor(driver=driver, teleport=lambda _destination: {
            "state": "wait_timeout", "native_task_may_still_be_running": True,
            "quest_verified": False})
        adapter = self.Adapter(ToolCall("uga_teleport", {"destination": "Port Ormos"}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="teleport to Port Ormos", max_steps=4,
                               seconds=10, capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "teleport_outcome_unknown")
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_uncertain"], 1)

    def test_none_observation_age_disables_staleness_check(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}), delay_s=0.02)
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0,
                               max_observation_age_s=None)
            saved = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["stop_reason"], "step_budget")
        decisions = [e for e in report["events"] if e["event"] == "decision"]
        self.assertEqual(len(decisions), 1)
        self.assertIsNone(decisions[0]["freshness_limit_s"])
        self.assertEqual(saved["stop_reason"], "step_budget")

    def test_decision_and_post_action_frames_link_by_sha_and_time(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        before, after = frame(0), frame(40)
        captures = iter((before, after))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=5,
                               capture=lambda _target: next(captures),
                               execute=True, settle_s=0)
            files = {path.name for path in Path(tmp).glob("*.jpg")}
            before_path = Path(tmp) / "frame-001.jpg"
            after_path = Path(tmp) / "action-001.jpg"
            before_bytes = before_path.read_bytes()
            after_bytes = after_path.read_bytes()
            self.assertEqual(before_bytes, _jpeg(before))
            self.assertEqual(after_bytes, _jpeg(after))
        self.assertEqual(files, {"frame-001.jpg", "action-001.jpg"})
        decision = next(e for e in report["events"] if e["event"] == "decision")
        self.assertEqual(decision["frame_file"], "frame-001.jpg")
        self.assertEqual(decision["frame_sha256"], hashlib.sha256(before_bytes).hexdigest())
        self.assertEqual(decision["frame_phase"], "before_decision")
        self.assertEqual(decision["frame_captured_unix_s"],
                         next(e for e in report["events"]
                              if e["event"] == "frame_saved" and e["file"] == "frame-001.jpg"
                              )["captured_unix_s"])
        post = next(e for e in report["events"] if e["event"] == "post_action_observation")
        self.assertEqual(post["frame_file"], "action-001.jpg")
        self.assertEqual(post["frame_phase"], "after_action")
        self.assertEqual(post["frame_sha256"], hashlib.sha256(after_bytes).hexdigest())
        self.assertEqual(report["final_frame"]["file"], "action-001.jpg")
        self.assertTrue(report["final_frame"]["reused"])
        self.assertEqual(report["final_frame"]["phase"], "final")
        self.assertEqual([row["file"] for row in report["frames"]],
                         ["frame-001.jpg", "action-001.jpg", "action-001.jpg"])
        self.assertEqual([row["phase"] for row in report["frames"]],
                         ["before_decision", "after_action", "final"])
        self.assertEqual(len({row["sha256"] for row in report["frames"]}), 2)

    def test_identical_frames_are_not_duplicated_in_evidence(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        still = frame(0)
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=1, seconds=5,
                               capture=lambda _target: still, execute=True, settle_s=0)
            files = {path.name for path in Path(tmp).glob("*.jpg")}
        self.assertEqual(files, {"frame-001.jpg"})
        self.assertEqual([row["file"] for row in report["frames"]],
                         ["frame-001.jpg", "frame-001.jpg", "frame-001.jpg"])
        self.assertEqual([row["reused"] for row in report["frames"]], [False, True, True])
        self.assertEqual([row["phase"] for row in report["frames"]],
                         ["before_decision", "after_action", "final"])
        self.assertTrue(all(row["duplicate_of"] == "frame-001.jpg"
                            for row in report["frames"][1:]))
        self.assertEqual(len({row["sha256"] for row in report["frames"]}), 1)
        self.assertEqual(report["final_frame"]["sha256"], report["frames"][0]["sha256"])

    def test_f8_cancel_stops_before_any_capture_or_input(self):
        driver = self._driver()
        driver.stop_requested.return_value = True
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=3, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
            jpgs = list(Path(tmp).glob("*.jpg"))
        self.assertEqual(report["stop_reason"], "f8")
        self.assertEqual(adapter.calls, 0)
        self.assertEqual(report["actions_sent"], 0)
        self.assertIsNone(report["final_frame"])
        self.assertEqual(jpgs, [])
        driver.press.assert_not_called()
        driver.release_all.assert_called_once()

    def test_target_window_loss_stops_without_replaying_input(self):
        driver = self._driver()
        driver.is_target_active.return_value = False
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=3, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "target_inactive")
        self.assertEqual(adapter.calls, 0)
        self.assertEqual(report["actions_sent"], 0)
        driver.release_all.assert_called_once()

    def test_lumine2_pixel_camera_delta_reaches_driver_unscaled(self):
        """A Lumine2 relative-pixel header must stay raw pixels in the agent path.

        ``lumine2_movement`` adapter output is exactly ``uga_macro`` with
        ``to_uga_step`` output: one ``chunk`` step whose action is the parsed
        header re-serialised verbatim (no unit conversion). The executor then
        calls ``build_plan`` with its default ``look_scale=1.0``, so a 501 px
        camera delta must reach the driver as 501, never as a per-mille value
        scaled by ``view.width / 1000`` (which would clamp to 900 here).
        """
        driver = self._driver()
        driver.execute.return_value = {"released": True}
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        action = "<|action_start|>501 0 0 ; W ; ; ; ; ; <|action_end|>"
        step = {"op": "chunk", "action": action}
        self.assertEqual(_validate_macro([step]), [step])
        adapter = self.Adapter(ToolCall("uga_macro", {"steps": [step]}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="track the quest", max_steps=1, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "step_budget")
        self.assertEqual(report["actions_sent"], 1)
        driver.execute.assert_called_once()
        plan = driver.execute.call_args.args[0]
        self.assertEqual(plan.look, (501, 0))
        self.assertEqual([segment.held for segment in plan.segments][0], ("W",))
        self.assertEqual(plan.wheel, 0)

    def test_lumine2_idle_handoff_returns_to_primary_decision_loop(self):
        driver = self._driver()
        executor = Executor(driver=driver)
        executor.delegate_lumine2 = Mock(return_value=ToolResult(True, "lumine2_move", {
            "handoff": True, "stop_reason": "movement_idle_handoff", "actions_sent": 0,
            "actions_uncertain": 0, "success_verified": False}))

        class Decisions:
            model = "synthetic-model"
            protocol = "tools"
            timeout_s = 5.0
            endpoint = AgentLoopTests.Adapter.endpoint
            def __init__(self): self.calls = 0
            def choose(self, goal, image, *, history, timeout_s):
                self.calls += 1
                if self.calls == 1:
                    return ToolCall("uga_lumine2_move", {"objective": "track", "max_batches": 1})
                return ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        adapter = Decisions()
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                adapter=adapter, goal="reach goal", max_steps=2, seconds=5,
                capture=lambda _target: frame(), execute=True, settle_s=0,
                max_observation_age_s=None)
        self.assertEqual(adapter.calls, 2)
        executor.delegate_lumine2.assert_called_once()
        self.assertEqual(report["stop_reason"], "step_budget")
        self.assertFalse(report["objective_verified"])

    def test_lumine_idle_waits_for_fresh_frames_and_stops_at_configured_limit(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_observe", {}, source="lumine2_movement_idle"))
        adapter.protocol = "lumine2_movement"
        capture = Mock(side_effect=[frame(0), frame(20), frame(40)])
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=5, seconds=5,
                               capture=capture, execute=True, settle_s=0,
                               max_movement_idle_actions=3)
        self.assertEqual(report["stop_reason"], "movement_idle_handoff")
        self.assertEqual(adapter.calls, 3)
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(report["actions_sent"], 0)
        self.assertFalse(report["objective_verified"])
        pauses = [event for event in report["events"]
                  if event["event"] == "movement_idle_observation"]
        self.assertEqual([event["streak"] for event in pauses], [1, 2])
        self.assertEqual(report["final_frame"]["step"], 3)
        driver.press.assert_not_called()
        driver.execute.assert_not_called()
        driver.release_all.assert_called_once()

    def test_lumine_idle_streak_resets_after_model_action(self):
        idle = ToolCall("uga_observe", {}, source="lumine2_movement_idle")
        action = ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        adapter = self.Adapter(idle)
        adapter.protocol = "lumine2_movement"
        adapter.choose = Mock(side_effect=[idle, action, idle, idle])
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=6, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0,
                               max_movement_idle_actions=2)
        self.assertEqual(adapter.choose.call_count, 4)
        self.assertEqual(report["actions_sent"], 1)
        self.assertEqual(report["stop_reason"], "movement_idle_handoff")
        handoff = next(event for event in report["events"]
                       if event["event"] == "movement_idle_handoff")
        self.assertEqual(handoff["streak"], 2)

    def test_lumine_idle_limit_preserves_immediate_handoff_and_rejects_invalid_values(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_observe", {}, source="lumine2_movement_idle"))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=3, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
            self.assertEqual(adapter.calls, 1)
            self.assertEqual(report["stop_reason"], "movement_idle_handoff")
            for value in (0, 11, True, 1.5):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                              adapter=adapter, goal="move", max_movement_idle_actions=value)

    def test_macro_aliases_normalize_and_f8_is_rejected(self):
        normalized = _normalize_macro_steps([
            {"op": "tap", "key": "4"}, {"op": "tap", "key": "F4"},
            {"op": "tap", "key": "lmb"}, {"action": "key", "key": "e"}])
        self.assertEqual([step["keys"] for step in normalized],
                         [["four"], ["Four"], ["LB"], ["E"]])
        denied = dispatch_tool(Executor(), ToolCall("uga_macro", {
            "steps": [{"op": "tap", "key": "F8"}]}), preview=True)
        self.assertFalse(denied.ok)

    def test_world_gameplay_blocks_menu_keys_unless_goal_allows_menu(self):
        executor = Executor()
        executor.block_world_menu_keys = True
        for key in ("Esc", "Four"):
            result = dispatch_tool(executor, ToolCall("uga_macro", {
                "steps": [{"op": "tap", "keys": [key]}]}), preview=True)
            self.assertFalse(result.ok)
        executor.block_world_menu_keys = False
        result = dispatch_tool(executor, ToolCall("uga_macro", {
            "steps": [{"op": "tap", "keys": ["Esc"]}]}), preview=True)
        self.assertTrue(result.ok)

    def test_hud_controls_world_menu_gate_by_goal_and_mode(self):
        cases = (("move", "world_gameplay", True),
                 ("打开地图", "world_gameplay", False),
                 ("move", "inventory", False))
        for goal, ui_mode, blocked in cases:
            with self.subTest(goal=goal, ui_mode=ui_mode):
                executor = Executor()
                adapter = self.Adapter(ToolCall("uga_macro", {
                    "steps": [{"op": "tap", "key": "Esc"}]}))
                with patch("uga.agent._inspect_hud", return_value={"ui_mode": ui_mode}):
                    with TemporaryDirectory() as tmp:
                        report = run_agent(WindowRef(1234, 0x1234), Path(tmp),
                            executor=executor, adapter=adapter, goal=goal, max_steps=1,
                            seconds=2, capture=lambda _target: frame(), execute=False,
                            settle_s=0)
                self.assertEqual(executor.block_world_menu_keys, blocked)
                self.assertEqual(report["tool_errors"], int(blocked))

    def test_post_action_receipt_is_available_on_next_visual_decision(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        before, after = frame(0), frame(40)

        class VisualAdapter(self.Adapter):
            accepts_visual_context = True

            def __init__(self):
                super().__init__(ToolCall("uga_walk", {"keys": ["W"], "ms": 60}))
                self.contexts = []

            def choose(self, goal, image, *, history, timeout_s, previous_frame=None,
                       screen_state=None):
                self.contexts.append((history, previous_frame, screen_state))
                self.calls += 1
                return (ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
                        if self.calls == 1 else ToolCall("uga_done", {}))

        captures = iter((before, after))
        adapter = VisualAdapter()
        with TemporaryDirectory() as tmp:
            run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                      adapter=adapter, goal="move", max_steps=2, seconds=5,
                      capture=lambda _target: next(captures), execute=True, settle_s=0)
        self.assertIsNone(adapter.contexts[0][1])
        self.assertEqual(adapter.contexts[1][1], before)
        self.assertIn("post_action", adapter.contexts[1][0][0]["result"])
        self.assertGreaterEqual(adapter.contexts[1][2]["translated_steps"], 0)

    def test_done_is_challenged_once_until_displacement_is_observed(self):
        driver = self._driver()
        executor = Executor(driver=driver)

        class DoneAdapter(self.Adapter):
            def __init__(self):
                super().__init__(ToolCall("uga_done", {"reason": "finished"}))
                self.histories = []

            def choose(self, goal, image, *, history, timeout_s):
                self.calls += 1
                self.histories.append(history)
                return self.call

        adapter = DoneAdapter()
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                              adapter=adapter, goal="move", max_steps=2, seconds=5,
                              capture=lambda _target: frame(), execute=False, settle_s=0,
                              require_displacement_before_done=True)
        self.assertEqual(adapter.calls, 2)
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")
        self.assertEqual(adapter.histories[1][0]["result"]["error"],
                         "done_rejected_once: zero character displacement observed in this session; verify actual movement on screen before claiming done")

    def test_unknown_action_is_rejected_and_bounded_before_input(self):
        driver = self._driver()
        executor = Executor(driver=driver, guard=self._live_guard(driver))
        adapter = self.Adapter(ToolCall("uga_does_not_exist", {}))
        with TemporaryDirectory() as tmp:
            report = run_agent(WindowRef(1234, 0x1234), Path(tmp), executor=executor,
                               adapter=adapter, goal="move", max_steps=5, seconds=5,
                               capture=lambda _target: frame(), execute=True, settle_s=0)
        self.assertEqual(report["stop_reason"], "repeated_tool_errors")
        self.assertEqual(adapter.calls, 3)
        self.assertEqual(report["tool_errors"], 3)
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual({e["result"]["error"] for e in report["events"]
                          if e["event"] == "tool_rejected"}, {"unknown_tool"})
        driver.press.assert_not_called()
        driver.release_all.assert_called_once()


class VisualNavigationTests(TestCase):
    class Adapter(AgentLoopTests.Adapter):
        accepts_extended_vision = True

        def __init__(self, decisions):
            self.decisions = iter(decisions)
            self.contexts = []
            self.calls = 0

        def choose(self, goal, image, *, history, timeout_s, previous_frame=None,
                   screen_state=None, zoom_views=None, origin_frame=None, planning_step=False):
            self.contexts.append({"image": image, "history": list(history),
                "previous_frame": previous_frame, "screen_state": screen_state,
                "zoom_views": zoom_views, "origin_frame": origin_frame,
                "planning_step": planning_step})
            self.calls += 1
            return next(self.decisions)

    @staticmethod
    def survey(distance=10, at=None, **extra):
        return ToolCall("uga_survey", {"landmarks": [{"name": "gate", "at": at or [0.5, 0.5],
            "screen_bearing": "center", "est_distance_m": distance, **extra}],
            "chosen_target": "gate"})

    @staticmethod
    def move():
        return ToolCall("uga_lumine2_move", {"objective": "approach gate", "max_batches": 1})

    def run_calls(self, decisions, *, execute=True, two_stage=True, deltas=None, hud=None,
                  spatial=None):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.driver = AgentLoopTests._driver()
        self.executor = Executor(driver=self.driver)
        self.executor.delegate_lumine2 = Mock(return_value=ToolResult(True, "lumine2_move", {
            "actions_sent": 0, "net_walk_batches": 0}))
        self.adapter = self.Adapter(decisions)
        self.capture = Mock(return_value=frame())
        stationary = {"player_translated": False, "minimap_shift_px": [0.0, 0.0],
                      "visual_delta": "unchanged"}
        with patch("uga.agent._compare", **({"side_effect": deltas} if deltas is not None else
                   {"return_value": stationary})), patch("uga.agent._inspect_hud", return_value=(
                   hud or {"ui_mode": "world_gameplay", "f_prompt_visible": False})), \
             patch("uga.agent._inspect_spatial", return_value=spatial or {
                   "quest_marker": None, "minimap_compass": None, "in_quest_area": False}):
            return run_agent(WindowRef(1234, 0x1234), self.run_dir, executor=self.executor,
                adapter=self.adapter, goal="approach gate", max_steps=len(decisions), seconds=30,
                capture=self.capture, execute=execute, settle_s=0, max_observation_age_s=None,
                two_stage_navigation=two_stage)

    def test_zoom_is_forwarded_without_input_or_post_action_capture(self):
        report = self.run_calls([ToolCall("uga_zoom", {"at": [0.5, 0.5], "label": "gate"}),
                                ToolCall("uga_done", {})], two_stage=False)
        self.assertTrue((self.run_dir / "zoom-001.png").exists())
        self.assertEqual(self.adapter.contexts[1]["zoom_views"][0][0], "gate")
        self.assertEqual(self.adapter.contexts[1]["zoom_views"][0][1].size[0] > 0, True)
        self.assertEqual(report["actions_sent"], 0)
        self.assertEqual(report["actions_previewed"], 0)
        self.assertFalse(any(e["event"] == "post_action_observation" for e in report["events"]))

    def test_first_two_zoom_calls_are_free_before_no_progress_limit(self):
        decisions = [ToolCall("uga_zoom", {"at": [0.5, 0.5]}) for _ in range(7)]
        report = self.run_calls(decisions, two_stage=False)
        self.assertEqual(self.adapter.calls, 7)
        self.assertEqual(report["stop_reason"], "no_progress_tool_streak")
        self.assertEqual(report["actions_sent"], 0)
        self.assertTrue(all(len(context["zoom_views"]) <= 2 for context in self.adapter.contexts))
        self.assertTrue(any(context["zoom_views"] for context in self.adapter.contexts[1:]))

    def test_actual_action_resets_zoom_and_survey_noop_streaks(self):
        zoom = ToolCall("uga_zoom", {"at": [0.5, 0.5]})
        walk = ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        with patch("uga.agent.MAX_NOOP_STREAK", 1):
            report = self.run_calls([zoom, zoom, walk, zoom, zoom, ToolCall("uga_done", {})],
                                    two_stage=False)
        self.assertEqual(len(self.adapter.contexts), 6)
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")
        self.assertEqual(report["actions_sent"], 1)

        with patch("uga.agent.MAX_NOOP_STREAK", 1):
            report = self.run_calls([self.survey(), walk, self.survey(), ToolCall("uga_done", {})])
        self.assertEqual(len(self.adapter.contexts), 4)
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")

    def test_direct_delegation_requires_stage_one_and_never_calls_delegate(self):
        report = self.run_calls([self.move() for _ in range(5)])
        self.assertEqual(report["stop_reason"], "no_progress_tool_streak")
        self.assertEqual(report["tool_errors"], 0)
        self.assertEqual(report["actions_sent"], 0)
        self.executor.delegate_lumine2.assert_not_called()
        rejected = [e for e in report["events"] if e["event"] == "delegation_precheck_rejected"]
        self.assertEqual(len(rejected), 5)
        self.assertTrue(all("precheck_stage1_required" in e["reason"] for e in rejected))

    def test_f_prompt_has_priority_over_stage_one_and_close_target_is_rejected(self):
        report = self.run_calls([self.move()] * 5,
            hud={"ui_mode": "world_gameplay", "f_prompt_visible": True})
        self.assertEqual(report["stop_reason"], "no_progress_tool_streak")
        self.assertTrue(all("precheck_at_interactable" in e["reason"]
                            for e in report["events"] if e["event"] == "delegation_precheck_rejected"))
        report = self.run_calls([self.survey(2.0), self.move()])
        rejected = [e for e in report["events"] if e["event"] == "delegation_precheck_rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("precheck_too_close", rejected[0]["reason"])
        self.executor.delegate_lumine2.assert_not_called()

    def test_survey_auto_zoom_confirms_target_for_stage_two(self):
        report = self.run_calls([self.survey(15.0), self.move(), ToolCall("uga_done", {})])
        self.assertTrue((self.run_dir / "zoom-auto-001.png").exists())
        self.assertTrue(self.adapter.contexts[1]["screen_state"]["active_survey"]["zoom_confirmed"])
        self.assertTrue(self.adapter.contexts[1]["zoom_views"])
        self.assertTrue(self.adapter.contexts[1]["planning_step"] is False)
        self.executor.delegate_lumine2.assert_called_once()
        self.assertIsNone(self.adapter.contexts[2]["screen_state"].get("active_survey"))
        self.assertEqual(report["stop_reason"], "model_requested_stop_unverified")

    def test_zero_displacement_delegation_requires_recovery_before_retry(self):
        still = {"player_translated": False, "minimap_shift_px": [0.0, 0.0],
                 "visual_delta": "unchanged"}
        report = self.run_calls([self.survey(10.0), self.move(), self.move()], deltas=[still])
        rejected = [e for e in report["events"] if e["event"] == "delegation_precheck_rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("precheck_stalled_retry", rejected[0]["reason"])
        self.assertEqual(self.executor.delegate_lumine2.call_count, 1)
        self.assertEqual(report["tool_errors"], 0)

    def test_spatial_memory_tracks_measured_minimap_translation_and_origin(self):
        shifts = [{"player_translated": True, "minimap_shift_px": [3.0, 4.0],
                   "visual_delta": "changed"},
                  {"player_translated": True, "minimap_shift_px": [-6.0, 8.0],
                   "visual_delta": "changed"}]
        walk = ToolCall("uga_walk", {"keys": ["W"], "ms": 60})
        report = self.run_calls([walk, walk, ToolCall("uga_done", {})], two_stage=False,
                                deltas=shifts)
        second = self.adapter.contexts[1]["screen_state"]["spatial_memory"]
        third = self.adapter.contexts[2]["screen_state"]["spatial_memory"]
        self.assertEqual(second["pos_px"], [-3.0, -4.0])
        self.assertEqual(second["distance_from_start_px"], 5.0)
        self.assertEqual(second["total_path_px"], 5.0)
        self.assertIsNotNone(self.adapter.contexts[1]["origin_frame"])
        self.assertEqual(third["pos_px"], [3.0, -12.0])
        self.assertEqual(third["distance_from_start_px"], 12.37)
        self.assertEqual(third["total_path_px"], 15.0)
        self.assertEqual(len(third["breadcrumbs"]), 2)
        self.assertIn("delta [-3.0,-4.0]", third["breadcrumbs"][0])
        self.assertIn("delta [+6.0,-8.0]", third["breadcrumbs"][1])
        self.assertEqual(report["actions_sent"], 2)


if __name__ == "__main__":
    import unittest
    unittest.main()
