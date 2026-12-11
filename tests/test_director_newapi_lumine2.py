"""Offline runner tests; never connect to a model or game."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch
SCRIPT=Path(__file__).resolve().parents[1]/"scripts"/"director_newapi_lumine2.py"
spec=importlib.util.spec_from_file_location("director_newapi_lumine2_test",SCRIPT)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)

class DeveloperRunnerTests(unittest.TestCase):
    def test_check_config_reports_independent_protocols_timeouts_and_no_keys(self):
        with patch("builtins.print") as output:
            self.assertEqual(0,module.main(["run_session","--task","test","--pid","4916","--hwnd","198148","--check-config",
                "--main-protocol","tools","--main-timeout","22","--movement-base-url","http://127.0.0.1:18101/v1",
                "--movement-model","Lumine2","--movement-protocol","lumine2_movement","--movement-timeout","9"]))
        import json
        result=json.loads(output.call_args.args[0]); self.assertFalse(result["input_sent"])
        self.assertEqual("tools",result["routes"]["main"]["protocol"])
        self.assertEqual(22,result["routes"]["main"]["timeout_s"])
        self.assertEqual("lumine2_movement",result["routes"]["movement"]["protocol"])
        self.assertEqual(9,result["routes"]["movement"]["timeout_s"])
        self.assertFalse(result["routes"]["main"]["credential_configured"])
        self.assertIsNone(result["max_observation_age_s"])

    def test_custom_endpoint_does_not_inherit_dpapi_key(self):
        from types import SimpleNamespace
        with patch.object(module,"load_settings",return_value=SimpleNamespace(base_url="https://api.example/v1",model="m",api_key="secret")):
            route=module._route(base_url="http://127.0.0.1:3425/v1",model="test",protocol="tools",timeout_s=20,config=Path("irrelevant"))
        self.assertIsNone(route.api_key)
        self.assertNotIn("secret",repr(route))

    def test_authorization_artifact_flags_are_not_in_cli(self):
        with patch("builtins.print"):
            self.assertEqual(0,module.main(["run_session","--task","test","--pid","4916","--hwnd","198148","--check-config"]))
        with self.assertRaises(SystemExit) as caught:
            module.main(["run_session","--authorization","auth.json"])
        self.assertEqual(2,caught.exception.code)

    def test_context_and_task_files_are_supported_without_echo(self):
        with tempfile.TemporaryDirectory() as tmp:
            task=Path(tmp)/"task.txt"; task.write_text("fixture goal",encoding="utf-8")
            context=Path(tmp)/"guide.txt"; context.write_text("fixture guidance",encoding="utf-8")
            with patch.object(module,"run_session",return_value=Path("report.json")) as runner, patch("builtins.print"):
                self.assertEqual(0,module.main(["run_session","--task-file",str(task),"--context-file",str(context),
                    "--pid","4916","--hwnd","198148"]))
            self.assertEqual("fixture goal",runner.call_args.kwargs["task"])
            self.assertEqual("fixture guidance",runner.call_args.kwargs["main_system_context"])

    def test_non_tools_protocol_does_not_receive_tools_array(self):
        route=module.Route("http://127.0.0.1:3425/v1","m","lumine2_movement",10)
        adapter=module._adapter(route,tools=[{"type":"function"}])
        self.assertEqual("lumine2_movement",adapter.protocol)
        self.assertIsNone(adapter.tools)

    def test_context_and_task_file_flags_are_documented(self):
        help_text=module.parser()._subparsers._group_actions[0].choices["run_session"].format_help()
        self.assertIn("--task-file",help_text)
        self.assertIn("--context-file",help_text)
        self.assertIn("--system-context-file",help_text)

    def test_native_capture_flag_defaults_true_and_can_be_disabled(self):
        command = module.parser()._subparsers._group_actions[0].choices["run_session"]
        defaults = command.parse_args(["--pid", "12", "--hwnd", "34", "--task", "x"])
        disabled = command.parse_args(["--pid", "12", "--hwnd", "34", "--task", "x",
                                       "--no-native-capture"])
        self.assertTrue(defaults.native_capture)
        self.assertFalse(disabled.native_capture)

class SessionTests(unittest.TestCase):
    def exercise(self, *, fail=False, focus=True, native_capture=True):
        import json
        from unittest.mock import Mock
        leases=[]
        @contextmanager
        def lease(path, owner):
            leases.append(("enter",Path(path).name))
            try: yield
            finally: leases.append(("exit",Path(path).name))
        safety=SimpleNamespace(ControllerLease=lease, running_controllers=lambda:[])
        target=module.WindowRef(12,34)
        desktop=Mock();desktop.windows.return_value=[SimpleNamespace(ref=target,title="原神")]
        driver=Mock();driver.held=();driver.stop_requested.return_value=False
        driver.is_target_active.side_effect=[False,True,True] if focus else None
        if not focus:driver.is_target_active.return_value=True
        route=module.Route("http://127.0.0.1:3425/v1","m","tools",10)
        movement=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9)
        def run(*args,**kwargs):
            driver.held=("W",)
            kwargs["capture"](target)
            if fail:raise RuntimeError("fixture")
            return {"stop_reason":"step_budget","actions_sent":1,"actions_uncertain":0}
        def release():driver.held=()
        driver.release_all.side_effect=release
        with tempfile.TemporaryDirectory() as tmp, patch.object(module,"_load_safety",return_value=safety), \
             patch.object(module,"WindowsDesktop",return_value=desktop),patch.object(module,"NativeInput",return_value=driver), \
             patch.object(module,"run_agent",side_effect=run) as agent, patch.object(module.OpenAICompatibleAdapter,"list_models",side_effect=AssertionError("not supported")), \
             patch.object(module,"read_frame",return_value="fixture image") as capture, \
             patch.object(module,"_reset_lumine2_contexts",return_value=[{"route":"movement","base_url":movement.base_url,"success":True}]) as reset:
            if fail:
                with self.assertRaises(RuntimeError):
                    module.run_session(task="fixture",pid=12,hwnd=34,main_route=route,movement_route=movement,
                        output_root=tmp,focus_once=focus)
                files=list(Path(tmp).glob("*/session-failure.json"));self.assertEqual(1,len(files))
                self.assertTrue(json.loads(files[0].read_text())["inputs_released_at_stop"])
            else:
                result=module.run_session(task="fixture",pid=12,hwnd=34,main_route=route,movement_route=movement,
                    output_root=tmp,focus_once=focus,max_seconds=5000,max_decisions=500,
                    native_capture=native_capture)
                self.assertTrue(json.loads(result.read_text())["inputs_released_at_stop"])
                self.assertIsNone(agent.call_args.kwargs["max_observation_age_s"])
                self.assertEqual(500,agent.call_args.kwargs["max_steps"])
                self.assertEqual(3,agent.call_args.kwargs["max_movement_idle_actions"])
                self.assertTrue(agent.call_args.kwargs["two_stage_navigation"])
                self.assertTrue(agent.call_args.kwargs["require_displacement_before_done"])
                config = json.loads((result.parent / "session-config.json").read_text())
                self.assertEqual(native_capture, config["native_capture"])
                if native_capture:
                    capture.assert_called_once_with(target, native=True)
                else:
                    capture.assert_called_once_with(target)
                self.assertEqual({"main":route,"movement":movement,"fallback":None}, 
                                 dict(reset.call_args.args[0]))
                self.assertEqual([{"route":"movement","base_url":movement.base_url,"success":True}],
                                 json.loads(result.read_text())["server_reset"])
                self.assertFalse(list(Path(tmp).rglob("authorization.json")))
                self.assertFalse(list(Path(tmp).rglob("approval.json")))
            driver.release_all.assert_called_once()
            self.assertEqual([],list(driver.held))
        self.assertEqual(1,desktop.activate.call_count if focus else 1)
        self.assertEqual(("enter","api-session.lock"),leases[0])
        self.assertEqual(("exit","api-session.lock"),leases[-1])

    def test_no_authorization_no_models_list_large_budget_and_finally_cleanup(self):
        self.exercise()

    def test_model_failure_releases_keys_before_session_mutex_exit(self):
        self.exercise(fail=True)

    def test_no_native_capture_uses_fast_callback_and_records_config(self):
        self.exercise(native_capture=False)

    def test_server_reset_failure_blocks_before_any_game_input(self):
        import json
        from unittest.mock import Mock
        leases=[]
        @contextmanager
        def lease(path, owner):
            leases.append(Path(path).name)
            yield
        safety=SimpleNamespace(ControllerLease=lease, running_controllers=lambda:[])
        route=module.Route("http://127.0.0.1:3425/v1","m","tools",10)
        movement=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9)
        with tempfile.TemporaryDirectory() as tmp, patch.object(module,"_load_safety",return_value=safety), \
             patch.object(module,"run_agent") as agent, \
             patch.object(module,"_reset_lumine2_contexts",side_effect=module.SessionError("reset")) as reset:
            with self.assertRaises(module.SessionError):
                module.run_session(task="fixture",pid=12,hwnd=34,main_route=route,movement_route=movement,
                    output_root=tmp)
            reset.assert_called_once()
            agent.assert_not_called()
            files=list(Path(tmp).glob("*/session-failure.json"));self.assertEqual(1,len(files))
            self.assertIsNone(json.loads(files[0].read_text())["inputs_released_at_stop"])
        self.assertEqual(["api-session.lock"],leases)

    def test_reset_dedupes_shared_lumine2_endpoint_and_skips_other_protocols(self):
        import json
        calls=[]
        class Stub:
            def __init__(self, route): self.route=route
            def reset_server_context(self, *, timeout_s):
                calls.append((self.route.model,timeout_s))
                return {"status":"ok","cached_turns_before":3,"cached_turns_after":0,
                        "req_pos_after":0,"reasoning_rounds_after":0}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(module,"_adapter",side_effect=lambda route,**kw: Stub(route)):
            receipt=module._reset_lumine2_contexts(
                (("main",module.Route("http://127.0.0.1:18101/v1","first","lumine2_movement",9)),
                 ("movement",module.Route("http://127.0.0.1:18101/v1","second","lumine2_movement",5)),
                 ("fallback",module.Route("http://127.0.0.1:3425/v1","tools-model","tools",12))),
                Path(tmp))
            saved=json.loads((Path(tmp)/"server-reset.json").read_text())
        self.assertEqual([("first",8.0)],calls)
        self.assertEqual("ok",saved["status"])
        self.assertTrue(receipt[0]["success"])
        self.assertEqual("main",receipt[1]["deduplicated_to_route"])
        self.assertEqual(2,len(receipt))

    def test_reset_failure_writes_failed_receipt(self):
        import json
        from uga.model_adapter import ModelAdapterError
        class Stub:
            def reset_server_context(self, *, timeout_s):
                raise ModelAdapterError("busy")
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(module,"_adapter",return_value=Stub()):
            with self.assertRaises(module.SessionError):
                module._reset_lumine2_contexts(
                    (("movement",module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9)),),
                    Path(tmp))
            saved=json.loads((Path(tmp)/"server-reset.json").read_text())
        self.assertEqual("failed",saved["status"])
        self.assertEqual("ModelAdapterError",saved["resets"][0]["error_type"])
        self.assertFalse(saved["resets"][0]["success"])

    def test_delegate_idle_handoff_is_success_and_marked(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"movement_idle_handoff", "handoff":True,
                    "actions_uncertain":0, "actions_sent":0}):
                result=delegate("fixture",8)
            self.assertTrue(result.ok)
            self.assertTrue(result.data["handoff"])
            self.assertFalse(result.data["success_verified"])

    def test_delegate_does_not_handoff_on_main_stop_or_safety_stop(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        for reason in ("model_requested_stop_unverified", "f8", "time_budget"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                driver=Mock();driver.held=()
                delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                    route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                    run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
                with patch.object(module,"run_agent",return_value={
                        "stop_reason":reason, "handoff":False,
                        "actions_uncertain":0, "actions_sent":0}):
                    result=delegate("fixture",1)
                self.assertTrue(result.ok if reason == "model_requested_stop_unverified" else not result.ok)
                self.assertFalse(result.data["handoff"])

    def test_delegate_recoverable_stop_matches_saved_receipt(self):
        import json
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            with patch.object(module,"run_agent",return_value={"stop_reason":"model_error","actions_uncertain":0}):
                result=delegate("fixture",1)
            paths=list(Path(tmp).glob("lumine2-delegations/*/delegation-summary.json"))
            self.assertEqual(result.data,json.loads(paths[0].read_text()))
            self.assertTrue(result.data["recoverable_stop"])

    def test_delegate_passes_max_movement_idle_actions_to_run_agent(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None,
                max_movement_idle_actions=5)
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"step_budget", "actions_uncertain":0, "actions_sent":0}) as agent:
                delegate("fixture",8)
            self.assertEqual(5,agent.call_args.kwargs["max_movement_idle_actions"])
            self.assertIs(module.read_frame,agent.call_args.kwargs["capture"])
            self.assertFalse(agent.call_args.kwargs.get("two_stage_navigation",False))

    def test_camera_only_chunk_is_not_counted_as_walking(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        events=[{"event":"decision", "tool":"uga_macro", "arguments":{"steps":[
            {"op":"chunk", "action":"<|action_start|>120 0 0 ; ; ; ; ; ;<|action_end|>"}]}}]
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"step_budget", "actions_uncertain":0,
                    "actions_sent":1, "events":events}):
                result=delegate("fixture",1)
            self.assertEqual(0,result.data["net_walk_batches"])
            self.assertEqual("no_displacement_idle",result.data["progress"])

if __name__=="__main__": unittest.main()
