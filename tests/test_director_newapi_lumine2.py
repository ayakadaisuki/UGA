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

    def test_native_direct_rejects_non_native_routes_and_manual_limits_before_capture(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp, patch.object(module, '_adapter') as make:
            for protocol, options in (
                    ('lumine2_movement', {}), ('tools', {}), ('lumine2_native_movement', {'walk_keys': []}),
                    ('lumine2_native_movement', {'walk_keys': ['W']}), ('lumine2_native_movement', {'exact_walk': True}),
                    ('lumine2_native_movement', {'trim_walk': True}), ('lumine2_native_movement', {'max_walk_slices': 2}),
                    ('lumine2_native_movement', {'max_camera_delta': 0}), ('lumine2_native_movement', {'native_direct': 1})):
                delegate = module.Lumine2Delegate(target=module.WindowRef(12, 34), driver=Mock(held=()),
                    route=module.Route('http://127.0.0.1:18101/v1', 'Lumine2', protocol, 15),
                    run_dir=Path(tmp), action_lease=None, guard=lambda: None)
                with self.subTest(protocol=protocol, options=options), self.assertRaisesRegex(ValueError, 'native_direct'):
                    delegate('石拱门', 1, **{'native_direct': True, **options})
            make.assert_not_called()
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_native_direct_slow_preview_and_live_preserve_six_slots_and_session_task(self):
        from unittest.mock import Mock
        from PIL import Image
        from uga.lumine2_protocol import parse_lumine2_action
        from uga.model_adapter import ToolCall

        clock = [10.0]
        driver = Mock(held=(), native_lumine_timing=False)
        driver.stop_requested.return_value = False
        driver.is_target_active.return_value = True
        leases = []
        @contextmanager
        def lease():
            leases.append('acquire')
            try:
                yield
            finally:
                leases.append('release')

        def execute(plan, *, cancel_check, carry):
            self.assertTrue(driver.native_lumine_timing)
            self.assertEqual(leases, ['acquire'])
            self.assertFalse(carry)
            cancel_check()
            return {'released': True}

        driver.execute.side_effect = execute
        chunk = parse_lumine2_action('<|action_start|>731 -504 2<|action_sep|>W Shift<|action_sep|>W D'
                                     '<|action_sep|>D Space<|action_sep|>S RB<|action_sep|>A LB<|action_sep|>F<|action_end|>')
        step = {'op': 'chunk', 'action': chunk.history_text}
        def choose(goal, image, *, history, timeout_s):
            self.assertGreater(timeout_s, 7.5)
            clock[0] += 7.5
            return ToolCall('uga_macro', {'steps': [step]}, source='lumine2_native_movement_action',
                            native_request={'instruction': goal}, native_proposal={'kind': 'walk', 'mouse': list(chunk.mouse)})

        route = module.Route('http://127.0.0.1:18101/v1', 'Lumine2', 'lumine2_native_movement', 15)
        adapter = SimpleNamespace(model=route.model, protocol=route.protocol, timeout_s=route.timeout_s,
                                  endpoint=SimpleNamespace(api_url=route.base_url), native_direct=True, choose=choose)
        image = Image.linear_gradient('L').resize((320, 180)).convert('RGB')
        with (tempfile.TemporaryDirectory() as tmp, patch.object(module, 'OpenAICompatibleAdapter', return_value=adapter) as make,
              patch.object(module, 'read_frame', return_value=image), patch('uga.agent.sleep'),
              patch('uga.agent._inspect_hud', return_value={'ui_mode': 'world_gameplay'}),
              patch('uga.agent.monotonic', side_effect=lambda: clock[0]), patch('uga.agent._compare', return_value={}),
              patch('uga.agent.minimap_displacement', return_value=None),
              patch('uga.teleport_tool.assess_path_safety', side_effect=AssertionError('unexpected ground veto'))):
            delegate = module.Lumine2Delegate(target=module.WindowRef(12, 34), driver=driver, route=route,
                run_dir=Path(tmp), action_lease=lease, guard=module._guard_for(driver), max_observation_age_s=6,
                system_suffix='限制步行，检查地面', native_task='穿过城门找到花园')
            preview = delegate('石拱门', 1, native_direct=True, execute=False)
            driver.execute.assert_not_called()
            self.assertFalse(leases)
            self.assertEqual(preview.data['actions_previewed'], 1)
            self.assertEqual(preview.data['preview_actions'], [{'tool': 'uga_macro', 'arguments': {'steps': [step]}}])
            self.assertEqual(preview.data['stale_previews'], [])
            live = delegate('喷泉', 1, native_direct=True)
            self.assertEqual(live.data['actions_sent'], 1)
            self.assertEqual(live.data['walk_batches_sent'], 1)
            self.assertEqual(driver.release_all.call_count, 2)
            self.assertEqual(leases, ['acquire', 'release'])
            driver.execute.assert_called_once()
            plan = driver.execute.call_args.args[0]
            self.assertEqual((*plan.look, plan.wheel), chunk.mouse)
            self.assertEqual(tuple(s.held for s in plan.segments), chunk.steps)
            self.assertEqual([c.kwargs['system_suffix'] for c in make.call_args_list], ['穿过城门找到花园'] * 2)
            self.assertTrue(all(c.kwargs['native_direct'] for c in make.call_args_list))
            for result, goal in ((preview, '石拱门'), (live, '喷泉')):
                self.assertTrue(result.ok and result.data['native_direct'] and result.data['inputs_released'])
                self.assertEqual(result.data['native_instructions'][0]['instruction'], goal)
                self.assertEqual(result.data['native_proposals'][0]['observation_age_s'], 7.5)
                self.assertIsNone(result.data['max_camera_delta'])
                self.assertFalse(result.data['camera_adjustments'] or result.data['walk_adjustments'])
            self.assertFalse(driver.native_lumine_timing)

    def test_native_preview_exposes_proposals_and_preserves_exact_leg_context(self):
        from unittest.mock import Mock
        proposal = dict(event='native_proposal', step=1, kind='walk', slots=[['W']] * 6, mouse=[0, 0, 0])
        stale = dict(event='stale_preview', step=1, observation_age_s=7.5, limit_s=6)
        adjustment = dict(event='walk_shortened', step=1, max_walk_slices=2)
        with tempfile.TemporaryDirectory() as tmp:
            delegate = module.Lumine2Delegate(target=module.WindowRef(12, 34), driver=Mock(held=()),
                route=module.Route('http://127.0.0.1:18101/v1', 'Lumine2', 'lumine2_native_movement', 15),
                run_dir=Path(tmp), action_lease=None, guard=lambda: None, system_suffix='固定背景',
                max_observation_age_s=6)
            with patch.object(module, '_adapter') as make, patch.object(module, 'run_agent', return_value={
                    'stop_reason': 'step_budget', 'model_calls': 1, 'events': [proposal, stale, adjustment],
                    'actions_uncertain': 0, 'actions_sent': 0, 'actions_previewed': 1}) as agent:
                def run(key, execute=False):
                    return delegate('走到草坡', 1, execute=execute, walk_keys=[key], exact_walk=True,
                                    max_walk_slices=2, max_camera_delta=0, trim_walk=True)
                result = run('W')
                self.assertFalse(result.data['native_direct'])
                self.assertTrue(agent.call_args.kwargs['executor'].trim_walk)
                self.assertEqual(result.data['native_proposals'], [proposal])
                self.assertEqual(result.data['stale_previews'], [stale])
                self.assertEqual(result.data['walk_adjustments'], [adjustment])
                self.assertEqual(result.data['progress'], 'preview_only')
                self.assertIn('Over-age', result.data['hint'])
                run('W', True)
                self.assertEqual(agent.call_args.kwargs['max_observation_age_s'], 6)
                run('A')
                delegate('看路', 1, walk_keys=[], execute=False)
                preview, live, left, camera = [c.kwargs['system_suffix'] for c in make.call_args_list]
                self.assertEqual([preview, live, left, camera], ['固定背景'] * 4)
                per_turn = [c.kwargs['goal'] for c in agent.call_args_list]
                self.assertTrue(all('走到草坡' in goal for goal in per_turn[:3]))

    def test_path_review_reports_matching_frame_and_active_limits(self):
        from unittest.mock import Mock
        anchor = dict(step=2, event='path_anchor', reference_index=2, phase='after_action',
                      timestamp='16:19', reference_source='video', ncc=.96, arrival_candidate=True,
                      next_video_reference={'reference_index': 8, 'timestamp': '16:21', 'hint': 'upper hall'})
        handoff = dict(event='movement_path_handoff', reason='arrival_candidate', step=2,
                       frame_file='action-002.jpg', anchor=anchor)
        with tempfile.TemporaryDirectory() as tmp:
            delegate = module.Lumine2Delegate(target=module.WindowRef(12, 34), driver=Mock(held=()),
                route=module.Route('http://127.0.0.1:18101/v1', 'Lumine2', 'lumine2_movement', 9),
                run_dir=Path(tmp), action_lease=None, guard=lambda: None)
            with patch.object(module, 'run_agent', return_value={
                    'stop_reason': handoff['event'], 'handoff': True, 'model_calls': 2,
                    'events': [anchor, handoff], 'actions_uncertain': 0, 'actions_sent': 2}) as agent:
                result = delegate('stairs', 2, walk_keys=['W'], exact_walk=True, max_walk_slices=2, max_camera_delta=0)
                executor = agent.call_args.kwargs['executor']
                for name, expected in [('max_walk_slices', 2), ('max_camera_delta', 0), ('exact_walk', True)]:
                    self.assertEqual(getattr(executor, name), expected)
                    self.assertEqual(result.data[name], expected)
        self.assertTrue(result.ok and result.data['handoff'] and result.data['inputs_released'])
        self.assertFalse(result.data['success_verified'])
        self.assertEqual(result.data['handoff_evidence'], handoff)
        self.assertEqual(result.data['path_matches'][0]['timestamp'], '16:19')
        self.assertEqual(result.data['path_matches'][0]['phase'], 'after_action')
        self.assertEqual(result.data['path_matches'][0]['reference_source'], 'video')
        self.assertEqual(result.data['path_matches'][0]['next_video_reference']['timestamp'], '16:21')

    def test_delegate_reports_realtime_movement_stall_as_parent_handoff(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        markers = [{"step": 1, "marker": {"screen_bearing": "front_right"}, "hint": "偏右"},
                   {"step": 2, "marker": None, "hint": "本帧未定位"}]
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"movement_stall_handoff", "handoff":True,
                    "events": [dict(event="quest_marker", **m) for m in markers],
                    "actions_uncertain":0, "actions_sent":4}):
                result=delegate("reach a landmark",8)
        self.assertEqual(result.data["quest_markers"], markers)
        self.assertTrue(result.ok)
        self.assertTrue(result.data["handoff"])
        self.assertFalse(result.data["success_verified"])
        self.assertIn("no reliable minimap terrain movement",result.data["hint"])

    def test_rejected_motion_handoff_preserves_settled_walk_and_failed_status(self):
        from unittest.mock import Mock
        action = {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}
        evidence = {"mode": "settled_minimap_match", "shift_px": [2, 0], "ncc": 0.96}
        events = [{"event": "decision", "tool": "uga_macro", "step": 1, "arguments": action},
                  {"event": "post_action_observation", "step": 1, "player_translated": False},
                  {"event": "settled_observation", "step": 3, "translation_evidence": evidence},
                  {"event": "tool_rejected", "step": 2, "result": {"error": "camera delta"}},
                  {"event": "tool_rejected", "step": 3, "result": {"error": "camera delta"}},
                  {"event": "movement_rejected_handoff", "reason": "rejected_action", "step": 3}]
        with tempfile.TemporaryDirectory() as tmp:
            delegate = module.Lumine2Delegate(target=module.WindowRef(12, 34), driver=Mock(held=()),
                route=module.Route("http://127.0.0.1:18101/v1", "Lumine2", "lumine2_movement", 9),
                run_dir=Path(tmp), action_lease=None, guard=lambda: None)
            with patch.object(module, "run_agent", return_value={
                    "stop_reason": "movement_rejected_handoff", "handoff": True,
                    "actions_sent": 1, "actions_uncertain": 0, "events": events}) as agent:
                result = delegate("bridge", 3, walk_keys=["W", "A"])
                self.assertEqual(agent.call_args.kwargs["executor"].walk_keys, frozenset("WA"))
                self.assertTrue(result.data["handoff"])
                self.assertFalse(result.ok)
                self.assertEqual(result.data["actions_rejected"], 2)
                self.assertEqual(result.data["rejections"][0]["error"], "camera delta")
                self.assertEqual(result.data["translation_evidence"], evidence)
                self.assertEqual(result.data["progress"], "moved")
                self.assertFalse(delegate("bridge", 3, execute=False).data["player_translated"])
                events[1]["event"] = "post_action_capture_failed"
                self.assertFalse(delegate("bridge", 3).data["player_translated"])
                events[1]["event"] = "tool_rejected"
                self.assertFalse(delegate("bridge", 3).data["player_translated"])

    def test_movement_evidence_requires_a_walking_input(self):
        camera={"tool":"uga_macro","arguments":{"steps":[{"op":"chunk","action":
            "<|action_start|>30 0 0 ; ; ; ; ; ;<|action_end|>"}]}}
        walk={"tool":"uga_macro","arguments":{"steps":[{"op":"chunk","action":
            "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}}
        self.assertFalse(module._has_movement_macro(camera))
        self.assertTrue(module._has_movement_macro(walk))

    def test_missing_forward_observations_break_minimap_accumulation(self):
        action={"steps":[{"op":"chunk","action":
            "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}
        events=[]
        for step in (1,3):
            events.extend([
                {"event":"decision","step":step,"tool":"uga_macro","arguments":action},
                {"event":"post_action_observation","step":step,"player_translated":False,
                 "camera_whip":False,"minimap_match_shift_px":[1.0,0.0],"minimap_match_ncc":0.9},
            ])
        self.assertIsNone(module._accumulated_forward_translation(events,{1,3}))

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
            self.assertTrue(agent.call_args.kwargs["execute"])
            self.assertFalse(agent.call_args.kwargs.get("two_stage_navigation",False))

    def test_delegate_can_preview_without_sending_inputs(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            proposed = {"steps": [{"op": "chunk", "action":
                "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"step_budget", "actions_uncertain":0,
                    "actions_sent":0, "actions_previewed":1,
                    "events":[{"event":"decision", "step":1, "tool":"uga_macro",
                               "arguments":proposed},
                              {"event":"action_result", "step":1, "tool":"uga_macro",
                               "preview":True, "ok":True, "result":{"preview":True}}]}) as agent:
                result=delegate("fixture",1,execute=False)
            self.assertIs(agent.call_args.kwargs["execute"],False)
            self.assertEqual(agent.call_args.kwargs["executor"].max_camera_delta,400)
            self.assertEqual(result.data["actions_previewed"],1)
            self.assertEqual(result.data["preview_actions"],
                             [{"tool":"uga_macro", "arguments":proposed}])
            self.assertEqual(result.data["net_walk_batches"],1)
            self.assertEqual(result.data["walk_batches_sent"],0)
            self.assertFalse(result.data["player_translated"])
            self.assertEqual(result.data["progress"],"preview_only")
            self.assertNotIn("uga_walk",result.data["hint"])

    def test_previews_exclude_stale_and_safety_blocked_native_proposals(self):
        from unittest.mock import Mock

        proposal = {"step": 1, "event": "native_proposal", "kind": "walk",
                    "slots": [["A"]] * 6, "mouse": [0, 0, 0]}
        raw = {"steps": [{"op": "chunk", "action":
            "<|action_start|>0 0 0 ; A ; A ; A ; A ; A ; A<|action_end|>"}]}
        events = [proposal,
                  {"event": "stale_preview", "step": 1, "observation_age_s": 6.5, "limit_s": 6},
                  {"event": "decision", "step": 1, "tool": "uga_macro", "arguments": raw},
                  {"event": "movement_proposal_rejected", "step": 1, "reason": "walk_keys_mismatch",
                   "proposed": ["A"], "authorized": ["D"], "rejected": ["A"]},
                  {"event": "movement_safety_handoff", "step": 1, "phase": "after_model",
                   "reason": "walk_keys_mismatch", "rejected": ["A"]}]
        with tempfile.TemporaryDirectory() as tmp:
            delegate = module.Lumine2Delegate(target=module.WindowRef(12, 34), driver=Mock(held=()),
                route=module.Route("http://127.0.0.1:18101/v1", "Lumine2", "lumine2_native_movement", 15),
                run_dir=Path(tmp), action_lease=None, guard=lambda: None, max_observation_age_s=6)
            with patch.object(module, "run_agent", return_value={
                    "stop_reason": "movement_safety_handoff", "handoff": True,
                    "model_calls": 1, "actions_sent": 0, "actions_previewed": 0,
                    "actions_uncertain": 0, "events": events}):
                result = delegate("只向右小步", 1, execute=False, walk_keys=["D"], exact_walk=True,
                                  max_walk_slices=1, max_camera_delta=0)
        self.assertTrue(result.ok)
        self.assertEqual(result.data["actions_previewed"], 0)
        self.assertEqual(result.data["native_proposals"], [proposal])
        self.assertEqual(result.data["preview_actions"], [])
        self.assertEqual(result.data["proposal_dispositions"], [{
            "step": 1, "kind": "walk", "disposition": "blocked",
            "handoff_reason": "walk_keys_mismatch", "rejected_keys": ["A"], "stale": True,
        }])

    def test_delegate_passes_system_suffix_to_movement_adapter(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None,
                system_suffix="external movement guidance")
            adapter=object()
            with patch.object(module,"_adapter",return_value=adapter) as make_adapter, \
                 patch.object(module,"run_agent",return_value={
                     "stop_reason":"step_budget", "actions_uncertain":0, "actions_sent":0}) as agent:
                delegate("fixture",1)
            self.assertEqual("external movement guidance",make_adapter.call_args.kwargs["system_suffix"])
            self.assertIs(adapter,agent.call_args.kwargs["adapter"])

    def test_multiple_walk_batches_without_translation_are_not_movement(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        action={"steps":[{"op":"chunk", "action":
            "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}
        events=[]
        for step in (1,2):
            events.extend([
                {"event":"decision", "step":step, "tool":"uga_macro", "arguments":action},
                {"event":"post_action_observation", "step":step, "player_translated":False,
                 "minimap_shift_px":[0.0,0.0], "visual_delta":"unchanged"},
            ])
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"step_budget", "actions_uncertain":0,
                    "actions_sent":2, "events":events}):
                result=delegate("fixture",2)
        self.assertEqual(2,result.data["net_walk_batches"])
        self.assertEqual(2,result.data["walk_batches_sent"])
        self.assertFalse(result.data["player_translated"])
        self.assertEqual("walk_sent_unverified",result.data["progress"])
        self.assertIn("Do not blindly repeat walking",result.data["hint"])

    def test_real_player_translation_is_the_only_moved_receipt(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        events=[
            {"event":"decision", "step":1, "tool":"uga_macro", "arguments":{"steps":[
                {"op":"chunk", "action":"<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}},
            {"event":"post_action_observation", "step":1, "player_translated":True,
             "minimap_shift_px":[3.0,4.0], "visual_delta":"changed"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"step_budget", "actions_uncertain":0,
                    "actions_sent":1, "events":events}):
                result=delegate("fixture",1)
        self.assertEqual(1,result.data["net_walk_batches"])
        self.assertEqual(1,result.data["walk_batches_sent"])
        self.assertTrue(result.data["player_translated"])
        self.assertEqual("moved",result.data["progress"])

    def test_accumulated_subthreshold_forward_minimap_matches_verify_translation(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        action={"steps":[{"op":"chunk", "action":
            "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}
        events=[]
        for step in (1,2):
            events.extend([
                {"event":"decision", "step":step, "tool":"uga_macro", "arguments":action},
                {"event":"post_action_observation", "step":step, "player_translated":False,
                 "camera_whip":False, "minimap_match_shift_px":[1.0,0.0],
                 "minimap_match_ncc":0.9, "minimap_shift_px":[0.0,0.0]},
            ])
        with tempfile.TemporaryDirectory() as tmp:
            driver=Mock();driver.held=()
            delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
            with patch.object(module,"run_agent",return_value={
                    "stop_reason":"step_budget", "actions_uncertain":0,
                    "actions_sent":2, "events":events}):
                result=delegate("fixture",2)
        self.assertTrue(result.data["player_translated"])
        self.assertEqual("moved",result.data["progress"])
        self.assertEqual("accumulated_forward_minimap_match",
                         result.data["translation_evidence"]["mode"])
        self.assertEqual([2.0,0.0],result.data["translation_evidence"]["shift_px"])

    def test_camera_interrupt_does_not_join_forward_minimap_matches(self):
        action=lambda text: {"steps":[{"op":"chunk", "action":text}]}
        events=[]
        decisions=(
            (1,"<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"),
            (2,"<|action_start|>30 0 0 ; ; ; ; ; ;<|action_end|>"),
            (3,"<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"),
        )
        for step,text in decisions:
            events.extend([
                {"event":"decision", "step":step, "tool":"uga_macro", "arguments":action(text)},
                {"event":"post_action_observation", "step":step, "player_translated":False,
                 "camera_whip":False, "minimap_match_shift_px":[1.0,0.0],
                 "minimap_match_ncc":0.9},
            ])
        self.assertIsNone(module._accumulated_forward_translation(events,{1,2,3}))

    def test_nonforward_and_preview_events_do_not_accumulate_minimap_matches(self):
        action={"steps":[{"op":"chunk", "action":
            "<|action_start|>0 0 0 ; W ; ; ; ; ;<|action_end|>"}]}
        events=[]
        for step in (1,2):
            events.extend([
                {"event":"decision", "step":step, "tool":"uga_macro", "arguments":action},
                {"event":"post_action_observation", "step":step, "player_translated":False,
                 "minimap_match_shift_px":[1.0,0.0], "minimap_match_ncc":0.9},
            ])
        self.assertIsNone(module._accumulated_forward_translation(events,set()))
        diagonal={"steps":[{"op":"chunk", "action":
            "<|action_start|>0 0 0 ; W D ; ; ; ; ;<|action_end|>"}]}
        events[0]["arguments"]=diagonal
        self.assertIsNone(module._accumulated_forward_translation(events,{1,2}))

    def test_camera_and_key_only_actions_are_distinct_from_empty_or_walk(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        cases=(
            ("camera", "<|action_start|>120 0 0 ; ; ; ; ; ;<|action_end|>"),
            ("key", "<|action_start|>0 0 0 ; E ; ; ; ; ;<|action_end|>"),
        )
        for label, action in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                driver=Mock();driver.held=()
                delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                    route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                    run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
                events=[
                    {"event":"decision", "step":1, "tool":"uga_macro", "arguments":{"steps":[
                        {"op":"chunk", "action":action}]}},
                    {"event":"post_action_observation", "step":1, "player_translated":False,
                     "minimap_shift_px":[0.0,0.0], "visual_delta":"changed"},
                ]
                with patch.object(module,"run_agent",return_value={
                        "stop_reason":"step_budget", "actions_uncertain":0,
                        "actions_sent":1, "events":events}):
                    result=delegate("fixture",1)
                self.assertEqual(0,result.data["net_walk_batches"])
                self.assertEqual(0,result.data["walk_batches_sent"])
                self.assertFalse(result.data["player_translated"])
                self.assertEqual("camera_or_key_only",result.data["progress"])
                self.assertNotIn("uga_walk",result.data["hint"])

    def test_empty_action_is_not_reported_as_camera_or_movement(self):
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
                    "actions_uncertain":0, "actions_sent":0,
                    "events":[{"event":"decision", "step":1, "tool":"uga_observe",
                               "arguments":{}}]}):
                result=delegate("fixture",1)
        self.assertEqual("empty_action",result.data["progress"])
        self.assertEqual(0,result.data["net_walk_batches"])
        self.assertNotIn("uga_walk",result.data["hint"])

    def test_walk_batch_count_preserves_batches_and_normalizes_supported_aliases(self):
        events = [
            {"event":"decision", "tool":"uga_macro", "arguments":{"steps":[
                {"tap":{"keys":["w"]}}, {"op":"hold", "keys":["D"], "ms":60}]}},
            {"event":"decision", "tool":"uga_macro", "arguments":{"steps":[
                {"op":"chunk", "action":"<|action_start|>0 0 0 ; A ; S ; ; ; ;<|action_end|>"}]}},
            {"event":"decision", "tool":"uga_macro", "arguments":{"steps":[
                {"op":"chunk", "action":"<|action_start|>120 0 0 ; E ; ; ; ; ;<|action_end|>"}]}},
            {"event":"post_action_observation", "player_translated":True},
        ]
        self.assertEqual(2,module._count_walk_batches(events))

    def test_incomplete_and_empty_reports_never_invent_walking_or_displacement(self):
        from unittest.mock import Mock
        @contextmanager
        def lease():yield
        walk_events = [{"event":"decision", "step":step, "tool":"uga_macro", "arguments":{
            "steps":[{"op":"hold", "keys":["W"], "ms":60}]}} for step in (1,2)]
        zero_events = [
            {"event":"decision", "step":1, "tool":"uga_macro", "arguments":{"steps":[
                {"op":"chunk", "action":"<|action_start|>0 0 0 ; ; ; ; ; ;<|action_end|>"}]}},
            {"event":"post_action_observation", "step":1, "player_translated":False},
        ]
        cases = (
            ("missing_events", True, {"actions_sent":2}, "action_type_unknown", 0, 0),
            ("proposed_not_sent", True, {"events":walk_events}, "walk_proposed_not_sent", 2, 0),
            ("preview_two_walks", False, {"events":walk_events, "actions_previewed":2}, "preview_only", 2, 0),
            ("zero_chunk", True, {"events":zero_events, "actions_sent":1}, "empty_action", 0, 0),
            ("preview_empty", False, {}, "preview_only", 0, 0),
            ("sent_without_translation_evidence", True, {"actions_sent":2, "events":walk_events + [
                {"event":"post_action_observation", "step":1},
                {"event":"post_action_capture_failed", "step":2},
            ]}, "walk_sent_unverified", 2, 2),
        )
        for label, execute, fields, progress, proposed, sent in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                driver=Mock();driver.held=()
                delegate=module.Lumine2Delegate(target=module.WindowRef(12,34),driver=driver,
                    route=module.Route("http://127.0.0.1:18101/v1","Lumine2","lumine2_movement",9),
                    run_dir=Path(tmp),action_lease=lease,guard=lambda:None)
                report={"stop_reason":"step_budget", "actions_uncertain":0, "actions_sent":0, **fields}
                with patch.object(module,"run_agent",return_value=report):
                    result=delegate("fixture",2,execute=execute)
                self.assertEqual(progress,result.data["progress"])
                self.assertEqual(proposed,result.data["net_walk_batches"])
                self.assertEqual(sent,result.data["walk_batches_sent"])
                self.assertIs(result.data["player_translated"],False)
                self.assertNotIn("uga_walk",result.data["hint"])

if __name__=="__main__": unittest.main()
