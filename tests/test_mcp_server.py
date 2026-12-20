import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from PIL import Image

from uga.mcp_server import MCPController, MCPServer, validate_uga_action


class MCPServerTests(unittest.TestCase):
    def test_initialize_and_tool_list(self):
        server = MCPServer()
        initialized = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(initialized["result"]["protocolVersion"], "2024-11-05")
        listed = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = listed["result"]["tools"]
        self.assertEqual({tool["name"] for tool in tools},
                         {"uga_live", "uga_kb_search", "list_game_windows", "select_game_target", "observe_game",
                          "inspect_follow_guide", "start_lumine2", "delegate_lumine2",
                          "execute_uga_action", "lumine2_status", "stop_lumine2"})
        inspect = next(tool for tool in tools if tool["name"] == "inspect_follow_guide")
        self.assertTrue(inspect["annotations"]["readOnlyHint"])
        self.assertIn("reference_index", inspect["inputSchema"]["properties"])
        start = next(tool for tool in tools if tool["name"] == "start_lumine2")
        self.assertEqual(start["inputSchema"]["properties"]["task"]["maxLength"], 1200)
        self.assertEqual(start["inputSchema"]["properties"]["follow_guide"]["pattern"],
                         "^[a-z0-9-]{1,80}$")
        delegate = next(tool for tool in tools if tool["name"] == "delegate_lumine2")
        properties = delegate["inputSchema"]["properties"]
        self.assertEqual(properties["max_batches"]["default"], 6)
        self.assertTrue(properties["execute"]["default"])
        self.assertIn("follow_block", properties)
        self.assertEqual(set(properties["walk_keys"]["items"]["enum"]), set("WASD"))
        self.assertTrue(properties["walk_keys"]["uniqueItems"])
        self.assertEqual(properties["max_walk_slices"]["minimum"], 1)
        self.assertEqual(properties["max_walk_slices"]["maximum"], 6)
        action = next(tool for tool in tools if tool["name"] == "execute_uga_action")
        self.assertIn("look", action["inputSchema"]["properties"]["kind"]["enum"])
        self.assertIn("turn", action["inputSchema"]["properties"]["kind"]["enum"])
        self.assertIn("key_tap", action["inputSchema"]["properties"]["kind"]["enum"])
        self.assertEqual(action["inputSchema"]["properties"]["deg"]["maximum"], 45)
        self.assertIn("capture_id", action["inputSchema"]["required"])

    def test_initialize_negotiates_supported_versions_and_structured_content(self):
        server = MCPServer()
        modern = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                "params": {"protocolVersion": "2025-11-25"}})
        self.assertEqual(modern['result']['protocolVersion'], '2025-11-25')
        legacy = server.handle({"jsonrpc": "2.0", "id": 2, "method": "initialize",
                                "params": {"protocolVersion": "2024-11-05"}})
        self.assertEqual(legacy['result']['protocolVersion'], '2024-11-05')
        result = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                "params": {"name": "lumine2_status", "arguments": {}}})
        self.assertFalse(result['result']['structuredContent']['active'])
        fallback = server.handle({"jsonrpc": "2.0", "id": 4, "method": "initialize",
                                  "params": {"protocolVersion": "2026-07-28"}})
        self.assertEqual(fallback['result']['protocolVersion'], '2025-11-25')
        result = server.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                "params": {"name": "lumine2_status", "arguments": {}}})
        self.assertIn('structuredContent', result['result'])

    def test_qoder_local_image_fallback_does_not_overwrite_an_existing_capture(self):
        import base64
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from PIL import Image

        with TemporaryDirectory() as tmp, Image.new('RGB', (16, 12), 'blue') as frame:
            controller = Mock(session={'run_dir': Path(tmp)})
            controller.observe_game.return_value = ({'capture_id': 'a' * 32, 'hud': {'ui_mode': 'test'}}, frame)
            result = MCPServer(controller, local_images=True).handle({
                'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                'params': {'name': 'observe_game', 'arguments': {}}})['result']
            payload = result['structuredContent']
            image_path = Path(payload['local_image']['path'])
            self.assertEqual(payload['local_image']['capture_id'], 'a' * 32)
            self.assertEqual(image_path, Path(tmp) / 'observations' / ('a' * 32 + '.jpg'))
            self.assertEqual(json.loads(result['content'][0]['text']), payload)
            self.assertEqual(image_path.read_bytes(), base64.b64decode(result['content'][1]['data']))
            self.assertEqual(result['content'][1]['type'], 'image')
            with Image.open(image_path) as saved:
                self.assertEqual(saved.size, (16, 12))
            duplicate = MCPServer(controller, local_images=True)
            with self.assertRaises(FileExistsError):
                duplicate._local_image('observe_game', payload, result['content'][1])

    def test_qoder_local_write_error_preserves_the_action_receipt(self):
        from unittest.mock import Mock, patch
        from PIL import Image

        server = MCPServer(Mock(), local_images=True)
        data = {'observation': {'capture_id': 'b' * 32}, 'inputs_released': True, 'actions_sent': 1}
        with Image.new('RGB', (8, 8)) as frame, patch.object(server, '_invoke', return_value=(data, frame)), \
                patch.object(server, '_local_image', side_effect=PermissionError):
            result = server.handle({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                                    'params': {'name': 'delegate_lumine2'}})['result']
        self.assertEqual(result['structuredContent'], {**data, 'local_image': {'error': 'PermissionError'}})
        self.assertEqual(result['content'][1]['type'], 'image')

    def test_turn_is_a_bounded_calibrated_rotation(self):
        self.assertEqual(validate_uga_action({"kind": "turn", "deg": -45}),
                         {"kind": "turn", "deg": -45.0})
        for arguments in (
            {"kind": "turn"},
            {"kind": "turn", "deg": 46},
            {"kind": "turn", "deg": -45.1},
            {"kind": "turn", "deg": True},
            {"kind": "turn", "deg": float("nan")},
            {"kind": "turn", "deg": 10, "dx": 5},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_uga_action(arguments)

    def test_observation_includes_spatial_route_evidence(self):
        from unittest.mock import patch
        from uga.mcp_server import _observation

        spatial = {"quest_marker": {"screen_bearing": "front_left"},
                   "minimap_compass": {"camera_heading_deg": 215.0,
                                       "turn_error_deg": -12.0}}
        with patch("uga.mcp_server.read_frame", return_value=Image.new('RGB', (320, 200))), \
             patch("uga.mcp_server.inspect_hud", return_value={"ui_mode": "world_gameplay"}), \
             patch("uga.mcp_server.is_map_open", return_value={"open": False}), \
             patch("uga.mcp_server.inspect_spatial", return_value=spatial), \
             patch("uga.mcp_server.read_quest_tracker", return_value={"visible": True, "objective": "激活台座", "distance_m": 79}):
            observation, _ = _observation(object())
        self.assertEqual(spatial, observation["spatial"])
        self.assertEqual("已识别到任务追踪文字，请上层与当前目标核对", observation["tracking_notice"])
        self.assertFalse(observation["map"]["open"])

    def test_marker_distance_is_separate_from_tracker_and_respects_ocr_switch(self):
        from unittest.mock import patch
        from uga.mcp_server import _observation

        marker = {'at': [.38, .27], 'distance_label': True, 'direction_only': False,
                  'visible': True, 'screen_bearing': 'center'}
        with (patch('uga.mcp_server.read_frame', return_value=Image.new('RGB', (320, 200))),
              patch('uga.mcp_server.inspect_hud', return_value={'ui_mode': 'world_gameplay'}),
              patch('uga.mcp_server.is_map_open', return_value={'open': False}),
              patch('uga.mcp_server.inspect_spatial', return_value={'quest_marker': marker}),
              patch('uga.mcp_server.read_quest_tracker', return_value={'visible': True, 'objective': '激活台座', 'distance_m': None}),
              patch('uga.mcp_server.read_marker_distance', return_value=19) as read_distance):
            _observation(object(), include_ocr=False)
            read_distance.assert_not_called()
            result, _ = _observation(object())
            self.assertEqual(result['spatial']['quest_marker']['distance_m'], 19)
            self.assertIn('约19米', result['spatial']['quest_marker_hint'])
            self.assertIsNone(result['quest_tracker']['distance_m'])

    def test_start_passes_stable_session_task(self):
        from unittest.mock import Mock

        controller = Mock()
        MCPServer(controller)._invoke("start_lumine2", {
            "task": "follow the marked stone path", "follow_guide": "inexhaustible-rivers"})
        controller.start_lumine2.assert_called_once_with(
            True, "follow the marked stone path", "inexhaustible-rivers")

    def test_start_rejects_invalid_session_task(self):
        controller = MCPController()
        for task in ("", "   ", "x" * 1201, []):
            with self.subTest(task=task), self.assertRaises(ValueError):
                controller.start_lumine2(task=task)

    def test_start_loads_only_local_follow_guide_ids(self):
        controller = MCPController()
        with self.assertRaisesRegex(ValueError, "follow_guide must be a guide id"):
            controller.start_lumine2(follow_guide="../secret")
        with self.assertRaisesRegex(RuntimeError, "select a visible Genshin window"):
            controller.start_lumine2(follow_guide="inexhaustible-rivers")

    def test_inspect_follow_guide_discovers_multiple_local_guides_read_only(self):
        from unittest.mock import patch

        controller = MCPController()
        server = MCPServer(controller)
        with (patch.object(controller, "list_game_windows", side_effect=AssertionError("game access")) as list_windows,
              patch.object(controller, "observe_game", side_effect=AssertionError("game access")) as observe,
              patch("uga.mcp_server._observation", side_effect=AssertionError("game capture")) as capture,
              patch("uga.mcp_server.Lumine2Delegate", side_effect=AssertionError("model access")) as model):
            discovered, image = server._invoke("inspect_follow_guide", {})
            self.assertIsNone(image)
            self.assertFalse(discovered["available"])
            self.assertGreaterEqual(len(discovered["guide_ids"]), 2)
            for guide_id in discovered["guide_ids"][:2]:
                report, image = server._invoke("inspect_follow_guide", {"follow_guide": guide_id})
                self.assertTrue(report["available"])
                self.assertGreater(len(report["stages"]), 1)
                self.assertEqual([stage["number"] for stage in report["stages"]],
                                 list(range(1, len(report["stages"]) + 1)))
                self.assertTrue(all("blocked" in stage and "blocked_prerequisites" in stage
                                    for stage in report["stages"]))
                self.assertIsNone(image)
        list_windows.assert_not_called()
        observe.assert_not_called()
        capture.assert_not_called()
        model.assert_not_called()
        self.assertIsNone(controller.session)

    def test_inspect_follow_guide_no_assets_and_rejects_illegal_path(self):
        from unittest.mock import patch

        controller = MCPController()
        with patch("uga.mcp_server._available_follow_guide_ids", return_value=[]):
            report, image = controller.inspect_follow_guide()
        self.assertFalse(report["available"])
        self.assertEqual(report["guide_ids"], [])
        self.assertIsNone(image)
        for invalid in ("../secret", "C:/secret", "missing-guide"):
            with self.subTest(follow_guide=invalid), self.assertRaises(ValueError):
                controller.inspect_follow_guide(invalid)
        from uga.mcp_server import _load_declared_reference_image
        with self.assertRaisesRegex(ValueError, "project-relative"):
            _load_declared_reference_image({"image": "../outside.jpg"})

    def test_inspect_follow_block_returns_local_detail_and_optional_reference_image(self):
        from uga.mcp_server import ROOT

        controller = MCPController()
        report, image = controller.inspect_follow_guide(
            "inexhaustible-rivers", "river-upper-79m-start")
        block = report["block"]
        self.assertIn("沿左侧实心草坡和石阶", block["text"])
        self.assertIn("星形镜", block["cue"])
        self.assertEqual(block["status"], "historical-local-only")
        self.assertIn("visual", {item["type"] for item in block["acceptance"]})
        self.assertIn("goto-visible-landmark", block["available_actions"])
        self.assertEqual(block["blocked_prerequisites"], [])
        self.assertEqual(report["neighbors"]["previous"]["id"], "river-entry-check")
        self.assertEqual(report["neighbors"]["next"]["id"], "river-upper-corridor")
        self.assertTrue(report["references"])
        self.assertTrue(report["reference_notice"].find("不能证明") >= 0)
        self.assertIsNone(image)

        selected, image = controller.inspect_follow_guide(
            "grinn-npc-short", "grinn-talk", reference_index=0)
        self.assertEqual(selected["selected_reference"]["index"], 0)
        self.assertTrue(selected["selected_reference"]["image"].startswith("artifacts/"))
        self.assertIsNotNone(image)
        self.assertGreater(image.width, 0)
        self.assertTrue((ROOT / selected["selected_reference"]["image"]).is_file())
        image.close()
        with self.assertRaisesRegex(ValueError, "reference_index requires follow_block"):
            controller.inspect_follow_guide("grinn-npc-short", reference_index=0)
        with self.assertRaisesRegex(ValueError, "out of range"):
            controller.inspect_follow_guide("grinn-npc-short", "grinn-talk", reference_index=8)

    def test_inspect_follow_guide_uses_bound_session_without_mutating_it(self):
        from uga.follow_guide import load_follow_guide
        from uga.mcp_server import ROOT

        guide = load_follow_guide(ROOT / "guides" / "follow" / "grinn-npc-short.json")
        session = {"follow_guide": guide, "started": {"follow_guide_id": "grinn-npc-short"}}
        controller = MCPController()
        controller.session = session
        report, image = controller.inspect_follow_guide(follow_block="grinn-approach")
        self.assertTrue(report["bound_to_session"])
        self.assertEqual(report["guide_id"], "grinn-npc-short")
        self.assertEqual(report["block"]["id"], "grinn-approach")
        self.assertIsNone(image)
        self.assertIs(controller.session, session)

    def test_river_task_automatically_binds_its_follow_guide(self):
        from unittest.mock import patch
        from uga.mcp_server import ROOT

        controller = MCPController()
        guide_path = ROOT / "guides" / "follow" / "inexhaustible-rivers.json"
        for task in ("The Rivers Shall Not Run Dry", "不可使一切江河干涸"):
            with self.subTest(task=task), patch(
                    "uga.mcp_server.load_follow_guide", return_value=object()) as load_guide, \
                    patch.object(controller, "_require_target", side_effect=RuntimeError("stop before session start")):
                with self.assertRaisesRegex(RuntimeError, "stop before session start"):
                    controller.start_lumine2(task=task)
                load_guide.assert_called_once_with(guide_path)

    def test_delegate_defaults_to_six_batches(self):
        from unittest.mock import Mock

        controller = Mock()
        MCPServer(controller)._invoke("delegate_lumine2", {"objective": "continue along the path"})
        controller.delegate_lumine2.assert_called_once_with(
            "continue along the path", 6, True, True, None, None, None)

    def test_walk_keys_applies_only_to_one_delegation_and_rejects_typos_before_focus(self):
        from unittest.mock import Mock, patch

        controller = MCPController()
        delegate = Mock()
        delegate.return_value.as_dict.side_effect = lambda: {"ok": True}
        controller.session = {"delegate": delegate, "driver": Mock(held=set(), journal=[])}
        controller.target = object()
        server = MCPServer(controller)
        with patch.object(controller, "_focus_target") as focus, patch(
                "uga.mcp_server._observation", return_value=({}, None)):
            for keys in ("W", ["Shift"], ["D", "D"], ["w"], [None], [["W"]], None):
                with self.subTest(keys=keys), self.assertRaises(ValueError):
                    server._invoke("delegate_lumine2", {"objective": "bridge", "walk_keys": keys})
            with self.assertRaises(ValueError):
                server._invoke("delegate_lumine2", {"objective": "bridge", "walk_key": ["W"]})
            focus.assert_not_called()
            for keys in (["W", "A"], []):
                server._invoke("delegate_lumine2", {"objective": "bridge", "walk_keys": keys})
                self.assertEqual(delegate.call_args.kwargs["walk_keys"], keys)
                self.assertFalse(delegate.call_args.kwargs['native_direct'])
                self.assertIn("400", delegate.call_args.args[0])
            server._invoke("delegate_lumine2", {"objective": "glide"})
            self.assertTrue(delegate.call_args.kwargs['native_direct'])
            self.assertIsNone(delegate.call_args.kwargs["walk_keys"])
            self.assertEqual(delegate.call_args.args[0], "glide")

    def test_max_walk_slices_propagates_and_requires_walk_keys(self):
        from unittest.mock import Mock

        controller = Mock()
        MCPServer(controller)._invoke("delegate_lumine2", {
            "objective": "walk", "walk_keys": ["W", "A"], "max_walk_slices": 3})
        controller.delegate_lumine2.assert_called_once_with("walk", 6, True, True, None, ["W", "A"], 3)
        for arguments in (
                {"objective": "walk", "walk_keys": ["W"], "max_walk_slices": 0},
                {"objective": "walk", "walk_keys": ["W"], "max_walk_slices": 7},
                {"objective": "walk", "walk_keys": ["W"], "max_walk_slices": True},
                {"objective": "walk", "max_walk_slices": 2}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                MCPController().delegate_lumine2(**arguments)

    def test_motion_contract_reaches_delegate_and_invalid_options_never_focus(self):
        from unittest.mock import Mock, patch
        controller = MCPController()
        self.assertEqual(controller.status()['movement_revision'], 'native-direct-v8')
        controller.target = object()
        server = MCPServer(controller)
        delegate = Mock()
        delegate.return_value.as_dict.side_effect = lambda: {'ok': True}
        controller.session = {'delegate': delegate, 'driver': Mock(held=set(), journal=[])}
        args = dict(objective='向左前移动', walk_keys=['W', 'A'], exact_walk=True,
                    max_camera_delta=0, max_walk_slices=2, execute=False, trim_walk=True)
        with patch.object(controller, '_focus_target') as focus, patch.object(controller, 'observe_game', return_value=({}, None)):
            for invalid in (dict(walk_keys=['W', 'S']), dict(walk_keys=['A', 'D']), dict(walk_keys=[]),
                            dict(exact_walk=1), dict(max_camera_delta=-1), dict(max_camera_delta=401),
                            dict(max_camera_delta=False), dict(max_camera_delta=None), dict(max_walk_slices=None),
                            dict(trim_walk=1), dict(trim_walk=None), dict(exact_walk=False), dict(max_camera_delta=1)):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    server._invoke('delegate_lumine2', {**args, **invalid})
            with self.assertRaises(ValueError):
                server._invoke('delegate_lumine2', dict(objective='转镜', max_camera_delta=400))
            focus.assert_not_called()
            server._invoke('delegate_lumine2', args)
            prompt = delegate.call_args.args[0]
            for text in ('向左前移动时', '完整填写 W A', '最多2组', '其余组留空', '锁定镜头', '从脚边到短步落点'):
                self.assertIn(text, prompt)
            self.assertIn('连续落脚面', prompt)
            self.assertNotIn('可全空停步', prompt)
            for key in ('exact_walk', 'walk_keys', 'max_walk_slices', 'max_camera_delta', 'execute', 'trim_walk'):
                self.assertEqual(delegate.call_args.kwargs[key], args[key])
            server._invoke('delegate_lumine2', {'objective': '下一段'})
            self.assertFalse(delegate.call_args.kwargs['trim_walk'])
            self.assertFalse(delegate.call_args.kwargs['exact_walk'])
            self.assertEqual(delegate.call_args.kwargs['max_camera_delta'], 400)
            self.assertIsNone(delegate.call_args.kwargs['max_walk_slices'])

    def test_delegate_preview_is_explicit(self):
        from unittest.mock import Mock

        controller = Mock()
        MCPServer(controller)._invoke("delegate_lumine2", {
            "objective": "hold position", "execute": False, "follow_block": "river-entry-check"})
        controller.delegate_lumine2.assert_called_once_with(
            "hold position", 6, True, False, "river-entry-check", None, None)

    def test_direct_delegate_keeps_landmark_prompt_and_returns_phase_to_director(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from uga.follow_guide import load_follow_guide
        from uga.mcp_server import ROOT

        guide = load_follow_guide(ROOT / "guides" / "follow" / "inexhaustible-rivers.json")
        driver = Mock(held=set(), journal=[])
        delegate = Mock(return_value=SimpleNamespace(as_dict=lambda: {"ok": True}))
        controller = MCPController()
        controller.target = object()
        controller.session = {"follow_guide": guide, "started": {"follow_guide_id": "inexhaustible-rivers"},
                              "driver": driver, "delegate": delegate, "tracker_watcher": None}
        with patch.object(controller, "_focus_target"), patch(
                "uga.mcp_server._observation", return_value=({"tracking_state": "visible"}, None)):
            result, _ = controller.delegate_lumine2(
                "从上层局部目标继续走", execute=False, follow_block="river-upper-79m-start")
        prompt = delegate.call_args.args[0]
        self.assertEqual(prompt, "从上层局部目标继续走")
        self.assertTrue(delegate.call_args.kwargs['native_direct'])
        self.assertTrue(result['native_direct'])
        self.assertIn('79m高台', result['bound_follow_phase']['cue'])
        self.assertEqual(result["bound_follow_phase"]["block_id"], "river-upper-79m-start")
        self.assertEqual(result["bound_follow_phase"]["number"], 2)
        self.assertFalse(result["success_verified"])

    def test_walking_anchors_are_bound_to_current_block_and_cached_only_in_session(self):
        from unittest.mock import Mock, patch
        from uga.follow_guide import load_follow_guide
        from uga.mcp_server import ROOT

        controller = MCPController()
        delegate = Mock()
        delegate.return_value.as_dict.side_effect = lambda: {'ok': True}
        controller.session = {'follow_guide': load_follow_guide(ROOT / 'guides/follow/inexhaustible-rivers.json'),
                              'driver': Mock(held=set(), journal=[]), 'delegate': delegate}
        controller.target = object()
        with patch.object(controller, '_focus_target'), patch('uga.mcp_server._observation', return_value=({}, None)), \
                patch('uga.mcp_server._path_anchors', side_effect=[[1], []]) as build:
            for block, keys, expected in [('river-upper-79m-start', ['W'], [1]),
                                          ('river-upper-79m-start', ['W'], [1]),
                                          ('river-upper-corridor', ['W'], []),
                                          ('river-upper-79m-start', None, [1]),
                                          ('river-upper-79m-start', [], None)]:
                controller.delegate_lumine2('walk', follow_block=block, walk_keys=keys, execute=False)
                self.assertEqual(delegate.call_args.kwargs['path_anchors'], expected)
                if keys is not None:
                    self.assertEqual('地标参考' in delegate.call_args.args[0], expected == [])
                    self.assertNotIn('215°', delegate.call_args.args[0])
            self.assertEqual(build.call_count, 2)

    def test_exact_walk_does_not_receive_route_cue_when_reference_images_are_missing(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from uga.follow_guide import load_follow_guide
        from uga.mcp_server import ROOT

        guide = load_follow_guide(ROOT / 'guides/follow/inexhaustible-rivers.json')
        block_id = 'river-upper-corridor'
        cue = guide.block(block_id).block.cue
        driver = Mock(held=set(), journal=[])
        delegate = Mock(return_value=SimpleNamespace(as_dict=lambda: {'ok': True}))
        controller = MCPController()
        controller.target = object()
        controller.session = {'follow_guide': guide, 'started': {'follow_guide_id': 'inexhaustible-rivers'},
                              'driver': driver, 'delegate': delegate, 'tracker_watcher': None}
        with patch.object(controller, '_focus_target'), \
                patch('uga.mcp_server._observation', return_value=({}, None)), \
                patch('uga.mcp_server._path_anchors', return_value=[]):
            controller.delegate_lumine2(
                '只向前走到可见石阶边缘即停', execute=False, follow_block=block_id,
                walk_keys=['W'], exact_walk=True, max_walk_slices=1, max_camera_delta=0)

        prompt = delegate.call_args.args[0]
        self.assertNotIn(cue, prompt)
        self.assertIn('只向前走到可见石阶边缘即停', prompt)
        self.assertIn('向前移动时，每个非空按键组必须完整填写 W', prompt)
        self.assertEqual(delegate.call_args.kwargs['path_anchors'], [])

    def test_guided_lumine2_execution_allows_the_verified_79m_entry(self):
        from uga.follow_guide import load_follow_guide
        from uga.mcp_server import ROOT

        guide = load_follow_guide(ROOT / "guides" / "follow" / "inexhaustible-rivers.json")
        controller = MCPController()
        controller.target = object()
        controller.session = {"follow_guide": guide}
        entry, _ = controller.inspect_follow_guide(follow_block="river-entry-check")
        self.assertFalse(entry["block"]["runnable"])
        with self.assertRaisesRegex(RuntimeError, "no executable actions"):
            controller._require_follow_execution("river-entry-check", execute=True)
        controller._require_follow_execution("river-upper-79m-start", execute=True)
        controller._require_follow_execution("river-upper-corridor", execute=True)
        with self.assertRaisesRegex(ValueError, "follow_block is required"):
            controller._require_follow_execution(None, execute=True)

    def test_stair_survey_allows_approach_but_keeps_live_manual_check(self):
        from uga.follow_guide import load_follow_guide
        from uga.mcp_server import ROOT

        controller = MCPController()
        controller.session = {"follow_guide": load_follow_guide(
            ROOT / "guides" / "follow" / "inexhaustible-rivers.json")}
        stage = "river-blueprint-turn-survey"
        report, _ = controller.inspect_follow_guide(follow_block=stage)
        block = report["block"]
        self.assertTrue(block["runnable"])
        self.assertEqual(block["kind"], "verify")
        self.assertEqual(block["status"], "unverified")
        self.assertEqual(set(block["available_actions"]),
                         {"observe", "goto-visible-landmark", "turn-survey", "stop"})
        self.assertEqual(block["guide_evidence"]["kind"], "manual")
        self.assertEqual([check["type"] for check in block["acceptance"]], ["manual"])
        self.assertEqual(report["neighbors"]["next"]["id"], "river-blueprint-upper-platform")
        controller._require_follow_execution(stage, execute=True)
        controller._require_follow_execution(stage, execute=True, operation='restricted_motion')
        with self.assertRaisesRegex(ValueError, 'walk_keys'):
            controller.delegate_lumine2('上楼', follow_block=stage)
        controller.target = object()
        with self.assertRaisesRegex(ValueError, 'survey'):
            controller.execute_uga_action({'kind': 'key_tap', 'key': 'f'}, follow_block=stage)
        with self.assertRaisesRegex(RuntimeError, "no executable actions"):
            controller._require_follow_execution("river-build-mode", execute=True)

    def test_follow_block_is_forwarded_for_direct_actions(self):
        from unittest.mock import Mock

        controller = Mock()
        MCPServer(controller)._invoke("execute_uga_action", {
            "kind": "walk", "direction": "w", "follow_block": "river-upper-79m-start", "capture_id": "a" * 32})
        controller.execute_uga_action.assert_called_once_with(
            {"kind": "walk", "direction": "w"}, True, "river-upper-79m-start", "a" * 32)

    def test_capture_ids_are_one_use_bound_to_target_and_expire(self):
        import time

        controller = MCPController()
        controller.target = object()
        controller._capture = ("a" * 32, controller.target, time.monotonic() + 1)
        self.assertGreater(controller.consume_capture("a" * 32), time.monotonic())
        with self.assertRaisesRegex(ValueError, "first to obtain"):
            controller.consume_capture("a" * 32)
        controller._capture = ("b" * 32, object(), time.monotonic() + 1)
        with self.assertRaisesRegex(ValueError, "stale or mismatched"):
            controller.consume_capture("b" * 32)
        controller._capture = ("c" * 32, controller.target, time.monotonic() - 1)
        with self.assertRaisesRegex(ValueError, "stale or mismatched"):
            controller.consume_capture("c" * 32)

    def test_stop_keeps_session_lease_until_input_release_is_verified(self):
        from contextlib import nullcontext
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch

        class Driver:
            def __init__(self):
                self.inputs = ["W"]

            @property
            def held(self):
                return tuple(self.inputs)

            def release_all(self):
                if not fail_release[0]:
                    self.inputs.clear()

        fail_release = [True]
        driver = Driver()
        lease = Mock(__exit__=Mock())
        with TemporaryDirectory() as root:
            controller = MCPController()
            controller.session = {"driver": driver, "lease": lease, "run_dir": Path(root),
                                  "route": None, "direct": None}
            with patch.object(controller, "_action_lease", return_value=lambda: nullcontext()):
                result = controller.stop_lumine2()
                self.assertFalse(result["stopped"])
                self.assertIs(controller.session["driver"], driver)
                lease.__exit__.assert_not_called()
                fail_release[0] = False
                result = controller.stop_lumine2()
        self.assertTrue(result["stopped"])
        self.assertTrue(result["inputs_released"])
        self.assertIsNone(controller.session)
        lease.__exit__.assert_called_once()

    def test_focus_once_reactivates_before_input(self):
        from unittest.mock import Mock, patch

        controller = MCPController()
        desktop = Mock()
        desktop.is_active.side_effect = [False, True]
        desktop.activate.return_value = True
        target = object()
        driver = Mock(target=target, desktop=desktop)
        with patch("uga.mcp_server.time.sleep") as sleep:
            controller._focus_target(driver, True)
        desktop.activate.assert_called_once_with(target)
        sleep.assert_called_once_with(0.25)

    def test_no_focus_request_fails_closed(self):
        from unittest.mock import Mock

        controller = MCPController()
        desktop = Mock()
        desktop.is_active.return_value = False
        driver = Mock(target=object(), desktop=desktop)
        with self.assertRaisesRegex(RuntimeError, "no background input"):
            controller._focus_target(driver, False)
        desktop.activate.assert_not_called()

    def test_wait_is_bounded(self):
        self.assertEqual(validate_uga_action({"kind": "wait", "ms": 4000}),
                         {"kind": "wait", "ms": 4000})
        for arguments in (
            {"kind": "wait", "ms": 4001},
            {"kind": "wait", "ms": True},
            {"kind": "wait", "ms": 100, "extra": "ignored"},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_uga_action(arguments)

    def test_key_tap_exposes_single_parent_directed_gameplay_key(self):
        self.assertEqual(validate_uga_action({"kind": "key_tap", "key": "Esc"}),
                         {"kind": "key_tap", "key": "esc", "hold_ms": 70})
        self.assertEqual(validate_uga_action({"kind": "key_tap", "key": "J", "ms": 100}),
                         {"kind": "key_tap", "key": "j", "hold_ms": 100})
        for arguments in (
            {"kind": "key_tap"},
            {"kind": "key_tap", "key": "Delete"},
            {"kind": "key_tap", "key": "f", "ms": 39},
            {"kind": "key_tap", "key": "f", "ms": 1501},
            {"kind": "key_tap", "key": "f", "ms": True},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_uga_action(arguments)

    def test_tracker_observation_distinguishes_map_and_missing_text(self):
        from unittest.mock import patch
        from uga.mcp_server import _observation

        with patch("uga.mcp_server.read_frame", return_value=object()), \
             patch("uga.mcp_server.inspect_hud", return_value={"ui_mode": "unknown"}), \
             patch("uga.player_state.detect_player_state", return_value={"state": "map"}), \
             patch("uga.mcp_server.is_map_open", return_value={"open": True}), \
             patch("uga.mcp_server.inspect_spatial", return_value={}), \
             patch("uga.mcp_server.read_quest_tracker", return_value={"visible": False}):
            observation, _ = _observation(object())
        self.assertEqual("地图界面中，需返回世界画面后复核追踪状态", observation["tracking_notice"])

    def test_device_aim_ignores_map_lights_and_world_badge(self):
        from unittest.mock import patch
        from uga.mcp_server import _observation

        with (patch('uga.mcp_server.read_frame'),
              patch('uga.mcp_server.inspect_hud', return_value={'ui_mode': 'unknown'}),
              patch('uga.player_state.detect_player_state', return_value={'state': 'device_aim'}),
              patch('uga.mcp_server.is_map_open') as check_map,
              patch('uga.mcp_server.inspect_spatial') as spatial,
              patch('uga.mcp_server.read_quest_tracker') as tracker):
            data, _ = _observation(object())
        self.assertEqual(data['hud']['ui_mode'], 'device_aim')
        self.assertEqual(data['tracking_state'], 'device_aim')
        self.assertFalse(data['map']['open'])
        self.assertIsNone(data['spatial']['quest_marker'])
        for fn in check_map, spatial, tracker:
            fn.assert_not_called()

    def test_device_and_world_replays(self):
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from uga.mcp_server import _observation

        root = Path(__file__).resolve().parents[1] / 'artifacts/qwen4-quest-runs/mcp'
        for path, mode in [('follow-s_k83vjh/007-observe_game-1.jpg', 'device_aim'),
                           ('follow-ezfio6d3/008-observe_game-1.jpg', 'device_aim'),
                           ('stdio-6hlhvb4r/06-observe_game.jpg', 'world_gameplay')]:
            if not (root / path).is_file():
                self.skipTest('local device replay unavailable')
            with self.subTest(path=path), Image.open(root / path) as image, patch('uga.mcp_server.read_frame', return_value=image):
                data, _ = _observation(object(), include_ocr=False)
                self.assertEqual(data['hud']['ui_mode'], mode)
                self.assertFalse(data['map']['open'])
                if mode == 'device_aim':
                    self.assertIsNone(data['spatial']['quest_marker'])
                    self.assertNotIn('ground', data)
                else:
                    self.assertIn('任务箭头偏左', data['spatial']['quest_marker_hint'])
                    self.assertIn('near_ground', data['ground'])
                    self.assertIn('ground_occlusion_ratio', data['ground'])

    def test_tracker_first_read_noise_gap_and_real_change(self):
        from unittest.mock import patch
        from uga.quest_hud_ocr import QuestTrackerWatcher, parse_quest_lines

        controller = MCPController()
        controller.target = object()
        controller.session = {"tracker_watcher": QuestTrackerWatcher()}
        snapshots = [parse_quest_lines(["利用 r 荧光的束流」激活台座", "76m"]),
                     parse_quest_lines(["利用「荧光的束流」激活台座", "75m"]),
                     {"ocr_error": True, "visible": False}, parse_quest_lines([]),
                     parse_quest_lines(["击败出现的敌人"])]
        with patch("uga.mcp_server.read_frame", return_value=Image.new('RGB', (320, 200))), \
             patch("uga.mcp_server.inspect_hud", return_value={"ui_mode": "world_gameplay"}), \
             patch("uga.mcp_server.is_map_open", return_value={"open": False}), \
             patch("uga.mcp_server.inspect_spatial", return_value={}), \
             patch("uga.mcp_server.read_quest_tracker", side_effect=snapshots):
            rows = [controller.observe_game()[0] for _ in snapshots]
        self.assertEqual([r["tracking_state"] for r in rows],
                         ["visible", "visible", "ocr_error", "unreadable", "changed"])
        self.assertEqual(rows[1]["tracking_change"]["distance_delta_m"], -1)
        self.assertIn("不代表任务已取消", rows[3]["tracking_notice"])
        self.assertTrue(rows[-1]["tracking_change"]["objective_changed"])

    def test_tracking_changes_only_inform_the_parent(self):
        from uga.mcp_server import _MCP_MOVEMENT_SUFFIX
        self.assertIn("上层指挥器决定任务", _MCP_MOVEMENT_SUFFIX)
        self.assertIn("追踪文字的有无或变化只作观察信息", _MCP_MOVEMENT_SUFFIX)
        self.assertNotIn("说明原因", _MCP_MOVEMENT_SUFFIX)
        self.assertNotIn("追踪文字不可见", _MCP_MOVEMENT_SUFFIX)

    def test_action_allowlist_excludes_arbitrary_input(self):
        with self.assertRaises(ValueError):
            validate_uga_action({"kind": "press_key", "key": "w"})
        with self.assertRaises(ValueError):
            validate_uga_action({"kind": "combat_round", "keys": ["w"]})

    def test_look_allows_useful_relative_camera_steps_without_gameplay_keys(self):
        self.assertEqual(validate_uga_action({"kind": "look", "dx": -400, "dy": 320}),
                         {"kind": "look", "dx": -400, "dy": 320})
        for arguments in (
            {"kind": "look"},
            {"kind": "look", "dx": 401},
            {"kind": "look", "dx": -401},
            {"kind": "look", "dx": True},
            {"kind": "look", "dx": 0, "dy": 400.5},
            {"kind": "look", "dx": 0, "dy": 401},
            {"kind": "look", "dx": 0, "dy": 0, "keys": ["w"]},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_uga_action(arguments)

    def test_walk_is_a_single_bounded_guarded_step(self):
        action = validate_uga_action({"kind": "walk", "direction": "w"})
        self.assertEqual(action, {"kind": "walk", "mode": "tap", "keys": ["w"],
                                  "duration_ms": 60, "sprint": False})
        for arguments in (
            {"kind": "walk", "direction": "e"},
            {"kind": "walk", "direction": "w", "step": "long"},
            {"kind": "walk", "direction": ["w"]},
            {"kind": "walk", "direction": "w", "keys": ["w"]},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_uga_action(arguments)

    def test_teleport_requires_named_target(self):
        with self.assertRaises(ValueError):
            validate_uga_action({"kind": "teleport_waypoint"})
        action = validate_uga_action({"kind": "teleport_waypoint", "target": "ruins_upper_bridge"})
        self.assertEqual(action["kind"], "teleport_waypoint")

    def test_unknown_tool_returns_mcp_error(self):
        response = MCPServer().handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                       "params": {"name": "not_a_tool", "arguments": {}}})
        self.assertTrue(response["result"]["isError"])


class MCPQuestCompletionTests(unittest.TestCase):
    title = '不可使一切江河干涸'
    words = title + ' 任务完成'
    entry = 'river-upper-79m-start'
    terminal = 'river-quest-completion'

    def setUp(self):
        from uga.follow_guide import load_follow_guide
        from uga.mcp_server import ROOT

        stack = ExitStack()
        self.addCleanup(stack.close)
        self.run_dir = Path(stack.enter_context(TemporaryDirectory(dir=ROOT)))
        self.guide = load_follow_guide(ROOT / 'guides/follow/inexhaustible-rivers.json')
        self.controller = MCPController()
        self.controller.target = '123:0xABC'
        self.delegate = Mock()
        self.controller.session = dict(follow_guide=self.guide, run_dir=self.run_dir,
                                       driver=Mock(held=set(), journal=[]), delegate=self.delegate,
                                       started={'task': '其他任务'})
        self.first = Image.new('RGB', (640, 360))
        self.first.paste((70, 210, 110), (35, 85, 195, 115))
        self.second = self.first.copy()
        self.second.putpixel((0, 0), (255, 255, 255))
        self.dark = Image.new('RGB', self.first.size)
        self.capture = stack.enter_context(patch('uga.mcp_server.read_frame', side_effect=[self.first, self.second]))
        self.ocr = stack.enter_context(patch('uga.map_vision.windows_native_ocr', return_value=[{'text': self.words}]))
        self.hud = stack.enter_context(patch('uga.mcp_server.inspect_hud', return_value={'ui_mode': 'world_gameplay'}))
        stack.enter_context(patch('uga.mcp_server.inspect_spatial', return_value={}))
        stack.enter_context(patch('uga.mcp_server.is_map_open', return_value={'open': False}))
        self.tracker = stack.enter_context(patch('uga.mcp_server.read_quest_tracker',
                                                 return_value={'visible': True, 'objective': self.words}))
        self.reference = stack.enter_context(patch('uga.follow_witness.completion', return_value={'ok': True}))
        self.focus = stack.enter_context(patch.object(self.controller, '_focus_target'))

    def test_bound_observation_saves_distinct_live_pngs_and_returns_last_frame(self):
        import hashlib
        import json

        with patch('uga.mcp_server.time.time', side_effect=[10., 11.]):
            result = MCPServer(self.controller).handle({'id': 1, 'method': 'tools/call',
                'params': {'name': 'observe_game', 'arguments': {}}})['result']
        data = result['structuredContent']
        self.assertEqual(json.loads(result['content'][0]['text']), data)
        self.assertEqual(result['content'][1]['type'], 'image')
        self.assertTrue(data['success_verified'])
        proof = data['quest_completion']
        self.assertEqual((proof['block_id'], proof['title'], proof['source']), (self.terminal, self.title, 'live'))
        self.assertEqual((proof['status'], proof['streak'], proof['done_allowed']), ('PASS', 2, True))
        self.assertEqual(self.capture.call_args_list, [call(self.controller.target, native=True)] * 2)
        self.assertEqual(self.ocr.call_count, 2)
        self.reference.assert_not_called()
        self.assertIsNone(proof['reference_evidence'])
        self.assertEqual(data['captured_at'], 11.)
        self.hud.assert_called_once_with(self.second, fast_mode=True)
        self.tracker.assert_called_once_with(self.second, timeout_s=1.5)
        self.assertEqual(len(set(proof['evidence_paths'])), 2)
        for index, image in enumerate((self.first, self.second)):
            path = Path(proof['evidence_paths'][index])
            self.assertEqual(path.parent, self.run_dir)
            with Image.open(path) as saved:
                self.assertEqual(saved.format, 'PNG')
                self.assertEqual(saved.tobytes(), image.tobytes())
                self.assertEqual(hashlib.sha256(saved.tobytes()).hexdigest(), proof['evidence_frame_sha256'][index])
        self.controller.consume_capture(data['capture_id'])
        with self.assertRaises(ValueError):
            self.controller.consume_capture(data['capture_id'])

    def test_only_terminal_named_gate_and_ocr_enabled_green_frame_start_verification(self):
        session = self.controller.session
        blocks = self.guide.metadata['blocks']
        checks = blocks[self.terminal]['acceptance']
        blocks[self.entry]['acceptance'] = checks
        self.capture.side_effect = [self.dark] + [self.first] * 5
        for bound, acceptance, include_ocr in (
                (session, checks, True), (session, checks, False), (None, checks, True),
                ({'run_dir': self.run_dir}, checks, True), (session, [], True),
                (session, [{'type': 'quest-completion', 'title': '  '}], True)):
            self.controller.session = bound
            blocks[self.terminal]['acceptance'] = acceptance
            data, _ = self.controller.observe_game(include_ocr=include_ocr)
            self.assertFalse(data['success_verified'])
        self.ocr.assert_not_called()
        self.reference.assert_not_called()
        self.assertEqual(self.capture.call_count, 6)

    def test_no_reference_tracker_duplicate_or_partial_match_can_verify(self):
        for frames, words, reason in (
                ([self.first], ['其他任务 任务完成'], 'title_or_completion_text_mismatch'),
                ([self.first], [self.title], 'title_or_completion_text_mismatch'),
                ([self.first], [RuntimeError('offline')], 'title_or_completion_text_mismatch'),
                ([self.first, self.second], [self.words, '任务完成'], 'title_or_completion_text_mismatch'),
                ([self.first, self.first.copy()], [self.words] * 2, 'duplicate_frame'),
                ([self.first, self.dark], [self.words] * 2, 'green_completion_color_missing')):
            with self.subTest(reason=reason, words=words):
                self.capture.side_effect = frames
                self.ocr.side_effect = words
                data, returned = self.controller.observe_game()
                self.assertIs(returned, frames[-1])
                self.assertEqual(data['quest_completion']['reason'], reason)
                self.assertFalse(data['success_verified'])
                self.assertFalse(data['quest_completion']['done_allowed'])
        self.reference.assert_not_called()

    def test_failed_second_capture_does_not_join_frames_across_requests(self):
        self.capture.side_effect = [self.first, RuntimeError('offline'), self.second, self.dark]
        first, frame = self.controller.observe_game()
        self.assertIs(frame, self.first)
        self.assertFalse(first['success_verified'])
        self.assertIn('RuntimeError', first['quest_completion']['reason'])
        again, returned = self.controller.observe_game()
        self.assertIs(returned, self.dark)
        self.assertFalse(again['success_verified'])
        self.assertEqual(self.capture.call_count, 4)

    def test_failure_to_save_evidence_and_request_cancellation_fail_closed(self):
        with patch.object(Image.Image, 'save', side_effect=PermissionError):
            data, _ = self.controller.observe_game()
        self.assertFalse(data['success_verified'])
        self.assertIn('evidence_save_failed', data['quest_completion']['reason'])
        with patch('uga.mcp_server.cancelled', side_effect=lambda: self.ocr.call_count >= 2):
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                self.controller.observe_game()
        self.assertIsNone(self.controller._capture)
        self.assertEqual(self.capture.call_count, 2)

    def test_receipt_requires_both_saved_files_at_verification_time(self):
        with patch.object(Path, 'is_file', side_effect=[True, False]):
            data, _ = self.controller.observe_game()
        self.assertFalse(data['success_verified'])
        self.assertFalse(data['quest_completion']['done_allowed'])
        self.assertEqual(data['quest_completion']['reason'], 'missing_evidence_files')

    def test_delegate_preview_rejection_and_no_input_do_not_claim_executed_success(self):
        for execute, sent, ok, expected in ((False, 0, True, False), (True, 0, True, False),
                                            (True, 1, False, False), (True, 1, True, True)):
            with self.subTest(execute=execute, sent=sent, ok=ok):
                self.capture.side_effect = [self.first, self.second]
                self.delegate.return_value.as_dict.return_value = dict(ok=ok, actions_sent=sent,
                                                                       inputs_released=True, success_verified=True)
                result, frame = self.controller.delegate_lumine2('walk', follow_block=self.entry, execute=execute)
                self.assertIs(frame, self.second)
                self.assertTrue(result['observation']['success_verified'])
                self.assertIs(result['success_verified'], expected)
        self.capture.side_effect = [self.dark]
        result, _ = self.controller.delegate_lumine2('walk', follow_block=self.entry)
        self.assertFalse(result['success_verified'])
        self.assertFalse(result['observation']['success_verified'])

    def test_direct_action_reports_fresh_proof_without_enabling_terminal_inputs(self):
        self.controller.safety = Mock()
        self.capture.side_effect = [self.dark, self.first, self.second, self.dark]
        before, _ = self.controller.observe_game()
        action = {'kind': 'key_tap', 'key': 'f'}
        with self.assertRaisesRegex(RuntimeError, 'no executable actions'):
            self.controller.execute_uga_action(action, follow_block=self.terminal, capture_id=before['capture_id'])
        self.focus.assert_not_called()
        actuator = Mock(held=[])
        actuator.execute.return_value = {'ok': True}
        with (patch.object(self.controller, '_action_lease', return_value=nullcontext),
              patch('uga.mcp_server._preflight'), patch('uga.mcp_server.WindowsDesktop'),
              patch('uga.mcp_server._DirectAction', return_value=actuator)):
            for expected in (True, False):
                receipt, _ = self.controller.execute_uga_action(action, follow_block=self.entry,
                                                                 capture_id=before['capture_id'])
                before = receipt['observation']
                self.assertIs(receipt['success_verified'], expected)
                self.assertIs(before['success_verified'], expected)
                self.assertTrue(receipt['inputs_released'])
        self.assertEqual(actuator.close.call_count, 2)


if __name__ == "__main__":
    unittest.main()
