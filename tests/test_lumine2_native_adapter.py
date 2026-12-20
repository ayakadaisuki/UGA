"""Offline integration tests for native SASH -> UGA movement decisions."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from PIL import Image

from uga.model_adapter import ModelAdapterError, OpenAICompatibleAdapter


CLIENT_ROOT = Path(r"F:\Universal Game Agent\third_party\Lumine2\client")


class NativeDirectOptionTests(unittest.TestCase):
    def test_only_a_boolean_can_enable_direct_native_movement(self):
        with self.assertRaisesRegex(ModelAdapterError, 'native_direct'):
            OpenAICompatibleAdapter('http://127.0.0.1/v1', 'Lumine2',
                                    protocol='lumine2_native_movement', native_direct='false')
        adapter = OpenAICompatibleAdapter('http://127.0.0.1/v1', 'Lumine2',
                                          protocol='lumine2_movement', native_direct=True)
        self.assertFalse(adapter.native_direct)
        self.assertIsNone(adapter.native_client)


@unittest.skipUnless(CLIENT_ROOT.is_dir(), "native Lumine2 client checkout is unavailable")
class NativeAdapterTests(unittest.TestCase):
    def test_direct_preserves_upstream_requests_and_six_slots_across_goals(self):
        requests = []
        actions = iter((
            '<|action_start|>37 -19 1<|action_sep|>W Shift<|action_sep|>W D<|action_sep|>'
            '<|action_sep|>Space<|action_sep|>LB<|action_sep|>A<|action_end|>',
            '<|action_start|>0 0 0<|action_sep|><|action_end|>',
        ))

        def transport(method, endpoint, path, body, api_key, timeout, maximum, headers):
            requests.append((headers, json.loads(body)))
            return json.dumps({'choices': [{'message': {'content': next(actions)}}]}).encode()

        session_task = '到达遗迹入口。'
        adapter = OpenAICompatibleAdapter('http://127.0.0.1/v1', 'Lumine2',
            protocol='lumine2_native_movement', native_direct=True, system_suffix=session_task,
            native_client_root=CLIENT_ROOT, transport=transport)
        self.assertTrue(adapter.native_client.system_prompt.endswith(session_task))
        frame = Image.new('RGB', (640, 360), 'navy')
        goals = ('到达石桥尽头的蓝色拱门。', '走到门后的石柱旁。')
        decisions = [adapter.choose(goal, frame, history=[{'result': '旧目标'}],
                                    screen_state={'ground': 'unknown'}, previous_frame=frame)
                     for goal in goals]
        self.assertEqual(len(requests), 2)
        for goal, decision, (headers, payload) in zip(goals, decisions, requests):
            request_id = headers['X-Evaluation-Request-Id']
            expected = adapter.native_client.build_request(
                frame, current_instruction=goal, request_id=request_id)
            self.assertEqual(payload, expected.payload)
            self.assertEqual(headers, expected.headers)
            self.assertEqual(decision.native_request['instruction'], goal)
            self.assertEqual(decision.native_request['request_id'], request_id)
            self.assertEqual(decision.native_proposal['request_id'], request_id)
            self.assertNotIn('base64', str(decision.native_request).lower())

        move, idle = decisions
        self.assertEqual(move.native_request['system_sha256'], idle.native_request['system_sha256'])
        self.assertEqual(move.native_proposal['mouse'], [37, -19, 1])
        self.assertEqual(move.native_proposal['slots'],
                         [['W', 'Shift'], ['W', 'D'], [], ['Space'], ['LB'], ['A']])
        self.assertEqual(move.name, 'uga_macro')
        self.assertEqual(move.arguments['steps'], [{'op': 'chunk', 'action':
            '<|action_start|>37 -19 1 ; W Shift ; W D ; ; Space ; LB ; A<|action_end|>'}])
        self.assertEqual((idle.name, idle.source), ('uga_observe', 'lumine2_native_movement_idle'))
        self.assertEqual(idle.native_proposal['kind'], 'idle')
        self.assertEqual(idle.native_proposal['slots'], [[]] * 6)
        self.assertEqual(idle.native_proposal['mouse'], [0, 0, 0])

    def test_direct_empty_session_task_keeps_fixed_prompt_and_camera_only_action(self):
        action = '<|action_start|>-80 12 0<|action_sep|><|action_end|>'
        adapter = OpenAICompatibleAdapter('http://127.0.0.1/v1', 'Lumine2',
            protocol='lumine2_native_movement', native_direct=True, native_client_root=CLIENT_ROOT,
            transport=lambda *args: json.dumps({'choices': [{'message': {'content': action}}]}).encode())
        self.assertIs(adapter.native_direct, True)
        self.assertTrue(adapter.native_client.system_prompt.endswith(
            'Follow the current screenshot and the task provided in the current user turn.'))
        goal = '找到蓝色拱门。'
        decision = adapter.choose(goal, Image.new('RGB', (640, 360)))
        self.assertEqual(decision.native_request['instruction'], goal)
        self.assertEqual(decision.name, 'uga_macro')
        self.assertEqual(decision.native_proposal['kind'], 'camera')
        self.assertEqual(decision.native_proposal['mouse'], [-80, 12, 0])
        self.assertEqual(decision.native_proposal['slots'], [[]] * 6)

    def test_direct_preserves_native_protocol_errors(self):
        adapter = OpenAICompatibleAdapter('http://127.0.0.1/v1', 'Lumine2',
            protocol='lumine2_native_movement', native_direct=True, system_suffix='到达遗迹入口。',
            native_client_root=CLIENT_ROOT,
            transport=lambda *args: b'{"choices":[{"message":{"content":"invalid"}}]}')
        with self.assertRaisesRegex(ModelAdapterError, 'invalid native SASH action'):
            adapter.choose('走到石柱旁。', Image.new('RGB', (640, 360)))

    def test_native_sash_request_and_reply_reach_uga_macro(self):
        calls = []

        def transport(method, endpoint, path, body, api_key, timeout, maximum, headers):
            calls.append((method, endpoint.api_url, path, api_key, headers, json.loads(body)))
            reply = {"choices": [{"message": {"role": "assistant", "content":
                "<|action_start|>12 -8 0<|action_sep|>W<|action_end|>"}}]}
            return json.dumps(reply).encode()

        adapter = OpenAICompatibleAdapter(
            "http://127.0.0.1:18101/v1", "Lumine2",
            protocol="lumine2_native_movement", timeout_s=5,
            transport=transport, system_suffix="跟随总体任务。")
        self.assertIs(adapter.native_direct, False)
        frame = Image.new("RGB", (640, 360), (20, 60, 90))
        decision = adapter.choose("沿前方可见道路前进。", frame)
        self.assertEqual(decision.name, "uga_macro")
        self.assertEqual(decision.source, "lumine2_native_movement_action")
        self.assertIn("12 -8 0", decision.arguments["steps"][0]["action"])
        self.assertEqual(len(calls), 1)
        method, url, path, api_key, headers, payload = calls[0]
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(url, "http://127.0.0.1:18101/v1/chat/completions")
        self.assertIsNone(api_key)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(len(headers["X-Evaluation-Request-Id"]), 32)
        instruction = payload["messages"][1]["content"][0]["text"]
        self.assertEqual(decision.native_proposal, {
            'request_id': headers['X-Evaluation-Request-Id'], 'kind': 'walk', 'mouse': [12, -8, 0],
            'slots': [['W'], [], [], [], [], []]})
        self.assertEqual(decision.native_request['request_id'], decision.native_proposal['request_id'])
        self.assertEqual(decision.native_request['instruction'], instruction)
        self.assertEqual(len(decision.native_request['system_sha256']), 64)
        self.assertEqual(decision.native_request['image_size'], [1280, 720])
        self.assertNotIn('base64', str(decision.native_request).lower())
        self.assertEqual(payload["model"], "Lumine2")
        self.assertTrue(payload["action_only"])
        self.assertEqual(payload["messages"][0]["content"], adapter.native_client.system_prompt)
        self.assertTrue(instruction.endswith("【本轮唯一局部目标】\n沿前方可见道路前进。"))
        self.assertIn("屏外任务箭头仅作线索", instruction)
        self.assertIn("动作发出不等于已移动", instruction)
        self.assertIn("达到停步条件就留空", instruction)

    def test_same_stage_in_mcp_and_native_user_turn(self):
        from tempfile import TemporaryDirectory
        from uga.agent import run_agent
        from uga.executor import Executor
        from uga.windows import WindowRef
        from uga.mcp_server import MCPServer
        from tests.test_agent import frame
        stage = 'river-blueprint-stairs'
        result, image = MCPServer()._invoke('uga_kb_search', dict(query='小门', route_hint=stage, limit=1))
        self.assertIsNone(image)
        self.assertNotIn('pack_path', str(result))
        self.assertEqual(result['hit_ids'], ['follow:inexhaustible-rivers:' + stage])
        sent = []
        def transport(*args):
            sent.append(json.loads(args[3])['messages'])
            return json.dumps({'choices':[{'message':{'content':
                '<|action_start|>0 0 0<|action_sep|><|action_end|>'}}]}).encode()
        adapter = OpenAICompatibleAdapter('http://127.0.0.1:18101/v1', 'Lumine2',
            protocol='lumine2_native_movement', transport=transport, native_client_root=CLIENT_ROOT)
        executor = Executor()
        executor.knowledge_stage = stage
        with TemporaryDirectory() as folder:
            report = run_agent(WindowRef(1, 2), Path(folder), executor=executor, adapter=adapter,
                goal='沿墙寻找小门', max_steps=1, execute=False, capture=lambda _: frame())
        self.assertEqual(report['knowledge_hit_ids'], result['hit_ids'])
        self.assertEqual(sent[0][0]['content'], adapter.native_client.system_prompt)
        self.assertIn(stage, sent[0][1]['content'][0]['text'])
        self.assertIn('第一段长梯脚下', result['context'])
        self.assertIn(result['context'], sent[0][1]['content'][0]['text'])
        self.assertEqual(report['actions_sent'], 0)

    def test_restricted_turn_keeps_only_current_contract_and_stable_system(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from uga.agent import run_agent
        from uga.executor import Executor
        from uga.windows import WindowRef
        from tests.test_agent import frame

        requests = []
        def transport(*args):
            requests.append(json.loads(args[3]))
            reply = '<|action_start|>0 0 0<|action_sep|><|action_end|>'
            return json.dumps({'choices': [{'message': {'content': reply}}]}).encode()

        adapter = OpenAICompatibleAdapter('http://127.0.0.1:18101/v1', 'Lumine2',
            protocol='lumine2_native_movement', transport=transport, native_client_root=CLIENT_ROOT)
        executor = Executor()
        executor.walk_keys = frozenset('WA')
        executor.exact_walk = True
        executor.max_camera_delta = 0
        executor.max_walk_slices = 2
        executor.knowledge_stage = 'river-blueprint-stairs'
        marker = dict(visible=True, direction_only=True, arrow_dx_dy=[-20, -10])
        goal = '长梯脚下停步\n【硬限制】每个非空按键组必须完整填写 W A，最多2组，锁定镜头，dx=dy=0。'
        with (TemporaryDirectory() as folder, patch('uga.agent.inspect_quest_marker', return_value=marker),
              patch('uga.agent._inspect_hud', return_value={'ui_mode': 'world_gameplay'}),
              patch('uga.teleport_tool.assess_path_safety', return_value={
                  'risk_level': 'safe', 'near_ground': {'front': 'clear', 'left': 'clear', 'right': 'clear'}}),
              patch('uga.knowledge_hub.model_search') as search):
            report = run_agent(WindowRef(1, 2), Path(folder), executor=executor, adapter=adapter,
                goal=goal, max_steps=2, max_movement_idle_actions=2, execute=False, capture=lambda _: frame())
        search.assert_not_called()
        self.assertEqual(report['actions_sent'], 0)
        self.assertEqual(len(requests), 2)
        proposals = [e for e in report['events'] if e['event'] == 'native_proposal']
        self.assertEqual([e['kind'] for e in proposals], ['idle', 'idle'])
        self.assertTrue(all(e['slots'] == [[]] * 6 and e['mouse'] == [0, 0, 0] for e in proposals))
        self.assertEqual(report['stop_reason'], 'movement_idle_handoff')
        native_requests = [e for e in report['events'] if e['event'] == 'native_request']
        self.assertEqual(len(native_requests), 2)
        self.assertEqual(native_requests[0]['instruction'], requests[0]['messages'][1]['content'][0]['text'])
        self.assertEqual(native_requests[0]['system_sha256'], native_requests[1]['system_sha256'])
        for request in requests:
            self.assertTrue(request['action_only'])
            system, user = request['messages']
            self.assertEqual(system['content'], adapter.native_client.system_prompt)
            text = user['content'][0]['text']
            self.assertTrue(text.endswith(goal))
            self.assertIn('只授权按 W A 移动', text)
            self.assertNotIn('任务徽标', text)
            self.assertLessEqual(len(text), 2048)
            self.assertEqual(text.count('【本轮唯一局部目标】'), 1)
            self.assertNotIn('原地转镜', text)
            self.assertNotIn(executor.knowledge_stage, text)

    def test_native_idle_reply_is_an_observation_not_a_macro(self):
        action = "<|action_start|>0 0 0<|action_sep|><|action_end|>"
        adapter = OpenAICompatibleAdapter(
            "http://127.0.0.1:18101/v1", "Lumine2", protocol="lumine2_native_movement",
            transport=lambda *args: json.dumps({"choices": [{"message": {"content": action}}]}).encode(),
            system_suffix="总目标")
        decision = adapter.choose("先看清路线。", Image.new("RGB", (1280, 720)))
        self.assertEqual((decision.name, decision.source), ("uga_observe", "lumine2_native_movement_idle"))


if __name__ == "__main__":
    unittest.main()
