"""Tests for portable UGA MCP setup and a read-only stdio cold start."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.uga_mcp_setup import build_outputs, write_outputs


ROOT = Path(__file__).resolve().parents[1]


class UgaMcpSetupTests(unittest.TestCase):
    def test_generates_mcp_servers_and_portable_dsh_copy(self):
        outputs = build_outputs(ROOT, Path(sys.executable), "test_uga")
        self.assertIn("mcpServers.json", outputs)
        config = json.loads(outputs["mcpServers.json"])
        server = config["mcpServers"]["test_uga"]
        self.assertEqual(server["command"], str(Path(sys.executable).resolve()))
        self.assertEqual(server["args"][:4], ["-B", "-X", "utf8", "-c"])
        self.assertIn(repr(str(ROOT.resolve())), server["args"][-1])
        patch = outputs["dsh-uga-mcp/cordis.patch.yml"].decode()
        self.assertIn("name: '@deepseek-ai/dsh-mcp-client'", patch)
        self.assertIn("transport: stdio", patch)
        self.assertIn("serverName: \"test_uga\"", patch)
        self.assertIn("dsh-uga-mcp/docs/DETAIL.md", outputs)

    def test_generates_qoder_stdio_launcher_for_ide_and_cli(self):
        outputs = build_outputs(ROOT, Path(sys.executable), 'uga_lumine2')
        config = json.loads(outputs['qoder-mcp.json'])
        server = config['mcpServers']['uga_lumine2']
        self.assertEqual(server['type'], 'stdio')
        self.assertEqual(server['command'], str(Path(sys.executable).resolve()))
        self.assertEqual(server['args'][:5], ['-I', '-B', '-u', '-X', 'utf8'])
        self.assertEqual(Path(server['args'][5]), ROOT / 'scripts' / 'qoder_uga_mcp.py')
        self.assertEqual(server['timeout'], 300000)
        self.assertEqual(server['protocolVersion'], '2025-11-25')
        self.assertEqual(server['cwd'], str(ROOT))
        self.assertFalse({'trust', 'alwaysAllow'} & server.keys())

    def test_refuses_to_overwrite_any_existing_destination(self):
        outputs = build_outputs(ROOT, Path(sys.executable), "test_uga")
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp)
            existing = destination / "mcpServers.json"
            existing.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_outputs(destination, outputs)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")

    def test_stdio_cold_start_lists_tools_and_returns_reference_image(self):
        self.check_stdio('mcpServers.json', '2024-11-05')

    def test_qoder_cold_start_outside_workspace(self):
        self.check_stdio('qoder-mcp.json', '2025-11-25')

    def check_stdio(self, config_name, version):
        config = json.loads(build_outputs(ROOT, Path(sys.executable), "test_uga")[config_name])
        server = config["mcpServers"]["test_uga"]
        command = [server["command"], *server["args"]]
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                'protocolVersion': version, 'capabilities': {},
                'clientInfo': {'name': 'uga-smoke-test', 'version': 'test'}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "inspect_follow_guide",
                "arguments": {
                    "follow_guide": "inexhaustible-rivers",
                    "follow_block": "river-upper-79m-start",
                    "reference_index": 0,
                },
            }},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "lumine2_status", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "uga_live", "arguments": {"op": "status"}}},
        ]
        payload = "".join(json.dumps(message, ensure_ascii=False) + "\n" for message in messages)
        with tempfile.TemporaryDirectory() as unrelated_cwd:
            result = subprocess.run(command, cwd=unrelated_cwd, input=payload, text=True,
                                    encoding='utf-8', capture_output=True, timeout=45, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        responses = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        self.assertEqual([item["id"] for item in responses], [1, 2, 3, 4, 5])
        live = responses[4]['result']['structuredContent']
        self.assertEqual(live['movement_revision'], 'upstream-live-v10')
        self.assertEqual(live['model_sources'], ['director','lumine2'])
        self.assertFalse(live['active'])
        status = responses[3]['result']['structuredContent']
        self.assertEqual(status['movement_revision'], 'native-direct-v8')
        self.assertFalse(status['active'])
        self.assertEqual(status['held_inputs'], [])
        self.assertEqual(responses[0]['result']['protocolVersion'], version)
        names = {tool["name"] for tool in responses[1]["result"]["tools"]}
        self.assertIn("inspect_follow_guide", names)
        delegate = next(t for t in responses[1]['result']['tools'] if t['name'] == 'delegate_lumine2')
        props = delegate['inputSchema']['properties']
        self.assertEqual(props['max_camera_delta']['minimum'], 0)
        self.assertEqual(props['max_walk_slices']['maximum'], 6)
        self.assertFalse(props['exact_walk']['default'])
        self.assertFalse(props['trim_walk']['default'])
        call = responses[2]["result"]
        self.assertFalse(call.get("isError"), call)
        self.assertEqual(call["content"][1]["type"], "image")
        self.assertTrue(call["content"][1]["data"])
        self.assertEqual(call["structuredContent"]["selected_reference"]["index"], 0)
        self.assertEqual(json.loads(call['content'][0]['text']), call['structuredContent'])
        if config_name == 'qoder-mcp.json':
            local_image = call['structuredContent']['local_image']
            self.assertEqual(local_image['kind'], 'reference')
            self.assertTrue(Path(local_image['path']).is_file())
        else:
            self.assertNotIn('local_image', call['structuredContent'])


if __name__ == "__main__":
    unittest.main()
