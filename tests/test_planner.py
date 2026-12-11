"""Planner tests: mock HTTP only; no model or external connections."""

import base64
import json
import os
import struct
import threading
import time
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from uga.planner import PlannerError, plan_local


def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def _image(width=1, height=1, *, raster=b"\x00\x01\x02\x03", extra=b"", interlace=0, split=False):
    compressed = zlib.compress(raster)
    image_data = [_chunk(b"IDAT", compressed)]
    if split:
        image_data = [_chunk(b"IDAT", compressed[:2]), _chunk(b"IDAT", compressed[2:])]
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, interlace))
        + extra + b"".join(image_data) + _chunk(b"IEND", b"")
    )


_PNG = _image()
_ACTIONS = [{"id": "move_forward", "description": "往前走一步"}, {"id": "wait", "description": "等待"}]


def _completion(content='{"action_id":"move_forward","scene":"前方有路","reason":"符合目标"}', **kwargs):
    message = {"role": "assistant", "content": content, **kwargs}
    return json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()


class InputAndProposalTests(unittest.TestCase):
    def test_rejects_unsafe_and_ambiguous_urls_before_http(self):
        urls = [
            "https://127.0.0.1:1234/v1", "http://10.0.0.1/v1", "http://127.0.0.1.example.org/v1",
            "http://127.1/v1", "http://2130706433/v1", "http://0.0.0.0/v1", "http://[::1]/v1",
            "http://localhost@127.0.0.1/v1", "http://127.0.0.1@attacker.example/v1", "http://localhost./v1",
            "http://localhost:0/v1", "http://localhost:65536/v1", "http://localhost:1/v1?x=2",
            "http://localhost/v1#fragment", "http://localhost/v1//", "http://localhost/%76%31", "http://localhost\\v1",
            "http://localhost/v1\n", " http://localhost/v1", "http://localhost/v1/chat/completions",
        ]
        with patch("uga.planner._post") as stub:
            for url in urls:
                with self.subTest(url=url), self.assertRaises(PlannerError):
                    plan_local(url, "vision", "测试", _PNG, _ACTIONS)
            stub.assert_not_called()

    def test_rejects_invalid_candidates_png_and_text_before_http(self):
        defaults = {"base_url": "http://localhost:1234/v1", "model": "vision", "goal": "go", "screenshot_png": _PNG, "actions": _ACTIONS}
        variants = [
            {"actions": []}, {"actions": [_ACTIONS[0]] * 33}, {"actions": [_ACTIONS[0]] * 2},
            {"actions": [{**_ACTIONS[0], "key": "w"}]}, {"actions": [{**_ACTIONS[0], "id": "rm /"}]},
            {"actions": [{**_ACTIONS[0], "description": "a" * 513}]},
            {"screenshot_png": b"not a PNG"}, {"screenshot_png": _PNG[:-1]}, {"screenshot_png": _PNG + b"extra"},
            {"screenshot_png": _PNG[:-1] + bytes([_PNG[-1] ^ 1])}, {"screenshot_png": _image(65536, 1)},
            {"screenshot_png": _image(4096, 4096)}, {"screenshot_png": _PNG + bytes(12 * 1024 * 1024)},
            {"timeout_s": False}, {"timeout_s": float("inf")}, {"timeout_s": float("nan")}, {"timeout_s": 61},
            {"model": ""}, {"goal": "u\x00a"}, {"goal": "\udfff"}, {"goal": "a" * 2049},
        ]
        with patch("uga.planner._post") as stub:
            for overrides in variants:
                with self.subTest(fields=list(overrides)), self.assertRaises(PlannerError):
                    plan_local(**{**defaults, **overrides})
            stub.assert_not_called()

    def test_rejects_invalid_additional_views_before_http(self):
        invalid = [
            (), "views", [("left", _PNG)] * 3, [["left", _PNG]],
            [("left",)], [("left", _PNG, "extra")],
            [("", _PNG)], [("a" * 121, _PNG)], [("bad\x00label", _PNG)],
            [("left", b"not a PNG")], [("left", _PNG[:-1])],
        ]
        with patch("uga.planner._post") as stub:
            for views in invalid:
                with self.subTest(views=repr(views)[:80]), self.assertRaises(PlannerError):
                    plan_local("http://localhost:1234/v1", "vision", "go", _PNG, _ACTIONS,
                               additional_views=views)
            stub.assert_not_called()

    def test_optional_views_leave_default_request_unchanged(self):
        with patch("uga.planner._post", return_value=_completion()) as stub:
            for views in (None, []):
                plan_local("http://localhost:1234/v1", "vision", "go", _PNG, _ACTIONS,
                           additional_views=views)
                request = json.loads(stub.call_args.args[1])
                self.assertEqual(len(request["messages"][1]["content"]), 2)

    def test_checks_inflated_png_size_without_forwarding_bombs_or_animations(self):
        invalid = [
            _image(raster=b"\x00" * (1024 * 1024)), _image(raster=b"\x00\x01"),
            _image(extra=_chunk(b"acTL", struct.pack(">II", 1, 0))),
            _image(extra=_chunk(b"zTXt", b"comment\x00\x00" + zlib.compress(b"comment"))),
        ]
        with patch("uga.planner._post") as stub:
            for image in invalid:
                with self.assertRaises(PlannerError):
                    plan_local("http://localhost:1234/v1", "vision", "go", image, _ACTIONS)
            stub.assert_not_called()

    def test_valid_large_raster_and_split_interlaced_png(self):
        with patch("uga.planner._post", return_value=_completion()) as stub:
            for image in (_image(513, 1024, raster=bytes((513 * 3 + 1) * 1024)), _image(interlace=1, split=True)):
                self.assertEqual(plan_local("http://localhost/v1", "vision", "go", image, _ACTIONS)["action_id"], "move_forward")
            self.assertEqual(stub.call_count, 2)

    def test_optional_text_normalizes_to_empty_strings(self):
        with patch("uga.planner._post", return_value=_completion('{"action_id":"wait"}')):
            self.assertEqual(plan_local("http://127.0.0.1:1234", "vision", "go", _PNG, _ACTIONS), {
                "action_id": "wait", "scene": "", "reason": "",
            })

    def test_rejects_non_candidate_ambiguous_or_malformed_proposals(self):
        invalid = [
            _completion('{"action_id":"other"}'), _completion('{"action_id":" move_forward"}'),
            _completion('{"action_id":"wait","key":"e"}'), _completion('{"action_id":"wait","action_id":"move_forward"}'),
            _completion('{"action_id":"wait","scene":null}'), _completion('{"action_id":"wait","scene":NaN}'),
            _completion('{"action_id":"wait","reason":"\\u001b"}'), _completion('{"action_id":"wait","scene":"' + ('雪' * 241) + '"}'),
            _completion('{"action_id":"wait","reason":"' + ('理由' * 151) + '"}'), _completion(' ' * 4097),
            _completion('```json\n{"action_id":"wait"}\n```'), _completion('{"action_id":"wait"} extra'),
            _completion([{"type": "text", "text": '{"action_id":"wait"}'}]),
            _completion(tool_calls=[{"type": "function", "function": {"name": "execute"}}]),
            _completion(role="tool"), b'{"choices":[]}', b'{"choices":[],"choices":[]}', b'\xff',
            b'{"choices":[{"message":{"content":"{\\"action_id\\":\\"wait\\"}"},"finish_reason":"length"}]}',
        ]
        for index, data in enumerate(invalid):
            with self.subTest(index=index), patch("uga.planner._post", return_value=data), self.assertRaises(PlannerError):
                plan_local("http://localhost:11434/v1", "vision", "go", _PNG, _ACTIONS)


class LoopbackTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        body = _completion()
        self.reply = lambda handler: self._reply(handler, body)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                payload = self.rfile.read(int(self.headers["Content-Length"]))
                owner.requests.append((self.path, self.headers, json.loads(payload)))
                owner.reply(self)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 1)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]

    @staticmethod
    def _reply(handler, body):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _plan(self, *, timeout_s=2):
        return plan_local(f"http://localhost:{self.port}/v1/", "vision:test", "到前面的路", _PNG, _ACTIONS, timeout_s=timeout_s)

    def test_posts_one_png_without_proxy_resolution_auth_or_tools(self):
        proxy_vars = {name: "http://127.0.0.1:1" for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY")}
        proxy_vars.update(no_proxy="", NO_PROXY="")
        # The listening socket already exists; this direct connection must not resolve localhost.
        with patch.dict(os.environ, proxy_vars), patch("socket.getaddrinfo", side_effect=AssertionError("DNS not allowed")):
            result = self._plan()
        self.assertEqual(result, {"action_id": "move_forward", "scene": "前方有路", "reason": "符合目标"})
        self.assertEqual(len(self.requests), 1)
        path, headers, request = self.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertIsNone(headers.get("Authorization"))
        self.assertEqual(request["model"], "vision:test")
        self.assertFalse(request["stream"])
        self.assertNotIn("tools", request)
        user_content = request["messages"][1]["content"]
        self.assertEqual(len(user_content), 2)
        self.assertEqual(json.loads(user_content[0]["text"]), {"goal": "到前面的路", "candidates": _ACTIONS})
        prefix, encoded = user_content[1]["image_url"]["url"].split(",", 1)
        self.assertEqual(prefix, "data:image/png;base64")
        self.assertEqual(base64.b64decode(encoded, validate=True), _PNG)

    def test_posts_labeled_additional_views_in_order(self):
        second = _image(raster=b"\x00\x04\x05\x06")
        plan_local(f"http://localhost:{self.port}/v1/", "vision:test", "go", _PNG, _ACTIONS,
                   additional_views=[("同帧左半幅", _PNG), ("同帧右半幅", second)])
        self.assertEqual(len(self.requests), 1)
        content = self.requests[0][2]["messages"][1]["content"]
        self.assertEqual([item["type"] for item in content],
                         ["text", "image_url", "text", "image_url", "text", "image_url"])
        self.assertEqual([content[2]["text"], content[4]["text"]], ["同帧左半幅", "同帧右半幅"])
        for item, expected in zip((content[1], content[3], content[5]), (_PNG, _PNG, second)):
            prefix, encoded = item["image_url"]["url"].split(",", 1)
            self.assertEqual(prefix, "data:image/png;base64")
            self.assertEqual(base64.b64decode(encoded, validate=True), expected)

    def test_schema_constrains_evidence_text_to_the_parser_limits(self):
        plan_local(f"http://localhost:{self.port}/v1/", "vision:test", "Follow the trail", _PNG, _ACTIONS,
                   use_json_schema=True)
        schema = self.requests[0][2]['response_format']['json_schema']['schema']
        props = schema['properties']
        self.assertEqual(props['scene']['maxLength'], 240)
        self.assertEqual(props['reason']['maxLength'], 300)
        self.assertEqual(props['action_id']['enum'], sorted(a['id'] for a in _ACTIONS))

    def test_rejects_redirect_without_following(self):
        def redirect(handler):
            handler.send_response(307)
            handler.send_header("Location", f"http://127.0.0.1:{self.port}/trap")
            handler.send_header("Content-Length", "0")
            handler.end_headers()

        self.reply = redirect
        with self.assertRaisesRegex(PlannerError, "HTTP 307"):
            self._plan()
        self.assertEqual([record[0] for record in self.requests], ["/v1/chat/completions"])

    def test_rejects_declared_large_response_without_waiting_for_body(self):
        def oversized(handler):
            handler.send_response(200)
            handler.send_header("Content-Length", "65537")
            handler.end_headers()

        self.reply = oversized
        with self.assertRaisesRegex(PlannerError, "exceeds 64 KiB"):
            self._plan()

    def test_rejects_oversized_chunked_response(self):
        def oversized(handler):
            handler.send_response(200)
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            try:
                handler.wfile.write(b"10001\r\n" + b"x" * 65537 + b"\r\n0\r\n\r\n")
            except OSError:
                pass

        self.reply = oversized
        with self.assertRaisesRegex(PlannerError, "exceeds 64 KiB"):
            self._plan()

    def test_accepts_regular_chunked_response(self):
        def chunked(handler):
            handler.send_response(200)
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            raw = _completion()
            for part in (raw[:20], raw[20:]):
                handler.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
            handler.wfile.write(b"0\r\n\r\n")

        self.reply = chunked
        self.assertEqual(self._plan()["action_id"], "move_forward")

    def test_rejects_ambiguous_framing(self):
        def duplicate_length(handler):
            handler.send_response(200)
            handler.send_header("Content-Length", "0")
            handler.send_header("Content-Length", "100")
            handler.end_headers()

        self.reply = duplicate_length
        with self.assertRaisesRegex(PlannerError, "Content-Length"):
            self._plan()

    def test_timeout_is_total_even_if_body_is_dripped(self):
        def slow_body(handler):
            handler.send_response(200)
            handler.send_header("Content-Length", "200")
            handler.send_header("Connection", "close")
            handler.end_headers()
            try:
                for _ in range(100):
                    handler.wfile.write(b"x")
                    time.sleep(0.025)
            except OSError:
                pass

        self.reply = slow_body
        started = time.monotonic()
        with self.assertRaisesRegex(PlannerError, "timed out"):
            self._plan(timeout_s=0.15)
        self.assertLess(time.monotonic() - started, 1.5)


if __name__ == "__main__":
    unittest.main()
