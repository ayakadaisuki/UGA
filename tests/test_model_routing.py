"""Transport-only failover tests; no API, DPAPI, desktop, or game access."""
import json
import socket
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from uga.model_adapter import (
    ModelAdapterError, ModelUnavailableError, OpenAICompatibleAdapter, ToolCall, parse_endpoint,
)
from uga.model_routing import (
    ModelRouteError, PrimaryFallbackAdapter, bounded_request_timeout,
)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.frame = Image.new("RGB", (320, 180), (12, 34, 56))
        self.reply = {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "safe1", "type": "function", "function": {
                "name": "uga_observe", "arguments": "{}"}}]}}]}

    def adapter(self, url, model, transport, *, timeout=18):
        return OpenAICompatibleAdapter(url, model, protocol="tools", timeout_s=timeout,
                                       transport=transport)

    def test_fallback_only_on_transport_unavailable_and_preserves_same_frame(self):
        requests = []
        def primary_transport(method, endpoint, path, body, api_key, timeout, maximum):
            requests.append(("primary", timeout, json.loads(body)))
            raise ModelUnavailableError("simulated_connection_refused")
        def fallback_transport(method, endpoint, path, body, api_key, timeout, maximum):
            requests.append(("fallback", timeout, json.loads(body)))
            return json.dumps(self.reply).encode()
        primary = self.adapter("https://primary.example/v1", "gpt-primary", primary_transport)
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek", fallback_transport)
        router = PrimaryFallbackAdapter(primary, fallback, primary_timeout_s=3)
        history = [{"call": {"name": "uga_observe", "arguments": {}}, "result": {"ok": True}}]
        call = router.choose("observe", self.frame, history=history, timeout_s=7)
        self.assertEqual(call, ToolCall("uga_observe", {}, "safe1", "fallback:tool_call"))
        self.assertEqual([item[0] for item in requests], ["primary", "fallback"])
        self.assertLessEqual(requests[0][1], 3)
        self.assertGreaterEqual(requests[0][1], 2.8)
        self.assertLessEqual(requests[1][1], 7)
        self.assertEqual(requests[0][2]["messages"][-1]["content"][1]["image_url"],
                         requests[1][2]["messages"][-1]["content"][1]["image_url"])
        self.assertEqual(router.last_route, "fallback")
        self.assertEqual((router.fallback_attempts, router.fallback_calls), (1, 1))

    def test_visual_context_is_passed_to_primary_and_fallback(self):
        primary = Mock()
        primary.protocol = fallback_protocol = "tools"
        primary.wire_format = fallback_wire_format = "openai-tools"
        primary.model = "primary"
        primary.endpoint = "https://primary.example/v1"
        primary.timeout_s = 18
        primary.accepts_visual_context = True
        primary.choose.side_effect = ModelUnavailableError("offline")

        fallback = Mock()
        fallback.protocol = fallback_protocol
        fallback.wire_format = fallback_wire_format
        fallback.model = "fallback"
        fallback.endpoint = "http://fallback.example/v1"
        fallback.timeout_s = 18
        fallback.accepts_visual_context = True
        fallback.choose.return_value = ToolCall("uga_observe", {}, "safe1")

        router = PrimaryFallbackAdapter(primary, fallback)
        previous_frame = Image.new("RGB", (320, 180), (65, 43, 21))
        screen_state = {"health": 0.75}
        self.assertTrue(router.accepts_visual_context)
        result = router.choose("observe", self.frame, previous_frame=previous_frame,
                               screen_state=screen_state)

        self.assertEqual(result.source, "fallback:tool_call")
        for adapter in (primary, fallback):
            self.assertIs(adapter.choose.call_args.kwargs["previous_frame"], previous_frame)
            self.assertIs(adapter.choose.call_args.kwargs["screen_state"], screen_state)

    def test_malformed_or_policy_error_does_not_fail_over(self):
        primary = self.adapter("https://primary.example/v1", "gpt-primary",
                               lambda *_: b'{"choices":[]}')
        fallback_call = Mock()
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek", fallback_call)
        router = PrimaryFallbackAdapter(primary, fallback)
        with self.assertRaises(ModelAdapterError):
            router.choose("observe", self.frame)
        fallback_call.assert_not_called()
        self.assertEqual(router.fallback_attempts, 0)

    def test_permanent_http_error_does_not_fail_over(self):
        primary = self.adapter("https://primary.example/v1", "gpt-primary",
                               lambda *_: (_ for _ in ()).throw(ModelAdapterError("HTTP 409")))
        fallback_call = Mock()
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek", fallback_call)
        router = PrimaryFallbackAdapter(primary, fallback)
        with self.assertRaises(ModelAdapterError):
            router.choose("observe", self.frame)
        fallback_call.assert_not_called()

    def test_two_unavailable_routes_stop_without_replay(self):
        primary = self.adapter("https://primary.example/v1", "gpt-primary",
                               lambda *_: (_ for _ in ()).throw(ModelUnavailableError("offline")))
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek",
                                lambda *_: (_ for _ in ()).throw(ModelUnavailableError("offline")))
        router = PrimaryFallbackAdapter(primary, fallback)
        with self.assertRaises(ModelRouteError):
            router.choose("observe", self.frame)
        self.assertEqual(router.fallback_attempts, 1)
        self.assertEqual(router.fallback_calls, 0)

    def test_http_status_unavailability_is_classified_precisely(self):
        import uga.model_adapter as module
        class Response:
            def __init__(self, status):
                self.status = status
                self.headers = Mock()
            def close(self):
                pass
        class Connection:
            def __init__(self, status):
                self.sock = Mock()
                self.status = status
            def connect(self):
                pass
            def request(self, *_args, **_kwargs):
                pass
            def getresponse(self):
                return Response(self.status)
            def close(self):
                pass
        for status in (429, 500, 503):
            with self.subTest(status=status), patch.object(module.http.client, "HTTPSConnection",
                                                            side_effect=lambda *a, _s=status, **k: Connection(_s)):
                with self.assertRaises(ModelUnavailableError):
                    module._http_exchange("GET", parse_endpoint("https://primary.example/v1"), "/v1/models", None, None, 1, 1024)
        for status in (400, 401, 403, 409):
            with self.subTest(status=status), patch.object(module.http.client, "HTTPSConnection",
                                                            side_effect=lambda *a, _s=status, **k: Connection(_s)):
                with self.assertRaises(ModelAdapterError) as context:
                    module._http_exchange("GET", parse_endpoint("https://primary.example/v1"), "/v1/models", None, None, 1, 1024)
                self.assertNotIsInstance(context.exception, ModelUnavailableError)

    def test_dns_resolution_failure_uses_fallback(self):
        import uga.model_adapter as module

        class Connection:
            sock = None

            def connect(self):
                raise socket.gaierror("name resolution failed")

            def close(self):
                pass

        primary = self.adapter("https://primary.example/v1", "gpt-primary", None)
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek",
                                lambda *_: json.dumps(self.reply).encode())
        router = PrimaryFallbackAdapter(primary, fallback)
        with patch.object(module.http.client, "HTTPSConnection", return_value=Connection()):
            call = router.choose("observe", self.frame)
        self.assertEqual(call.name, "uga_observe")
        self.assertEqual(router.last_route, "fallback")
        self.assertEqual(router.fallback_attempts, 1)
        self.assertEqual(router.fallback_calls, 1)

    def test_timeout_is_not_eligible_for_fallback(self):
        primary = self.adapter("https://primary.example/v1", "gpt-primary",
                               lambda *_: (_ for _ in ()).throw(ModelAdapterError("timed out")))
        fallback_call = Mock()
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek", fallback_call)
        router = PrimaryFallbackAdapter(primary, fallback)
        with self.assertRaises(ModelAdapterError):
            router.choose("observe", self.frame)
        fallback_call.assert_not_called()

    def test_nonfinite_decision_budget_is_rejected_without_primary_call(self):
        primary_call = Mock()
        fallback_call = Mock()
        primary = self.adapter("https://primary.example/v1", "gpt-primary", primary_call)
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek", fallback_call)
        router = PrimaryFallbackAdapter(primary, fallback)
        for bad in (float("nan"), float("inf"), float("-inf"), "1"):
            with self.subTest(value=bad), self.assertRaises(ModelRouteError):
                router.choose("observe", self.frame, timeout_s=bad)
        primary_call.assert_not_called()
        fallback_call.assert_not_called()

    def test_shared_deadline_includes_screenshot_preparation_and_skips_fallback(self):
        import uga.model_adapter as module
        original = module._image_data
        def slow_encode(frame, **kwargs):
            time.sleep(0.12)
            return original(frame, **kwargs)
        primary_transport = Mock()
        fallback_transport = Mock()
        primary = self.adapter("https://primary.example/v1", "gpt-primary", primary_transport)
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek", fallback_transport)
        router = PrimaryFallbackAdapter(primary, fallback)
        with patch.object(module, "_image_data", side_effect=slow_encode):
            with self.assertRaises(ModelAdapterError):
                router.choose("observe", self.frame, timeout_s=0.1)
        primary_transport.assert_not_called()
        fallback_transport.assert_not_called()
        self.assertEqual(router.fallback_attempts, 0)

    def test_primary_route_telemetry_resets_after_prior_fallback(self):
        import uga.model_adapter as module
        replies = [ModelUnavailableError("connection refused"), b'{"choices":[]}']
        def primary_transport(*_args):
            result = replies.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        primary = self.adapter("https://primary.example/v1", "gpt-primary", primary_transport)
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek",
                                lambda *_: json.dumps(self.reply).encode())
        router = PrimaryFallbackAdapter(primary, fallback)
        self.assertEqual(router.choose("observe", self.frame).name, "uga_observe")
        self.assertEqual(router.last_route, "fallback")
        with self.assertRaises(ModelAdapterError):
            router.choose("observe", self.frame)
        self.assertEqual(router.last_route, "primary")

    def test_request_timeout_is_clamped_to_route_and_remaining_budget(self):
        self.assertEqual(bounded_request_timeout(15, 4), 4)
        self.assertEqual(bounded_request_timeout(12, 40), 12)
        self.assertEqual(bounded_request_timeout(100, 200), 60)
        for cap, remaining in ((0, 2), (10, 0), (float("nan"), 2)):
            with self.subTest(cap=cap, remaining=remaining), self.assertRaises(ValueError):
                bounded_request_timeout(cap, remaining)
        with self.assertRaises(TimeoutError):
            bounded_request_timeout(15, 0.05)


    def test_route_requires_identical_wire_and_reports_model_identity(self):
        primary = OpenAICompatibleAdapter("https://primary.example/v1", "gpt-primary",
                                          protocol="tools",
                                          transport=lambda *_: json.dumps(self.reply).encode())
        wrong_wire = OpenAICompatibleAdapter("http://127.0.0.1:18101/v1", "Lumine2",
                                             protocol="lumine2",
                                             transport=lambda *_: json.dumps(self.reply).encode())
        with self.assertRaises(ValueError):
            PrimaryFallbackAdapter(primary, wrong_wire)
        router = PrimaryFallbackAdapter(
            primary, self.adapter("http://127.0.0.1:3425/v1", "group/deepseek",
                                  lambda *_: json.dumps(self.reply).encode()))
        receipt = router.route_receipt()
        self.assertEqual(receipt["wire_format"], "openai-tools")
        self.assertEqual((receipt["primary_model"], receipt["fallback_model"]),
                         ("gpt-primary", "group/deepseek"))
        self.assertEqual(receipt["last_route"], "primary")

    def test_extended_vision_kwargs_forward_to_primary_and_fallback(self):
        seen = []

        def failing_primary(*_args):
            raise ModelUnavailableError("primary down")

        def capturing_fallback(_method, _endpoint, _path, body, *_rest):
            seen.append(json.loads(body.decode("utf-8")))
            return json.dumps(self.reply).encode()

        primary = self.adapter("https://primary.example/v1", "gpt-primary", failing_primary)
        fallback = self.adapter("http://127.0.0.1:3425/v1", "group/deepseek", capturing_fallback)
        router = PrimaryFallbackAdapter(primary, fallback)
        self.assertTrue(router.accepts_visual_context)
        self.assertTrue(router.accepts_extended_vision)

        zoom_img = Image.new("RGB", (512, 320), (80, 90, 100))
        origin_img = Image.new("RGB", (640, 360), (20, 30, 40))
        prev_img = Image.new("RGB", (640, 360), (30, 40, 50))
        call = router.choose(
            "inspect distant doorway",
            self.frame,
            previous_frame=prev_img,
            screen_state={"hud": {"ui_mode": "world_gameplay"}},
            zoom_views=[("ZOOM 3.0x @ [0.40,0.30] doorway", zoom_img)],
            origin_frame=origin_img,
            planning_step=True,
        )
        self.assertEqual(call.name, "uga_observe")
        self.assertEqual(len(seen), 1)
        payload = seen[0]
        self.assertEqual(payload["max_tokens"], 896)
        image_urls = [
            part["image_url"]["url"]
            for part in payload["messages"][-1]["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        self.assertEqual(len(image_urls), 4)
        self.assertTrue(any(url.startswith("data:image/png;base64,") for url in image_urls))


if __name__ == "__main__":
    unittest.main()
