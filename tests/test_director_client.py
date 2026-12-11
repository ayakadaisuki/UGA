"""No API or desktop access: all HTTP is injected or handled by a fake opener."""
import base64
from dataclasses import dataclass
from email.message import Message
import io
import json
import threading
import time
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
import urllib.response

from uga.director_client import (MAX_JPEG_BYTES, MAX_RESPONSE_BYTES, DirectorClient,
                                 DirectorClientError, DirectorConfig)
from uga.director_protocol import DirectorProtocolError

# A tiny JPEG fixture, never a captured screen. The client only checks its
# compressed size and frame/scan headers; it does not decode image pixels.
JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////"
    "2wBDAf//////////////////////////////////////////////////////////////////////////////////////"
    "wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAX/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIQAxAAAAF/"
    "/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABBQJ//8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAwEBPwF/"
    "/8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAgEBPwF//8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQAGPwJ/"
    "/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPyF//9oADAMBAAIAAwAAABD/xAAUEQEAAAAAAAAAAAAAAAAAAAAA"
    "/9oACAEDAQE/EH//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAECAQE/EH//xAAUEAEAAAAAAAAAAAAAAAAAAAAA/9oACAEBAAE/EH//2Q=="
)
FAKE_KEY = "FAKE_DIRECTOR_TEST_TOKEN"
BASE_URL = "https://director.example"


def proposal(action="observe", **changes):
    value = {"action": action, "assessment": "道路可见", "evidence": "当前图中央有石路",
             "confidence": .75, "reason": "按当前画面判断", "task": None, "controls": [],
             "destination": None, "interaction": None, "expected": "入口位于画面中央", "max_steps": None}
    if action == "teleport":
        value["destination"] = "harbor"
    elif action == "interact":
        value["interaction"] = "talk-guide"
    elif action == "consult":
        value["task"] = "查询导航经验"
    value.update(changes)
    return value


def completion(content=None, **changes):
    result = {"choices": [{"message": {"role": "assistant", "content": json.dumps(proposal()) if content is None else content},
                            "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 80, "completion_tokens": 30, "total_tokens": 110}}
    result.update(changes)
    return json.dumps(result).encode()


class FakeResponse:
    def __init__(self, data, *, status=200, headers=None, url=None):
        self.stream = io.BytesIO(data)
        self.status = status
        self.headers = headers or {}
        self.url = url
        self.closed = False
        self.read_sizes = []

    def read(self, size):
        if size < 0:
            raise AssertionError("unbounded read")
        self.read_sizes.append(size)
        return self.stream.read(size)

    def geturl(self):
        return self.url

    def close(self):
        self.closed = True
        self.stream.close()


class ClientTests(unittest.TestCase):
    def make_client(self, response=None, *, config=None):
        calls = []
        if response is None:
            response = completion()

        def transport(request, timeout):
            calls.append((request, timeout))
            if isinstance(response, FakeResponse) and response.url is None:
                response.url = request.full_url
            return response

        client = DirectorClient(config or DirectorConfig(BASE_URL, FAKE_KEY, "vision-model"), transport=transport)
        return client, calls

    def test_one_post_contains_exact_current_image_context_and_fixed_headers(self):
        client, calls = self.make_client()
        result = client.decide(JPEG, "找到石路入口", history=[{"action": "observe", "result": "blocked"}],
                               rules="禁止攻击", knowledge="KB.get(nav-stop): 观察入口中心线",
                               destinations={"harbor": "registered"}, interactions=["talk-guide"])
        self.assertEqual(result.action, "observe")
        self.assertEqual(len(calls), 1)
        request, timeout = calls[0]
        self.assertEqual(request.full_url, BASE_URL + "/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer " + FAKE_KEY)
        self.assertEqual(request.get_header("User-agent"), "UGA-Director/0.1")
        self.assertEqual(request.get_header("Accept"), "application/json")
        self.assertGreater(timeout, 0)
        self.assertLessEqual(timeout, 30)
        body = json.loads(request.data)
        self.assertEqual(body["n"], 1)
        self.assertFalse(body["stream"])
        self.assertEqual(body["max_tokens"], 1024)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("tools", body)
        content = body["messages"][1]["content"]
        context = json.loads(content[0]["text"])
        self.assertEqual(context["task"], "找到石路入口")
        self.assertEqual(context["history"][0]["result"], "blocked")
        self.assertEqual(context["rules"], "禁止攻击")
        self.assertIn("KB.get(nav-stop)", context["knowledge"])
        self.assertEqual(context["registered_destinations"], ["harbor"])
        self.assertEqual(context["registered_interactions"], ["talk-guide"])
        self.assertIn("CURRENT", content[-2]["text"])
        prefix, encoded = content[-1]["image_url"]["url"].split(",", 1)
        self.assertEqual(prefix, "data:image/jpeg;base64")
        self.assertEqual(base64.b64decode(encoded, validate=True), JPEG)
        self.assertNotIn(FAKE_KEY, request.data.decode())
        self.assertIn("consult", body["messages"][0]["content"])
        self.assertIn("NEVER proof of success", body["messages"][0]["content"])

    def test_history_reference_images_are_labeled_before_current(self):
        reference = JPEG[:2] + b"\xff\xe1\x00\x04ab" + JPEG[2:]
        client, calls = self.make_client()
        client.chat(JPEG, "compare movement", reference_jpegs=[reference, JPEG])
        content = json.loads(calls[0][0].data)["messages"][1]["content"]
        images = [item for item in content if item["type"] == "image_url"]
        labels = [item["text"] for item in content[1:] if item["type"] == "text"]
        self.assertEqual(len(images), 3)
        self.assertIn("HISTORICAL reference #1", labels[0])
        self.assertIn("NOT the current", labels[0])
        self.assertIn("HISTORICAL reference #2", labels[1])
        self.assertIn("CURRENT", labels[2])
        self.assertEqual(base64.b64decode(images[0]["image_url"]["url"].split(",")[1]), reference)
        self.assertEqual(base64.b64decode(images[-1]["image_url"]["url"].split(",")[1]), JPEG)

    def test_config_accepts_mapping_object_and_dataclass_without_secret_repr(self):
        @dataclass
        class ExternalConfig:
            base_url: str = BASE_URL
            api_key: str = FAKE_KEY
            model: str = "vision-model"
            timeout_s: float = 4
            max_tokens: int = 400
        configs = [{"base_url": BASE_URL, "api_key": FAKE_KEY, "model": "vision-model"},
                   SimpleNamespace(base_url=BASE_URL, api_key=FAKE_KEY, model="vision-model"), ExternalConfig()]
        for config in configs:
            client, calls = self.make_client(config=config)
            client.decide(JPEG, "observe")
            self.assertEqual(len(calls), 1)
            self.assertNotIn(FAKE_KEY, repr(client.config))

    def test_base_url_appends_v1_exactly_once_and_supports_api_prefix(self):
        variants = [(BASE_URL, BASE_URL + "/v1"), (BASE_URL + "/", BASE_URL + "/v1"),
                    (BASE_URL + "/v1", BASE_URL + "/v1"), (BASE_URL + "/v1///", BASE_URL + "/v1"),
                    (BASE_URL + "/api", BASE_URL + "/api/v1"), (BASE_URL + "/api/v1/", BASE_URL + "/api/v1")]
        for original, expected in variants:
            with self.subTest(original=original):
                client, calls = self.make_client(config=DirectorConfig(original, "", "vision"))
                client.decide(JPEG, "observe")
                self.assertEqual(calls[0][0].full_url, expected + "/chat/completions")
                self.assertIsNone(calls[0][0].get_header("Authorization"))

    def test_invalid_config_and_credential_in_url_rejected_without_http(self):
        invalid_urls = ["ftp://director.example", "https://user:secret@director.example", "https://director.example?key=secret",
                        "https://director.example#secret", "https://director.example\n", "https://director.example\\evil",
                        "https://director.example:0", "https://director.example:65536", "https://director.example/v1/v1",
                        "https://director.example/v1/models", "https://director.example/../v1", "https://director.example/%2e%2e"]
        for url in invalid_urls:
            with self.subTest(url=url), self.assertRaises(DirectorClientError) as caught:
                DirectorClient({"base_url": url, "model": "vision"}, transport=lambda *_: self.fail("HTTP attempted"))
            self.assertNotIn("secret", str(caught.exception))
        for overrides in ({"timeout_s": True}, {"timeout_s": float("nan")}, {"timeout_s": float("inf")},
                          {"timeout_s": 0}, {"max_tokens": True}, {"max_tokens": 8193},
                          {"api_key": "bad\r\nHeader"}, {"model": ""}):
            with self.subTest(overrides=overrides), self.assertRaises(DirectorClientError):
                DirectorConfig(**{"base_url": BASE_URL, "api_key": "", "model": "vision", **overrides})

    def test_list_models_is_one_authenticated_get_with_stable_ids(self):
        client, calls = self.make_client(json.dumps({"data": [{"id": "vision"}, {"id": "text"}, {"id": "vision"}]}).encode())
        self.assertEqual(client.list_models(), ["vision", "text"])
        self.assertEqual(len(calls), 1)
        request = calls[0][0]
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(request.full_url, BASE_URL + "/v1/models")
        self.assertIsNone(request.data)
        self.assertEqual(request.get_header("User-agent"), "UGA-Director/0.1")
        self.assertEqual(request.get_header("Accept"), "application/json")
        self.assertEqual(client.last_metadata["operation"], "list_models")

    def test_list_models_rejects_malformed_or_secret_echoed_names(self):
        for payload in ({}, {"data": {}}, {"data": [None]}, {"data": [{"id": True}]},
                        {"data": [{"id": ""}]}, {"data": [{"id": FAKE_KEY}]}, {"error": "private", "data": []}):
            client, calls = self.make_client(json.dumps(payload).encode())
            with self.subTest(payload=type(payload).__name__), self.assertRaises(DirectorClientError):
                client.list_models()
            self.assertEqual(len(calls), 1)

    def test_model_output_goes_through_protocol_without_repair_or_second_call(self):
        invalid = [json.dumps(proposal(confidence=True)), json.dumps(proposal(action="shell")),
                   json.dumps(proposal(action="checkpoint", done=True)), "prose " + json.dumps(proposal()),
                   json.dumps(proposal(action="direct", controls=[{"op": "click", "x": 1, "y": 1}])),
                   json.dumps(proposal(action="teleport", destination="not-registered"))]
        for content in invalid:
            client, calls = self.make_client(completion(content))
            with self.subTest(content=content[:24]), self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe", destinations=["harbor"])
            self.assertEqual(caught.exception.kind, "invalid_decision")
            self.assertEqual(len(calls), 1)
            self.assertNotIn("content", client.last_metadata)
        client, _ = self.make_client(completion("```json\n" + json.dumps(proposal("consult")) + "\n```"))
        self.assertEqual(client.decide(JPEG, "observe").action, "consult")

    def test_invalid_decision_records_fixed_protocol_code_and_field_without_retry(self):
        cases = [
            (json.dumps(proposal(confidence=True)), "numeric_type", "confidence"),
            (json.dumps(proposal(confidence=1.1)), "numeric_bounds", "confidence"),
            (json.dumps(proposal(expected=[])), "text_type_or_length", "expected"),
            (json.dumps(proposal(action="navigate", task="short goal", max_steps=41)), "numeric_bounds", "max_steps"),
            (json.dumps(proposal(task="unexpected goal")), "action_combination", "task"),
            (json.dumps(proposal(controls=None)), "array_type", "controls"),
            (json.dumps(proposal(action="direct", controls=[])), "control_count", "controls"),
            (json.dumps(proposal(action="direct", controls=[{"op": "look", "dx": 1.5, "dy": 0, "seconds": .1}])),
             "numeric_type", "controls.look.dx"),
            (json.dumps(proposal(action="direct", controls=[{"op": "walk", "keys": ["f"], "seconds": .1}])),
             "key_vocabulary_or_duplicates", "controls.walk.keys"),
            (json.dumps(proposal(action="direct", controls=[{"op": "jump_forward", "seconds": .1, "jump_seconds": .2}])),
             "control_combination", "controls.jump_forward"),
            (json.dumps(proposal(action="teleport", destination="unknown")), "unregistered_id", "destination"),
            (json.dumps(proposal(action="interact", interaction="not an ID")), "invalid_registered_id", "interaction"),
            (json.dumps(proposal(extra="ignored?")), "required_fields", "decision"),
            ("prose " + json.dumps(proposal()), "json_syntax", "decision"),
            ("```json", "json_fence", "decision"),
        ]
        for content, code, field_name in cases:
            client, calls = self.make_client(completion(content))
            with self.subTest(code=code, field=field_name), self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe")
            self.assertEqual(caught.exception.kind, "invalid_decision")
            self.assertEqual(client.last_metadata["error"], "invalid_decision")
            self.assertEqual(client.last_metadata["protocol_error"], {"code": code, "field": field_name})
            self.assertEqual(len(calls), 1)
            self.assertNotIn("content", client.last_metadata)

    def test_protocol_metadata_never_contains_malicious_body_fields_or_header_key(self):
        private_body = "RESPONSE_ONLY_PRIVATE_VALUE"
        encoded_image = base64.b64encode(JPEG).decode()
        samples = [json.dumps(proposal(action=private_body)),
                   json.dumps(proposal(**{private_body: encoded_image})),
                   json.dumps(proposal(reason=private_body, confidence=True))]
        for content in samples:
            client, calls = self.make_client(completion(content))
            with self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe")
            self.assertEqual(caught.exception.kind, "invalid_decision")
            self.assertEqual(set(client.last_metadata["protocol_error"]), {"code", "field"})
            visible = json.dumps(client.last_metadata) + str(caught.exception)
            for private in (private_body, encoded_image, FAKE_KEY):
                self.assertNotIn(private, visible)
            self.assertEqual(len(calls), 1)
        client, calls = self.make_client(completion(json.dumps(proposal(reason=FAKE_KEY, confidence=True))))
        with self.assertRaises(DirectorClientError) as caught:
            client.decide(JPEG, "observe")
        self.assertEqual(caught.exception.kind, "unsafe_response")
        self.assertNotIn("protocol_error", client.last_metadata)
        self.assertNotIn(FAKE_KEY, json.dumps(client.last_metadata))
        self.assertEqual(len(calls), 1)

    def test_unrecognized_protocol_error_uses_constant_fallback_without_stringification(self):
        class NoString:
            def __str__(self):
                raise AssertionError("unknown exception data must not be stringified")
            def __repr__(self):
                raise AssertionError("unknown exception data must not be represented")
        reasons = [("invalid decision action " + FAKE_KEY,),
                   ("invalid confidence: numeric type\n" + base64.b64encode(JPEG).decode(),),
                   (FAKE_KEY,), (NoString(),), (), ("invalid decision action", FAKE_KEY)]
        for args in reasons:
            client, calls = self.make_client()
            with patch("uga.director_client.parse_decision", side_effect=DirectorProtocolError(*args)):
                with self.assertRaises(DirectorClientError) as caught:
                    client.decide(JPEG, "observe")
            self.assertEqual(caught.exception.kind, "invalid_decision")
            self.assertEqual(client.last_metadata["protocol_error"], {"code": "unclassified", "field": "decision"})
            self.assertNotIn(FAKE_KEY, json.dumps(client.last_metadata))
            self.assertEqual(len(calls), 1)

    def test_protocol_error_metadata_is_cleared_for_next_success_and_model_listing(self):
        responses = iter([completion(json.dumps(proposal(confidence=True))), completion(),
                          completion(json.dumps(proposal(controls=None))), b'{"data":[]}'])
        calls = []
        def transport(request, timeout):
            calls.append(request.get_method())
            return next(responses)
        client = DirectorClient(DirectorConfig(BASE_URL, FAKE_KEY, "vision"), transport=transport)
        with self.assertRaises(DirectorClientError):
            client.decide(JPEG, "observe")
        self.assertIn("protocol_error", client.last_metadata)
        self.assertEqual(client.decide(JPEG, "observe").action, "observe")
        self.assertNotIn("protocol_error", client.last_metadata)
        with self.assertRaises(DirectorClientError):
            client.decide(JPEG, "observe")
        self.assertIn("protocol_error", client.last_metadata)
        self.assertEqual(client.list_models(), [])
        self.assertNotIn("protocol_error", client.last_metadata)
        self.assertEqual(calls, ["POST", "POST", "POST", "GET"])

    def test_registered_ids_are_forwarded_and_checked_for_teleport_and_interact(self):
        for action, registry in (("teleport", {"destinations": ["harbor"]}),
                                 ("interact", {"interactions": ["talk-guide"]})):
            client, _ = self.make_client(completion(json.dumps(proposal(action))))
            self.assertEqual(client.decide(JPEG, "observe", **registry).action, action)

    def test_single_choice_only_and_truncated_tool_or_refusal_messages_rejected(self):
        normal = json.loads(completion())
        variants = [completion(choices=[]), completion(choices=normal["choices"] * 2),
                    completion(choices=[{"message": {"content": json.dumps(proposal())}, "finish_reason": "length"}]),
                    completion(choices=[{"message": {"content": json.dumps(proposal())}, "finish_reason": []}]),
                    completion(truncated=True), completion(error={"message": FAKE_KEY})]
        for addition in ({"tool_calls": [{"name": "attack"}]}, {"function_call": {"name": "shell"}},
                         {"refusal": "private"}, {"content": []}, {"role": "tool"}):
            variants.append(completion(choices=[{"message": {**normal["choices"][0]["message"], **addition}, "finish_reason": "stop"}]))
        for payload in variants:
            client, calls = self.make_client(payload)
            with self.subTest(size=len(payload)), self.assertRaises(DirectorClientError):
                client.decide(JPEG, "observe")
            self.assertEqual(len(calls), 1)
            self.assertNotIn(FAKE_KEY, repr(client.last_metadata))

    def test_usage_and_latency_metadata_are_safe_whitelists_and_reset_each_call(self):
        client, _ = self.make_client(completion(usage={"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16,
                                                     "authorization": FAKE_KEY, "image": base64.b64encode(JPEG).decode()}))
        client.decide(JPEG, "observe")
        metadata = client.last_metadata
        self.assertEqual(metadata["usage"], {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16})
        self.assertEqual(metadata["status"], 200)
        self.assertEqual(metadata["finish_reason"], "stop")
        self.assertEqual(metadata["request_count"], 1)
        self.assertGreaterEqual(metadata["latency_ms"], 0)
        self.assertNotIn(FAKE_KEY, repr(metadata))
        self.assertNotIn(base64.b64encode(JPEG).decode(), repr(metadata))
        with self.assertRaises(DirectorClientError):
            client.decide(b"invalid", "observe")
        self.assertNotIn("usage", client.last_metadata)
        self.assertEqual(client.last_metadata["request_count"], 0)

    def test_usage_requires_nonnegative_integer_tokens_not_booleans(self):
        for usage in (None, [], {"prompt_tokens": True}, {"completion_tokens": -1}, {"total_tokens": 2**31},
                      {"completion_tokens": 1.5}):
            client, _ = self.make_client(completion(usage=usage))
            with self.subTest(usage=usage), self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe")
            self.assertEqual(caught.exception.kind, "invalid_usage")

    def test_errors_and_tracebacks_do_not_expose_request_response_or_credentials(self):
        for error_type in (RuntimeError, OSError, TimeoutError):
            calls = []
            def transport(request, timeout):
                calls.append(request)
                raise error_type("private-url?key=" + FAKE_KEY + " body=" + base64.b64encode(JPEG).decode())
            client = DirectorClient(DirectorConfig(BASE_URL, FAKE_KEY, "vision"), transport=transport)
            try:
                client.decide(JPEG, "observe")
                self.fail("expected transport error")
            except DirectorClientError as error:
                visible = str(error) + repr(error) + traceback.format_exc() + repr(client.last_metadata)
                self.assertNotIn(FAKE_KEY, visible)
                self.assertNotIn("private-url", visible)
                self.assertNotIn(base64.b64encode(JPEG).decode(), visible)
                self.assertIsNone(error.__cause__)
            self.assertEqual(len(calls), 1)

    def test_http_errors_report_only_status_and_never_read_error_body(self):
        class Unreadable(io.BytesIO):
            def read(self, *args):
                raise AssertionError("error body must not be read")
        for status in (301, 302, 307, 308, 401, 403, 429, 500):
            calls = []
            body = Unreadable(FAKE_KEY.encode())
            def transport(request, timeout):
                calls.append(request)
                raise urllib.error.HTTPError(request.full_url, status, FAKE_KEY, {"Secret": FAKE_KEY}, body)
            client = DirectorClient(DirectorConfig(BASE_URL, FAKE_KEY, "vision"), transport=transport)
            with self.subTest(status=status), self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe")
            self.assertEqual(caught.exception.status, status)
            self.assertEqual(caught.exception.kind, "http_error")
            self.assertNotIn(FAKE_KEY, str(caught.exception))
            self.assertTrue(body.closed)
            self.assertEqual(len(calls), 1)

    def test_default_urllib_opener_blocks_cross_origin_redirect_before_sending_credentials(self):
        requests = []
        class FakeHTTPS(urllib.request.BaseHandler):
            handler_order = 100
            def https_open(self, request):
                requests.append(request)
                headers = Message()
                headers["Location"] = "https://other.example/stolen"
                response = urllib.response.addinfourl(io.BytesIO(FAKE_KEY.encode()), headers, request.full_url, 302)
                response.msg = "Found"
                return response
        client = DirectorClient(DirectorConfig(BASE_URL, FAKE_KEY, "vision"))
        client._opener.add_handler(FakeHTTPS())
        with patch("socket.create_connection", side_effect=AssertionError("real network forbidden")):
            with self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe")
        self.assertEqual(caught.exception.status, 302)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].full_url, BASE_URL + "/v1/chat/completions")
        self.assertEqual(requests[0].get_header("Authorization"), "Bearer " + FAKE_KEY)

    def test_changed_final_response_url_and_non_200_status_are_rejected_without_body(self):
        for response in (FakeResponse(completion(), url="https://other.example/stolen"),
                         FakeResponse(completion(), status=302), FakeResponse(completion(), status=500)):
            client, _ = self.make_client(response)
            with self.assertRaises(DirectorClientError):
                client.decide(JPEG, "observe")
            self.assertEqual(response.read_sizes, [])
            self.assertTrue(response.closed)

    def test_response_read_is_bounded_including_declared_length_and_compression(self):
        response = FakeResponse(completion())
        client, _ = self.make_client(response)
        client.decide(JPEG, "observe")
        self.assertTrue(response.closed)
        self.assertTrue(response.read_sizes)
        self.assertTrue(all(0 < size <= 16_384 for size in response.read_sizes))
        variants = [FakeResponse(b"", headers={"Content-Length": str(MAX_RESPONSE_BYTES + 1)}),
                    FakeResponse(b"", headers={"Content-Length": "invalid"}),
                    FakeResponse(b"{}", headers={"Content-Length": "100"}),
                    FakeResponse(completion(), headers={"Content-Encoding": "gzip"}),
                    FakeResponse(b"a" * (MAX_RESPONSE_BYTES + 1))]
        for response in variants:
            client, calls = self.make_client(response)
            with self.subTest(headers=response.headers), self.assertRaises(DirectorClientError):
                client.decide(JPEG, "observe")
            self.assertEqual(len(calls), 1)
            self.assertTrue(response.closed)
            self.assertTrue(all(size <= 16_384 for size in response.read_sizes))
        client, _ = self.make_client(b"x" * (MAX_RESPONSE_BYTES + 1))
        with self.assertRaises(DirectorClientError) as caught:
            client.decide(JPEG, "observe")
        self.assertEqual(caught.exception.kind, "response_too_large")

    def test_response_json_is_strict_and_secret_echoed_output_is_rejected(self):
        samples = [b"\xff", b'{"choices":[],"choices":[]}', b'{"unused":1e9999}',
                   b'{"unused":NaN}', completion(json.dumps(proposal(reason=FAKE_KEY)))]
        for payload in samples:
            client, calls = self.make_client(payload)
            with self.subTest(size=len(payload)), self.assertRaises(DirectorClientError):
                client.decide(JPEG, "observe")
            self.assertEqual(len(calls), 1)
            self.assertNotIn(FAKE_KEY, repr(client.last_metadata))

    def test_invalid_or_oversized_images_never_reach_transport(self):
        marker = JPEG.find(b"\xff\xc0")
        self.assertGreaterEqual(marker, 0)
        too_wide = bytearray(JPEG)
        too_wide[marker + 7:marker + 9] = (4097).to_bytes(2, "big")
        too_many_pixels = bytearray(JPEG)
        too_many_pixels[marker + 5:marker + 9] = (4096).to_bytes(2, "big") * 2
        invalid = [b"png", b"\xff\xd8\xff\xd9", JPEG[:-2], JPEG + b"x", bytes(too_wide),
                   bytes(too_many_pixels), JPEG[:marker] + JPEG[marker + 19:], b"x" * (MAX_JPEG_BYTES + 1)]
        for image in invalid:
            client, calls = self.make_client()
            with self.subTest(size=len(image)), self.assertRaises(DirectorClientError) as caught:
                client.decide(image, "observe")
            self.assertEqual(caught.exception.kind, "invalid_image")
            self.assertEqual(calls, [])

    def test_bounded_context_history_references_and_registries_reject_before_http(self):
        changes = [{"task": ""}, {"rules": "x" * 8193}, {"knowledge": "x" * 16_385},
                   {"history": ["x"] * 17}, {"history": [float("nan")]}, {"history": [{"raw": b"bytes"}]},
                   {"reference_jpegs": [JPEG] * 3}, {"reference_jpegs": JPEG},
                   {"reference_jpegs": [b"bad"]}, {"destinations": ["invalid/id"]}]
        for change in changes:
            client, calls = self.make_client()
            kwargs = {"task": "observe", **change}
            with self.subTest(change=list(change)), self.assertRaises(DirectorClientError):
                client.decide(JPEG, **kwargs)
            self.assertEqual(calls, [])

    def test_upstream_timeout_can_only_tighten_configured_budget(self):
        config = DirectorConfig(BASE_URL, FAKE_KEY, "vision", timeout_s=4)
        for requested, expected in ((None, 4), (1, 1), (20, 4)):
            client, calls = self.make_client(config=config)
            client.decide(JPEG, "observe", timeout_s=requested)
            self.assertGreater(calls[0][1], 0)
            self.assertLessEqual(calls[0][1], expected)
        for timeout in (True, False, 0, float("nan"), float("inf")):
            client, calls = self.make_client()
            with self.subTest(timeout=timeout), self.assertRaises(DirectorClientError):
                client.decide(JPEG, "observe", timeout_s=timeout)
            self.assertEqual(calls, [])

    def test_preparation_consumes_budget_and_cannot_start_late_post(self):
        client, calls = self.make_client()
        from uga import director_client
        encode = director_client._jpeg_url
        def slow_prepare(image):
            time.sleep(.02)
            return encode(image)
        with patch("uga.director_client._jpeg_url", side_effect=slow_prepare):
            with self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe", timeout_s=.005)
        self.assertEqual(caught.exception.kind, "timeout")
        self.assertEqual(calls, [])

    def test_stalled_transport_returns_timeout_without_retry_or_late_decision(self):
        release = threading.Event()
        finished = threading.Event()
        calls = []
        def transport(request, timeout):
            calls.append((request, timeout))
            release.wait(1)
            finished.set()
            return completion()
        client = DirectorClient(DirectorConfig(BASE_URL, FAKE_KEY, "vision"), transport=transport)
        started = time.monotonic()
        try:
            with self.assertRaises(DirectorClientError) as caught:
                client.decide(JPEG, "observe", timeout_s=.02)
            self.assertEqual(caught.exception.kind, "timeout")
            self.assertLess(time.monotonic() - started, .5)
            self.assertEqual(len(calls), 1)
            self.assertEqual(client.last_metadata["error"], "timeout")
            snapshot = dict(client.last_metadata)
        finally:
            release.set()
            self.assertTrue(finished.wait(1))
        self.assertEqual(client.last_metadata, snapshot)


if __name__ == "__main__":
    unittest.main()
