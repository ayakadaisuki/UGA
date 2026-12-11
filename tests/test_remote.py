import base64
import io
import json
import os
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from uga.planner import PlannerError
from uga.remote import KEY_ENV, _https, _key, model_ids, plan_remote

_MOCK_KEY = "synthetic-fixture-credential"


class RemoteTests(TestCase):
    def test_requires_process_key_and_refuses_malformed_credentials(self):
        for key in ("", "abc", "x\r\n" * 8):
            with self.subTest(key=key), patch.dict(os.environ, {KEY_ENV: key}), self.assertRaises(PlannerError):
                _key()
        with patch.dict(os.environ, {KEY_ENV: _MOCK_KEY}):
            self.assertEqual(_key(), _MOCK_KEY)

    def test_does_not_address_endpoints_outside_its_fixed_allowlist(self):
        with patch("uga.remote.http.client.HTTPSConnection") as conn, patch.dict(os.environ, {KEY_ENV: _MOCK_KEY}):
            with self.assertRaises(PlannerError):
                _https("POST", "https://example.net/chat", body=b"{}", timeout_s=5, maximum=100)
            conn.assert_not_called()

    def test_does_not_output_reflected_credentials_as_model_ids(self):
        body = json.dumps({"data": [{"id": _MOCK_KEY}, {"id": "vision-demo"}, {"id": "bad\nname"}]}).encode()
        with patch("uga.remote._https", return_value=body), patch.dict(os.environ, {KEY_ENV: _MOCK_KEY}):
            self.assertEqual(model_ids(), ["vision-demo"])

    @skipUnless(find_spec("PIL"), "Pillow not installed")
    def test_validates_candidate_and_sanitizes_returned_text(self):
        from PIL import Image

        png = io.BytesIO()
        Image.new("RGB", (24, 24), "blue").save(png, format="PNG")
        choices = [{"id": "wait", "description": "Never send input"}]
        payload = {"choices": [{"message": {"content": json.dumps({"action_id": "wait", "scene": _MOCK_KEY})}}]}
        with patch("uga.remote._https", return_value=json.dumps(payload).encode()) as call:
            with patch.dict(os.environ, {KEY_ENV: _MOCK_KEY}):
                result = plan_remote("vision-demo", "describe", png.getvalue(), choices)
            self.assertEqual(result["scene"], "[redacted]")
            method, path = call.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            req = json.loads(call.call_args.kwargs["body"])
            uri = req["messages"][1]["content"][1]["image_url"]["url"]
            self.assertEqual(base64.b64decode(uri.split(",", 1)[1]), png.getvalue())
            self.assertNotIn(_MOCK_KEY, call.call_args.kwargs["body"].decode())
            self.assertNotIn("tools", req)

        payload["choices"][0]["message"]["content"] = '{"action_id":"attack"}'
        with patch("uga.remote._https", return_value=json.dumps(payload).encode()):
            with self.assertRaises(PlannerError):
                plan_remote("vision-demo", "describe", png.getvalue(), choices)
