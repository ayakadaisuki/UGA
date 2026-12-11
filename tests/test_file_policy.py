"""Offline deterministic tests for the file-backed planner bridge."""

import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from uga.file_policy import FilePlanner
from uga.planner import PlannerError


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _png(pixel=b"\x01\x02\x03"):
    raster = zlib.compress(b"\x00" + pixel)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", raster)
        + _chunk(b"IEND", b"")
    )


_PNG = _png()
_LEFT = _png(b"\x10\x20\x30")
_RIGHT = _png(b"\x40\x50\x60")
_ACTIONS = [
    {"id": "move", "description": "向前一步"},
    {"id": "wait", "description": "原地观察"},
]


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.pauses = []

    def clock(self):
        return self.now

    def pause(self, seconds):
        self.pauses.append(seconds)
        self.now += seconds


class FilePlannerTests(unittest.TestCase):
    def _answer_from_request(self, row, *, action="move", scene="前方可通行", reason="候选动作符合目标"):
        # The callback intentionally receives one dictionary with only two fields.
        self.assertEqual(set(row), {"index", "request_path"})
        request_path = Path(row["request_path"])
        request = json.loads(request_path.read_text(encoding="utf-8"))
        response = {
            "request_id": request["request_id"],
            "action_id": action,
            "scene": scene,
            "reason": reason,
        }
        Path(request["response_path"]).write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")

    def test_saves_only_current_frame_and_two_labeled_same_frame_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "policy"
            notices = []

            def on_request(row):
                notices.append(dict(row))
                self._answer_from_request(row)

            result = FilePlanner(out, timeout_s=1, on_request=on_request)(
                "https://ignored.invalid/should-not-be-recorded", "ignored-model", "Reach the path",
                _PNG, _ACTIONS, use_json_schema=True,
                additional_views=[("同帧中心裁剪 A", _LEFT), ("同帧中心裁剪 B", _RIGHT)],
            )
            self.assertEqual(result, {"action_id": "move", "scene": "前方可通行", "reason": "候选动作符合目标"})
            self.assertEqual(notices, [{"index": 1, "request_path": str((out / "001-request.json").resolve())}])

            request_path = out / "001-request.json"
            request_text = request_path.read_text(encoding="utf-8")
            self.assertIn('\n  "response_path":', request_text)
            self.assertIn('\n  "response_format":', request_text)
            self.assertLess(max(map(len, request_text.splitlines())), 2000)
            request = json.loads(request_text)
            self.assertEqual(
                set(request),
                {"request_id", "task_and_rules", "images", "actions", "response_path", "response_format"},
            )
            self.assertTrue(request["request_id"].startswith("001-"))
            self.assertEqual(request["task_and_rules"], "Reach the path")
            self.assertEqual(request["actions"], _ACTIONS)
            self.assertNotIn("ignored.invalid", request_path.read_text(encoding="utf-8"))
            self.assertNotIn("ignored-model", request_path.read_text(encoding="utf-8"))
            self.assertEqual([image["label"] for image in request["images"]], [
                "current frame", "同帧中心裁剪 A", "同帧中心裁剪 B",
            ])
            expected = [_PNG, _LEFT, _RIGHT]
            for image, content in zip(request["images"], expected):
                image_path = Path(image["path"])
                self.assertTrue(image_path.is_absolute())
                self.assertEqual(image_path.read_bytes(), content)
            self.assertTrue(Path(request["response_path"]).is_absolute())
            self.assertEqual({path.name for path in out.iterdir()}, {
                "001-current.png", "001-additional-1.png", "001-additional-2.png",
                "001-request.json", "001-response.json",
            })

    def test_each_call_gets_new_index_and_nonce_and_never_reuses_old_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            notices = []

            def on_request(row):
                notices.append(dict(row))
                self._answer_from_request(row, action="wait", scene="", reason="")

            planner = FilePlanner(out, timeout_s=1, on_request=on_request)
            first = planner("unused", "unused", "go", _PNG, _ACTIONS)
            second = planner("unused", "unused", "go", _PNG, _ACTIONS)
            request_ids = [json.loads((out / f"{number:03d}-request.json").read_text(encoding="utf-8"))["request_id"] for number in (1, 2)]
            self.assertEqual(first, {"action_id": "wait", "scene": "", "reason": ""})
            self.assertEqual(second, first)
            self.assertNotEqual(request_ids[0], request_ids[1])
            self.assertEqual(notices, [
                {"index": 1, "request_path": str((out / "001-request.json").resolve())},
                {"index": 2, "request_path": str((out / "002-request.json").resolve())},
            ])
            self.assertEqual((out / "001-response.json").exists(), True)
            self.assertEqual((out / "002-response.json").exists(), True)

    def test_refuses_existing_request_response_or_image_without_overwriting(self):
        for existing_name in ("001-request.json", "001-response.json", "001-current.png"):
            with self.subTest(existing_name=existing_name), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                old_bytes = b"previous contents"
                (out / existing_name).write_bytes(old_bytes)
                planner = FilePlanner(out, timeout_s=1)
                with self.assertRaises(PlannerError):
                    planner("unused", "unused", "go", _PNG, _ACTIONS)
                self.assertEqual((out / existing_name).read_bytes(), old_bytes)
                self.assertEqual([path.name for path in out.iterdir()], [existing_name])

    def test_rejects_oversized_or_invalid_additional_views_before_writing(self):
        invalid_views = [
            [("a", _PNG)] * 3,
            [("", _PNG)],
            [("bad", b"not png")],
            [["not a tuple", _PNG]],
        ]
        for views in invalid_views:
            with self.subTest(views=repr(views)[:50]), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                with self.assertRaises(PlannerError):
                    FilePlanner(out)("unused", "unused", "go", _PNG, _ACTIONS, additional_views=views)
                self.assertEqual(list(out.iterdir()), [])

    def test_fake_clock_timeout_polls_guard_and_leaves_published_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = FakeClock()
            guard_calls = []
            planner = FilePlanner(
                Path(tmp), timeout_s=0.11, poll_s=0.05, clock=clock.clock, pause=clock.pause,
                cancelled=lambda: guard_calls.append("checked"),
            )
            with self.assertRaisesRegex(PlannerError, "timed out"):
                planner("unused", "unused", "go", _PNG, _ACTIONS)
            out = Path(tmp)
            self.assertEqual(clock.now, 0.11)
            self.assertEqual(clock.pauses, [0.05, 0.05, 0.009999999999999995])
            self.assertEqual(len(guard_calls), 4)
            self.assertTrue((out / "001-request.json").exists())
            self.assertTrue((out / "001-current.png").exists())
            self.assertFalse((out / "001-response.json").exists())

    def test_set_wait_guard_precedes_cancelled_and_can_be_unbound(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = []

            def on_request(row):
                self._answer_from_request(row)

            planner = FilePlanner(
                Path(tmp), timeout_s=1, clock=FakeClock().clock, pause=lambda _seconds: None,
                cancelled=lambda: events.append("cancelled"), on_request=on_request,
            )
            planner.set_wait_guard(lambda: events.append("wait_guard"))
            self.assertEqual(planner("unused", "unused", "go", _PNG, _ACTIONS)["action_id"], "move")
            self.assertEqual(events, ["wait_guard", "cancelled"])

            planner.set_wait_guard(None)
            self.assertEqual(planner("unused", "unused", "go", _PNG, _ACTIONS)["action_id"], "move")
            self.assertEqual(events, ["wait_guard", "cancelled", "cancelled"])

            def failing_guard():
                raise RuntimeError("trial guard failed")

            planner.set_wait_guard(failing_guard)
            with self.assertRaisesRegex(RuntimeError, "trial guard failed"):
                planner("unused", "unused", "go", _PNG, _ACTIONS)
            self.assertEqual(events, ["wait_guard", "cancelled", "cancelled"])

    def test_guard_exception_propagates_without_fallback_or_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = FakeClock()
            calls = []

            def guard():
                calls.append(1)
                if len(calls) == 3:
                    raise RuntimeError("cancelled by test guard")

            planner = FilePlanner(Path(tmp), timeout_s=1, poll_s=0.1, clock=clock.clock, pause=clock.pause, cancelled=guard)
            with self.assertRaisesRegex(RuntimeError, "cancelled by test guard"):
                planner("unused", "unused", "go", _PNG, _ACTIONS)
            self.assertEqual(len(calls), 3)
            self.assertEqual(clock.pauses, [0.1, 0.1])
            self.assertTrue((Path(tmp) / "001-request.json").exists())
            self.assertFalse((Path(tmp) / "001-response.json").exists())

    def test_strict_response_validation_rejects_bad_json_nonce_fields_and_limits(self):
        valid = b'{"request_id":"__ID__","action_id":"move","scene":"ok","reason":"ok"}'
        invalid_responses = [
            b'{"request_id":"__ID__","action_id":"move","action_id":"wait","scene":"","reason":""}',
            b'{"request_id":"__ID__","action_id":"move","scene":NaN,"reason":""}',
            b'{"request_id":"__ID__","action_id":"move","scene":"","reason":"","extra":"x"}',
            b'{"request_id":"wrong","action_id":"move","scene":"","reason":""}',
            b'{"request_id":"__ID__","action_id":"unknown","scene":"","reason":""}',
            b'{"request_id":"__ID__","action_id":"move","scene":null,"reason":""}',
            (b'{"request_id":"__ID__","action_id":"move","scene":"' + b"x" * 241 + b'","reason":""}'),
            (b'{"request_id":"__ID__","action_id":"move","scene":"","reason":"' + b"x" * 301 + b'"}'),
            b" " * (16 * 1024 + 1),
        ]
        for content in invalid_responses:
            with self.subTest(sample=content[:50]), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)

                def on_request(row):
                    request = json.loads(Path(row["request_path"]).read_text(encoding="utf-8"))
                    body = content.replace(b"__ID__", request["request_id"].encode("utf-8"))
                    Path(request["response_path"]).write_bytes(body)

                planner = FilePlanner(out, timeout_s=1, on_request=on_request)
                with self.assertRaises(PlannerError):
                    planner("unused", "unused", "go", _PNG, _ACTIONS)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)

            def on_request(row):
                request = json.loads(Path(row["request_path"]).read_text(encoding="utf-8"))
                body = valid.replace(b"__ID__", request["request_id"].encode("utf-8"))
                Path(request["response_path"]).write_bytes(body)

            result = FilePlanner(out, timeout_s=1, on_request=on_request)("unused", "unused", "go", _PNG, _ACTIONS)
            self.assertEqual(result, {"action_id": "move", "scene": "ok", "reason": "ok"})


if __name__ == "__main__":
    unittest.main()
