import io
import json
import queue
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout

from uga.mcp_transport import cancelled, serve_stdio


class _QueueInput:
    """A line iterator that lets a test feed input after a handler starts."""

    def __init__(self):
        self.lines = queue.Queue()

    def __iter__(self):
        return self

    def __next__(self):
        line = self.lines.get(timeout=3)
        while isinstance(line, threading.Event):
            line.set()
            line = self.lines.get(timeout=3)
        if line is None:
            raise StopIteration
        return line

    def send(self, message):
        self.lines.put(json.dumps(message) + "\n")

    def close(self):
        self.lines.put(None)

    def wait_until_read(self):
        marker = threading.Event()
        self.lines.put(marker)
        return marker.wait(1)


class MCPTransportTests(unittest.TestCase):
    def test_stringio_json_lines_and_notifications(self):
        source = io.StringIO(
            '{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            '{"jsonrpc":"2.0","id":"2","method":"ping"}\n')
        output = io.StringIO()
        handled = []

        def handle(message):
            handled.append(message)
            if message.get("id") is None:
                return None
            return {"jsonrpc": "2.0", "id": message["id"], "result": {}}

        serve_stdio(handle, source, output)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["id"] for row in rows], [1, "2"])
        self.assertEqual(len(handled), 3)
        self.assertFalse(cancelled())

    def test_cancel_while_handler_blocks_prevents_side_effect(self):
        source, output = _QueueInput(), io.StringIO()
        started = threading.Event()
        saw_cancel = threading.Event()
        finish_long_request = threading.Event()
        second_started = threading.Event()
        operations = []
        errors = []

        def handle(message):
            if message.get("id") == "long":
                started.set()
                deadline = time.monotonic() + 2
                while not cancelled() and time.monotonic() < deadline:
                    time.sleep(0.002)
                if cancelled():
                    saw_cancel.set()
                finish_long_request.wait(1)
                if not cancelled():
                    operations.append("should not happen")
                return {"jsonrpc": "2.0", "id": "long", "result": "done"}
            second_started.set()
            return {"jsonrpc": "2.0", "id": message["id"], "result": "next"}

        def run():
            try:
                serve_stdio(handle, source, output)
            except Exception as exc:  # surface worker failures in the test thread
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        source.send({"jsonrpc": "2.0", "id": "long", "method": "tools/call"})
        self.assertTrue(started.wait(1))
        source.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                     "params": {"requestId": "long", "reason": "cancelled by test"}})
        self.assertTrue(saw_cancel.wait(1), "reader did not signal cancellation to handler")
        self.assertEqual(operations, [])
        source.send({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertFalse(second_started.wait(0.05), "a second handler ran concurrently")
        finish_long_request.set()
        self.assertTrue(second_started.wait(1))
        source.close()
        worker.join(2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["id"] for row in rows], ["long", 2])
        self.assertEqual(rows[0]["error"]["code"], -32800)
        self.assertEqual(rows[1]["result"], "next")

    def test_stdout_is_redirected_and_parse_and_handler_errors_return_jsonrpc(self):
        source = io.StringIO(
            '{"jsonrpc":"2.0","id":1,"method":"prints"}\n'
            'not JSON\n'
            '{"jsonrpc":"2.0","id":3,"method":"raises"}\n')
        output = io.StringIO()
        captured_stdout = io.StringIO()
        captured_stderr = io.StringIO()

        def handle(message):
            if message["method"] == "prints":
                print("handler diagnostic")
                return {"jsonrpc": "2.0", "id": 1, "result": "ok"}
            raise RuntimeError("test error")

        with redirect_stdout(captured_stdout), redirect_stderr(captured_stderr):
            serve_stdio(handle, source, output)

        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["result"], "ok")
        self.assertEqual(rows[1]["error"]["code"], -32700)
        self.assertEqual(rows[1]["error"]["message"], "JSONDecodeError")
        self.assertEqual(rows[2]["id"], 3)
        self.assertEqual(rows[2]["error"]["code"], -32603)
        self.assertEqual(rows[2]["error"]["message"], "RuntimeError")
        self.assertEqual(captured_stdout.getvalue(), "")
        self.assertEqual(captured_stderr.getvalue(), "handler diagnostic\n")

    def test_input_stream_error_returns_protocol_error_after_prior_messages(self):
        class FailingInput:
            def __iter__(self):
                yield '{"jsonrpc":"2.0","id":7,"method":"ping"}\n'
                raise OSError("offline input failure")

        output = io.StringIO()
        serve_stdio(lambda message: {"jsonrpc": "2.0", "id": message["id"],
                                     "result": "ok"}, FailingInput(), output)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(rows[0]["id"], 7)
        self.assertEqual(rows[1]["error"]["code"], -32603)
        self.assertEqual(rows[1]["error"]["message"], "OSError")

    def test_queued_cancellation_matches_id_type_and_skips_handler(self):
        source, output = _QueueInput(), io.StringIO()
        started, release = threading.Event(), threading.Event()
        handled = []

        def handle(message):
            request_id = message["id"]
            handled.append(request_id)
            if request_id == "hold":
                started.set()
                release.wait(2)
            self.assertFalse(cancelled())
            return {"jsonrpc": "2.0", "id": request_id, "result": {}}

        worker = threading.Thread(target=serve_stdio, args=(handle, source, output))
        worker.start()
        source.send({"jsonrpc": "2.0", "id": "hold", "method": "ping"})
        try:
            self.assertTrue(started.wait(1))
            # Unknown and malformed cancellation must neither crash nor poison
            # later requests. Numeric and string ids remain distinct.
            for request_id in (99, {}, True):
                source.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                             "params": {"requestId": request_id}})
            for request_id in (0, "0", 99):
                source.send({"jsonrpc": "2.0", "id": request_id, "method": "ping"})
            source.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                         "params": {"requestId": "0"}})
            self.assertTrue(source.wait_until_read())
        finally:
            release.set()
            source.close()
            worker.join(2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(handled, ["hold", 0, 99])
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["id"] for row in rows], ["hold", 0, "0", 99])
        self.assertEqual(rows[2]["error"]["code"], -32800)

    def test_invalid_messages_and_notifications_do_not_leak_responses(self):
        messages = [[], {"jsonrpc": "2.0", "id": True, "method": "ping"},
                    {"jsonrpc": "2.0", "id": 3},
                    {"jsonrpc": "2.0", "method": "raises"},
                    {"jsonrpc": "2.0", "method": "returns"}]
        output = io.StringIO()

        def handle(message):
            if message["method"] == "raises":
                raise ValueError("notification handler failure")
            return {"jsonrpc": "2.0", "id": None, "result": {}}

        serve_stdio(handle, io.StringIO("\n".join(map(json.dumps, messages))), output)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["id"] is None for row in rows))
        self.assertTrue(all(row["error"]["code"] == -32600 for row in rows))
        self.assertFalse(cancelled())

    def test_unserializable_response_preserves_id_and_serving_continues(self):
        output = io.StringIO()

        def handle(message):
            result = {"bad": object()} if message["id"] == 0 else {"ok": True}
            return {"jsonrpc": "2.0", "id": message["id"], "result": result}

        serve_stdio(handle, io.StringIO(
            '{"jsonrpc":"2.0","id":0,"method":"ping"}\n'
            '{"jsonrpc":"2.0","id":1,"method":"ping"}\n'), output)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(rows[0]["id"], 0)
        self.assertEqual(rows[0]["error"]["code"], -32603)
        self.assertTrue(rows[1]["result"]["ok"])

    def test_empty_eof_and_broken_output(self):
        output = io.StringIO()
        serve_stdio(lambda message: self.fail("unexpected message"), io.StringIO(), output)
        self.assertEqual(output.getvalue(), "")

        class BrokenOutput:
            def write(self, text):
                raise BrokenPipeError("offline closed output")

        with self.assertRaises(BrokenPipeError):
            serve_stdio(lambda message: {"jsonrpc": "2.0", "id": 8, "result": {}},
                        io.StringIO('{"jsonrpc":"2.0","id":8,"method":"ping"}\n'),
                        BrokenOutput())
        self.assertFalse(cancelled())


if __name__ == "__main__":
    unittest.main()
