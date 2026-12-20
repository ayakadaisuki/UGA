"""Small, fail-closed client for this project's newline-delimited stdio MCP server.

Run with .venv/Scripts/python.exe -B -X utf8 -m scripts.mcp_follow [--execute]
and provide one JSON object on stdin (target, block, reference, task, ops, guide,
focus_once). Legacy defaults are inexhaustible-rivers / river-upper-79m-start.
Other guides have no implicit block; guide=null or guide="" means no guide.
With no target, only local guide metadata is queried. Ops use the live_stdio.py
argument shape: an objective selects delegate_lumine2; otherwise kind selects
execute_uga_action. Without --execute ALL ops and focus requests are ignored.
Top-level focus_once defaults to false; only start_lumine2 may activate once.
All later ops require foreground, idle inputs and no competing controller, and
never refocus. Observed device_aim permits only bounded look/wait or Space exit;
HP must be verified again once world_gameplay is actually observed.
Receipts/images/stderr are retained in artifacts/qwen4-quest-runs/mcp/follow-*.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GUIDE = "inexhaustible-rivers"
DEFAULT_BLOCK = "river-upper-79m-start"
DEFAULT_TASK = "只处理本次明确目标；无法确认目标、通路或安全状态时停下，不自动推进攻略后续步骤。"
READ_ONLY_TOOLS = {"inspect_follow_guide", "list_game_windows", "select_game_target", "observe_game"}


class FollowError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise FollowError(message)


def _nonfinite(value):
    raise ValueError(f"non-finite JSON number: {value}")


def loads(text):
    return json.loads(text, parse_constant=_nonfinite)


class Evidence:
    def __init__(self, directory=None):
        if directory is None:
            parent = ROOT / "artifacts" / "qwen4-quest-runs" / "mcp"
            parent.mkdir(parents=True, exist_ok=True)
            directory = tempfile.mkdtemp(prefix="follow-", dir=parent)
        else:
            directory = Path(directory).resolve()
            directory.mkdir()  # Never overwrite an earlier run.
        self.path = Path(directory).resolve()

    def save(self, name, value):
        with (self.path / f"{name}.json").open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


class StdioMCP:
    """Fixed local command, bounded reads, and raw JSON-RPC/image evidence."""

    def __init__(self, evidence, timeout=180.0):
        self.evidence, self.timeout = evidence, timeout
        self.seq, self.tools = 0, {}
        self._late, self._lines = set(), queue.Queue()
        self._stderr = (evidence.path / "server-stderr.log").open("x", encoding="utf-8")
        env = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        try:
            self.process = subprocess.Popen(
                [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-B", "-X", "utf8",
                 "-m", "uga.mcp_server"],
                cwd=str(ROOT), env=env, shell=False, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._stderr, text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except BaseException:
            self._stderr.close()
            raise
        self._reader = threading.Thread(target=self._read_lines, daemon=True)
        self._reader.start()

    def _read_lines(self):
        try:
            for line in self.process.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)

    def rpc(self, method, params=None, *, notification=False):
        self.seq += 1
        seq = self.seq
        label = params["name"] if method == "tools/call" else method.replace("/", "-")
        stem = f"{seq:03}-{label}"
        message = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            message["id"] = seq
        self.evidence.save(f"{stem}-request", message)
        self.process.stdin.write(json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n")
        self.process.stdin.flush()
        if notification:
            return None
        deadline, count = time.monotonic() + self.timeout, 0
        while True:
            try:
                line = self._lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                self._late.add(seq)
                raise FollowError(f"MCP timeout: {method}; cleanup only, do not retry") from None
            require(line is not None, f"MCP EOF while waiting for {method}")
            count += 1
            try:
                reply = loads(line)
            except ValueError:
                self.evidence.save(f"{stem}-reply-{count}", {"invalid_json": line})
                raise FollowError("invalid MCP JSON response") from None
            self.evidence.save(f"{stem}-reply-{count}", reply)
            require(isinstance(reply, dict) and reply.get("jsonrpc") == "2.0", "invalid MCP envelope")
            if "id" not in reply and isinstance(reply.get("method"), str):
                continue
            reply_id = reply.get("id")
            if type(reply_id) is int and reply_id in self._late:
                self._late.remove(reply_id)  # A timed-out action may finish before cleanup.
                continue
            require(type(reply_id) is int and reply_id == seq, "MCP response id mismatch")
            require("error" not in reply, f"MCP JSON-RPC error: {reply.get('error')}")
            require(isinstance(reply.get("result"), dict), "MCP result must be an object")
            return reply["result"]

    def initialize(self):
        result = self.rpc("initialize", {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "uga-mcp-follow", "version": "1.0"}})
        require(result.get("protocolVersion") == "2024-11-05", "unsupported MCP protocol")
        require(result.get("serverInfo", {}).get("name") == "uga-lumine2", "unexpected MCP server")
        self.rpc("notifications/initialized", notification=True)
        listed = self.rpc("tools/list").get("tools")
        require(isinstance(listed, list), "MCP tools/list is missing tools")
        for tool in listed:
            require(isinstance(tool, dict) and isinstance(tool.get("name"), str)
                    and isinstance(tool.get("inputSchema"), dict), "invalid MCP tool description")
            require(tool["name"] not in self.tools, "duplicate MCP tool")
            self.tools[tool["name"]] = tool
        return result

    def call(self, name, **arguments):
        require(name in self.tools, f"MCP tool unavailable: {name}")
        result = self.rpc("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content")
        require(isinstance(content, list), "MCP tool content must be an array")
        for index, item in enumerate(content):
            require(isinstance(item, dict), "invalid MCP content block")
            if item.get("type") == "image":
                suffix = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}.get(item.get("mimeType"))
                require(suffix is not None, "unsupported MCP image MIME type")
                raw = base64.b64decode(item["data"], validate=True)
                with (self.evidence.path / f"{self.seq:03}-{name}-{index}.{suffix}").open("xb") as stream:
                    stream.write(raw)
        require(not result.get("isError"), "MCP tool error: " + " ".join(
            str(item.get("text", "")) for item in content if item.get("type") == "text"))
        data = result.get("structuredContent")
        require(isinstance(data, dict), "MCP structuredContent must be an object")
        return data

    def close(self):
        forced = False
        try:
            try:
                self.process.stdin.close()  # EOF also invokes MCPController.close().
            except (OSError, ValueError):
                pass
            try:
                code = self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                forced = True
                self.process.terminate()
                try:
                    code = self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    code = self.process.wait(timeout=5)
            return {"returncode": code, "forced": forced}
        finally:
            self._reader.join(timeout=1)
            self.process.stdout.close()
            self._stderr.close()


def validate_schema(value, schema, label):
    """Only the primitive constraints used by this server; no schema framework."""
    kind = schema.get("type")
    valid = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "boolean": type(value) is bool,
             "integer": type(value) is int,
             "number": type(value) in (int, float) and math.isfinite(value)}
    require(kind in valid and valid[kind], f"{label}: expected {kind}")
    if "enum" in schema:
        require(value in schema["enum"], f"{label}: unsupported value")
    if kind == "object":
        properties = schema.get("properties", {})
        require(all(key in value for key in schema.get("required", [])), f"{label}: missing required field")
        require(schema.get("additionalProperties") is not False or not set(value) - set(properties),
                f"{label}: unexpected fields")
        for key, item in value.items():
            if key in properties:
                validate_schema(item, properties[key], f"{label}.{key}")
    elif kind == "array":
        require(len(value) <= schema.get("maxItems", len(value)), f"{label}: too many items")
        require(not schema.get("uniqueItems") or all(item not in value[:i] for i, item in enumerate(value)),
                f"{label}: duplicate items")
        for item in value:
            validate_schema(item, schema["items"], label)
    elif kind == "string":
        require(schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)),
                f"{label}: invalid string length")
        require("pattern" not in schema or re.fullmatch(schema["pattern"], value), f"{label}: invalid format")
    elif kind in {"integer", "number"}:
        require(schema.get("minimum", value) <= value <= schema.get("maximum", value), f"{label}: out of range")


def normalize_request(request):
    require(isinstance(request, dict), "stdin JSON must be an object")
    require(not set(request) - {"target", "block", "reference", "task", "ops", "guide", "focus_once"},
            "unexpected request fields")
    focus_once = request.get("focus_once", False)
    require(type(focus_once) is bool, "focus_once must be a boolean")
    guide = request.get("guide", DEFAULT_GUIDE)
    require(guide is None or isinstance(guide, str), "guide must be a local id or null")
    guide = guide or None
    require(guide is None or re.fullmatch(r"[a-z0-9-]{1,80}", guide), "invalid local guide id")
    block = request.get("block", DEFAULT_BLOCK if guide == DEFAULT_GUIDE else None)
    require(block is None or isinstance(block, str) and bool(block.strip()), "invalid block")
    reference = request.get("reference")
    require(reference is None or type(reference) is int and reference >= 0, "invalid reference index")
    require((block is None and reference is None) or guide is not None, "block/reference requires a guide")
    require(reference is None or block is not None, "reference requires a block")
    target = request.get("target")
    if target is not None:
        require(isinstance(target, str) and re.fullmatch(r"[0-9]{1,10}:0[xX][0-9a-fA-F]{1,16}", target),
                "target must be PID:0xHWND")
        pid, hwnd = target.split(":")
        require(0 < int(pid) <= 0xFFFFFFFF and 0 < int(hwnd, 16) < 1 << 64, "target out of range")
        target = f"{int(pid)}:0x{int(hwnd, 16):X}"
    task = request.get("task")
    require(task is None or isinstance(task, str) and 0 < len(task.strip()) <= 1200, "invalid task")
    ops = request.get("ops", [])
    require(isinstance(ops, list) and all(isinstance(op, dict) for op in ops), "ops must be an array of objects")
    return {"target": target, "guide": guide, "block": block, "reference": reference,
            "task": task.strip() if task else DEFAULT_TASK, "ops": ops, "focus_once": focus_once}


def native_state(target):
    """Read-only checks, loaded ONLY for explicitly authorized execution."""
    import ctypes
    from uga.director_native import _load_safety
    from uga.windows import WindowRef, WindowsDesktop

    require(sys.platform == "win32", "execution requires Windows")
    return {"target": target, "foreground": WindowsDesktop().is_active(WindowRef.parse(target)),
            "held_inputs": [key for key in range(1, 256) if ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000],
            "competing_controllers": _load_safety().running_controllers()}


def check_native(state, target, *, allow_start_focus=False):
    require(state.get("target") == target, "native target mismatch")
    require(state.get("foreground") is True or
            (allow_start_focus and state.get("foreground") is False), "target is not foreground")
    require(state.get("held_inputs") == [], "physical input is held or unknown")
    require(state.get("competing_controllers") == [], "competing controller is running or unknown")


def check_observation(data, target):
    require(isinstance(data, dict) and data.get("target") == target, "observation target mismatch")
    hud, map_state = data.get("hud"), data.get("map")
    require(isinstance(hud, dict) and isinstance(map_state, dict)
            and map_state.get("open") is False, "unsafe/unknown HUD or map precondition")
    mode, hp = hud.get("ui_mode"), hud.get("hp_ratio")
    # The device view normally hides HP; do not reuse an earlier world HP value.
    safe_hp = type(hp) in (int, float) and math.isfinite(hp) and 0.35 <= hp <= 1
    require(mode in {"world_gameplay", "device_aim"} and hud.get("low_hp") is False
            and (safe_hp or mode == "device_aim" and hp is None),
            "unsafe/unknown HUD, HP or map precondition")
    return mode


def check_operation(mode, name, args):
    if mode != "device_aim":
        return
    kind = args.get("kind")
    allowed = False
    fields = {"look": {"dx", "dy"}, "wait": {"ms"}, "key_tap": {"key", "ms"}}
    if name == "execute_uga_action" and kind in fields:
        require(not set(args) - (fields[kind] | {"kind", "focus_once", "follow_block"}),
                "unexpected device_aim action fields")
        if kind == "look":
            dx, dy = args.get("dx"), args.get("dy", 0)
            allowed = all(type(value) is int and -400 <= value <= 400 for value in (dx, dy))
        elif kind == "wait":
            milliseconds = args.get("ms")
            allowed = type(milliseconds) is int and 100 <= milliseconds <= 4000
        elif kind == "key_tap" and args.get("key") == "space":
            milliseconds = args.get("ms", 70)
            allowed = type(milliseconds) is int and 40 <= milliseconds <= 1500
    require(allowed, "device_aim allows only bounded look, wait or Space exit; no walking/delegation")


def check_block(data, guide, block):
    phase = data.get("block", {})
    require(data.get("available") is True and data.get("guide_id") == guide and phase.get("id") == block,
            "guide/block identity mismatch")
    require(phase.get("runnable") is True and phase.get("blocked") is False
            and phase.get("blocked_prerequisites") == [], "guide block is blocked or observation-only")


def check_rejections(item, name):
    count = item.get("actions_rejected", 0)
    require(type(count) is int and count >= 0, "invalid rejection count")
    if count == 0:
        require(not item.get("rejections"), "unaccounted action rejections")
        return
    # Lumine2Delegate flattens its summary into ToolResult.as_dict(). Rejections
    # are cumulative; a clean step_budget means the loop reached its final batch.
    # A successful earlier batch/progress='moved' alone cannot clear a last reject.
    calls, sent, rejections = item.get("model_calls"), item.get("actions_sent"), item.get("rejections")
    require(name == "delegate_lumine2" and item.get("stop_reason") == "step_budget"
            and type(calls) is int and calls > 1 and type(sent) is int and 0 < sent <= calls - count
            and isinstance(rejections, list) and len(rejections) == count,
            "action rejection recovery is unverified")
    require(all(isinstance(rejection, dict) and type(rejection.get("step")) is int
                and 1 <= rejection["step"] < calls for rejection in rejections),
            "last-batch rejection or unknown rejection step; no continuation allowed")


def receipt_stop(data, name):
    require(isinstance(data, dict), "invalid operation receipt")
    nested = data.get("result", {})
    require(isinstance(nested, dict), "invalid action receipt")
    for item in (data, nested):
        uncertain = item.get("actions_uncertain", 0)
        require(item.get("ok", True) is True and not item.get("error") and not item.get("isError")
                and item.get("inputs_released", True) is True and not item.get("release_error")
                and type(uncertain) is int and uncertain == 0 and not item.get("recoverable_stop")
                and item.get("progress") != "action_rejected", "failed/rejected/uncertain operation receipt")
        reason = item.get("stop_reason") or ""
        require(isinstance(reason, str) and "error" not in reason.casefold(), "operation reported an error stop")
        check_rejections(item, name)
    if name == "delegate_lumine2":
        require(data.get("ok") is True and data.get("inputs_released") is True, "delegation release is unverified")
    else:
        require(nested.get("ok") is True, "action success is unverified")
    for item in (data, nested):
        reason = item.get("stop_reason") or ""
        if item.get("handoff") or item.get("handoff_evidence") or "handoff" in reason.casefold():
            return reason or "handoff"
    if name == "delegate_lumine2":
        if data.get("stop_reason") == "model_requested_stop_unverified":
            return "model_requested_stop_unverified"
        require(data.get("stop_reason") == "step_budget", "unexpected delegation stop; no continuation allowed")
    return None


def run(request, *, execute=False, run_dir=None, client_factory=None):
    request = normalize_request(request)
    evidence = Evidence(run_dir)
    evidence.save("input", {"execute": execute, "request": request})
    summary = {"ok": True, "mode": "execute" if execute else "read_only", "stop_reason": "read_only",
               "run_dir": str(evidence.path), "operations_attempted": 0, "operations_completed": 0,
               "ignored_ops": len(request["ops"]) if not execute else 0, "success_verified": False,
               "release_verified": None, "errors": []}
    client, cleanup_needed = None, False
    target, guide, block = request["target"], request["guide"], request["block"]

    def call(name, **arguments):
        require(execute or name in READ_ONLY_TOOLS, "read-only mode forbids this tool")
        return client.call(name, **arguments)

    def fail(exc):
        summary.update(ok=False, stop_reason="error")
        summary["errors"].append(f"{type(exc).__name__}: {exc}")

    def inspect(block_id=None, reference=None):
        args = {"follow_guide": guide} if guide else {}
        if block_id is not None:
            args["follow_block"] = block_id
        if reference is not None:
            args["reference_index"] = reference
        return call("inspect_follow_guide", **args)

    try:
        require(not (execute and request["ops"]) or target is not None, "--execute with ops requires target")
        client = (client_factory or StdioMCP)(evidence)
        summary["server"] = client.initialize()["serverInfo"]
        operations = []
        if execute:
            for op in request["ops"]:
                name = "delegate_lumine2" if "objective" in op else "execute_uga_action"
                require(name in client.tools, f"MCP tool unavailable: {name}")
                args = dict(op)
                require(args.get("focus_once", False) is False, "automatic focus/refocus is not allowed")
                args["focus_once"] = False
                if guide:
                    args.setdefault("follow_block", block)
                    require(isinstance(args["follow_block"], str) and bool(args["follow_block"]), "guided ops require a block")
                else:
                    require("follow_block" not in args, "follow_block requires a guide")
                schema = client.tools[name]["inputSchema"]
                if name == 'execute_uga_action':
                    require('capture_id' not in args, 'capture_id is bound by the wrapper')
                    schema = {**schema, 'required': [k for k in schema['required'] if k != 'capture_id']}
                validate_schema(args, schema, name)
                operations.append((name, args))
        required = set()
        if guide or target is None:
            required.add("inspect_follow_guide")
        if target:
            required.update({"list_game_windows", "select_game_target", "observe_game"})
        if operations:
            required.update({"start_lumine2", "lumine2_status", "stop_lumine2"})
        require(required <= set(client.tools), f"MCP tools missing: {sorted(required - set(client.tools))}")
        if guide or target is None:
            summary["guide"] = inspect(block, request["reference"])
        if guide and operations:
            for block_id in dict.fromkeys(args["follow_block"] for _, args in operations):
                detail = summary["guide"] if block_id == block else inspect(block_id)
                check_block(detail, guide, block_id)
        if target:
            windows = call("list_game_windows").get("windows", [])
            require(sum(window.get("target") == target for window in windows) == 1, "target is not exactly one visible game window")
            require(call("select_game_target", target=target).get("selected") == target, "selected target mismatch")
            summary["observation"] = call("observe_game")
        if operations:
            check_observation(summary["observation"], target)
            state = call("lumine2_status")
            require(state.get("active") is False and state.get("target") == target, "controller was already active or target changed")
            native = native_state(target)
            evidence.save("native-before-start", native)
            check_native(native, target, allow_start_focus=request["focus_once"])
            cleanup_needed = True  # Even a failed start may have acquired inputs/leases.
            args = {"task": request["task"], "focus_once": request["focus_once"]}
            if guide:
                args["follow_guide"] = guide
            started = call("start_lumine2", **args)
            require(started.get("started") is True and started.get("target") == target, "session start/target is unverified")
            require(started.get("runtime_controller_state", {}).get("status") == "no_competing_controller", "controller preflight is unverified")
            resets = started.get("server_reset")
            require(isinstance(resets, list) and resets and all(item.get("success") is True for item in resets), "model context reset is unverified")
            require(started.get("follow_guide_id") == guide, "server implicitly changed guide binding")
            summary["stop_reason"] = "operations_complete"
            for index, (name, args) in enumerate(operations):
                if guide:
                    check_block(inspect(args["follow_block"]), guide, args["follow_block"])
                state = call("lumine2_status")
                require(state.get("active") is True and state.get("target") == target
                        and state.get("foreground") is True and state.get("held_inputs") == [], "session is not foreground/idle on the verified target")
                native = native_state(target)
                evidence.save(f"native-before-op-{index}", native)
                check_native(native, target)
                observed = call("observe_game")
                mode = check_observation(observed, target)
                check_operation(mode, name, args)
                if name == 'execute_uga_action':
                    args = {**args, 'capture_id': observed.get('capture_id')}
                    validate_schema(args, client.tools[name]['inputSchema'], name)
                summary["operations_attempted"] += 1
                data = call(name, **args)
                summary["last_receipt"] = data
                stop = receipt_stop(data, name)
                summary["operations_completed"] += 1
                if stop:
                    summary["stop_reason"] = stop
                    summary["handoff"] = True
                    break  # No observe, retry, guide advance or additional action after handoff.
                check_observation(data.get("observation"), target)
    except (Exception, KeyboardInterrupt) as exc:
        fail(exc)
    finally:
        if cleanup_needed:
            cleanup_errors = []
            summary["cleanup"] = {}
            for name in ("stop_lumine2", "lumine2_status"):
                try:
                    data = call(name)
                    summary["cleanup"][name] = data
                    if name == "stop_lumine2":
                        require(data.get("stopped") is True and data.get("inputs_released") is True
                                and not data.get("release_error"), "stop did not confirm release")
                    else:
                        require(data.get("active") is False and data.get("held_inputs", []) == [], "session remains active/held after stop")
                except (Exception, KeyboardInterrupt) as exc:
                    cleanup_errors.append(exc)
            try:
                native = native_state(target)
                evidence.save("native-after-stop", native)
                require(native.get("held_inputs") == [], "physical release after stop is unverified")
            except (Exception, KeyboardInterrupt) as exc:
                cleanup_errors.append(exc)
            summary["release_verified"] = not cleanup_errors
            for exc in cleanup_errors:
                fail(exc)
        if client is not None:
            try:
                summary["server_exit"] = client.close()
                require(summary["server_exit"].get("returncode") == 0
                        and summary["server_exit"].get("forced") is False, "MCP server did not exit cleanly; release cannot be guaranteed")
            except (Exception, KeyboardInterrupt) as exc:
                if cleanup_needed:
                    summary["release_verified"] = False
                fail(exc)
        evidence.save("summary", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="authorize session/model calls and bounded game inputs")
    args = parser.parse_args()
    try:
        result = run(loads(sys.stdin.read()), execute=args.execute)
    except (Exception, KeyboardInterrupt) as exc:
        result = {"ok": False, "stop_reason": "error", "errors": [f"{type(exc).__name__}: {exc}"]}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
