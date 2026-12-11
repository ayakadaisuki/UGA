"""File/CLI bridge to the separately installed BetterGI 0.67 adapter.

Importing this module never starts BetterGI, a task, a game, or desktop input.
Only explicit ``start``/``run`` invoke the inspected --startGroups CLI. A launch
receipt is not a task result. See tools/bgi-harness/SOURCES.md for limitations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

PACKAGE = Path(__file__).resolve().parents[1] / "tools" / "bgi-harness"
FOLDER = "UgaHarness"
GROUP = "UGA Harness"
TERMINAL = {"returned", "error", "cancelled", "budget_exceeded"}
OPS = {"read_position", "snapshot", "pathing_json", "pathing_file", "auto_skip", "choose_talk_option", "teleport_point"}


class BridgeError(RuntimeError):
    pass


def _id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{8,80}", value):
        raise BridgeError("invalid request id")
    return value


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise BridgeError(f"{label} must be finite")


def validate_route(route):
    if not isinstance(route, dict) or not isinstance(route.get("positions"), list) or not 1 <= len(route["positions"]) <= 2000:
        raise BridgeError("route requires 1..2000 positions")
    for point in route["positions"]:
        if not isinstance(point, dict):
            raise BridgeError("route position must be an object")
        _finite(point.get("x"), "route.x")
        _finite(point.get("y"), "route.y")
    return route


def validate_request(request):
    if not isinstance(request, dict):
        raise BridgeError("request must be an object")
    _id(request.get("id"))
    budget = request.get("budget_ms")
    _finite(budget, "budget_ms")
    if not 100 <= budget <= 600000:
        raise BridgeError("budget_ms must be 100..600000")
    operations = request.get("operations")
    if not isinstance(operations, list) or not 1 <= len(operations) <= 32:
        raise BridgeError("request requires 1..32 operations")
    for action in operations:
        if not isinstance(action, dict) or action.get("op") not in OPS:
            raise BridgeError("unknown operation")
        op = action["op"]
        if op in {"pathing_json", "pathing_file", "choose_talk_option"} and action.get("allow_nonpreemptible") is not True:
            raise BridgeError("native call requires allow_nonpreemptible=true; budgets cannot interrupt its active invocation")
        if op == "pathing_json":
            validate_route(action.get("route"))
        if op == "pathing_file":
            path = action.get("path")
            if not isinstance(path, str) or not path or ".." in path or ":" in path or "\\" in path or path.startswith("/"):
                raise BridgeError("pathing_file path must be package-relative; use stage_route for external routes")
        if op == "auto_skip":
            _finite(action.get("duration_ms"), "duration_ms")
            if not 100 <= action["duration_ms"] <= min(budget, 300000):
                raise BridgeError("dialogue window exceeds budget or 100..300000 range")
            config = action.get("config", {})
            allowed = {"ClickChatOption", "CustomPriorityOptionsEnabled", "CustomPriorityOptions", "AutoHangoutEventEnabled",
                       "AutoHangoutEndChoose", "AutoHangoutChooseOptionSleepDelay", "AutoHangoutPressSkipEnabled",
                       "QuicklySkipConversationsEnabled", "AfterChooseOptionSleepDelay", "SkipBuiltInClickOptions"}
            if not isinstance(config, dict) or set(config) - allowed:
                raise BridgeError("unsupported AutoSkipConfig property")
        if op == "choose_talk_option":
            option = action.get("option")
            if not isinstance(option, str) or not option.strip() or len(option) > 200:
                raise BridgeError("option must be a 1..200 character keyword")
            skips = action.get("skip_times", 0)
            if isinstance(skips, bool) or not isinstance(skips, int) or not 0 <= skips <= 20:
                raise BridgeError("skip_times must be an integer in 0..20")
        if op == "teleport_point":
            if action.get("allow_nonpreemptible") is not True:
                raise BridgeError("native teleport requires allow_nonpreemptible=true; the call cannot be interrupted")
            if set(action) - {"op", "x", "y", "label", "allow_nonpreemptible"}:
                raise BridgeError("teleport_point contains unsupported fields")
            for key in ("x", "y"):
                _finite(action.get(key), f"teleport.{key}")
                if abs(action[key]) > 50000:
                    raise BridgeError(f"teleport.{key} exceeds +/-50000")
            label = action.get("label")
            if not isinstance(label, str) or not label.strip() or len(label) > 160 or not all(ch.isprintable() for ch in label):
                raise BridgeError("teleport label must be 1..160 printable characters")
    return request


class BetterGIBridge:
    def __init__(self, root=r"F:\BetterGI"):
        self.root = Path(root).resolve()
        self.script = self.root / "User" / "JsScript" / FOLDER
        self.group_path = self.root / "User" / "ScriptGroup" / (GROUP + ".json")

    @staticmethod
    def _process_snapshot():
        """Return tasklist's exact image-name/PID pairs, or fail closed."""
        try:
            completed = subprocess.run(
                ["tasklist.exe", "/FO", "CSV", "/NH"], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BridgeError(f"cannot verify process list: {type(exc).__name__}") from None
        if completed.returncode != 0:
            raise BridgeError("tasklist failed; cannot retire an uncertain request")
        processes = {}
        try:
            for row in csv.reader(io.StringIO(completed.stdout)):
                if len(row) >= 2 and row[1].isdigit():
                    processes.setdefault(row[0].casefold(), set()).add(int(row[1]))
        except (csv.Error, TypeError):
            raise BridgeError("tasklist output is invalid; cannot retire an uncertain request") from None
        return processes

    def _retired_request_matches(self, request):
        request_id = request.get("id") if isinstance(request, dict) else None
        if not isinstance(request_id, str):
            return False
        request_path = self.script / "request.json"
        launch_path = self.script / "outputs" / request_id / "launch.json"
        retired_path = launch_path.parent / "retired.json"
        cancel_path = self.script / "cancel" / request_id
        try:
            retired = _json(retired_path)
            request_bytes = request_path.read_bytes()
            launch_bytes = launch_path.read_bytes()
            current_request = json.loads(request_bytes.decode("utf-8-sig"))
            current_launch = json.loads(launch_bytes.decode("utf-8-sig"))
            request_hash = hashlib.sha256(request_bytes).hexdigest()
            launch_hash = hashlib.sha256(launch_bytes).hexdigest()
        except (OSError, UnicodeError, ValueError, TypeError):
            return False
        if not isinstance(retired, dict):
            return False
        hash_bound = (retired.get("state") == "retired_untriggered_read_only" and
                      retired.get("request_id") == request_id and
                      retired.get("request_sha256") == request_hash and
                      retired.get("launch_sha256") == launch_hash)
        legacy_request = retired.get("request")
        legacy_checked = (retired.get("state") == "retired_untriggered" and
                          isinstance(legacy_request, dict) and legacy_request.get("id") == request_id and
                          legacy_request == current_request and retired.get("launch") == current_launch)
        return (hash_bound or legacy_checked) and cancel_path.is_file()

    def retire_expired_read_only(self, request_id):
        """Retire an expired request only if it contains no possible input action."""
        request_id = _id(request_id)
        request_path = self.script / "request.json"
        if not request_path.is_file():
            raise BridgeError("there is no queued request to retire")
        request_bytes = request_path.read_bytes()
        try:
            request = json.loads(request_bytes.decode("utf-8-sig"))
        except (UnicodeError, ValueError):
            raise BridgeError("queued request is unreadable; inspect it manually") from None
        if not isinstance(request, dict) or request.get("id") != request_id:
            raise BridgeError("queued request id does not match")
        if self.result(request_id) is not None:
            raise BridgeError("request has a receipt; preserve and inspect it")
        operations = request.get("operations")
        if (not isinstance(operations, list) or not operations or
                any(not isinstance(row, dict) or row.get("op") not in {"read_position", "snapshot"}
                    or set(row) != {"op"} for row in operations)):
            raise BridgeError("only expired read_position/snapshot-only requests may be retired")
        created = request.get("created_at_ms")
        ttl = request.get("queue_ttl_ms", 120000)
        if (isinstance(created, bool) or not isinstance(created, (int, float)) or
                isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or
                not 1 <= ttl <= 120000 or time.time() * 1000 - created < ttl):
            raise BridgeError("request is not safely expired")
        launch_path = self.script / "outputs" / request_id / "launch.json"
        try:
            launch_bytes = launch_path.read_bytes()
            launch = json.loads(launch_bytes.decode("utf-8-sig"))
        except (OSError, UnicodeError, ValueError):
            raise BridgeError("launch receipt is missing or unreadable; inspect manually") from None
        expected_command = [str(self.root / "BetterGI.exe"), "--startGroups", GROUP]
        pid = launch.get("pid") if isinstance(launch, dict) else None
        if (launch.get("state") != "launch_requested" or launch.get("request_id") != request_id or
                launch.get("command") != expected_command or isinstance(pid, bool) or
                not isinstance(pid, int) or pid < 1):
            raise BridgeError("launch receipt does not prove the expected one-shot CLI request")
        processes = self._process_snapshot()
        if processes.get("bettergi.exe") or any(pid in pids for pids in processes.values()):
            raise BridgeError("BetterGI or the recorded launcher is still running; request is not retired")
        if self._retired_request_matches(request):
            raise BridgeError("request already has a retirement receipt")
        cancel = self.script / "cancel" / request_id
        cancel.parent.mkdir(parents=True, exist_ok=True)
        cancel.write_text("retired expired read-only request\n", encoding="utf-8")
        retired = {
            "schema_version": 1, "state": "retired_untriggered_read_only",
            "request_id": request_id, "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
            "launch_sha256": hashlib.sha256(launch_bytes).hexdigest(),
            "operations": [row["op"] for row in operations], "quest_verified": False,
            "checked_at_ms": int(time.time() * 1000), "bettergi_process_count": 0,
            "recorded_launcher_pid": pid, "recorded_launcher_pid_present": False,
            "note": "Expired read-only request; no result receipt and no BetterGI/launcher process. Never replayed.",
        }
        _write(launch_path.parent / "retired.json", retired)
        return retired

    def install(self):
        """Install only this adapter and its distinct group, without starting it.

        Refuse preexisting unrelated content. Updates of this package's two
        runtime files are explicit, and never touch User/config.json.
        """
        if not (self.root / "BetterGI.exe").is_file():
            raise BridgeError("BetterGI.exe not found in installation root")
        self.script.mkdir(parents=True, exist_ok=True)
        existing = self.script / "manifest.json"
        if existing.exists() and _json(existing).get("name") != "UGA BetterGI Harness":
            raise BridgeError("refusing to overwrite an unrelated JS package")
        if (self.script / "main.js").exists() and not existing.exists():
            raise BridgeError("refusing to overwrite an unowned main.js")
        group = {
            "index": 100, "name": GROUP,
            "config": {"pathingConfig": {"enabled": True, "autoPickEnabled": False,
                "autoSkipEnabled": False, "autoFightEnabled": False, "autoRunEnabled": False,
                "autoEatEnabled": False, "jsScriptUseEnabled": True, "skipPartySwitch": True},
                "enableShellConfig": False},
            "projects": [{"name": "UGA BetterGI Harness", "folderName": FOLDER,
                "jsScriptSettingsObject": None, "index": 1, "type": "Javascript", "status": "Enabled",
                "schedule": "Daily", "runNum": 1, "allowJsNotification": False, "allowJsHTTPHash": ""}],
        }
        if self.group_path.exists():
            saved = _json(self.group_path)
            projects = saved.get('projects', [])
            owned = (saved.get('name') == GROUP and len(projects) == 1 and
                     projects[0].get('folderName') == FOLDER and projects[0].get('type') == 'Javascript')
            config = saved.get('config', {})
            pathing = config.get('pathingConfig', {})
            isolated = (config.get('enableShellConfig') is False and all(
                pathing.get(key) is False for key in ('autoPickEnabled','autoSkipEnabled','autoFightEnabled',
                                                     'autoRunEnabled','autoEatEnabled')))
            if not owned or not isolated:
                raise BridgeError('existing UGA Harness group contains unrelated projects or enabled incidental actions')
            # BetterGI expands defaults and renumbers the group when saving it.
            # Keep that owned configuration byte-for-byte rather than replacing it.
        for name in ("manifest.json", "main.js"):
            shutil.copyfile(PACKAGE / name, self.script / name)
        for name in ("outputs", "cancel", "routes"):
            (self.script / name).mkdir(exist_ok=True)
        if not self.group_path.exists():
            _write(self.group_path, group)
        return {"state": "installed", "script_path": str(self.script), "group_path": str(self.group_path),
                "started": False, "group": GROUP}

    def stage_route(self, source):
        route = validate_route(_json(Path(source)))
        content = json.dumps(route, ensure_ascii=False, sort_keys=True)
        name = "routes/" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:24] + ".json"
        _write(self.script / name, route)
        return name

    def submit(self, operations, *, budget_ms=30000, capture=True, request_id=None):
        if not (self.script / "manifest.json").exists():
            raise BridgeError("adapter not installed; call install first")
        old = self.script / "request.json"
        lock = self.script / ".submit.lock"
        try:
            reservation = lock.open("x", encoding="utf-8")
        except FileExistsError as exc:
            raise BridgeError("another client is submitting; inspect a stale lock before removal") from exc
        try:
            with reservation:
                reservation.write(str(os.getpid()))
                if old.exists():
                    previous = _json(old)
                    receipt = self.result(previous["id"])
                    if receipt is None or receipt.get("state") not in TERMINAL:
                        if not self._retired_request_matches(previous):
                            marker=self.script/'outputs'/previous['id']/'launch.json'
                            launch=_json(marker) if marker.exists() else {}
                            _finite(previous.get('created_at_ms'),'previous request creation time')
                            age_ms=time.time()*1000-previous['created_at_ms']
                            ttl_ms=previous.get('queue_ttl_ms',120000)
                            _finite(age_ms,'previous request age')
                            _finite(ttl_ms,'previous queue TTL')
                            expired=0<ttl_ms<=120000 and age_ms>=ttl_ms
                            never_triggered=(isinstance(launch,dict) and launch.get('backend')=='ui' and
                                             launch.get('state')=='launch_error' and launch.get('trigger_attempted') is False and
                                             not launch.get('previous_launch'))
                            if receipt is not None or not expired or not never_triggered:
                                raise BridgeError("previous request is pending/running; do not overwrite or replay it")
                            (self.script/'cancel'/previous['id']).write_text('retired expired untriggered request\n',encoding='utf-8')
                            _write(marker.parent/'retired.json',{'state':'retired_untriggered','request':previous,
                                   'launch':launch,'quest_verified':False,'retired_at_ms':int(time.time()*1000)})
                request = validate_request({"schema_version": 1, "id": request_id or uuid.uuid4().hex,
                    "created_at_ms": int(time.time() * 1000), "queue_ttl_ms": 120000,
                    "budget_ms": budget_ms, "capture": bool(capture), "operations": operations})
                if (self.script / "outputs" / request["id"] / "result.json").exists():
                    raise BridgeError("request id already has a receipt; refusing replay")
                _write(old, request)
        finally:
            lock.unlink(missing_ok=True)
        return {"state": "queued", "request_id": request["id"], "started": False,
                "request_path": str(old), "result_path": str(self.script / "outputs" / request["id"] / "result.json")}

    def start(self, request_id):
        """Explicitly trigger the inspected --startGroups CLI. No retry."""
        _id(request_id)
        current = _json(self.script / "request.json")
        if current.get("id") != request_id:
            raise BridgeError("queued request id does not match")
        if self.result(request_id) is not None:
            raise BridgeError("request already has a receipt; refusing a repeated trigger")
        executable = self.root / "BetterGI.exe"
        if not executable.is_file():
            raise BridgeError("BetterGI.exe is missing")
        command = [str(executable), "--startGroups", GROUP]
        marker = self.script / "outputs" / request_id / "launch.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"state": "launch_attempted", "command": command}, stream)
        except FileExistsError as exc:
            raise BridgeError("a launch was already attempted; inspect its receipt instead of retrying") from exc
        try:
            child = subprocess.Popen(command, cwd=str(self.root), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            _write(marker, {"state": "launch_error", "error": str(exc), "command": command})
            raise
        receipt = {"state": "launch_requested", "request_id": request_id, "pid": child.pid,
                   "command": command, "quest_verified": False,
                   "note": "CLI delivery is not execution confirmation; inspect the matching result receipt"}
        _write(marker, receipt)
        return receipt

    def _ui_request(self, request_id):
        """Recheck the existing request without submitting or rewriting it."""
        _id(request_id)
        current = validate_request(_json(self.script / "request.json"))
        if current["id"] != request_id:
            raise BridgeError("queued request id does not match")
        # Even an incomplete receipt means a script may already be executing.
        if (self.script / "outputs" / request_id / "result.json").exists():
            raise BridgeError("request already has a receipt; refusing a repeated trigger")
        if (self.script / "cancel" / request_id).exists():
            raise BridgeError("request has a cancellation marker")
        created = current.get("created_at_ms")
        ttl = current.get("queue_ttl_ms", 120000)
        _finite(created, "created_at_ms")
        _finite(ttl, "queue_ttl_ms")
        age = time.time() * 1000 - created
        if not 0 < ttl <= 120000 or age < -60000 or age >= ttl:
            raise BridgeError("queued request expired or has an invalid clock/TTL")
        if not (self.root / "BetterGI.exe").is_file():
            raise BridgeError("BetterGI.exe is missing")
        if _json(self.script / "manifest.json").get("name") != "UGA BetterGI Harness":
            raise BridgeError("adapter package ownership mismatch")
        group = _json(self.group_path)
        if not isinstance(group, dict):
            raise BridgeError("UI group configuration must be an object")
        projects = group.get("projects", [])
        config = group.get("config", {})
        pathing = config.get("pathingConfig", {}) if isinstance(config, dict) else None
        if (not isinstance(config, dict) or not isinstance(pathing, dict) or
                group.get("name") != GROUP or not isinstance(projects, list) or len(projects) != 1 or
                not isinstance(projects[0], dict) or
                projects[0].get("name") != "UGA BetterGI Harness" or
                projects[0].get("folderName") != FOLDER or projects[0].get("type") != "Javascript" or
                projects[0].get("status") != "Enabled" or type(projects[0].get("runNum")) is not int or
                projects[0]["runNum"] != 1 or config.get("enableShellConfig") is not False or
                any(pathing.get(key) is not False for key in
                    ("autoPickEnabled", "autoSkipEnabled", "autoFightEnabled", "autoRunEnabled", "autoEatEnabled"))):
            raise BridgeError("UI launch requires the isolated enabled single UGA adapter project")
        return current

    def start_ui(self, request_id, *, allow_cli_fallback=False, timeout_s=15):
        """Explicit UI launch of an existing fresh request, once; never auto-retry.

        ``allow_cli_fallback`` is an operator acknowledgement that an earlier CLI
        launch is unconfirmed. It permits one UI attempt after rechecking the
        current request and absence of any receipt, without resubmitting work.
        The PowerShell -Probe mode is separately callable and makes no UI changes.
        """
        self._ui_request(request_id)
        if not isinstance(allow_cli_fallback, bool):
            raise BridgeError("CLI fallback acknowledgement must be boolean")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or not 1 <= timeout_s <= 25:
            raise BridgeError("UI timeout must be an integer in 1..25 seconds")
        powershell = shutil.which("powershell.exe")
        script = PACKAGE / "start-group.ps1"
        if not powershell or not script.is_file():
            raise BridgeError("Windows PowerShell or the UI launcher script is missing")
        output = self.script / "outputs" / request_id
        output.mkdir(parents=True, exist_ok=True)
        marker = output / "launch.json"
        lock = output / ".start-ui.lock"
        try:
            reservation = lock.open("x", encoding="utf-8")
        except FileExistsError as exc:
            raise BridgeError("a UI start is reserved; inspect its launch marker instead of retrying") from exc
        try:
            with reservation:
                token = uuid.uuid4().hex
                reservation.write(token)
                reservation.flush()
                self._ui_request(request_id)
                intent = {"state": "launch_attempted", "backend": "ui", "request_id": request_id,
                          "token": token, "started_at_ms": int(time.time() * 1000),
                          "trigger_attempted": False, "quest_verified": False}
                if marker.exists():
                    previous = _json(marker)
                    cli_command = [str(self.root / "BetterGI.exe"), "--startGroups", GROUP]
                    if (not isinstance(previous, dict) or not allow_cli_fallback or previous.get("backend") not in (None, "cli") or
                            previous.get("command") != cli_command or
                            previous.get("request_id", request_id) != request_id or
                            previous.get("state") not in {"launch_attempted", "launch_requested", "launch_unknown", "launch_error"}):
                        raise BridgeError("a launch was already attempted; UI fallback requires explicit CLI acknowledgement and cannot retry UI")
                    intent["previous_launch"] = previous
                    intent["cli_fallback_acknowledged"] = True
                    _write(marker, intent)
                else:
                    # Shares start()'s exclusive marker: a concurrent CLI start
                    # cannot also claim this request.
                    try:
                        with marker.open("x", encoding="utf-8") as stream:
                            json.dump(intent, stream)
                    except FileExistsError as exc:
                        raise BridgeError("another launch claimed this request; do not retry") from exc
                command = [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                           "-File", str(script), "-Root", str(self.root), "-RequestId", request_id,
                           "-LaunchToken", token, "-UiTimeoutSeconds", str(timeout_s)]
                try:
                    self._ui_request(request_id)
                    done = subprocess.run(command, cwd=str(self.root), stdin=subprocess.DEVNULL,
                                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                                          timeout=timeout_s + 5, check=False)
                    try:
                        result = json.loads(done.stdout.lstrip("\ufeff").strip())
                        if (not isinstance(result, dict) or result.get("backend") != "ui" or
                                result.get("request_id") != request_id or
                                result.get("state") not in {"launch_requested", "launch_error", "launch_unknown"} or
                                not isinstance(result.get("trigger_attempted"), bool) or
                                (done.returncode != 0 and result["state"] == "launch_requested")):
                            raise ValueError("mismatched UI launcher result")
                    except (ValueError, AttributeError):
                        result = {"state": "launch_unknown", "error": "UI launcher returned no valid matching launch result",
                                  "trigger_attempted": None, "returncode": done.returncode}
                except subprocess.TimeoutExpired:
                    result = {"state": "launch_unknown", "error": "UI launcher timed out; do not retry",
                              "trigger_attempted": None}
                except OSError as exc:
                    result = {"state": "launch_error", "error": str(exc), "trigger_attempted": False}
                except (BridgeError, ValueError, KeyError) as exc:
                    result = {"state": "launch_error", "error": str(exc), "trigger_attempted": False}
                receipt = {**intent, **result, "backend": "ui", "request_id": request_id,
                           "token": token, "quest_verified": False, "finished_at_ms": int(time.time() * 1000),
                           "note": "UI dispatch is not execution confirmation; inspect the matching JS result receipt; do not retry"}
                _write(marker, receipt)
                return receipt
        finally:
            lock.unlink(missing_ok=True)

    def result(self, request_id):
        """Return a matching receipt, or None only when no receipt file exists.

        A receipt written by the adapter must identify the request. A malformed
        or mismatched file never counts as a result, so a retry can never be
        inferred from it; it is reported as a bridge error instead.
        """
        path = self.script / "outputs" / _id(request_id) / "result.json"
        if not path.exists():
            return None
        try:
            data = _json(path)
        except (OSError, ValueError) as exc:
            # Native file.writeTextSync is not atomic. A partial file is not a result.
            raise BridgeError(f"unreadable receipt for {request_id}; do not replay, inspect {path}") from exc
        if not isinstance(data, dict) or data.get("request_id") != request_id:
            raise BridgeError(f"receipt request_id mismatch for {request_id}; inspect {path}")
        if not isinstance(data.get("state"), str) or not data["state"]:
            raise BridgeError(f"receipt has no state for {request_id}; inspect {path}")
        return data

    def cancel(self, request_id):
        _id(request_id)
        path = self.script / "cancel" / request_id
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("cancel requested\n", encoding="utf-8")
        return {"state": "cancel_requested", "request_id": request_id,
                "native_call_may_still_be_active": self._native_call_active(request_id),
                "note": "Cooperative cancellation; native pathing cannot be independently interrupted by this adapter"}

    def _native_call_active(self, request_id):
        """Read a receipt defensively; an unreadable one cannot prove a native stop."""
        try:
            receipt = self.result(request_id)
        except BridgeError:
            return True
        return any(isinstance(s, dict) and s.get("native_call_active") for s in (receipt or {}).get("steps") or ())

    def wait(self, request_id, timeout_s=30):
        until = time.monotonic() + timeout_s
        while time.monotonic() < until:
            receipt = self.result(request_id)
            if receipt and receipt.get("state") in TERMINAL:
                return receipt
            time.sleep(0.2)
        return {"state": "wait_timeout", "request_id": _id(request_id), "quest_verified": False,
                "last_receipt": self.result(request_id), "native_task_may_still_be_running": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=r"F:\BetterGI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("install")
    for name in ("submit", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--request", required=True, help="JSON containing operations and optional budget_ms/capture")
        cmd.add_argument("--timeout", type=float, default=30)
    retire = sub.add_parser("retire-read-only", help="retire one expired, proven read-only BetterGI request without replay")
    retire.add_argument("request_id")
    for name in ("start", "result", "cancel", "wait"):
        cmd = sub.add_parser(name)
        cmd.add_argument("request_id")
        if name == "wait":
            cmd.add_argument("--timeout", type=float, default=30)
    ui = sub.add_parser("start-ui", help="explicitly start the existing request through the BetterGI UI once")
    ui.add_argument("request_id")
    ui.add_argument("--allow-cli-fallback", action="store_true",
                    help="acknowledge an earlier unconfirmed CLI launch; recheck fresh request/no receipt and choose UI once")
    ui.add_argument("--timeout", type=int, default=15, help="UI deadline in seconds (1..25)")
    args = parser.parse_args(argv)
    bridge = BetterGIBridge(args.root)
    try:
        if args.command == "install":
            value = bridge.install()
        elif args.command in {"submit", "run"}:
            data = _json(Path(args.request))
            value = bridge.submit(data["operations"], budget_ms=data.get("budget_ms", 30000), capture=data.get("capture", True))
            if args.command == "run":
                launch = bridge.start(value["request_id"])
                value = bridge.wait(value["request_id"], args.timeout)
                value["launch_receipt"] = launch
        elif args.command == "start-ui":
            value = bridge.start_ui(args.request_id, allow_cli_fallback=args.allow_cli_fallback, timeout_s=args.timeout)
        elif args.command == "retire-read-only":
            value = bridge.retire_expired_read_only(args.request_id)
        elif args.command == "wait":
            value = bridge.wait(args.request_id, args.timeout)
        else:
            value = getattr(bridge, args.command)(args.request_id)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 1 if isinstance(value, dict) and value.get("state") in {"error", "wait_timeout", "budget_exceeded", "launch_error", "launch_unknown"} else 0
    except (BridgeError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"state": "bridge_error", "error": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
