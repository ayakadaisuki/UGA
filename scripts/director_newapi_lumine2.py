"""Developer-mode API director with independently configured movement delegation.

Usage: python scripts/director_newapi_lumine2.py run_session --help
There are no project authorization files, approval IDs, expiry windows or ledgers.
Use --check-config to validate public routing without a model request or game input.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Prefer the chosen interpreter's dependencies. Only fill missing optional packages.
for site in (ROOT / "third_party/Lumine2/client/.venv/Lib/site-packages",
             ROOT / ".venv/Lib/site-packages"):
    if site.is_dir():
        sys.path.append(str(site))

from uga import director
from uga.agent import run_agent
from uga.director_config import load_settings
from uga.director_native import CONTROLLER_LEASE_PATH, _load_safety, _preflight, GameTarget
from uga.executor import Executor, ToolResult, tool_schemas
from uga.model_adapter import LUMINE2_WIRE_PROTOCOLS, OpenAICompatibleAdapter, parse_endpoint
from uga.model_routing import PrimaryFallbackAdapter
from uga.movement import InputRefused, MoveStatus
from uga.native import NativeInput
from uga.session import new_run, read_frame
from uga.windows import WindowRef, WindowsDesktop

OUTPUT_ROOT = ROOT / "artifacts/director-20261209/dev-unrestricted"
SESSION_LEASE_PATH = ROOT / "artifacts/director-runtime/api-session.lock"
PROTOCOLS = ("tools", "gamescaling", "gamescaling_movement", "lumine2", "lumine2_movement")


class SessionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Route:
    base_url: str
    model: str
    protocol: str
    timeout_s: float
    api_key: str | None = field(default=None, repr=False)

    def public(self):
        return {"base_url": self.base_url, "model": self.model,
                "protocol": self.protocol, "timeout_s": self.timeout_s,
                "credential_configured": bool(self.api_key)}


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise SessionError(f"{name} must be finite and positive")
    return value


def _route(*, base_url, model, protocol, timeout_s, config=None, key_env=None, no_key=False):
    settings = load_settings(Path(config)) if config else None
    url = base_url or (settings.base_url if settings else None)
    model = model or (settings.model if settings else None)
    parse_endpoint(url)
    if type(model) is not str or not model.strip():
        raise SessionError("route model must be nonempty")
    if protocol not in PROTOCOLS:
        raise SessionError("unknown route protocol")
    _positive(timeout_s, "route timeout")
    if not 0.1 <= timeout_s <= 60:
        raise SessionError("route timeout must be in [0.1, 60] seconds")
    # Credentials are bound to the configured endpoint, never carried to an override.
    key = None
    if not no_key:
        if key_env:
            key = os.environ.get(key_env) or None
        elif settings and parse_endpoint(url) == parse_endpoint(settings.base_url):
            key = settings.api_key or None
    return Route(url, model.strip(), protocol, float(timeout_s), key)


def _guard_for(driver):
    def guard():
        if driver.stop_requested():
            raise InputRefused(MoveStatus.CANCELLED)
        if not driver.is_target_active():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)
    return guard


def _adapter(route, *, tools=None, system_suffix=""):
    return OpenAICompatibleAdapter(route.base_url, route.model, api_key=route.api_key,
                                   protocol=route.protocol, timeout_s=route.timeout_s,
                                   tools=tools if route.protocol == "tools" else None,
                                   system_suffix=system_suffix)


def _monitor(stream):
    def record(event):
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
    return record


def _count_walk_batches(events):
    """Count macro decision events that contain at least one walking step."""
    movement_keys = {"W", "A", "S", "D"}
    batches = 0
    for event in events:
        if not isinstance(event, dict) or event.get("event") != "decision" or event.get("tool") != "uga_macro":
            continue
        arguments = event.get("arguments")
        steps = arguments.get("steps") if isinstance(arguments, dict) else None
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict):
                continue
            op = step.get("op")
            keys = step.get("keys")
            if op in ("tap", "hold") and isinstance(keys, list) and any(key in movement_keys for key in keys):
                batches += 1
                break
            action = step.get("action")
            if op == "chunk" and isinstance(action, str) and any(
                    token in movement_keys
                    for group in action.replace("<|action_start|>", " ").replace("<|action_end|>", " ").split(";")
                    for token in group.split()):
                batches += 1
                break
    return batches


def _reset_lumine2_contexts(routes, run_dir):
    """Clear each distinct Lumine2 endpoint once before the first model call.

    SASH keeps process-wide history/KV across UGA sessions. Reset only routes served
    by a Lumine2 wire protocol, skip duplicate endpoints, and fail closed so no game
    action can follow an unverified reset.
    """
    seen = {}
    receipt = []
    for name, route in routes:
        if route is None or route.protocol not in LUMINE2_WIRE_PROTOCOLS:
            continue
        endpoint = parse_endpoint(route.base_url)
        if endpoint in seen:
            receipt.append({"route": name, "base_url": route.base_url,
                            "deduplicated_to_route": seen[endpoint]})
            continue
        seen[endpoint] = name
        entry = {"route": name, "base_url": route.base_url, "model": route.model,
                 "success": False}
        try:
            entry.update(_adapter(route).reset_server_context(
                timeout_s=min(8.0, route.timeout_s)))
            entry["success"] = True
        except Exception as exc:
            entry["error_type"] = type(exc).__name__
            receipt.append(entry)
            director.save_json(run_dir / "server-reset.json",
                               {"status": "failed", "resets": receipt})
            raise SessionError("Lumine2 server context reset was not verified") from None
        receipt.append(entry)
    director.save_json(run_dir / "server-reset.json", {"status": "ok", "resets": receipt})
    return receipt


class Lumine2Delegate:
    def __init__(self, *, target, driver, route, run_dir, action_lease, guard,
                 max_observation_age_s=None, max_movement_idle_actions=2):
        self.target, self.driver, self.route = target, driver, route
        self.run_dir, self.action_lease, self.guard = run_dir, action_lease, guard
        self.max_observation_age_s = max_observation_age_s
        self.max_movement_idle_actions = max_movement_idle_actions

    def __call__(self, objective: str, max_batches: int, deadline_at=None) -> ToolResult:
        if self.driver.held:
            raise SessionError("input state was not clear before movement delegation")
        seconds = max(1, max_batches * self.route.timeout_s)
        if deadline_at is not None:
            seconds = min(seconds, deadline_at - time.monotonic())
        if seconds < 1:
            return ToolResult(False, "lumine2_move", {"stop_reason": "time_budget",
                              "inputs_released": True}, "parent_time_budget_exhausted")
        subrun = new_run(self.run_dir / "lumine2-delegations", "movement")
        executor = Executor(driver=self.driver, capture=lambda: None, guard=self.guard)
        executor.action_lease = self.action_lease
        with (subrun / "monitor.jsonl").open("x", encoding="utf-8") as stream:
            report = run_agent(self.target, subrun, executor=executor, adapter=_adapter(self.route),
                goal=objective, max_steps=max_batches, seconds=seconds, execute=True,
                capture=read_frame, max_observation_age_s=self.max_observation_age_s,
                max_movement_idle_actions=self.max_movement_idle_actions,
                deadline_at=deadline_at, on_event=_monitor(stream))
        released = not self.driver.held and not report.get("release_error")
        events = report.get("events")
        if isinstance(events, list):
            net_walk_batches = _count_walk_batches(events)
            delegation_translated = any(
                isinstance(event, dict) and event.get("event") == "post_action_observation"
                and event.get("player_translated") is True for event in events)
        else:
            net_walk_batches = int(report.get("actions_sent") or 0)
            delegation_translated = False
        summary = {"delegation_run": str(subrun), **self.route.public(),
            "stop_reason": report.get("stop_reason"), "model_calls": report.get("model_calls"),
            "actions_sent": report.get("actions_sent"), "actions_uncertain": report.get("actions_uncertain"),
            "net_walk_batches": net_walk_batches, "player_translated": delegation_translated,
            "progress": ("no_displacement_idle" if net_walk_batches == 0 else
                         "moved" if (delegation_translated or net_walk_batches >= 2) else "minimal"),
            "inputs_released": released, "success_verified": False, "elapsed_s": report.get("elapsed_s")}
        if net_walk_batches == 0:
            summary["hint"] = "0 walking batches sent (landmark off-screen or path unclear); adjust camera modestly (|dx|<=350) or use uga_walk before re-delegating"
        stops = {"model_requested_stop_unverified", "step_budget"}
        recoverable = report.get("stop_reason") == "model_error"
        idle_handoff = report.get("stop_reason") == "movement_idle_handoff" and report.get("handoff") is True
        summary["handoff"] = idle_handoff
        summary["recoverable_stop"] = recoverable
        director.save_json(subrun / "delegation-summary.json", summary)
        if not released or report.get("actions_uncertain", 0):
            raise SessionError("movement delegation ended with uncertain input state")
        return ToolResult(report.get("stop_reason") in stops or recoverable or idle_handoff,
                          "lumine2_move", summary)


def run_session(*, task, pid, hwnd, main_route: Route, movement_route: Route,
                fallback_route: Route | None = None, max_decisions=80, max_seconds=900,
                focus_once=False, max_observation_age_s=None, output_root=OUTPUT_ROOT,
                main_system_context="", max_movement_idle_actions=3,
                native_capture: bool = True):
    """Run without reading or writing project authorization or ownership artifacts."""
    GameTarget(pid, hwnd)  # Validate integer range before setup or native work.
    if type(task) is not str or not task.strip():
        raise SessionError("task must be nonempty")
    if type(max_decisions) is not int or max_decisions < 1:
        raise SessionError("max_decisions must be a positive integer")
    _positive(max_seconds, "max_seconds")
    if type(focus_once) is not bool:
        raise SessionError("focus_once must be boolean")
    if type(max_movement_idle_actions) is not int or not 1 <= max_movement_idle_actions <= 10:
        raise SessionError("max_movement_idle_actions must be an integer in [1, 10]")
    if max_observation_age_s == 0:
        max_observation_age_s = None
    if max_observation_age_s is not None:
        _positive(max_observation_age_s, "max_observation_age_s")
    main_tools = tool_schemas()
    primary = _adapter(main_route, tools=main_tools, system_suffix=main_system_context)
    adapter = (PrimaryFallbackAdapter(primary, _adapter(fallback_route, tools=main_tools,
                    system_suffix=main_system_context),
                    primary_timeout_s=min(18, main_route.timeout_s))
               if fallback_route else primary)
    # Load only the OS lease helper, without old BGI state/approval modules.
    safety = _load_safety()
    out_root = Path(output_root).resolve()
    run_dir = new_run(out_root, "gameplay")
    run_id = uuid.uuid4().hex
    target = WindowRef(pid, hwnd)
    driver = None
    report = None
    release_error = None
    config = {"session_id": run_id, "mode": "development", "task": task,
        "target": {"pid": pid, "hwnd": hwnd}, "main_model": main_route.public(),
        "movement_model": movement_route.public(),
        "fallback_model": fallback_route.public() if fallback_route else None,
        "max_decisions": max_decisions, "max_seconds": max_seconds,
        "max_movement_idle_actions": max_movement_idle_actions,
        "max_observation_age_s": max_observation_age_s, "focus_once": focus_once,
        "native_capture": native_capture}
    director.save_json(run_dir / "session-config.json", config)
    try:
        # Session mutex excludes two autonomous loops even during model inference.
        # Per-action shared mutex also excludes other activity input controllers.
        with safety.ControllerLease(SESSION_LEASE_PATH, "api-director-session"):
            reset_receipt = _reset_lumine2_contexts(
                (("main", main_route), ("movement", movement_route), ("fallback", fallback_route)),
                run_dir)
            config["server_reset_receipt"] = str(run_dir / "server-reset.json")
            @contextmanager
            def action_lease():
                with safety.ControllerLease(CONTROLLER_LEASE_PATH, "api-director-action"):
                    yield
            with action_lease():
                runtime_state = _preflight(safety)
                desktop = WindowsDesktop()
                visible = [w for w in desktop.windows() if w.ref == target and
                           w.title.strip() in ("原神", "Genshin Impact")]
                if not visible:
                    raise SessionError("specified PID/HWND is not a visible Genshin client")
                driver = NativeInput(target, desktop)
                if focus_once and not driver.is_target_active():
                    if not desktop.activate(target):
                        raise SessionError("one-time focus request was not accepted")
                if not driver.is_target_active():
                    raise SessionError("target is not foreground; --focus-once requests startup focus")
                _guard_for(driver)()
            guard = _guard_for(driver)
            executor = Executor(driver=driver, capture=lambda: None, guard=guard)
            executor.action_lease = action_lease
            executor.delegate_lumine2 = Lumine2Delegate(target=target, driver=driver,
                route=movement_route, run_dir=run_dir, action_lease=action_lease,
                guard=guard, max_observation_age_s=max_observation_age_s,
                max_movement_idle_actions=max_movement_idle_actions)
            try:
                with (run_dir / "monitor.jsonl").open("x", encoding="utf-8") as stream:
                    report = run_agent(target, run_dir, executor=executor, adapter=adapter,
                        goal=task, max_steps=max_decisions, seconds=max_seconds, execute=True,
                        capture=((lambda ref: read_frame(ref, native=True))
                                 if native_capture else read_frame),
                        max_observation_age_s=max_observation_age_s,
                        max_movement_idle_actions=max_movement_idle_actions,
                        require_displacement_before_done=(main_route.protocol == "tools"),
                        two_stage_navigation=(main_route.protocol == "tools"),
                        on_event=_monitor(stream))
            finally:
                # Cleanup is unconditional and occurs while the session mutex is held.
                with action_lease():
                    driver.release_all()
                    if driver.held:
                        release_error = "inputs_remain_held"
            report.update(session_id=run_id, mode="development", controller_lease_used=True,
                inputs_released_at_stop=not driver.held and not report.get("release_error"),
                runtime_controller_state=runtime_state, success_verified=False,
                server_reset_receipt=str(run_dir / "server-reset.json"),
                server_reset=reset_receipt,
                fallback_attempts=int(getattr(adapter, "fallback_attempts", 0)),
                fallback_calls=int(getattr(adapter, "fallback_calls", 0)))
            if release_error:
                report["release_error"] = release_error
            director.save_json(run_dir / "report.json", report, exclusive=False)
            director.save_json(run_dir / "session-summary.json", {**config,
                "report": str(run_dir / "report.json"), "stop_reason": report.get("stop_reason"),
                "actions_sent": report.get("actions_sent"), "actions_uncertain": report.get("actions_uncertain"),
                "fallback_attempts": report["fallback_attempts"], "fallback_calls": report["fallback_calls"],
                "inputs_released_at_stop": report["inputs_released_at_stop"], "success_verified": False})
        return run_dir / "report.json"
    except BaseException as exc:
        director.save_json(run_dir / "session-failure.json", {"session_id": run_id,
            "error_type": type(exc).__name__, "success_verified": False,
            "inputs_released_at_stop": not driver.held if driver else None,
            "input_state": "unknown_until_receipt_review" if driver and driver.held else "released_or_not_started",
            "release_error": release_error})
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run_session", help="run in development mode without authorization files")
    r.add_argument("--task", required=False)
    r.add_argument("--task-file", type=Path, help="UTF-8 file containing the task text")
    r.add_argument("--context-file", "--system-context-file", dest="main_system_context_file", type=Path,
                   help="UTF-8 file added to the main model system context")
    r.add_argument("--pid", type=int, required=True)
    r.add_argument("--hwnd", type=int, required=True)
    for name, url, model, protocol, timeout in (
        ("main", "http://127.0.0.1:3425/v1", "group/deepseek-v4.1-flash-1017", "tools", 45),
        ("movement", "http://127.0.0.1:18101/v1", "Lumine2", "lumine2_movement", 15),
        ("fallback", None, None, "tools", 12)):
        r.add_argument(f"--{name}-config", type=Path, help="optional DPAPI provider settings")
        r.add_argument(f"--{name}-base-url", help=f"API endpoint (default: {url})")
        r.add_argument(f"--{name}-model", help=f"model ID (default: {model})")
        r.add_argument(f"--{name}-protocol", choices=PROTOCOLS, default=protocol)
        r.add_argument(f"--{name}-timeout", type=float, default=timeout)
        r.add_argument(f"--{name}-key-env", help="name of an environment variable containing the key")
        r.add_argument(f"--{name}-no-key", action="store_true", help="force no credential for this route")
    r.add_argument("--max-decisions", type=int, default=80)
    r.add_argument("--max-seconds", type=float, default=900)
    r.add_argument("--max-movement-idle-actions", type=int, default=3,
                   help="consecutive empty Lumine2 batches before handoff (1-10; fresh frames, no input)")
    r.add_argument("--max-observation-age", type=float, default=0,
                   help="0 disables observation age cutoff; positive seconds enables it")
    r.add_argument("--focus-once", action="store_true", help="request foreground once; never refocus after loss")
    r.add_argument("--no-native-capture", dest="native_capture", action="store_false", default=True,
                   help="disable native up-to-2560x1440 capture on main loop")
    r.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    r.add_argument("--check-config", action="store_true", help="validate public configuration without game/model access")
    return p


def main(argv=None):
    a = vars(parser().parse_args(argv))
    a.pop("command")
    try:
        task_arg = a.pop("task")
        task_file = a.pop("task_file")
        context_file = a.pop("main_system_context_file")
        file_task = task_file.read_text(encoding="utf-8") if task_file else None
        if task_arg and file_task is not None:
            raise SessionError("provide either --task or --task-file, not both")
        a["task"] = file_task if file_task is not None else task_arg
        if not isinstance(a["task"], str) or not a["task"].strip():
            raise SessionError("nonempty --task or --task-file is required")
        a["main_system_context"] = context_file.read_text(encoding="utf-8") if context_file else ""
        routes = {}
        defaults = {"main": ("http://127.0.0.1:3425/v1", "group/deepseek-v4.1-flash-1017"),
                    "movement": ("http://127.0.0.1:18101/v1", "Lumine2"), "fallback": (None, None)}
        for name, (url, model) in defaults.items():
            config = a.pop(name + "_config")
            values = {k: a.pop(name + "_" + k) for k in
                      ("base_url", "model", "protocol", "timeout", "key_env", "no_key")}
            configured = name != "fallback" or config or values["base_url"] or values["model"]
            routes[name] = (_route(base_url=values["base_url"] or (url if not config else None),
                model=values["model"] or (model if not config else None), protocol=values["protocol"],
                timeout_s=values["timeout"], config=config, key_env=values["key_env"], no_key=values["no_key"])
                if configured else None)
        age = a.pop("max_observation_age")
        if age < 0 or not math.isfinite(age):
            raise SessionError("observation age must be 0 or positive finite seconds")
        a["max_observation_age_s"] = age or None
        GameTarget(a["pid"], a["hwnd"])
        _positive(a["max_seconds"], "max_seconds")
        if a["max_decisions"] < 1 or not a["task"].strip():
            raise SessionError("positive decision budget and nonempty task required")
        if type(a["max_movement_idle_actions"]) is not int or not 1 <= a["max_movement_idle_actions"] <= 10:
            raise SessionError("max_movement_idle_actions must be an integer in [1, 10]")
        if routes["fallback"] and routes["fallback"].protocol != routes["main"].protocol:
            raise SessionError("fallback protocol must match main protocol")
        if a.pop("check_config"):
            print(json.dumps({"mode": "development", "input_sent": False,
                "routes": {k: v.public() if v else None for k, v in routes.items()},
                "max_observation_age_s": a["max_observation_age_s"]}, ensure_ascii=False))
            return 0
        path = run_session(**a, main_route=routes["main"], movement_route=routes["movement"],
                           fallback_route=routes["fallback"])
        print(json.dumps({"report": str(path), "success_verified": False}, ensure_ascii=False))
        return 0
    except Exception as exc:
        # Provider bodies and credential-bearing errors never reach the console.
        print(json.dumps({"error": type(exc).__name__, "inspect_session_receipts": True}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
