"""Run the user's single-model autonomous gameplay session with monitoring only."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uga import director
from uga.agent import run_agent
from uga.director_native import CONTROLLER_LEASE_PATH, _load_safety, _preflight
from uga.executor import Executor
from uga.model_adapter import OpenAICompatibleAdapter
from uga.native import NativeInput
from uga.session import new_run, read_frame
from uga.windows import WindowRef, WindowsDesktop

AUTHORIZATION = ROOT / "artifacts/director-20261208/local-movement-26/autonomy-authorization.json"
EXPECTED_SCOPE = "Full in-game control for video guide V1-030 and V1-031"
EXPECTED_ROUTE = {"base_url": "http://192.168.2.19:8090/v1",
                  "model": "Qwen4-35B-A3B-OBLITERATED"}
GAME_GOAL = (
    "Follow the video-derived攻略 V1-030 and V1-031 in Genshin Impact. "
    "From the current position, find the route via the left stone stairs/tree-root side "
    "to the upper stone corridor and the blue-grass platform by the gold-trimmed door. "
    "Reach the first original star-shaped mirror, interact with it, then direct the "
    "white beam from the lower column to the blue-white crystal in the pointed tower "
    "window. You control the in-game character and interface through the available UGA "
    "gameplay tools. Choose actions yourself from each current screenshot; no lead "
    "approval or second review model is involved. Stop when the beam is visibly refracted, "
    "the game reports completion, or the current state prevents further control."
)
MAX_OBSERVATION_AGE = 20.0


class SessionError(RuntimeError):
    pass


def _load_authorization() -> tuple[bytes, dict, str]:
    if AUTHORIZATION.is_symlink() or not AUTHORIZATION.is_file():
        raise SessionError("user authorization file is missing or linked")
    payload = AUTHORIZATION.read_bytes()
    if len(payload) > 128_000:
        raise SessionError("authorization file exceeds size limit")
    try:
        auth = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, ValueError, RecursionError):
        raise SessionError("authorization file is invalid") from None
    if type(auth) is not dict:
        raise SessionError("authorization object required")
    if (auth.get("version") != 1 or auth.get("user_authorized") is not True or
            auth.get("enabled") is not True or auth.get("lead_approval_required") is not False or
            auth.get("scope") != EXPECTED_SCOPE or auth.get("task") != GAME_GOAL or
            auth.get("model_route") != EXPECTED_ROUTE):
        raise SessionError("active user authorization does not match this session")
    authorization_id = auth.get("authorization_id")
    if (type(authorization_id) is not str or len(authorization_id) != 32 or
            any(char not in "0123456789abcdef" for char in authorization_id)):
        raise SessionError("authorization ID is invalid")
    target = auth.get("target")
    if (type(target) is not dict or set(target) != {"pid", "hwnd"} or
            type(target.get("pid")) is not int or type(target.get("hwnd")) is not int):
        raise SessionError("authorized game target is invalid")
    try:
        start = datetime.fromisoformat(auth["authorized_at"]).timestamp()
        expiry = datetime.fromisoformat(auth["expires_at"]).timestamp()
    except (KeyError, TypeError, ValueError, OverflowError):
        raise SessionError("authorization time window is invalid") from None
    if not start <= time.time() <= expiry or expiry - start > 4 * 60 * 60:
        raise SessionError("user authorization has expired or is not yet active")
    if type(auth.get("max_decisions")) is not int or not 1 <= auth["max_decisions"] <= 200:
        raise SessionError("authorized decision budget is invalid")
    if type(auth.get("max_seconds")) is not int or not 1 <= auth["max_seconds"] <= 1800:
        raise SessionError("authorized runtime budget is invalid")
    if auth.get("output_root") != "artifacts/director-20261208/local-movement-26/autonomous-agent":
        raise SessionError("authorized evidence directory is invalid")
    digest = hashlib.sha256(payload).hexdigest()
    return payload, auth, digest


def _make_guard(driver, safety, auth_hash: str):
    def guard():
        current_bytes, current, current_hash = _load_authorization()
        if current_hash != auth_hash:
            raise SessionError("authorization changed or was revoked during execution")
        if current.get("enabled") is not True:
            raise SessionError("user authorization was revoked")
        if driver.stop_requested():
            from uga.movement import InputRefused, MoveStatus
            raise InputRefused(MoveStatus.CANCELLED)
        if not driver.is_target_active():
            from uga.movement import InputRefused, MoveStatus
            raise InputRefused(MoveStatus.TARGET_INACTIVE)
        _preflight(safety)
    return guard


def run_authorized_session() -> Path:
    payload, auth, auth_hash = _load_authorization()
    target = WindowRef(auth["target"]["pid"], auth["target"]["hwnd"])
    route = auth["model_route"]
    adapter = OpenAICompatibleAdapter(route["base_url"], route["model"], protocol="tools", timeout_s=45)
    out_root = (ROOT / auth["output_root"]).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = new_run(out_root, "single-model-gameplay")
    run_id = uuid.uuid4().hex
    authorization_record = run_dir / "authorization.json"
    with authorization_record.open("x", encoding="utf-8") as stream:
        json.dump({"authorization_id": auth["authorization_id"], "authorization_sha256": auth_hash,
                   "scope": auth["scope"], "target": auth["target"], "model_route": route,
                   "lead_approval_used": False, "decision_budget": auth["max_decisions"],
                   "runtime_budget_seconds": auth["max_seconds"], "user_authorized": True},
                  stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    director.assert_unblocked()
    consumed_root = director.OWNERSHIP_BLOCK.parent / "consumed-autonomy"
    if consumed_root.exists() and consumed_root.is_symlink():
        raise SessionError("autonomous consumption ledger must not be linked")
    consumed_root.mkdir(parents=True, exist_ok=True)
    consumed_path = consumed_root / (auth["authorization_id"] + ".json")
    director.save_json(consumed_path, {"authorization_id": auth["authorization_id"],
        "authorization_sha256": auth_hash, "session_id": run_id,
        "reserved_at": director.now(), "input_sent": False, "no_replay": True})
    marker = director.OWNERSHIP_BLOCK
    director.save_json(marker, {"proposal_id": run_id, "session_id": run_id,
        "authorization_id": auth["authorization_id"], "authorization_sha256": auth_hash,
        "target": auth["target"], "started_at": director.now(),
        "status": "user-authorized-single-model-session-active-or-unknown",
        "lead_approval_used": False, "further_input_blocked_until_terminal": True})

    desktop = driver = None
    report = None
    bgi_start = None
    marker_cleared = False
    safety = _load_safety()
    try:
        with safety.ControllerLease(CONTROLLER_LEASE_PATH, "uga-single-model-autonomous-agent"):
            bgi_start = _preflight(safety)
            desktop = WindowsDesktop()
            visible = [window for window in desktop.windows() if window.ref == target and
                       window.title.strip() in ("原神", "Genshin Impact")]
            if not visible:
                raise SessionError("authorized PID/HWND is not the visible Genshin client")
            driver = NativeInput(target, desktop)
            if not driver.is_target_active():
                raise SessionError("authorized game is not foreground; no automatic focus change")
            guard = _make_guard(driver, safety, auth_hash)
            executor = Executor(driver=driver, capture=lambda: None, guard=guard)
            events_path = run_dir / "monitor.jsonl"
            with events_path.open("x", encoding="utf-8") as event_stream:
                def monitor(event):
                    if event.get("event") in {"decision", "post_action_observation", "tool_rejected",
                                                "stale_decision_discarded", "stop_requested",
                                                "input_guard_refused", "stopped_by_guard"}:
                        event_stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                        event_stream.flush()
                report = run_agent(target, run_dir, executor=executor, adapter=adapter,
                    goal=GAME_GOAL, max_steps=auth["max_decisions"], seconds=auth["max_seconds"],
                    execute=True, capture=read_frame, max_observation_age_s=MAX_OBSERVATION_AGE,
                    on_event=monitor)
            released = not driver.held and not report.get("release_error")
            report["authorization_id"] = auth["authorization_id"]
            report["authorization_sha256"] = auth_hash
            report["lead_approval_used"] = False
            report["controller_lease_used"] = True
            report["bgi_handoff_at_start"] = bgi_start
            report["inputs_released_at_stop"] = released
            report["success_verified"] = False
            report_path = run_dir / "report.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               allow_nan=False) + "\n", encoding="utf-8")
            if (released and report.get("actions_uncertain", 0) == 0 and
                    report.get("stop_reason") in {"model_requested_stop_unverified", "step_budget", "time_budget",
                                                  "no_progress_tool_streak"}):
                current_marker = director.load_json(marker)
                expected = director.ROOT / "artifacts/director-runtime/ownership-block.json"
                if (marker.is_symlink() or marker.resolve() != expected.resolve() or
                        current_marker.get("session_id") != run_id or
                        current_marker.get("authorization_id") != auth["authorization_id"]):
                    raise SessionError("ownership marker changed; leave it for inspection")
                marker.unlink()
                marker_cleared = True
            summary = {"session_id": run_id, "authorization_id": auth["authorization_id"],
                "authorization_sha256": auth_hash, "report": str(report_path),
                "ended_at": director.now(), "stop_reason": report.get("stop_reason"),
                "model_calls": report.get("model_calls"), "actions_sent": report.get("actions_sent"),
                "actions_uncertain": report.get("actions_uncertain"),
                "inputs_released_at_stop": released, "ownership_marker_cleared": marker_cleared,
                "success_verified": False, "lead_approval_used": False,
                "bgi_handoff_at_start": bgi_start}
            director.save_json(run_dir / "session-summary.json", summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            return report_path
    except BaseException as exc:
        if driver is not None:
            try:
                driver.release_all()
            except Exception:
                pass
        failure = {"session_id": run_id, "authorization_id": auth["authorization_id"],
                   "authorization_sha256": auth_hash, "ended_at": director.now(),
                   "error_type": type(exc).__name__, "retry_allowed": False,
                   "inputs_released_at_stop": (not driver.held if driver is not None else None),
                   "ownership_marker_cleared": False, "lead_approval_used": False,
                   "further_input_blocked": True}
        try:
            director.save_json(run_dir / "session-failure.json", failure)
        except Exception:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        run_authorized_session()
        return 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "retry_allowed": False,
                          "inspect_session_receipts": True}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
