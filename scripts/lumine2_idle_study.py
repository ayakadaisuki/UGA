"""Controlled, local-only replay experiments for native Lumine2 idle batches.

No game window, OS input, cloud API, server configuration or model weights are used
or modified. The dedicated local SASH server must be idle and have MAX_LEN 32768.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
import json
import random
import statistics
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIVE = ROOT / "artifacts/lumine2-live/api-kxsy155w"
DEFAULT_NATIVE = ROOT / "artifacts/lumine2-native-unrestricted-20261212/run-02/native-client-run.jsonl"
DEFAULT_SERVER_LOG = ROOT / "artifacts/lead-live-20261215/stock-server.jsonl"
ACTION_START = "<|action_start|>"
ACTION_SEP = "<|action_sep|>"
ACTION_END = "<|action_end|>"
MOVE_KEYS = {"w", "a", "s", "d"}
CONDITIONS = ("baseline", "hintless", "guided", "action_only")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def decode_kind(raw: str) -> str:
    """Classify a complete native reply without counting slot frequency."""
    if not isinstance(raw, str) or ACTION_START not in raw or ACTION_END not in raw:
        return "invalid"
    block = raw.split(ACTION_START, 1)[1].split(ACTION_END, 1)[0]
    parts = block.split(ACTION_SEP)
    if not parts:
        return "invalid"
    head = parts[0].split()
    if len(head) < 3:
        return "invalid"
    try:
        camera = any(int(value) != 0 for value in head[:3])
    except ValueError:
        return "invalid"
    keys = {key.casefold() for slot in parts[1:] for key in slot.split()}
    if keys & MOVE_KEYS:
        return "movement"
    if keys:
        return "other"
    return "camera_only" if camera else "empty"


def sample_from_row(row: dict, *, user_text: str = "", label: str = "") -> dict:
    system = row.get("system_message")
    frame = row.get("processed_frame")
    if not isinstance(system, dict) or not isinstance(system.get("content"), str):
        raise ValueError("sample has no recorded native system prompt")
    if not isinstance(frame, str) or not frame.startswith("/9j/"):
        raise ValueError("sample has no logged JPEG frame")
    return {
        "label": label or str(row.get("observation_index", "unknown")),
        "source_instruction": str(row.get("instruction", "")),
        "user_text": user_text,
        "system_message": copy.deepcopy(system),
        "image_base64": frame,
        "image_sha256": hashlib.sha256(frame.encode("ascii")).hexdigest(),
    }


def live_seed_samples(run_dir: Path) -> list[dict]:
    """Get the first exact Lumine2 observation from each archived delegation."""
    events_path = run_dir / "events.jsonl"
    requests = [row for row in read_jsonl(events_path)
                if row.get("event") == "request" and row.get("model_source") == "lumine2"]
    first_by_log = {}
    for row in requests:
        path = Path(row["log"])
        first_by_log.setdefault(path, row)
    result = []
    for path, event in sorted(first_by_log.items(), key=lambda item: item[1].get("request_started_at_unix", 0)):
        candidates = [row for row in read_jsonl(path)
                      if row.get("observation_index") == event.get("observation_index")]
        if len(candidates) != 1:
            raise ValueError(f"expected one logged frame for {path.name}/{event.get('observation_index')}")
        row = candidates[0]
        result.append(sample_from_row(row, user_text=event.get("user_text", ""), label=path.stem))
    if not result:
        raise ValueError(f"no Lumine2 request records under {run_dir}")
    return result


def load_sequence(path: Path, count: int) -> list[dict]:
    result = []
    for row in read_jsonl(path):
        if row.get("inference_status") != "completed":
            continue
        result.append(sample_from_row(row, label=f"{path.parent.name}:{row['observation_index']}"))
        if len(result) >= count:
            break
    if len(result) != count:
        raise ValueError(f"requested {count} completed frames, found {len(result)}")
    return result


def make_messages(sample: dict, condition: str) -> list[dict]:
    system = copy.deepcopy(sample["system_message"])
    user_text = sample.get("user_text", "")
    if condition == "hintless":
        user_text = ""
    elif condition == "guided":
        guidance = "结合当前画面、任务标记和总体目标选择下一步；若需要停留，请依据画面中的等待、观察或交互状态判断。"
        user_text = (user_text + "\n" if user_text else "") + guidance
    elif condition not in ("baseline", "action_only"):
        raise ValueError(f"unknown replay condition: {condition}")
    content = []
    if user_text:
        content.append({"type": "text", "text": user_text})
    content.append({"type": "image_url", "image_url": "data:image/jpeg;base64," + sample["image_base64"]})
    return [system, {"role": "user", "content": content}]


def build_body(sample: dict, condition: str, *, observation_index: int = 0) -> bytes:
    messages = make_messages(sample, condition)
    messages[-1]["observation_index"] = observation_index
    body = {"model": "Lumine2", "messages": messages, "max_tokens": 512,
            "stream": False, "include_reasoning_context": True}
    if condition == "action_only":
        body["action_only"] = True
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class LocalSash:
    def __init__(self, port: int, expected_max_len: int, server_log: Path):
        self.port = port
        self.expected_max_len = expected_max_len
        self.server_log = server_log
        self.conn = HTTPConnection("127.0.0.1", port, timeout=90)

    def call(self, path: str, body: bytes | None = None, request_id: str | None = None) -> dict:
        headers = {"Content-Type": "application/json"}
        if request_id:
            headers["X-Evaluation-Request-Id"] = request_id
        self.conn.request("GET" if path == "/health" else "POST", path, body, headers)
        response = self.conn.getresponse()
        payload = response.read()
        if response.status != 200:
            raise RuntimeError(f"local {path} returned HTTP {response.status}")
        return json.loads(payload)

    def verify_idle(self):
        health = self.call("/health")
        if health.get("status") != "ok" or health.get("busy"):
            raise RuntimeError("dedicated SASH server must be healthy and idle")
        if health.get("max_len") != self.expected_max_len:
            raise RuntimeError("dedicated SASH MAX_LEN differs from the recorded experiment setting")
        return health

    def reset(self):
        response = self.call("/reset")
        if response.get("status") != "ok" or response.get("cached_turns") or response.get("kv_seq"):
            raise RuntimeError("local SASH did not confirm a clean reset")

    def infer(self, sample: dict, condition: str, observation_index: int = 0) -> dict:
        request_id = uuid.uuid4().hex
        body = build_body(sample, condition, observation_index=observation_index)
        started = time.perf_counter()
        reply = self.call("/v1/chat/completions", body, request_id)
        duration = time.perf_counter() - started
        raw = reply["choices"][0]["message"]["content"]
        return {"request_id": request_id, "sample": sample["label"],
                "image_sha256": sample["image_sha256"], "condition": condition,
                "roundtrip_s": duration, "kind": decode_kind(raw), "raw_output": raw,
                "body_sha256": hashlib.sha256(body).hexdigest()}

    def close(self):
        self.conn.close()


def run_factorial(server: LocalSash, samples: list[dict], repeats: int, rng_seed: int) -> list[dict]:
    rng = random.Random(rng_seed)
    output = []
    for repeat in range(repeats):
        for sample in samples:
            order = list(CONDITIONS)
            rng.shuffle(order)
            for condition in order:
                server.reset()
                result = server.infer(sample, condition)
                result.update(block="cold_same_frame", repeat=repeat)
                output.append(result)
    return output


def run_history_pair(server: LocalSash, samples: list[dict]) -> list[dict]:
    output = []
    for mode in ("retained", "reset_each_frame"):
        server.reset()
        for index, sample in enumerate(samples):
            if mode == "reset_each_frame" and index:
                server.reset()
            result = server.infer(sample, "baseline", observation_index=index)
            result.update(block="same_sequence_history", history_mode=mode, repeat=0)
            output.append(result)
    return output


def summarize(results: list[dict]) -> list[dict]:
    grouped = {}
    for item in results:
        key = (item["block"], item.get("history_mode", item.get("condition")), item.get("repeat", 0))
        grouped.setdefault(key, []).append(item)
    summary = []
    for (block, condition, repeat), items in sorted(grouped.items()):
        kinds = {kind: sum(row["kind"] == kind for row in items)
                 for kind in ("empty", "camera_only", "movement", "other", "invalid")}
        summary.append({"block": block, "condition": condition, "repeat": repeat,
                        "n": len(items), "kinds": kinds,
                        "nonempty_rate": round(1 - kinds["empty"] / max(1, len(items)), 4),
                        "movement_rate": round(kinds["movement"] / max(1, len(items)), 4),
                        "median_roundtrip_s": round(statistics.median(r["roundtrip_s"] for r in items), 4)})
    return summary


def match_server_log(results: list[dict], server_log: Path) -> None:
    wanted = {row["request_id"]: row for row in results}
    for record in read_jsonl(server_log):
        target = wanted.get(record.get("request_id"))
        if target is not None and record.get("event") == "request":
            target["server"] = {key: record.get(key) for key in (
                "generated_token_ids", "n_history", "n_prefill_tok", "n_image_tok",
                "kv_before", "kv_after", "n_cached", "steps_since_thinking",
                "reasoning", "action_only_requested", "action_only_effective",
                "decoder_guard", "finish_reason", "cycle_reset", "error")}
    missing = [row["request_id"] for row in results if "server" not in row]
    if missing:
        raise RuntimeError(f"{len(missing)} local request(s) missing from the configured SASH log")


def run(port: int, max_len: int, live_dir: Path, native_file: Path,
        server_log: Path, output_path: Path, n_live: int, n_native: int,
        repeats: int, sequence_count: int, rng_seed: int) -> dict:
    server = LocalSash(port, max_len, server_log)
    start = datetime.now(timezone.utc).isoformat()
    results = []
    try:
        health = server.verify_idle()
        if not (server_log.exists() and live_dir.exists() and native_file.exists()):
            raise FileNotFoundError("live records, native records and SASH log are all required")
        live = live_seed_samples(live_dir)[:n_live]
        native = load_sequence(native_file, max(n_native, sequence_count))
        seeds = live + native[:n_native]
        results.extend(run_factorial(server, seeds, repeats, rng_seed))
        results.extend(run_history_pair(server, native[:sequence_count]))
        match_server_log(results, server_log)
        server.reset()
        final_health = server.call("/health")
        if final_health.get("busy"):
            raise RuntimeError("dedicated SASH server remained busy after the local replay")
    finally:
        server.close()
    document = {
        "schema": "lumine2_idle_study_v1",
        "started_at_utc": start,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "local saved-frame replay; no game input or external API",
        "server": {key: health.get(key) for key in (
            "engine", "max_len", "reasoning", "action_temperature", "action_top_p",
            "force_thinking_steps", "action_only_supported")},
        "sources": {"live_dir": str(live_dir), "native_file": str(native_file),
                    "server_log": str(server_log)},
        "settings": {"seed": rng_seed, "repeats": repeats, "n_live": len(live),
                     "n_native_factorial": min(n_native, len(native)),
                     "history_frames": sequence_count},
        "summary": summarize(results),
        "results": results,
        "limitations": [
            "SASH sampling has no captured/restored RNG seed, so repeated outputs are stochastic.",
            "The live cold-frame set contains only the first saved observation from each of five directives.",
            "Saved-frame replay cannot reproduce player movement or the 200 ms native action/inference overlap.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18101)
    parser.add_argument("--max-len", type=int, default=32768)
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE)
    parser.add_argument("--native-file", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--server-log", type=Path, default=DEFAULT_SERVER_LOG)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/lumine2-idle-20261215/study.json")
    parser.add_argument("--n-live", type=int, default=5)
    parser.add_argument("--n-native", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sequence-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args(argv)
    result = run(args.port, args.max_len, args.live_dir, args.native_file,
                 args.server_log, args.output, args.n_live, args.n_native,
                 args.repeats, args.sequence_count, args.seed)
    print(json.dumps({"output": str(args.output), "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
