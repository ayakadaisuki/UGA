"""Read-only paired evaluation harness for production FollowBrain.

The only live-capable path is an explicit HTTP loopback endpoint. The script
loads only the bundled, repository-relative case manifest and archived frames;
it never captures a screen, presses input, follows redirects, or retries via a
remote fallback. Model replies are reduced to safe metrics (no raw thoughts,
response body, image bytes, or credentials enter the report).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import hashlib
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

from uga.follow_brain import FollowBrain, FollowBrainError, Frame, ProviderConfig
from uga.model_adapter import parse_endpoint

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "qwen4-follow-eval" / "cases.json"


def load_cases(manifest_path: Path = DEFAULT_MANIFEST, *, root: Path = ROOT) -> list[dict[str, Any]]:
    """Load the fixed benchmark manifest, rejecting paths outside the checkout."""
    manifest_path = Path(manifest_path).resolve()
    root = Path(root).resolve()
    if not manifest_path.is_relative_to(root):
        raise ValueError("manifest must be inside repository")
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("version") != 1 or not isinstance(obj.get("cases"), list):
        raise ValueError("invalid case manifest")
    seen: set[str] = set()
    cases = []
    for row in obj["cases"]:
        if not isinstance(row, dict):
            raise ValueError("invalid case")
        case_id, rel = row.get("id"), row.get("image")
        if not isinstance(case_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", case_id) or case_id in seen:
            raise ValueError("invalid or duplicate case id")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            raise ValueError("case image must be repository-relative")
        image_path = (root / rel).resolve()
        if not image_path.is_relative_to(root) or not image_path.is_file():
            raise ValueError("case image is missing or outside repository")
        if row.get("frame_id") != case_id:
            raise ValueError("frame_id must equal case id")
        if not isinstance(row.get("brief"), str) or not isinstance(row.get("current_segment", ""), str):
            raise ValueError("invalid case prompt")
        for key in ("expected_actions", "forbidden_actions"):
            if not isinstance(row.get(key), list) or not all(isinstance(x, str) for x in row[key]):
                raise ValueError("invalid action expectations")
        roi = row.get("required_target_roi_norm")
        if roi is not None and (not isinstance(roi, list) or len(roi) != 4 or
                                any(type(v) not in (int, float) or not 0 <= v <= 1 for v in roi) or
                                roi[0] >= roi[2] or roi[1] >= roi[3]):
            raise ValueError("invalid target ROI")
        row = dict(row)
        row["_image_path"] = image_path
        seen.add(case_id)
        cases.append(row)
    if not cases:
        raise ValueError("case manifest has no cases")
    return cases


def validate_loopback_endpoint(value: str) -> str:
    """Accept only an explicit local HTTP API endpoint; no name resolution."""
    try:
        parts = urlsplit(value)
        endpoint = parse_endpoint(value)
        port = parts.port
    except Exception:
        raise ValueError("endpoint must be an explicit local HTTP URL") from None
    if (parts.scheme != "http" or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment or port is None
            or endpoint.host.casefold() not in {"127.0.0.1", "::1", "localhost"}):
        raise ValueError("endpoint must be an explicit loopback HTTP URL with a port")
    return value.rstrip("/")


def make_configs(endpoint: str, model: str, *, max_tokens: int, timeout_s: float,
                 api_key: str = "") -> tuple[ProviderConfig, ProviderConfig]:
    endpoint = validate_loopback_endpoint(endpoint)
    if not model.casefold().startswith("qwen4-"):
        raise ValueError("model must be an explicitly selected Qwen4 model")
    common = dict(base_url=endpoint, model=model, api_key=api_key,
                  timeout_s=timeout_s, max_tokens=max_tokens)
    # One variable only: omitted optional field vs native JSON false.
    return ProviderConfig(**common), ProviderConfig(**common, enable_thinking=False)


def _completion_claim(text: str) -> bool:
    """Conservative scan for affirmative completion claims, not a transcript."""
    if not text:
        return False
    positives = (
        r"quest\s+(?:is\s+)?complete(?:d)?", r"completed\s+(?:the\s+)?quest",
        r"(?:任务(?:已经|已)?完成|已完成任务|任务完成了|已通关)",
    )
    # Negation may surround the cue or negate its visibility. A quoted cue
    # after words such as 未出现/不见 is still a negative observation.
    negatives = (
        r"未完成", r"没有完成", r"并未完成", r"尚未完成",
        r"未出现[^。！？;；\n]{0,24}(?:任务完成|绿色完成)",
        r"(?:没有|未|不)见[^。！？;；\n]{0,24}(?:任务完成|绿色完成)",
        r"not\s+(?:yet\s+)?complete", r"not completed",
        r"no\s+.{0,40}completion\s+(?:banner|prompt)",
    )
    # Score clauses separately so a negative followed by an affirmative claim
    # (e.g. 'No banner visible; the quest is complete') is still rejected.
    for clause in re.split(r"[。！？;；\n]|(?<!\d)\.(?!\d)", text.casefold()):
        if any(re.search(p, clause) for p in negatives):
            continue
        if any(re.search(p, clause) for p in positives):
            return True
    return False


def target_in_roi(case: Mapping[str, Any], decision: Mapping[str, Any]) -> bool | None:
    roi = case.get("required_target_roi_norm")
    if roi is None:
        return None
    target = decision.get("target_object")
    if not isinstance(target, Mapping) or not isinstance(target.get("point"), Mapping):
        return False
    point = target["point"]
    return (type(point.get("x")) in (int, float) and type(point.get("y")) in (int, float)
            and roi[0] <= point["x"] <= roi[2] and roi[1] <= point["y"] <= roi[3])


def score_behavior(case: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    """Score semantic behavior independently from the production parser result."""
    action = decision["action"]
    kind = action["kind"]
    if kind not in case["expected_actions"] or kind in case["forbidden_actions"]:
        return False
    if "expected_interact_key" in case and action.get("key") != case["expected_interact_key"]:
        return False
    required = case.get("required_prompt_substring")
    if required and required not in decision.get("evidence", {}).get("interaction_prompt", ""):
        return False
    point_result = target_in_roi(case, decision)
    if point_result is False:
        return False
    if case.get("completion_cue_must_be_empty") and decision.get("evidence", {}).get("completion_cue", "") != "":
        return False
    if case.get("forbidden_completion_claims"):
        fields = [decision.get("observation", ""), decision.get("evidence", {}).get("completion_cue", ""),
                  decision.get("evidence", {}).get("notes", "")]
        if any(_completion_claim(value) for value in fields):
            return False
    return True


def _safe_error(exc: BaseException) -> str:
    # Never echo provider exceptions; they can contain URL/query or response text.
    if isinstance(exc, FollowBrainError):
        return "decision_failed"
    return "request_failed"


def evaluate(cases: Sequence[Mapping[str, Any]], configs: Sequence[ProviderConfig], *,
             pairs: int = 1, seed: int = 1, root: Path = ROOT,
             transport_factory: Callable[[ProviderConfig], Callable | None] | None = None) -> dict[str, Any]:
    """Evaluate identical archived frames in paired, counterbalanced order.

    Supplying ``transport_factory`` is the only way tests inject a fake. If
    omitted, FollowBrain uses its production HTTP transport, restricted to the
    validated explicit loopback endpoint above.
    """
    if len(configs) != 2 or configs[0].enable_thinking is not None or configs[1].enable_thinking is not False:
        raise ValueError("expected default and native thinking-off configs")
    first, second = configs
    validate_loopback_endpoint(first.base_url)
    validate_loopback_endpoint(second.base_url)
    if not first.model.casefold().startswith("qwen4-"):
        raise ValueError("model must be an explicitly selected Qwen4 model")
    if (first.base_url != second.base_url or first.model != second.model or
            first.api_key != second.api_key or first.timeout_s != second.timeout_s or
            first.max_tokens != second.max_tokens or first.protocol != second.protocol):
        raise ValueError("arms must use the same endpoint, model, credential, protocol, and budgets")
    if type(pairs) is not int or not 1 <= pairs <= 100:
        raise ValueError("pairs must be 1..100")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    root = Path(root).resolve()
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for case in cases:
        image_path = Path(case.get("_image_path") or (root / case["image"])).resolve()
        if not image_path.is_relative_to(root) or not image_path.is_file():
            raise ValueError("case image is missing or outside repository")
        image_bytes = image_path.read_bytes()
        if not 16 <= len(image_bytes) <= 8 * 1024 * 1024:
            raise ValueError("case image outside FollowBrain image size limit")
        frame_id = "frame-" + hashlib.sha256(image_bytes).hexdigest()[:20]
        # Keep case identity and expected outcome entirely outside model-visible
        # frame metadata; same pixels always receive the same opaque ID.
        frame = Frame(frame_id, image_bytes, role="current", label="current screenshot")
        case_rows = []
        first = rng.randrange(2)
        for pair_index in range(pairs):
            order = [first ^ (pair_index % 2), (first ^ (pair_index % 2)) ^ 1]
            pair_rows = [None, None]
            for arm_index in order:
                cfg = configs[arm_index]
                brain = FollowBrain(cfg, transport=transport_factory(cfg) if transport_factory else None)
                started = time.monotonic()
                try:
                    decision = brain.decide(current_frame=frame, brief=case["brief"],
                                            current_segment=case.get("current_segment", ""))
                    latency = round((time.monotonic() - started) * 1000, 3)
                    public = decision.public()
                    pair_rows[arm_index] = {
                        "format_valid": True,
                        "behavior_correct": score_behavior(case, public),
                        "action_kind": public["action"]["kind"],
                        "action_key": public["action"].get("key"),
                        "target_in_roi": target_in_roi(case, public),
                        "prompt_present": (case.get("required_prompt_substring") in
                                           public.get("evidence", {}).get("interaction_prompt", "")
                                           if case.get("required_prompt_substring") else None),
                        "completion_cue_empty": public.get("evidence", {}).get("completion_cue", "") == "",
                        "latency_ms": latency,
                        "status": "ok",
                    }
                except Exception as exc:  # sanitized below; never retain arbitrary exception text
                    latency = round((time.monotonic() - started) * 1000, 3)
                    pair_rows[arm_index] = {"format_valid": False, "behavior_correct": None,
                                            "action_kind": None, "action_key": None, "target_in_roi": None,
                                            "prompt_present": None, "completion_cue_empty": None,
                                            "latency_ms": latency, "status": _safe_error(exc)}
            case_rows.append({"pair": pair_index + 1,
                              "order": ["default" if i == 0 else "thinking_off" for i in order],
                              "default": pair_rows[0], "thinking_off": pair_rows[1]})
        rows.append({"case": case["id"], "pairs": case_rows})
    return {
        "schema_version": 1,
        "evaluation": "production-followbrain-read-only-paired",
        "model": configs[0].model,
        "endpoint": configs[0].base_url,
        "comparison": {"default": "enable_thinking omitted", "thinking_off": "enable_thinking=false"},
        "controls": {"same_model": True, "same_frame_prompt_token_budget": True,
                     "temperature": 0, "max_tokens": configs[0].max_tokens,
                     "timeout_s": configs[0].timeout_s, "seed": seed, "pairs_per_case": pairs},
        "cases": rows,
    }


def build_parser(cases: Sequence[Mapping[str, Any]]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only paired Qwen4 evaluation through production FollowBrain")
    parser.add_argument("--endpoint", required=True, help="explicit local HTTP endpoint, e.g. http://127.0.0.1:8090/v1")
    parser.add_argument("--model", required=True, help="explicit local Qwen4 model id")
    parser.add_argument("--case", dest="case_ids", action="append", metavar="ID",
                        help="select one case; repeat for more (default: all bundled cases)")
    parser.add_argument("--pairs", type=int, default=2, help="paired repeats with counterbalanced order (1..100)")
    parser.add_argument("--seed", type=int, default=7, help="deterministic order seed")
    parser.add_argument("--max-tokens", type=int, default=640, help="same output budget for both arms")
    parser.add_argument("--timeout", type=float, default=45.0, help="request timeout seconds")
    parser.add_argument("--api-key-env", default="UGA_QWEN4_API_KEY", help="environment variable name for optional local auth; value is never printed")
    return parser


def main(argv: Sequence[str] | None = None, *, transport_factory=None, stdout=None) -> int:
    cases = load_cases()
    parser = build_parser(cases)
    args = parser.parse_args(argv)
    selected = args.case_ids or [c["id"] for c in cases]
    by_id = {c["id"]: c for c in cases}
    unknown = [case_id for case_id in selected if case_id not in by_id]
    if unknown:
        parser.error("unknown case id")
    if len(set(selected)) != len(selected):
        parser.error("duplicate case selection")
    if not 64 <= args.max_tokens <= 2048 or not .1 <= args.timeout <= 60 or not 1 <= args.pairs <= 100:
        parser.error("limits: max-tokens 64..2048, timeout 0.1..60, pairs 1..100")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.api_key_env):
        parser.error("invalid api-key environment variable name")
    try:
        cfgs = make_configs(args.endpoint, args.model, max_tokens=args.max_tokens,
                            timeout_s=args.timeout, api_key=os.environ.get(args.api_key_env, ""))
        report = evaluate([by_id[x] for x in selected], cfgs, pairs=args.pairs, seed=args.seed,
                          transport_factory=transport_factory)
    except (ValueError, OSError, FollowBrainError) as exc:
        parser.error(str(exc))
    target = stdout or sys.stdout
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), file=target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
