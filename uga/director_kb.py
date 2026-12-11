"""Read-only, standard-library retrieval for the temporary director knowledge base.

``root`` always means the project directory, never the knowledge-base directory.
Only the two prebuilt JSONL files in data/temporary-kb are opened at runtime.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from typing import Iterable
import unicodedata

KB_RELATIVE = Path("data") / "temporary-kb"
DATA_FILES = ("entries.jsonl", "source-documents.jsonl")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-z0-9_]+")


def _normalize(text: object) -> str:
    return unicodedata.normalize("NFKC", str(text)).casefold().strip()


def _tokens(text: str) -> set[str]:
    text = _normalize(text)
    result = set(_WORD.findall(text))
    for match in _CJK.finditer(text):
        chars = match.group()
        if len(chars) == 1:
            result.add(chars)
        result.update(chars[i:i + 2] for i in range(len(chars) - 1))
    return result


def _text(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(_text(item) for item in value)
    if isinstance(value, dict):
        return " ".join(_text(item) for item in value.values())
    return str(value) if value is not None else ""


def _rows(root: Path | None) -> list[dict]:
    project_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    result: list[dict] = []
    seen: set[str] = set()
    for name in DATA_FILES:
        path = project_root / KB_RELATIVE / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                    continue
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                result.append(row)
    return result


def _public(row: dict, query_tokens: set[str] | None = None) -> dict:
    result = {key: value for key, value in row.items() if not key.startswith("_")}
    content = row.get("_search_text", "")
    if isinstance(content, str) and content:
        # Return a bounded excerpt with real source line numbers; do not expose an
        # entire long report as if it were a verified lesson.
        numbered = list(enumerate(content.splitlines(), 1))
        if query_tokens:
            numbered.sort(key=lambda pair: (-len(_tokens(pair[1]) & query_tokens), pair[0]))
        selected = sorted(numbered[:3])
        result["excerpt"] = "\n".join(f"L{number}: {line[:360]}" for number, line in selected)
    return result


def search(query: str, *, tags=(), limit=6, root: Path | None = None) -> list[dict]:
    """Rank lessons and source documents using keywords and Chinese bigrams.

    Tags are case-insensitive, exact, AND filters. Empty query is a tag/all-entry
    browse. No match returns []; query text is never interpreted as a file path.
    Historical/unverified records remain visibly labelled in every result.
    """
    if limit <= 0:
        return []
    requested = (tags,) if isinstance(tags, str) else tags
    required = {_normalize(tag) for tag in requested if _normalize(tag)}
    rows = [row for row in _rows(root)
            if required <= {_normalize(tag) for tag in row.get("tags", [])}]
    normalized_query = _normalize(query)
    features = _tokens(query)
    if normalized_query and not features:
        return []
    groups = []
    for row in rows:
        fields = (
            (_text([row.get("id"), row.get("summary"), row.get("title"), row.get("tags")]), 4.0),
            (_text([row.get("conditions"), row.get("action"), row.get("avoid"), row.get("category")]), 2.0),
            (_text([row.get("evidence"), row.get("path")]), 0.5),
            (_text(row.get("_search_text")), 0.65),
        )
        groups.append((row, [(text, _tokens(text), weight) for text, weight in fields]))
    frequencies: Counter = Counter()
    for _, fields in groups:
        frequencies.update(set().union(*(field[1] for field in fields)))
    ranked = []
    for row, fields in groups:
        score = 0.0
        if features:
            for text, tokens, weight in fields:
                overlap = tokens & features
                score += weight * sum(1 + math.log((1 + len(rows)) / (1 + frequencies[token]))
                                      for token in overlap) / max(1, len(features))
                if normalized_query in _normalize(text):
                    score += weight * 1.5
            if score == 0:
                continue
        # Prefer distilled guidance on ties, with stable IDs as final order.
        # Neither ordering nor date is evidence of current applicability.
        lesson = row.get("entry_type", "lesson") != "source_document"
        ranked.append((score, lesson, row))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]["id"]))
    results = []
    for score, _, row in ranked[:limit]:
        result = _public(row, features)
        result["score"] = round(score, 6)
        results.append(result)
    return results


def get(entry_id, *, root=None) -> dict | None:
    """Return one lesson/source by its stable ID; never follow evidence paths."""
    for row in _rows(root):
        if row["id"] == entry_id:
            return _public(row)
    return None


def _evidence_label(evidence: object) -> str:
    if isinstance(evidence, str):
        return evidence
    if not isinstance(evidence, dict):
        return _text(evidence)
    path = str(evidence.get("path", ""))
    start = evidence.get("line_start")
    end = evidence.get("line_end")
    if start:
        path += f":{start}"
        if end and end != start:
            path += f"–{end}"
    note = evidence.get("note", "")
    return path + (f"（{note}）" if note else "")


def render(entries: Iterable[dict], *, max_chars=10000) -> str:
    """Render bounded model context, retaining status, conditions and citations."""
    if max_chars <= 0:
        return ""
    blocks = ["临时知识库检索；记录只说明列明条件下的观察。source_document 仅编目，未逐项人工核实；历史经验须服从当前任务约束。"]
    for entry in entries:
        citation = "; ".join(_evidence_label(item) for item in entry.get("evidence", []))
        kind = entry.get("entry_type", "lesson")
        lines = [f"[{entry.get('id', '?')}] {kind} | {entry.get('status', 'unverified')} | {entry.get('category', '')}",
                 f"摘要：{entry.get('summary', '')}",
                 f"适用条件：{_text(entry.get('conditions', ''))}",
                 f"证据：{citation or '未提供'}",
                 f"建议动作：{_text(entry.get('action', ''))}",
                 f"避免：{_text(entry.get('avoid', ''))}",
                 f"标签：{', '.join(entry.get('tags', []))} | 置信度：{entry.get('confidence', 'unknown')} | 日期：{entry.get('date', '')}"]
        if entry.get("attribution"):
            lines.append(f"归因：{_text(entry['attribution'])}")
        if entry.get("excerpt"):
            lines.append(f"来源摘录（未独立核实）：\n{entry['excerpt']}")
        blocks.append("\n".join(lines))
    rendered = "\n\n".join(blocks)
    if len(rendered) <= max_chars:
        return rendered
    marker = "\n[达到上下文长度上限；其余记录未呈现]"
    if max_chars <= len(marker):
        return marker.strip()[:max_chars]
    return rendered[:max_chars - len(marker)] + marker


def main(argv=None) -> int:
    # Windows redirected stdout may otherwise use a legacy code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    find = subparsers.add_parser("search", help="检索 lessons 与来源文档")
    find.add_argument("--query", default="")
    find.add_argument("--tag", action="append", default=[])
    find.add_argument("--limit", type=int, default=6)
    find.add_argument("--max-chars", type=int, default=10000)
    find.add_argument("--root", type=Path, help="项目根目录")
    find.add_argument("--json", action="store_true")
    fetch = subparsers.add_parser("get", help="按 ID 读取条目或来源")
    fetch.add_argument("--id", required=True)
    fetch.add_argument("--root", type=Path, help="项目根目录")
    fetch.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "search":
        entries = search(args.query, tags=args.tag, limit=args.limit, root=args.root)
        print(json.dumps(entries, ensure_ascii=False, indent=2) if args.json
              else render(entries, max_chars=args.max_chars))
        return 0
    entry = get(args.id, root=args.root)
    if entry is None:
        print("null" if args.json else f"未找到条目：{args.id}")
        return 1
    print(json.dumps(entry, ensure_ascii=False, indent=2) if args.json else render([entry]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
