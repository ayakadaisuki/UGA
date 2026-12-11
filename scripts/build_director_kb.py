"""Build a local document catalogue; preserve explicitly curated lessons.

Reads only project-owned docs/**/*.md, root UGA*.md / release notes and
artifacts/**/*.md. No network, model invocation or desktop APIs are imported.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

EXCLUDED = frozenset({
    ".private", "private", ".git", ".venv", "venv", "env", "envs",
    "virtualenv", "site-packages", "node_modules", "models", "model",
    "references", "vendor", "vendors", "third-party", "third_party",
    "thirdparty", "external", "credentials", "secrets", "__pycache__",
})
KB_RELATIVE = Path("data") / "temporary-kb"
REQUIRED = frozenset({"id", "category", "tags", "status", "summary", "conditions",
                      "action", "avoid", "evidence", "confidence", "date"})
STATUSES = frozenset({"verified_success", "verified_failure", "unverified", "historical"})
TAG_RULES = {
    "navigation": ("寻路", "导航", "路线", "navigation", "走动", "跟跑"),
    "bridge": ("桥", "bridge", "破洞"),
    "camera": ("镜头", "camera", "取景", "转镜"),
    "bgi": ("bgi", "bettergi", "战斗", "交接", "自动剧情"),
    "teleport": ("传送", "锚点", "teleport", "错层"),
    "puzzle": ("解谜", "灯晶", "晶矿", "折光", "机关"),
    "ui": ("ui", "菜单", "弹窗", "popup", "月卡", "选项"),
    "performance": ("性能", "hz", "延迟", "推理", "benchmark", "bench-"),
    "hallucination": ("幻觉", "虚构", "编造", "漂移", "误判"),
    "attribution": ("归因", "辅助", "核验", "证据", "实测", "审计"),
}


def _blocked(name: str) -> bool:
    lowered = name.casefold()
    return lowered in EXCLUDED or lowered.startswith(".") or lowered.endswith("-venv")


def _reparse(path: Path) -> bool:
    metadata = path.lstat()
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def discover(root: Path) -> list[Path]:
    """Walk only the allowlisted roots, pruning excluded names before entry."""
    paths = []
    for name in ("docs", "artifacts"):
        base = root / name
        if not base.is_dir() or _reparse(base):
            continue
        for current, directories, files in os.walk(base, followlinks=False):
            directories[:] = sorted(directory for directory in directories
                                    if not _blocked(directory)
                                    and not _reparse(Path(current) / directory))
            for filename in sorted(files):
                if filename.casefold().endswith(".md") and not _blocked(filename):
                    path = Path(current) / filename
                    if not _reparse(path):
                        paths.append(path)
    for path in root.iterdir():
        # Other root files (including private/config files) are never opened.
        name = path.name
        if not name.casefold().endswith(".md") or _blocked(name):
            continue
        lower = name.casefold()
        if (name.startswith("UGA") or "发行说明" in name or "发布说明" in name
                or "release" in lower or lower.startswith("changelog")):
            if path.is_file() and not _reparse(path):
                paths.append(path)
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix().casefold())


def _read_lessons(kb: Path, root: Path) -> list[dict]:
    path = kb / "entries.jsonl"
    if not path.is_file():
        return []
    lessons = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or REQUIRED - row.keys():
            raise ValueError(f"entries.jsonl:{number}: missing required lesson fields")
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
            raise ValueError(f"entries.jsonl:{number}: missing/duplicate ID")
        seen.add(row["id"])
        if row["status"] not in STATUSES:
            raise ValueError(f"{row['id']}: invalid status")
        if not isinstance(row["tags"], list) or not all(isinstance(tag, str) for tag in row["tags"]):
            raise ValueError(f"{row['id']}: tags must be strings")
        if isinstance(row["confidence"], bool) or not isinstance(row["confidence"], (int, float)) or not 0 <= row["confidence"] <= 1:
            raise ValueError(f"{row['id']}: confidence must be in [0, 1]")
        if not row["evidence"]:
            raise ValueError(f"{row['id']}: evidence is required")
        for evidence in row["evidence"]:
            relative = evidence.get("path", "")
            posix = PurePosixPath(relative)
            if (not relative or "\\" in relative or ":" in relative or posix.is_absolute()
                    or ".." in posix.parts or any(_blocked(part) for part in posix.parts)):
                raise ValueError(f"{row['id']}: unsafe evidence path")
            target = root.joinpath(*posix.parts)
            # Check every ancestor for junctions/symlinks before following it.
            cursor = root
            for part in posix.parts:
                cursor = cursor / part
                if not cursor.exists() or _reparse(cursor):
                    raise ValueError(f"{row['id']}: missing/linked evidence {relative}")
            if not target.is_file():
                raise ValueError(f"{row['id']}: evidence is not a file {relative}")
            start, end = evidence.get("line_start"), evidence.get("line_end")
            if start is not None or end is not None:
                if (not isinstance(start, int) or isinstance(start, bool) or start < 1
                        or not isinstance(end, int) or isinstance(end, bool) or end < start):
                    raise ValueError(f"{row['id']}: invalid evidence lines")
                # Never read images or unknown files merely to validate lines.
                if target.suffix.casefold() not in {".md", ".txt", ".json", ".jsonl", ".log", ".py"}:
                    raise ValueError(f"{row['id']}: line references require text evidence")
                count = len(target.read_text(encoding="utf-8-sig").splitlines())
                if end > count:
                    raise ValueError(f"{row['id']}: evidence range exceeds {relative} ({count} lines)")
        lessons.append(row)
    return lessons


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(root: Path) -> dict:
    root = Path(root).resolve()
    kb = root / KB_RELATIVE
    # Complete discovery and validation before creating/updating generated files.
    documents = discover(root)
    lessons = _read_lessons(kb, root)
    citations = {}
    for lesson in lessons:
        for evidence in lesson["evidence"]:
            citations.setdefault(evidence["path"], []).append(lesson["id"])
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for path in documents:
        relative = path.relative_to(root).as_posix()
        payload = path.read_bytes()
        text = payload.decode("utf-8-sig", errors="replace")
        lines = text.splitlines()
        title = next((line.lstrip("# ") for line in lines if line.startswith("#")), path.stem)
        lowered = (relative + "\n" + text).casefold()
        tags = [tag for tag, words in TAG_RULES.items() if any(word in lowered for word in words)]
        extracted = sorted(set(citations.get(relative, [])))
        state = "partially_distilled" if extracted else "not_distilled"
        marker = "已提炼部分；未逐项人工核实" if extracted else "尚未提炼；仅索引未人工核实"
        source_group = relative.split("/", 1)[0] if "/" in relative else "root_reports"
        dates = re.findall(r"20\d{2}[-/]\d{2}[-/]\d{2}", text[:2500])
        rows.append({
            "id": "source-" + hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16],
            "entry_type": "source_document", "category": "source_document",
            "tags": ["source_document", *tags], "status": "unverified",
            "title": title, "summary": f"来源文档（{marker}）：{title}",
            "conditions": "仅供查阅原始记录；须核对日期、实际画面、执行者和当前任务约束。文内结论尚未在本知识库逐项人工核实。",
            "action": "查阅所引原文；按当前证据判断适用性，不把报告目标、旧状态或模型自述当成已完成事实。",
            "avoid": "不得把目录覆盖、全文关键词命中或部分提炼解释成全部人工核实；历史做法不得覆盖最新用户指令。",
            "evidence": [{"path": relative, "line_start": 1, "line_end": max(1, len(lines)), "note": "完整来源目录项，非事实逐条验收"}] if lines else [{"path": relative, "note": "空文档"}],
            "confidence": 0.25, "date": dates[0].replace("/", "-") if dates else None,
            "path": relative, "source_group": source_group,
            "directory": path.parent.relative_to(root).as_posix(),
            "review_status": "indexed_not_manually_verified", "distillation_status": state,
            "lesson_ids": extracted, "sha256": hashlib.sha256(payload).hexdigest(),
            "byte_count": len(payload), "line_count": len(lines),
            "modified_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "indexed_at": generated_at, "decoding_replacements": text.count("\ufffd"),
            "_search_text": text,
        })
    directories = {}
    for row in rows:
        directories.setdefault(row["directory"], []).append(row["path"])
    groups = Counter(row["source_group"] for row in rows)
    manifest = {
        "schema_version": 1, "generated_at": generated_at, "timezone": "UTC",
        "project_root_semantics": "root always denotes the project root; data lives in data/temporary-kb",
        "scope": ["docs/**/*.md", "root UGA*.md", "root release notes / 发行说明 / 发布说明 / CHANGELOG*.md", "artifacts/**/*.md"],
        "excluded_directory_names": sorted(EXCLUDED),
        "exclusions": "Hidden directories, model/venv/vendor/reference trees, and every symlink/junction are pruned. No .private or credentials are read; no desktop/network/model invocation.",
        "counts": {
            "discovered_documents": len(documents), "indexed_documents": len(rows),
            "by_source": dict(sorted(groups.items())), "indexed_directories": len(directories),
            "curated_lessons": len(lessons),
            "partially_distilled_documents": sum(bool(row["lesson_ids"]) for row in rows),
            "not_distilled_documents": sum(not row["lesson_ids"] for row in rows),
            "documents_fully_manually_verified": 0,
            "documents_indexed_not_manually_verified": len(rows),
            "lessons_by_status": dict(sorted(Counter(row["status"] for row in lessons).items())),
            "lessons_by_category": dict(sorted(Counter(row["category"] for row in lessons).items())),
        },
        "catalogue_coverage": {"numerator": len(rows), "denominator": len(documents), "ratio": len(rows) / len(documents) if documents else None},
        "review_state": "Full catalogue of discovered in-scope documents, with selected evidence-backed lessons. No claim of full manual verification or complete lesson extraction.",
        "verification_boundary": "verified_success/verified_failure concern the exact cited observation and actor, based on retained reports/screenshots. They do not certify autonomy, all raw logs, current safety, generic model quality or quest completion.",
        "snapshot_boundary": "Document hashes/mtime describe this build only; newer reports or live game state require rebuilding and fresh observation. This builder does not inspect the live task.",
        "source_documents": [{key: row[key] for key in ("id", "path", "sha256", "modified_at", "indexed_at", "review_status", "distillation_status", "lesson_ids")} for row in rows],
    }
    kb.mkdir(parents=True, exist_ok=True)
    (kb / "source-documents.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    _json(kb / "directory-index.json", {"schema_version": 1, "generated_at": generated_at,
                                      "directory_count": len(directories), "document_count": len(rows),
                                      "directories": [{"path": key, "document_count": len(value), "documents": value} for key, value in sorted(directories.items())]})
    _json(kb / "coverage-manifest.json", manifest)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="项目根目录")
    args = parser.parse_args(argv)
    manifest = build(args.root)
    print(json.dumps({"generated_at": manifest["generated_at"], **manifest["counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
