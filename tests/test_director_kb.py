"""Offline tests for retrieval, bounded context and honest catalogue coverage."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uga import director_kb as kb

PROJECT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_director_kb_tested", PROJECT / "scripts" / "build_director_kb.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)


def lesson(identifier, summary, *, tags=("navigation",), evidence=None):
    return {"id": identifier, "entry_type": "lesson", "category": "navigation",
            "tags": list(tags), "status": "verified_failure", "summary": summary,
            "conditions": "仅当前桥面可见且落脚点明确时适用", "action": "短走后核图",
            "avoid": "不盲跳", "confidence": 0.9, "date": "2026-12-07",
            "evidence": evidence or [{"path": "docs/report.md", "line_start": 1, "line_end": 2}]}


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        folder = self.root / kb.KB_RELATIVE
        folder.mkdir(parents=True)
        self.entries = [lesson("bridge", "石桥破洞导致掉桥，先检查连续实体桥面", tags=("navigation", "bridge", "桥洞")),
                        lesson("camera", "镜头遮挡后回正视角", tags=("navigation", "camera")),
                        lesson("bgi", "BGI单次0交接，禁止二次0", tags=("bgi",))]
        self.sources = [{**lesson("source-test", "来源文档：尚未提炼，仅索引未人工核实", tags=("source_document",)),
                         "entry_type": "source_document", "category": "source_document", "status": "unverified",
                         "_search_text": "报告标题\n罕见麒麟之门试验仅为目标\n没有完成证据", "path": "docs/report.md"}]
        self.write_rows("entries.jsonl", self.entries)
        self.write_rows("source-documents.jsonl", self.sources)

    def write_rows(self, name, rows):
        (self.root / kb.KB_RELATIVE / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def test_chinese_bigrams_match_inside_words(self):
        result = kb.search("石桥破洞", root=self.root)
        self.assertEqual(result[0]["id"], "bridge")
        self.assertGreater(result[0]["score"], 0)

    def test_tags_are_casefolded_exact_and_filters(self):
        self.assertEqual([row["id"] for row in kb.search("", tags=("Navigation", "BRIDGE"), root=self.root)], ["bridge"])
        self.assertEqual(kb.search("", tags=("navigation", "bgi"), root=self.root), [])
        self.assertEqual(kb.search("", tags=("nav",), root=self.root), [])
        self.assertEqual(kb.search("", tags="bgi", root=self.root)[0]["id"], "bgi")

    def test_source_document_can_be_found_by_fulltext(self):
        result = kb.search("麒麟之门", root=self.root)
        self.assertEqual(result[0]["entry_type"], "source_document")
        self.assertEqual(result[0]["status"], "unverified")
        self.assertIn("尚未提炼", result[0]["summary"])
        self.assertIn("L2:", result[0]["excerpt"])
        self.assertNotIn("_search_text", result[0])

    def test_limit_and_no_match(self):
        self.assertEqual(kb.search("", root=self.root, limit=0), [])
        self.assertEqual(kb.search("", root=self.root, limit=-1), [])
        self.assertEqual(len(kb.search("", root=self.root, limit=2)), 2)
        self.assertEqual(kb.search("completely_unrelated_term", root=self.root), [])
        self.assertEqual(kb.search("?!", root=self.root), [])

    def test_get_root_is_project_root_and_id_is_not_path(self):
        self.assertEqual(kb.get("bridge", root=self.root)["status"], "verified_failure")
        self.assertIsNone(kb.get("../../docs/report.md", root=self.root))
        self.assertEqual(kb.search("桥", root=self.root / kb.KB_RELATIVE), [])

    def test_missing_files_and_bad_rows_are_read_only(self):
        path = self.root / kb.KB_RELATIVE / "entries.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write("not JSON\n[]\n{}\n")
        before = {item.name: item.read_bytes() for item in path.parent.iterdir()}
        self.assertIsNotNone(kb.get("bridge", root=self.root))
        kb.search("桥洞", root=self.root)
        after = {item.name: item.read_bytes() for item in path.parent.iterdir()}
        self.assertEqual(before, after)
        self.assertEqual(kb.search("anything", root=self.root / "missing"), [])
        self.assertFalse((self.root / "missing").exists())

    def test_render_preserves_conditions_status_and_evidence(self):
        rendered = kb.render(kb.search("石桥", root=self.root))
        self.assertIn("verified_failure", rendered)
        self.assertIn("适用条件", rendered)
        self.assertIn("docs/report.md:1", rendered)
        self.assertIn("不盲跳", rendered)
        self.assertIn("source_document", rendered)
        for maximum in (0, 1, 20, 100, 300):
            self.assertLessEqual(len(kb.render(self.entries, max_chars=maximum)), maximum)

    def test_cli_search_get_json_and_unknown(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = kb.main(["search", "--query", "石桥", "--tag", "bridge", "--root", str(self.root), "--json"])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue())[0]["id"], "bridge")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(kb.main(["get", "--id", "bridge", "--root", str(self.root)]), 0)
            self.assertEqual(kb.main(["get", "--id", "missing", "--root", str(self.root), "--json"]), 1)


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name, content in (("docs/report.md", "# 石桥测试\n仅为目标，尚未完成\n"),
                              ("docs/nested/other.md", "# 镜头测试\n未核实\n"),
                              ("artifacts/run/report.md", "# 原始试验\n记录真实失败\n"),
                              ("UGA-handoff.md", "# 根交接\n"),
                              ("发行说明-20261207.md", "# 发行说明\n"),
                              ("README.md", "不在限定来源范围\n")):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    def test_complete_allowed_catalogue_with_honest_review_state(self):
        result = builder.build(self.root)
        counts = result["counts"]
        self.assertEqual(counts["indexed_documents"], 5)
        self.assertEqual(counts["discovered_documents"], 5)
        self.assertEqual(counts["by_source"], {"artifacts": 1, "docs": 2, "root_reports": 2})
        self.assertEqual(counts["documents_fully_manually_verified"], 0)
        self.assertEqual(counts["not_distilled_documents"], 5)
        paths = {row["path"] for row in result["source_documents"]}
        self.assertNotIn("README.md", paths)
        self.assertEqual(len(paths), 5)
        self.assertTrue(all(row["review_status"] == "indexed_not_manually_verified" for row in result["source_documents"]))
        index = json.loads((self.root / kb.KB_RELATIVE / "directory-index.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(row["document_count"] for row in index["directories"]), 5)
        self.assertEqual(index["directory_count"], 4)
        source = kb.search("石桥测试", tags=("source_document",), root=self.root)[0]
        self.assertIn("尚未提炼", source["summary"])
        self.assertEqual(source["line_count"], 2)
        self.assertEqual(len(source["sha256"]), 64)

    def test_selected_lessons_only_mark_partial_distillation(self):
        folder = self.root / kb.KB_RELATIVE
        folder.mkdir(parents=True)
        row = lesson("one", "桥面失败")
        target = folder / "entries.jsonl"
        target.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        before = target.read_bytes()
        result = builder.build(self.root)
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(result["counts"]["curated_lessons"], 1)
        self.assertEqual(result["counts"]["partially_distilled_documents"], 1)
        self.assertEqual(result["counts"]["documents_fully_manually_verified"], 0)
        source = next(row for row in result["source_documents"] if row["path"] == "docs/report.md")
        self.assertEqual(source["lesson_ids"], ["one"])
        self.assertEqual(source["distillation_status"], "partially_distilled")

    def test_exclusions_are_pruned_before_walking_or_reading(self):
        # These are dummy model/vendor documents, never real credentials or a
        # .private directory. If pruning breaks they would inflate coverage.
        for name in (".venv", "models", "vendor", "third_party", "references"):
            directory = self.root / "docs" / name
            directory.mkdir()
            (directory / "must-not-index.md").write_text("dummy excluded fixture", encoding="utf-8")
        self.assertTrue(builder._blocked(".private"))
        original = Path.read_bytes
        opened = []

        def tracked(path):
            opened.append(path.relative_to(self.root).as_posix())
            self.assertFalse(any(builder._blocked(part) for part in path.relative_to(self.root).parts))
            return original(path)

        with patch.object(Path, "read_bytes", tracked):
            result = builder.build(self.root)
        self.assertEqual(len(opened), 5)
        self.assertEqual(result["counts"]["indexed_documents"], 5)
        self.assertIn(".private", result["excluded_directory_names"])

    def test_invalid_evidence_rejected_without_reading_target(self):
        folder = self.root / kb.KB_RELATIVE
        folder.mkdir(parents=True)
        for evidence in ({"path": "../escape.md"}, {"path": ".private/credentials.md"},
                         {"path": "C:/credentials.md"}, {"path": "docs/missing.md"},
                         {"path": "docs/report.md", "line_start": 1, "line_end": 99}):
            row = lesson("invalid", "拒绝无效证据", evidence=[evidence])
            (folder / "entries.jsonl").write_text(json.dumps(row), encoding="utf-8")
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                builder.build(self.root)
        self.assertFalse((folder / "coverage-manifest.json").exists())

    def test_rebuild_keeps_source_ids_and_hashes_stable(self):
        first = builder.build(self.root)
        second = builder.build(self.root)
        for key in ("id", "path", "sha256", "modified_at"):
            self.assertEqual([row[key] for row in first["source_documents"]], [row[key] for row in second["source_documents"]])


class ProjectKnowledgeTests(unittest.TestCase):
    def test_required_categories_and_schema(self):
        path = PROJECT / kb.KB_RELATIVE / "entries.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertGreaterEqual(len(rows), 30)
        self.assertTrue({"navigation", "bgi_handoff", "teleport", "puzzle_interaction", "ui_popup", "performance", "model_hallucination", "evidence_attribution"} <= {row["category"] for row in rows})
        for row in rows:
            with self.subTest(entry=row["id"]):
                self.assertFalse(builder.REQUIRED - row.keys())
                self.assertIn(row["status"], builder.STATUSES)
                self.assertGreaterEqual(row["confidence"], 0)
                self.assertLessEqual(row["confidence"], 1)
                for evidence in row["evidence"]:
                    self.assertTrue((PROJECT / evidence["path"]).is_file())
                    self.assertNotIn(".private", Path(evidence["path"]).parts)

    def test_video_derived_inexhaustible_rivers_card_is_searchable_not_live_verified(self):
        matches = kb.search("不可使一切江河干涸 荧光束流 树心的棱晶 绿色任务完成",
                            tags=("current_puzzle",), root=PROJECT)
        self.assertTrue(matches)
        card = matches[0]
        self.assertEqual(card["id"], "puzzle-inexhaustible-rivers-video-hall-overview-unverified")
        self.assertEqual(card["status"], "unverified")
        self.assertFalse(card["attribution"]["live_game_verified"])
        self.assertTrue((PROJECT / card["evidence"][0]["path"]).is_file())
        self.assertTrue((PROJECT / "knowledge-base/genshin-inexhaustible-rivers/README.md").is_file())

    def test_current_bgi_policy_does_not_inherit_historical_stop(self):
        current = kb.get("bgi-current-once-zero-natural-end", root=PROJECT)
        old = kb.get("bgi-historical-p28-stop-policy", root=PROJECT)
        self.assertEqual(current["status"], "unverified")
        self.assertIn("禁止二次0", current["summary"])
        self.assertIn("尚未", current["summary"])
        self.assertEqual(old["status"], "historical")
        self.assertIn("不覆盖", old["summary"])

    def test_bridge_success_actor_and_false_enemy_cases(self):
        assisted = kb.get("nav-bridge-main-assisted-60m", root=PROJECT)
        self.assertIn("60m", assisted["summary"])
        self.assertIn("主代理", assisted["attribution"])
        self.assertIn("自主成功=false", assisted["attribution"])
        failed = kb.get("nav-bridge-holes-05n", root=PROJECT)
        self.assertEqual(failed["status"], "verified_failure")
        self.assertIn("没有可见真实敌人", failed["summary"])
        popup = kb.get("ui-daily-popup-not-combat-04am", root=PROJECT)
        self.assertIn("不是购买", popup["summary"])
        self.assertIn("90", popup["summary"])
        conditional = kb.search("途中一发现敌人", tags=("bgi",), root=PROJECT)
        self.assertEqual(conditional[0]["id"], "bgi-conditional-sentence-false-positive")

    def test_catalogue_counts_match_generated_data(self):
        folder = PROJECT / kb.KB_RELATIVE
        manifest = json.loads((folder / "coverage-manifest.json").read_text(encoding="utf-8"))
        sources = [json.loads(line) for line in (folder / "source-documents.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(manifest["counts"]["indexed_documents"], len(sources))
        self.assertEqual(manifest["counts"]["discovered_documents"], len(sources))
        self.assertEqual(manifest["counts"]["documents_fully_manually_verified"], 0)
        self.assertTrue(all(row["entry_type"] == "source_document" and row["status"] == "unverified" for row in sources))
        self.assertEqual(len({row["id"] for row in sources}), len(sources))
        self.assertEqual(len({row["path"] for row in sources}), len(sources))
        self.assertTrue(all(row["indexed_at"] and row["modified_at"] for row in sources))


if __name__ == "__main__":
    unittest.main()
