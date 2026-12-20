"""Offline unit tests for uga.knowledge_hub (Unified KB v2)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from uga.guide_pack_runtime import load_runtime_guide
from uga.knowledge_hub import KnowledgeHub, KnowledgeSlotState
from uga.quest_hud_ocr import parse_quest_lines


class TestKnowledgeHub(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hub = KnowledgeHub(Path(__file__).resolve().parents[1])

    def test_mechanics_cards_outrank_historical_audit_noise(self):
        hits = self.hub.search("风之翼 强制起飞 滑翔 下落攻击", scope="all", limit=4)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["tier"], "mechanics")
        self.assertEqual(hits[0]["id"], "mech-glider-forced-launch")
        self.assertTrue(hits[0]["avoid"])

    def test_guide_pack_matches_tracked_quest_text_without_route_file(self):
        matched = self.hub.match_guide_pack("利用「荧光的束流」激活台座 折光镜 不可使一切江河干涸")
        self.assertIsNotNone(matched)
        self.assertTrue(matched["pack_id"])

    def test_hud_identifies_executable_rivers_route_without_inferring_a_stage(self):
        title = "不可使一切江河干涸"
        noisy = "利用 r 荧光的束流」激活台座"
        route = self.hub.root / "guides/routes/inexhaustible-rivers.route.json"
        expected = {"quest_name": title, "route_id": "inexhaustible-rivers", "route_path": str(route)}
        self.assertEqual(self.hub.match_executable_route(title, ""), expected)
        for lines in ([noisy], [title], [title, noisy], ["利用「荧光的束流」激活台座"],
                      ["利用荧光的束流」激活台座"], [title, "利用荧光的束流激活台座"]):
            with self.subTest(lines=lines):
                hud = parse_quest_lines([*lines, "76m"])
                self.assertEqual(self.hub.match_executable_route(hud["title"], hud["objective"]), expected)
                self.assertEqual(self.hub.query(hud)["guide_match"]["route_path"], str(route))
        runtime = load_runtime_guide(route)
        self.assertTrue(runtime.stages and all(s["executable"] for s in runtime.stages))

    def test_weak_conflicting_and_non_hud_evidence_never_binds_a_route(self):
        title = "不可使一切江河干涸"
        noisy = "利用 r 荧光的束流」激活台座"
        for name, target in (("", ""), ("", "前往新基捷城"), ("", "激活台座"), ("", "荧光"),
                             ("", "树妖"), ("", "」用光的束流」激活台座"), ("", "不要" + noisy),
                             ("其他任务", noisy), ("江河干涸", noisy), (title, "前往矿区")):
            with self.subTest(name=name, target=target):
                self.assertIsNone(self.hub.match_executable_route(name, target))
                match = self.hub.query(quest_title=name, objective=target, query_text=noisy)["guide_match"]
                self.assertIsNone((match or {}).get("route_path"))
        hidden = self.hub.query({"visible": False, "title": title, "objective": noisy})
        self.assertIsNone(hidden["guide_match"]["route_path"])

    def test_unreviewed_pack_remains_searchable_without_executable_route(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "guides/packs/BV1KBxS6DEAC.pack.v2.json"
            path.parent.mkdir(parents=True)
            path.write_bytes((self.hub.root / "guides/packs" / path.name).read_bytes())
            hub = KnowledgeHub(root)
            target = "利用 r 荧光的束流」激活台座"
            self.assertIsNone(hub.match_executable_route("", target))
            result = hub.query(objective=target)
            self.assertEqual(result["guide_match"]["pack_path"], str(path))
            self.assertIsNone(result["guide_match"]["route_path"])
            self.assertFalse(any(hit["executable"] for hit in result["hits"]))

    def test_route_must_be_unique_and_still_loadable_after_indexing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "guides/routes/trail.route.json"
            path.parent.mkdir(parents=True)
            title = "寻找隐藏的宝藏"
            route = {"version": 1, "route_id": "trail", "title": title, "stages": [{"id": "start"}]}
            path.write_text(json.dumps(route), encoding="utf-8")
            hub = KnowledgeHub(root)
            self.assertEqual(hub.query(quest_title=title)["guide_match"]["route_path"], str(path.resolve()))
            for invalid in ({"stages": []}, {"stages": [{}]}, {"stages": [{"id": "start"}, {"id": "start"}]},
                            {"stages": [None]}, {"stages": [{"id": "start", "executable": False}]},
                            {"version": True}, {"schema_version": 2}, {"executable": False}, {"analysis_dir": 1}):
                with self.subTest(invalid=invalid):
                    path.write_text(json.dumps({**route, **invalid}), encoding="utf-8")
                    self.assertIsNone(hub.match_executable_route(title, ""))
            path.write_text("{", encoding="utf-8")
            self.assertIsNone(hub.query(quest_title=title)["guide_match"]["route_path"])
            for name in ("trail", "alternate"):
                (path.parent / f"{name}.route.json").write_text(
                    json.dumps({**route, "route_id": name}), encoding="utf-8")
            self.assertIsNone(hub.match_executable_route(title, ""))

    def test_format_card_respects_budget_and_extracts_ref_frame(self):
        hits = self.hub.search("折光镜 瞄准 光学验收", scope="all", limit=4)
        card = self.hub.format_card(hits, max_chars=900)
        self.assertTrue(card["text"])
        self.assertLessEqual(len(card["text"]), 900)
        self.assertTrue(card["hit_ids"])

    def test_loads_all_seven_mechanics_cards_and_state_specific_retrieval(self):
        mechanics = [entry for entry in self.hub.entries if entry["tier"] == "mechanics"]
        self.assertEqual(len(mechanics), 7)
        forced = self.hub.search("gliding_forced 强制起飞", scope="mechanics", limit=5)
        self.assertTrue(forced)
        self.assertEqual(forced[0]["id"], "mech-glider-forced-launch")
        optical = self.hub.search("device_aim 折光镜 光束", scope="mechanics", limit=5)
        self.assertEqual(optical[0]["id"], "mech-optical-mirror-aiming")

    def test_query_fuses_live_quest_guide_and_mechanics_with_bounded_prompt(self):
        result = self.hub.query(
            {"visible": True, "title": "不可使一切江河干涸",
             "objective": "利用荧光的束流激活台座", "distance_m": 79},
            physical_state="gliding_forced", stuck_reason="gliding_forced",
            query_text="强制起飞机关如何接管", limit=20, token_budget=300,
        )
        self.assertEqual(result["quest"]["distance_m"], 79)
        self.assertIn("当前任务目标", result["text"])
        self.assertIn("79m", result["text"])
        self.assertTrue(any(hit["tier"] == "guide_pack" for hit in result["hits"]))
        self.assertTrue(any(hit["tier"] == "mechanics" for hit in result["hits"]))
        self.assertIn("mech-glider-forced-launch", result["hit_ids"])
        self.assertTrue(result["hit_ids"])
        self.assertLessEqual(len(result["text"]), 1200)
        self.assertTrue(all("id" in hit and "evidence_level" in hit for hit in result["hits"]))

    def test_refresh_triggers_task_state_and_new_stuck_threshold(self):
        hub = KnowledgeHub(self.hub.root)
        initial = {"visible": True, "title": "任务甲", "objective": "寻找机关", "distance_m": 90}
        self.assertTrue(hub.should_refresh(initial, physical_state="on_ground"))
        self.assertEqual(hub.last_refresh_reason, "initial_quest")
        self.assertFalse(hub.should_refresh({**initial, "distance_m": 85}, physical_state="on_ground"))
        changed = {**initial, "objective": "进入机关"}
        self.assertTrue(hub.should_refresh(changed, physical_state="on_ground"))
        self.assertEqual(hub.last_refresh_reason, "quest_target_changed")
        self.assertTrue(hub.should_refresh(changed, physical_state="device_aim"))
        self.assertEqual(hub.last_refresh_reason, "physical_state_changed")
        self.assertTrue(hub.should_refresh(changed, physical_state="device_aim",
                                           stuck_reason="交互被拒", consecutive_stuck=4))
        self.assertEqual(hub.last_refresh_reason, "consecutive_stuck")
        self.assertFalse(hub.should_refresh(changed, physical_state="device_aim",
                                            stuck_reason="交互被拒", consecutive_stuck=5))

    def test_reload_skips_non_object_json_and_keeps_valid_entries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for directory, suffix in (("guides/packs", ".pack.v2.json"),
                                      ("guides/routes", ".route.json"),
                                      ("data/kb-mechanics", ".json")):
                source = root / directory
                source.mkdir(parents=True)
                for name, text in (("array", "[]"), ("scalar", "42"), ("broken", "{")):
                    (source / (name + suffix)).write_text(text, encoding="utf-8")
            (root / "guides/routes/valid.route.json").write_text(json.dumps({
                "route_id": "trail", "stages": [{"id": "start"}],
            }), encoding="utf-8")
            (root / "data/kb-mechanics/valid.json").write_text(json.dumps({
                "id": "valid-card", "title": "Valid card",
            }), encoding="utf-8")
            pitfalls = root / "data/temporary-kb/entries.jsonl"
            pitfalls.parent.mkdir()
            pitfalls.write_text('[]\n{"id":"verified","status":"verified_success","summary":"ok"}\n',
                                encoding="utf-8")

            entries = KnowledgeHub(root).reload()
            self.assertCountEqual([entry["id"] for entry in entries],
                                  ["route:trail:start", "valid-card", "pitfall:verified"])

    def test_missing_guides_and_empty_knowledge_dir_return_safe_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            hub = KnowledgeHub(Path(folder))
            result = hub.query({"visible": True, "objective": "陌生目标"},
                               physical_state="unknown", token_budget=120)
        self.assertEqual(result["hits"], [])
        self.assertIsNone(result["guide_match"])
        self.assertTrue(result["fallback"])
        self.assertIn("不猜测路线", result["text"])
        self.assertLessEqual(len(result["text"]), 480)

    def test_dual_slot_protects_active_kb_card_from_auto_quest_brief_overwrite(self):
        slots = KnowledgeSlotState()
        slots.set_active_card(
            {"text": "精确解谜攻略：先激活下层窗晶", "hit_ids": ["mech-optical-mirror-aiming"], "ref_frame": "ref.jpg"},
            ttl=6,
            manual=True,
        )
        slots.set_auto_brief("利用「荧光的束流」激活台座 79m")
        rendered = slots.render_prompt_context()
        self.assertIn("精确解谜攻略：先激活下层窗晶", rendered)
        self.assertIn("利用「荧光的束流」激活台座 79m", rendered)
        self.assertEqual(slots.manual_kb_calls, 1)
        self.assertEqual(slots.active_ref_frame, "ref.jpg")

        for _ in range(5):
            slots.tick_step()
        self.assertTrue(slots.active_kb_card)
        slots.tick_step()
        self.assertEqual(slots.active_kb_card, "")
        self.assertIsNone(slots.active_ref_frame)


if __name__ == "__main__":
    unittest.main()
