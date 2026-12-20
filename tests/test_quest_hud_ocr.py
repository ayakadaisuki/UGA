"""Offline and live-sample tests for uga.quest_hud_ocr."""
from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from uga.quest_hud_ocr import QuestTrackerWatcher, parse_quest_lines, read_quest_tracker


class TestQuestHudOcr(unittest.TestCase):
    def test_projected_marker_distance_needs_a_unit(self):
        from unittest.mock import patch
        from uga.quest_hud_ocr import read_marker_distance

        image = Image.new('RGB', (1280, 720))
        for text, expected in [('19m', 19), ('19', None), ('2 米', 2), ('abc 19m', None),
                               ('7 9 m', 79), ('6 lm', 61), ('1.2m', None), ('12345m', None)]:
            with self.subTest(text=text), patch('uga.map_vision.windows_native_ocr', return_value=[{'text': text}]):
                self.assertEqual(read_marker_distance(image, [.38, .27]), expected)
        with patch('uga.map_vision.windows_native_ocr', return_value=[{'text': '7'}, {'text': '9m'}]):
            self.assertIsNone(read_marker_distance(image, [.38, .27]))

    def test_split_digits_and_malformed_labels(self):
        for text, expected in [('7 9 m', 79), ('1 2 0 米', 120), ('12345m', None),
                               ('1.2m', None), ('18ms', None), ('7 9', None)]:
            with self.subTest(text=text):
                parsed = parse_quest_lines([text])
                self.assertEqual(parsed['distance_m'], expected)
                self.assertEqual(parsed['raw_lines'], [text])

    def test_bridge_diamond_keeps_thin_digit_separate_from_tracker_if_present(self):
        from uga.quest_hud_ocr import read_marker_distance
        root = Path('artifacts/lumine2-live/api-7f80o94e')
        if not (root / 'view-000001.jpg').exists():
            self.skipTest('optional bridge captures absent')
        for i, at, distance in [(1, [.524, .208], 71), (2, [.524, .192], 68),
                                (3, [.527, .189], 59), (4, [.528, .186], 55)]:
            with self.subTest(i=i), Image.open(root / f'view-{i:06d}.jpg') as frame:
                self.assertEqual(read_marker_distance(frame, at), distance)
                if i == 1:
                    self.assertEqual(read_quest_tracker(frame)['distance_m'], 72)

    def test_area_is_visible_without_objective_and_breaks_distance_sequence(self):
        watcher = QuestTrackerWatcher()
        watcher.update(parse_quest_lines(['前往目的地', '79m']))
        event = watcher.update(parse_quest_lines(['已到达 任务区域']))
        self.assertTrue(event['visible'])
        self.assertTrue(event['in_quest_area'])
        self.assertFalse(event['changed'])
        self.assertIsNone(event['distance_m'])
        outside = watcher.update(parse_quest_lines(['前往目的地', '40m']))
        self.assertFalse(outside['in_quest_area'])
        self.assertIsNone(outside['distance_delta_m'])
        self.assertFalse(parse_quest_lines(['位于其他地图层级'])['in_quest_area'])

    def test_resized_lumine2_distance_if_present(self):
        sample = Path('artifacts/lumine2-live/mcp-slzky65f/view-000006.jpg')
        if not sample.is_file():
            self.skipTest('optional Lumine2 HUD capture absent')
        with Image.open(sample) as image:
            for height in (540, 622, 720, 768):
                with self.subTest(height=height):
                    frame = image.resize((round(height * 16 / 9), height))
                    self.assertEqual(read_quest_tracker(frame)['distance_m'], 79)

    def test_layer_notice_is_separate_from_area_objective_and_meter_readings(self):
        for text in ('位于其它地图层级','位于 其他 地图层级'):
            self.assertTrue(parse_quest_lines([text])['visible'])
            parsed = parse_quest_lines(['利用荧光的束流激活台座', text])
            self.assertTrue(parsed['different_layer'])
            self.assertFalse(parsed['in_quest_area'])
            self.assertEqual(parsed['objective'], '利用荧光的束流激活台座')
            self.assertIsNone(parsed['distance_m'])
        self.assertFalse(parse_quest_lines(['已到达任务区域'])['different_layer'])

    def test_lumine2_turn_separates_tracker_and_projected_distance_if_present(self):
        from uga.observation import inspect_quest_marker
        from uga.quest_hud_ocr import read_marker_distance

        folder = Path('artifacts/lumine2-live/mcp-ns3qjl9a')
        if not (folder / 'view-000006.jpg').is_file():
            self.skipTest('optional Lumine2 turn captures absent')
        for index, side in ((1, -1), (3, 1), (6, 0)):
            with self.subTest(index=index), Image.open(folder / f'view-{index:06d}.jpg') as image:
                self.assertEqual(read_quest_tracker(image)['distance_m'], 79)
                marker = inspect_quest_marker(image)
                self.assertEqual(marker['direction_only'], bool(side))
                if side:
                    self.assertGreater(side * marker['arrow_dx_dy'][0], 0)
                else:
                    self.assertTrue(marker['distance_label'])
                    self.assertEqual(read_marker_distance(image, marker['at']), 81)

    def test_missing_distance_retry_preserves_primary_objective(self):
        from unittest.mock import patch
        frame = Image.new('RGB', (1280, 720))
        first = [{'text': '前往目的地'}]
        for retry, expected in [([{'text': '前往'}, {'text': '7 9m'}], 79),
                                ([{'text': '7m'}, {'text': '9m'}], None),
                                (RuntimeError('OCR timeout'), None)]:
            with self.subTest(retry=retry), patch('uga.map_vision.windows_native_ocr', side_effect=[first, retry]):
                result = read_quest_tracker(frame)
                self.assertEqual(result['objective'], '前往目的地')
                self.assertEqual(result['raw_lines'], ['前往目的地'])
                self.assertEqual(result['distance_m'], expected)
        with patch('uga.map_vision.windows_native_ocr', return_value=first + [{'text': '已到达任务区域'}]) as ocr:
            self.assertTrue(read_quest_tracker(frame)['in_quest_area'])
            ocr.assert_called_once()

    def test_parse_single_objective_and_distance(self):
        parsed = parse_quest_lines(["利用「荧光的束流」激活台座", "79m"])
        self.assertTrue(parsed["visible"])
        self.assertEqual(parsed["objective"], "利用「荧光的束流」激活台座")
        self.assertEqual(parsed["distance_m"], 79)

    def test_ocr_lower_case_l_is_one_only_in_a_meter_line(self):
        parsed = parse_quest_lines(['沿石板路前进', '6 lm'])
        self.assertEqual(parsed['distance_m'], 61)
        self.assertEqual(parsed['objective'], '沿石板路前进')
        self.assertEqual(parsed['raw_lines'][-1], '6 lm')
        self.assertIsNone(parse_quest_lines(['寻找 6 lm 字样'])['distance_m'])

    def test_parse_title_and_objective_and_distance(self):
        parsed = parse_quest_lines(["不可使一切江河干涸", "利用「荧光的束流」激活台座", "42m"])
        self.assertTrue(parsed["visible"])
        self.assertEqual(parsed["title"], "不可使一切江河干涸")
        self.assertEqual(parsed["objective"], "利用「荧光的束流」激活台座")
        self.assertEqual(parsed["distance_m"], 42)

    def test_read_quest_tracker_with_injected_ocr(self):
        img = Image.new("RGB", (1280, 720), (0, 0, 0))
        fake_items = [
            {"text": "利用「荧光的束流」", "x": 10, "y": 20},
            {"text": "激活台座", "x": 140, "y": 22},
            {"text": "79m", "x": 12, "y": 60},
        ]
        res = read_quest_tracker(img, ocr_fn=lambda _roi: fake_items)
        self.assertTrue(res["visible"])
        self.assertEqual(res["objective"], "利用「荧光的束流」激活台座")
        self.assertEqual(res["distance_m"], 79)

    def test_read_quest_tracker_handles_ocr_error_fail_closed(self):
        img = Image.new("RGB", (1280, 720), (0, 0, 0))
        def boom(_roi):
            raise RuntimeError("ocr_unavailable")
        res = read_quest_tracker(img, ocr_fn=boom)
        self.assertFalse(res["visible"])
        self.assertTrue(res["ocr_error"])
        self.assertEqual(res["objective"], "")
        self.assertIsNone(res["distance_m"])

    def test_watcher_detects_objective_change_and_distance_delta(self):
        watcher = QuestTrackerWatcher()
        e1 = watcher.update({"visible": True, "title": "", "objective": "利用「荧光的束流」激活台座", "distance_m": 79})
        self.assertTrue(e1["changed"])
        self.assertTrue(e1["objective_changed"])
        self.assertIsNone(e1["distance_delta_m"])

        e2 = watcher.update({"visible": True, "title": "", "objective": "利用「荧光的束流」激活台座", "distance_m": 62})
        self.assertFalse(e2["changed"])
        self.assertEqual(e2["distance_delta_m"], -17)

        e3 = watcher.update({"visible": True, "title": "", "objective": "击败出现的敌人", "distance_m": 15})
        self.assertTrue(e3["changed"])
        self.assertTrue(e3["objective_changed"])

    def test_missing_quote_and_ocr_r_do_not_signal_a_new_objective(self):
        watcher = QuestTrackerWatcher()
        watcher.update(parse_quest_lines(["利用「荧光的束流」激活台座", "79m"]))
        for text in ("利用 r 荧光的束流」激活台座", "利用荧光的束流」激活台座"):
            event = watcher.update(parse_quest_lines([text, "76m"]))
            self.assertFalse(event["changed"])
            self.assertEqual(event["objective"], text)
        self.assertTrue(watcher.update(parse_quest_lines(["利用「荧光的束流」激活台座 1/2"]))["changed"])

    def test_corrupted_leading_text_cannot_replace_the_last_objective(self):
        watcher = QuestTrackerWatcher()
        text = "利用「荧光的束流」激活台座"
        watcher.update(parse_quest_lines([text, "70m"]))
        partial = parse_quest_lines(["、 ' 的束流激活台座", "69m"])
        self.assertEqual(partial["objective"], "")
        self.assertEqual(partial["raw_lines"][0], "、 ' 的束流激活台座")
        self.assertFalse(watcher.update(partial)["changed"])
        self.assertFalse(watcher.update(parse_quest_lines([text, "69m"]))["changed"])
        self.assertTrue(watcher.update(parse_quest_lines(["进入大厅"]))["changed"])

    def test_broken_quote_prefix_and_area_status_do_not_change_the_objective(self):
        watcher = QuestTrackerWatcher()
        objective = '利用「荧光的束流」激活台座'
        watcher.update(parse_quest_lines([objective, '66m']))
        for partial in ('」用光的束流」激活台座', '」用 r 荧光的束流」激活台座 65m'):
            snapshot = parse_quest_lines([partial])
            self.assertFalse(snapshot['objective'])
            self.assertFalse(watcher.update(snapshot)['changed'])
        self.assertEqual(snapshot['distance_m'], 65)
        for lines in ([objective, '已到达任务区域'], ['已到达任务区域']):
            event = watcher.update(parse_quest_lines(lines))
            self.assertFalse(event['changed'])
            self.assertIsNone(event['distance_m'])
            self.assertEqual(event['objective'], objective)
        self.assertTrue(watcher.update(parse_quest_lines(['「新的任务」', '进入大殿', '15m']))['changed'])

    def test_live_sample_if_present(self):
        sample = Path("artifacts/phase4-live-check/live_scene.png")
        if not sample.is_file():
            self.skipTest("live_scene.png not present")
        with Image.open(sample) as im:
            res = read_quest_tracker(im)
        self.assertTrue(res["visible"])
        self.assertEqual(res["distance_m"], 79)
        self.assertIn("荧光", res["objective"])


if __name__ == "__main__":
    unittest.main()
