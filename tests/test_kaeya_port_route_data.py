"""Offline checks for the Kaeya opening hint; no game or model is invoked."""

import json
import unittest
from pathlib import Path, PurePosixPath


DATA = Path(__file__).resolve().parents[1] / 'data' / 'kaeya_port_route.json'


def reject_duplicate_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


class KaeyaPortRouteDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads(DATA.read_text(encoding='utf-8'),
                              object_pairs_hook=reject_duplicate_keys)

    def test_identity_and_prompt_budget(self):
        self.assertEqual(set(self.spec), {
            'schema_version', 'id', 'task', 'hint_en', 'hint_zh', 'sources', 'scope_caveats',
        })
        self.assertIs(type(self.spec['schema_version']), int)
        self.assertEqual(self.spec['schema_version'], 1)
        self.assertEqual(self.spec['id'], 'kaeya-port-opening')
        self.assertEqual(self.spec['task'], '与凯亚对话')
        en = self.spec['hint_en']
        self.assertIsInstance(en, str)
        self.assertTrue(en and en.isascii() and en.isprintable())
        self.assertLessEqual(len(en), 650)
        self.assertRegex(self.spec['hint_zh'], r'[\u4e00-\u9fff]')

    def test_both_hints_lead_with_ground_navigation_not_marker_pursuit(self):
        en = self.spec['hint_en'].lower()
        zh = self.spec['hint_zh']
        first_en, start_en, _ = en.split('.', 2)
        first_zh, start_zh, _ = zh.split('。', 2)
        self.assertRegex(first_en, r'first follow.*golden sparkles.*on the ground.*not.*floating diamond')
        self.assertRegex(first_zh, r'先沿.*地面.*金色星点.*不要.*悬空菱形')
        self.assertRegex(start_en, r'if the view matches.*157 m.*wooden steps.*ahead-right')
        self.assertRegex(start_zh, r'若画面.*157 米起点吻合.*木台阶.*星点.*右前方')
        self.assertIn('linked boardwalk', en)
        self.assertIn('不下到水边草地', zh)
        for cue in ('stage', 'higher 12 m', 'different level', 'stairs',
                    'backtrack', 'prompt names kaeya', 'dialogue'):
            with self.subTest(cue=cue):
                self.assertIn(cue, en)
        for cue in ('戏台', '高处 12m', '不是同层', '宽石阶', '退回', '提示写着「凯亚」', '对白'):
            with self.subTest(cue=cue):
                self.assertIn(cue, zh)

    def test_provenance_distinguishes_start_guide_and_failed_approaches(self):
        sources = self.spec['sources']
        self.assertEqual(sources['current_start']['path'],
                         'artifacts/kaeya-round7/start-observe/pilot-vaem4mok/before.png')
        self.assertEqual(sources['recorded_walkthroughs']['game_version'], '3.8')
        self.assertEqual(sources['opening_location']['kind'], 'local_guide_data')
        local_frames = {
            'current_start': '157 米',
            'arrival_anchor': '165 米',
            'market_stairs': '短宽阶',
            'stage_terrace': '宽石阶',
            'near_marker_wrong_level': '高处 12m',
            'dock_stall': '高处 48m',
        }
        for source, cue in local_frames.items():
            with self.subTest(source=source):
                self.assertEqual(sources[source]['kind'], 'local_frame')
                self.assertEqual(PurePosixPath(sources[source]['path']).suffix, '.png')
                self.assertIn(cue, sources[source]['evidence_zh'])
        for source in sources.values():
            if 'path' in source:
                path = PurePosixPath(source['path'])
                self.assertFalse(path.is_absolute())
                self.assertNotIn('..', path.parts)
            self.assertTrue(source['evidence_zh'].strip())

    def test_scope_discloses_untested_endpoint_and_no_input_replay(self):
        caveats = self.spec['scope_caveats']
        self.assertIsInstance(caveats, list)
        text = '\n'.join(caveats)
        self.assertRegex(text, r'未确认凯亚确切站位.*从 48 米卡点接到 NPC 的路线')
        self.assertIn('不是坐标、按键序列或实机回放', text)
        self.assertIn('游戏确认的凯亚对白', text)


if __name__ == '__main__':
    unittest.main()
