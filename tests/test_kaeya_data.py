"""Offline fixture checks for the zh-CN Kaeya data, not a gameplay test."""

import json
import unittest
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / 'data' / 'kaeya_hangout.json'

# Verbatim scoped fixture from BetterGI 0.67.0, hangout.json lines 19-42.
EXPENSES = '刚刚说到哪了'
FUNDS = '不可以为了一己私欲花费公款'
DELIVER = '我可以帮凯亚一起送纪念品'
EXPECTED = {
    'kaeya-1': ('问题', ['凯亚对演出感兴趣吗']),
    'kaeya-2': ('不系之舟', [EXPENSES, FUNDS, '我可以陪凯亚一起放松']),
    'kaeya-3': ('温暖的葡萄', [EXPENSES, FUNDS, DELIVER, '明天去吧']),
    'kaeya-4': ('我们的太阳', [EXPENSES, FUNDS, DELIVER, '后天去吧']),
    'kaeya-5': ('线人或是朋友', [EXPENSES, '我带凯亚去没去过的地方玩吧']),
}


def reject_duplicate_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


class KaeyaDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads(DATA.read_text(encoding='utf-8'),
                              object_pairs_hook=reject_duplicate_keys)
        cls.routes = {e['id']: e for e in cls.spec['endings']}

    def test_all_five_routes_are_verbatim_and_ordered(self):
        self.assertEqual(self.spec['schema_version'], 1)
        self.assertEqual((self.spec['character'], self.spec['act'], self.spec['locale']),
                         ('凯亚', 1, 'zh-CN'))
        self.assertEqual(len(self.spec['endings']), 5)
        self.assertEqual(self.routes.keys(), EXPECTED.keys())
        for route_id, (name, words) in EXPECTED.items():
            with self.subTest(route=route_id):
                e = self.routes[route_id]
                self.assertEqual(e['name'], name)
                self.assertEqual(e['bgi_keywords'], words)
                self.assertEqual(e['source_key'], f'凯亚结局{route_id[-1]}:{name}')

    def test_branch_references_reconstruct_each_route(self):
        branches = self.spec['branches']
        seen = set()
        for e in self.routes.values():
            words = []
            for decision in e['decisions']:
                seen.add(decision)
                b = branches[decision]
                self.assertEqual(b['source'], 'bgi_asset')
                self.assertIn(b['display_source'], e['guide_sources'])
                self.assertTrue(b['node'] and b['place'] and b['keywords'])
                for keyword in b['keywords']:
                    self.assertIn(keyword, b['visible_text'])
                words.extend(b['keywords'])
            self.assertEqual(words, e['bgi_keywords'])
            self.assertEqual(e['resume_decision'], e['decisions'][-1])
            self.assertEqual(e['resume_node'], branches[e['resume_decision']]['node'])
        self.assertEqual(seen, set(branches))

    def test_days_and_coin_hints_are_not_branch_options(self):
        nodes = ['他乡友', '纪念品', '归家', '归家', '久别重逢']
        for i, node in enumerate(nodes, 1):
            self.assertEqual(self.routes[f'kaeya-{i}']['resume_node'], node)
        for ending, expected_days in [(3, 1), (4, 2), (5, 1)]:
            follow = self.routes[f'kaeya-{ending}']['follow_up']
            self.assertEqual([h['after_game_days'] for h in follow
                              if h['kind'] == 'game_time'], [expected_days])
        e = self.routes['kaeya-5']
        puzzle, = (h for h in e['follow_up'] if h['kind'] == 'puzzle')
        self.assertEqual((puzzle['context'], puzzle['round_answers']),
                         ('赌徒们', ['正面', '正面', '反面']))
        self.assertTrue(set(puzzle['round_answers']).isdisjoint(e['bgi_keywords']))

    def test_source_types_and_pinned_version(self):
        sources = self.spec['sources']
        primary = sources['bgi_asset']
        self.assertEqual(primary['kind'], 'primary_asset')
        self.assertEqual(primary['version'], '0.67.0')
        self.assertEqual(primary['git_blob'], '81cb78b31b6a53f8c7ae6db526843599b78482f1')
        self.assertRegex(primary['sha256'], r'^[0-9a-f]{64}$')
        self.assertIn(primary['commit'], primary['url'])
        self.assertIn(primary['commit'], sources['bgi_trigger']['url'])
        self.assertTrue(self.spec['limitations'])
        for e in self.routes.values():
            for source in e['guide_sources']:
                self.assertEqual(sources[source]['kind'], 'secondary_walkthrough')
            for hint in e['follow_up']:
                self.assertIn(hint['kind'], {'quest', 'game_time', 'puzzle'})
                self.assertIn(hint['source'], e['guide_sources'])
                self.assertTrue(hint['hint'])


if __name__ == '__main__':
    unittest.main()
