"""Route-document tests: schema strictness, block compilation, model briefs."""
import json
from pathlib import Path
from unittest import TestCase

from uga.guide import (GuideError, brief, load_guide, parse_block, parse_guide, plan,
                       summary)

SAMPLE = Path(__file__).resolve().parents[1] / 'data' / 'guides' / 'ormos-chest-01.json'


def block(**raw):
    base = {'id': 'b1', 'kind': 'goto', 'text': 'walk'}
    base.update(raw)
    return parse_block(base)


class LoadTests(TestCase):
    def test_sample_route_loads_and_classifies(self):
        guide = load_guide(SAMPLE)
        self.assertEqual(len(guide), 5)
        info = summary(guide)
        self.assertEqual(info['policy_blocks'], 3)   # look, goto, climb
        self.assertEqual(info['external_blocks'], 1)  # teleport
        self.assertEqual(info['kinds']['interact'], 1)

    def test_duplicate_ids_and_bad_schema_are_rejected(self):
        with self.assertRaises(GuideError):
            parse_guide({'schema_version': 1, 'route_id': 'r',
                         'blocks': [{'id': 'a', 'kind': 'interact', 'text': 't', 'prompt': 'F'},
                                    {'id': 'a', 'kind': 'interact', 'text': 't', 'prompt': 'F'}]})
        with self.assertRaises(GuideError):
            parse_guide({'route_id': 'r', 'blocks': []})
        with self.assertRaises(GuideError):
            parse_guide({'schema_version': 1, 'route_id': 'R', 'blocks': []})

    def test_per_kind_requirements(self):
        for raw in ({'kind': 'teleport'},                      # no anchor
                    {'kind': 'look'},                          # no bearing
                    {'kind': 'goto'},                          # no cue or bearing
                    {'kind': 'interact'},                      # no prompt or evidence
                    {'kind': 'goto', 'bearing': 400},
                    {'kind': 'goto', 'on_fail': 'retry'},
                    {'kind': 'goto', 'budget_s': 1},
                    {'kind': 'goto', 'kind_extra': 'x'}):
            with self.assertRaises(GuideError):
                block(**raw)

    def test_unknown_fields_are_rejected_not_ignored(self):
        with self.assertRaises(GuideError):
            block(keys=['W'])
        with self.assertRaises(GuideError):
            parse_guide({'schema_version': 1, 'route_id': 'r', 'blocks': [], 'extra': 1})


class PlanTests(TestCase):
    def test_external_and_open_loop_blocks(self):
        tele = plan(block(kind='teleport', anchor='dock'))
        self.assertTrue(tele['external'])
        self.assertEqual(tele['steps'], [])

        press = plan(block(kind='interact', prompt='F'))
        self.assertFalse(press['needs_policy'])
        self.assertEqual(press['steps'][0], {'op': 'tap', 'keys': ['F']})

    def test_look_compiles_only_with_a_camera_calibration(self):
        turn = block(kind='look', bearing=90)
        self.assertTrue(plan(turn)['needs_policy'])
        calibrated = plan(turn, pixels_per_degree=4.0)
        self.assertFalse(calibrated['needs_policy'])
        self.assertEqual(calibrated['steps'][0]['dx'], 360)

    def test_closed_loop_kinds_always_need_a_policy(self):
        for kind, extra in (('goto', {'cue': 'a tree'}), ('climb', {}),
                            ('glide', {}), ('puzzle', {}), ('verify', {})):
            self.assertTrue(plan(block(kind=kind, **extra))['needs_policy'], kind)


class BriefTests(TestCase):
    def test_brief_states_one_block_only(self):
        guide = load_guide(SAMPLE)
        text = brief(guide, 2, done=('b1-arrive', 'b2-face'), last='walked 6 m')
        self.assertIn('STEP 3/5', text)
        self.assertIn('single large tree', text)
        self.assertIn('ALREADY DONE: b1-arrive, b2-face', text)
        self.assertIn('LAST RESULT: walked 6 m', text)
        self.assertNotIn('Climb the tree trunk', text)   # next block never leaks

    def test_brief_out_of_range(self):
        with self.assertRaises(GuideError):
            brief(load_guide(SAMPLE), 5)

    def test_manual_evidence_says_so(self):
        guide = parse_guide({'schema_version': 1, 'route_id': 'r', 'blocks': [
            {'id': 'b1', 'kind': 'interact', 'text': 'open', 'prompt': 'F',
             'evidence': {'kind': 'manual'}}]})
        self.assertIn('operator confirmation', brief(guide, 0))


class RoundTripTests(TestCase):
    def test_parsed_block_serializes_without_losing_requirements(self):
        raw = {'id': 'b7', 'kind': 'goto', 'text': 'walk to the ledge',
               'cue': 'cracked stone', 'approach_m': 6, 'on_fail': 'replan',
               'evidence': {'kind': 'prompt', 'contains': '宝箱'}}
        again = parse_block(parse_block(raw).as_dict())
        self.assertEqual(again, parse_block(raw))
        self.assertEqual(json.loads(json.dumps(raw))['id'], 'b7')
