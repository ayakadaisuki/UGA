"""The fixed-author workflow: it must trace evidence, and it must refuse to upgrade.

Three regressions, in the order the task cares about:

1. building from the existing P28 material records real line numbers, and the
   shipped example stays ``draft`` because nobody wrote down the uploader's UID;
2. with a recorded UID and a clean registry, the same manifest promotes;
3. an untrusted source, a mislabelled narration, an evidence line that does not
   contain the quote, or an out-of-date pipeline each keep it at ``draft``.
"""

import copy
import json
from unittest import TestCase
from pathlib import Path

from uga.guide_source import (GuideSourceError, NARRATION, OBSERVATION, VERSION,
                              build_manifest, load_policy, promote, validate, WORKFLOW)

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / 'data' / 'guides' / 'snezhnaya-shrine-04.json'
SOURCES = WORKFLOW / 'snezhnaya-shrine-04.sources.json'
CLAIMS = WORKFLOW / 'snezhnaya-shrine-04.claims.json'
ASR = ROOT / 'artifacts/video/p28.asr.txt'


def load_docs():
    guide = json.loads(GUIDE.read_text(encoding='utf-8'))
    sources = json.loads(SOURCES.read_text(encoding='utf-8'))
    claims = json.loads(CLAIMS.read_text(encoding='utf-8'))['claims']
    return guide, sources, claims


class BuildTests(TestCase):
    def test_built_evidence_is_a_real_line_in_the_source(self):
        guide, sources, claims = load_docs()
        manifest = build_manifest(guide, sources['sources'], claims,
                                  sources['author'], policy=load_policy())
        self.assertEqual(manifest['pipeline'], VERSION)
        lines = ASR.read_text(encoding='utf-8').splitlines()
        for claim in manifest['claims']:
            evidence = claim['evidence']
            if not evidence.get('quote'):
                continue
            cited = evidence['lines']
            self.assertTrue(cited, claim['block'])
            self.assertTrue(any(evidence['quote'] in lines[number - 1] for number in cited),
                            f"{claim['block']} cites {cited} but the quote is not there")
        # b2-west is spoken in the same breath as the staircase, line 16.
        west = next(claim for claim in manifest['claims'] if claim['block'] == 'b2-west')
        self.assertEqual(west['evidence']['lines'], [16])
        self.assertEqual(west['source_kind'], NARRATION)

    def test_a_quote_that_is_not_in_the_source_is_an_error_not_a_downgrade(self):
        guide, sources, claims = load_docs()
        broken = copy.deepcopy(claims)
        broken[0]['quote'] = '这句话不在语音文本里'
        with self.assertRaises(GuideSourceError):
            build_manifest(guide, sources['sources'], broken, sources['author'],
                           policy=load_policy())


class PromotionTests(TestCase):
    def setUp(self):
        self.policy = load_policy()
        self.guide, self.sources, self.claims = load_docs()

    def manifest(self, author=None):
        return build_manifest(self.guide, self.sources['sources'], self.claims,
                             author if author is not None else self.sources['author'],
                             policy=self.policy)

    def test_the_shipped_example_stays_draft_for_the_missing_uid(self):
        decision = promote(self.manifest(), self.policy)
        self.assertEqual(decision['status'], 'draft')
        self.assertFalse(decision['promotable'])
        self.assertTrue(any('author uid' in problem for problem in decision['problems']))
        # Nothing else should be blocking: the example is well traced.
        self.assertEqual(len(decision['problems']), 1)

    def test_a_recorded_uid_promotes_only_when_the_registry_confirms_it(self):
        author = {'bvid': 'BV1BMgj6MEz4', 'uid': 4006840, 'display': 'recorded locally'}
        # A self-reported UID with no registry row cannot be checked, so it is refused.
        refused = promote(self.manifest(author), self.policy)
        self.assertEqual(refused['status'], 'draft')
        self.assertTrue(any('self-reported' in problem for problem in refused['problems']),
                        refused['problems'])
        # With a local registry entry saying the same thing, the same manifest promotes.
        policy = copy.deepcopy(self.policy)
        policy['author_registry']['by_bvid'] = {'BV1BMgj6MEz4': {'uid': 4006840}}
        self.assertEqual(promote(self.manifest(author), policy)['status'], 'draft')
        policy['fixed_author_uid'] = 4006840
        decision = promote(self.manifest(author), policy)
        self.assertEqual(decision['status'], 'authoritative', decision['problems'])
        self.assertTrue(decision['promotable'])

    def test_an_unknown_bvid_cannot_bless_any_uid(self):
        # The failure this closes: a manifest for a BVID the registry has never heard
        # of, carrying a made-up UID, used to pass because "no mapping" read as "fine".
        manifest = self.manifest({'bvid': 'BV0000000000', 'uid': 1234567})
        policy = copy.deepcopy(self.policy)
        policy['author_registry']['by_bvid'] = {'BV1BMgj6MEz4': {'uid': 4006840}}
        problems = validate(manifest, policy)
        self.assertTrue(any('self-reported' in problem for problem in problems), problems)
        self.assertEqual(promote(manifest, policy)['status'], 'draft')

    def test_an_empty_manifest_cannot_promote(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': None})
        manifest['claims'] = []
        manifest['sources'] = []
        problems = validate(manifest, self.policy)
        self.assertTrue(any('no claims' in problem for problem in problems), problems)
        self.assertTrue(any('no sources' in problem for problem in problems), problems)
        self.assertEqual(promote(manifest, self.policy)['status'], 'draft')

    def test_a_citation_outside_the_repository_is_refused(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': None})
        manifest['sources'][0]['file'] = '../../etc/passwd'
        problems = validate(manifest, self.policy)
        self.assertTrue(any('outside the repository' in problem for problem in problems),
                        problems)

    def test_a_claim_may_not_disagree_with_its_source_kind(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': None})
        claim = next(c for c in manifest['claims'] if c['block'] == 'b2-west')
        claim['source_kind'] = OBSERVATION          # source is the ASR, not the frames
        problems = validate(manifest, self.policy)
        self.assertTrue(any('calls its source' in problem for problem in problems), problems)

    def test_an_untrusted_source_blocks_promotion(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': 4006840})
        manifest['sources'][0]['trusted'] = False
        manifest['sources'][0]['untrusted_reason'] = 'ASR 稿件与画面对不上'
        problems = validate(manifest, self.policy)
        self.assertTrue(any('untrusted' in problem for problem in problems), problems)
        self.assertEqual(promote(manifest, self.policy)['status'], 'draft')

    def test_narration_cannot_be_relabelled_as_observation(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': 4006840})
        claim = next(c for c in manifest['claims'] if c['block'] == 'b2-west')
        claim['source_kind'] = OBSERVATION
        problems = validate(manifest, self.policy)
        # A quoted transcript is not a picture: observation must name a frame.
        self.assertTrue(any('names no frame' in problem for problem in problems), problems)
        self.assertEqual(promote(manifest, self.policy)['status'], 'draft')

    def test_a_frame_cannot_prove_a_game_action(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': 4006840})
        claim = next(c for c in manifest['claims'] if c['block'] == 'b7-open')
        claim['proves'] = 'action'
        problems = validate(manifest, self.policy)
        self.assertTrue(any('prove a game action' in problem for problem in problems),
                        problems)

    def test_an_edited_line_number_is_caught(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': 4006840})
        claim = next(c for c in manifest['claims'] if c['block'] == 'b4-lamp')
        claim['evidence']['lines'] = [1]
        problems = validate(manifest, self.policy)
        self.assertTrue(any('do not\ncontain' in problem or 'not contain' in problem
                            for problem in problems), problems)

    def test_an_old_pipeline_is_refused(self):
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': 4006840})
        manifest['pipeline'] = 'guide-workflow/0'
        problems = validate(manifest, self.policy)
        self.assertTrue(any('pipeline' in problem for problem in problems), problems)

    def test_an_unrecorded_block_is_reported(self):
        guide, sources, claims = load_docs()
        dropped = [claim for claim in claims if claim['block'] != 'b5-south']
        manifest = build_manifest(guide, sources['sources'], dropped,
                                 {'bvid': 'BV1BMgj6MEz4', 'uid': 4006840},
                                 policy=self.policy)
        self.assertEqual(manifest['untraced_blocks'], ['b5-south'])
        self.assertTrue(any('b5-south' in problem
                            for problem in promote(manifest, self.policy)['problems']))

    def test_a_conflicting_registry_entry_is_caught(self):
        policy = copy.deepcopy(self.policy)
        policy['author_registry']['by_bvid'] = {'BV1BMgj6MEz4': {'uid': 4006840}}
        manifest = self.manifest({'bvid': 'BV1BMgj6MEz4', 'uid': 9999999})
        problems = validate(manifest, policy)
        self.assertTrue(any('disagrees with the registry' in problem for problem in problems),
                        problems)