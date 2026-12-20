import json
from pathlib import Path
from unittest import TestCase

from uga.follow_guide import FollowGuideError, load_follow_guide

ROOT = Path(__file__).resolve().parents[1]
RIVER = ROOT / 'guides' / 'follow' / 'inexhaustible-rivers.json'
GRINN = ROOT / 'guides' / 'follow' / 'grinn-npc-short.json'


class FollowGuideTests(TestCase):
    def test_river_route_and_sidecar_load(self):
        route = load_follow_guide(RIVER)
        self.assertEqual(route.guide.route_id, 'river-first-mirror-run')
        start = route.block('river-upper-79m-start')
        self.assertTrue(start.runnable)
        self.assertEqual(start.metadata['status'], 'historical-local-only')
        self.assertEqual(start.block.bearing, 215)
        self.assertTrue(any(ref['image'].endswith('qwen4-jwrngl1i/041-after.jpg') for ref in start.references))
        self.assertTrue(any(ref['image'].endswith('qwen4-jwrngl1i/080-after.jpg') and
                            ref.get('role') == 'arrival' for ref in start.references))
        self.assertTrue(route.runnable('river-first-mirror'))
        self.assertTrue(route.block('river-first-use').metadata['wake_before_interact'])
        self.assertIn('outgoing-light-ray', route.block('river-first-mirror').metadata['visual_affordances'])
        self.assertEqual(route.block('river-first-mirror').references[0]['verification'], 'verified-historical')
        self.assertEqual(sum(b.id == 'river-first-exit' for b in route.guide.blocks), 1)

    def test_only_final_stair_views_can_witness_arrival(self):
        route = load_follow_guide(RIVER)
        for block, timestamp in [('river-short-stairs', '15:59'), ('river-blueprint-stairs', '16:19')]:
            refs = route.block(block).references
            arrivals = [r['timestamp'] for r in refs if r.get('role') == 'arrival' and r.get('roi_norm')]
            self.assertEqual(arrivals, [timestamp])
            self.assertEqual(refs[0]['role'], 'navigation-reference')
            self.assertTrue(refs[0]['path_hint'])

    def test_historical_is_not_live_success(self):
        route = load_follow_guide(RIVER)
        self.assertEqual(route.block('river-first-use').metadata['status'], 'verified-historical')
        self.assertIn('reference-image-only', route.block('river-first-use').references[0]['coordinate_scope'])
        self.assertEqual(route.block('river-quest-completion').metadata['acceptance'][0]['title'], '不可使一切江河干涸')
        self.assertEqual(route.block('river-quest-completion').metadata['acceptance'][0]['text'], '任务完成')

    def test_river_sidecar_ids_match_route_without_duplicate_keys(self):
        route_doc = json.loads(RIVER.read_text(encoding='utf-8'))
        sidecar_path = RIVER.with_name(RIVER.stem + '.follow.json')

        def reject_duplicates(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f'duplicate JSON key: {key}')
                result[key] = value
            return result

        sidecar = json.loads(sidecar_path.read_text(encoding='utf-8'), object_pairs_hook=reject_duplicates)
        route_ids = {block['id'] for block in route_doc['blocks']}
        self.assertEqual(set(sidecar['blocks']), route_ids)
        self.assertLessEqual(set(sidecar['references']), route_ids)
        self.assertEqual(len(route_doc['blocks']), len(route_ids))

    def test_first_copy_relay_is_not_quest_completion(self):
        route = load_follow_guide(RIVER)
        relay_refs = route.block('river-copy-one-beam').references
        self.assertTrue(any(ref['image'].endswith('surveys/scan-nh0ekw72/burst-1.jpg') for ref in relay_refs))
        relay_meta = route.block('river-copy-one-beam').metadata
        self.assertEqual(relay_meta['status'], 'historical-local-only')
        self.assertEqual(relay_meta['acceptance'][0]['predicate'], 'window-relay-response')
        self.assertTrue({'socket-context', 'success-speaker', 'success-line'} <= {ref['role'] for ref in relay_refs})
        positives = {ref['image'] for ref in relay_refs if ref.get('role') == 'positive-example' and ref.get('match') == 'positive'}
        self.assertEqual(positives, {f'artifacts/follow-validation-20261210/surveys/scan-nh0ekw72/burst-{i}.jpg' for i in range(4)})
        self.assertIn('does not establish', relay_meta['acceptance'][0]['description'])
        self.assertEqual(route.block('river-quest-completion').metadata['acceptance'][0]['type'], 'quest-completion')

    def test_copy_two_takeoff_action_preserves_landing_guard(self):
        route = load_follow_guide(RIVER)
        actions = route.block('river-copy-two-land').available_actions
        self.assertIn('launch-visible-glide', actions)
        self.assertIn('glide-only-with-visible-landing', actions)
        self.assertEqual(route.block('river-copy-two-land').metadata['status'], 'reference')

    def test_mirror_use_blocks_require_exact_prompt_and_object(self):
        route = load_follow_guide(RIVER)
        use_blocks = ('river-first-use', 'river-copy-one-use', 'river-copy-two-use', 'river-lower-use')
        for block_id in use_blocks:
            with self.subTest(block=block_id):
                block = route.block(block_id)
                gates = [item for item in block.metadata['acceptance'] if item.get('phase') == 'pre']
                self.assertEqual(len(gates), 1)
                self.assertEqual(gates[0]['type'], 'prompt+object')
                self.assertEqual(gates[0]['prompt'], 'F 使用')
                self.assertEqual(gates[0]['object_role'], 'object')
                self.assertTrue(any(ref.get('role') == 'object' and ref.get('roi_norm') for ref in block.references))
                self.assertIn('single-interaction-if-gated', block.available_actions)

        # The first copy is already present and protected; it must never gain a
        # build action just because an F prompt is absent from one observation.
        for block_id in ('river-copy-one-check', 'river-copy-one', 'river-copy-one-use'):
            block = route.block(block_id)
            self.assertTrue(block.metadata['protected_existing_entity'])
            self.assertFalse(block.metadata['rebuild_allowed'])
            self.assertNotIn('build-if-missing', block.available_actions)
        first_copy = route.block('river-copy-one-use')
        self.assertTrue(any(ref.get('role') == 'prompt-key' for ref in first_copy.references))
        self.assertTrue(any(ref.get('role') == 'object' and ref.get('roi_norm') == [0.455, 0.086, 0.779, 0.405]
                            for ref in first_copy.references))

    def test_second_copy_build_is_external_permit_gated(self):
        route = load_follow_guide(RIVER)
        block = route.block('river-copy-two-check')
        policy = block.metadata['construction_policy']
        self.assertIn('build-if-missing', block.available_actions)
        self.assertTrue(policy['only_if_missing'])
        self.assertTrue(policy['requires_external_reviewed_live_permit'])
        self.assertEqual(policy['max_placements'], 1)
        self.assertEqual(policy['existing_entity_or_F_use'], 'use-existing-never-build')
        self.assertEqual(policy['no_permit'], 'stop')
        self.assertEqual(policy['unknown_state'], 'stop')
        self.assertFalse(policy['remove_existing'])
        self.assertEqual(block.metadata['status'], 'reference')

    def test_landing_evidence_roles_are_distinct_and_honest(self):
        route = load_follow_guide(RIVER)
        land = route.block('river-copy-two-land')
        roles = {ref.get('role') for ref in land.references}
        self.assertTrue({'arrival', 'landing-contact', 'ground-control'} <= roles)
        self.assertEqual(land.metadata['status'], 'reference')
        contact = next(ref for ref in land.references if ref.get('role') == 'landing-contact')
        control = next(ref for ref in land.references if ref.get('role') == 'ground-control')
        self.assertNotEqual(contact['roi_norm'], control['roi_norm'])
        self.assertNotEqual(contact['role'], control['role'])

        lower = route.block('river-lower-mirror')
        lower_roles = {ref.get('role') for ref in lower.references}
        self.assertNotIn('landing-contact', lower_roles)
        self.assertNotIn('ground-control', lower_roles)
        self.assertIn('intentionally absent', lower.metadata['evidence_note'])

    def test_mirror_templates_match_reviewed_interaction_frames(self):
        from PIL import Image
        from uga import follow_witness

        route = load_follow_guide(RIVER)
        copy_one = 'artifacts/follow-validation-20261210/far-relay-run/follow-9xew6oud/003-current.jpg'
        video = 'artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis/'
        cases = [
            ('river-copy-one-check', copy_one),
            ('river-copy-one', copy_one),
            ('river-copy-one-use', copy_one),
            ('river-copy-two-use', video + 'current_1023000.jpg'),
            ('river-copy-two-use', video + 'current_1029000.jpg'),
            ('river-lower-use', video + 'current_1049000.jpg'),
        ]
        for block_id, image_path in cases:
            with self.subTest(block=block_id, image=image_path), Image.open(ROOT / image_path) as image:
                refs = route.block(block_id).references
                self.assertGreaterEqual(follow_witness.supported_object(image, refs).score, 0.82)
                self.assertTrue(follow_witness.prompt(image, '使用', refs)['ok'])

    def test_landing_templates_reject_airborne_reference_frames(self):
        from PIL import Image
        from uga import follow_witness

        route = load_follow_guide(RIVER)
        refs = route.block('river-copy-two-land').references
        video = ROOT / 'artifacts/video-guides-20261207/BV1KBxS6DEAC/analysis'
        with Image.open(video / 'current_1023000.jpg') as image:
            self.assertTrue(follow_witness.grounded_arrival(image, refs)['ok'])
        for name in ('current_1017000.jpg', 'current_1019000.jpg', 'current_1029000.jpg'):
            with self.subTest(image=name), Image.open(video / name) as image:
                self.assertFalse(follow_witness.grounded_arrival(image, refs)['ok'])

    def test_distinct_npc_route_has_prompt_reference(self):
        route = load_follow_guide(GRINN)
        self.assertEqual(route.guide.route_id, 'grinn-npc-short')
        self.assertFalse(any('outgoing-light-ray' in route.metadata.get('blocks', {}).get(b.id, {}).get('visual_affordances', []) for b in route.guide.blocks))
        refs = route.block('grinn-talk').references
        self.assertTrue(any(ref['role'] == 'prompt' and ref['roi_norm'] == [0.627, 0.478, 0.669, 0.522] for ref in refs))

    def test_unknown_sidecar_block_rejected(self):
        sidecar = ROOT / 'guides' / 'follow' / '_bad.follow.json'
        sidecar.write_text(json.dumps({'version': 1, 'blocks': {'no-such': {}}, 'references': {}}), encoding='utf-8')
        try:
            with self.assertRaises(FollowGuideError):
                load_follow_guide(RIVER, metadata_path=sidecar)
        finally:
            sidecar.unlink()
