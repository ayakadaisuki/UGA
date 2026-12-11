import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from scripts import oasis_model_search as runner
from uga.chest_navigation import NavigationDecision
from uga.chest_search import ChestNavigationPolicy, search
from uga.guide import load_guide


class OasisNavigationRunnerTests(unittest.TestCase):
    def test_canonical_capture_normalizes_720p_and_rejects_unusable_aspect(self):
        target = runner.WindowRef.parse('123:0x456')
        source = Image.new('RGB', (1280, 720), 'navy')
        with patch('scripts.oasis_model_search.read_frame', return_value=source):
            normalized = runner.canonical_capture(target)
        self.assertEqual(normalized.size, (1920, 1080))
        self.assertEqual(normalized.getpixel((960, 540)), source.getpixel((640, 360)))
        with patch('scripts.oasis_model_search.read_frame', return_value=Image.new('RGB', (1280, 800))):
            with self.assertRaisesRegex(RuntimeError, 'unsupported native game capture'):
                runner.canonical_capture(target)

    def test_known_route_includes_only_bounded_guide_block_text(self):
        guide = load_guide(runner.ARENA)
        context = runner.known_route_context(guide)
        self.assertLessEqual(len(context), 1024)
        self.assertIn(guide.blocks[1].text, context)
        self.assertNotIn('Immediate start-stage instruction', context)
        self.assertNotIn('path_clear describes a walking route only', context)
        self.assertNotIn('cue', context)
        self.assertNotIn('35m', context)
        self.assertNotIn('terminal_offset', context)
        self.assertNotIn('user_hint', context)
        disclosure = runner.policy_disclosure(context)
        self.assertTrue(disclosure['route_or_reference_to_policy'])
        self.assertEqual(disclosure['known_route_context'], context)
        self.assertIn('known_route_guide_block_text', disclosure['policy_inputs'])
        self.assertNotIn('route_document', disclosure['not_policy_inputs'])
        self.assertIn('reference_images', disclosure['not_policy_inputs'])
        self.assertIn('witness_feedback', disclosure['not_policy_inputs'])
        gated = runner.policy_disclosure(context, forward_gate_admission=True)
        self.assertIn('independent_one_bit_forward_admission', gated['policy_inputs'])
        self.assertTrue(gated['forward_gate_admission_bit_to_policy'])
        self.assertNotIn('coordinates', gated['policy_inputs'])

    def test_known_route_context_rejects_oversized_guide_text(self):
        guide = SimpleNamespace(blocks=(SimpleNamespace(kind='goto', text='x' * 1025),))
        with self.assertRaisesRegex(ValueError, '1024'):
            runner.known_route_context(guide)

    def test_navigation_cli_defaults_and_known_route_are_bounded(self):
        args = runner.parse_args(['--target', '123:0x456', '--backend', 'navigation', '--known-route'])
        self.assertEqual(args.max_walk_ms, 5000)
        self.assertEqual(args.timeout, 30)
        options = runner.search_options(args)
        self.assertEqual(options['max_walk_ms'], 5000)
        self.assertTrue(options['require_forward_gate'])
        self.assertEqual(options['allowed_keys'], {'W'})
        self.assertEqual(options['setup_look_override'], ())
        self.assertTrue(options['replan_on_stale'])
        self.assertEqual(options['max_stale_replans'], 4)

    def test_navigation_without_known_route_still_gates_forward_but_keeps_random_setup(self):
        args = runner.parse_args(['--target', '123:0x456', '--backend', 'navigation'])
        options = runner.search_options(args)
        self.assertTrue(options['require_forward_gate'])
        self.assertEqual(options['allowed_keys'], {'W'})
        self.assertIsNone(options['setup_look_override'])
        self.assertFalse(args.known_route)

    def test_known_route_rejected_for_other_backends_before_desktop(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            runner.parse_args(['--target', '123:0x456', '--backend', 'json', '--known-route'])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('--known-route', stderr.getvalue())

    def test_search_report_discloses_route_context_without_witness_feedback(self):
        class Client:
            def act(self, frame, *, context=''):
                self.context = context
                return NavigationDecision(0, 0, 'interaction', .9, True,
                                          'exquisite_chest', True)

        client = Client()
        policy = ChestNavigationPolicy(client, route_context='只按当前画面核验楼梯右侧路线。',
                                       align_before_walk=True)
        frame = Image.effect_noise((1920, 1080), 100).convert('RGB')
        with TemporaryDirectory() as directory:
            report = search(policy, lambda: frame,
                            lambda current, held: {'safe': True, 'arrived': False},
                            Path(directory) / 'trial', max_steps=1, seconds=30)
        self.assertTrue(report['route_or_reference_to_policy'])
        self.assertFalse(report['witness_feedback_to_policy'])
        self.assertIn('只按当前画面核验楼梯右侧路线。', client.context)
        self.assertEqual(report['stop'], 'model_finish_unverified')

    def test_walk_budget_validation_and_map_metadata_fingerprint(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            runner.parse_args(['--target', '123:0x456', '--backend', 'navigation', '--max-walk-ms', '0'])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('walk-ms', stderr.getvalue())
        fingerprints = runner.fingerprints()
        self.assertIn('data\\ui\\oasis-chests\\oasis-map-reference.json', fingerprints)


if __name__ == '__main__':
    unittest.main()
