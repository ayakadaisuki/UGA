"""Execution-layer tests: verb bounds, the policy seam and release guarantees."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image

from uga.executor import Executor, PolicyReply, tool_schemas
from uga.guide import load_guide, parse_guide
from uga.movement import InputRefused, MoveStatus
from uga.quest_vision import Label

FRAME = Image.new('RGB', (640, 360))


def driver():
    d = Mock()
    d.target = 'target'
    d.stop_requested.return_value = False
    d.is_target_active.return_value = True
    d.desktop.place_cursor_at_client.side_effect = (
        lambda ref, x, y: (round(x * 1920), round(y * 1080)))
    return d


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def tick(self, seconds):
        self.t += seconds


def scene(kind='world', text='与凯亚对话', npc=''):
    return SimpleNamespace(kind=kind, text=text, distance=None, npc=npc)


def executor(**kwargs):
    base = dict(driver=driver(), capture=lambda: FRAME, pause=lambda _: None)
    base.update(kwargs)
    return Executor(**base)


class VerbTests(TestCase):
    def test_observe_reports_scene_text_and_position(self):
        ex = executor(observe=lambda f: scene(), labels=lambda f: [Label('681米', (0, 0, 1, 1))],
                      locate=lambda f: (120.5, -300.0))
        out = ex.observe_now()
        self.assertTrue(out.ok)
        self.assertEqual(out.data['scene']['text'], '与凯亚对话')
        self.assertEqual(out.data['texts'], ['681米'])
        self.assertEqual(out.data['position'], [120.5, -300.0])

    def test_walk_bounds_and_key_vocabulary(self):
        ex = executor()
        self.assertIn('ms must be', ex.walk(['W'], 10).error)
        self.assertIn('ms must be', ex.walk(['W'], 9_000).error)
        self.assertIn('unknown movement key', ex.walk(['Q'], 300).error)
        self.assertIn('conflicting', ex.walk(['W', 'S'], 300).error)
        self.assertTrue(ex.walk(['W', 'D'], 400).ok)

    def test_preview_sends_nothing(self):
        ex = executor()
        out = ex._dispatch('walk', [{'op': 'hold', 'keys': ['W'], 'ms': 200}], preview=True)
        self.assertTrue(out.ok)
        ex.driver.execute.assert_not_called()

    def test_macro_rejects_unknown_op(self):
        self.assertIn('unknown op', executor().macro([{'op': 'teleport-away'}]).error)

    def test_teleport_without_a_backend_says_so(self):
        out = executor().jump_to('dock', preview=False)
        self.assertFalse(out.ok)
        self.assertIn('no_teleport_backend', out.error)

    def test_tool_schema_is_wellformed(self):
        schemas = tool_schemas()
        self.assertEqual(len(schemas), 11)
        for entry in schemas:
            self.assertEqual(entry['type'], 'function')
            self.assertIn('name', entry['function'])
            self.assertEqual(entry['function']['parameters']['type'], 'object')


class ProofTests(TestCase):
    def test_ocr_toast_prompt_and_manual(self):
        ex = executor(labels=lambda f: [Label('获得 · 原石 x2', (0, 0, 1, 1))])
        guide = parse_guide({'schema_version': 1, 'route_id': 'r', 'blocks': [
            {'id': 'a', 'kind': 'interact', 'text': 't', 'prompt': 'F',
             'evidence': {'kind': 'toast', 'contains': '获得'}},
            {'id': 'b', 'kind': 'interact', 'text': 't', 'prompt': 'F',
             'evidence': {'kind': 'toast', 'contains': '成就'}},
            {'id': 'c', 'kind': 'interact', 'text': 't', 'prompt': 'F',
             'evidence': {'kind': 'manual'}},
            {'id': 'd', 'kind': 'interact', 'text': 't', 'prompt': 'F',
             'evidence': {'kind': 'prompt', 'contains': '贝拉特'}},
        ]})
        self.assertTrue(ex.proof(guide.block(0), frame=FRAME).satisfied)
        self.assertFalse(ex.proof(guide.block(1), frame=FRAME).satisfied)
        manual = ex.proof(guide.block(2), frame=FRAME)
        self.assertTrue(manual.undecided)
        with_prompt = executor(observe=lambda f: scene(npc='贝拉特'))
        self.assertTrue(with_prompt.proof(guide.block(3), frame=FRAME).satisfied)


class AdvanceTests(TestCase):
    def guide(self):
        return parse_guide({'schema_version': 1, 'route_id': 'r', 'blocks': [
            {'id': 'walk', 'kind': 'goto', 'text': 'go to the tree', 'cue': 'a tree',
             'budget_s': 30, 'evidence': {'kind': 'prompt', 'contains': '宝箱'}},
            {'id': 'open', 'kind': 'interact', 'text': 'open it', 'prompt': 'F 宝箱',
             'evidence': {'kind': 'toast', 'contains': '获得'}},
        ]})

    def test_closed_loop_needs_a_policy(self):
        out = executor().advance(self.guide(), 0)
        self.assertFalse(out.ok)
        self.assertIn('policy_required', out.error)

    def test_visible_evidence_ends_the_block_without_asking_the_model(self):
        asked = []
        ex = executor(observe=lambda f: scene(npc='宝箱'),
                      policy=lambda f, t: asked.append(t) or PolicyReply(done=True))
        out = ex.advance(self.guide(), 0)
        self.assertTrue(out.ok, out.error)
        self.assertEqual(asked, [])          # the frame already proved it
        ex.driver.execute.assert_not_called()

    def test_policy_done_without_visible_evidence_is_rejected(self):
        replies = [PolicyReply(done=True), PolicyReply(done=True)]
        ex = executor(observe=lambda f: scene(npc=''),
                      policy=lambda f, t: replies.pop(0) if replies else PolicyReply())
        clock = Clock()
        ex.clock = clock
        out = ex.advance(self.guide(), 0)
        self.assertFalse(out.ok)
        claimed = [r for r in out.data['trail'] if r['op'] == 'done_claim']
        self.assertTrue(claimed and not claimed[0]['satisfied'])

    def test_policy_steps_run_then_proof_closes_the_block(self):
        seen = {'n': 0}

        def observe(frame):
            seen['n'] += 1
            return scene(npc='宝箱' if seen['n'] > 1 else '')

        ex = executor(observe=observe,
                      policy=lambda f, t: PolicyReply(steps=(Mock(name='step'),), note='walking'))
        out = ex.advance(self.guide(), 0)
        self.assertTrue(out.ok, out.error)
        self.assertEqual(out.data['rounds'], 2)
        self.assertTrue(calls := [r for r in out.data['trail'] if r['op'] == 'policy'])
        self.assertEqual(calls[0]['note'], 'walking')

    def test_budget_exhaustion_stops_the_run(self):
        clock = Clock()

        def policy(f, t):
            clock.tick(40)
            return PolicyReply()

        ex = executor(observe=lambda f: scene(), policy=policy, clock=clock)
        out = ex.advance(self.guide(), 0)
        self.assertFalse(out.ok)
        self.assertIn('budget', out.error)

    def test_guard_failure_is_reported_as_refused_input(self):
        def guard():
            raise InputRefused(MoveStatus.TARGET_INACTIVE)

        ex = executor(observe=lambda f: scene(), guard=guard,
                      policy=lambda f, t: PolicyReply(steps=(Mock(name='step'),)))
        out = ex.advance(self.guide(), 0)
        self.assertFalse(out.ok)
        self.assertIn('input refused', out.error)
        ex.driver.execute.assert_not_called()

    def test_open_loop_block_dispatches_and_verifies(self):
        ex = executor(labels=lambda f: [Label('获得 · 原石', (0, 0, 1, 1))])
        out = ex.advance(self.guide(), 1)
        self.assertTrue(out.ok, out.error)
        ex.driver.press.assert_called_with('F')

    def test_run_route_stops_at_first_failure(self):
        guide = self.guide()
        ex = executor(observe=lambda f: scene(npc='宝箱'),
                      policy=lambda f, t: PolicyReply(done=True))
        result = ex.run_route(guide)
        self.assertEqual(result['stop'], 'completed')
        self.assertEqual(result['done'], ['walk', 'open'])


class VisualContextAndSchemaTests(TestCase):
    def test_missing_locator_is_not_misreported_as_failed_minimap_match(self):
        self.assertEqual(
            executor().position_text(None),
            'no reference locator attached — inspect the screenshot and HUD state directly')
        with_locator = executor(locate=lambda _frame: None)
        self.assertEqual(
            with_locator.position_text(None),
            'unknown — the mini-map did not match; release keys and re-look')

    def test_observe_includes_hud_and_ignores_unsupported_mock_frames(self):
        out = executor().observe_now(frame=FRAME)
        self.assertTrue(out.ok)
        self.assertIn('hud', out.data)
        self.assertIn('spatial', out.data)
        self.assertEqual(set(out.data['hud']), {
            'ui_mode', 'minimap_present', 'hp_bar_present', 'hp_ratio',
            'low_hp', 'f_prompt_visible', 'f_prompt_text'})
        self.assertFalse(out.data['hud']['f_prompt_visible'])
        self.assertIsNone(out.data['hud']['f_prompt_text'])

        mock_frame = SimpleNamespace(size=(640, 360))
        mock_out = executor().observe_now(frame=mock_frame)
        self.assertTrue(mock_out.ok)
        self.assertNotIn('hud', mock_out.data)

    def test_tool_names_stay_fixed_and_visual_movement_schema_is_current(self):
        schemas = {item['function']['name']: item['function']
                   for item in tool_schemas()}
        self.assertEqual(len(schemas), 11)
        self.assertEqual(set(schemas), {
            'uga_kb_search', 'uga_observe', 'uga_zoom', 'uga_walk', 'uga_lumine2_move', 'uga_look',
            'uga_interact', 'uga_macro', 'uga_teleport', 'uga_survey', 'uga_done'})
        zoom = schemas['uga_zoom']['parameters']
        self.assertEqual(zoom['required'], ['at'])
        self.assertFalse(zoom['additionalProperties'])
        self.assertEqual((zoom['properties']['scale']['minimum'],
                          zoom['properties']['scale']['maximum']), (1.5, 6.0))
        survey = schemas['uga_survey']['parameters']
        self.assertEqual(survey['required'], ['landmarks', 'chosen_target'])
        self.assertEqual((survey['properties']['landmarks']['minItems'],
                          survey['properties']['landmarks']['maxItems']), (1, 5))

        observe = schemas['uga_observe']['description']
        self.assertIn('already attaches the latest screenshot and HUD state', observe)
        self.assertIn('Do not call uga_observe routinely', observe)
        walk = schemas['uga_walk']['description']
        self.assertIn('<5m', walk)
        self.assertIn('medium/long', walk)
        self.assertIn('5-20m', walk)
        self.assertIn('uga_lumine2_move', walk)
        move = schemas['uga_lumine2_move']
        self.assertIn('Lumine2', move['description'])
        self.assertIn('target must already be visible', move['description'])
        self.assertIn('concrete visual features', move['description'])
        self.assertIn('10-14 batches', move['description'])
        self.assertIn('handoff=true', move['description'])
        self.assertIn('net_walk_batches=0', move['description'])
        self.assertEqual(move['parameters']['required'], ['objective'])
        move_properties = move['parameters']['properties']
        self.assertEqual((move_properties['objective']['minLength'],
                          move_properties['objective']['maxLength']), (1, 400))
        self.assertEqual((move_properties['max_batches']['minimum'],
                          move_properties['max_batches']['maximum']), (1, 16))
        self.assertEqual(move_properties['visible_landmark']['minLength'], 1)
        self.assertEqual(move_properties['visible_landmark']['maxLength'], 120)
        self.assertEqual(move_properties['screen_bearing']['enum'], [
            'center', 'front_left', 'front_right', 'down_ahead', 'up_ahead'])

        look = schemas['uga_look']['description']
        self.assertIn('-400..+400', look)
        self.assertIn('|dx| <= 350', look)
        self.assertIn('+/-900 blind turns', look)

    def test_macro_schema_describes_all_bounded_step_fields(self):
        macro = {item['function']['name']: item['function']
                 for item in tool_schemas()}['uga_macro']
        item = macro['parameters']['properties']['steps']['items']
        self.assertEqual(item['required'], ['op'])
        self.assertFalse(item['additionalProperties'])
        properties = item['properties']
        self.assertEqual(properties['op']['enum'], [
            'wait', 'hold', 'tap', 'click', 'double_click', 'drag',
            'scroll', 'look', 'chunk'])
        self.assertEqual((properties['keys']['minItems'], properties['keys']['maxItems']), (1, 4))
        self.assertIn('"one" through "four"', properties['keys']['description'])
        self.assertIn('"1" through "4"', properties['keys']['description'])
        self.assertIn('"Four" means F4', properties['keys']['description'])
        self.assertEqual((properties['ms']['minimum'], properties['ms']['maximum']), (0, 8000))
        for name in ('at', 'to'):
            self.assertEqual((properties[name]['minItems'], properties[name]['maxItems']), (2, 2))
            self.assertEqual((properties[name]['items']['minimum'],
                              properties[name]['items']['maximum']), (0, 1))
        for name in ('dx', 'dy'):
            self.assertEqual((properties[name]['minimum'], properties[name]['maximum']), (-900, 900))
        self.assertEqual((properties['notches']['minimum'], properties['notches']['maximum']), (-5, 5))
        self.assertEqual((properties['steps']['minimum'], properties['steps']['maximum']), (2, 40))
        self.assertEqual(properties['action']['type'], 'string')
