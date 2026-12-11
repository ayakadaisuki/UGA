"""Tests for the verification/admission side; never launches a browser or sends keys."""
import unittest
from unittest.mock import Mock, patch

from uga.gameworld_env import Episode, GAME, check_policy, scene, verify
from uga.gs_protocol import parse_action


def state(**changes):
    return dict({'game': GAME, 'frozen': True, 'terminal': False, 'menu': False, 'status': 'playing',
                 'inventory': False, 'locked': True, 'crosshair': True, 'needs_click': False, 'seed': 42,
                 'position':[0,0,0], 'angles':[0,0], 'slot':0, 'highlighted':0}, **changes)


def chunk(key='', mouse='0 0 0'):
    return parse_action(f'<|action_start|>{mouse} ; ' + ' ; '.join([key]*6) + '<|action_end|>')


class GameWorldTest(unittest.TestCase):
    def test_novelty_filter_never_counts_a_proposal_as_a_visit(self):
        from uga.gs_gameworld import unvisited_slots
        known={1,3}
        self.assertEqual(unvisited_slots(state(slot=0, highlighted=0),known),('three','five'))
        self.assertEqual(known,{1,3})
        with self.assertRaisesRegex(ValueError,'unverified'):
            unvisited_slots(state(slot=0, highlighted=1),known)

    def test_unknown_or_menus_reject_movement(self):
        for s in (state(game='other'), state(frozen=False), state(terminal=True), state(menu=True),
                  state(needs_click=True), state(inventory=True, status='paused')):
            with self.assertRaises(ValueError): check_policy('walk', s, chunk('W'))

    def test_phase_whitelists_and_single_ui_edge(self):
        check_policy('walk',state(),chunk('W'))
        check_policy('hotbar',state(),chunk('three'))
        for phase,k in [('walk','E'), ('walk','LB W'), ('inventory','three'), ('hotbar','E')]:
            with self.assertRaises(ValueError): check_policy(phase, state(), chunk(k))
        for ch in (chunk('two','1 0 0'),chunk('two three'),parse_action('<|action_start|>0 0 0 ; E ; ; E ; ; ; <|action_end|>')):
            with self.assertRaises(ValueError): check_policy('inventory' if 'E' in ch.history_text else 'hotbar',state(),ch)

    def test_horizontal_not_falling_and_slot_needs_highlight(self):
        self.assertEqual(verify('walk',state(),state(position=[0,-3,0]),chunk('W'))['movement'],'unknown')
        self.assertEqual(verify('walk',state(),state(position=[0,-3,1]),chunk('W'))['movement'],'confirmed')
        self.assertEqual(verify('hotbar',state(),state(slot=2),chunk('three'))['ui'],'unknown')
        self.assertEqual(verify('hotbar',state(),state(slot=2,highlighted=2),chunk('three'))['ui'],'hotbar_selection_confirmed')

    def test_inventory_requires_transition_and_game_confirmation(self):
        self.assertEqual(verify('inventory',state(),state(),chunk('E'))['ui'],'unknown')
        s=state(status='paused',inventory=True)
        self.assertEqual(scene(s),'inventory')
        self.assertEqual(verify('inventory',state(),s,chunk('E'))['ui'],'inventory_open_confirmed')
        self.assertEqual(verify('inventory',s,state(),chunk('E'))['ui'],'inventory_close_confirmed')

    def test_stale_frozen_frame_sends_nothing(self):
        page=Mock(); env=Episode(page)
        with patch.object(env,'witness',return_value=state(slot=1)),self.assertRaisesRegex(ValueError,'stale'):
            env.apply('walk',state(),chunk('W'))
        page.keyboard.down.assert_not_called();page.evaluate.assert_not_called()

    def test_interrupted_down_releases_and_pauses(self):
        page=Mock(); env=Episode(page); page.keyboard.down.side_effect=RuntimeError('driver')
        with patch.object(env,'witness',return_value=state()),self.assertRaisesRegex(RuntimeError,'driver'):
            env.apply('walk',state(),chunk('W'))
        page.keyboard.up.assert_called_once_with('KeyW'); page.evaluate.assert_called_with('window.__pauseGame()')

    def test_consecutive_bins_hold_once(self):
        page=Mock(); env=Episode(page)
        with patch.object(env,'witness',return_value=state()),patch('uga.gameworld_env.time.sleep'):
            env.apply('walk',state(),chunk('Right'))
        page.keyboard.down.assert_called_once_with('ArrowRight');page.keyboard.up.assert_called_once_with('ArrowRight')
