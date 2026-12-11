import unittest
from uga.gs_protocol import parse_action
from uga.gs_window import bindings, choose


def c(keys, mouse='0 0 0'):
    return parse_action('<|action_start|>'+mouse+' ; '+' ; '.join(keys)+'<|action_end|>')


def opts(*ids):
    return [{'id':v,'description':v} for v in ids]


class WindowBridgeTests(unittest.TestCase):
    def test_only_currently_anchored_bindings(self):
        buttons=opts('click_events','close_panel','wait')
        self.assertEqual(bindings('inspect',buttons),{'one':'click_events','Esc':'close_panel'})
        self.assertEqual(choose('inspect',c(['one']*6),buttons),'click_events')
        for key in ('two','One','LB','W'):
            with self.assertRaises(ValueError): choose('inspect',c([key]*6),buttons)

    def test_no_compound_press_or_scroll_projected(self):
        for action in (c(['W D']*6),c(['W']*6,'1 0 0'),c(['W','','W','','','']),c(['']*6,'0 0 1')):
            with self.assertRaises(ValueError): choose('walk',action,opts('move_forward','wait'))
        self.assertEqual(choose('walk',c(['W']*6),opts('move_forward')),'move_forward')
        self.assertEqual(choose('walk',c(['']*6,'-10 0 0'),opts('look_left')),'look_left')

    def test_wrong_scene_no_motion_or_virtual_ui(self):
        with self.assertRaises(ValueError): choose('walk',c(['A']*6),opts('wait'))
        with self.assertRaises(ValueError): choose('inspect',c(['one']*6),opts('wait'))
