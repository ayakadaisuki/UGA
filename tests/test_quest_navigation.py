import unittest
from unittest.mock import Mock, patch

from uga.quest_navigation import QuestDirectionTracker, quest_direction, teleport_to_quest, waypoint_targets


class QuestTests(unittest.TestCase):
    @patch('uga.quest_navigation.read_quest_tracker')
    @patch('uga.quest_navigation.read_marker_distance')
    @patch('uga.quest_navigation.inspect_spatial')
    def test_adjacent_frames_and_loss(self, inspect, distance, tracker):
        left = dict(visible=True, at=[.3, .6], screen_bearing='front_left', distance_label=True)
        arrow = dict(left, direction_only=True, arrow_dx_dy=[18, -20], at=[.2, .1])
        inspect.side_effect = [{'quest_marker': left}, {'quest_marker': arrow},
                               {'quest_marker': None, 'in_quest_area': True}, {}, {'quest_marker': left}]
        session = QuestDirectionTracker()
        first = session.update(1)
        self.assertEqual(first['direction'], '左')
        first['xy'][0] = .7
        second = session.update(2)
        self.assertEqual(second['direction'], '右上')
        self.assertTrue(second['offscreen'])
        self.assertEqual(second['delta_xy'], [-.1, -.5])
        lost = session.update(3)
        self.assertEqual(lost['change'], 'lost')
        self.assertTrue(lost['area'])
        self.assertIn('未检出', lost['hint'])
        self.assertIsNone(lost['direction'])
        self.assertIsNone(lost['xy'])
        self.assertEqual(session.update(4)['change'], 'missing')
        acquired = session.update(5)
        self.assertNotIn('delta_xy', acquired)
        self.assertEqual(acquired['change'], 'acquired')
        distance.assert_not_called()
        tracker.assert_not_called()

    @patch('uga.quest_navigation.read_quest_tracker', return_value={'distance_m': 77})
    @patch('uga.quest_navigation.read_marker_distance', side_effect=[79, None])
    @patch('uga.quest_navigation.inspect_spatial')
    def test_optional_distance(self, inspect, distance, tracker):
        inspect.return_value = {'quest_marker': dict(visible=True, at=[.4, .5], distance_label=True,
                                                     screen_bearing='center')}
        session = QuestDirectionTracker()
        first = session.update(1, include_ocr=True)
        self.assertEqual((first['distance_m'], first['distance_source']), (79, 'marker'))
        second = session.update(2, include_ocr=True)
        self.assertEqual(second['distance_source'], 'tracker')
        self.assertNotIn('delta_distance_m', second)
        self.assertEqual(second['delta_tracker_distance_m'], 0)
        self.assertIsNone(quest_direction(3)['distance_m'])
        self.assertEqual(tracker.call_count, 2)

    @patch('uga.quest_navigation.inspect_spatial')
    def test_tracker_without_marker_and_same_source_distance(self, inspect):
        session = QuestDirectionTracker()
        inspect.return_value = {}
        lost = session.update(1, quest={'distance_m': 79})
        self.assertFalse(lost['detected'])
        self.assertIn('任务栏79米', lost['hint'])
        arrived = session.update(2, quest={'in_quest_area': True})
        self.assertTrue(arrived['tracker_area'])
        self.assertTrue(arrived['area'])
        self.assertFalse(arrived['minimap_area'])
        self.assertIn('已到达任务区域', arrived['hint'])
        marker = dict(visible=True, at=[.5,.5], distance_m=81)
        inspect.return_value = {'quest_marker': marker}
        both = session.update(3, quest={'distance_m': 79})
        self.assertIn('徽标81米，任务栏79米', both['hint'])
        marker['distance_m'] = 77
        changed = session.update(4, quest={'distance_m': 76})
        self.assertEqual(changed['delta_distance_m'], -4)
        self.assertEqual(changed['delta_tracker_distance_m'], -3)

    @patch('uga.quest_navigation.inspect_spatial')
    def test_layer_notice_preserved_even_when_minimap_area_is_visible(self, inspect):
        inspect.return_value = {'in_quest_area': True}
        tracker = QuestDirectionTracker()
        layer = tracker.update(1, quest={'different_layer':True})
        self.assertTrue(layer['different_layer'])
        self.assertTrue(layer['minimap_area'])
        self.assertFalse(layer['tracker_area'])
        self.assertIn('位于其它地图层级',layer['hint'])
        self.assertNotIn('层级',tracker.update(2, quest={'in_quest_area':True})['hint'])

    def test_named_entry(self):
        nav = Mock()
        with self.assertRaises(ValueError):
            teleport_to_quest(1, 2, target_name='nearest_quest', navigator=nav)
        teleport_to_quest(1, 2, target_name='ruins_upper_bridge', navigator=nav, region='至冬')
        nav.execute.assert_called_once_with(1, 2, target_name='ruins_upper_bridge', follow_quest=True,
                                            region='至冬', expected_area=None)

    def test_waypoint_target_names_include_guide_metadata(self):
        targets = waypoint_targets()
        self.assertIn('ruins_upper_bridge', targets)
        self.assertEqual(targets['ruins_upper_bridge']['layer'], 'underground')
        self.assertEqual(targets['ruins_upper_bridge']['prefer_direction'], 'right')
