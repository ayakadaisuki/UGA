"""Waypoint table tests: exact selection, script rendering and the one-click handoff."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from uga.teleport import (TeleportError, choose, choose_destination, load_points, make_bgi_teleport,
                          render, search, write_script)

TABLE = {'data': [
    {'mapName': 'Teyvat', 'points': [
        {'name': '传送锚点', 'type': 'TeleportWaypoint', 'country': '至冬',
         'areas': ['焰羽谷'], 'position': [9124.1, 123.7, 8236.5],
         'tranPosition': [9100.0, 124.0, 8200.0]},
        {'name': '传送锚点', 'type': 'TeleportWaypoint', 'country': '至冬',
         'areas': ['焰羽谷'], 'position': [9116.2, 13.9, 8408.3],
         'tranPosition': [9105.5, 14.2, 8390.1]},
        {'name': '七天神像-冰', 'type': 'Goddess', 'country': '至冬',
         'areas': ['白桦雪葬地'], 'position': [9721.0, 379.0, 5701.0],
         'tranPosition': [9700.5, 379.4, 5680.2]},
        {'name': '传送锚点', 'type': 'TeleportWaypoint', 'country': '须弥',
         'areas': ['奥摩斯港'], 'position': [2684.94, 204.8, -1942.71],
         'tranPosition': [-1934.892, 205.0, 2679.839]},
    ]},
]}


def table(directory):
    path = Path(directory) / 'tp.json'
    path.write_text(json.dumps(TABLE, ensure_ascii=False), encoding='utf-8')
    return load_points(path)


class SelectionTests(TestCase):
    def test_filter_by_country_area_and_kind(self):
        with TemporaryDirectory() as d:
            points = table(d)
        self.assertEqual(len(search(points, area='焰羽谷')), 2)
        self.assertEqual(len(search(points, area='焰羽谷', kind='Goddess')), 0)
        self.assertEqual(len(search(points, country='须弥')), 1)

    def test_single_hit_needs_no_index(self):
        with TemporaryDirectory() as d:
            points = table(d)
        point = choose(points, area='白桦雪葬地')
        self.assertEqual(point['name'], '七天神像-冰')

    def test_ambiguous_match_refuses_and_lists(self):
        with TemporaryDirectory() as d:
            points = table(d)
        with self.assertRaises(TeleportError) as caught:
            choose(points, area='焰羽谷')
        self.assertIn('--index', str(caught.exception))
        self.assertEqual(choose(points, area='焰羽谷', index=1)['z'], 8408.3)

    def test_missing_or_out_of_range(self):
        with TemporaryDirectory() as d:
            points = table(d)
        with self.assertRaises(TeleportError):
            choose(points, area='不存在')
        with self.assertRaises(TeleportError):
            choose(points, area='焰羽谷', index=5)




class TeleportCallbackTests(TestCase):
    class FakeBridge:
        def __init__(self, script):
            self.script = Path(script)
            self.submitted = None
            self.started = None
            self.waited = None
            self.fail_wait = False
            (self.script / 'manifest.json').write_text(json.dumps({
                'name': 'UGA BetterGI Harness', 'version': '0.2.0'}), encoding='utf-8')

        def submit(self, operations, *, budget_ms, capture):
            self.submitted = (operations, budget_ms, capture)
            return {'request_id': 'offline1234'}

        def start(self, request_id):
            self.started = request_id
            return {'state': 'launch_requested', 'request_id': request_id}

        def wait(self, request_id, timeout_s):
            self.waited = (request_id, timeout_s)
            if self.fail_wait:
                raise OSError('receipt unavailable after start')
            return {'state': 'returned', 'quest_verified': False}

    def test_direct_callback_resolves_exact_waypoint_and_runs_once(self):
        with TemporaryDirectory() as d:
            table_path = Path(d) / 'tp.json'
            table_path.write_text(json.dumps(TABLE, ensure_ascii=False), encoding='utf-8')
            bgi = Path(d) / 'bgi'
            bgi.mkdir()
            bridge = self.FakeBridge(bgi)
            call = make_bgi_teleport(bridge, waypoint_path=table_path, timeout_s=20)
            receipt = call(' 奥摩斯港 ')
        operations, budget, capture = bridge.submitted
        self.assertEqual(operations[0]['op'], 'teleport_point')
        self.assertEqual((operations[0]['x'], operations[0]['y']), (2679.839, -1934.892))
        self.assertTrue(operations[0]['allow_nonpreemptible'])
        self.assertEqual((budget, capture), (20000, True))
        self.assertEqual(bridge.started, 'offline1234')
        self.assertEqual(bridge.waited, ('offline1234', 20))
        self.assertEqual(receipt['state'], 'returned')
        self.assertFalse(receipt['arrival_verified'])

    def test_wait_failure_after_start_is_uncertain_and_never_retried(self):
        with TemporaryDirectory() as d:
            table_path = Path(d) / 'tp.json'
            table_path.write_text(json.dumps(TABLE, ensure_ascii=False), encoding='utf-8')
            bgi = Path(d) / 'bgi'
            bgi.mkdir()
            bridge = self.FakeBridge(bgi)
            bridge.fail_wait = True
            call = make_bgi_teleport(bridge, waypoint_path=table_path, timeout_s=20)
            receipt = call('奥摩斯港')
        self.assertEqual(receipt['state'], 'launch_unknown')
        self.assertTrue(receipt['native_task_may_still_be_running'])
        self.assertEqual(bridge.started, 'offline1234')
        self.assertEqual(bridge.waited, ('offline1234', 20))

    def test_ambiguous_destination_refuses_without_submitting(self):
        with TemporaryDirectory() as d:
            points = table(d)
            with self.assertRaises(TeleportError):
                choose_destination(points, '焰羽谷')

    def test_generic_waypoint_name_never_selects_first_match(self):
        with TemporaryDirectory() as d:
            points = table(d)
            with self.assertRaises(TeleportError):
                choose_destination(points, '传送锚点')


class ScriptTests(TestCase):
    def test_render_uses_tran_position_ordered_z_then_x(self):
        with TemporaryDirectory() as d:
            points = table(d)
        text = render(choose(points, area='焰羽谷', index=0))
        # tranPosition [9100.0, 124.0, 8200.0] -> tp(8200.0, 9100.0)
        self.assertIn('genshin.tp(8200.0, 9100.0, true)', text)
        self.assertNotIn('9124.1', text)      # position[] must not be used
        self.assertIn('焰羽谷', text)

    def test_known_good_waypoint_reproduces_the_working_coordinates(self):
        """Ormos waypoint teleported correctly with (2679.839, -1934.892)."""
        with TemporaryDirectory() as d:
            points = table(d)
        text = render(choose(points, area='奥摩斯港'))
        self.assertIn('genshin.tp(2679.839, -1934.892, true)', text)

    def test_missing_tran_position_falls_back_to_position(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'tp.json'
            path.write_text(json.dumps({'data': [{'mapName': 'Teyvat', 'points': [
                {'name': '传送锚点', 'type': 'TeleportWaypoint', 'country': '至冬',
                 'areas': ['焰羽谷'], 'position': [9000.0, 100.0, 8000.0]}]}]}),
                encoding='utf-8')
            point = choose(load_points(path), area='焰羽谷')
        self.assertEqual(point['tp'], (8000.0, 9000.0))

    def test_write_backs_up_once_and_reports_the_click(self):
        with TemporaryDirectory() as d:
            points = table(d)
            target = Path(d) / 'UgaTravel'
            target.mkdir()
            (target / 'main.js').write_text('// original', encoding='utf-8')
            report = write_script(choose(points, area='焰羽谷', index=0), script_dir=target)
            self.assertEqual(Path(report['backup']).read_text(encoding='utf-8'), '// original')
            self.assertIn('genshin.tp', (target / 'main.js').read_text(encoding='utf-8'))
            self.assertIn('script group once', report['next'])
            # A second write must not clobber the preserved original.
            write_script(choose(points, area='焰羽谷', index=1), script_dir=target)
            self.assertEqual(Path(report['backup']).read_text(encoding='utf-8'), '// original')

    def test_render_quotes_local_labels_and_rejects_controls_or_bad_coordinates(self):
        point = {'tp': (1.0, 2.0), 'name': "Harbor'); throw new Error('inject'); //",
                 'areas': ('Safe Area',), 'map': 'Teyvat'}
        rendered = render(point)
        quoted = json.dumps("Harbor'); throw new Error('inject'); // @ Safe Area", ensure_ascii=False)
        self.assertEqual(rendered.count(quoted), 2)
        point['name'] = 'Harbor\nInjected'
        with self.assertRaises(TeleportError):
            render(point)
        point['name'] = 'Harbor'
        point['tp'] = (float('inf'), 2.0)
        with self.assertRaises(TeleportError):
            render(point)

    def test_missing_directory_is_refused(self):
        with TemporaryDirectory() as d:
            points = table(d)
            with self.assertRaises(TeleportError):
                write_script(choose(points, area='焰羽谷', index=0),
                             script_dir=Path(d) / 'absent')
