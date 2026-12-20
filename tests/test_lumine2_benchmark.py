import json
import unittest
from unittest.mock import Mock, patch

from scripts import lumine2_benchmark as bench


def request(key, cold=False):
    return dict(event='request', request_id=key, total_ms=1000, prefill_ms=700,
                decode_ms=250, kv_before=0 if cold else 1000, n_image_tok=880,
                n_prefill_tok=900, cold_start=cold, ts=100, settings={})


class BenchmarkTests(unittest.TestCase):
    def test_interrupted_log_never_implies_session_release(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        log = [dict(event='command',epoch=1,op='delegate',elapsed=1),
               dict(event='decision',epoch=1,observation_index=0,elapsed=2),
               dict(event='released',epoch=1,seq=3,elapsed=2.1,inputs_released=True,held_inputs={'keys':[]}),
               dict(event='native_end',epoch=1,elapsed=3),dict(event='frame',elapsed=4)]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'events.jsonl').write_text('\n'.join(map(json.dumps,log)),encoding='utf-8')
            with self.assertRaises(FileNotFoundError):
                bench.live_report(directory)
            result = bench.live_report(directory,interrupted=True)
            self.assertIsNone(result['inputs_released'])
            self.assertTrue(result['last_native_release']['inputs_released'])
            self.assertEqual(result['wall_basis'],'through_last_event')
            self.assertEqual((result['native_hz'],result['wall_hz']),(.5,.25))
            self.assertFalse((directory/'stop.json').exists())

    def test_raw_empty_runs_exclude_fallback_waits_from_other_sources_and_gaps(self):
        stop = dict(native_s=3, wall_s=7, inputs_released=True)
        def batch(epoch, i, header='no_turn 0', status='completed'):
            common = dict(epoch=epoch, observation_index=i)
            raw = '<|action_start|>' + header + '  ' + '<|action_sep|>' * 6 + '<|action_end|>'
            return [dict(common, event='decision', raw=raw),
                    dict(common, event='receipt', inference_status=status, seq=i*3, elapsed=i*.5,
                         action_status='executed' if status == 'completed' else 'inference_error',
                         action_string=[[[0,0,0],[]]] * 6)]
        log = [dict(event='command', op='delegate', epoch=1), *batch(1, 0), *batch(1, 1),
               *batch(1, 2, 'no_turn 18', 'error'), *batch(1, 3, '0 0 0'), *batch(1, 5),
               dict(event='command', op='native', epoch=2), *batch(2, 0)]
        with patch.object(bench, 'rows', side_effect=[[stop], log]):
            result = bench.live_report(bench.ARTIFACTS)
        self.assertEqual((result['raw_empty_batches'], result['empty_batches']), (4, 4))
        self.assertEqual(result['decision_kinds'], {'empty': 4, 'unknown': 1})
        self.assertEqual([s['count'] for s in result['empty_streaks']], [2, 1, 1])
        self.assertEqual(result['empty_streaks'][0]['receipt_span_s'], .5)
        self.assertEqual(result['director']['blocks']['raw_empty_batches'], 1)
        self.assertFalse(bench._raw_empty('<|action_start|>no_turn 0<|action_sep|> E<|action_end|>'))

    def test_live_receipts_ignore_late_decisions_and_separate_empty(self):
        stop = dict(native_s=2,wall_s=4,native_hz=1,wall_hz=.5,inputs_released=True)
        def cycle(index, delta, name):
            return [dict(event='decision', epoch=1, observation_index=index, camera=name),
                    dict(event='receipt', epoch=1, observation_index=index, inference_status='completed',
                         action_status='executed', action_string=[[[delta,0,0],[]]],
                         transport_timing={'request_id': str(index)})]
        log = [*cycle(0,12,'right_1'), *cycle(1,0,None), dict(event='takeover', release_ms=1.2),
               dict(event='decision', epoch=1, observation_index=2, late=True),
               dict(event='receipt', epoch=1, observation_index=2, action_status='cancelled')]
        with patch.object(bench,'rows', side_effect=[[stop], log, [request('0'),request('1')]]):
            r = bench.live_report(bench.ARTIFACTS, 'log')
        self.assertEqual((r['decisions'],r['camera_only'],r['empty_batches'],r['cancelled']), (2,1,1,1))
        self.assertEqual(r['takeovers_ms'], [1.2])
        self.assertEqual((r['sent'], r['late_decisions'], r['completed_metrics']['batches']), (1, 1, 2))

    def test_live_intervals_restart_per_command_and_exclude_director_work(self):
        log = []
        def batch(epoch, i, elapsed, keys, mouse, status='executed'):
            data = dict(epoch=epoch, observation_index=i)
            log.extend([dict(data, event='decision', elapsed=elapsed, elapsed_s=.4),
                        dict(data, event='receipt', inference_status='completed', action_status=status,
                             late=status == 'interrupted', action_string=[[[0, 0, 0], []]] * 5 + [[mouse, keys]])])

        log.append(dict(event='command', epoch=1, op='delegate', elapsed=1))
        batch(1, 0, 3, ['W', 'shift'], [1, 2, 0])
        batch(1, 1, 3.5, [], [1, 0, 0])
        batch(1, 2, 5, ['f'], [0, 0, 0])
        log.append(dict(event='command', epoch=2, op='camera', elapsed=6))
        log.append(dict(event='command', epoch=3, op='delegate', elapsed=20))
        batch(3, 0, 23, [], [1, 0, 1])
        batch(3, 1, 25, ['a'], [0, 0, 0], 'interrupted')
        stop = dict(native_s=10, wall_s=30, inputs_released=True)
        with patch.object(bench, 'rows', side_effect=[[stop], log]):
            r = bench.live_report(bench.ARTIFACTS)
        self.assertEqual((r['delegations'], r['first']['count'], r['continuing']['count']), (2, 2, 3))
        self.assertEqual(r['first']['median_interval_s'], 2.5)
        self.assertEqual(r['continuing']['interval_hz'], 3 / 4)
        self.assertEqual([b['interval_s'] for b in r['batches']], [2, .5, 1.5, 3, 2])
        self.assertEqual((r['native_hz'], r['wall_hz']), (.5, 5 / 30))
        self.assertEqual(r['decision_kinds'], dict(movement=2, camera_only=1, other=2))
        self.assertEqual(r['executed_kinds'], dict(movement=1, camera_only=1, other=2))
        self.assertEqual((r['sent'], r['late_receipts'], r['late_decisions']), (4, 1, 0))
        self.assertEqual(r['receipt_statuses']['interrupted'], 1)

    def test_live_cancelled_before_return_and_missing_receipt(self):
        log = [dict(event='command', epoch=1, op='delegate', elapsed=1),
               dict(event='request', epoch=1, observation_index=0),
               dict(event='receipt', epoch=1, observation_index=0, late=True, request_id='old',
                    inference_status='cancelled', action_status='cancelled', action_string=[]),
               dict(event='command', epoch=2, op='delegate', elapsed=2),
               dict(event='decision', epoch=2, observation_index=0, elapsed=3)]
        stop = dict(native_s=2, wall_s=4, inputs_released=True)
        with patch.object(bench, 'rows', side_effect=[[stop], log]):
            r = bench.live_report(bench.ARTIFACTS)
        self.assertEqual((r['decisions'], r['cancelled'], r['empty_batches'], r['sent']), (1, 1, 0, 0))
        self.assertEqual((r['decisions_without_receipt'], r['receipts_without_decision']), (1, 1))
        self.assertEqual(r['decision_kinds'], {'unknown': 1})
        self.assertEqual(r['late_or_unpaired'][0]['request_id'], 'old')
        self.assertIsNone(r['continuing']['interval_hz'])

    def test_live_observation_only(self):
        stop = dict(native_s=0, wall_s=1, inputs_released=True)
        with patch.object(bench, 'rows', side_effect=[[stop], [dict(event='frame')]]):
            r = bench.live_report(bench.ARTIFACTS)
        self.assertEqual((r['native_hz'], r['wall_hz'], r['requests']), (None, 0, 0))

    def test_live_reject_duplicate_key(self):
        for event in ('decision', 'receipt'):
            log = [dict(event=event, epoch=1, observation_index=0)] * 2
            with patch.object(bench, 'rows', side_effect=[[{'native_s':1}], log]), self.assertRaisesRegex(ValueError, event):
                bench.live_report(bench.ARTIFACTS)

    def test_live_mixed_sources_send_only_lumine2_ids_to_server_join(self):
        log = [dict(event='director_decision', decision={'op':'takeover', 'replies':['a','b']}, elapsed_s=8),
               dict(event='command', epoch=1, op='native', action={'replies':['a','b']}, elapsed=8)]
        def add(source, epoch, i, req_id):
            info = dict(epoch=epoch, model_source=source, observation_index=i)
            log.extend([dict(info,event='request'), dict(info,event='decision',elapsed=epoch*8+i*.2),
                        dict(info,event='receipt',inference_status='completed', action_status='executed',
                             request_id=req_id, action_string=[[[0,0,0],['w']]])])
        add('director', 1, 0, None)
        add('director', 1, 1, None)
        log.extend([dict(event='native_end',epoch=1,elapsed=8.8),
                    dict(event='director_decision',decision={'op':'delegate'},elapsed_s=6),
                    dict(event='command',epoch=2,op='delegate',elapsed=15)])
        add('lumine2', 2, 0, 'small')
        log.append(dict(event='native_end',epoch=2,elapsed=17))
        stop = dict(native_s=2.8,wall_s=20,inputs_released=True)
        with patch.object(bench, 'rows', side_effect=[[stop],log,[request('small')]]):
            result = bench.live_report(bench.ARTIFACTS, 'sash')
        self.assertEqual((result['native_hz'],result['wall_hz']), (.5,.05))
        self.assertEqual(result['completed_metrics']['batches'], 1)
        self.assertEqual(result['total_batches'], 3)
        api = result['director']
        self.assertEqual((api['decisions'],api['median_s'],api['wall_hz']), (2,7,.1))
        self.assertEqual((api['submitted_blocks'],api['blocks']['sent']), (2,2))
        self.assertTrue(result['timing_from_events'])
        stop.update(by_source={'director':{'seconds':.8},'lumine2':{'seconds':1.6}})
        with patch.object(bench, 'rows', side_effect=[[stop],log]):
            result = bench.live_report(bench.ARTIFACTS)
        self.assertEqual(result['native_hz'], 1/1.6)
        self.assertFalse(result['timing_from_events'])

    def test_takeover_blocks_without_submission_are_only_proposals(self):
        stop = dict(native_s=0,wall_s=12,inputs_released=True)
        log = [dict(event='director_decision',decision={'op':'takeover','replies':['a']*8}),
               dict(event='command',epoch=1,op='takeover')]
        with patch.object(bench, 'rows', side_effect=[[stop],log]):
            r = bench.live_report(bench.ARTIFACTS, 'server')['director']
        self.assertEqual((r['proposed_blocks'],r['submitted_blocks'],r['blocks']['sent']), (8,0,0))

    def test_one_to_one_by_id_not_log_order(self):
        with patch.object(bench, 'rows', return_value=[request('b'), request('x'), request('a')]):
            self.assertEqual([r['request_id'] for r in bench.match(['a', 'b'], ['log'])], ['a', 'b'])
            for ids in (['a', 'a'], ['unknown']):
                with self.assertRaises(ValueError):
                    bench.match(ids, ['log'])
            with self.assertRaises(ValueError):
                bench.match(['a'], ['log', 'duplicate'])

    def test_seconds_and_cold_start(self):
        result = bench.summarize([request('a', True), request('b')], 5)
        self.assertEqual(result['hz'], 0.4)
        self.assertEqual(result['median']['kv_before'], 500)
        self.assertEqual(result['cold']['count'], 1)
        self.assertEqual(result['warm']['median']['kv_before'], 1000)
        self.assertEqual(result['sum_s']['prefill'], 1.4)
        self.assertAlmostEqual(result['prefill_service_fraction'], 0.7)

    def test_exact_sequence(self):
        source = [dict(instruction='看桥', system_message={'role': 'system', 'content': '请看桥'},
                       processed_frame=image) for image in ('YQ==', 'Yg==')]
        with patch.object(bench, 'rows', return_value=source):
            bodies = bench.sequence('file', 2)
            self.assertEqual(bodies, bench.sequence('file', 2))
            with self.assertRaises(ValueError):
                bench.sequence('file', 3)
        messages = json.loads(bodies[1])['messages']
        self.assertEqual(messages[0], source[1]['system_message'])
        self.assertEqual(messages[1]['observation_index'], 1)
        self.assertEqual(messages[1]['content'][0]['image_url'], 'data:image/jpeg;base64,Yg==')

    @patch.object(bench, 'HTTPConnection')
    def test_replay_history_and_identical_bytes(self, http):
        conn = http.return_value
        health = dict(status='ok', busy=False, max_len=32768)
        reset = dict(status='ok', cached_turns=0, kv_seq=0)
        reply = dict(choices=[dict(message=dict(content='raw'))])
        for mode, replies in [('empty', [health, reset, reply, reset, reply]),
                              ('retain', [health, reset, reply, reply])]:
            conn.reset_mock()
            conn.getresponse.side_effect = [Mock(status=200, read=lambda x=x: json.dumps(x)) for x in replies]
            with patch.object(bench, 'match', side_effect=lambda ids, _: [request(k) for k in ids]):
                result = bench.replay([b'a', b'b'], mode, 18101, 'log', 32768)
            calls = [c.args for c in conn.request.call_args_list]
            self.assertEqual([c[2] for c in calls if c[1].startswith('/v1/')], [b'a', b'b'])
            self.assertEqual(sum(c[1] == '/reset' for c in calls), 2 if mode == 'empty' else 1)
            self.assertEqual(result['samples'][1]['raw_output'], 'raw')
            conn.close.assert_called_once()

    @unittest.skipUnless((bench.ARTIFACTS / bench.NATIVE).exists(), 'local archive unavailable')
    def test_archives(self):
        result = bench.native(bench.ARTIFACTS / bench.NATIVE)
        self.assertEqual(result['native_02_15']['batches'], 784)
        self.assertLess(result['native_02_15']['max_response_ts_delta_ms'], 7)
        self.assertEqual(result['native_02_05']['idle'], 210)
        self.assertAlmostEqual(result['native_02_05']['hz'], 1.935, places=3)
        v8 = bench.delegated(bench.ARTIFACTS / 'qwen4-quest-runs/mcp')
        self.assertEqual((v8['batches'], v8['sent'], v8['idle']), (261, 252, 8))
        self.assertEqual(v8['median']['prefill_ms'], 6363.6)
        self.assertAlmostEqual(v8['wall_hz_est'], 0.080, places=3)


if __name__ == '__main__':
    unittest.main()
