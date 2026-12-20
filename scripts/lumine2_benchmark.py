"""Compare archived decisions or replay identical encoded frames against dedicated SASH.

report, live-report and plan are offline. replay resets the selected local server's history.
The replay measures the wire protocol only, without capture, run_loop or game input.
"""
import argparse
from collections import Counter
import hashlib
from http.client import HTTPConnection
from itertools import islice
import json
from pathlib import Path
import re
from statistics import median
import time
import uuid

ARTIFACTS = Path(__file__).resolve().parents[1] / 'artifacts'
NATIVE = 'lumine2-native-unrestricted-20261212'
METRICS = ('total_ms', 'prefill_ms', 'decode_ms', 'kv_before', 'n_image_tok', 'n_prefill_tok')


def rows(path):
    with path.open(encoding='utf-8-sig') as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def match(ids, logs):
    wanted = set(ids)
    if not ids or not all(ids) or len(wanted) != len(ids):
        raise ValueError('empty or duplicate client request IDs')
    found = {}
    for path in logs:
        settings = {}
        for r in rows(path):
            if r['event'] == 'startup':
                settings = {k: r[k] for k in ('max_len', 'attention_backend', 'model_path')}
            key = r.get('request_id')
            if r['event'] == 'request' and key in wanted:
                if key in found:
                    raise ValueError(f'duplicate server request {key}')
                found[key] = {k: r[k] for k in (*METRICS, 'ts', 'cold_start', 'request_id')}
                found[key]['settings'] = settings
    if missing := wanted - found.keys():
        raise ValueError(f'{len(missing)} unmatched requests, e.g. {min(missing)}')
    return [found[key] for key in ids]


def summarize(requests, seconds):
    def med(group):
        return {k: round(median(r[k] for r in group), 4) for k in METRICS}
    totals = {k.removesuffix('_ms'): round(sum(r[k] for r in requests) / 1000, 6) for k in METRICS[:3]}
    result = dict(batches=len(requests), elapsed_s=round(seconds, 6), hz=len(requests) / seconds,
                  median=med(requests), sum_s=totals,
                  prefill_service_fraction=totals['prefill'] / totals['total'],
                  prefill_elapsed_fraction=totals['prefill'] / seconds,
                  first30_prefill_ms=median(r['prefill_ms'] for r in requests[:30]))
    for flag, label in [(True, 'cold'), (False, 'warm')]:
        group = [r for r in requests if r['cold_start'] == flag]
        result[label] = dict(count=len(group), median=med(group) if group else None)
    result['settings'] = []
    for r in requests:
        if r['settings'] not in result['settings']:
            result['settings'].append(r['settings'])
    return result


def native(root):
    clients, logs, elapsed = [], [], 0
    for n in range(2, 16):
        run, = root.glob(f'run-{n:02}*/native-run-manifest.json')
        elapsed += json.loads(run.read_text(encoding='utf-8-sig'))['elapsed_s']
        if (log := run.with_name('server.jsonl')).exists():
            logs.append(log)  # run-03's server continues through run-15
        for r in rows(run.with_name('native-client-run.jsonl')):
            if r['inference_status'] == 'completed':
                idle = not any(any(mouse) or keys for mouse, keys in r['action_string'])
                clients.append((r['transport_timing']['request_id'], r['response_received_at_unix'], idle))
        if n == 5:
            long_count, long_s = len(clients), elapsed
    requests = match([c[0] for c in clients], logs)

    def stats(count, seconds):
        result = summarize(requests[:count], seconds)
        result['idle'] = sum(c[2] for c in clients[:count])
        result['idle_fraction'] = result['idle'] / count
        result['max_response_ts_delta_ms'] = max(abs(c[1] - r['ts']) * 1000
                                                for c, r in zip(clients[:count], requests))
        return result
    return {'native_02_05': stats(long_count, long_s), 'native_02_15': stats(len(clients), elapsed)}


def delegated(root):
    segments = []
    for path in (root / 'session-wyts3265/lumine2-delegations').glob('movement-*'):
        events = list(rows(path / 'monitor.jsonl'))
        frame = next(e for e in events if e['event'] == 'frame_saved')
        start = frame['captured_unix_s'] - frame['elapsed_s']
        summary = json.loads((path / 'delegation-summary.json').read_text(encoding='utf-8-sig'))
        proposals = [e for e in events if e['event'] == 'native_proposal']
        if len(proposals) != summary['model_calls']:
            raise ValueError(f'incomplete proposal log: {path}')
        segments.append((start, summary, proposals))
    segments.sort(key=lambda s: s[0])
    proposals = [e for _, _, group in segments for e in group]
    reqs = match([e['request_id'] for e in proposals], [root / 'sash-6apj8v71/server.jsonl'])
    seconds = sum(s['elapsed_s'] for _, s, _ in segments)
    wall = max(t + s['elapsed_s'] for t, s, _ in segments) - segments[0][0]
    idle = sum(e['kind'] == 'idle' for e in proposals)
    sent = sum(s['actions_sent'] for _, s, _ in segments)
    return dict(summarize(reqs, seconds), segments=len(segments), wall_s_est=wall,
                gap_s_est=wall - seconds, wall_hz_est=len(reqs) / wall,
                idle=idle, idle_fraction=idle / len(reqs),
                median_age_s=median(e['observation_age_s'] for e in proposals),
                sent=sent, sent_fraction=sent / len(reqs),
                translated_segments=sum(s['player_translated'] for _, s, _ in segments),
                verified_segments=sum(s['success_verified'] for _, s, _ in segments))


def _action_kind(slots):
    # A cancelled request can carry [] without ever producing an action batch.
    if not slots:
        return 'unknown'
    keys = {key.lower() for _, group in slots for key in group}
    if keys.intersection(('w', 'a', 's', 'd')):
        return 'movement'
    if keys or any(mouse[2] for mouse, _ in slots):
        return 'other'
    return 'camera_only' if any(x or y for (x, y, _), _ in slots) else 'empty'


def _request_id(receipt):
    return (receipt.get('transport_timing') or {}).get('request_id') or receipt.get('request_id')


def _raw_empty(raw):
    """Match explicit no-input blocks, independently of any parser fallback."""
    if not isinstance(raw, str) or raw.count('<|action_start|>') != 1:
        return False
    block = raw.partition('<|action_start|>')[2]
    return bool(re.fullmatch(r'\s*(?:no_turn|[+-]?0+\s+[+-]?0+)\s+[+-]?0+\s*'
                             r'(?:<\|action_sep\|>\s*){1,6}<\|action_end\|>\s*', block))


def _empty_streaks(batches):
    """Consecutive, returned and executed no-input actions in the same delegation."""
    runs = []
    for batch in batches:
        if not (batch['raw_empty'] and batch['kind'] == 'empty' and
                batch['action_status'] == 'executed' and batch['inference_status'] == 'completed'):
            continue
        epoch, index = batch['epoch'], batch['observation_index']
        if not runs or runs[-1]['epoch'] != epoch or runs[-1]['last'] + 1 != index:
            runs.append(dict(epoch=epoch, first=index, first_receipt=batch['receipt_seq'],
                             start_s=batch['receipt_elapsed']))
        run = runs[-1]
        run.update(last=index, count=index - run['first'] + 1, last_receipt=batch['receipt_seq'])
        if run['start_s'] is not None and batch['receipt_elapsed'] is not None:
            run['receipt_span_s'] = round(batch['receipt_elapsed'] - run['start_s'], 6)
    return runs


def _phase_stats(batches):
    # Intervals start at the command for first responses, then the preceding
    # response in that epoch. Never include gaps between commands in these rates.
    intervals = [b['interval_s'] for b in batches if b['interval_s'] is not None]
    latencies = [b['elapsed_s'] for b in batches if b['elapsed_s'] is not None]
    duration = sum(intervals)
    return dict(count=len(batches), timed=len(intervals), interval_sum_s=round(duration, 6),
                interval_hz=len(intervals) / duration if duration else None,
                median_interval_s=median(intervals) if intervals else None,
                median_request_s=median(latencies) if latencies else None,
                kinds=dict(Counter(b['kind'] for b in batches)))


def _batch_report(records, starts, native_s, server_log=None):
    """Join one model source's returns to receipts. An executed batch need not move the player."""
    decisions, receipts = {}, {}
    for r in records:
        if r['event'] in ('decision', 'receipt'):
            index = decisions if r['event'] == 'decision' else receipts
            key = r['epoch'], r['observation_index']
            if key in index:
                raise ValueError(f"duplicate {r['event']} for {key}")
            index[key] = r

    previous, batches, ids = {}, [], []
    executed = Counter()
    for (epoch, observation), decision in decisions.items():
        if decision.get('late'):
            continue
        receipt = receipts.get((epoch, observation), {})
        status = receipt.get('action_status')
        # The stock client logs six zero slots for some unsuccessful requests.
        # Such placeholders do not describe the original model decision.
        kind = (_action_kind(receipt.get('action_string'))
                if receipt.get('inference_status') == 'completed' else 'unknown')
        request_id = _request_id(receipt)
        if receipt.get('inference_status') == 'completed':
            ids.append(request_id)
            if status == 'executed':
                executed[kind] += 1
        first = epoch not in previous
        start = previous.get(epoch, starts.get(epoch))
        end = previous[epoch] = decision.get('elapsed')
        interval = round(end - start, 6) if start is not None and end is not None else None
        batches.append(dict(epoch=epoch, observation_index=observation, request_id=request_id,
                            decision_seq=decision.get('seq'), receipt_seq=receipt.get('seq'),
                            receipt_elapsed=receipt.get('elapsed'), raw_empty=_raw_empty(decision.get('raw')),
                            first=first, elapsed_s=decision.get('elapsed_s'), interval_s=interval,
                            camera=decision.get('camera'), kind=kind, action_status=status,
                            inference_status=receipt.get('inference_status'), receipt_late=receipt.get('late')))

    metrics = None
    if server_log is not None and ids:
        requests = match(ids, [server_log])
        if native_s:
            metrics = summarize(requests, native_s)
    statuses = Counter(r.get('action_status', 'unknown') for r in receipts.values())
    # Keep the request ID and status even when a revoked call has no decision.
    exceptions = []
    for epoch, observation in dict.fromkeys([*decisions, *receipts]):
        decision = decisions.get((epoch, observation), {})
        receipt = receipts.get((epoch, observation), {})
        if decision and not decision.get('late'):
            continue  # Already listed in batches.
        exceptions.append(dict(epoch=epoch, observation_index=observation, decision_late=decision.get('late'),
                               receipt_late=receipt.get('late'), action_status=receipt.get('action_status'),
                               inference_status=receipt.get('inference_status'),
                               request_id=_request_id(receipt), kind=_action_kind(receipt.get('action_string'))))
    count = len(batches)
    return dict(batch_count=count, seconds=native_s,
                raw_empty_batches=sum(b['raw_empty'] for b in batches), empty_streaks=_empty_streaks(batches),
                requests=sum(r['event'] == 'request' for r in records),
                first=_phase_stats([b for b in batches if b['first']]),
                continuing=_phase_stats([b for b in batches if not b['first']]), batches=batches,
                decision_kinds=dict(Counter(b['kind'] for b in batches)), executed_kinds=dict(executed),
                executed=sum(executed.values()), empty_batches=executed['empty'], camera_only=executed['camera_only'],
                sent=executed['movement'] + executed['camera_only'] + executed['other'],
                cancelled=statuses['cancelled'], receipt_statuses=dict(statuses),
                late_decisions=len(decisions) - count, late_or_unpaired=exceptions,
                late_receipts=sum(bool(r.get('late')) for r in receipts.values()),
                decisions_without_receipt=len(decisions.keys() - receipts.keys()),
                receipts_without_decision=len(receipts.keys() - decisions.keys()), completed_metrics=metrics)


def live_report(run_dir, server_log=None, *, interrupted=False):
    """Report Lumine2 decisions separately from API calls and pre-supplied native blocks.

    Per-source stopwatches include setup and execution tails through release or
    revocation. For earlier mixed runs only, approximate that time from events.
    Earlier delegate-only runs retain the original session stopwatch.
    """
    if interrupted:
        if (run_dir / 'stop.json').exists():
            raise ValueError('a stop receipt exists; use the standard live report')
        stopped = None
    else:
        stopped, = rows(run_dir / 'stop.json')
    records = list(rows(run_dir / 'events.jsonl'))
    starts = {'lumine2': {}, 'director': {}}
    group = {'lumine2': [], 'director': []}
    ends = {}
    calls = []
    submitted = 0
    for row in records:
        event = row['event']
        if event == 'command' and row['op'] in ('native', 'delegate'):
            source = 'director' if row['op'] == 'native' else 'lumine2'
            starts[source][row['epoch']] = row.get('elapsed')
            if source == 'director':
                submitted += len((row.get('action') or {}).get('replies', []))
        elif event == 'native_end' and not row.get('late'):
            ends[row['epoch']] = row.get('elapsed')
        elif event == 'director_decision':
            calls.append(row)
        elif event in ('request', 'decision', 'receipt'):
            default = 'director' if row['epoch'] in starts['director'] else 'lumine2'
            group[row.get('model_source', default)].append(row)

    def duration(name):
        if stopped is not None and name in stopped.get('by_source', {}):
            return stopped['by_source'][name]['seconds']
        if stopped is not None and not starts['director'] and not group['director']:
            return stopped['native_s'] if name == 'lumine2' else 0.
        if stopped is not None and not starts['lumine2'] and not group['lumine2']:
            return stopped['native_s'] if name == 'director' else 0.
        segments = starts[name]
        if not segments and not group[name]:
            return 0.
        if not segments or any(t is None or ends.get(i) is None for i, t in segments.items()):
            return None
        return round(sum(ends[i] - t for i, t in segments.items()), 6)

    native_s = duration('lumine2')
    result = _batch_report(group['lumine2'], starts['lumine2'], native_s, server_log)
    blocks = _batch_report(group['director'], starts['director'], duration('director'))
    wall_s = records[-1]['elapsed'] if interrupted else stopped['wall_s']
    last_release = next((r for r in reversed(records) if r['event']=='released'), None)
    count = result['batch_count']
    times = [r['elapsed_s'] for r in calls if 'elapsed_s' in r]
    api = dict(decisions=len(calls), wall_hz=len(calls) / wall_s if wall_s else None,
               operations=dict(Counter(r['decision']['op'] for r in calls)),
               recorded_tool_errors=sum(r['event']=='director_tool_error' for r in records),
               median_s=median(times) if times else None, response_sum_s=round(sum(times), 6),
               proposed_blocks=sum(len(r['decision'].get('replies', [])) for r in calls),
               submitted_blocks=submitted, native_commands=len(starts['director']), blocks=blocks)
    return dict(result, decisions=count, native_s=native_s, wall_s=wall_s,
                native_hz=count / native_s if native_s else None, wall_hz=count / wall_s if wall_s else None,
                non_native_s=round(wall_s - native_s, 6) if native_s is not None else None,
                 stop_decisions=None if interrupted else stopped.get('decisions'),
                 total_batches=count+blocks['batch_count'],
                 delegations=len(starts['lumine2']),
                 timing_from_events=interrupted or bool(starts['director'] and starts['lumine2'] and not stopped.get('by_source')),
                 wall_basis='through_last_event' if interrupted else 'session_stop',
                 last_native_release=({k:last_release.get(k) for k in ('seq','epoch','inputs_released','held_inputs')}
                                      if last_release else None),
                 takeovers_ms=[r['release_ms'] for r in records if r['event']=='takeover'],
                 inputs_released=None if interrupted else stopped['inputs_released'], director=api)


def sequence(source, count):
    # Use the exact logged JPEG and system prompt (already contains the instruction).
    items = []
    for r in islice(rows(source), count):
        if not r['instruction'] or r['instruction'] not in r['system_message']['content']:
            raise ValueError('expected a native system prompt containing the logged instruction')
        image = 'data:image/jpeg;base64,' + r['processed_frame']
        messages = [r['system_message'], {'role': 'user', 'content': [{'type': 'image_url', 'image_url': image}],
                                          'observation_index': len(items)}]
        items.append(json.dumps(dict(model='Lumine2', messages=messages, max_tokens=512,
                                     stream=False, include_reasoning_context=True),
                                ensure_ascii=False, separators=(',', ':')).encode())
    if not items or len(items) != count:
        raise ValueError('requested frame count unavailable')
    return items


def replay(items, history, port, server_log, max_len):
    conn = HTTPConnection('127.0.0.1', port)

    def call(path, body=None, key=None):
        headers = {'Content-Type': 'application/json', 'X-Evaluation-Request-Id': key} if key else {}
        conn.request('GET' if path == '/health' else 'POST', path, body, headers)
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f'{path}: HTTP {response.status}')
        return json.loads(data)

    samples = []
    try:
        health = call('/health')
        if health['status'] != 'ok' or health['busy'] or health['max_len'] != max_len:
            raise ValueError('need an idle dedicated SASH server with matching max_len')
        for i, body in enumerate(items):
            if i == 0 or history == 'empty':
                reset = call('/reset')
                if reset['status'] != 'ok' or reset['cached_turns'] or reset['kv_seq']:
                    raise ValueError('server did not confirm reset')
            key = uuid.uuid4().hex
            start = time.perf_counter()
            reply = call('/v1/chat/completions', body, key)
            samples.append(dict(request_id=key, roundtrip_s=time.perf_counter() - start,
                                raw_output=reply['choices'][0]['message']['content']))
    finally:
        conn.close()
    matched = match([r['request_id'] for r in samples], [server_log])
    for sample, request in zip(samples, matched):
        sample.update(request)
    return dict(samples=samples, request_only=summarize(matched, sum(s['roundtrip_s'] for s in samples)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('report').add_argument('--artifacts', type=Path, default=ARTIFACTS)
    live = commands.add_parser('live-report', help='join an archived uga_live session with its SASH log')
    live.add_argument('--run-dir', type=Path, required=True)
    live.add_argument('--server-log', type=Path, help='optional SASH request log for strict ID matching')
    live.add_argument('--interrupted', action='store_true', help='Report the recorded interval without a stop receipt')
    for name in ('plan', 'replay'):
        p = commands.add_parser(name)
        p.add_argument('--source', type=Path, default=ARTIFACTS / NATIVE / 'run-02/native-client-run.jsonl')
        p.add_argument('--count', type=int, default=30)
        p.add_argument('--history', choices=['empty', 'retain'], required=True)
        p.add_argument('--max-len', type=int, required=True, help='expected server setting, never changed')
        p.add_argument('--load-label', required=True, help='operator label for device and load')
        if name == 'replay':
            p.add_argument('--port', type=int, required=True, help='dedicated local SASH port, resets history')
            p.add_argument('--server-log', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'report':
        result = dict(native(args.artifacts / NATIVE), v8=delegated(args.artifacts / 'qwen4-quest-runs/mcp'))
    elif args.command == 'live-report':
        result = live_report(args.run_dir, args.server_log, interrupted=args.interrupted)
    else:
        items = sequence(args.source, args.count)
        result = dict(command=args.command, history=args.history, max_len=args.max_len,
                      load_label=args.load_label, source=str(args.source),
                      ordered_body_sha256=[hashlib.sha256(body).hexdigest() for body in items])
        if args.command == 'replay':
            result.update(replay(items, args.history, args.port, args.server_log, args.max_len))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
