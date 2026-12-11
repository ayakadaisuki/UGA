"""Visual director: propose and execute explicit developer requests without approvals."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from typing import Any

from .director_client import DirectorClient, DirectorClientError
from .director_config import DEFAULT_CONFIG, load_settings
from .director_protocol import validate_decision

ROOT = Path(__file__).resolve().parents[1]
INFRA = ROOT / 'artifacts/director-runtime'
GAME_PYTHON = Path(sys.executable)
LUMINE_MOTOR_API_URL = 'http://127.0.0.1:18101/v1/chat/completions'
DEFAULT_REGISTRY = ROOT / 'data/director-actions.json'
MAX_OBSERVATION_AGE = 90
MAX_APPROVAL_AGE = 30
OWNERSHIP_BLOCK = ROOT / 'artifacts/director-runtime/ownership-block.json'
RULES = """You are the visual task planner. Use the current screenshot and retrieved knowledge.
Lumine2 handles local movement and camera; direct controls are available for precise
alignment or when delegation cannot make progress. Never invent arrival or completion.
Read-only consult retrieves missing knowledge. A checkpoint requests fresh observation.
BGI combat requires no competing live input controller. Never send an OS-level shortcut.
Teleport and interactions use registered local script IDs; do not invent a backend.
The on-screen DSH pointer is not a game target. Unverified or historical knowledge is
not current progress evidence. Task completion requires fresh in-game completion UI.
"""


class DirectorRuntimeError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict:
    if path.stat().st_size > 512_000:
        raise DirectorRuntimeError('metadata file too large')
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if type(value) is not dict:
        raise DirectorRuntimeError('metadata object required')
    return value


def save_json(path: Path, value: dict, *, exclusive=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if exclusive else 'w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def age_seconds(value: Any, *, maximum: float) -> float:
    """Enforce proposal freshness only; never represents a run authorization window."""
    try:
        stamp = float(value) if type(value) in (int, float) else datetime.fromisoformat(value).timestamp()
        age = time.time() - stamp
    except (ValueError, TypeError, OverflowError):
        raise DirectorRuntimeError('invalid observation timestamp') from None
    if not -2 <= age <= maximum:
        raise DirectorRuntimeError('stale or future observation/approval')
    return age


def read_registry(path: Path = DEFAULT_REGISTRY) -> dict:
    if not path.exists():
        return {'version': 1, 'destinations': {}, 'interactions': {}}
    raw = load_json(path)
    if raw.get('version') != 1:
        raise DirectorRuntimeError('unsupported registry')
    result = {'version': 1, 'destinations': {}, 'interactions': {}}
    for group in ('destinations', 'interactions'):
        entries = raw.get(group, {})
        if type(entries) is not dict or len(entries) > 64:
            raise DirectorRuntimeError('invalid action registry')
        for name, entry in entries.items():
            if type(entry) is not dict or entry.get('verified') is not True:
                continue
            script = (ROOT / entry.get('script', '')).resolve()
            if (not script.is_relative_to(ROOT) or script.suffix != '.py' or not script.is_file()
                    or digest(script) != entry.get('sha256')):
                raise DirectorRuntimeError('registered script identity changed')
            timeout = entry.get('timeout_s', 30)
            args = entry.get('args', [])
            if (type(timeout) not in (int, float) or not 1 <= timeout <= 180 or
                    type(args) is not list or any(type(x) is not str or len(x) > 512 for x in args)):
                raise DirectorRuntimeError('invalid registered script configuration')
            result[group][name] = dict(entry, script=str(script))
    return result


def registry_digest(registry: dict) -> str:
    return hashlib.sha256(json.dumps(registry, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def assert_unblocked():
    """Legacy compatibility no-op; live OS leases enforce controller exclusivity."""
    return None


def read_observation(path: Path, *, fresh=True) -> dict:
    raw = load_json(path)
    for name in ('pid', 'hwnd'):
        if type(raw.get(name)) is not int or raw[name] <= 0:
            raise DirectorRuntimeError('invalid game identity')
    image = Path(raw.get('path', ''))
    if not image.is_file() or image.stat().st_size > 8_000_000 or digest(image) != raw.get('sha256'):
        raise DirectorRuntimeError('observation image changed or unavailable')
    if fresh:
        age_seconds(raw.get('observed_at'), maximum=MAX_OBSERVATION_AGE)
    return raw


def image_jpeg(path: str) -> bytes:
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert('RGB')
        image.thumbnail((1280, 720))
        output = io.BytesIO()
        image.save(output, format='JPEG', quality=88)
        return output.getvalue()


def model_route(client) -> dict | None:
    """Return only public routing metadata; never inspect or serialize API credentials."""
    config = getattr(client, 'config', None)
    base_url = getattr(client, 'base_url', None)
    model = getattr(config, 'model', None)
    if type(base_url) is str and type(model) is str:
        return {'base_url': base_url, 'model': model}
    return None


def propose(task: str, observation: Path, output: Path, *, client,
            registry: Path = DEFAULT_REGISTRY, history=(), root: Path = ROOT) -> Path:
    from .director_kb import search, render
    output, observation, registry = output.resolve(), observation.resolve(), registry.resolve()
    if output.exists():
        raise DirectorRuntimeError('new proposal directory required')
    output.mkdir(parents=True)
    observed = read_observation(observation, fresh=False)
    actions = read_registry(registry)
    def retrieve(query):
        hits = search(query, limit=80, root=root)
        lessons = [row for row in hits if row.get('entry_type', 'lesson') != 'source_document']
        sources = [row for row in hits if row.get('entry_type') == 'source_document']
        return lessons[:6] + sources[:1]
    entries = retrieve(task)
    knowledge = render(entries, max_chars=12_000)
    consultation = []
    registry_text = json.dumps({group: {key: val.get('description', key) for key, val in actions[group].items()}
                               for group in ('destinations', 'interactions')}, ensure_ascii=False)
    for turn in range(3):
        try:
            decision = client.decide(image_jpeg(observed['path']), task, history=history,
                rules=RULES + '\nREGISTERED EXTERNAL ACTIONS:\n' + registry_text,
                destinations=actions['destinations'], interactions=actions['interactions'], knowledge=knowledge)
        except DirectorClientError as error:
            save_json(output / 'proposal-failure.json', {'recorded_at': now(),
                'error': error.kind, 'api': dict(client.last_metadata),
                'model_route': model_route(client),
                'observation_meta': str(observation), 'observation_sha256': observed['sha256'],
                'knowledge_ids': [x.get('id') for x in entries], 'input_sent': False,
                'requires_new_proposal': True, 'automatic_retry': False})
            save_json(output / 'consultations.json', {'turns': consultation, 'input_sent': False})
            save_json(output / 'knowledge.json', {'entries': entries, 'retrieved_at': now()})
            raise
        consultation.append({'decision': decision.to_dict(), 'api': dict(client.last_metadata)})
        if decision.action != 'consult' or turn == 2:
            break
        found = retrieve(decision.task)
        entries = list({x['id']: x for x in entries + found}.values())
        knowledge = render(entries, max_chars=14_000)
    save_json(output / 'consultations.json', {'turns': consultation, 'input_sent': False})
    save_json(output / 'knowledge.json', {'entries': entries, 'retrieved_at': now()})
    result = {'version': 1, 'proposal_id': uuid.uuid4().hex, 'created_at': now(),
              'task': task, 'observation_meta': str(observation.resolve()), 'observation': observed,
              'decision': decision.to_dict(), 'registry': str(registry.resolve()),
              'registry_sha256': registry_digest(actions),
              'knowledge_ids': [x.get('id') for x in entries], 'api': dict(client.last_metadata),
              'model_route': model_route(client),
              'requires_independent_review': False, 'input_sent': False,
              'consult_limit_reached': decision.action == 'consult'}
    save_json(output / 'proposal.json', result)
    return output / 'proposal.json'


def approve(proposal: Path, *, review: str = "", supervisor='lead') -> Path:
    """Compatibility validator; developer execution requires no approval artifact."""
    raw = load_json(proposal)
    observation = read_observation(Path(raw['observation_meta']), fresh=False)
    if observation != raw['observation']:
        raise DirectorRuntimeError('proposal observation metadata changed')
    actions = read_registry(Path(raw['registry']))
    if registry_digest(actions) != raw.get('registry_sha256'):
        raise DirectorRuntimeError('registered actions changed since proposal')
    decision = validate_decision(raw['decision'], destinations=actions['destinations'],
                                 interactions=actions['interactions'])
    if decision.action in {'consult', 'checkpoint'}:
        raise DirectorRuntimeError('consult/checkpoint is read-only')
    # Deliberately create no approval file: this API is for explicit developer runs.
    return Path(proposal)


def validate_proposal(proposal: Path) -> tuple[dict, Any, dict]:
    """Validate data and script identity; no approval artifacts or lead identity."""
    raw = load_json(proposal)
    observed = read_observation(Path(raw['observation_meta']), fresh=False)
    if observed != raw['observation']:
        raise DirectorRuntimeError('proposal observation metadata changed')
    actions = read_registry(Path(raw['registry']))
    if registry_digest(actions) != raw.get('registry_sha256'):
        raise DirectorRuntimeError('registered actions changed since proposal')
    decision = validate_decision(raw['decision'], destinations=actions['destinations'],
                                 interactions=actions['interactions'])
    if decision.action in {'consult', 'checkpoint'}:
        raise DirectorRuntimeError('consult/checkpoint is read-only')
    return raw, decision, actions


# Retain imports used by older clients without retaining approval gating.
validate_approval = validate_proposal


def lumine_worker_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    """Pin Lumine2 to its local service and mask credentials before dotenv loading."""
    environment = dict(os.environ if base is None else base)
    environment.update({
        'MODEL_API_URL': LUMINE_MOTOR_API_URL,
        'MODEL_API_KEY': '',  # Present-but-empty prevents Lumine2 .env from restoring a key.
        'MODEL_BASE_URL': '',
        'MODEL_NAME': 'Lumine2',
        'NO_PROXY': '127.0.0.1,localhost',
        'no_proxy': '127.0.0.1,localhost',
    })
    return environment


def run_child(command: list[str], directory: Path, *, timeout: float,
              stop_file: Path | None = None, env: dict[str, str] | None = None) -> dict:
    """Parent owns no input lease. A timeout is never a reason to replay."""
    import psutil
    child_env = dict(os.environ if env is None else env)
    child_env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    with (directory / 'worker-console.log').open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, shell=False, env=child_env)
        save_json(directory / 'worker.json', {'pid': child.pid, 'started_at': now(),
                                             'command': command, 'parent_holds_input_lease': False})
        # Windows venv python.exe is a redirector: the input owner can be its
        # child. Observe ancestry while alive, then require every observed child
        # to be gone; never infer ancestry from a terminal receipt's claimed PID.
        observed = {}
        root_process = psutil.Process(child.pid)
        def sample():
            try:
                descendants = root_process.children(recursive=True)
            except psutil.NoSuchProcess:
                return
            for process in descendants:
                try:
                    observed[process.pid] = process.create_time()
                except psutil.NoSuchProcess:
                    pass
        deadline, timed_out, stop_sent = time.monotonic() + timeout, False, False
        while True:
            sample()
            try:
                code = child.wait(timeout=.1)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() < deadline:
                    continue
                timed_out = True
                if stop_file is not None and not stop_sent:
                    stop_file.write_text('supervisor episode timeout\n', encoding='utf-8')
                    stop_sent, deadline = True, time.monotonic() + 20
                    continue
                return {'pid': child.pid, 'exited': False, 'timed_out': True,
                        'observed_process_ids': [child.pid, *sorted(observed)],
                        'ownership_unknown': True, 'further_input_blocked': True}
        remaining = []
        for pid, created in observed.items():
            try:
                if psutil.Process(pid).create_time() == created:
                    remaining.append(pid)
            except psutil.NoSuchProcess:
                pass
        return {'pid': child.pid, 'launcher_exited': True, 'exited': not remaining,
                'exit_code': code, 'timed_out': timed_out,
                'observed_process_ids': [child.pid, *sorted(observed)],
                'remaining_observed_process_ids': remaining,
                'ownership_unknown': bool(remaining), 'further_input_blocked': bool(remaining)}


def execute(proposal: Path) -> Path:
    proposal = proposal.resolve()
    raw, decision, registry = validate_proposal(proposal)
    from .session import new_run
    run = new_run(proposal.parent / 'executions', 'execution')
    identifier = raw.get('proposal_id')
    if (type(identifier) is not str or len(identifier) != 32 or
            any(x not in '0123456789abcdef' for x in identifier)):
        raise DirectorRuntimeError('invalid proposal ID')
    result = {'proposal_id': identifier, 'action': decision.action,
              'started_at': now(), 'source': 'supervised_api_director', 'success_verified': False}
    ownership_known = False
    try:
        from .director_native import GameTarget, capture, direct
        target = GameTarget(raw['observation']['pid'], raw['observation']['hwnd'])
        # Revalidates foreground/game identity/BGI/lease before any worker starts.
        # This lease is released inside capture before launching a child.
        current = capture(target, run / 'pre-execution.png')
        result['pre_execution'] = current
        if decision.action == 'observe':
            result.update(status='observed', input_sent=False, observation=current)
            ownership_known = True
        elif decision.action == 'direct':
            result.update(direct(target, decision.controls, run / 'direct-evidence'))
            result['status'] = 'executed_requires_visual_review'
            ownership_known = result.get('inputs_released') is True
        elif decision.action == 'navigate':
            # Use the current developer runner instead of the obsolete slow-only motor.
            from scripts.director_newapi_lumine2 import Route, run_session
            report_path = run_session(task=decision.task, pid=target.pid, hwnd=target.hwnd,
                main_route=Route('http://127.0.0.1:3425/v1',
                                 'group/deepseek-v4.1-flash-1017', 'tools', 45),
                movement_route=Route('http://127.0.0.1:18101/v1',
                                     'Lumine2', 'lumine2_movement', 15),
                max_decisions=decision.max_steps, max_seconds=900,
                output_root=run / 'navigation')
            navigation = load_json(report_path)
            result.update(navigation_report=str(report_path), navigation=navigation,
                          status='navigation_stopped_requires_fresh_observation',
                          input_sent=bool(navigation.get('actions_sent')))
            ownership_known = (navigation.get('inputs_released_at_stop') is True
                               and not navigation.get('actions_uncertain', 0))
            if ownership_known:
                result['observation'] = capture(target, run / 'after-navigation.png')
        elif decision.action == 'combat':
            # Main-agent reviewed CURRENT visible enemies; never pretend Lumine emitted 0.
            sys.path.insert(0, str(INFRA))
            from bgi_main_request import make_main_agent_request
            request = make_main_agent_request(request_id='director-' + uuid.uuid4().hex,
                observed_at=(float(raw['observation']['observed_at']) if type(raw['observation']['observed_at']) in (int, float)
                             else datetime.fromisoformat(raw['observation']['observed_at']).timestamp()),
                reason='developer director observed current combat proposal: ' + decision.evidence,
                game_pid=target.pid, game_hwnd=target.hwnd, stopped_controller_pid=None,
                evidence_path=raw['observation']['path'], evidence_bytes=Path(raw['observation']['path']).read_bytes())
            request_path = run / 'combat-request.json'
            save_json(request_path, request)
            run_id = 'api-director-' + uuid.uuid4().hex[:16]
            worker = run_child([str(GAME_PYTHON), '-B', str(INFRA / 'bgi_supervisor.py'),
                '--request', str(request_path), '--run-id', run_id, '--max-seconds', '150',
                '--allow-main-agent-request'], run, timeout=180)
            receipt = INFRA / (run_id + '.bgi.json')
            result.update(worker=worker, bgi_receipt=str(receipt), zero_policy='one_start_no_stop_toggle',
                          status='bgi_requires_stopped_boundary_and_visual_review', input_sent='see_bgi_receipt')
            if receipt.exists():
                result['bgi'] = load_json(receipt)
            if worker.get('exited') and worker.get('exit_code') == 0:
                # capture repeats authoritative stopped-log validation under its lease.
                # A victory still requires the main agent to inspect the image/task UI.
                result['observation'] = capture(target, run / 'after-bgi.png')
                ownership_known = True
        elif decision.action in {'teleport', 'interact'}:
            group, action_id = (('destinations', decision.destination) if decision.action == 'teleport'
                                else ('interactions', decision.interaction))
            backend = registry[group][action_id]
            receipt_path = run / 'external-result.json'
            command = [str(GAME_PYTHON), '-B', '-m', 'uga.director_external',
                       '--registry', raw['registry'], '--group', group, '--id', action_id,
                       '--registry-sha256', raw['registry_sha256'],
                       '--pid', str(target.pid), '--hwnd', str(target.hwnd), '--out', str(receipt_path)]
            worker = run_child(command, run, timeout=backend.get('timeout_s', 30) + 10)
            result.update(worker=worker, status='external_backend_requires_receipt_review',
                          input_sent='see_external_receipt')
            if receipt_path.exists():
                terminal = load_json(receipt_path)
                result['external_terminal'] = terminal
                valid_terminal = (terminal.get('terminal') is True and terminal.get('accepted') is True
                    and terminal.get('inputs_released') is True and terminal.get('group') == group
                    and terminal.get('id') == action_id and terminal.get('pid') == target.pid
                    and terminal.get('hwnd') == target.hwnd
                    and terminal.get('registry_sha256') == raw['registry_sha256']
                    and terminal.get('script_sha256') == backend['sha256'])
                if worker.get('exited') and worker.get('exit_code') == 0 and valid_terminal:
                    result['observation'] = capture(target, run / 'after-external.png')
                    ownership_known = True
            if not ownership_known:
                result['status'] = 'external_exit_without_confirmed_input_release'
        else:
            raise DirectorRuntimeError('action has no execution backend')
    except BaseException as exc:
        result.update(status='execution_failed', error=type(exc).__name__,
                      input_state='unknown_until_inspected', retry_allowed=False)
        save_json(run / 'execution.json', dict(result, ended_at=now()))
        raise
    result['ownership_known'] = ownership_known
    result['further_input_blocked'] = not ownership_known
    save_json(run / 'execution.json', dict(result, ended_at=now()))
    return run / 'execution.json'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('capture')
    p.add_argument('--pid', type=int, required=True); p.add_argument('--hwnd', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--focus', action='store_true', help='explicit main-agent focus, never a model parameter')
    p = sub.add_parser('propose')
    p.add_argument('--task', required=True); p.add_argument('--observation', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--registry', type=Path, default=DEFAULT_REGISTRY)
    p = sub.add_parser('approve')
    p.add_argument('proposal', type=Path); p.add_argument('--review', default='')
    p = sub.add_parser('execute'); p.add_argument('proposal', type=Path)
    p = sub.add_parser('kb'); p.add_argument('query'); p.add_argument('--limit', type=int, default=6)
    p = sub.add_parser('models'); p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()
    try:
        if args.command == 'capture':
            from .director_native import GameTarget, capture
            result = capture(GameTarget(args.pid, args.hwnd), args.out, focus=args.focus)
            meta = args.out.with_suffix('.observation.json')
            save_json(meta, result)
            print(json.dumps({'observation': str(meta), **result}, ensure_ascii=False))
        elif args.command == 'propose':
            client = DirectorClient(load_settings(args.config))
            print(propose(args.task, args.observation, args.out, client=client, registry=args.registry))
        elif args.command == 'approve':
            print(approve(args.proposal, review=args.review))
        elif args.command == 'execute':
            print(execute(args.proposal))
        elif args.command == 'kb':
            from .director_kb import search, render
            print(render(search(args.query, limit=args.limit)))
        elif args.command == 'models':
            client = DirectorClient(load_settings(args.config))
            print(json.dumps({'models': client.list_models(), 'metadata': client.last_metadata}))
    except DirectorClientError as exc:
        print(json.dumps({'error': exc.kind, 'status': exc.status, 'input_sent': False}), file=sys.stderr)
        return 2
    except Exception as exc:
        # No raw exceptions from providers/configuration/child output are echoed.
        print(json.dumps({'error': type(exc).__name__, 'inspect_local_receipts': True}), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
