"""UGA observation and model ports for the unmodified upstream Lumine2 loop.

Neither a game input action nor a parsed model action passes through UGA here.
The only game environment override selects a window instead of a whole monitor.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import site
import sys
import threading
import time
from uuid import uuid4

from PIL import Image

from .camera_actions import (CAMERA_PROTOCOL, CAMERA_PROFILES, camera_intent,
                             camera_calibration, camera_prompt_template, expand_camera_output)
from .observation import capture_window

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'cebe9b4d904ee9d145221cc91bb449529de4465f'
SOURCE = Path(os.getenv('UGA_LUMINE2_CLIENT_ROOT') or ROOT.parent / 'Universal Game Agent/third_party/Lumine2/client')
STOCK = Path(os.getenv('UGA_LUMINE2_UPSTREAM') or ROOT / 'artifacts/lumine2-upstream' / COMMIT[:8] / 'client')
_HASHES = {
    'run.py': '476e4d057f4e760ba05ea4731774f72c613c558ca1dc1ac81cfb4d01c3a7ff18',
    'env/game_env.py': '0a5f1b1431dde234c93d1e54e5513506fc93f1145f3b222b756fa18a24a4b5bc',
    'env/windows_input.py': '7b6e327ec82c85f89ed550aa6a8b588336148a98eff534f28f6b940bf385d5a2',
    'model/action_protocol.py': '5f816cda3b4d58ffb434613e2c7f95ff3942b301ed7248fef3776fcc6da0dd2b',
    'model/inference.py': 'c675c0d76bd0ab632313d6a8a4079d8eabab8277ba30f15047a1aa713921353e',
    'model/interruptible.py': 'f8e2bc37fde202b9af6fb5a2742d2a5e096e3095cec1b8470a66357d130ea125',
    'model/client.py': '1e72f7015238e49b562f0a1ef5c4da9e4137fce8fbfb76111c032cee8d102186',
    'cli.py': '20f4eec30765e2d2c3309bd71aafdb1f9421c5a0dcaf5ad149a3155654b9f026',
    'config.py': '3a11c9abbf97659d8355fb4baeb744bdd40814a2a2dd7023cd27a08c57b8c030',
    'paths.py': '48a7075e24bb88c61e109bbaf2c00584f131d2957ee03833ad86d0f22708f9f1',
    'env/stop_hotkey.py': '5ae1f8ac99986ed0b995aca68b437bdb36f88e641f480208c43c568275f9a6be',
    'step_log.py': '143166d09515ceba92a75ab1b07049b7d23a41db3e47c7159f7d526372d931eb',
    '../config.json': 'c3e57d1c3451ff5af8c29c6a27266af277b55acca055f141322dd86c3c6d4cbf',
    '../prompts/games/genshin_impact_cn.txt': 'ec134d7444910352072e102ce8853f7759bb0ffe104a1fac9653275114767bd7',
    '../prompts/modes/instant.txt': '7b51e6b5a0f410932894c14c3af31257adba5908672bd87c09f409ef5deb35bf',
    '../prompts/modes/reasoning.txt': '47ac3dd67c5373792d8f12ade04cecc5c10f924d64469322e664cc852d114ac2',
}


def verify_client(root):
    if not (root / 'pyproject.toml').is_file():
        raise FileNotFoundError(f'Incomplete upstream checkout: {root}. Run scripts/prepare_lumine2_upstream.py')
    for name, digest in _HASHES.items():
        path = root / 'lumine2_client' / name
        if not path.is_file():
            raise FileNotFoundError(f'{path} missing. Run scripts/prepare_lumine2_upstream.py')
        if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
            raise RuntimeError(f'Not upstream {COMMIT[:8]}: {path}')


def _camera_template(template):
    """Replace free mouse coordinates with the shared named action grammar."""
    return camera_prompt_template(template)


def load_client(root=STOCK):
    root = root.resolve()
    verify_client(root)
    for name, module in tuple(sys.modules.items()):
        if name == 'lumine2_client' or name.startswith('lumine2_client.'):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError('A different Lumine2 client is already loaded. Restart the MCP connection.')
    packages = SOURCE / '.venv/Lib/site-packages'
    if packages.is_dir() and str(packages) not in sys.path:
        site.addsitedir(str(packages))
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))


class _WindowFeed:
    def __init__(self, game, ref):
        self.closed = threading.Event()
        self.worker = threading.Thread(target=self._capture, args=(game, ref), daemon=True)
        self.worker.start()

    def _capture(self, game, ref):
        import numpy as np
        try:
            while not self.closed.is_set():
                start = time.monotonic()
                image = capture_window(ref)
                game._store_frame(np.asarray(image)[:, :, ::-1])
                self.closed.wait(max(0., start + 1/game.obs_fps - time.monotonic()))
        except Exception as exc:
            game._capture_failed(exc)
        finally:
            game.capture_closed.set()

    def stop(self):
        self.closed.set()
        self.worker.join()


def window_game(ref, stop):
    from lumine2_client.env.game_env import GeneralGameEnv
    from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS

    class WindowGame(GeneralGameEnv):
        def _init_capture(self):
            self._attach_game()
            if (self.game_pid, self.game_hwnd) != (ref.pid, ref.hwnd):
                raise RuntimeError('Native client selected a different window')
            self.capture_control = _WindowFeed(self, ref)

    return WindowGame(obs_fps=OBS_FPS, action_fps=ACTION_FPS, process_name='YuanShen.exe', stop_event=stop)


def action_kind(slots):
    if not slots:
        return 'unknown'
    keys = {k.lower() for _, group in slots for k in group}
    if keys.intersection(('w', 'a', 's', 'd')):
        return 'movement'
    if keys or any(mouse[2] for mouse, _ in slots):
        return 'other'
    return 'camera_only' if any(x or y for (x, y, _), _ in slots) else 'empty'


class _Journal:
    def __init__(self, stream, emit, source, decisions):
        self.stream, self.emit, self.source, self.decisions = stream, emit, source, decisions

    def write(self, line):
        self.stream.write(line)
        record = json.loads(line)
        decision = self.decisions.get(record.get('observation_index'))
        if decision:
            record['camera_model_output'] = decision['raw']
            record['camera_parser_input'] = decision['expanded']
            record['camera_action'] = decision['camera']
            record['camera_profile'] = decision['profile']
        for key in ('processed_frame', 'system_message', 'reasoning_history', 'thought', 'raw_output'):
            record.pop(key, None)
        self.emit(dict(record, event='receipt', model_source=self.source,
                       action_kind=action_kind(record.get('action_string'))))

    def flush(self):
        self.stream.flush()


class _DirectorModel:
    """A director's native replies stand in for ModelClient.complete, one per observation."""
    mode = 'instant'
    last_reasoning_context = last_request_timing = None

    def __init__(self, replies):
        self.replies = replies

    def reset(self):
        pass

    def complete(self, messages, *, observation_index):
        return self.replies[observation_index]


class _ObservedModel:
    """Attach current guidance and expand named turns at the native parser boundary."""
    def __init__(self, model, emit, direction, instruction, path, source, profile='world', context=None):
        self.model, self.emit, self.direction = model, emit, direction
        self.instruction, self.path, self.source = instruction, path, source
        self.profile = profile
        self.context = dict(context or {})
        self.decisions = {}

    def __getattr__(self, key):
        return getattr(self.model, key)

    def complete(self, messages, *, observation_index):
        start = time.perf_counter()
        parts = messages[-1]['content']
        marker = None
        if self.direction:
            try:
                jpeg = next(p['image_url'] for p in parts if p['type'] == 'image_url')
                with Image.open(io.BytesIO(base64.b64decode(jpeg.split(',', 1)[1]))) as image:
                    marker = self.direction(image.convert('RGB'))
            except Exception as error:
                marker = {'hint': '任务徽标识别失败', 'error': str(error)}
        hint = (marker or {}).get('hint', '')
        user_text = ''
        if self.source == 'lumine2':
            lines = []
            if self.instruction:
                lines.append('本轮指令：' + self.instruction)
            for key, label in (('landmark', '本轮目标地标：'), ('observed', '本轮现场观察：'),
                               ('expected', '预期画面变化：')):
                if self.context.get(key):
                    lines.append(label + self.context[key])
            if hint:
                lines.append('本帧任务方向：' + hint)
            if (marker or {}).get('device_hint'):
                lines.append(marker['device_hint'])
            if (marker or {}).get('receipt_hint'):
                lines.append(marker['receipt_hint'])
            user_text = '\n'.join(lines)
            if user_text:
                parts.insert(0, {'type': 'text', 'text': user_text})
        self.emit(dict(event='request', model_source=self.source, observation_index=observation_index,
                       instruction=self.instruction, direction=hint, marker=marker, log=str(self.path),
                       camera_profile=self.profile, camera_calibration=camera_calibration(self.profile),
                       direction_ms=round((time.perf_counter()-start)*1000, 2),
                       user_text=user_text, system_prompt=messages[0]['content']))
        start = time.perf_counter()
        raw_reply = self.model.complete(messages, observation_index=observation_index)
        try:
            expanded = expand_camera_output(raw_reply, self.profile)
            camera = camera_intent(raw_reply)
        except ValueError as error:
            self.emit(dict(event='decision', model_source=self.source,
                           observation_index=observation_index, raw=raw_reply,
                           camera_profile=self.profile, conversion_error=str(error),
                           elapsed_s=time.perf_counter()-start))
            raise
        self.decisions[observation_index] = dict(raw=raw_reply, expanded=expanded,
                                                  camera=camera, profile=self.profile)
        self.emit(dict(event='decision', model_source=self.source, observation_index=observation_index,
                       raw=raw_reply, raw_named_output=raw_reply, camera=camera,
                       camera_profile=self.profile, camera_calibration=camera_calibration(self.profile),
                       expanded=expanded, expanded_output=expanded,
                       elapsed_s=time.perf_counter()-start))
        return expanded


class StockLumine2:
    profile = 'world'
    direction = None

    def __init__(self, ref, directory, url, *, game_factory=window_game, task=''):
        self.ref, self.directory, self.url = ref, Path(directory), url
        self.game_factory = game_factory
        self.task = task
        self.local_context = {}
        self._run_lock = threading.Lock()
        self.game = None
        self._closed = False
        self._context_initialized = False

    def capture(self):
        return capture_window(self.ref)

    @property
    def held_inputs(self):
        game = self.game
        active = game.active_keys.copy() if game is not None else set()
        buttons = active.intersection(('LMB','RMB','MMB'))
        return {'keys': sorted(active - buttons), 'buttons': sorted(buttons)}

    def interrupt(self):
        game = self.game
        if game is not None:
            game.stop_event.set()
        # The director already signalled the native StopController event. Only
        # upstream run_loop drains its action worker and releases what it held.
        with self._run_lock:
            pass

    def close(self):
        self._closed = True
        self.interrupt()

    def reset_scene(self):
        """Start a fresh SASH history on the next delegation after map travel."""
        self._context_initialized = False

    def run(self, instruction, stop, emit, *, max_steps=0, replies=None):
        from contextlib import ExitStack
        from lumine2_client.cli import parse_args, apply_config, list_games, load_prompt, build_system_prompt
        from lumine2_client.env.stop_hotkey import StopController
        from lumine2_client.model.client import make_model_client
        from lumine2_client.model.interruptible import InterruptibleModel
        from lumine2_client.run import run_loop

        source = 'lumine2' if replies is None else 'director'
        path = self.directory / f'native-{uuid4().hex}.jsonl'
        args = parse_args(['--game','genshin_impact_cn','--instruction='+instruction,
                           '--max-steps',str(max_steps if replies is None else len(replies))])
        apply_config(args, list_games())
        with self._run_lock, ExitStack() as resources:
            if stop.is_set() or self._closed:
                return
            controller = StopController()
            controller.event = stop
            resources.enter_context(controller)
            try:
                if replies is None:
                    client = resources.enter_context(make_model_client())
                    client.api_url = self.url.rstrip('/')
                    if not client.api_url.endswith('/chat/completions'):
                        client.api_url += '/chat/completions' if client.api_url.endswith('/v1') else '/v1/chat/completions'
                    health_url = client.api_url.replace('/v1/chat/completions', '/health')
                    response = controller.call(client._request, 'get', health_url, timeout=client.timeout)
                    response.raise_for_status()
                    if response.json().get('camera_protocol') != CAMERA_PROTOCOL:
                        raise RuntimeError(f'Lumine2 requires SASH {CAMERA_PROTOCOL} for named camera actions.')
                    config = controller.call(client.check_server_config, log_path=path)
                else:
                    client, config = _DirectorModel(replies), {}
                prompt = build_system_prompt(_camera_template(load_prompt(args.game, client.mode)), self.task,
                                             config.get('reasoning_history_rounds'))
                model = InterruptibleModel(client, controller)
                if source == 'lumine2' and self._context_initialized:
                    # Keep SASH's session history across director handoffs and
                    # local re-entry. The system task stays fixed; per-run orders
                    # travel with each observation in _ObservedModel.complete.
                    model.was_reset = True
                else:
                    model.reset()
                    if source == 'lumine2':
                        self._context_initialized = True
                controller.check()
                self.game = self.game_factory(self.ref, stop)
                if self.profile not in CAMERA_PROFILES:
                    raise ValueError(f'unknown camera profile: {self.profile!r}')
                observed = _ObservedModel(model, emit, self.direction, instruction, path, source, self.profile,
                                          context=self.local_context)
                with path.open('a', encoding='utf-8') as stream:
                    run_loop(self.game, observed, args,
                             _Journal(stream, emit, source, observed.decisions), system_prompt=prompt)
            except KeyboardInterrupt:
                if not stop.is_set():
                    raise
            finally:
                if self.game is not None:
                    self.game.close()
                    if not any(self.held_inputs.values()):
                        self.game = None
                held = self.held_inputs
                emit(dict(event='released', model_source=source, held_inputs=held,
                          inputs_released=not any(held.values())))
