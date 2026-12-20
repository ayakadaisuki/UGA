"""Lumine2's own run_loop, window-bound game and interruptible model client."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from uuid import uuid4

from PIL import Image

from .camera_actions import (CAMERA_PROTOCOL, camera_delta, camera_intent,
                             camera_prompt_template, expand_camera_output)

CLIENT = Path(__file__).resolve().parents[2] / 'Universal Game Agent/third_party/Lumine2/client'


def action_kind(slots):
    """Classify native receipts without changing or interpreting their effect on the world."""
    if not slots:
        return 'unknown'
    keys = {key.lower() for _, group in slots for key in group}
    if keys.intersection(('w', 'a', 's', 'd')):
        return 'movement'
    if keys or any(mouse[2] for mouse, _ in slots):
        return 'other'
    return 'camera_only' if any(x or y for (x, y, _), _ in slots) else 'empty'


class _Receipts:
    """StepLogger writes one complete JSON line after each native outcome."""
    def __init__(self, stream, emit):
        self.stream, self.emit = stream, emit

    def write(self, text):
        self.stream.write(text)
        row = json.loads(text)
        for key in ('processed_frame', 'reasoning_history', 'system_message', 'thought', 'raw_output'):
            row.pop(key, None)
        self.emit(dict(row, event='receipt', action_kind=action_kind(row.get('action_string'))))

    def flush(self):
        self.stream.flush()


def _template(mode):
    from lumine2_client.cli import load_prompt
    return camera_prompt_template(load_prompt('genshin_impact_cn', mode))


def _reset_slot_busy(exc):
    # ModelClient.reset wraps requests.HTTPError in RuntimeError.
    response = getattr(exc.__cause__, 'response', None)
    if getattr(response, 'status_code', None) != 409:
        return False
    try:
        detail = response.json()
    except ValueError:
        return False
    return isinstance(detail, dict) and detail.get('detail') == 'Model inference slot is busy'


class NativeRuntime:
    def __init__(self, game, model_factory, log_dir, *, direction=None, profile='world'):
        self.game, self.model_factory = game, model_factory
        self.log_dir = Path(log_dir)
        self.direction, self.profile = direction, profile
        self._round = threading.Lock()  # Only another loop or close waits for log teardown.
        self._inputs = threading.RLock()
        self._stop = None
        self._closed = False
        self._buttons = set()
        self._keys = set()
        self._direct_stop = threading.Event()

    @classmethod
    def open(cls, *, target: str, log_dir, direction=None, client_root=None,
             api_url=None, profile='world'):
        from .windows import WindowRef
        from .observation import capture_window
        ref = WindowRef.parse(target)
        root = Path(client_root or CLIENT).resolve()
        if not (root / 'lumine2_client/run.py').is_file():
            raise FileNotFoundError(f'Lumine2 client missing at {root}')
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from lumine2_client.env.game_env import GeneralGameEnv
        from lumine2_client.env.workspace_window_capture import WindowCaptureControl
        from lumine2_client.model.client import make_model_client
        from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
        import win32process

        class SelectedGame(GeneralGameEnv):
            def _read_observation(self, **options):
                # Keep frame age in the receipt. Only window identity and new
                # focus determine which capture belongs to the selected game.
                options['check_age'] = False
                return super()._read_observation(**options)

            def _attach_game(self):
                if win32process.GetWindowThreadProcessId(ref.hwnd)[1] != ref.pid:
                    raise RuntimeError(f'Game window changed: {ref}')
                self.game_pid, self.game_hwnd = ref.pid, ref.hwnd

            def _init_capture(self):
                self._attach_game()
                self.capture_control = WindowCaptureControl(self, capture_window, WindowRef, 1/self.obs_fps)

        def client():
            model = make_model_client()
            if api_url:
                url = api_url.rstrip('/')
                if not url.endswith('/chat/completions'):
                    url += '/chat/completions' if url.endswith('/v1') else '/v1/chat/completions'
                model.api_url = url
            return model

        game = SelectedGame(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                            process_name='YuanShen.exe', blocked_keys=())
        runtime = cls(game, client, log_dir, direction=direction, profile=profile)
        runtime._ref = ref
        return runtime

    def capture(self) -> Image.Image:
        # A direct observation must work before the capture thread's first frame
        # and after run_loop sets its own game stop event during normal exit.
        from .observation import capture_window
        return capture_window(self._ref)

    @property
    def held_inputs(self):
        # Snapshot without waiting for an entire native step. Interrupt/close
        # synchronize with the input worker before taking their final snapshot.
        return {'keys': sorted(self.game.active_keys | self._keys), 'buttons': sorted(self._buttons.copy())}

    def run(self, instruction: str, stop: threading.Event, on_event: Callable[[dict], None], *, max_steps=0):
        from lumine2_client.env.stop_hotkey import StopController
        from lumine2_client.model.interruptible import InterruptibleModel
        from lumine2_client.model.action_protocol import parse_output
        from lumine2_client.cli import build_system_prompt
        from lumine2_client.run import run_loop

        with self._round:
            with self._inputs:
                if stop.is_set():
                    return
                if self._closed:
                    raise RuntimeError('Runtime closed')
                self._stop = stop
            game = self.game
            controller = StopController()
            controller.event = stop
            game.stop_event = stop
            original = game.observe, game.step, game.reset, game._release_keys
            frames = {}
            index = 0
            profile = self.profile
            path = self.log_dir / f'native-{uuid4().hex}.jsonl'

            def observe():
                nonlocal index
                frame, meta = original[0]()
                # The native loop has only one pending inference. Drop a frame
                # left by a failed JPEG encode before storing its successor.
                frames.clear()
                frames[index] = frame
                index += 1
                return frame, meta

            def synchronized(fn, *, release=False):
                def call(*args, **kwargs):
                    with self._inputs:
                        if not release:
                            controller.check()
                        return fn(*args, **kwargs)
                return call

            class Model(InterruptibleModel):
                def reset_context(inner):
                    # An abandoned HTTP request can still own SASH's single slot.
                    started = time.perf_counter()
                    retries = 0
                    delay = 0.05
                    while True:
                        try:
                            super().reset_context()
                        except RuntimeError as exc:
                            if not _reset_slot_busy(exc):
                                raise
                            retries += 1
                            on_event(dict(event='reset_busy', retries=retries,
                                          elapsed_s=time.perf_counter()-started))
                            controller.wait(delay)
                            delay = min(0.5, delay * 2)
                        else:
                            if retries:
                                on_event(dict(event='reset_recovered', retries=retries,
                                              elapsed_s=time.perf_counter()-started))
                            return

                def complete(inner, messages, *, observation_index):
                    controller.check()
                    frame = frames.pop(observation_index)
                    direction_start = time.perf_counter()
                    evidence = self.direction(Image.fromarray(frame[:, :, ::-1])) if self.direction else ''
                    hint = evidence.get('hint', '') if isinstance(evidence, dict) else evidence
                    direction_ms = (time.perf_counter()-direction_start) * 1000
                    controller.check()
                    # SASH resets its KV prefix when system changes. Keep direction
                    # beside this image, without mutating the shared system message.
                    prompt = messages[0]['content']
                    # Keep the image last, as in native image-only turns. The model
                    # sees the actual order, with observations separate from the goal.
                    text = ('本帧：' + hint + '。\n' if hint else '') + '当前目标：' + instruction
                    messages[-1]['content'].insert(0, {'type': 'text', 'text': text})
                    on_event(dict(event='request', observation_index=observation_index,
                                  instruction=instruction, direction=hint, user_text=text, system_prompt=prompt,
                                  marker=evidence if isinstance(evidence, dict) else None,
                                  direction_ms=direction_ms, camera_profile=profile, log=str(path)))
                    start = time.perf_counter()
                    raw = super().complete(messages, observation_index=observation_index)
                    try:
                        camera = camera_intent(raw)
                        expanded = expand_camera_output(raw, profile)
                    except ValueError as error:
                        on_event(dict(event='decision', observation_index=observation_index,
                                      raw=raw, camera_profile=profile, conversion_error=str(error),
                                      elapsed_s=time.perf_counter()-start))
                        raise
                    on_event(dict(event='decision', observation_index=observation_index,
                                  raw=raw, raw_named_output=raw, camera=camera,
                                  camera_profile=profile, expanded=expanded, expanded_output=expanded,
                                  elapsed_s=time.perf_counter()-start))
                    return expanded

                def parse_action(inner, text, frame):
                    return parse_output(expand_camera_output(text, profile))

            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with controller, self.model_factory() as client, path.open('a', encoding='utf-8') as stream:
                    # Official check_server_config retains only known fields. Check
                    # the extension separately before interpreting enum IDs.
                    url = client.api_url.replace('/v1/chat/completions', '/health')
                    response = controller.call(client._request, 'get', url, timeout=client.timeout)
                    response.raise_for_status()
                    if response.json().get('camera_protocol') != CAMERA_PROTOCOL:
                        raise RuntimeError(f'Lumine2 requires SASH {CAMERA_PROTOCOL} for named camera IDs')
                    config = controller.call(client.check_server_config, log_path=path)
                    prompt = build_system_prompt(_template(client.mode), instruction,
                                                 config.get('reasoning_history_rounds'))
                    args = SimpleNamespace(instruction=instruction, max_steps=max_steps,
                                           handoff_release_keys=frozenset())
                    game.observe, game.step = observe, synchronized(original[1])
                    game.reset, game._release_keys = synchronized(original[2]), synchronized(original[3], release=True)
                    run_loop(game, Model(client, controller), args, _Receipts(stream, on_event), system_prompt=prompt)
            except KeyboardInterrupt:
                if not stop.is_set():
                    raise
            finally:
                with self._inputs:
                    game.observe, game.step, game.reset, game._release_keys = original
                    self._stop = None
                    game._execute_no_op_action()
                    held = self.held_inputs
                on_event(dict(event='released', held_inputs=held, inputs_released=not any(held.values())))

    def interrupt(self):
        # Wake native ActionTimer and StopController before waiting for the
        # input worker. HTTP, logging and inference never own the input lock.
        stop = self._stop
        if stop is not None:
            stop.set()
        self._direct_stop.set()
        with self._inputs:
            if self._stop is not None:
                self._stop.set()
            self.game._execute_no_op_action()
            if self._keys or self._buttons:
                from lumine2_client.env import windows_input as native
                for key in tuple(self._keys):
                    self._release(native.set_key, self._keys, key)
                for button in tuple(self._buttons):
                    self._release(native.set_mouse_button, self._buttons, button)

    @staticmethod
    def _release(fn, held, key):
        if key in held:
            if not fn(key, False):
                raise RuntimeError(f'Native release failed: {key}')
            held.remove(key)

    def perform(self, action: dict, *, cancel=None):
        from lumine2_client.env import windows_input as native
        if self._stop is not None and not self._stop.is_set():
            self.interrupt()
        with self._inputs:
            if self._closed:
                raise RuntimeError('Runtime closed')
            self._direct_stop = stop = cancel if cancel is not None else threading.Event()
            if stop.is_set():
                return dict(action=action, status='interrupted')
            kind = action['kind']
            if hasattr(self, '_ref'):
                import win32gui
                self.game._attach_game()
                if win32gui.GetForegroundWindow() != self._ref.hwnd:
                    raise RuntimeError('Selected game is not foreground')
            if kind == 'camera':
                delta = camera_delta(action['name'], action.get('profile', self.profile))
                if not native.move_mouse(*delta):
                    raise RuntimeError('Native mouse movement failed')
            else:
                duration = float(action.get('ms', 33)) / 1000
                if kind == 'key':
                    fn, held, key = native.set_key, self._keys, action['key'].lower()
                elif kind in ('click', 'drag'):
                    fn, held, key = native.set_mouse_button, self._buttons, action.get('button', 'left')
                    suffix = '1' if kind == 'drag' else ''
                    self._cursor(action['x'+suffix], action['y'+suffix])
                else:
                    raise ValueError(f'Unknown direct action: {kind}')
                if not fn(key, True):
                    raise RuntimeError(f'Native press failed: {key}')
                held.add(key)
                try:
                    if kind == 'drag':
                        start = time.monotonic()
                        while not stop.is_set():
                            u = min(1, (time.monotonic()-start)/duration) if duration > 0 else 1
                            self._cursor(*(round(action[a+'1']*(1-u)+action[a+'2']*u) for a in 'xy'))
                            if u == 1:
                                break
                            stop.wait(min(1/60, duration*(1-u)))
                    else:
                        stop.wait(duration)
                finally:
                    self._release(fn, held, key)
            return dict(action=action, status='interrupted' if stop.is_set() else 'executed')

    def _cursor(self, x, y):
        import win32gui
        import win32api
        from .windows import physical_pixels
        with physical_pixels():
            win32api.SetCursorPos(win32gui.ClientToScreen(self.game.game_hwnd, (int(x), int(y))))

    def close(self):
        self._closed = True
        self.interrupt()
        with self._round:
            self.game.close()
