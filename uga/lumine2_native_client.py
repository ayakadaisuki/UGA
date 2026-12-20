"""SASH-native Lumine2 request construction for UGA.

This module builds the OpenAI-style request expected by Lumine2's native
client/server pair. It does not connect, capture a screen, manage a server, or
dispatch input. Point ``client_root`` at the licensed native client checkout;
its prompt files and dependency-free action parser are read directly from that
checkout rather than copied into UGA.

The session goal is compiled into a stable system prompt. Keep it unchanged
while using one SASH session; pass ``current_instruction`` for an optional
per-observation hint so short movement updates do not invalidate SASH's cached
system prompt.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from functools import lru_cache
import io
import json
from pathlib import Path
import re
import types
import uuid


NATIVE_FRAME_SIZE = (1280, 720)
DEFAULT_MAX_TOKENS = 512
_GAME_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}\Z")
_MODES = frozenset(("instant", "reasoning"))


class NativeLumine2Error(ValueError):
    """The native prompt, request, or action reply could not be constructed."""


@dataclass(frozen=True, slots=True)
class NativeRequest:
    """A ready-to-send request; transport, credentials, and execution stay in UGA."""

    payload: dict
    body: bytes
    headers: dict[str, str]
    system_prompt: str
    image_size: tuple[int, int]


@dataclass(frozen=True, slots=True)
class NativeActionReply:
    """Native-parser view plus UGA's executable macro representation."""

    output: str
    thought: str
    native_actions: list
    uga_step: dict
    chunk: object
    reasoning_context: dict | None = None


@lru_cache(maxsize=8)
def _load_native_action_protocol(source: str):
    """Load the upstream pure parser from the explicitly selected checkout."""
    path = Path(source)
    if not path.is_file():
        raise NativeLumine2Error(f"native action parser is missing: {path}")
    # action_protocol.py is dependency-free and has no package-relative imports,
    # so it can be reused without importing the client loop or input backend.
    module_name = "_uga_lumine2_action_protocol_" + uuid.uuid5(
        uuid.NAMESPACE_URL, str(path.resolve())
    ).hex
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    try:
        # Execute only the selected pure source and avoid creating __pycache__
        # beside the external checkout. No sys.path or package import changes.
        code = path.read_text(encoding="utf-8")
        # Reviewed upstream cebe9b4d, normalizing CRLF for Windows checkouts.
        if hashlib.sha256(code.encode()).hexdigest() != '5f816cda3b4d58ffb434613e2c7f95ff3942b301ed7248fef3776fcc6da0dd2b':
            raise NativeLumine2Error('unverified native action parser, expected Lumine2 cebe9b4d')
        exec(compile(code, str(path), "exec"), module.__dict__)
    except (OSError, UnicodeError, SyntaxError, ImportError) as exc:
        raise NativeLumine2Error("could not import the native action protocol module") from exc
    if not callable(getattr(module, "parse_output", None)):
        raise NativeLumine2Error("native action protocol does not expose parse_output")
    return module


def _nonempty_text(value, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise NativeLumine2Error(f"{label} must be non-empty text")
    return value.strip()


def encode_native_frame(frame, *, backend: str = "native") -> tuple[str, tuple[int, int]]:
    """Encode one PIL screenshot as a native-sized 1280x720 JPEG data URL."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise NativeLumine2Error("Pillow is required to encode the current screenshot") from exc
    if not isinstance(frame, Image.Image):
        raise NativeLumine2Error("frame must be a PIL image owned by the UGA caller")
    if frame.width <= 0 or frame.height <= 0:
        raise NativeLumine2Error("frame has invalid dimensions")
    image = frame.convert("RGB")
    if backend == "native":
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise NativeLumine2Error(
                "native frame encoding needs OpenCV and numpy; select image_backend='pillow' "
                "explicitly to use the compatible PIL encoder") from exc
        # Native capture supplies BGR arrays. UGA supplies PIL RGB screenshots,
        # so preserve the native codec input by explicitly converting RGB->BGR.
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, NATIVE_FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
        ok, jpeg = cv2.imencode(".jpg", resized)
        if not ok:
            raise NativeLumine2Error("native frame JPEG encoding failed")
        jpeg_bytes = jpeg.tobytes()
    elif backend == "pillow":
        image = image.resize(NATIVE_FRAME_SIZE, Image.Resampling.BILINEAR)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        jpeg_bytes = buffer.getvalue()
    else:
        raise NativeLumine2Error("image backend must be 'native' or 'pillow'")
    encoded = base64.b64encode(jpeg_bytes).decode("ascii")
    return "data:image/jpeg;base64," + encoded, NATIVE_FRAME_SIZE


class NativeLumine2Client:
    """Build native SASH requests and adapt action replies for UGA.

    ``client_root`` is the upstream ``client/`` directory containing
    ``lumine2_client`` and ``prompts``. This object never owns HTTP transport.
    """

    def __init__(self, client_root: str | Path, *, session_goal: str,
                 game: str = "genshin_impact_cn", mode: str = "instant",
                 model: str = "Lumine2", max_tokens: int = DEFAULT_MAX_TOKENS,
                 reasoning_history_rounds: int | None = None,
                 image_backend: str = "native"):
        self.client_root = Path(client_root).expanduser().resolve()
        self.session_goal = _nonempty_text(session_goal, "session_goal")
        if type(game) is not str or _GAME_NAME.fullmatch(game) is None:
            raise NativeLumine2Error("game must be a native prompt name")
        if type(mode) is not str or mode not in _MODES:
            raise NativeLumine2Error("mode must be 'instant' or 'reasoning'")
        self.game = game
        self.mode = mode
        self.model = _nonempty_text(model, "model")
        if type(max_tokens) is not int or max_tokens < 1:
            raise NativeLumine2Error("max_tokens must be a positive integer")
        if reasoning_history_rounds is not None and (
                type(reasoning_history_rounds) is not int or reasoning_history_rounds < 0):
            raise NativeLumine2Error("reasoning_history_rounds must be a non-negative integer")
        self.max_tokens = max_tokens
        self.reasoning_history_rounds = reasoning_history_rounds
        if type(image_backend) is not str or image_backend not in {"native", "pillow"}:
            raise NativeLumine2Error("image_backend must be 'native' or 'pillow'")
        self.image_backend = image_backend
        client_package = self.client_root / "lumine2_client"
        if not client_package.is_dir():
            raise NativeLumine2Error(f"not a Lumine2 client root: {self.client_root}")
        self._action_protocol = _load_native_action_protocol(
            str(client_package / "model" / "action_protocol.py"))
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        if not self.client_root.is_dir():
            raise NativeLumine2Error(f"native client root is missing: {self.client_root}")
        prompt_root = self.client_root / "prompts"
        game_path = prompt_root / "games" / f"{self.game}.txt"
        language_suffix = ".en" if self.game.endswith(("_en", "-en")) else ""
        mode_path = prompt_root / "modes" / f"{self.mode}{language_suffix}.txt"
        try:
            game_prompt = game_path.read_text(encoding="utf-8-sig").rstrip()
            mode_prompt = mode_path.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError) as exc:
            raise NativeLumine2Error("native game/mode prompt files could not be read") from exc
        if not game_prompt or not mode_prompt:
            raise NativeLumine2Error("native game/mode prompt is empty")
        prompt = game_prompt + "\n\n" + mode_prompt
        if "<instruction>" not in prompt:
            raise NativeLumine2Error("native prompt is missing its <instruction> placeholder")
        if "<history_rounds>" in prompt:
            rounds = self.reasoning_history_rounds
            if rounds is None:
                raise NativeLumine2Error(
                    "reasoning prompt needs server-reported reasoning_history_rounds")
            prompt = prompt.replace("<history_rounds>", str(rounds))
        return prompt.replace("<instruction>", self.session_goal)

    def build_request(self, frame, *, current_instruction: str | None = None,
                      observation_index: int | None = None,
                      request_id: str | None = None) -> NativeRequest:
        """Return the native current-frame request without sending it anywhere."""
        image_url, image_size = encode_native_frame(frame, backend=self.image_backend)
        content = []
        if current_instruction is not None:
            content.append({"type": "text", "text": _nonempty_text(
                current_instruction, "current_instruction")})
        content.append({"type": "image_url", "image_url": {"url": image_url}})
        user_message = {"role": "user", "content": content}
        if observation_index is not None:
            if type(observation_index) is not int or observation_index < 0:
                raise NativeLumine2Error("observation_index must be a non-negative integer")
            if self.mode == "reasoning":
                user_message["observation_index"] = observation_index
        messages = [
            {"role": "system", "content": self.system_prompt},
            user_message,
        ]
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.mode == "instant":
            # Native instant mode starts at the action token and omits thoughts.
            payload["action_only"] = True
        else:
            # SASH retains the actual turns; this asks for the compact reasoning
            # context receipt without sending a client-maintained transcript.
            payload["include_reasoning_context"] = True
        if request_id is None:
            request_id = uuid.uuid4().hex
        if type(request_id) is not str or not request_id or len(request_id) > 128:
            raise NativeLumine2Error("request_id must contain 1-128 characters")
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Evaluation-Request-Id": request_id,
        }
        return NativeRequest(payload, body, headers, self.system_prompt, image_size)

    def decode_response(self, response) -> NativeActionReply:
        """Parse native output and reuse UGA's executable Lumine2 wire adapter."""
        reasoning_context = None
        if type(response) is bytes:
            try:
                response = json.loads(response.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise NativeLumine2Error("SASH response is not valid UTF-8 JSON") from exc
        if type(response) is dict:
            choices = response.get("choices")
            if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
                raise NativeLumine2Error("SASH response must contain exactly one choice")
            message = choices[0].get("message")
            if type(message) is not dict or message.get("role", "assistant") != "assistant":
                raise NativeLumine2Error("SASH response has no assistant message")
            if message.get("tool_calls") or message.get("function_call"):
                raise NativeLumine2Error("native SASH action response must not contain tool calls")
            if choices[0].get("finish_reason") not in (None, "stop"):
                raise NativeLumine2Error("SASH action response was incomplete")
            output = message.get("content")
            reasoning_context = response.get("reasoning_context")
            if type(output) is list:
                output = "".join(p.get("text", "") for p in output
                                 if type(p) is dict and type(p.get("text")) is str)
            if self.mode == "reasoning" and (
                    type(reasoning_context) is not dict or
                    type(reasoning_context.get("history")) is not list):
                raise NativeLumine2Error("SASH reasoning response needs reasoning_context.history")
        else:
            output = response
        if type(output) is not str or not output.strip():
            raise NativeLumine2Error("SASH returned an empty or non-text action")
        try:
            thought, native_actions = self._action_protocol.parse_output(output)
            from .lumine2_protocol import parse_lumine2_action
            chunk = parse_lumine2_action(output)
        except (ImportError, ValueError) as exc:
            raise NativeLumine2Error(f"invalid native Lumine2 action: {exc}") from exc
        return NativeActionReply(
            output=output,
            thought=thought,
            native_actions=native_actions,
            uga_step={"op": "chunk", "action": chunk.history_text},
            chunk=chunk,
            reasoning_context=reasoning_context,
        )
