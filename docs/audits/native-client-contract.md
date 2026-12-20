# Lumine2 native SASH client contract for UGA

Scope: offline adapter contract, based on the local checkout
`F:\Universal Game Agent\third_party\Lumine2` at Git HEAD
`cebe9b4d904ee9d145221cc91bb449529de4465f`. The client worktree has UGA
changes; this note distinguishes verified clean upstream files from patched
files. No service, model, game, or credentials were accessed for this work.

## Integration contract

`uga/lumine2_native_client.py` exports:

- `NativeLumine2Client(client_root, *, session_goal, game="genshin_impact_cn", mode="instant", model="Lumine2", max_tokens=512, reasoning_history_rounds=None, image_backend="native")`
- `client.build_request(frame, *, current_instruction=None, observation_index=None, request_id=None) -> NativeRequest`
- `client.decode_response(response) -> NativeActionReply`
- `encode_native_frame(frame, *, backend="native") -> (data_url, (1280, 720))`

`client_root` must point to the native `client/` directory. The adapter reads
the native game/mode prompt files and imports its dependency-free
`lumine2_client/model/action_protocol.py` directly; it does not import or run
the native client loop, input device, capture provider, or server. Transport,
server reset, authentication, UGA input, and action execution remain outside
this module.

`session_goal` is substituted once into the native system prompt. Preserve that
prompt for the life of one SASH session: the server explicitly keeps its own
history and a changed system prompt resets the session. When a short target
changes between observations, pass it as `current_instruction`; it becomes the
sole optional user text part alongside the fresh image. Omit it for the native
image-only user turn. The request contains only the system message and current
user message—do not append a client-side transcript. SASH ignores earlier
client-supplied turns and appends its own current turn to server history.

In `instant` mode the request sets `action_only: true`; in `reasoning` mode it
sets `include_reasoning_context: true`, and attaches `observation_index` to the
current user message when supplied. Reasoning prompts that contain
`<history_rounds>` need the count reported by the server. Neither mode sends a
temperature or top-p override: native SASH owns sampling. `NativeRequest.body`
is JSON bytes; merge `NativeRequest.headers` with transport-owned headers (for
example Authorization) in the existing UGA adapter.

`decode_response` accepts the native content string, a decoded OpenAI-style
response object, or its UTF-8 JSON bytes. It calls the native pure action
parser and exposes its six native per-slot actions as `native_actions`. It then
calls UGA's existing `uga.lumine2_protocol.parse_lumine2_action` to produce
`chunk` and `uga_step`; `reasoning_context` is carried through when present.
The latter adapter retains UGA's executable key/host representation; it does
not dispatch input. The UGA caller remains responsible for transport receipt,
any input lease, executing the macro, and verifying new observations.

Native actions allocate mouse motion across the six 33 ms slots (and wheel
motion across the slots with keys), while UGA's existing `uga.native.NativeInput`
accepts a single `Chunk` and executes that chunk's camera/wheel delta at the
start of its six key slots. `native_actions` retains the original timing model
if a future UGA host adapter needs it; this task does not add a second controller
or change UGA input behavior.

## Evidence and source distinction

- `client/lumine2_client/model/client.py` is unchanged relative to the stated
  HEAD (`git diff --exit-code HEAD -- client/lumine2_client/model/client.py`
  was clean). Its `complete()` contract (lines 175–200) sends `model`,
  `messages`, `max_tokens`, and `stream: false`; instant mode adds
  `action_only: true`, while reasoning mode adds
  `include_reasoning_context: true` and optional per-user `observation_index`.
  It does not send sampling overrides.
- `client/lumine2_client/model/action_protocol.py` is unchanged relative to the
  stated HEAD (same clean-diff check) and is imported directly from disk. It
  is dependency-free and documents a 5 Hz observation, 30 Hz actions, six
  slices, and the native tagged action format (lines 9–11, 186–220).
- `client/lumine2_client/cli.py` composes
  `prompts/games/<game>.txt` with `prompts/modes/{instant,reasoning}[.en].txt`,
  then substitutes `<instruction>` and (when present) `<history_rounds>`
  (lines 110–131).
  `prompts/games/genshin_impact_cn.txt` and `prompts/modes/instant.txt` are the
  sources for the default mode here.
- `client/lumine2_client/model/inference.py` is modified in this worktree:
  `git diff` shows UGA-specific GameScaling instruction injection and parser
  dispatch. It is intentionally not used as a claim about untouched upstream
  behavior; none of its modified implementation was copied.
- `server/docs/API.md` says to submit the system prompt and current user frame,
  that earlier messages are ignored, the server owns history/KV, and a changed
  system prompt, explicit `/reset`, or idle timeout starts a new session
  (lines 10–14, 49–62). `server/sash/server.py` reads the first system message
  and current final user message, uses `action_only`, and returns a completion
  with one assistant
  content string. It returns `reasoning_context` when requested in reasoning
  mode.
- `client/lumine2_client/model/inference.py` resizes native captured frames to
  1280x720 and JPEG encodes them. The adapter preserves those dimensions and
  defaults to the same OpenCV `INTER_LINEAR` resize, BGR conversion, and
  default JPEG encoding via `image_backend="native"`. The surrounding
  inference file is patched: its diff against HEAD contains other UGA hunks,
  but not the `process_frame` function (lines 116–125); the isolated function
  is used only after that hunk-level comparison, not as an unqualified
  upstream reference. If OpenCV is not
  available, a caller may explicitly select `image_backend="pillow"`; that
  compatibility encoder preserves size/format but is not byte-for-byte
  identical to OpenCV.
- Existing UGA report `docs/audits/native-lumine2-bgi-assets-20261213.md`
  (sections “原生 Lumine2、SASH 与 UGA 接口差异” and “授权与移植边界”)
  records that the sibling client has UGA patches and separately identifies
  SASH session ownership and the boundary between SASH and UGA control.

## License / provenance

The adapter implementation here is newly authored and does not copy upstream
implementation code. Prompt text and the native action parser are read from the
user-selected Lumine2 client checkout at runtime; that repository ships its
Apache-2.0 `LICENSE`. The source reference is LumineResearch/Lumine2 at the
commit above; upstream attribution remains with that project. No new license
file was added and this UGA module is not represented as an upstream file or
as a relicensed copy. Preserve the upstream repository and its license when
distributing the referenced client sources/prompts.

## Offline test

Run from the UGA workspace:

```powershell
python -m unittest tests.test_lumine2_native_client -v
```

The test uses synthetic in-memory screenshots and response data only. It does
not start or probe an HTTP service, request a model, inspect secrets, or control
a game.
