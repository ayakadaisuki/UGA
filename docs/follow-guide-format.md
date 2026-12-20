# Follow-guide format

Follow routes keep the existing `schema_version: 1` `uga.guide` document unchanged. A sibling `<route>.follow.json` contains non-executable safety metadata:

- `version: 1`, `blocks` keyed by existing block id, and `references` keyed by existing block id.
- Block `status` is `reference`, `verified-historical`, `historical-local-only`, `unverified`, `blocked`, or `handoff`. `verified-historical` never means current-run verification; `historical-local-only` is scoped to the named reviewed local capture and its single stage, never a broader route/completion claim.
- Sidecar `blocks` must have exactly one entry for every route block id. `references` may be sparse, but every key in either map must be a route block id; reject duplicate JSON keys when validating edits (normal JSON parsing may silently retain only the last value).
- `acceptance` types are `prompt+object`, `device`, `visual`, `quest-completion`, and `manual`. An acceptance describes what a fresh frame must show; it does not send input.
- `available_actions` are action classes only (for example `observe`, `exit-visible-device`, `handoff-battle`); key bindings remain in the caller/controller.
- References may carry application-specific predicate template roles; for `window-relay-response`, `socket-context`, `success-speaker`, and `success-line` must jointly match. A device-mode HUD is not beam-emission evidence. Positive frames are examples, while an explicitly labeled negative frame must not satisfy the predicate.
- `references[].roi_norm` is `[x1,y1,x2,y2]` in 0..1 and always has `coordinate_scope: reference-image-only` when present. It is never a live game coordinate.
- `role` may identify `object`, `arrival-object`, `arrival`, `prompt`, `device`, `reflector-support`, `quest-title`, or `quest-completion`. Glide arrival additionally needs `landing-contact` (feet making contact with the reviewed destination) and `ground-control` (lit ordinary controls). A recognizable roof while flying, or disappearance of the wings, does not satisfy the landing checkpoint. Neither a missing reference nor a per-frame `aim_calibration` estimate authorizes input.
- `river-upper-79m-start` is a historical-local-only route from the reviewed 79m upper-platform spawn through the left solid slope and main bridge to the first mirror stairs. It does not apply to a shallow-water start; verify fresh landmarks before movement. Do not infer world bearings from video screen-left/right.

Load with `uga.follow_guide.load_follow_guide(path)`. It returns the schema-native `Guide` plus metadata and references; no capture, input, game, or model service is started.
