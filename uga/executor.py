"""The execution layer: what a decision model is allowed to do to the game.

This module is deliberately not a policy. It exposes a small, auditable set of
verbs -- look, walk, interact, macro, teleport, observe -- and refuses anything
that would let the caller type arbitrary input. A model (local 9B, a hosted
VLM, or a script) picks one verb at a time; this layer turns it into bounded
input, re-observes the frame, and reports what it saw.

Two invariants are carried over from :mod:`uga.abilities`:

* every dispatch is foreground-gated and cancellable, and every exit path
  releases keys before returning;
* preview is the default and sends nothing.

``advance`` runs one block of a :mod:`uga.guide` route. Open-loop blocks it can
resolve alone; closed-loop blocks go round a loop in which ``policy`` supplies
the input for each fresh frame. That loop is the seam the model plugs into.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .abilities import MAX_STEPS, MacroError, Step, parse_step, run
from .guide import Block, Guide, GuideError, brief
from .guide import plan as guide_plan
from .movement import InputRefused
from .knowledge_hub import SEARCH_SCHEMA

SLOT_MS = 200
WALK_RANGE = (20, 3_000)
WALK_PACES = {'tap': 60, 'short': 200, 'medium': 500, 'long': 1_000, 'extended': 2_000}
MAX_ROUNDS = 40
_MOVE = ('W', 'A', 'S', 'D')
_NOT_GIVEN = object()


class ExecutorError(RuntimeError):
    """The caller asked for something the layer will not do."""


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    tool: str
    data: dict = field(default_factory=dict)
    error: str = ''

    def as_dict(self) -> dict:
        out = {'ok': self.ok, 'tool': self.tool, **self.data}
        if self.error:
            out['error'] = self.error
        return out


@dataclass(frozen=True, slots=True)
class PolicyReply:
    """One decision model's answer for one frame.

    ``done`` is separate from "no steps" on purpose: standing still and having
    finished a block look identical in the input stream and mean different
    things to a route.
    """

    steps: tuple[Step, ...] = ()
    done: bool = False
    note: str = ''


@dataclass(frozen=True, slots=True)
class Proof:
    """Whether a block's success criterion currently holds."""

    satisfied: bool
    seen: str = ''
    undecided: bool = False


def _steps(raw) -> tuple[Step, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) > MAX_STEPS:
        raise ExecutorError(f'steps must be a list of at most {MAX_STEPS} items')
    return tuple(parse_step(item) for item in raw)


class Executor:
    """Bounded gameplay verbs plus a route runner, with no policy of its own.

    Every collaborator is injected, so the whole layer runs headless in tests:
    ``driver`` dispatches input, ``capture`` grabs a window frame, ``observe``
    reads a scene, ``labels`` reads on-screen text, ``policy`` resolves a frame,
    ``teleport`` performs an out-of-band jump (BetterGI).
    """

    def __init__(self, *, driver=None, capture=None, observe=None, labels=None,
                 policy=None, teleport=None, locate=None, track=None, guard=None,
                 clock=time.monotonic, pause=time.sleep, pixels_per_degree=None):
        self.driver = driver
        self.capture = capture
        self.observe = observe
        self.labels = labels
        self.policy = policy
        self.teleport = teleport
        self.locate = locate
        self.track = track
        self.guard = guard or (lambda: None)
        self.clock = clock
        self.pause = pause
        self.pixels_per_degree = pixels_per_degree
        self.log: list[dict] = []

    # -- position ------------------------------------------------------------

    def position_text(self, fix) -> str:
        """One line of measured where-am-I, or an explicit 'unknown'.

        A failed match is reported as unknown, never as "no movement": the two
        read the same in the input trace and mean opposite things to a policy.
        """
        if fix is None:
            if self.locate is None:
                return 'no reference locator attached — inspect the screenshot and HUD state directly'
            return 'unknown — the mini-map did not match; release keys and re-look'
        if not hasattr(fix, 'offset'):
            return f'position {tuple(fix)}'
        if self.track is None:
            return f'reference frame {fix.index}, offset ' \
                   f'({fix.offset[0]:+.1f}, {fix.offset[1]:+.1f}) reference px'
        row = self.track.progress(fix)
        parts = [f'{row["fraction"] * 100:.0f}% along the reference walk '
                 f'(reference frame {fix.index})']
        if 'segment' in row and 'nearest_px' in row:
            parts.append(f'segment {row["segment"] + 1}; {row["nearest_px"]:.1f} reference px off path')
        if row['ahead']:
            parts.append(f'next landmark {row["ahead"]} '
                         f'{self.track.distance(fix, row["ahead"]):.1f} px away')
        for name in self.track.landmarks:
            if name != row['ahead']:
                parts.append(f'{name} {self.track.distance(fix, name):.1f} px')
        if getattr(fix, 'age_s', 0):
            parts.append(f'reading {fix.age_s:.1f} s old')
        return '; '.join(parts)

    # -- verbs ---------------------------------------------------------------

    def observe_now(self, *, frame=None) -> ToolResult:
        if self.capture is None and frame is None:
            return ToolResult(False, 'observe', error='no_capture')
        frame = self.capture() if frame is None else frame
        scene = self.observe(frame) if self.observe else None
        texts = [label.text for label in self.labels(frame)] if self.labels else []
        fix = self.locate(frame) if self.locate else None
        data = {'frame_size': list(frame.size), 'texts': texts[:20],
                'position': (fix.as_dict() if hasattr(fix, 'as_dict')
                             else list(fix) if fix is not None else None),
                'position_text': self.position_text(fix)}
        try:
            from .observation import inspect_hud
            hud = inspect_hud(frame)
            data['hud'] = hud
        except Exception:
            pass  # Non-PIL test frames may not support HUD inspection.
        try:
            from .observation import inspect_spatial
            data['spatial'] = inspect_spatial(frame)
        except Exception:
            pass  # Non-PIL test frames may not support spatial inspection.
        if scene is not None:
            data['scene'] = {'kind': scene.kind, 'text': scene.text,
                             'distance': scene.distance, 'npc': scene.npc}
        return ToolResult(True, 'observe', data)

    def walk(self, keys, ms: int | None = None, *, pace: str | None = None,
             preview: bool = False) -> ToolResult:
        """Hold a movement chord for a bounded duration, then release before observing again.

        ``pace`` exposes named, model-friendly movement tiers; ``ms`` remains
        available to trusted callers and older clients. Exactly one is required.
        """
        if pace is not None:
            if ms is not None or pace not in WALK_PACES:
                return ToolResult(False, 'walk', error='provide exactly one valid pace or ms')
            ms = WALK_PACES[pace]
        elif type(ms) is not int:
            return ToolResult(False, 'walk', error='provide exactly one valid pace or ms')
        if type(ms) is not int or not WALK_RANGE[0] <= ms <= WALK_RANGE[1]:
            return ToolResult(False, 'walk', error=f'ms must be {WALK_RANGE[0]}-{WALK_RANGE[1]}')
        if not isinstance(keys, (list, tuple)) or not 1 <= len(keys) <= 2:
            return ToolResult(False, 'walk', error='keys must list 1-2 movement keys')
        tokens = [key.strip().upper() if type(key) is str else key for key in keys]
        bad = next((key for key in tokens if key not in _MOVE), None)
        if bad is not None:
            return ToolResult(False, 'walk', error=f'unknown movement key: {bad!r}')
        if len(set(tokens)) != len(tokens):
            return ToolResult(False, 'walk', error='duplicate movement key')
        for axis in (frozenset('WS'), frozenset('AD')):
            if len(axis & set(tokens)) > 1:
                return ToolResult(False, 'walk', error='conflicting movement axis')
        return self._dispatch('walk', [{'op': 'hold', 'keys': tokens, 'ms': ms}], preview=preview)

    def look(self, dx: int, dy: int = 0, *, preview: bool = False) -> ToolResult:
        return self._dispatch('look', [{'op': 'look', 'dx': dx, 'dy': dy}], preview=preview)

    def interact(self, *, preview: bool = False) -> ToolResult:
        return self._dispatch('interact', [{'op': 'tap', 'keys': ['F']},
                                           {'op': 'wait', 'ms': 800}], preview=preview)

    def macro(self, steps, *, preview: bool = False) -> ToolResult:
        if not isinstance(steps, (list, tuple)):
            return ToolResult(False, 'macro', error='steps must be a list')
        return self._dispatch('macro', list(steps), preview=preview)

    def jump_to(self, destination: str, *, preview: bool = False) -> ToolResult:
        """Request a destination teleport through a configured external backend.

        Without that backend, the caller can still use ``uga_macro`` to operate
        the visible map one observed step at a time; this method never guesses
        screen coordinates or reports a map click as an arrival.
        """
        if (type(destination) is not str or not destination.strip()
                or len(destination) > 128 or any(ord(ch) < 32 for ch in destination)):
            return ToolResult(False, 'teleport', error='destination must be 1-128 printable characters')
        destination = destination.strip()
        if preview:
            return ToolResult(True, 'teleport', {'destination': destination, 'preview': True,
                                                 'backend': self.teleport is not None,
                                                 'map_ui_fallback_available': True,
                                                 'arrival_verified': False})
        if self.teleport is None:
            return ToolResult(False, 'teleport', {'destination': destination,
                                                   'map_ui_fallback_available': True,
                                                   'arrival_verified': False},
                              error='no_teleport_backend (use observed map UI with uga_macro)')
        try:
            result = self.teleport(destination)
        except Exception as exc:
            return ToolResult(False, 'teleport', {'destination': destination,
                                                   'arrival_verified': False},
                              error=f'{type(exc).__name__}: {str(exc)[:200]}')
        if isinstance(result, ToolResult):
            return result
        if type(result) is dict:
            state = result.get('state')
            ok = state == 'returned'
            return ToolResult(ok, 'teleport', {'destination': destination, 'backend_result': result,
                                                'arrival_verified': False},
                              error='' if ok else f'backend_state:{state or "unknown"}')
        return ToolResult(False, 'teleport', {'destination': destination, 'arrival_verified': False},
                          error='teleport backend returned an unsupported receipt')

    def _dispatch(self, tool: str, raw_steps, *, preview=False) -> ToolResult:
        if preview:
            return ToolResult(True, tool, {'steps': len(raw_steps), 'preview': True})
        if self.driver is None:
            return ToolResult(False, tool, error='no_driver')
        try:
            steps = _steps(raw_steps)
            self.guard()
            rows = run(self.driver, steps, cancel_check=self.guard)
        except (GuideError, MacroError) as exc:
            return ToolResult(False, tool, error=str(exc))
        except InputRefused:
            raise
        except Exception as exc:                      # InputRefused, OsError, ...
            return ToolResult(False, tool, error=f'{type(exc).__name__}: {exc}')
        return ToolResult(True, tool, {'ran': rows})

    # -- proof ---------------------------------------------------------------

    def proof(self, block: Block, *, frame=None, scene=None, fix=_NOT_GIVEN) -> Proof:
        """Check a block's success criterion against what the screen shows."""
        evidence = block.evidence
        if evidence is None:
            return Proof(False, 'no_criterion')
        needle = (evidence.contains or evidence.text).strip()
        if evidence.kind == 'manual':
            return Proof(False, 'manual', undecided=True)
        if evidence.kind == 'route':
            position = self._route_proof(needle, evidence.within_px, frame=frame, fix=fix)
            if not position.satisfied or not evidence.visual:
                return position
            from .p28_witness import inspect_native
            visual = inspect_native(frame)
            return Proof(visual.get('visible') is True, f'{position.seen}; {visual.get("reason")}')
        if not needle:
            return Proof(False, 'empty_criterion', undecided=True)
        scene = scene if scene is not None else (self.observe(frame) if self.observe else None)
        if evidence.kind == 'scene':
            if scene is not None and needle.lower() in (scene.text or '').lower():
                return Proof(True, scene.text)
            return Proof(False, (scene.text if scene else '') or 'scene unread')
        if evidence.kind == 'prompt':
            if scene is not None and needle in (scene.npc or ''):
                return Proof(True, scene.npc)
            return Proof(False, (scene.npc if scene else '') or 'no prompt')
        # ocr / toast both read glyphs; toast additionally lives in the reward band,
        # which we cannot isolate reliably, so text presence is the honest check.
        if self.labels is None:
            return Proof(False, 'no_ocr', undecided=True)
        texts = [label.text for label in self.labels(frame)]
        hit = next((t for t in texts if needle in t), '')
        return Proof(bool(hit), hit or f'{len(texts)} labels, none matched')

    def _route_proof(self, landmark: str, within_px: float, *, frame=None,
                     fix=_NOT_GIVEN) -> Proof:
        """Success is a measured position, never a claim.

        Three outcomes, deliberately distinct: inside the radius is satisfied,
        a trustworthy fix outside it is a plain "not yet", and no fix at all is
        *undecided* -- "unknown where I am" must not be scored as "did not
        arrive", because that is the state a lost match produces.
        """
        if not landmark:
            return Proof(False, 'route criterion needs a landmark', undecided=True)
        if self.track is None or self.locate is None:
            return Proof(False, 'no_track', undecided=True)
        reading = self.locate(frame) if fix is _NOT_GIVEN else fix
        if reading is None:
            return Proof(False, 'position unknown', undecided=True)
        distance = self.track.distance(reading, landmark)
        seen = f'{landmark} {distance:.1f} px ({reading.inliers}/{reading.mutual} inliers)'
        return Proof(distance <= within_px, seen)

    # -- route ---------------------------------------------------------------

    def advance(self, guide: Guide, index: int, *, preview=False,
                on_frame=None) -> ToolResult:
        """Resolve exactly one block. Never runs ahead into the next one."""
        block = guide.block(index)
        started = self.clock()
        trail: list[dict] = []

        def record(entry):
            entry['t_s'] = round(self.clock() - started, 2)
            trail.append(entry)
            self.log.append({'block': block.id, **entry})

        if block.external:
            if block.kind == 'teleport':
                result = self.jump_to(block.anchor, preview=preview)
                record({'op': 'teleport', 'ok': result.ok, 'error': result.error})
                return ToolResult(result.ok, 'advance', {
                    'block': block.id, 'kind': block.kind, 'trail': trail,
                    **result.data}, result.error)
            return ToolResult(False, 'advance', {'block': block.id, 'kind': block.kind,
                                                 'trail': trail},
                              error='external_required (combat belongs to BetterGI)')

        compiled = guide_plan(block, pixels_per_degree=self.pixels_per_degree)
        if not compiled['needs_policy']:
            if preview:
                return ToolResult(True, 'advance', {'block': block.id, 'preview': True,
                                                    'steps': compiled['steps']})
            result = self._dispatch('advance', compiled['steps'], preview=False)
            record({'op': 'open_loop', 'steps': compiled['steps'], 'ok': result.ok})
            if not result.ok:
                return ToolResult(False, 'advance', {'block': block.id, 'trail': trail},
                                  result.error)
            proof = self.proof(block, frame=self.capture() if self.capture else None)
            record({'op': 'proof', 'satisfied': proof.satisfied, 'seen': proof.seen})
            # An action that ran is not the same as a result that was seen. When
            # no criterion can be read (no OCR, empty evidence), the block is
            # reported as unverified rather than silently counted as a success.
            return ToolResult(proof.satisfied or proof.undecided or block.evidence is None,
                              'advance', {'block': block.id, 'kind': block.kind,
                                          'proof': proof.seen,
                                          'verified': proof.satisfied, 'trail': trail})

        if self.policy is None or self.capture is None:
            return ToolResult(False, 'advance', {'block': block.id},
                              error='policy_required (no decision model attached)')
        if preview:
            return ToolResult(True, 'advance', {'block': block.id, 'preview': True,
                                                'needs_policy': True,
                                                'brief': brief(guide, index)})

        deadline = started + block.budget_s
        last = ''
        for round_no in range(1, MAX_ROUNDS + 1):
            try:
                self.guard()
            except Exception as exc:                 # focus lost, F8, dead window
                record({'op': 'guard', 'error': f'{type(exc).__name__}: {exc}'})
                return ToolResult(False, 'advance', {'block': block.id, 'rounds': round_no,
                                                     'trail': trail},
                                  error=f'input refused: {exc}')
            frame = self.capture()
            if on_frame is not None:
                on_frame(frame)
            scene = self.observe(frame) if self.observe else None
            # One mini-map reading per round, shared by the proof and the brief:
            # localizing twice would let the two disagree about where we are.
            fix = self.locate(frame) if self.locate else None
            proof = self.proof(block, frame=frame, scene=scene, fix=fix)
            record({'op': 'observe', 'round': round_no, 'satisfied': proof.satisfied,
                    'undecided': proof.undecided, 'seen': proof.seen,
                    'position': fix.as_dict() if fix is not None else None,
                    'scene': (scene.kind if scene else None)})
            if proof.satisfied:
                return ToolResult(True, 'advance', {'block': block.id, 'rounds': round_no,
                                                    'proof': proof.seen, 'trail': trail})
            if proof.undecided and proof.seen == 'manual':
                return ToolResult(False, 'advance', {'block': block.id, 'trail': trail},
                                  error='manual_confirmation_required')
            if self.clock() > deadline:
                break
            try:
                reply = self.policy(frame, brief(guide, index, last=last,
                                                 hint=self.position_text(fix)))
            except Exception as exc:
                record({'op': 'policy', 'error': f'{type(exc).__name__}: {exc}'})
                return ToolResult(False, 'advance', {'block': block.id, 'trail': trail},
                                  error=f'policy failed: {exc}')
            if reply is None:
                reply = PolicyReply()
            last = reply.note
            record({'op': 'policy', 'round': round_no, 'steps': len(reply.steps),
                    'done': reply.done, 'note': reply.note[:160]})
            if reply.done:
                # A claim of completion is checked, not trusted: the block's own
                # criterion decides. Only an unreadable criterion lets it stand.
                confirm = proof  # same frame, same fix; no second vote
                record({'op': 'done_claim', 'satisfied': confirm.satisfied,
                        'undecided': confirm.undecided, 'seen': confirm.seen})
                if confirm.satisfied or (confirm.undecided and block.evidence and block.evidence.kind != 'route'):
                    return ToolResult(True, 'advance', {'block': block.id,
                                                        'rounds': round_no, 'by': 'policy',
                                                        'proof': confirm.seen, 'trail': trail})
                last = f'done rejected, criterion not visible ({confirm.seen})'
                continue
            if not reply.steps:
                self.pause(0.4)
                continue
            try:
                self.guard()
                run(self.driver, reply.steps, cancel_check=self.guard)
            except Exception as exc:
                record({'op': 'input', 'error': f'{type(exc).__name__}: {exc}'})
                return ToolResult(False, 'advance', {'block': block.id, 'trail': trail},
                                  error=f'input refused: {exc}')
            if block.evidence is None:
                # A block with no readable criterion (a camera turn, a scripted
                # tap) is done once its input ran. Claiming more would be a lie.
                return ToolResult(True, 'advance', {'block': block.id, 'rounds': round_no,
                                                    'by': 'executed', 'trail': trail})

        return ToolResult(False, 'advance', {'block': block.id, 'rounds': MAX_ROUNDS,
                                             'trail': trail},
                          error=f'budget {block.budget_s:g}s exhausted; on_fail={block.on_fail}')

    def run_route(self, guide: Guide, *, preview=False, on_frame=None,
                  start: int = 0, limit: int | None = None) -> dict:
        """Walk the route block by block, stopping at the first hard failure."""
        done: list[str] = []
        rows = []
        stop = 'completed'
        blocks = guide.blocks[start:None if limit is None else start + limit]
        for offset, block in enumerate(blocks):
            index = start + offset
            result = self.advance(guide, index, preview=preview, on_frame=on_frame)
            rows.append({'index': index, 'block': block.id, 'kind': block.kind,
                         'ok': result.ok, 'error': result.error,
                         'data': {k: v for k, v in result.data.items() if k != 'trail'}})
            if not result.ok:
                stop = 'failed:' + (result.error.split(' ')[0] if result.error else 'unverified')
                if block.on_fail == 'skip':
                    continue
                break
            done.append(block.id)
        return {'route_id': guide.route_id, 'stop': stop, 'done': done,
                'blocks': rows, 'log': self.log}


# -- the tool surface a model sees ------------------------------------------

TOOLS = (
    {'name': 'uga_kb_search',
     'description': 'Read local guide, mechanics and pitfall references without game input. Compare with current HUD.',
     'parameters': SEARCH_SCHEMA},
    {'name': 'uga_observe',
     'description': 'The autonomous loop already attaches the latest screenshot and HUD state '
                    'to every turn. Do not call uga_observe routinely before acting; use it only '
                    'when you deliberately want to wait for and inspect a fresh observation.',
     'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
    {'name': 'uga_zoom',
     'description': 'Crop and magnify a candidate object, distant doorway/star/pedestal, or HUD region without sending game input. Attaches a lossless PNG close-up (with auto-brightening in dark caves when enhance=true) on the next turn. Use before delegating whenever two distant objects look similar (<40 px) or dark silhouettes are ambiguous.',
     'parameters': {'type': 'object', 'required': ['at'],
                    'properties': {'at': {'type': 'array', 'minItems': 2, 'maxItems': 2,
                                          'items': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0}},
                                   'scale': {'type': 'number', 'minimum': 1.5, 'maximum': 6.0},
                                   'enhance': {'type': 'boolean'},
                                   'label': {'type': 'string', 'maxLength': 80}},
                    'additionalProperties': False}},
    {'name': 'uga_walk',
     'description': 'Hold W/A/S/D briefly, then release before observing again. Choose pace '
                    'tiers: tap=60, short=200, medium=500, long=1000, extended=2000 ms. Use for '
                    'nearby targets <5m; use medium/long to get unstuck or pass through doors. '
                    'For a visible landmark 5-20m away, prefer uga_lumine2_move. Prefer short '
                    'corrections near hazards; never hold keys during inference. Exactly one '
                    'of pace or ms is required.',
     'parameters': {'type': 'object', 'required': ['keys'],
                    'properties': {'keys': {'type': 'array', 'items': {'type': 'string',
                                    'enum': ['W', 'A', 'S', 'D']}, 'minItems': 1, 'maxItems': 2},
                                   'pace': {'type': 'string', 'enum': ['tap', 'short', 'medium', 'long', 'extended']},
                                    'ms': {'type': 'integer', 'minimum': 20, 'maximum': 3000}},
                    'additionalProperties': False}},
    {'name': 'uga_lumine2_move',
     'description': 'Delegate bounded visual movement to Lumine2. The target must already be '
                    'visible in the current screenshot; describe concrete visual features and '
                    'screen bearing. Prefer 10-14 batches. It receives a fresh screenshot per '
                    'batch and returns a fresh observation. A receipt with handoff=true and '
                    'net_walk_batches=0 means no movement, never arrival. It can steer, walk, '
                    'run, sprint, jump or glide along a visibly safe route, and use a matching '
                    'F/Enter prompt or visible UI click. Keep the objective short; it cannot '
                    'fight, open maps, buy items, or change account/settings.',
     'parameters': {'type': 'object', 'required': ['objective'],
                    'properties': {'objective': {'type': 'string', 'minLength': 1, 'maxLength': 400},
                                   'max_batches': {'type': 'integer', 'minimum': 1, 'maximum': 16},
                                   'visible_landmark': {'type': 'string', 'minLength': 1, 'maxLength': 120},
                                   'screen_bearing': {'type': 'string', 'enum': [
                                       'center', 'front_left', 'front_right', 'down_ahead', 'up_ahead']}},
                    'additionalProperties': False}},
    {'name': 'uga_look',
     'description': 'Rotate the camera by a relative mouse delta (max +/-900). Positive dx '
                    'turns right. Align the target using the horizontal -400..+400 camera dx '
                    'ruler at the top of the screenshot. While searching for a route, keep '
                    'each |dx| <= 350 to preserve overlap between frames; never alternate '
                    '+/-900 blind turns.',
     'parameters': {'type': 'object', 'required': ['dx'],
                    'properties': {'dx': {'type': 'integer', 'minimum': -900, 'maximum': 900},
                                   'dy': {'type': 'integer', 'minimum': -900, 'maximum': 900}},
                    'additionalProperties': False}},
    {'name': 'uga_interact',
     'description': 'Press F once.',
     'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
    {'name': 'uga_macro',
     'description': 'Run short, bounded discrete control sequences for a visible interface or puzzle, then re-observe. Do not use uga_macro for routine path tracking, camera steering, sprinting, or gliding; delegate those decisions to the local movement subcontroller. Click/drag coordinates must be visible in the current screenshot.',
     'parameters': {'type': 'object', 'required': ['steps'],
                    'properties': {'steps': {'type': 'array', 'minItems': 1, 'maxItems': 40,
                                             'items': {
                                                 'type': 'object',
                                                 'required': ['op'],
                                                 'additionalProperties': False,
                                                 'properties': {
                                                     'op': {'type': 'string', 'enum': [
                                                         'wait', 'hold', 'tap', 'click', 'double_click',
                                                         'drag', 'scroll', 'look', 'chunk']},
                                                     'keys': {'type': 'array', 'minItems': 1, 'maxItems': 4,
                                                              'items': {'type': 'string'},
                                                              'description': 'Use lowercase "one" through '
                                                              '"four" or "1" through "4" for number-row '
                                                              'character slots. Uppercase "Four" means '
                                                              'F4 (Battle Pass), not character 4.'},
                                                     'ms': {'type': 'integer', 'minimum': 0, 'maximum': 8000},
                                                     'at': {'type': 'array', 'minItems': 2, 'maxItems': 2,
                                                            'items': {'type': 'number', 'minimum': 0, 'maximum': 1}},
                                                     'to': {'type': 'array', 'minItems': 2, 'maxItems': 2,
                                                            'items': {'type': 'number', 'minimum': 0, 'maximum': 1}},
                                                     'dx': {'type': 'integer', 'minimum': -900, 'maximum': 900},
                                                     'dy': {'type': 'integer', 'minimum': -900, 'maximum': 900},
                                                     'notches': {'type': 'integer', 'minimum': -5, 'maximum': 5},
                                                     'steps': {'type': 'integer', 'minimum': 2, 'maximum': 40},
                                                     'action': {'type': 'string'},
                                                 },
                                             }}},
                    'additionalProperties': False}},
    {'name': 'uga_teleport',
     'description': 'Request a direct BetterGI teleport to one uniquely resolvable named waypoint. On ambiguity or if no direct backend exists, use the observed map UI via short uga_macro calls; a selected pin or returned API call is not proof of arrival.',
     'parameters': {'type': 'object', 'required': ['destination'],
                    'properties': {'destination': {'type': 'string', 'minLength': 1, 'maxLength': 128}},
                    'additionalProperties': False}},
    {'name': 'uga_survey',
     'description': 'Stage-1 visual naming and localization before high-commitment movement (uga_lumine2_move). Catalogue 1-5 visible landmarks with normalized [x, y] coordinates, screen_bearing, and est_distance_m, and name chosen_target (or empty string if target is off-screen). Sends no game input and automatically attaches a close-up zoom when the target is distant or marked needs_zoom=true.',
     'parameters': {'type': 'object', 'required': ['landmarks', 'chosen_target'],
                    'properties': {
                        'landmarks': {'type': 'array', 'minItems': 1, 'maxItems': 5,
                                      'items': {'type': 'object',
                                                'required': ['name', 'at', 'screen_bearing', 'est_distance_m'],
                                                'additionalProperties': False,
                                                'properties': {
                                                    'name': {'type': 'string', 'minLength': 1, 'maxLength': 100},
                                                    'at': {'type': 'array', 'minItems': 2, 'maxItems': 2,
                                                           'items': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0}},
                                                    'screen_bearing': {'type': 'string', 'enum': ['center', 'front_left', 'front_right', 'down_ahead', 'up_ahead']},
                                                    'est_distance_m': {'type': 'number', 'minimum': 0.5, 'maximum': 60.0},
                                                    'is_target': {'type': 'boolean'},
                                                    'needs_zoom': {'type': 'boolean'}}}},
                        'chosen_target': {'type': 'string', 'maxLength': 120},
                        'route_note': {'type': 'string', 'maxLength': 200}},
                    'additionalProperties': False}},
    {'name': 'uga_done',
     'description': 'Declare the current route block finished. Only call this after the '
                    'block success criterion is visible on screen; the runner verifies it '
                    'independently and will not accept a claim it cannot confirm.',
     'parameters': {'type': 'object', 'properties': {'reason': {'type': 'string',
                                                                'maxLength': 200}},
                    'additionalProperties': False}},
)


def tool_schemas() -> list[dict]:
    """OpenAI/Anthropic-compatible function definitions for this layer."""
    return [{'type': 'function', 'function': dict(tool)} for tool in TOOLS]


def save_tool_schemas(path) -> Path:
    import json
    target = Path(path)
    target.write_text(json.dumps(tool_schemas(), ensure_ascii=False, indent=2),
                      encoding='utf-8')
    return target
