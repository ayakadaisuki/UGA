"""Route documents: video walkthroughs turned into bounded, executable blocks.

A *guide* is what a walkthrough video becomes once it is machine-readable --
an ordered list of blocks, each carrying one semantic instruction, an optional
visual cue, and an explicit success criterion. The document is data only: it
never holds key chords, pixel coordinates tied to one resolution, or code.

The important split is :data:`OPEN_LOOP` versus :data:`NEEDS_POLICY`.

* Open-loop blocks can be turned into input by this project alone. Pressing F on
  a highlighted chest does not depend on what the frame looks like.
* Closed-loop blocks cannot. Walking toward "the lone tree" is a perception
  problem, so those blocks only declare a goal; a decision model resolves them
  step by step through :mod:`uga.executor`.
* A few kinds are :data:`EXTERNAL`: teleporting and fighting belong to BetterGI,
  not to a 200 ms keyboard policy.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

KINDS = ('teleport', 'look', 'goto', 'climb', 'glide', 'interact', 'puzzle',
         'combat', 'verify')
OPEN_LOOP = frozenset(('interact',))
NEEDS_POLICY = frozenset(('look', 'goto', 'climb', 'glide', 'puzzle', 'verify'))
EXTERNAL = frozenset(('teleport', 'combat'))
EVIDENCE_KINDS = ('ocr', 'scene', 'toast', 'prompt', 'manual', 'route')
ON_FAIL = ('stop', 'skip', 'replan')

MAX_BLOCKS = 40
MAX_TEXT = 240
_ID = re.compile(r'^[a-z0-9][a-z0-9-]{0,31}$')


class GuideError(ValueError):
    """The document is not a bounded, unambiguous route."""


@dataclass(frozen=True, slots=True)
class Evidence:
    """What the frame must show before a block counts as done.

    ``manual`` means no automatic proof exists; the run stops and asks the
    operator rather than claiming success, which is how automation silently
    drifts into wrong states.

    ``route`` is the mini-map criterion: the character's located position must
    sit within ``within_px`` reference pixels of the named landmark. It exists
    because a walk block's real success is "I am at the lamp", not "the screen
    shows the word 开启" -- the prompt only appears once you are close enough to
    interact, which is a different event.
    """

    kind: str
    contains: str = ''
    text: str = ''
    within_px: float = 0.0
    visual: str = ''

    def as_dict(self) -> dict:
        out = {'kind': self.kind, 'contains': self.contains, 'text': self.text}
        if self.kind == 'route':
            out['within_px'] = self.within_px
        if self.visual:
            out['visual'] = self.visual
        return out


@dataclass(frozen=True, slots=True)
class Block:
    id: str
    kind: str
    text: str
    cue: str = ''
    prompt: str = ''
    anchor: str = ''
    bearing: int | None = None
    approach_m: float = 3.0
    budget_s: float = 20.0
    on_fail: str = 'stop'
    evidence: Evidence | None = None

    @property
    def needs_policy(self) -> bool:
        return self.kind in NEEDS_POLICY

    @property
    def external(self) -> bool:
        return self.kind in EXTERNAL

    def as_dict(self) -> dict:
        out = {'id': self.id, 'kind': self.kind, 'text': self.text}
        for key in ('cue', 'prompt', 'anchor'):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.bearing is not None:
            out['bearing'] = self.bearing
        if self.kind in ('goto', 'climb', 'glide'):
            out['approach_m'] = self.approach_m
        out['budget_s'] = self.budget_s
        if self.on_fail != 'stop':
            out['on_fail'] = self.on_fail
        if self.evidence is not None:
            out['evidence'] = self.evidence.as_dict()
        return out


@dataclass(frozen=True, slots=True)
class Guide:
    route_id: str
    region: str
    blocks: tuple[Block, ...]
    source: dict

    def __len__(self) -> int:
        return len(self.blocks)

    def block(self, index: int) -> Block:
        if not 0 <= index < len(self.blocks):
            raise GuideError(f'block index {index} out of range')
        return self.blocks[index]


def _text(raw, label, *, required=True, limit=MAX_TEXT) -> str:
    value = raw.get(label, '')
    if value is None:
        value = ''
    if type(value) is not str:
        raise GuideError(f'{label} must be a string')
    value = value.strip()
    if required and not value:
        raise GuideError(f'{label} is required')
    if len(value) > limit:
        raise GuideError(f'{label} must be at most {limit} characters')
    return value


def _evidence(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise GuideError('evidence must be an object')
    extra = set(raw) - {'kind', 'contains', 'text', 'within_px', 'visual'}
    if extra:
        raise GuideError(f'evidence: unexpected field {sorted(extra)[0]}')
    kind = raw.get('kind')
    if kind not in EVIDENCE_KINDS:
        raise GuideError(f'evidence kind must be one of {EVIDENCE_KINDS}')
    within = raw.get('within_px', 0)
    if kind == 'route':
        if type(within) not in (int, float) or not 1 <= within <= 100:
            raise GuideError('evidence within_px must be a number from 1 to 100')
    elif 'within_px' in raw:
        raise GuideError(f'evidence within_px only applies to route, not {kind}')
    visual = raw.get('visual', '')
    if visual and (visual != 'p28_warming_lamp' or kind != 'route'):
        raise GuideError('unknown visual route proof')
    return Evidence(kind, _text(raw, 'contains', required=False, limit=80),
                    _text(raw, 'text', required=False), float(within), visual)


def parse_block(raw) -> Block:
    """Validate one block. Unknown fields are rejected, never ignored."""
    if not isinstance(raw, dict):
        raise GuideError('each block must be an object')
    ident = raw.get('id')
    if type(ident) is not str or not _ID.match(ident):
        raise GuideError(f'bad block id: {ident!r} (lowercase a-z, 0-9, dash)')
    kind = raw.get('kind')
    if kind not in KINDS:
        raise GuideError(f'{ident}: kind must be one of {KINDS}')
    allowed = {'id', 'kind', 'text', 'cue', 'prompt', 'anchor', 'bearing',
               'approach_m', 'budget_s', 'on_fail', 'evidence'}
    extra = set(raw) - allowed
    if extra:
        raise GuideError(f'{ident}: unexpected field {sorted(extra)[0]}')

    bearing = raw.get('bearing')
    if bearing is not None and (type(bearing) is not int or not 0 <= bearing <= 359):
        raise GuideError(f'{ident}: bearing must be an integer 0-359')
    approach = raw.get('approach_m', 3.0)
    if type(approach) not in (int, float) or not 0.5 <= approach <= 80:
        raise GuideError(f'{ident}: approach_m must be 0.5-80')
    budget = raw.get('budget_s', 20.0)
    if type(budget) not in (int, float) or not 3 <= budget <= 600:
        raise GuideError(f'{ident}: budget_s must be 3-600')
    on_fail = raw.get('on_fail', 'stop')
    if on_fail not in ON_FAIL:
        raise GuideError(f'{ident}: on_fail must be one of {ON_FAIL}')

    block = Block(ident, kind, _text(raw, 'text'), _text(raw, 'cue', required=False),
                  _text(raw, 'prompt', required=False, limit=80),
                  _text(raw, 'anchor', required=False, limit=64),
                  bearing, float(approach), float(budget), on_fail, _evidence(raw.get('evidence')))

    if kind == 'teleport' and not block.anchor:
        raise GuideError(f'{ident}: teleport needs an anchor name')
    if kind == 'look' and block.bearing is None:
        raise GuideError(f'{ident}: look needs a bearing')
    if kind == 'goto' and not (block.cue or block.bearing is not None):
        raise GuideError(f'{ident}: goto needs a visual cue or a bearing')
    if kind == 'interact' and not (block.prompt or block.evidence):
        raise GuideError(f'{ident}: interact needs a prompt or evidence')
    return block


def parse_guide(raw) -> Guide:
    if not isinstance(raw, dict):
        raise GuideError('guide must be an object')
    extra = set(raw) - {'schema_version', 'route_id', 'region', 'source', 'blocks'}
    if extra:
        raise GuideError(f'unexpected top-level field {sorted(extra)[0]}')
    if raw.get('schema_version') != 1:
        raise GuideError('missing "schema_version": 1')
    route_id = raw.get('route_id')
    if type(route_id) is not str or not _ID.match(route_id):
        raise GuideError('route_id must be lowercase a-z, 0-9 and dash')
    region = _text(raw, 'region', required=False, limit=120)
    source = raw.get('source') or {}
    if not isinstance(source, dict):
        raise GuideError('source must be an object')
    blocks = raw.get('blocks')
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= MAX_BLOCKS:
        raise GuideError(f'blocks must list 1-{MAX_BLOCKS} entries')
    parsed = tuple(parse_block(item) for item in blocks)
    seen = set()
    for block in parsed:
        if block.id in seen:
            raise GuideError(f'duplicate block id: {block.id}')
        seen.add(block.id)
    return Guide(route_id, region, parsed, dict(source))


def load_guide(path) -> Guide:
    return parse_guide(json.loads(Path(path).read_text(encoding='utf-8')))


def brief(guide: Guide, index: int, *, done: tuple[str, ...] = (),
          last: str = '', hint: str = '') -> str:
    """The text a decision model reads before resolving one block.

    It states the current block, its cue and its success criterion, plus what
    just happened. It deliberately does not leak the rest of the route: a model
    that can see ten steps ahead starts reasoning about step nine.

    ``hint`` is ''the measured position this round'': where the character is on
    the reference walk, how far the next landmark is, and how old the reading is.
    It is passed in rather than looked up so this module stays free of capture.
    """
    block = guide.block(index)
    lines = [f'ROUTE {guide.route_id} ({guide.region or "unknown region"})',
             f'STEP {index + 1}/{len(guide)} — {block.kind.upper()}',
             block.text]
    if block.cue:
        lines.append(f'LOOK FOR: {block.cue}')
    if block.prompt:
        lines.append(f'PROMPT ON SCREEN: {block.prompt}')
    if block.bearing is not None:
        lines.append(f'HEADING: {block.bearing} degrees (0 = north, 90 = east)')
    if block.kind in ('goto', 'climb', 'glide') and not (block.evidence and block.evidence.kind == 'route'):
        lines.append(f'GET WITHIN: {block.approach_m:g} m before acting')
    if hint:
        lines.append(f'POSITION: {hint}')
    if block.evidence is not None:
        marks = {'ocr': 'text on screen', 'scene': 'scene state', 'toast': 'reward popup',
                 'prompt': 'interaction prompt', 'manual': 'operator confirmation',
                 'route': 'mini-map position'}
        what = block.evidence.contains or block.evidence.text
        if block.evidence.kind == 'route':
            lines.append(f'DONE WHEN: {marks["route"]} is within '
                         f'{block.evidence.within_px:g} reference px of "{what}"')
            if block.evidence.visual:
                lines.append('AND the main view shows the specific lit warming lantern, not just warm light.')
        else:
            lines.append(f'DONE WHEN: {marks[block.evidence.kind]} shows "{what}"')
    if done:
        lines.append('ALREADY DONE: ' + ', '.join(done))
    if last:
        lines.append('LAST RESULT: ' + last)
    return '\n'.join(lines)


def plan(block: Block, *, pixels_per_degree: float | None = None) -> dict:
    """Turn one block into input, or explain why input alone cannot do it.

    ``pixels_per_degree`` comes from the calibrated camera, so ``look`` only
    compiles when a calibration exists. Guessing that number is how a route
    silently walks the wrong way.
    """
    if block.external:
        return {'steps': [], 'needs_policy': False, 'external': True,
                'hint': f'{block.kind} is a BetterGI operation, not a key policy'}
    if block.kind == 'interact':
        return {'steps': [{'op': 'tap', 'keys': ['F']}, {'op': 'wait', 'ms': 800}],
                'needs_policy': False, 'external': False, 'hint': ''}
    if block.kind == 'look' and pixels_per_degree is not None:
        if pixels_per_degree <= 0:
            raise GuideError('pixels_per_degree must be positive')
        dx = round(block.bearing * pixels_per_degree)
        return {'steps': [{'op': 'look', 'dx': dx, 'dy': 0}], 'needs_policy': False,
                'external': False, 'hint': ''}
    return {'steps': [], 'needs_policy': True, 'external': False,
            'hint': f'{block.kind} needs a decision model to resolve the frame'}


def summary(guide: Guide) -> dict:
    counts = {kind: 0 for kind in KINDS}
    for block in guide.blocks:
        counts[block.kind] += 1
    return {'route_id': guide.route_id, 'region': guide.region, 'blocks': len(guide),
            'kinds': {k: v for k, v in counts.items() if v},
            'policy_blocks': sum(b.needs_policy for b in guide.blocks),
            'external_blocks': sum(b.external for b in guide.blocks)}


def add_arguments(p) -> None:
    p.add_argument('--file', required=True, help='route document (JSON)')
    p.add_argument('--index', type=int, help='print the brief a model reads for this block')
    p.add_argument('--plan', action='store_true',
                   help='show how each block would be executed (open loop / policy / external)')
    p.add_argument('--run', action='store_true',
                   help='walk the route in preview: no keys are sent, the seam is printed')
    p.add_argument('--tools-out', metavar='PATH',
                   help='write the execution-layer function schema as JSON and exit')
    p.add_argument('--ppd', type=float, default=None,
                   help='camera calibration in pixels per degree (needed to compile "look")')


def command(a, parser) -> int:
    from .executor import Executor, save_tool_schemas
    if a.tools_out:
        path = save_tool_schemas(a.tools_out)
        print(json.dumps({'written': str(path)}, ensure_ascii=False))
        return 0
    try:
        guide = load_guide(a.file)
    except (OSError, json.JSONDecodeError, GuideError) as exc:
        parser.error(str(exc))
    if a.index is not None:
        print(brief(guide, a.index))
        return 0
    if a.plan:
        rows = []
        for index, block in enumerate(guide.blocks):
            compiled = plan(block, pixels_per_degree=a.ppd)
            rows.append({'index': index, 'id': block.id, 'kind': block.kind,
                         'needs_policy': compiled['needs_policy'],
                         'external': compiled['external'],
                         'steps': compiled['steps'], 'hint': compiled['hint']})
        print(json.dumps({'route': summary(guide), 'blocks': rows},
                         ensure_ascii=False, indent=2))
        return 0
    if a.run:
        box = {'result': None}

        def policy(frame, text):
            if box['result'] is None:
                box['result'] = {'frame': list(frame.size), 'brief': text}
            return None

        executor = Executor(policy=policy, capture=lambda: _dummy_frame(),
                            pixels_per_degree=a.ppd)
        result = executor.run_route(guide, preview=True)
        print(json.dumps({'route': summary(guide), 'preview': result,
                          'seam': box['result']}, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps({'route': summary(guide)}, ensure_ascii=False, indent=2))
    return 0


def _dummy_frame():
    """A 1x1 stand-in so preview can exercise the state machine without a window."""
    from PIL import Image
    return Image.new('RGB', (1280, 720))
