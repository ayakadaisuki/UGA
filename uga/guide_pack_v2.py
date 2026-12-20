"""Stdlib-only Guide Pack v2 shape and cross-reference validation.

validate_guide_pack raises GuidePackValidationError; it returns None on success.
base_dir is the pack's parent (cwd if omitted). check_files verifies local frame
paths and frame digests, not the optional availability of the original video.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

SCHEMA_PATH = Path(__file__).resolve().parents[1] / 'schemas' / 'guide_pack_v2.schema.json'


class GuidePackValidationError(ValueError):
    pass


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _same(a, b):
    # JSON booleans are not interchangeable with integers.
    return (isinstance(a, bool) == isinstance(b, bool)) and a == b


def _shape(value, spec, root, at):
    """Evaluate the small, fixed Draft 2020-12 subset used by our own schema."""
    def fail(message):
        raise GuidePackValidationError(f'{at}: {message}')

    def matches(branch):
        try:
            _shape(value, branch, root, at)
        except GuidePackValidationError:
            return False
        return True

    if '$ref' in spec:
        _shape(value, root['$defs'][spec['$ref'].removeprefix('#/$defs/')], root, at)
    numeric = type(value) is int or type(value) is float and math.isfinite(value)
    types = {'object': isinstance(value, dict), 'array': isinstance(value, list),
             'integer': numeric and (type(value) is int or value.is_integer()),
             'number': numeric, 'string': isinstance(value, str)}
    if 'type' in spec and not types[spec['type']]:
        fail(f'expected {spec["type"]}')
    if 'const' in spec and not _same(value, spec['const']):
        fail(f'expected {spec["const"]!r}')
    if 'enum' in spec and not any(_same(value, x) for x in spec['enum']):
        fail(f'expected one of {spec["enum"]}')
    if 'anyOf' in spec and not any(matches(branch) for branch in spec['anyOf']):
        # Most unions explicitly allow the sentinel. Report the concrete branch
        # error when an attempted structured value does not validate.
        concrete = [s for s in spec['anyOf'] if s != {'const': 'unknown'}]
        if len(concrete) == 1:
            _shape(value, concrete[0], root, at)
        fail('does not match any allowed shape')
    if 'not' in spec and matches(spec['not']):
        fail('value is not allowed')
    if 'if' in spec:
        _shape(value, spec.get('then' if matches(spec['if']) else 'else', {}), root, at)
    for branch in spec.get('allOf', []):
        _shape(value, branch, root, at)
    if isinstance(value, dict):
        props = spec.get('properties', {})
        for key in spec.get('required', []):
            if key not in value:
                fail(f'missing required field {key!r} (use explicit unknown where allowed)')
        for key, item in value.items():
            if key in props:
                _shape(item, props[key], root, f'{at}.{key}')
            elif spec.get('additionalProperties') is False:
                fail(f'unexpected field {key!r}')
    if isinstance(value, list):
        if len(value) < spec.get('minItems', 0) or len(value) > spec.get('maxItems', math.inf):
            fail('invalid number of items')
        if spec.get('uniqueItems') and any(item in value[:i] for i, item in enumerate(value)):
            fail('duplicate items')
        if 'items' in spec:
            for i, item in enumerate(value):
                _shape(item, spec['items'], root, f'{at}[{i}]')
    if isinstance(value, str):
        if len(value.strip()) < spec.get('minLength', 0):
            fail('blank text is not an explicit unknown')
        if 'pattern' in spec and not re.fullmatch(spec['pattern'], value):
            fail('text does not match required pattern')
    if numeric:
        if (value < spec.get('minimum', -math.inf) or value > spec.get('maximum', math.inf)
                or value <= spec.get('exclusiveMinimum', -math.inf)
                or value >= spec.get('exclusiveMaximum', math.inf)):
            fail('number outside allowed range')


def validate_guide_pack(pack, *, base_dir=None, check_files=True):
    """Validate all required shapes, timeline, IDs, evidence and review gates."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
    _shape(pack, schema, schema, '$')
    base = Path.cwd() if base_dir is None else Path(base_dir)
    video = pack['video']
    duration = video['time']['end_ms']
    checked = {}
    identities = {}

    def require(condition, at, reason):
        if not condition:
            raise GuidePackValidationError(f'{at}: {reason}')

    def interval(value, at, lower=0, upper=duration):
        require(lower <= value['start_ms'] <= value['end_ms'] <= upper,
                at, 'invalid or out-of-bounds time interval')
        return value['start_ms'], value['end_ms']

    def frame(ref, at, lower=0, upper=duration):
        if ref == 'unknown':
            return
        require(lower <= ref['time_ms'] <= upper, at, 'frame timestamp outside enclosing interval')
        try:
            path = (base / ref['path']).resolve()
            identity = (ref['time_ms'], ref['sha256'], ref['source'])
            require(identities.setdefault(path, identity) == identity, at, 'conflicting metadata for frame path')
            if check_files:
                require(path.is_file(), at, f'missing frame: {path}')
                if path not in checked:
                    checked[path] = sha256_file(path)
                require(checked[path] == ref['sha256'], at, f'frame digest mismatch: {path}')
        except (OSError, ValueError) as exc:
            if isinstance(exc, GuidePackValidationError):
                raise
            raise GuidePackValidationError(f'{at}: unreadable frame path: {exc}') from exc

    def frames(refs, at, lo, hi):
        require(all(a['time_ms'] <= b['time_ms'] for a, b in zip(refs, refs[1:])), at,
                'frame timestamps must be ordered')
        for ref in refs:
            frame(ref, at, lo, hi)

    require(video['time']['start_ms'] == 0 and duration > 0, '$.video.time', 'expected video-relative timeline')
    last = -1
    for cut in pack['cuts']:
        lo, hi = interval(cut['time'], '$.cuts')
        require(last <= lo, '$.cuts', 'cuts must be ordered')
        require(len(cut['frames']) >= 2, '$.cuts', 'event requires two bracketing frames')
        frames(cut['frames'], '$.cuts.frames', lo, hi)
        require(cut['frames'][0]['time_ms'] == lo and cut['frames'][-1]['time_ms'] == hi,
                '$.cuts', 'evidence must bracket the event interval')
        last = lo
    focus = pack['focus']
    if focus != 'unknown':
        lo, hi = interval(focus['time'], '$.focus')
        require(len(focus['frames']) >= 2, '$.focus', 'focus requires multiple frames')
        frames(focus['frames'], '$.focus.frames', lo, hi)

    chapters = {}
    edge = 0
    for chapter in pack['chapters']:
        at = f'chapter {chapter["id"]}'
        lo, hi = interval(chapter['time'], at)
        require(lo == edge and hi > lo, at, 'chapters must partition the video timeline')
        require(chapter['id'] not in chapters, at, 'duplicate chapter ID')
        chapters[chapter['id']] = chapter
        bar = chapter['author_bar']
        frame(bar['frame'], f'{at}.author_bar.frame', lo, hi)
        require((bar['raw_text'] != 'unknown') == (bar['source'] != 'unknown'), at,
                'chapter OCR text and provenance must agree')
        require(bar['source'] == 'unknown' or bar['frame'] != 'unknown', at, 'chapter OCR needs a frame')
        require(bar['state'] == 'unknown' or bar['source'] != 'unknown', at, 'unattributed chapter state')
        edge = hi
    require(edge == duration, '$.chapters', 'chapters do not cover video end')
    for i, chapter in enumerate(pack['chapters']):
        for key, neighbor in [('previous', i - 1), ('next', i + 1)]:
            expected = [pack['chapters'][neighbor]['id']] if 0 <= neighbor < len(chapters) else []
            require(chapter[key] in (expected, 'unknown'), f'chapter {chapter["id"]}.{key}',
                    'must reference adjacent chapter or explicit unknown')

    seen = set()
    last = -1
    for node in pack['nodes']:
        at = f'node {node["id"]}'
        require(node['id'] not in seen, at, 'duplicate node ID')
        seen.add(node['id'])
        chapter = chapters.get(node['chapter_id'])
        require(chapter is not None, at, 'unknown chapter_id')
        bounds = chapter['time']
        lo, hi = interval(node['time'], at, bounds['start_ms'], bounds['end_ms'])
        require(lo >= last, at, 'nodes must be ordered')
        last = lo
        frames(node['evidence_frames'], f'{at}.evidence_frames', lo, hi)
        auto = node['auto_extracted']
        frame(auto['regions_at'], f'{at}.regions_at', lo, hi)
        kinds = set()
        for region in auto['regions']:
            require(region['type'] not in kinds, at, 'duplicate region type')
            kinds.add(region['type'])
            box = region['box_px']
            require((box == 'unknown') == (region['status'] == 'unknown'), at, 'region status/box disagree')
            if box != 'unknown':
                x0, y0, x1, y1 = box
                require(0 <= x0 < x1 <= video['width'] and 0 <= y0 < y1 <= video['height'], at,
                        'ROI outside original frame')
        for key in ('subtitle', 'interact_ocr', 'instruction', 'speech'):
            value = auto[key]
            if value == 'unknown':
                continue
            for annotation in value if key == 'speech' else [value]:
                a, b = interval(annotation['time'], f'{at}.{key}', lo, hi)
                frame(annotation['frame'], f'{at}.{key}', a, b)
                require((annotation['text'] == 'unknown') == (annotation['source'] == 'unknown'), at,
                        'annotation text and provenance must agree')
                if annotation['source'].endswith('_ocr_unverified'):
                    require(annotation['frame'] != 'unknown', at, 'OCR requires a frame')
        nav = auto['navigation']
        frames([h['frame'] for h in nav['heading_samples']], f'{at}.headings', lo, hi)
        if nav['startup_avatar_heading'] != 'unknown':
            require(len(nav['heading_samples']) >= 3, at, 'startup heading requires at least three samples')
            frame(nav['startup_avatar_heading']['frame'], at, lo, hi)
        if nav['trajectory'] != 'unknown':
            frames([p['frame'] for p in nav['trajectory']['points']], f'{at}.trajectory', lo, hi)
        acceptance = node['acceptance']
        refs = acceptance['references']
        present = [refs[role] for role in ('before', 'target', 'after') if refs[role] != 'unknown']
        frames(present, f'{at}.references', lo, hi)
        require(all(a['time_ms'] < b['time_ms'] for a, b in zip(present, present[1:])), at,
                'reference roles must use distinct increasing timestamps')
        if refs['continuity'] == 'no_cut_detected':
            require(len(present) == 3, at, 'continuity needs three reference roles')
            require(not any(c['type'] != 'speed_candidate'
                            and c['time']['end_ms'] > present[0]['time_ms']
                            and c['time']['start_ms'] < present[-1]['time_ms'] for c in pack['cuts']),
                    at, 'reference sequence contradicts a cut or sampling gap')
        execution = node['execution']
        review = node['human_review']
        if review['status'] != 'unknown':
            require(review['reviewer'] != 'unknown' and review['reviewed_at'] != 'unknown', at,
                    'review decision needs a reviewer and timestamp')
        if node['support'] == 'supported':
            require(all(value != 'unknown' for value in execution.values())
                    and bool(execution['preconditions']), at, 'supported execution contract is incomplete')
            require(execution['max_step_ms'] <= execution['timeout_ms'], at, 'step exceeds timeout')
            require(all(acceptance[key] != 'unknown' for key in ('pass_rule', 'fail_rule', 'roi',
                    'min_consecutive_frames', 'min_duration_ms')), at, 'supported acceptance contract is incomplete')
        if acceptance['status'] == 'pass':
            require(node['support'] == 'supported' and refs['continuity'] == 'no_cut_detected', at,
                    'unreviewed or discontinuous evidence cannot pass')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    validate = sub.add_parser('validate')
    validate.add_argument('path', type=Path)
    validate.add_argument('--check-files', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        pack = json.loads(args.path.read_text(encoding='utf-8'))
        validate_guide_pack(pack, base_dir=args.path.parent, check_files=args.check_files)
    except (OSError, ValueError) as exc:
        print(f'INVALID: {exc}', file=sys.stderr)
        return 1
    print(f'OK: {pack["video"]["id"]} (schema_version=2, {len(pack["chapters"])} chapters, '
          f'{len(pack["nodes"])} nodes, check_files={args.check_files})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
