"""Fixed-author guide provenance: build a manifest, and refuse to promote it.

The P28 walkthrough already exists as `data/guides/snezhnaya-shrine-04.json`; what
was missing is a record of *where each line of it came from* and *whose* route it
is. This module does not transcribe a guide from scratch and does not read the
game. It does two offline things:

``build``
    Walk an existing guide block by block, attach the local source that supports
    it, and record the quoted line numbers by finding the quote in the source file
    rather than trusting a hand-typed range.

``promote``
    Return ``authoritative`` only when every rule in
    `data/guide-workflow/pipeline.json` holds: a fixed author UID, a fixed
    pipeline version, at least one trusted source, an exact quote inside the cited
    lines, and narration kept apart from observation. Anything short of that stays
    ``draft`` with the concrete problems listed.

A missing author UID is the normal case for this repo (the BVID is recorded, the
uploader is not), so the shipped example deliberately promotes to nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / 'data' / 'guide-workflow'
PIPELINE_PATH = WORKFLOW / 'pipeline.json'
VERSION = 'guide-workflow/1'

# Narration is what the author says while playing; observation is what the frames
# show. They are not interchangeable: a bearing heard in the video cannot be used
# as proof that the terrain in *our* frame matches.
NARRATION = 'on_site_narration'
OBSERVATION = 'video_observation'
TRACK = 'route_track'


class GuideSourceError(ValueError):
    """The manifest, the guide or the workflow policy cannot be used as given."""


# --------------------------------------------------------------------------- policy


def load_policy(path: str | Path | None = None) -> dict:
    target = Path(path) if path is not None else PIPELINE_PATH
    try:
        policy = json.loads(target.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise GuideSourceError(f'no workflow policy at {target}') from exc
    except json.JSONDecodeError as exc:
        raise GuideSourceError(f'{target} is not valid JSON: {exc}') from exc
    for key in ('pipeline_version', 'evidence_kinds', 'rules'):
        if key not in policy:
            raise GuideSourceError(f'{target} is missing "{key}"')
    if policy['pipeline_version'] != VERSION:
        raise GuideSourceError(
            f"{target} declares {policy['pipeline_version']}, this code speaks {VERSION}")
    return policy


# -------------------------------------------------------------------------- building


def _locate(path: Path, quote: str, window: Sequence[int] | None = None) -> list[int]:
    """1-based line numbers where ``quote`` appears; empty when the file lacks it.

    ``window`` narrows an ambiguous phrase: "南方向地图下方" is said about several
    shrines in the same transcript, and only the one inside the window is ours.
    """
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except FileNotFoundError as exc:
        raise GuideSourceError(f'missing evidence file: {path}') from exc
    low, high = (1, len(lines)) if not window else (int(window[0]), int(window[1]))
    return [number for number, line in enumerate(lines, start=1)
            if low <= number <= high and quote in line]


def _source_by_id(sources: Sequence[dict], wanted: str) -> dict:
    for source in sources:
        if source.get('id') == wanted:
            return source
    raise GuideSourceError(f'claim cites unknown source "{wanted}"')


def build_manifest(guide: dict, sources: Sequence[dict], claims: Sequence[dict],
                   author: dict, *, policy: dict, root: Path = ROOT) -> dict:
    """Attach local evidence to each guide block; quotes are located, not trusted."""
    by_block = {block.get('id'): block for block in guide.get('blocks', [])}
    if not by_block:
        raise GuideSourceError('the guide has no blocks to trace')

    recorded = []
    for claim in claims:
        block_id = claim.get('block')
        if block_id not in by_block:
            raise GuideSourceError(f'claim names block "{block_id}" that the guide lacks')
        source = _source_by_id(sources, claim['source'])
        quote = claim.get('quote', '')
        entry = {'block': block_id, 'text': by_block[block_id].get('text', ''),
                 'source': source['id'], 'source_kind': claim['source_kind'],
                 'kind': by_block[block_id].get('kind'),
                 # What this evidence is allowed to establish. A frame can prove the
                 # shrine is *there*; it cannot prove the player opened it.
                 'proves': claim.get('proves', 'presence'), 'evidence': {}}
        if quote:
            file = root / source['file']
            found = _locate(file, quote, claim.get('search_within'))
            if not found:
                raise GuideSourceError(
                    f'block "{block_id}" quotes text that is not in {source["file"]}: {quote!r}')
            entry['evidence'] = {'file': source['file'], 'quote': quote,
                                 'lines': found}
        elif claim.get('frame'):
            entry['evidence'] = {'source': source['id'], 'frame': claim['frame']}
        if claim.get('note'):
            entry['evidence']['note'] = claim['note']
        recorded.append(entry)

    traced = {entry['block'] for entry in recorded}
    return {
        'pipeline': policy['pipeline_version'],
        'guide': guide.get('route_id'),
        'built_from': {'guide': f'data/guides/{guide.get("route_id")}.json',
                       'note': 'built and checked from existing P28 material, not '
                               'transcribed from scratch'},
        'author': dict(author),
        'sources': [dict(source) for source in sources],
        'claims': recorded,
        'untraced_blocks': [block_id for block_id in by_block if block_id not in traced],
        'status': 'draft',
    }


# ------------------------------------------------------------------------ validating


def _inside_root(path: str | Path) -> bool:
    """A citation must point inside the repository; nothing may reach outside it."""
    try:
        resolved = Path(path).resolve()
        resolved.relative_to(ROOT.resolve())
        return True
    except (OSError, ValueError):
        return False


def validate(manifest: dict, policy: dict) -> list[str]:
    """Every reason this manifest may not be called authoritative; empty is good."""
    problems: list[str] = []
    rules = policy.get('rules', {})

    if manifest.get('pipeline') != policy['pipeline_version']:
        problems.append(f"pipeline {manifest.get('pipeline')!r} is not the fixed "
                        f"{policy['pipeline_version']!r}")

    sources = {source.get('id'): source for source in manifest.get('sources', [])}
    claims = manifest.get('claims', [])
    if not sources:
        problems.append('no sources are listed, so nothing can be traced')
    if not claims:
        problems.append('no claims are listed, so the manifest traces nothing')

    author = manifest.get('author') or {}
    uid = author.get('uid')
    registered = policy.get('author_registry', {}).get('by_bvid', {}).get(
        author.get('bvid')) or {}
    if rules.get('require_author_uid', True) and not uid:
        problems.append('author uid is not recorded, so the route has no owner to '
                        'attribute it to')
    elif uid and rules.get('require_registry_confirmation', True):
        # A UID typed into the manifest is a claim about identity. Without a local
        # registry row saying "this BVID belongs to this UID" it cannot be checked,
        # and an unknown BVID must not be able to bless any number.
        if not registered:
            problems.append(f"author uid {uid!r} is self-reported: no registry entry "
                            f"confirms BVID {author.get('bvid')!r}")
        elif registered.get('uid') != uid:
            problems.append(f"author uid {uid!r} disagrees with the registry for "
                            f"bvid {author.get('bvid')!r} ({registered.get('uid')!r})")
    if uid and (type(uid) is not int or uid <= 0 or type(policy.get('fixed_author_uid')) is not int or uid != policy['fixed_author_uid']):
        problems.append('author uid is not the fixed author selected for this pipeline')

    for source in sources.values():
        if not source.get('file') and not source.get('frames'):
            problems.append(f"source {source.get('id')!r} has no local file to cite")
        for path in [source.get('file')] + list(source.get('frames', []) or []):
            if path and not _inside_root(path):
                problems.append(f"source {source.get('id')!r} points outside the "
                                f'repository: {path}')
        if rules.get('require_trusted_source', True) and not source.get('trusted'):
            problems.append(f"source {source.get('id')!r} is marked untrusted "
                            f"({source.get('untrusted_reason', 'no reason given')})")

    kinds = set(policy.get('evidence_kinds', []))
    for claim in manifest.get('claims', []):
        label = claim.get('block')
        cited_source = sources.get(claim.get('source'))
        if cited_source is None:
            problems.append(f'claim {label!r} cites a source that is not listed')
        elif claim.get('source_kind') != cited_source.get('kind'):
            # The claim and the source it cites must agree on what kind of material
            # this is; otherwise a voice-over line can be laundered as a frame.
            problems.append(f"claim {label!r} calls its source "
                            f"{claim.get('source_kind')!r} but source "
                            f"{claim.get('source')!r} is {cited_source.get('kind')!r}")
        if claim.get('source_kind') not in kinds:
            problems.append(f'claim {label!r} has unknown source kind '
                            f'{claim.get("source_kind")!r}')
        evidence = claim.get('evidence') or {}
        if not evidence:
            problems.append(f'claim {label!r} carries no evidence')
            continue
        if evidence.get('file') and not _inside_root(evidence['file']):
            problems.append(f"claim {label!r} cites a path outside the repository: "
                            f"{evidence['file']}")
            continue
        if len(evidence.get('lines') or []) > 1:
            problems.append(f"claim {label!r} matches {len(evidence['lines'])} lines; "
                            'the phrase is ambiguous, give it a search window')
        if claim.get('source_kind') == NARRATION and not evidence.get('quote'):
            problems.append(f'claim {label!r} is narration but quotes nothing')
        if claim.get('source_kind') == OBSERVATION and not evidence.get('frame'):
            problems.append(f'claim {label!r} is observation but names no frame; a '
                            'quoted transcript is not a picture')
        if rules.get('require_quote_in_cited_lines', True) and evidence.get('quote'):
            file = ROOT / evidence['file']
            try:
                lines = file.read_text(encoding='utf-8').splitlines()
            except FileNotFoundError:
                problems.append(f"claim {label!r} cites missing file {evidence['file']}")
                continue
            cited = evidence.get('lines') or []
            if not cited or any(number < 1 or number > len(lines) for number in cited):
                problems.append(f'claim {label!r} cites line numbers outside '
                                f'{evidence["file"]}')
                continue
            if not any(evidence['quote'] in lines[number - 1] for number in cited):
                problems.append(f'claim {label!r} quotes text that the cited lines do '
                                f'not contain')

    # The distinction that keeps this honest: a bearing heard in the voice-over does
    # not become a terrain observation just because a frame exists in the same run,
    # and a frame of a shrine does not prove that the shrine was opened.
    if rules.get('separate_narration_from_observation', True):
        for claim in manifest.get('claims', []):
            if claim.get('source_kind') == OBSERVATION and claim.get('proves') == 'action':
                problems.append(f"claim {claim.get('block')!r} uses a frame to prove a game "
                                'action; observation can only show presence')

    if manifest.get('untraced_blocks'):
        problems.append('blocks without any source: '
                        + ', '.join(manifest['untraced_blocks']))
    return problems


def promote(manifest: dict, policy: dict | None = None) -> dict:
    """Promotion decision: ``authoritative`` only with zero problems."""
    policy = policy or load_policy()
    problems = validate(manifest, policy)
    return {'status': 'authoritative' if not problems else 'draft',
            'promotable': not problems,
            'problems': problems,
            'claims': len(manifest.get('claims', [])),
            'sources': len(manifest.get('sources', [])),
            'pipeline': manifest.get('pipeline')}


# ----------------------------------------------------------------------------- cli


def write_manifest(manifest: dict, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                      encoding='utf-8')
    return target


def build_from_files(guide_path: str | Path, claims_path: str | Path,
                     sources_path: str | Path, *, author: dict,
                     policy: dict | None = None) -> dict:
    policy = policy or load_policy()
    guide = json.loads(Path(guide_path).read_text(encoding='utf-8'))
    sources = json.loads(Path(sources_path).read_text(encoding='utf-8'))['sources']
    claims = json.loads(Path(claims_path).read_text(encoding='utf-8'))['claims']
    return build_manifest(guide, sources, claims, author, policy=policy)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m uga.guide_source build`` or ``check <manifest.json>``."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    policy = load_policy()
    if not args or args[0] not in ('build', 'check'):
        print('usage: python -m uga.guide_source build|check [manifest]', file=sys.stderr)
        return 2
    if args[0] == 'build':
        sources = WORKFLOW / 'snezhnaya-shrine-04.sources.json'
        author = json.loads(sources.read_text(encoding='utf-8'))['author']
        manifest = build_from_files(
            ROOT / 'data' / 'guides' / 'snezhnaya-shrine-04.json',
            WORKFLOW / 'snezhnaya-shrine-04.claims.json', sources, author=author,
            policy=policy)
        target = write_manifest(manifest, WORKFLOW / 'snezhnaya-shrine-04.manifest.json')
        decision = promote(manifest, policy)
        print(f'built {target} :: {decision["status"]} '
              f'({len(decision["problems"])} problem(s))')
        for problem in decision['problems']:
            print(f'  - {problem}')
        return 0 if not decision['problems'] else 1
    target = Path(args[1]) if len(args) > 1 else \
        WORKFLOW / 'snezhnaya-shrine-04.manifest.json'
    manifest = json.loads(target.read_text(encoding='utf-8'))
    decision = promote(manifest, policy)
    print(f'{target.name}: {decision["status"]}')
    for problem in decision['problems']:
        print(f'  - {problem}')
    return 0 if not decision['problems'] else 1


if __name__ == '__main__':  # pragma: no cover - manual entry point
    raise SystemExit(main())