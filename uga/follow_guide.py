"""Guide-following data adapter: uga.guide schema plus safety metadata.

This module reads documents only; it does not capture frames or send inputs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .guide import Guide, GuideError, brief as guide_brief, load_guide


class FollowGuideError(ValueError):
    """Invalid companion metadata or mismatched guide."""


@dataclass(frozen=True, slots=True)
class FollowBlock:
    """A schema-native block enriched with non-executable safety/evidence data."""
    block: Any
    metadata: dict[str, Any]
    references: tuple[dict[str, Any], ...]

    @property
    def id(self) -> str:
        return self.block.id

    @property
    def available_actions(self) -> tuple[str, ...]:
        return tuple(self.metadata.get('available_actions', ()))

    @property
    def runnable(self) -> bool:
        return self.metadata.get('status') != 'blocked'


@dataclass(frozen=True, slots=True)
class FollowGuide:
    guide: Guide
    metadata: dict[str, Any]

    def block(self, block_id: str) -> FollowBlock:
        try:
            block = next(b for b in self.guide.blocks if b.id == block_id)
        except StopIteration as exc:
            raise GuideError(f'unknown block id: {block_id}') from exc
        meta = self.metadata['blocks'].get(block_id, {})
        refs = tuple(self.metadata.get('references', {}).get(block_id, ()))
        return FollowBlock(block, meta, refs)

    def brief(self, block_id: str) -> str:
        block = self.block(block_id)
        index = next(i for i, item in enumerate(self.guide.blocks) if item.id == block_id)
        lines = [guide_brief(self.guide, index)]
        if block.metadata.get('status') == 'blocked':
            lines.append('SAFETY STOP: this block is blocked until its missing reference is supplied.')
        if block.metadata.get('acceptance'):
            lines.append('CHECK: ' + json.dumps(block.metadata['acceptance'], ensure_ascii=False))
        if block.available_actions:
            lines.append('AVAILABLE ACTION CLASSES: ' + ', '.join(block.available_actions))
        return '\n'.join(lines)

    def runnable(self, block_id: str) -> bool:
        return self.block(block_id).runnable


def load_follow_guide(path: str | Path, *, metadata_path: str | Path | None = None) -> FollowGuide:
    """Load a normal schema-v1 guide and its optional `.follow.json` sidecar.

    The route parser remains authoritative for the `uga.guide` schema. Sidecar
    metadata is intentionally data-only: actions are labels, never bindings.
    """
    path = Path(path)
    guide = load_guide(path)
    sidecar = Path(metadata_path) if metadata_path else path.with_name(path.stem + '.follow.json')
    if not sidecar.exists():
        return FollowGuide(guide, {'version': 1, 'blocks': {}, 'references': {}})
    try:
        metadata = json.loads(sidecar.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise FollowGuideError(f'invalid sidecar {sidecar}: {exc}') from exc
    if not isinstance(metadata, dict) or metadata.get('version') != 1:
        raise FollowGuideError('sidecar requires version: 1')
    ids = {block.id for block in guide.blocks}
    blocks = metadata.get('blocks', {})
    references = metadata.get('references', {})
    if not isinstance(blocks, dict) or not isinstance(references, dict):
        raise FollowGuideError('sidecar blocks/references must be objects')
    unknown = (set(blocks) | set(references)) - ids
    if unknown:
        raise FollowGuideError(f'sidecar references unknown block id: {sorted(unknown)[0]}')
    allowed_status = {'reference', 'historical-local-only', 'verified-historical', 'blocked', 'unverified', 'handoff'}
    allowed_accept = {'prompt+object', 'device', 'visual', 'quest-completion', 'manual'}
    for block_id, item in blocks.items():
        if not isinstance(item, dict):
            raise FollowGuideError(f'{block_id}: block metadata must be an object')
        if item.get('status', 'reference') not in allowed_status:
            raise FollowGuideError(f'{block_id}: invalid status')
        acceptance = item.get('acceptance', [])
        if not isinstance(acceptance, list) or any(
                not isinstance(a, dict) or a.get('type') not in allowed_accept for a in acceptance):
            raise FollowGuideError(f'{block_id}: invalid acceptance types')
        actions = item.get('available_actions', [])
        if not isinstance(actions, list) or any(not isinstance(a, str) for a in actions):
            raise FollowGuideError(f'{block_id}: available_actions must be string list')
    for block_id, refs in references.items():
        if not isinstance(refs, list) or any(not isinstance(r, dict) or 'image' not in r for r in refs):
            raise FollowGuideError(f'{block_id}: references must be image objects')
        for ref in refs:
            if 'path_hint' in ref:
                hint = ref['path_hint']
                if (ref.get('role') not in {'navigation-reference', 'arrival'} or
                        not isinstance(hint, str) or not hint.strip() or len(hint) > 120):
                    raise FollowGuideError(f'{block_id}: invalid path_hint')
            if 'path_bearing' in ref and ('path_hint' not in ref or type(ref['path_bearing']) is not int or
                                           not 0 <= ref['path_bearing'] < 360):
                raise FollowGuideError(f'{block_id}: invalid path_bearing')
            roi = ref.get('roi_norm')
            if roi is not None and (not isinstance(roi, list) or len(roi) != 4 or
                                    any(type(v) not in (int, float) or not 0 <= v <= 1 for v in roi) or
                                    roi[0] >= roi[2] or roi[1] >= roi[3]):
                raise FollowGuideError(f'{block_id}: roi_norm must be [x1,y1,x2,y2] in 0..1')
            if ref.get('coordinate_scope', 'reference-image-only') != 'reference-image-only':
                raise FollowGuideError(f'{block_id}: image ROI cannot be live game coordinates')
    return FollowGuide(guide, metadata)
