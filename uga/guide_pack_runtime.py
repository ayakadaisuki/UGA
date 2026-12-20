"""Runtime loader and fail-closed, three-state verification contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any

from .guide_pack_v2 import validate_guide_pack


class VerificationState(str, Enum):
    PASS = 'pass'
    FAIL = 'fail'
    UNKNOWN = 'unknown'


@dataclass(frozen=True)
class VerificationResult:
    state: VerificationState
    reasons: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)
    consecutive_frames: int = 0
    scene_matched: bool | None = None
    mode_valid: bool | None = None
    optical_verified: bool | None = None

    @property
    def is_passed(self) -> bool:
        return self.state == VerificationState.PASS


@dataclass(frozen=True)
class RuntimeGuide:
    pack_id: str
    version: int
    analysis_dir: Path
    stages: tuple[dict[str, Any], ...]
    regions: dict[str, tuple[dict[str, Any], ...]]
    verification_contracts: dict[str, dict[str, Any]]
    source_path: Path
    policy: str = 'reviewed_only'


def load_runtime_guide(path, *, validate_v2=True, check_files=False, allow_needs_review=False):
    """Load v2 packs or v1 routes. Unreviewed v2 steps are never executable by default."""
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding='utf-8'))
    if payload.get('schema_version') == 2:
        if validate_v2:
            validate_guide_pack(payload, base_dir=source.parent, check_files=check_files)
        policy = 'reviewed_and_needs_review' if allow_needs_review else 'reviewed_only'
        stages, regions, contracts = [], {}, {}
        for node in payload.get('nodes', []):
            executable = node.get('support') == 'supported' and node.get('human_review', {}).get('status') == 'confirmed'
            if allow_needs_review and node.get('support') == 'needs_review':
                executable = node.get('human_review', {}).get('status') == 'confirmed'
            execution = node.get('execution')
            execution = execution if isinstance(execution, dict) else {}
            stages.append({'id': node['id'], 'type': execution.get('primitive', 'unsupported'),
                           'steps': [node['id']], 'instruction': node['auto_extracted'].get('instruction'),
                           'executable': executable, 'support': node['support'], 'chapter_id': node['chapter_id'],
                           'time': node['time'], 'evidence_frames': node['evidence_frames']})
            regions[node['id']] = tuple(node['auto_extracted']['regions'])
            contracts[node['id']] = node['acceptance']
        raw_analysis = payload['video'].get('analysis_dir')
        analysis_dir = Path(raw_analysis) if raw_analysis and raw_analysis != 'unknown' else source.parent
        if not analysis_dir.is_absolute():
            analysis_dir = source.parent / analysis_dir
        return RuntimeGuide(str(payload['video']['id']), 2, analysis_dir.resolve(), tuple(stages), regions,
                            contracts, source, policy)
    # Legacy route v1 shape. Preserve data, but mark executable only under legacy contract.
    if payload.get('version') != 1 or not isinstance(payload.get('stages'), list):
        raise ValueError(f'unsupported guide format: {source}')
    raw_dir = payload.get('analysis_dir')
    project_root = Path(__file__).resolve().parents[1]
    analysis_dir = (Path(raw_dir) if raw_dir and Path(raw_dir).is_absolute() else
                    project_root / raw_dir if raw_dir else source.parent)
    stages = tuple({**stage, 'type': stage.get('type', 'navigate'), 'executable': True,
                    'support': 'legacy_v1'} for stage in payload['stages'])
    return RuntimeGuide(str(payload.get('route_id') or source.stem), 1, analysis_dir.resolve(),
                        stages, {}, {}, source, 'legacy_v1')
