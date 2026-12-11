"""Local provider settings. API keys are encrypted for this Windows user by DPAPI.

No plaintext credential fallback, no automatic environment/config dumping.
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / '.private' / 'director-local.json'
REMOTE_CONFIG = Path(__file__).resolve().parents[1] / '.private' / 'director.json'


@dataclass(frozen=True)
class StoredSettings:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_s: float = 60.0
    max_tokens: int = 1600
    enable_thinking: bool | None = None  # Native Basalt option; omitted for legacy providers.

    def public(self):
        return {'base_url': self.base_url, 'model': self.model,
                'timeout_s': self.timeout_s, 'max_tokens': self.max_tokens,
                'credential_storage': ('Windows DPAPI CurrentUser' if self.api_key else 'none')}


def _crypt():
    if os.name != 'nt':
        raise RuntimeError('Windows DPAPI required; plaintext credentials are not supported')
    try:
        import win32crypt
    except ImportError:
        raise RuntimeError('pywin32 is required for DPAPI credential storage') from None
    return win32crypt


def save_settings(path: Path, *, base_url: str, model: str, api_key: str | None,
                  timeout_s: float = 60, max_tokens: int = 1600,
                  overwrite: bool = False) -> dict:
    if api_key is None:
        encrypted_b64 = ''  # Explicit no-auth profile; no plaintext credential is stored.
        credential_storage = 'none'
    else:
        if not api_key or not isinstance(api_key, str):
            raise ValueError('API credential must be nonempty, or None for a no-auth local endpoint')
        encrypted = _crypt().CryptProtectData(api_key.encode('utf-8'), 'UGA director API',
                                              None, None, None, 0)
        encrypted_b64 = base64.b64encode(encrypted).decode('ascii')
        credential_storage = 'Windows DPAPI CurrentUser'
    obj = {'version': 1, 'base_url': base_url.rstrip('/'), 'model': model,
           'api_key_dpapi': encrypted_b64,
           'timeout_s': timeout_s, 'max_tokens': max_tokens}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w' if overwrite else 'x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
    return {'configured': True, 'model': model, 'credential_storage': credential_storage}


def load_settings(path: Path = DEFAULT_CONFIG) -> StoredSettings:
    try:
        obj = json.loads(Path(path).read_text(encoding='utf-8'))
        if obj.get('version') != 1:
            raise ValueError('unsupported configuration version')
        encoded = obj.get('api_key_dpapi')
        if not isinstance(encoded, str):
            raise ValueError('credential field must be present')
        if encoded:
            key = _crypt().CryptUnprotectData(base64.b64decode(encoded),
                                               None, None, None, 0)[1].decode('utf-8')
        else:
            key = ''
        thinking = obj.get('enable_thinking')
        if thinking is not None and type(thinking) is not bool:
            raise ValueError('enable_thinking must be a boolean when present')
        return StoredSettings(base_url=obj['base_url'], model=obj['model'], api_key=key,
                              timeout_s=float(obj.get('timeout_s', 60)),
                              max_tokens=int(obj.get('max_tokens', 1600)), enable_thinking=thinking)
    except (KeyError, ValueError, TypeError, OSError):
        raise RuntimeError('Cannot load director settings; configure this Windows user first') from None


def set_model(path: Path, model: str) -> dict:
    """Change only public model metadata; the caller never needs to print the key."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError('model must be a nonempty provider ID')
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if (obj.get('version') != 1 or 'api_key_dpapi' not in obj or
            not isinstance(obj['api_key_dpapi'], str)):
        raise ValueError('invalid configuration')
    obj['model'] = model
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'configured': True, 'model': model}
