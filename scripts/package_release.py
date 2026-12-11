"""Package a whitelisted, self-contained local harness and its selected evidence.

External model weights, BetterGI/llama binaries, virtual environments and secrets
are never scanned for inclusion. Source screenshots are left untouched; selected
in-archive game screenshots are privacy-masked and recorded as transformed copies.
"""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import zipfile
from urllib.parse import unquote

from PIL import Image
from uga.quest_vision import privacy_frame

ROOT = Path(__file__).resolve().parents[1]
NAME = 'UGA-Harness-20261130'
TREES = (
    'uga', 'data', 'scripts', 'tests', 'docs', 'third_party',
    'tools/bgi-travel', 'tools/bgi-harness', 'tools/bgi-frame-stream',
    'dist/UGA-Harness',
    'artifacts/desktop-validation', 'artifacts/portable-validation',
    'artifacts/portable-gui-validation', 'artifacts/final-portable-validation',
    'artifacts/final-portable-gui', 'artifacts/desktop-safety', 'artifacts/gs-20261129',
    'artifacts/portable-genshin-preview', 'artifacts/kaeya-live-20261130',
    'artifacts/kaeya-smoke', 'artifacts/kaeya-round4', 'artifacts/kaeya-round5',
    'artifacts/kaeya-round6',
)
FILES = (
    'README.md', 'UGA-Harness.cmd', 'requirements-windows.txt',
    'requirements-build.txt', '发行说明-20261130.md',
    'artifacts/regression-final-20261130.log', 'artifacts/regression-adapter-review.log',
    'artifacts/build-portable.log', 'artifacts/final-portable-panel.jpg',
    'artifacts/portable-panel-success.jpg', 'artifacts/kaeya-yi38uwam/after.png',
    'artifacts/kaeya-round5/climb-detector-validation.json',
    'artifacts/kaeya-review-20261130.html', 'artifacts/prep-20261129/preflight-manifest.json',
    'tools/quest-ocr.ps1', 'references/GameScaling/LICENSE',
)


def digest(data):
    return sha256(data).hexdigest()


def sanitize_json(data):
    """Remove workspace paths and live process/window identifiers in package copies."""
    def clean(value, key=''):
        if isinstance(value, dict):
            return {name: ('<redacted>' if name.lower() in {'pid', 'process_id', 'hwnd', 'window_id', 'token'}
                           else clean(item, name)) for name, item in value.items()}
        if isinstance(value, list):
            return [clean(item, key) for item in value]
        if isinstance(value, str):
            text = re.sub(re.escape(str(ROOT)), '$WORKSPACE', value, flags=re.IGNORECASE)
            text = re.sub(re.escape(str(ROOT).replace('\\', '/')), '$WORKSPACE', text, flags=re.IGNORECASE)
            text = re.sub(r'(?i)[A-Z]:\\BetterGI(?=\\|$)', '$BETTERGI', text)
            if key.lower() == 'target' and re.fullmatch(r'\d+:0x[0-9a-f]+', text, flags=re.IGNORECASE):
                return '<redacted PID:HWND>'
            return text
        return value

    return json.dumps(clean(json.loads(data.decode('utf-8'))), ensure_ascii=False, indent=2).encode('utf-8')


def mask_game_image(data, suffix):
    with Image.open(BytesIO(data)) as image:
        if getattr(image, 'is_animated', False):
            raise RuntimeError('Animated game evidence is not accepted without frame-by-frame masking')
        fmt = image.format
        if fmt not in {'PNG', 'JPEG', 'WEBP'}:
            raise RuntimeError(f'Unsupported game evidence image format: {fmt}')
        buffer = BytesIO()
        options = {'quality': 90} if fmt in {'JPEG', 'WEBP'} else {}
        privacy_frame(image).save(buffer, format=fmt, **options)
        return buffer.getvalue()


def validate_markdown_links(files):
    selected = {path.resolve() for path in files}
    release_docs = {
        'README.md', '发行说明-20261130.md', 'docs/本地harness验收.md',
        'docs/凯亚视觉导航实测-20261130.md', 'docs/第三方来源与许可.md',
        'tools/bgi-harness/USAGE.md', 'tools/bgi-harness/SOURCES.md',
        'tools/bgi-frame-stream/README.md',
    }
    files = [path for path in files if path.relative_to(ROOT).as_posix() in release_docs]
    pattern = re.compile(r'\]\((?:<([^>]+)>|([^)]+))\)')
    for source in files:
        if source.suffix.lower() != '.md':
            continue
        text = source.read_text(encoding='utf-8', errors='replace')
        for match in pattern.finditer(text):
            link = unquote((match.group(1) or match.group(2)).strip().split('#', 1)[0])
            if (not link or link.startswith(('http://', 'https://', 'mailto:', 'data:'))
                    or re.match(r'^[A-Za-z]:[/\\\\]', link)):
                continue
            target = (source.parent / link).resolve()
            if target.is_dir():
                if not any(path.is_relative_to(target) for path in selected):
                    raise RuntimeError(f'Unpackaged local markdown directory: {source.relative_to(ROOT)} -> {link}')
                continue
            if target not in selected:
                raise RuntimeError(f'Unpackaged local markdown link: {source.relative_to(ROOT)} -> {link}')


def main():
    files = set()
    for directory in TREES:
        base = ROOT / directory
        if not base.is_dir():
            raise RuntimeError(f'Missing package directory: {directory}')
        files.update(p for p in base.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    for relative in FILES:
        p = ROOT / relative
        if not p.is_file():
            raise RuntimeError(f'Missing package file: {relative}')
        files.add(p)
    validate_markdown_links(files)
    output = ROOT / 'releases'
    output.mkdir(exist_ok=True)
    archive = output / f'{NAME}.zip'
    if archive.exists():
        raise RuntimeError(f'Refusing to replace an existing deliverable: {archive}')
    entries = []
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for source in sorted(files):
            if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
                raise RuntimeError('Package source escaped the workspace')
            relative = source.relative_to(ROOT).as_posix()
            if any(x in relative.split('/') for x in ('.env', '.venv', 'models', '.git')):
                raise RuntimeError(f'Forbidden release path: {relative}')
            original = source.read_bytes()
            data = original
            transform = 'none'
            is_game_evidence = relative.startswith((
                'artifacts/kaeya-live-20261130/', 'artifacts/kaeya-smoke/',
                'artifacts/kaeya-yi38uwam/', 'artifacts/portable-genshin-preview/',
                'artifacts/kaeya-round4/', 'artifacts/kaeya-round5/',
            ))
            if source.suffix.lower() == '.json' and relative.startswith('artifacts/'):
                data = sanitize_json(original)
                if data != original:
                    transform = 'JSON: workspace paths and recognized process/window identifiers redacted'
            elif is_game_evidence and source.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'}:
                data = mask_game_image(original, source.suffix.lower())
                transform = 'privacy_frame: lower-left chat and lower-right UID masks; source image unchanged'
            z.writestr(f'{NAME}/{relative}', data)
            entries.append({'path': relative, 'bytes': len(data), 'sha256': digest(data),
                            'source_sha256': digest(original), 'transform': transform})
        manifest = {'name': NAME, 'created_at': datetime.now().astimezone().isoformat(),
                    'scope': 'owned desktop story validated; Genshin Kaeya live test did not pass',
                    'excluded': ['.venv', 'model weights', 'llama.cpp binaries', 'BetterGI binaries', 'unselected historical artifacts'],
                    'manifest_note': 'Entries cover every payload file; this generated manifest cannot hash itself.',
                    'files': entries}
        manifest_data = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
        z.writestr(f'{NAME}/release-manifest.json', manifest_data)
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f'ZIP CRC failure: {bad}')
        for row in entries:
            if digest(z.read(f"{NAME}/{row['path']}")) != row['sha256']:
                raise RuntimeError(f"ZIP hash mismatch: {row['path']}")
        required = [
            'UGA-Harness.cmd', 'dist/UGA-Harness/UGA-Harness.exe',
            'dist/UGA-Harness/_internal/python311.dll',
            'docs/凯亚实测报告-20261130.md', 'docs/凯亚视觉导航实测-20261130.md',
            'tools/bgi-harness/USAGE.md', 'tools/bgi-frame-stream/README.md',
            'artifacts/kaeya-round4/visual-third/pilot-tifgv1nh/report.json',
            'artifacts/kaeya-round5/vision-five/report.json',
            'artifacts/kaeya-round5/climb-detector-validation.json',
            'artifacts/kaeya-review-20261130.html', '发行说明-20261130.md',
        ]
        for name in required:
            z.getinfo(f'{NAME}/{name}')
    archive_hash = digest(archive.read_bytes())
    archive.with_suffix('.zip.sha256').write_text(f'{archive_hash}  {archive.name}\n', encoding='ascii')
    report = {'archive': str(archive), 'sha256': archive_hash, 'archive_bytes': archive.stat().st_size,
              'payload_files': len(entries), 'payload_bytes': sum(row['bytes'] for row in entries),
              'redacted_game_images': sum(row['transform'].startswith('privacy_frame:') for row in entries),
              'sanitized_json_files': sum(row['transform'].startswith('JSON:') for row in entries),
              'zip_crc_ok': True, 'all_payload_hashes_ok': True, 'required_structure_ok': True}
    (output / f'{NAME}-verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
