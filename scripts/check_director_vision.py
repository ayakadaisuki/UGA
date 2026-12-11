"""Non-game, image-only grounding probes; never imports an input backend."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from PIL import Image, ImageDraw, ImageFont
    from uga.director_client import DirectorClient, DirectorClientError
    from uga.director_config import DEFAULT_CONFIG, load_settings
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--count', type=int, choices=(1, 2, 3), default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_settings(args.config)
    client = DirectorClient(cfg)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 72)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 36)
    results = []
    for index in range(args.count):
        token = secrets.token_hex(3).upper()
        left = 'BLUE' if index % 2 == 0 else 'RED'
        right = 'RED' if index % 2 == 0 else 'BLUE'
        image = Image.new('RGB', (960, 540), 'white')
        draw = ImageDraw.Draw(image)
        draw.text((220, 45), token, font=font, fill='black')
        draw.rectangle((80, 220, 380, 440), fill=left.lower())
        draw.rectangle((580, 220, 880, 440), fill=right.lower())
        draw.text((320, 465), 'IMAGE CHECK', font=small, fill='black')
        path = args.out / f'probe-{index + 1:02}.jpg'
        image.save(path, quality=93)
        record = {'probe': index + 1, 'image': str(path), 'expected_token': token,
                  'expected_left': left, 'expected_right': right,
                  'observed_at': datetime.now(timezone.utc).isoformat(),
                  'game_input_sent': False}
        try:
            decision = client.decide(path.read_bytes(),
                'This is a synthetic visual capability check, not a game. Choose observe. '
                'In assessment transcribe the exact six-character token at the top. '
                'In evidence write exactly LEFT=COLOR RIGHT=COLOR using uppercase English colors '
                'from the two rectangles. All information must come from the image.')
            record['decision'] = decision.to_dict()
            text = decision.assessment + ' ' + decision.evidence
            record['token_correct'] = token in text.upper()
            record['colors_correct'] = (f'LEFT={left}' in text.upper() and f'RIGHT={right}' in text.upper())
            record['passed'] = (decision.action == 'observe' and record['token_correct'] and record['colors_correct'])
        except DirectorClientError as exc:
            record.update(passed=False, error=exc.kind, status=exc.status)
        record['metadata'] = client.last_metadata
        results.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        (args.out / 'vision-probes.json').write_text(json.dumps({'results': results,
            'passed': len(results) == args.count and all(x['passed'] for x in results),
            'scope': 'synthetic OCR and left/right colors only; not game navigation qualification'},
            ensure_ascii=False, indent=2), encoding='utf-8')
        if record.get('error'):
            break
    return 0 if len(results) == args.count and all(x['passed'] for x in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
