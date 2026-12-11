"""Read-only ablation of terrain views on saved screenshots; never sends input."""
import json
from pathlib import Path
from PIL import Image
from uga.quest_terrain import observe_terrain

source = Path('artifacts/kaeya-live-20261130/autopilot/pilot-gyo4o5hx/last-view.png')
out = Path('artifacts/kaeya-live-20261130/terrain-crop-probe.json')
im = Image.open(source).convert('RGB')
w, h = im.size
results = []
for name, box in [('full', (0, 0, w, h)), ('lower_world', (int(.15*w), int(.28*h), int(.85*w), int(.97*h))), ('pose_and_path', (int(.28*w), int(.30*h), int(.78*w), int(.95*h)))]:
    view = im.crop(box)
    result = observe_terrain(view, model='GameScaling-9B-S3', base_url='http://127.0.0.1:18081/v1', bold=True)
    results.append({'view': name, 'box': box, 'result': result})
out.write_text(json.dumps({'source': str(source), 'results': results}, ensure_ascii=False, indent=2), encoding='utf-8')
print(out)
print(json.dumps(results, ensure_ascii=True))
