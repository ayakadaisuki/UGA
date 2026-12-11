"""P28 atlas replay. No desktop capture or input. Run: python -m scripts.p28_replay"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image
from uga.minimap import PROJECT_ROOT, Track


def replay():
    track = Track.load(PROJECT_ROOT / 'data/routes/snezhnaya-shrine-04.track.json')
    atlas = track.locator()
    rows = []
    for num, path in zip(atlas.indices, atlas.frames):
        with Image.open(path) as image:
            # A self-hit has zero LOCAL offset even at the lamp. More importantly,
            # hide the frame itself: an adjacent tile must report the same place.
            slot = atlas.indices.index(num)
            options = [i for i in range(len(atlas.frames)) if i != slot]
            fix = atlas.fix(image, geometry=atlas.geometry)
            held_out = atlas.fix(image, geometry=atlas.geometry, targets=options)
        rows.append({'frame': num, 'target': track.frames[num], 'self': fix.as_dict() if fix else None,
                     'other': held_out.as_dict() if held_out else None,
                     'other_error_px': round(math.dist(held_out.offset, track.frames[num]), 3) if held_out else None})
    b = PROJECT_ROOT / 'artifacts/lamp-9b/lamp-w4qay6wl'
    pairs = {}
    for name in ('start-2.png', 'stop-2.png'):
        with Image.open(b / name) as im:
            fix = atlas.fix(im)
            pairs[name] = fix.as_dict() if fix else None
    if all(pairs.values()):
        d = [b-a for a,b in zip(pairs['start-2.png']['offset'], pairs['stop-2.png']['offset'])]
        pairs['stop_anchored_lamp_px'] = round(math.dist(d, track.landmarks['lamp']), 2)
    with Image.open(PROJECT_ROOT / 'artifacts/official9b-ayga04jw/before.png') as im:
        neg = atlas.fix(im)
    return {'units':'f043 reference pixels, not world coordinates', 'reference_tiles':rows,
            'historical_native_frames':pairs, 'port_ormos_control': neg.as_dict() if neg else None}


def dense_video(track_path, video_path):
    """Decode the original video, not the nominal time labels on thumbnail JPEGs."""
    import cv2
    track = Track.load(track_path); atlas = track.locator(); reader = cv2.VideoCapture(str(video_path))
    if not reader.isOpened(): raise ValueError(f'cannot open {video_path}')
    rows = []
    try:
        for half in range(339,365):
            timestamp = half / 2
            reader.set(cv2.CAP_PROP_POS_MSEC, timestamp*1000); ok, bgr = reader.read()
            if not ok: raise ValueError(f'missing video sample at {timestamp}s')
            img = Image.fromarray(cv2.cvtColor(cv2.resize(bgr,(768,432)),cv2.COLOR_BGR2RGB))
            fix = atlas.fix(img, geometry=atlas.geometry)
            rows.append({'video_s':timestamp, 'fix':fix.as_dict() if fix else None})
    finally:
        reader.release()
    return rows


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('artifacts/p28-navigation/atlas-replay.json'))
    p.add_argument('--dense-out',type=Path,help='also reconstruct the 0.5 s samples from the native video')
    args=p.parse_args(); data=replay(); args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.dense_out:
        samples=dense_video(PROJECT_ROOT/'data/routes/snezhnaya-shrine-04.track.json',PROJECT_ROOT/'artifacts/video/p28.f30064.mp4')
        args.dense_out.parent.mkdir(parents=True,exist_ok=True)
        args.dense_out.write_text(json.dumps(samples,indent=2)+'\n',encoding='utf-8')
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('leave-one-out errors:', [r['other_error_px'] for r in data['reference_tiles']],
          '| historical stop:', data['historical_native_frames'].get('stop_anchored_lamp_px'),
          '| control:',data['port_ormos_control'])
