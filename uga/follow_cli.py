"""Argument declarations only; other UGA commands need no OpenCV or model client."""
from pathlib import Path
from .windows import WindowRef

DEFAULT_GUIDE=Path('guides/follow/inexhaustible-rivers.json')

def add_arguments(p):
    p.add_argument('--guide',type=Path,default=DEFAULT_GUIDE);p.add_argument('--start');p.add_argument('--through')
    p.add_argument('--backend',choices=('servo','direct','lumine2'),default='servo');p.add_argument('--config',type=Path)
    p.add_argument('--async-perception',action='store_true',default=None,help='bounded latest-only current-frame perception/decision worker; default on for the bundled Qwen4 config, off with an explicit --config')
    source=p.add_mutually_exclusive_group()
    p.add_argument('--preflight',action='store_true');source.add_argument('--image',type=Path,help='one saved-frame inference only; never input')
    p.add_argument('--build-permit',type=Path,help='one reviewed construction block only; subject, surface and budget are rechecked before input')
    p.add_argument('--takeoff-permit',type=Path,help='one reviewed grounded launch and visually tracked landing surface; not a blind double jump')
    p.add_argument('--require-start-image',type=Path,help='refuse a mismatched A/B start before any action')
    source.add_argument('--target',type=WindowRef.parse);p.add_argument('--execute',action='store_true');p.add_argument('--focus-once',action='store_true')
    p.add_argument('--max-steps',type=int,default=24);p.add_argument('--seconds',type=int,default=150);p.add_argument('--output-dir',type=Path,default=Path('artifacts/follow-runs'))
