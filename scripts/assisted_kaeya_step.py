"""Explicit operator-assisted scene setup, separate from autonomous pilot evidence."""
import argparse
import json
from pathlib import Path
from time import sleep
from uga.gs_protocol import Chunk
from uga.native import NativeInput, build_plan
from uga.quest_vision import privacy_frame
from uga.session import read_frame
from uga.windows import WindowRef, WindowsDesktop

p=argparse.ArgumentParser()
p.add_argument('--target', required=True, type=WindowRef.parse)
p.add_argument('--name', required=True)
p.add_argument('--key', choices=['W','A','S','D','X'])
p.add_argument('--ms', type=int, default=1000)
p.add_argument('--look', type=int, default=0)
p.add_argument('--execute', action='store_true', help='explicitly allow this assisted input')
a=p.parse_args()
if not a.execute:
    p.error('assisted input requires --execute; this is not the autonomous pilot')
if Path(a.name).name != a.name or not a.name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in a.name):
    p.error('use a simple evidence name containing lowercase letters, digits, hyphen or underscore')
if not 30 <= a.ms <= 3000 or abs(a.look)>900:
    p.error('bounded assisted step only')
out=Path('artifacts/kaeya-live-20261130/assisted'); out.mkdir(parents=True,exist_ok=True)
if (out/f'{a.name}.json').exists():
    raise SystemExit('evidence name already exists')
d=NativeInput(a.target,WindowsDesktop())
d._check()
privacy_frame(read_frame(a.target,native=True)).save(out/f'{a.name}-before.png')
receipt={}
try:
    if a.look:
        d.apply_look(a.look,0)
    if a.key:
        receipt=d.execute(build_plan(Chunk(0,0,0,((a.key,),)*6)),slot_ms=max(5,a.ms//6),carry=False,cancel_check=d._check)
finally:
    d.release_all()
sleep(.7)
privacy_frame(read_frame(a.target,native=True)).save(out/f'{a.name}-after.png')
(out/f'{a.name}.json').write_text(json.dumps({'mode':'operator_assisted','autonomous':False,'target':str(a.target),'key':a.key,'requested_ms':a.ms if a.key else None,'look':a.look,'receipt':receipt},ensure_ascii=False,indent=2),encoding='utf-8')
print(out/f'{a.name}.json')
