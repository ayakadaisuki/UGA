"""External-brain single step: observe, optionally act once, observe again.

Not the autonomous pilot and not a human operator: the action is chosen outside
the harness (by an LLM agent or a small model) from the same bounded primitives
the quest loop exposes. Reports carry authority=external_agent so their evidence
never mixes with model-free or rule-driven runs.
"""
import argparse
import json
import sys
from pathlib import Path
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uga.gs_protocol import Chunk
from uga.native import NativeInput, build_plan
from uga.quest_compass import read_compass
from uga.quest_vision import inspect, privacy_frame, read_labels
from uga.session import read_frame
from uga.windows import WindowRef, WindowsDesktop

GUIDE = json.loads((ROOT / 'data' / 'kaeya_hangout.json').read_text(encoding='utf-8'))
KEYS = {'w': 'W', 'a': 'A', 's': 'S', 'd': 'D'}
TAPS = {'space': 'Space', 'f': 'F', 'x': 'X'}


def scene_of(frame):
    labels = read_labels(frame)
    scene = inspect(frame, labels, GUIDE)
    keep = None
    if scene.kind in ('unknown', 'options_unreadable'):
        keep = [{'text': label.text, 'box': label.box} for label in labels]
    return scene, keep


def compass_of(frame):
    try:
        result = read_compass(frame)
    except (ValueError, IndexError):
        result = None
    return result


def brief(scene, labels):
    return {'kind': scene.kind, 'text': scene.text, 'distance_m': scene.distance, 'npc': scene.npc,
            'options': [label.text for label in scene.options], 'album': list(scene.album),
            'labels': labels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', required=True, type=WindowRef.parse)
    parser.add_argument('--name', required=True, help='evidence id: lowercase letters, digits, hyphen')
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/kaeya-round6/agentloop')
    parser.add_argument('--activate', action='store_true', help='request foreground once, then verify')
    parser.add_argument('--look', type=int, default=0, help='relative mouse dx in pixels, -900..900')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--hold', choices=sorted(KEYS), help='hold one movement key')
    action.add_argument('--tap', choices=sorted(TAPS), help='tap one action key')
    action.add_argument('--option', type=int, choices=(1, 2, 3, 4), help='click the Nth dialogue option')
    action.add_argument('--hop', action='store_true', help='jump while walking forward (low ledge)')
    parser.add_argument('--hold-ms', type=int, default=600)
    parser.add_argument('--settle', type=float, default=0.8)
    parser.add_argument('--force', action='store_true',
                        help='skip the fresh-frame anchor check for movement/tap only; the external '
                             'agent asserts it just reviewed the previous frame (recorded in evidence)')
    parser.add_argument('--execute', action='store_true', help='explicitly allow this one input')
    a = parser.parse_args()
    if Path(a.name).name != a.name or not a.name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in a.name):
        parser.error('use a simple evidence name containing lowercase letters, digits or hyphen')
    if not -900 <= a.look <= 900 or not 30 <= a.hold_ms <= 3000:
        parser.error('bounded step only: look within +-900, hold_ms within 30..3000')
    acting = bool(a.look or a.hold or a.tap or a.option or a.hop)
    if a.execute != acting:
        parser.error('--execute is required for exactly one action; omit both for observation only')
    run = (a.out / a.name).resolve()
    if run.exists():
        raise SystemExit('evidence name already exists')
    run.mkdir(parents=True)
    desktop = WindowsDesktop()
    if a.activate:
        desktop.activate(a.target)
    driver = NativeInput(a.target, desktop) if acting else None
    report = {'authority': 'external_agent', 'mode': 'agent_in_the_loop', 'autonomous': False,
              'target': str(a.target), 'action': {'look': a.look, 'hold': a.hold, 'tap': a.tap,
                                                  'option': a.option, 'hold_ms': a.hold_ms} if acting else None,
              'focus_requested': a.activate}
    receipt = None
    try:
        before = read_frame(a.target, native=True)
        privacy_frame(before).save(run / 'before.png')
        scene, labels = scene_of(before)
        report['before'] = brief(scene, labels)
        report['compass_before'] = compass_of(before)
        if acting:
            driver._check()
            stable = False
            if a.force:
                if a.option is not None:
                    parser.error('--force cannot bypass anchors for option clicks')
                report['anchor'] = 'forced_by_external_agent'
                stable = True
            for attempt in range(0 if stable else 3):
                fresh = read_frame(a.target, native=True)
                latest, latest_labels = scene_of(fresh)
                if scene.kind == 'world':
                    # A one-frame OCR dropout on the tracker title is not a scene change;
                    # require the same kind and a consistent reading instead (pilot rule).
                    same_text = latest.kind == 'world' and latest.text == scene.text
                    distances_ok = (latest.text in ('', scene.text)
                                    and latest.distance is not None and scene.distance is not None
                                    and abs(latest.distance - scene.distance) <= 12)
                    stable = same_text or distances_ok
                    if latest.kind != 'world':
                        stable = False
                elif scene.kind == 'dialogue':
                    stable = latest.kind == scene.kind and latest.text == scene.text
                else:
                    # Before-frame OCR miss (no reliable anchor): accept a movement
                    # action only if the fresh frame reads as a stable world scene.
                    stable = latest.kind == 'world' and a.option is None
                    if stable:
                        report['anchor'] = 'fresh_world_after_unknown_before'
                if stable:
                    break
                sleep(0.25)
            if not stable:
                report['refused'] = {'observed_before': scene.text, 'observed_fresh': latest.text,
                                     'kind_before': scene.kind, 'kind_fresh': latest.kind}
                return finish(run, report)
            if a.option is not None:
                rows = sorted(latest.options, key=lambda label: label.center[1])
                if not 1 <= a.option <= len(rows):
                    report['refused'] = f'option {a.option} not among {len(rows)} OCR rows'
                    return finish(run, report)
                row = rows[a.option - 1]
                receipt = {'clicked': row.text, 'point': row.center}
                driver.click_at(*row.center)
            else:
                if a.look:
                    driver.apply_look(a.look, 0)
                if a.hold:
                    plan = build_plan(Chunk(0, 0, 0, ((KEYS[a.hold],),) * 6))
                    receipt = driver.execute(plan, slot_ms=max(10, a.hold_ms // 6), carry=False)
                elif a.hop:
                    plan = build_plan(Chunk(0, 0, 0, (('W', 'Space'),) + (('W',),) * 5))
                    receipt = driver.execute(plan, slot_ms=max(10, a.hold_ms // 6), carry=False)
                elif a.tap:
                    plan = build_plan(Chunk(0, 0, 0, ((TAPS[a.tap],),) + ((),) * 5))
                    receipt = driver.execute(plan, slot_ms=max(10, a.hold_ms // 6), carry=False)
            report['inputs_sent'] = 1
        sleep(a.settle)
        after = read_frame(a.target, native=True)
        privacy_frame(after).save(run / 'after.png')
        scene2, labels2 = scene_of(after)
        report['after'] = brief(scene2, labels2)
        report['compass_after'] = compass_of(after)
        report['receipt'] = receipt
    finally:
        if driver is not None:
            driver.release_all()
    return finish(run, report)


def finish(run, report):
    (run / 'step.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    compact = {key: report.get(key) for key in ('before', 'after', 'refused', 'receipt', 'inputs_sent',
                                                'compass_before', 'compass_after')}
    print(json.dumps({'run': str(run), **compact}, ensure_ascii=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
