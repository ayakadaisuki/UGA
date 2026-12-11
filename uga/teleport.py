"""Turn a waypoint name into the single-transfer BetterGI script.

BetterGI exposes ``genshin.tp(x, z)`` to its own JS scripts, and the installed
``tp.json`` carries every waypoint's world position. What it does not expose is
a command-line trigger: the script group has to be started from the UI. So the
honest split is -- this module writes the script, the operator clicks once.

Coordinates are taken from the table rather than typed by hand, because a
mistyped coordinate teleports the character into the sea and the run looks like
a model failure.
"""

from __future__ import annotations

import json
import math
import shutil
import unicodedata
from pathlib import Path

DEFAULT_TP = Path(r'F:\BetterGI\GameTask\AutoTrackPath\Assets\tp.json')
DEFAULT_SCRIPT = Path(r'F:\BetterGI\User\JsScript\UgaTravel')
DEFAULT_GROUP = 'UGA 凯亚实测'

TEMPLATE = """// UGA-generated transfer. Rewritten by `python -m uga tp`; do not hand-edit.
// Target is recorded in status.json; one native request, no retry.
(async () => {{
  file.writeTextSync('status.json', JSON.stringify({{state:'started', ts:Date.now(), target:{slug}}}));
  try {{
    log.info('UGA: transfer to ' + {slug} + ' ({x} / {y})');
    await genshin.tp({x}, {y}, true);
    await sleep(3200);
    const frame = captureGameRegion();
    try {{
      if (!file.writeImageSync('arrival.png', frame.srcMat || frame.SrcMat)) {{
        throw new Error('arrival image unavailable');
      }}
    }} finally {{ frame.dispose(); }}
    file.writeTextSync('status.json', JSON.stringify({{state:'returned', ts:Date.now()}}));
    log.info('UGA: transfer returned; verify by screenshot');
  }} catch (e) {{
    file.writeTextSync('status.json', JSON.stringify({{state:'error', ts:Date.now(), error:String(e)}}));
    throw e;
  }}
}})();
"""


class TeleportError(ValueError):
    """The request does not identify exactly one waypoint."""


def load_points(path=DEFAULT_TP):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    points = []
    for scene in data.get('data') or []:
        for point in scene.get('points') or []:
            position = point.get('position') or []
            landing = point.get('tranPosition') or position
            if len(position) != 3 or len(landing) != 3:
                continue
            points.append({'name': point.get('name') or '',
                           'type': point.get('type') or '',
                           'country': point.get('country') or '',
                           'areas': tuple(point.get('areas') or ()),
                           # BetterGI orders these (z, x); keep the raw triple too
                           # so a future build change is easy to detect.
                           'tp': (round(float(landing[2]), 3), round(float(landing[0]), 3)),
                           'raw_tran': [float(v) for v in landing],
                           'x': float(position[0]), 'y': float(position[1]),
                           'z': float(position[2]),
                           'map': scene.get('mapName') or ''})
    return points


def search(points, *, area='', country='', kind=''):
    hits = [p for p in points
            if (not area or any(area in a for a in p['areas']) or area in p['name'])
            and (not country or p['country'] == country)
            and (not kind or p['type'] == kind)]
    return hits


def choose(points, *, area='', country='', kind='', index=None):
    hits = search(points, area=area, country=country, kind=kind)
    if index is not None:
        if not 0 <= index < len(hits):
            raise TeleportError(f'index {index} out of range: {len(hits)} waypoints match')
        return hits[index]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise TeleportError(f'no waypoint matches area={area!r} country={country!r} kind={kind!r}')
    listing = ', '.join(f"{i}:{p['type']}@{','.join(p['areas'])}" for i, p in enumerate(hits[:12]))
    raise TeleportError(f'{len(hits)} waypoints match; pass --index. {listing}')
def _normal(value: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def choose_destination(points, destination: str):
    """Resolve one model-provided place phrase to exactly one local waypoint.

    Only exact or substring matches across the named waypoint, area, country,
    and map are considered. Ambiguous matches are refused with a short candidate
    list; the caller can then use the screenshot-driven map UI instead.
    """
    if type(destination) is not str or not destination.strip() or len(destination) > 128:
        raise TeleportError('destination must be 1-128 characters')
    query = _normal(destination)
    hits = []
    for point in points:
        fields = [point.get('name', ''), point.get('country', ''), point.get('map', ''),
                  *point.get('areas', ())]
        normalized = [_normal(value) for value in fields if type(value) is str and value]
        if any(query == value or query in value for value in normalized):
            hits.append(point)
    # Prefer exact-label matches, but still require uniqueness; a ubiquitous
    # generic label such as "teleport waypoint" must never pick the first row.
    exact = [point for point in hits if query in {
        _normal(point.get('name', '')), _normal(point.get('country', '')),
        _normal(point.get('map', '')), *(_normal(area) for area in point.get('areas', ()))
    }]
    if len(exact) == 1:
        return exact[0]
    if not exact and len(hits) == 1:
        return hits[0]
    candidates = exact or hits
    if not candidates:
        raise TeleportError(f'no waypoint matches destination={destination!r}')
    labels = []
    for point in candidates[:12]:
        place = ','.join(point.get('areas') or ()) or point.get('map', '')
        labels.append(f"{point.get('name','')} [{point.get('country','')}; {place}]")
    raise TeleportError(f'{len(candidates)} waypoints match; refine destination: ' + ' | '.join(labels))


def make_bgi_teleport(bridge, *, waypoint_path=DEFAULT_TP, timeout_s=55):
    """Build a direct BetterGI teleport callback without starting BetterGI now.

    The callable is used only when the agent is in live mode and the model asks
    for ``uga_teleport``. It submits one validated point, triggers the existing
    isolated script group once, and never retries an uncertain dispatch.
    """
    if type(timeout_s) not in (int, float) or not 5 <= timeout_s <= 120:
        raise TeleportError('timeout_s must be 5-120 seconds')
    points = load_points(waypoint_path)

    def teleport(destination: str) -> dict:
        manifest_path = bridge.script / 'manifest.json'
        if not manifest_path.is_file():
            raise TeleportError('BetterGI adapter is not installed; use the map UI or install it first')
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        except (OSError, json.JSONDecodeError) as exc:
            raise TeleportError(f'cannot read BetterGI adapter manifest: {exc}') from None
        if manifest.get('name') != 'UGA BetterGI Harness' or manifest.get('version') != '0.2.0':
            raise TeleportError('BetterGI adapter version 0.2.0 is required; run `python -m uga bgi install` first')
        point = choose_destination(points, destination)
        label = f"{point['name']} @ {','.join(point['areas']) or point['map']}"
        queued = bridge.submit([{
            'op': 'teleport_point', 'x': point['tp'][0], 'y': point['tp'][1],
            'label': label, 'allow_nonpreemptible': True,
        }], budget_ms=round(timeout_s * 1000), capture=True)
        request_id = queued['request_id']
        try:
            launch = bridge.start(request_id)
        except Exception as exc:
            # start() writes a durable launch marker first. The request is never
            # resubmitted here, even if the process outcome is unclear.
            return {'state': 'launch_error', 'request_id': request_id,
                    'error': f'{type(exc).__name__}: {str(exc)[:200]}',
                    'arrival_verified': False}
        try:
            result = bridge.wait(request_id, timeout_s)
        except Exception as exc:
            # The task was already triggered; an unreadable/lost wait result is
            # an unknown outcome, not permission to replay or send more input.
            return {'state': 'launch_unknown', 'request_id': request_id,
                    'error': f'{type(exc).__name__}: {str(exc)[:200]}',
                    'native_task_may_still_be_running': True,
                    'arrival_verified': False}
        return {**result, 'request_id': request_id, 'launch_receipt': launch,
                'destination': destination, 'selected_waypoint': label,
                'arrival_verified': False}

    return teleport


def render(point) -> str:
    """Render one validated BetterGI teleport script from a waypoint record."""
    try:
        x, y = point['tp']
        label = f"{point['name']} @ {','.join(point['areas']) or point['map']}"
    except (KeyError, TypeError, ValueError):
        raise TeleportError('waypoint record is incomplete') from None
    if (any(type(value) not in (int, float) or not math.isfinite(value)
            or abs(value) > 50000 for value in (x, y))):
        raise TeleportError('waypoint coordinates must be finite and within +/-50000')
    if type(label) is not str or not label.strip() or len(label) > 160 or not all(ch.isprintable() for ch in label):
        raise TeleportError('waypoint label must be 1..160 printable characters')
    # JSON string quoting is valid JavaScript quoting and prevents a local table
    # label from becoming executable source or breaking the log call.
    quoted = (json.dumps(label, ensure_ascii=False)
              .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
    return TEMPLATE.format(slug=quoted, x=x, y=y)


def write_script(point, *, script_dir=DEFAULT_SCRIPT, group=DEFAULT_GROUP,
                 backup=True) -> dict:
    """Rewrite the transfer script and say exactly what the operator must click."""
    directory = Path(script_dir)
    main = directory / 'main.js'
    if not directory.is_dir():
        raise TeleportError(f'script directory missing: {directory}')
    saved = None
    if backup and main.is_file():
        saved = directory / 'main.js.bak'
        if not saved.exists():
            shutil.copyfile(main, saved)
    main.write_text(render(point), encoding='utf-8')
    return {'script': str(main), 'backup': str(saved) if saved else None,
            'target': {'name': point['name'], 'areas': list(point['areas']),
                       'tp_xy': list(point['tp']), 'raw_tran': point['raw_tran']},
            'next': f'In BetterGI start the "{group}" script group once, then read '
                    f'{directory / "status.json"} for state returned / error'}


def add_arguments(p) -> None:
    p.add_argument('--area', default='', help='area or waypoint substring, e.g. 焰羽谷')
    p.add_argument('--country', default='', help='e.g. 至冬')
    p.add_argument('--kind', default='', help='e.g. TeleportWaypoint / Goddess')
    p.add_argument('--index', type=int, help='pick one when several match')
    p.add_argument('--list', action='store_true', help='only list matches')
    p.add_argument('--tp-json', default=str(DEFAULT_TP))
    p.add_argument('--script-dir', default=str(DEFAULT_SCRIPT))
    p.add_argument('--group', default=DEFAULT_GROUP)
    p.add_argument('--no-backup', action='store_true')


def command(a, parser) -> int:
    try:
        points = load_points(a.tp_json)
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f'cannot read waypoint table: {exc}')
    try:
        hits = search(points, area=a.area, country=a.country, kind=a.kind)
        if a.list:
            print(json.dumps([{'i': i, 'type': p['type'], 'name': p['name'],
                               'areas': list(p['areas']), 'tp_xy': list(p['tp']),
                               'raw_tran': p['raw_tran']}
                              for i, p in enumerate(hits)], ensure_ascii=False, indent=2))
            return 0
        point = choose(points, area=a.area, country=a.country, kind=a.kind,
                       index=a.index)
        report = write_script(point, script_dir=a.script_dir, group=a.group,
                              backup=not a.no_backup)
    except TeleportError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0
