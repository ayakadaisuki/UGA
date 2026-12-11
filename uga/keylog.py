"""Per-key held time from the driver's physical transition journal.

A receipt's ``held_ms`` measures one call. This measures the keyboard: it pairs
every ``down`` with the ``up`` that actually followed, so a key carried across a
capture and an inference lands in one long segment instead of two short ones.
That gap is seconds wide here -- an action block runs 1.2 s but the next
decision takes 2-8 s -- so the two numbers are not interchangeable and the
journal is the one a walk test must report.
"""

from __future__ import annotations


def segments(journal, *, until: float | None = None) -> list[dict]:
    """Closed and open press windows, in order."""
    rows: list[dict] = []
    open_at: dict[str, float] = {}
    for event in journal:
        key, op, stamp = event['key'], event['op'], event['t']
        if op == 'down':
            if key in open_at:                       # pressed again without a release
                start = open_at[key]
                rows.append({'key': key, 'down': start, 'up': stamp,
                             'ms': round((stamp - start) * 1000, 1)})
            open_at[key] = stamp
        elif op == 'up' and key in open_at:
            start = open_at.pop(key)
            rows.append({'key': key, 'down': start, 'up': stamp,
                         'ms': round((stamp - start) * 1000, 1)})
    if open_at:
        end = until if until is not None else max(open_at.values())
        for key, start in open_at.items():
            rows.append({'key': key, 'down': start, 'up': None,
                         'ms': round((end - start) * 1000, 1), 'open': True})
    rows.sort(key=lambda row: row['down'])
    return rows


def summarise(journal, *, until: float | None = None) -> dict:
    """Totals per key plus the individual windows, for a report."""
    rows = segments(journal, until=until)
    by_key: dict[str, dict] = {}
    for row in rows:
        entry = by_key.setdefault(row['key'], {'ms': 0.0, 'presses': 0, 'longest_ms': 0.0})
        entry['ms'] += row['ms']
        entry['presses'] += 1
        entry['longest_ms'] = max(entry['longest_ms'], row['ms'])
    for entry in by_key.values():
        entry['ms'] = round(entry['ms'], 1)
        entry['longest_ms'] = round(entry['longest_ms'], 1)
    return {'by_key': by_key,
            'total_ms': round(sum(row['ms'] for row in rows), 1),
            'walk_ms': round(by_key.get('W', {}).get('ms', 0.0), 1),
            'events': len(journal), 'windows': rows}


def walk_ms(journal, keys=('W',), *, until: float | None = None) -> float:
    """Time any of ``keys`` was physically down, counting overlaps once."""
    rows = segments(journal, until=until)
    windows = sorted((row['down'], row['up'] if row['up'] is not None else row['down'] + row['ms'] / 1000)
                     for row in rows if row['key'] in keys)
    total, cursor = 0.0, None
    for start, end in windows:
        if cursor is None or start > cursor:
            total += end - start
            cursor = end
        elif end > cursor:
            total += end - cursor
            cursor = end
    return round(total * 1000, 1)
