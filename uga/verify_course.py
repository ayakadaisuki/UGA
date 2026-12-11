"""Run a fixed matrix and retain a reviewable report per seed (no game/input)."""
import argparse
import json
from pathlib import Path

from .session import new_run
from .story_course import run_course


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m uga.verify_course')
    p.add_argument('--seeds', nargs='+', type=int, default=[7, 8, 13, 21, 42])
    p.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    args = p.parse_args(argv)
    root = new_run(args.output_dir, 'course-matrix')
    rows = []
    for index, seed in enumerate(args.seeds, 1):
        report = run_course(root / f'{index:02}-seed-{seed}', seed)
        row = {k: report[k] for k in ('seed', 'success', 'stop_reason', 'step_count', 'chosen_option', 'blocked_steps')}
        row['report'] = Path(report['report_path']).relative_to(root).as_posix()
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = dict(mode='local_course', real_game=False, passed=sum(r['success'] for r in rows), total=len(rows), runs=rows)
    output = root / 'matrix.json'
    output.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(output)
    return int(summary['passed'] != summary['total'])


if __name__ == '__main__':
    raise SystemExit(main())
