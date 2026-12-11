"""Run only offline director tests and persist a compact, UTF-8 test record."""
from __future__ import annotations
import argparse
import io
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--include', action='append', default=[])
    args = ap.parse_args()
    loader = unittest.TestLoader()
    patterns = args.include or ['test_director*.py']
    suite = unittest.TestSuite(loader.discover(str(ROOT / 'tests'), pattern=name) for name in patterns)
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        stream.write(output.getvalue())
    if result.wasSuccessful():
        print(f'PASS: {result.testsRun} offline tests; record: {args.out}')
    else:
        print(output.getvalue())
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
