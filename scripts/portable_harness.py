"""Portable distribution entry point; no console is needed by the GUI."""
import multiprocessing as mp
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    mp.freeze_support()
    if len(sys.argv)>1 and sys.argv[1]=='--uga-capture-worker':
        from uga.session import _worker
        del sys.argv[1]
        raise SystemExit(_worker())
    from uga.__main__ import main
    if not sys.argv[1:]:
        output = Path(os.environ.get('LOCALAPPDATA', Path.home()))/'UGA-Harness'/'runs'
        raise SystemExit(main(['harness', '--output-dir', str(output)]))
    raise SystemExit(main())
