"""Background-only window probe: PrintWindow capture plus one safe key tap.

Example:
  python -m scripts.background_window --target 1234:0x5678 --out artifacts/bg-probe --key M

The target must remain non-foreground. Minimized/hidden targets are refused
unless --restore-nonactivating explicitly requests a SW_SHOWNOACTIVATE restore.
The command never uses global keyboard/mouse input.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from uga.background_window import BackgroundWindowSession, KEYS
from uga.session import _compare
from uga.windows import WindowRef


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=WindowRef.parse, help="fresh PID:0xHWND from uga windows")
    parser.add_argument("--out", required=True, type=Path, help="new output directory; existing directories are refused")
    parser.add_argument("--key", choices=tuple(KEYS), help="one paired background key message (no focus/activation)")
    parser.add_argument("--hold-ms", type=int, default=75, help="key hold duration, 1..1000 ms")
    parser.add_argument("--restore-nonactivating", action="store_true",
                        help="explicitly show a minimized/hidden target with SW_SHOWNOACTIVATE, then recheck foreground")
    args = parser.parse_args()
    if args.key and not 1 <= args.hold_ms <= 1000:
        parser.error("--hold-ms must be between 1 and 1000")
    args.out.mkdir(parents=True, exist_ok=False)
    session = BackgroundWindowSession(args.target)
    report = {"started_at": datetime.now().astimezone().isoformat(), "target": str(args.target),
              "method": "background-only HWND PostMessageW and PrintWindow capture",
              "restore_nonactivating_requested": args.restore_nonactivating,
              "focus_or_global_input_used": False, "key": None}
    try:
        if args.restore_nonactivating:
            report["restore"] = session.restore_nonactivating()
        before = session.capture(native=True)
        before.save(args.out / "before.png")
        report["frame_size"] = list(before.size)
        if args.key:
            receipt = session.tap_key(args.key, hold_ms=args.hold_ms)
            report["key"] = receipt.as_dict()
            after = session.capture(native=True)
            after.save(args.out / "after.png")
            report["comparison"] = _compare(before, after)
        else:
            report["capture"] = "before.png"
        report["status"] = "completed"
        report["effect"] = "unverified; compare fresh frames and application state"
        return_code = 0
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        return_code = 1
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        (args.out / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
