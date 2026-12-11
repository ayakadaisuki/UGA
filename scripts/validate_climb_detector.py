"""Validate paired climb HUD detection against labeled saved game frames."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uga.quest_hud import climb_controls
CASES = {
    "climbing": (
        "artifacts/kaeya-round5/vision-two/frame-004.png",
        "artifacts/kaeya-round5/vision-two/frame-005.png",
        "artifacts/kaeya-round5/vision-two/frame-006.png",
        "artifacts/kaeya-round5/vision-two/frame-007.png",
        "artifacts/kaeya-round5/vision-three/before.png",
        "artifacts/kaeya-round5/vision-four/before.png",
        "artifacts/kaeya-round5/vision-five/before.png",
    ),
    "not_climbing": (
        "artifacts/kaeya-round5/vision-one/before.png",
        "artifacts/kaeya-round5/vision-two/before.png",
        "artifacts/kaeya-round5/vision-two/frame-001.png",
        "artifacts/kaeya-round5/vision-two/frame-002.png",
        "artifacts/kaeya-round5/vision-two/frame-003.png",
        "artifacts/kaeya-round5/vision-one/frame-001.png",
        "artifacts/kaeya-round5/vision-one/frame-002.png",
    ),
}


def main() -> int:
    results = []
    errors = []
    for label, paths in CASES.items():
        expected = label == "climbing"
        for relative in paths:
            path = ROOT / relative
            with Image.open(path) as frame:
                actual = climb_controls(frame)
            row = {"frame": relative, "expected_climbing": expected, **actual}
            results.append(row)
            if actual["climbing"] is not expected:
                errors.append(row)
    summary = {
        "cases": len(results),
        "positives": sum(row["expected_climbing"] for row in results),
        "negatives": sum(not row["expected_climbing"] for row in results),
        "correct": len(results) - len(errors),
        "errors": errors,
        "results": results,
    }
    destination = ROOT / "artifacts/kaeya-round5/climb-detector-validation.json"
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
