"""Stamp all historical and legacy results with version, status, and timestamp."""

import json
from datetime import datetime, timezone
from pathlib import Path


def stamp_json(path: Path, status: str, version: str = "2.0.0-final") -> None:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data["version"] = version
    data["status"] = status
    data["date"] = datetime.now(timezone.utc).isoformat()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Stamped {path} with status={status}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"

    # E7 is an exploratory scaling run from Phase 7 (pre-fix)
    stamp_json(res_dir / "E7" / "e7_robustness.json", status="pre-fix-legacy")
    stamp_json(res_dir / "E5" / "e5_main_benchmark.json", status="pre-fix-legacy")
    stamp_json(res_dir / "E5_fair" / "e5_fair_benchmark.json", status="pre-fix-legacy")


if __name__ == "__main__":
    main()
