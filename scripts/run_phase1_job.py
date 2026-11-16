"""Execute one explicit matrix job in an isolated process, without Hydra overrides."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Dispatch a saved JSON configuration and retain its returned artifact record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("train", "evaluate"))
    parser.add_argument("config", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    from asg.perception.evaluation import run_evaluation
    from asg.perception.training import run_training
    from asg.utils.config import get_repo_root

    root = get_repo_root().resolve()
    for path in (args.config, args.result):
        allowed = path.resolve().is_relative_to(root / "outputs/phase1-matrix") or (
            args.kind == "evaluate"
            and path.resolve().is_relative_to(root / "outputs/phase1-reduced")
        )
        if not allowed:
            parser.error("Job files must stay in the matrix ledger, or reduced evaluation ledger")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = (run_training if args.kind == "train" else run_evaluation)(config, root)
    args.result.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.kind}: {result['status']}")


if __name__ == "__main__":
    main()
