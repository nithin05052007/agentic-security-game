"""Verified BIRDSAI source membership, derived from official listings (SPEC §4)."""

import json
from pathlib import Path

from asg.utils.config import get_repo_root


def load_source_lookup(root: Path | None = None) -> dict[str, str]:
    """Load documented sequence membership; unknown IDs stay unknown.

    Args:
        root: Project/runtime root, discovered when omitted.

    Returns:
        Sequence IDs mapped to real/synthetic from observed official metadata.
    """
    root = root or get_repo_root()
    path = root / "data/metadata/birdsai_sequence_sources.json"
    if not path.is_file():
        return {}
    metadata = json.loads(path.read_text(encoding="utf-8"))
    lookup = metadata["sequence_sources"]
    if not isinstance(lookup, dict) or any(
        value not in {"real", "synthetic"} for value in lookup.values()
    ):
        raise ValueError("Invalid BIRDSAI source metadata")
    return lookup
