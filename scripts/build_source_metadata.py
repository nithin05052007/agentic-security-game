"""Build sequence-source metadata from captured official Azure directory listings.

Only metadata is read; images are not downloaded. Capture the three XML listings
linked by https://lila.science/datasets/conservationdrones before running.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode


def build(listings: Path, output: Path) -> None:
    """Persist observed source membership, rejecting pagination and conflicts."""
    sources = {}
    evidence = []
    for subset, source in (
        ("TrainReal", "real"),
        ("TrainSimulation", "synthetic"),
        ("conservationdrones-testset/TestReal", "real"),
    ):
        path = listings / (subset.replace("/", "_") + ".xml")
        data = path.read_bytes()
        tree = ET.fromstring(data)
        if tree.findtext("NextMarker"):
            raise ValueError("Incomplete paginated listing; capture all pages first")
        prefix = f"conservationdrones/v01/{subset}/annotations/"
        for node in tree.findall(".//Blob/Name"):
            name = node.text or ""
            if not name.startswith(prefix):
                raise ValueError("Unexpected listing prefix")
            relative = name.removeprefix(prefix)
            if not re.fullmatch(r"\d{10}_\d{10}\.csv", relative):
                continue  # Ignore tracking-derived duplicates and other metadata.
            sequence = relative.split("_")[0]
            if sequence in sources and sources[sequence] != source:
                raise ValueError(f"Conflicting sequence source: {sequence}")
            sources[sequence] = source
        evidence.append(
            {
                "subset": subset,
                "sha256": hashlib.sha256(data).hexdigest(),
                "listing_url": "https://lilawildlife.blob.core.windows.net/lila-wildlife?"
                + urlencode(
                    {"restype": "container", "comp": "list", "prefix": prefix, "maxresults": 5000}
                ),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source": "Official BIRDSAI annotation folder membership; not a numeric-ID heuristic",
                "discovery_page": "https://lila.science/datasets/conservationdrones",
                "evidence": evidence,
                "sequence_sources": dict(sorted(sources.items())),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listings", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("data/metadata/birdsai_sequence_sources.json")
    )
    args = parser.parse_args()
    build(args.listings, args.output)
