"""Check local Markdown links without needing a documentation service.

This catches missing repository files referenced by the README and docs. It does
not validate external URLs or heading fragments.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\((<[^>]+>|[^)\s]+)(?:\s+[^)]*)?\)")
FENCE = re.compile(r"^\s*(```+|~~~+)")


def markdown_files() -> list[Path]:
    """Return tracked-scope Markdown candidates under the repository root."""
    return sorted({*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md")})


def check_links() -> list[str]:
    """Return descriptions of broken local Markdown file links."""
    failures: list[str] = []
    for markdown_path in markdown_files():
        in_fence = False
        fence_marker = ""
        for line_number, line in enumerate(
            markdown_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            fence_match = FENCE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_marker = marker[0]
                elif marker[0] == fence_marker:
                    in_fence = False
                continue
            if in_fence:
                continue

            for match in LINK.finditer(line):
                destination = match.group(1).strip("<>")
                if destination.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                local_path = unquote(destination.split("#", 1)[0].split("?", 1)[0])
                if not local_path:
                    continue
                resolved = (markdown_path.parent / local_path).resolve()
                if not resolved.exists():
                    relative_source = markdown_path.relative_to(ROOT)
                    failures.append(
                        f"{relative_source}:{line_number}: missing local link {destination!r}"
                    )
    return failures


def main() -> int:
    """Print local-link diagnostics and return a process status."""
    failures = check_links()
    if failures:
        print("Broken local Markdown links:", file=sys.stderr)
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"Checked local Markdown links in {len(markdown_files())} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
