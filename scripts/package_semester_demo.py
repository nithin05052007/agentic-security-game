"""Create a small allowlisted semester submission without datasets or environments."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / "submission"
    output.mkdir(exist_ok=True)
    sample = subprocess.run(
        [sys.executable, "-S", str(root / "scripts/run_semester_demo.py"), "--check"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(sample.stdout)
    run = root / plan["run_directory"]
    files = [
        "DSA_START_HERE.md",
        "START_DSA_DEMO.bat",
        "configs/semester_demo.json",
        "configs/semester_live.json",
        "START_YOLO_DEMO.bat",
        "src/asg/__init__.py",
        "src/asg/utils/__init__.py",
        "src/asg/utils/provenance.py",
        "scripts/run_semester_demo.py",
        "scripts/check_semester_demo.py",
        "docs/DSA_PROJECT_REPORT.md",
        "docs/DSA_DEMO_AND_VIVA.md",
        "docs/SEMESTER_SCOPE.md",
        "docs/STUDIO_GUIDE.md",
        "docs/walkthroughs/wildlife-studio.md",
        "docs/walkthroughs/wildlife-response.md",
        "docs/walkthroughs/advanced-response.md",
        "outputs/verification/native-training/advanced-response-suite.xml",
        "outputs/verification/native-training/advanced-response-smoke.json",
        "outputs/verification/native-training/advanced-response-studio.png",
        "outputs/verification/native-training/response-full-suite.xml",
        "outputs/verification/native-training/response-smoke.json",
        "outputs/verification/native-training/response-studio.png",
        "requirements/semester-demo.txt",
        "tests/unit/test_semester_demo.py",
        "tests/unit/test_semester_live.py",
        "tests/unit/test_semester_studio.py",
        "outputs/verification/native-training/studio-full-suite.xml",
        "outputs/verification/native-training/studio-final-smoke.json",
        "outputs/verification/native-training/studio-forest.png",
        "outputs/verification/native-training/semester-live-smoke.json",
        "outputs/verification/native-training/semester-yolo-output.jpg",
        "outputs/verification/native-training/semester-live-tests.xml",
        "outputs/verification/native-training/semester-live-full-suite.xml",
        "outputs/verification/native-training/semester-demo-tests.xml",
        "outputs/verification/native-training/semester-full-suite.xml",
        "outputs/verification/native-training/semester-portable-tests.log",
        "outputs/verification/native-training/semester-demo.png",
        "docs/walkthroughs/semester-dsa.md",
    ]
    files.extend(
        path.relative_to(root).as_posix()
        for path in sorted((root / "src/asg/semester").glob("*.py"))
    )
    for pattern in ("*.html", "*.js", "*.css"):
        files.extend(
            path.relative_to(root).as_posix()
            for path in sorted((root / "src/asg/semester").glob(pattern))
        )
    files.extend(
        path.relative_to(root).as_posix() for path in sorted((root / "src/asg/game").glob("*.py"))
    )
    files.extend(
        path.relative_to(root).as_posix() for path in sorted(run.iterdir()) if path.is_file()
    )
    archive = output / f"Smart_Wildlife_Patrol_DSA_{stamp}.zip"
    manifest = {}
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
        for name in files:
            path = root / name
            data = path.read_bytes()
            bundle.writestr(name, data)
            manifest[name] = hashlib.sha256(data).hexdigest()
        bundle.writestr("SAMPLE_RUN.json", json.dumps(plan, indent=2) + "\n")
        bundle.writestr("SUBMISSION_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
        bundle.writestr("README.md", (root / "DSA_START_HERE.md").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "archive": str(archive),
                "bytes": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "sample_run": plan["run_directory"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
