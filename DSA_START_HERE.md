# Semester 3 DSA project — start here

Latest correction: CCTV/drone sightings now trigger ground-ranger BFS interception.
Only rangers arrest; Stackelberg coverage counts ground units. See
[response walkthrough](docs/walkthroughs/wildlife-response.md).


**Project:** Smart Wildlife Patrol Planner.

**Upgraded studio:** use **START_YOLO_DEMO.bat** for the complete local workspace:
editable forest, drones/rangers/CCTV, security-game comparison, route animation,
webcam YOLO, thermal replay and your own videos/images.
Read [STUDIO_GUIDE.md](docs/STUDIO_GUIDE.md) for the controls and model choices.

1. Double-click **START_YOLO_DEMO.bat** for the complete workspace in this folder.
2. Open **http://127.0.0.1:8765**.
3. In **Forest sandbox**, paint objects and press **Compute patrol plan**.
4. In **Vision studio**, choose webcam, thermal replay, local video or image.
5. The original manual grid is under **Algorithm lab**. For that portable mode,
   `python scripts/run_semester_demo.py` remains available.

The original heap/BFS lab needs only Python's standard library. The forest's
exact SSE uses NumPy/SciPy; actual YOLO modes use existing detector dependencies
and local model/data assets.

**Actual YOLO + paths (available in this workspace):** double-click
`START_YOLO_DEMO.bat`, or run
`venv-gpu/Scripts/python.exe scripts/run_semester_demo.py --live`.
Close an existing DSA-only server first if it is using the same port. Open the
same page and press **Play YOLO replay**. It processes local thermal frames,
shows real model boxes/raw confidence scores, and overlays computed paths.
The optional mode needs the existing detector environment, local checkpoint and
dataset; these large assets are not included in the small submission ZIP.

Run the included portable checks with `python scripts/check_semester_demo.py`.
To inspect a plan in the terminal, use `python scripts/run_semester_demo.py --check`.

- [Project report](docs/DSA_PROJECT_REPORT.md)
- [Presentation script, viva answers and submission checklist](docs/DSA_DEMO_AND_VIVA.md)
- [Scope and implementation plan](docs/SEMESTER_SCOPE.md)
- [Algorithm source](src/asg/semester/planner.py)
- [Test source](tests/unit/test_semester_demo.py)

The DSA concepts are adjacency lists, BFS queues, dictionaries/sets, heap priority
queues and greedy assignment. The inputs are synthetic classroom scenarios.
The course demo does not claim optimal full routes or validated AI predictions.
The older research roadmap is deferred and its recurring automation is removed.
