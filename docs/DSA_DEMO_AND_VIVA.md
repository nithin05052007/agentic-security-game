# Presentation and viva guide

## Start the project

On this Windows workspace, double-click `START_DSA_DEMO.bat`, or run:

```powershell
python scripts/run_semester_demo.py
```

If Python is not on PATH, use the existing environment:

```powershell
.\venv\Scripts\python.exe scripts\run_semester_demo.py
```

Open **http://127.0.0.1:8765** and keep the terminal open. The default course demo
needs only Python's standard library; do not install the research requirements
or wait for model training. Stop with Ctrl+C. For a port conflict:

```powershell
python scripts/run_semester_demo.py --port 8766
```

Then open http://127.0.0.1:8766. If browser access is unavailable, run
`python scripts/run_semester_demo.py --check` to print and log the actual plan.

Run portable correctness checks with `python scripts/check_semester_demo.py`.
The separate pytest suite includes HTTP integration checks and requires pytest
only when you choose to run that extended test suite.

## Short live presentation

For actual detector output in this workspace, launch `START_YOLO_DEMO.bat` and
press **Play YOLO replay**. **Pause** stops playback; **Next frame** processes one
frame. Select another local sequence or change the confidence threshold to show
how detections affect the DSA plan. The same output image contains YOLO boxes
and computed paths. This uses sampled recorded thermal frames, not a live camera.
Predictions can be incorrect; paths are image-grid illustrations, not GPS routes.
No extra training is required. This optional mode needs the existing trained
checkpoint, dataset and detector environment, while manual DSA mode stays portable.


1. **Introduce the problem.** “We need to choose important reserve locations and
   route patrol units around obstacles. This is a synthetic DSA simulation.”
2. **Generate the plan.** Explain the map as a graph. Show reachable cells,
   priority ranking and the coloured patrol routes.
3. **Explain the heap.** “Priority is animal value times the threat input. We use
   a min-heap with negative priorities to extract the most important targets.”
4. **Explain BFS.** “A queue visits neighbours level by level. Because each move
   costs one step, BFS returns a shortest path between the chosen stops.”
5. **Change an obstacle.** Choose “Toggle obstacle,” block an open cell on a
   route, and generate again. Show that the route avoids it. The base cannot be
   blocked; a disconnected base produces no reachable target.
6. **Change a priority.** Switch to “Inspect / edit cell,” select a reachable
   unblocked cell, increase threat and animal value, apply and generate again.
   Show the changed ranking. Do not promise that a blocked cell will be selected.
7. **Show the trace and export.** Expand the trace, show a concrete parent-derived
   path, then download the plan JSON.
8. **State the limitation.** “Each BFS leg is shortest, but the greedy full
   schedule is not globally optimal. We do not model real UAV flight.”

## Viva answers

**Why BFS instead of DFS?** BFS finds a minimum-edge path in an unweighted graph.
DFS explores deeply and does not generally return a shortest path.

**Why `deque` instead of removing the first element of a list?** A deque supports
constant-time removal from the front. List `pop(0)` shifts remaining elements.

**Why an adjacency list?** A grid graph is sparse. Each vertex has at most four
neighbours, so storing neighbours avoids a full V-by-V adjacency matrix.

**Why a dictionary for parents?** It gives expected constant-time visited checks
and stores the predecessor needed to reconstruct a path. Membership also prevents
enqueuing a cell multiple times.

**Why a heap?** We need repeated best-item extraction. `heapify` is O(V), and
extracting K items costs O(K log V). Sorting all candidates costs O(V log V).
For a tiny grid either works; the project demonstrates priority-queue operations.

**Why negative priorities?** Python's `heapq` is a min-heap. The smallest negative
number corresponds to the largest positive priority.

**What if two priorities are equal?** Heap tuples use cell ID as a deterministic
tie break. Route assignment ties use accumulated distance and then unit index.

**Is the greedy algorithm optimal?** It selects the top K reachable scores, but
does not optimize total route length. The assignment heuristic can miss a better
overall combination. Only the individual BFS path legs have a shortest-path guarantee.

**What happens when a target is unreachable?** Reachability is computed from the
base first. Unreachable targets never enter the selection heap.

**Does “budget” mean distance or number of drones?** It is the maximum number of
target destinations. Patrol-unit count is a separate input. Route length is an output.

**Where is the AI model?** The course demo intentionally uses explicit synthetic
inputs so the DSA work can be shown without a model or GPU. Separate research
modules exist in the repository, but this submission makes no AI accuracy claim.

**What is the main complexity?** With K targets and D units, routing runs at most
KD BFS traversals: O(KD(V + E)). A grid has E = O(V). Include graph construction,
heap selection and output storage as detailed in the report.

**What would you improve?** Add weighted travel costs with Dijkstra, include
travel cost in selection, return units to base, and coordinate collision-free routes.

## Suggested slides

- Title and problem statement.
- Grid representation and data structures.
- BFS and heap pseudocode.
- Live demonstration or a screenshot from the actual running demo.
- Complexity, tests and limitations.

## Submission checklist

- Fill your own name, register number, department and course details in the report.
- Include the launcher, default config and the `src/asg/semester` source files.
- Include `src/asg/utils/provenance.py` and its package init for logged runs.
- Include the report, this guide, the test source and a real sample result.
- Do not upload the virtual environments, raw datasets, model weights or old
  research results as part of the small course submission.
- Explain the algorithms in your own words and follow your institution's rules
  on acknowledging assistance.
