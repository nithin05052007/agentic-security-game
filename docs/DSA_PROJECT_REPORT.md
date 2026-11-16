# Smart Wildlife Patrol Planner

Latest studio correction: CCTV/drone sightings now dispatch ground rangers to
last-known cells using BFS; only ground rangers arrest. The exact static SSE
solver allocates coverage using the number of ground rangers. The moving pursuit
is a heuristic extension, and webcam YOLO is a separate demonstration. See
[response walkthrough](walkthroughs/wildlife-response.md) for limits and evidence.


**Course:** Data Structures and Algorithms · Semester 3  
**Student name / register number / department:** Fill in before submission

## Abstract

This project demonstrates how data structures can support a wildlife-reserve
patrol planner. A grid represents the reserve, blocked cells represent obstacles,
and editable threat and animal-value scores describe locations to prioritize.
The program builds an adjacency-list graph, uses breadth-first search (BFS) to
find reachable cells, selects important targets using a heap, and assigns patrol
units using a greedy rule. A local browser interface shows the map, computed
routes, selected targets and algorithm trace. All planning executes in Python.
The scenario is synthetic and the project does not require a trained AI model.

## Problem statement and objectives

Given a grid with obstacles, a base location, a target budget and available
patrol units, select high-priority reachable cells and compute legal paths to
visit them. Demonstrate graph representation, queue operations, heap operations,
dictionary lookup and path reconstruction in one understandable application.

The target budget means the maximum number of destinations to select. It is
not a time, fuel or route-length budget. Units begin at the same base; their
routes end at their final destination rather than automatically returning home.

## Inputs and outputs

Inputs are grid dimensions, obstacle indices, base index, threat scores in
[0, 1], animal values in [1, 10], target budget, patrol-unit count and scenario
seed. These ranges define the classroom model; they are not measured detector
probabilities or ecological values.

Outputs include selected targets in priority order, per-unit routes and steps,
reachable and disconnected cell counts, the assignment trace and a downloadable
JSON plan. Each plan is also logged locally with its input and source snapshot.

## Data structures

| Structure | Implementation | Purpose |
|---|---|---|
| Grid / matrix representation | Flat Python lists with row-column conversion | Store threat and animal values |
| Adjacency list | Dictionary of cell ID to neighbour list | Represent passable movement |
| FIFO queue | `collections.deque` | BFS exploration in increasing distance |
| Parent / visited map | Python dictionary | Avoid revisits and reconstruct paths |
| Blocked-cell membership | Python set | Check obstacles while building edges |
| Priority queue | `heapq` with negative priorities | Extract highest-priority targets |
| Routes and trace | Python lists | Store ordered cell visits and explanations |

Cell IDs use `row * columns + column`. Four-neighbour movement permits up,
right, down and left; diagonal movement is excluded. Edges have equal cost.

## Algorithms

### Build an adjacency-list graph

Visit each grid cell. Skip blocked cells. For each remaining cell, add each
in-bounds, unblocked orthogonal neighbour. Store an undirected graph as neighbour
lists in both directions.

### Breadth-first search

```text
parents[start] = NONE
queue = [start]
while queue is not empty:
    current = pop_front(queue)
    for neighbour in graph[current]:
        if neighbour is not in parents:
            parents[neighbour] = current
            push_back(queue, neighbour)
```

BFS discovers vertices in layers of increasing edge distance. Since every edge
has the same cost, the first parent chain to a discovered vertex is a shortest
path. Marking a vertex when enqueued prevents repeated processing and cycles.
For path reconstruction, follow parents from destination to base and reverse
the resulting list. An unreachable target has no parent entry.

### Heap-based priority selection

```text
priority[cell] = threat[cell] * animal_value[cell]
heap = [(-priority[cell], cell) for reachable non-base cells]
heapify(heap)
repeat until budget targets selected or heap is empty:
    target = pop_min(heap)
```

Python provides a min-heap. Negating priorities makes the highest positive
priority appear first. Cell ID breaks ties deterministically. A heap supports
repeated extraction without fully sorting all candidates. Only reachable cells
enter the heap, so inaccessible locations cannot be selected.

### Greedy assignment and route construction

Process targets in heap order. For every unit, run BFS from its current endpoint
to the target. Assign the target to the unit with the shortest new leg. Ties
prefer lower accumulated distance, then lower unit index. Append the path
without duplicating its first cell.

The individual BFS legs are shortest paths. The target-order and unit-assignment
decisions are greedy, so the complete multi-unit schedule is not guaranteed to
have the smallest total length. Paths may overlap and units may revisit cells.
The demo does not model collisions, battery use or physical flight constraints.

## Complexity analysis

Let G be all grid cells, V passable vertices, E undirected edges, K selected
targets, and D patrol units. A four-neighbour grid has E = O(V).

| Operation | Time | Auxiliary space |
|---|---|---|
| Build graph from grid | O(G + E) | O(V + E) |
| Reachability BFS | O(V + E) | O(V) |
| Build heap | O(V) | O(V) |
| Extract K targets | O(K log V) | O(K) for selection |
| Route assignment | O(KD(V + E)) | O(DV) temporary candidate paths |
| Retain routes and trace | O(KV) worst-case output | O(KV) |

Total time is O(G + V + E + K log V + KD(V + E)). Total space including
stored routes/trace is O(G + V + E + (K + D)V). Dictionary/set membership is
expected O(1) under normal hashing; this is not a worst-case hash-table bound.
For fixed small K and D, the grid traversal dominates. BFS would need to be
replaced by Dijkstra's algorithm if movement edges had varying nonnegative costs.

## Architecture and source map

```text
Browser controls
    -> POST /api/plan (JSON scenario)
    -> input validation
    -> graph + BFS reachability
    -> heap target selection
    -> greedy unit assignment + BFS paths
    -> JSON response + locally saved run
    -> grid, routes and algorithm trace
```

- `src/asg/semester/planner.py`: pure DSA algorithms.
- `src/asg/semester/server.py`: localhost HTTP endpoints and logged runs.
- `src/asg/semester/index.html`: interface, map editing and route rendering.
- `scripts/run_semester_demo.py`: portable launcher.
- `configs/semester_demo.json`: default classroom scenario settings.
- `tests/unit/test_semester_demo.py`: algorithm and HTTP checks.

The frontend displays results; the heap and BFS algorithms execute on the Python
backend. No external web service, CDN, dataset or GPU is needed for this delivery.

## Testing and observed output

The dedicated course test suite passes, covering shortest paths around
obstacles, graph symmetry, heap selection against an independent full sort,
valid route edges, disconnected bases, deterministic priority ties, seeded
repeatability, invalid inputs and real localhost HTTP requests. The test log is
`outputs/verification/native-training/semester-demo-tests.xml`.

The logged default scenario and its actual computed target/route output are in
`outputs/verification/native-training/semester-demo-check.json`; the file names
its `results/semester-demo/<timestamp>/` provenance folder. Use this actual output
when discussing results. Execution time varies by computer and scenario; it is
not a benchmark against other algorithms or a wildlife-protection measurement.

## Limitations and future work

### Optional actual-detector extension

At the human's request, the local demo also supports actual YOLO inference on
recorded thermal frames using the trained, validation-selected checkpoint.
Box centres map into the grid. Human raw confidence increases a cell's threat
score; the highest animal confidence sets its value to `1 + 9 * confidence`.
Unobserved cells use explicitly assumed background threat 0.05 and animal value
1. Manually drawn obstacles remain a classroom input, not detected terrain.
These scores are uncalibrated, and detector labels may be wrong. The DSA planner
updates after each frame and draws paths over the model's annotated image.
This qualitative extension is neither a tracking system nor a real-world UAV
route planner. It needs the local trained checkpoint/data and installed detector
dependencies; those assets are not bundled in the small portable submission.
Actual output and its logged run are recorded in
`outputs/verification/native-training/semester-live-smoke.json` and the associated
JPEG `semester-yolo-output.jpg`. No research accuracy claim follows from the replay.

- Threat inputs and animal values are synthetic, not validated predictions.
- Greedy selection prioritizes scores without optimizing a travel-cost budget.
- Units may share cells; no collision scheduling or return-to-base rule exists.
- Movement is unweighted, orthogonal and static during each planning request.
- The core greedy routes do not claim an equilibrium or field readiness.

### Interactive studio extension

The forest editor adds drones, ground rangers, CCTV, animal species, manually
placed simulated poachers, water and obstacles. It invokes the existing exact
multi-LP SSE solver for static target-cell coverage and compares uniform/greedy
allocations on the same payoffs. It samples patrol destinations, then connects
them using BFS. The full routed patrol is not an equilibrium route strategy.
The multi-LP method solves one LP per candidate animal target; its cost depends
on the LP solver, beyond the heap/BFS complexity discussed above.

Explicit toy sensor footprints determine observed actors when sensor-only threat
knowledge is selected. Drones see two Manhattan cells away, rangers one, and CCTV
uses an adjustable range. This is not a physical sensing model or belief filter.
Toy moving actors follow their nearest surviving target, rather than the static
game's one rational follower. Expected utilities and animation outcomes are
therefore labelled separately. See `docs/STUDIO_GUIDE.md`.

Vision Studio also adds actual laptop webcam, local video and image inference
using the existing general COCO checkpoint, with the thermal model separately
selectable where appropriate. Camera access requires an explicit Start action;
camera images are processed locally in memory, not saved. Real people are labelled
person, never automatically poacher. No additional training was performed.

Possible extensions include weighted edges with Dijkstra, A* for larger maps,
distance-aware priority selection, return-to-base paths and dynamic obstacles.
The repository's separate research prototype contains detector and game modules;
they are not prerequisites or validated claims of this semester submission.

## Conclusion

The project connects a practical patrol-planning story to graph traversal,
priority queues, hashing and greedy decisions. Students can change the map and
inspect how these data structures affect reachable targets and computed routes.
