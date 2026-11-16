# Semester DSA scope — supersedes the research roadmap for this delivery

The human changed the goal on 2026-10-25: a semester-three DSA project, with one
hour available. Further research validation, calibration fitting, model training,
large experiment sweeps, publication work and the recurring research automation
are out of scope. Prior artifacts remain preserved. The research continuation
automation was deleted so it cannot resume the old roadmap.

## Implementation plan

Deliver a small, self-contained **Smart Wildlife Patrol Planner** using the same
anti-poaching theme. A browser demo runs from Python's standard library, without
GPU, dataset downloads, model weights, Streamlit or package installation.

- Represent a reserve as a grid matrix and an adjacency-list graph.
- Use BFS with a queue and parent dictionary for reachability and shortest paths.
- Use a heap priority queue to choose the highest-priority reachable targets.
- Assign targets to patrol units using a documented nearest-unit greedy rule.
- Show editable obstacles/threat/animal values, selected targets, routes and a
  step-by-step DSA trace. Inputs are synthetic classroom scenarios, clearly labelled.
- Include unit tests, a logged sample run, a written project report, complexity
  analysis, viva questions and a short demonstration script.

This course demo is a greedy DSA planner. It does not claim Stackelberg optimality,
optimal multi-agent routing, accurate poacher predictions or real-world UAV safety.
The existing research solvers and detector code remain available separately.

## Human-requested live-output extension

## Human-requested interactive studio extension

Add a polished forest sandbox and a vision workspace. Users paint animal species,
simulated poachers, patrol starts and blocked terrain; compare exact SSE, greedy
and uniform coverage; inspect a randomized coverage realization and BFS routes;
then step or animate the explicitly synthetic scenario. Keep static game expected
utilities distinct from path animation and toy capture outcomes.

Vision sources: recorded thermal replay, browser laptop webcam, a user-selected
local video, and a user-selected image. Use the existing local COCO checkpoint
for ordinary camera/video images and the existing thermal-trained checkpoint for
thermal frames. No downloads or training. Camera access starts only when the user
presses its control and grants browser permission; release tracks on stop/source
change. Camera images stay in memory and are sent only to localhost for inference.
Do not classify a real detected person as a poacher. Model choices and input
limitations must be visible. Preserve manual DSA mode and prior artifacts.

The human subsequently requested live YOLO predictions alongside path planning.
Add optional on-demand inference/replay of existing local thermal frames, using
the already trained checkpoint. Show raw boxes/scores and recomputed DSA paths
on the same frame and grid. Do not train, download data or imply physical drone
navigation. Manual standard-library mode must remain available. Optional replay
depends on the existing detector environment and assets; sampled recorded frames
are labelled as replay rather than a live camera.

Completion means the course demo launches, its important algorithms pass tests,
the walkthrough instructions work, and the submission material explains exactly
what the student can demonstrate. Original research phase acceptance is deferred.
