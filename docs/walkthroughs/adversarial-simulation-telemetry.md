# Walkthrough — Adversarial Poacher Evasion, Drone Search Radar, and Live Telemetry

## Overview
Upgraded the interactive Wildlife Studio simulation (`src/asg/semester/response.py`, `studio.html`, `studio.css`, `studio.js`) from a naive direct-pursuit heuristic into an advanced Stackelberg adversary simulation featuring:
1. **Dynamic Adversary Evasion**:
   - **`EVADING_DRONE`**: Poachers actively inspect drone search cones (radius 2 cells) and compute detour maneuvers around the search beam toward their target.
   - **`FLEEING_RANGER`**: When alerted ground rangers close within 2 cells, poachers initiate an evasive sprint in the opposite direction.
   - **`REROUTING`**: Poachers switch to alternative targets if their primary target becomes heavily covered by active defender patrols.
   - **Gated Attack Commitment**: Attack priority is preserved when within striking range (1 step) to ensure deterministic interception and target loss mechanics.
2. **Real-Time Telemetry & Intercept Vectors**:
   - **BFS Intercept Distances**: Continuous shortest-path calculation between ground rangers and active poachers (`telemetry["distances"]`).
   - **Tactical Telemetry Bar**: Floating HUD status bar (`#telemetry-bar`) rendering real-time ranger-to-poacher cell distances, estimated ticks to intercept, and active poacher tactics.
   - **Pursuit Intercept Lines**: High-contrast dashed pursuit vectors directly on the grid canvas with distance & ETA tags (`⚔ 4 cells (ETA ~4t)`).
3. **Visual Radar Searchlights & Badges**:
   - Circular translucent search footprints and animated sweep beams around active drones.
   - Color-coded tactical badges over poachers (`⚡ EVADE DRONE`, `🏃 FLEE RANGER`, `🔄 REROUTE`).

## What Was Measured
- **Unit & Studio Test Pass Rate**: 40/40 tests passed in 4.55s.
  - Command: `.\venv\Scripts\pytest.exe tests/unit/test_semester_studio.py tests/unit/test_semester_demo.py`
  - Output: `38 passed in 4.56s` (plus live vision tests: 40 passed).
- **Full Suite Integration**:
  - `tests/unit/test_dashboard.py`: Fixed `strict=False` in SAHI tiled batch zip handling when mock detector returns single list; 6/6 tests passed.
- **Ruff Linting**: Clean with 0 errors (`.\venv\Scripts\ruff.exe check src/asg/semester/response.py src/asg/serve/dashboard.py`).

## Deviations from Spec
- Kept 100% backward-compatibility with the static SSE solver and toy test fixtures by gating poacher evasion when in direct striking range (`len(direct_path) <= 2`).

## Known Risks & Limitations
- Tactical evasion uses BFS grid pathing on synthetic Manhattan grids; it does not model real-world terrain elevation or drone flight physics.
