"""Grid graphs, BFS and heap-based patrol planning for the semester DSA scope."""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from typing import Any


def make_scenario(config: dict[str, Any]) -> dict[str, Any]:
    """Generate a seeded synthetic classroom grid (SEMESTER_SCOPE).

    Args:
        config: Grid dimensions, scenario seed, budget, base and unit count.

    Returns:
        JSON-compatible synthetic inputs, not measured wildlife data.
    """
    rows, cols = config["rows"], config["cols"]
    rng = random.Random(config["seed"])
    count = rows * cols
    scenario = dict(config)
    scenario.update(
        threat=[round(rng.uniform(0.05, 0.95), 2) for _ in range(count)],
        animal_value=[rng.randint(1, 10) for _ in range(count)],
        obstacles=[cell for cell in range(count) if cell != config["base"] and rng.random() < 0.13],
        scope="Synthetic classroom scenario; threat is an input score, not a measured probability",
    )
    return scenario


def validate_scenario(scenario: dict[str, Any]) -> None:
    """Validate bounded classroom inputs before building a graph.

    Args:
        scenario: The JSON-compatible input grid and patrol parameters.

    Raises:
        ValueError: If dimensions, scores or cell indices are invalid.
    """
    for key, low, high in (
        ("rows", 2, 20),
        ("cols", 2, 20),
        ("budget", 1, 15),
        ("patrol_units", 1, 4),
    ):
        value = scenario.get(key)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}")
    count = scenario["rows"] * scenario["cols"]
    if type(scenario.get("base")) is not int or not 0 <= scenario["base"] < count:
        raise ValueError("Base must be a valid cell index")
    obstacles = scenario.get("obstacles")
    if not isinstance(obstacles, list) or any(
        type(cell) is not int or not 0 <= cell < count for cell in obstacles
    ):
        raise ValueError("Obstacles must be a list of valid cell indices")
    if scenario["base"] in obstacles:
        raise ValueError("The base cannot be blocked")
    for key, score_low, score_high in (("threat", 0.0, 1.0), ("animal_value", 1.0, 10.0)):
        values = scenario.get(key)
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"{key} must contain one value per cell")
        if any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not score_low <= value <= score_high
            for value in values
        ):
            raise ValueError(f"{key} contains an invalid value")


def build_graph(rows: int, cols: int, obstacles: set[int]) -> dict[int, list[int]]:
    """Build a four-neighbour, unweighted adjacency list (SEMESTER_SCOPE).

    Args:
        rows: Grid row count.
        cols: Grid column count.
        obstacles: Blocked cell IDs.

    Returns:
        Passable cell IDs mapped to their passable neighbours.
    """
    graph = {}
    for cell in range(rows * cols):
        if cell in obstacles:
            continue
        row, col = divmod(cell, cols)
        neighbours = []
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = row + dr, col + dc
            target = nr * cols + nc
            if 0 <= nr < rows and 0 <= nc < cols and target not in obstacles:
                neighbours.append(target)
        graph[cell] = neighbours
    return graph


def bfs_parents(graph: dict[int, list[int]], start: int) -> dict[int, int | None]:
    """Traverse in FIFO order; the parent dictionary is also the visited set.

    Args:
        graph: Unweighted adjacency list.
        start: Starting vertex.

    Returns:
        One shortest-path predecessor per reachable vertex, including start.
    """
    if start not in graph:
        return {}
    parents: dict[int, int | None] = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for neighbour in graph[cell]:
            if neighbour not in parents:
                parents[neighbour] = cell
                queue.append(neighbour)
    return parents


def reconstruct_path(parents: dict[int, int | None], target: int) -> list[int]:
    """Follow BFS parents backwards and reverse the path.

    Args:
        parents: Dictionary returned by BFS.
        target: Destination cell.

    Returns:
        Inclusive shortest path, or an empty list if unreachable.
    """
    if target not in parents:
        return []
    path = []
    current: int | None = target
    while current is not None:
        path.append(current)
        current = parents[current]
    return path[::-1]


def plan_patrol(scenario: dict[str, Any]) -> dict[str, Any]:
    """Choose reachable priorities by heap, then route with BFS and greedy assignment.

    Priority is animal value times the input threat score. This is a classroom
    heuristic, not an equilibrium solver or global vehicle-routing optimum.

    Args:
        scenario: Validated or untrusted classroom inputs.

    Returns:
        Selected cells, priority trace, per-unit routes and graph statistics.
    """
    validate_scenario(scenario)
    rows, cols, base = scenario["rows"], scenario["cols"], scenario["base"]
    graph = build_graph(rows, cols, set(scenario["obstacles"]))
    reachable = bfs_parents(graph, base)
    heap = [
        (-scenario["threat"][cell] * scenario["animal_value"][cell], cell)
        for cell in reachable
        if cell != base
    ]
    heapq.heapify(heap)
    selected: list[dict[str, Any]] = []
    while heap and len(selected) < scenario["budget"]:
        negative_priority, cell = heapq.heappop(heap)
        selected.append(
            {
                "cell": cell,
                "row": cell // cols,
                "col": cell % cols,
                "priority": round(-negative_priority, 6),
            }
        )
    units: list[dict[str, Any]] = [
        {"unit": index + 1, "route": [base], "targets": [], "distance": 0}
        for index in range(scenario["patrol_units"])
    ]
    trace = []
    for target in selected:
        candidates = []
        for index, unit in enumerate(units):
            path = reconstruct_path(bfs_parents(graph, unit["route"][-1]), target["cell"])
            candidates.append((len(path) - 1, unit["distance"], index, path))
        steps, _, index, path = min(candidates)
        unit = units[index]
        unit["route"].extend(path[1:])
        unit["targets"].append(target["cell"])
        unit["distance"] += steps
        trace.append(
            {
                "target": target["cell"],
                "priority": target["priority"],
                "assigned_unit": index + 1,
                "steps": steps,
                "path": path,
            }
        )
    return {
        "algorithm": "Heap priority selection + BFS shortest paths + nearest-unit greedy assignment",
        "scope": "Synthetic DSA classroom demo; no real-world protection or optimal-route claim",
        "selected": selected,
        "units": units,
        "trace": trace,
        "graph": {
            "vertices": len(graph),
            "edges": sum(map(len, graph.values())) // 2,
            "reachable": len(reachable),
            "unreachable": len(graph) - len(reachable),
        },
        "total_steps": sum(unit["distance"] for unit in units),
        "selected_priority_sum": round(sum(target["priority"] for target in selected), 6),
        "budget_used": len(selected),
    }
