"""Editable synthetic forest, static security game and explicitly toy movement."""

from __future__ import annotations

import bisect
import random
import time
from typing import Any

from asg.semester.planner import bfs_parents, build_graph, reconstruct_path


def default_forest() -> dict[str, Any]:
    """Return a clearly synthetic, editable classroom scenario."""
    return {
        "rows": 10,
        "cols": 10,
        "seed": 17,
        "round": 0,
        "strategy": "sse",
        "animals": [
            {"cell": 24, "species": "elephant", "value": 10},
            {"cell": 47, "species": "deer", "value": 6},
            {"cell": 72, "species": "lion", "value": 8},
            {"cell": 86, "species": "giraffe", "value": 7},
        ],
        "poachers": [{"cell": 19, "status": "active"}, {"cell": 91, "status": "active"}],
        "rangers": [0, 90],
        "patrol_types": {"0": "drone", "90": "ranger"},
        "cameras": [18, 77],
        "camera_range": 2,
        "threat_knowledge": "sensors",
        "poacher_move_every": 3,
        "intercept_horizon": 6,
        "track_memory": 8,
        "water": [38, 39, 48, 49],
        "obstacles": [13, 23, 33, 53, 63, 66, 67, 38, 39, 48, 49],
        "capture_penalty": 2.0,
        "protection_gain": 1.0,
    }


def validate_forest(state: dict[str, Any]) -> dict[int, list[int]]:
    """Validate bounded editor objects and return their passable graph.

    Args:
        state: Synthetic editor scene.

    Returns:
        Adjacency list suitable for BFS and route animation.
    """
    rows, cols = state.get("rows"), state.get("cols")
    if type(rows) is not int or type(cols) is not int or not 4 <= rows <= 16 or not 4 <= cols <= 16:
        raise ValueError("Forest dimensions must be integers from 4 to 16")
    count = rows * cols
    for name, low, high, default in (("intercept_horizon", 0, 12, 6), ("track_memory", 1, 30, 8)):
        if type(state.get(name, default)) is not int or not low <= state.get(name, default) <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}")
    if (
        type(state.get("poacher_move_every", 3)) is not int
        or not 1 <= state.get("poacher_move_every", 3) <= 5
    ):
        raise ValueError("Poacher movement interval must be from one to five ticks")
    for key in ("seed", "round"):
        if type(state.get(key)) is not int or not 0 <= state[key] < 2**32:
            raise ValueError(f"Invalid {key}")
    if state.get("strategy") not in {"sse", "greedy", "uniform"}:
        raise ValueError("Choose SSE, greedy or uniform strategy")

    def cells(values: Any, maximum: int, *, unique: bool = True) -> list[int]:
        if (
            not isinstance(values, list)
            or len(values) > maximum
            or any(type(cell) is not int or not 0 <= cell < count for cell in values)
        ):
            raise ValueError("Invalid or excessive forest cell indices")
        if unique and len(values) != len(set(values)):
            raise ValueError("Duplicate forest cells are not allowed")
        return values

    obstacles = cells(state.get("obstacles"), count)
    starts = cells(state.get("rangers"), 4)
    if not starts:
        raise ValueError("Place at least one patrol start")
    animals = state.get("animals")
    poachers = state.get("poachers")
    if (
        not isinstance(animals, list)
        or len(animals) > 30
        or not isinstance(poachers, list)
        or len(poachers) > 8
    ):
        raise ValueError("Use at most 30 animal targets and 8 simulated poachers")
    animal_cells = cells([item["cell"] for item in animals], 30)
    actor_cells = cells([item["cell"] for item in poachers], 8, unique=False)
    camera_cells = cells(state.get("cameras", []), 16)
    water = cells(state.get("water", []), count)
    if not set(water).issubset(obstacles):
        raise ValueError("Water cells must also be blocked terrain")
    if set(obstacles) & set(camera_cells):
        raise ValueError("Place CCTV cameras on passable cells")
    if type(state.get("camera_range", 2)) is not int or not 1 <= state.get("camera_range", 2) <= 4:
        raise ValueError("CCTV range must be from one to four cells")
    if state.get("threat_knowledge", "full") not in {"full", "sensors"}:
        raise ValueError("Choose full-information or sensor-observed threats")
    kinds = state.get("patrol_types", {})
    if not isinstance(kinds, dict) or any(
        value not in {"drone", "ranger"} for value in kinds.values()
    ):
        raise ValueError("Patrol units must be drones or ground rangers")
    for item in animals:
        if (
            item.get("species") not in {"elephant", "deer", "lion", "giraffe", "zebra"}
            or type(item.get("value")) not in (int, float)
            or not 1 <= item["value"] <= 10
        ):
            raise ValueError("Invalid species or animal value")
    if set(obstacles) & set(starts + animal_cells + actor_cells):
        raise ValueError("Move objects off blocked cells")
    for key in ("capture_penalty", "protection_gain"):
        if type(state.get(key)) not in (int, float) or not 0.1 <= state[key] <= 10:
            raise ValueError("Game gain/penalty must be between 0.1 and 10")
    graph = build_graph(rows, cols, set(obstacles))
    reachable = bfs_parents(graph, starts[0])
    if any(cell not in reachable for cell in starts):
        raise ValueError("A patrol start is isolated; clear a path between starts")
    return graph


def sensor_visibility(state: dict[str, Any], positions: list[int]) -> set[int]:
    """Return a transparent toy Manhattan sensor footprint on the image grid.

    Args:
        state: Scene with CCTV positions/range and patrol types.
        positions: Current positions in the same order as patrol starts.

    Returns:
        Grid cells seen by CCTV (configured radius), drones (two), or rangers (one).
    """
    cols = state["cols"]
    sensors = [(cell, state.get("camera_range", 2)) for cell in state.get("cameras", [])]
    for start, current in zip(state["rangers"], positions, strict=True):
        sensors.append(
            (current, 2 if state.get("patrol_types", {}).get(str(start)) == "drone" else 1)
        )
    return {
        cell
        for cell in range(state["rows"] * cols)
        if any(
            abs(cell // cols - origin // cols) + abs(cell % cols - origin % cols) <= radius
            for origin, radius in sensors
        )
    }


def _utilities(
    coverage: list[float], values: list[float], threat: list[float], penalty: float, gain: float
) -> tuple[float, float, int]:
    attacker = [
        value * (0.1 + 0.9 * belief) * (1 - x) - penalty * x
        for x, value, belief in zip(coverage, values, threat, strict=True)
    ]
    defender = [value * ((gain + 1) * x - 1) for x, value in zip(coverage, values, strict=True)]
    best = max(attacker)
    attacked = max(
        (index for index, utility in enumerate(attacker) if utility >= best - 1e-8),
        key=lambda index: (defender[index], -index),
    )
    return defender[attacked], attacker[attacked], attacked


def plan_forest(state: dict[str, Any]) -> dict[str, Any]:
    """Compare static game allocations, sample one realization and route it by BFS.

    Implements SPEC §7 for static cell coverage only. Travel paths and toy capture
    animation are separate illustrations and do not inherit equilibrium guarantees.

    Args:
        state: User-edited synthetic scene and chosen strategy.

    Returns:
        Coverage, same-game expected utilities, sampled destinations and routes.
    """
    started = time.perf_counter()
    graph = validate_forest(state)
    reachable = bfs_parents(graph, state["rangers"][0])
    targets = [
        animal
        for animal in state["animals"]
        if not animal.get("lost") and animal["cell"] in reachable
    ]
    if not targets:
        raise ValueError("Place at least one reachable animal target before planning")
    ground_units = [
        index
        for index, cell in enumerate(state["rangers"])
        if state.get("patrol_types", {}).get(str(cell), "ranger") == "ranger"
    ]
    n, resources = len(targets), min(len(ground_units), len(targets))
    values = [animal["value"] / 10 for animal in targets]
    threats = []
    visible = sensor_visibility(state, state.get("unit_positions", state["rangers"]))
    for animal in targets:
        ar, ac = divmod(animal["cell"], state["cols"])
        distance = min(
            (
                abs(ar - location // state["cols"]) + abs(ac - location % state["cols"])
                for actor in state["poachers"]
                for location in [
                    actor["cell"]
                    if actor["cell"] in visible or state.get("threat_knowledge") == "full"
                    else actor.get("last_seen_cell")
                ]
                if actor.get("status", "active") == "active" and location is not None
            ),
            default=20,
        )
        threats.append(max(0.05, 1 / (1 + distance)))
    order = sorted(range(n), key=lambda index: (-values[index] * threats[index], index))
    allocations = {
        "uniform": [resources / n] * n,
        "greedy": [float(index in order[:resources]) for index in range(n)],
    }
    sse_error = None
    try:
        import numpy as np

        from asg.game.payoffs import build_payoffs_from_perception
        from asg.game.sse_lp import solve_sse_lp

        game = build_payoffs_from_perception(
            np.array(values),
            np.array(threats),
            c_pen=state["capture_penalty"],
            g_gain=state["protection_gain"],
        )
        solved = solve_sse_lp(game, float(resources))
        if not solved.is_feasible:
            raise ValueError("Static security game was infeasible")
        allocations["sse"] = solved.coverage.tolist()
    except ImportError:
        sse_error = (
            "SSE needs the existing NumPy/SciPy environment; greedy and uniform remain available"
        )
    strategy = state["strategy"]
    if strategy not in allocations:
        raise ValueError(sse_error or "Strategy is unavailable")
    comparison = []
    for name, coverage in allocations.items():
        du, au, attacked = _utilities(
            coverage, values, threats, state["capture_penalty"], state["protection_gain"]
        )
        comparison.append(
            {
                "strategy": name,
                "defender_utility": du,
                "attacker_utility": au,
                "attacked_cell": targets[attacked]["cell"],
            }
        )
    coverage = allocations[strategy]
    cumulative, total = [], 0.0
    for value in coverage:
        total += value
        cumulative.append(total)
    rng = random.Random(state["seed"] + state["round"])
    tooth = rng.random()
    selected = []
    while tooth < total - 1e-8:
        selected.append(min(n - 1, bisect.bisect_right(cumulative, tooth)))
        tooth += 1
    units: list[dict[str, Any]] = [
        {
            "unit": index + 1,
            "route": [cell],
            "targets": [],
            "kind": state.get("patrol_types", {}).get(str(cell), "ranger"),
        }
        for index, cell in enumerate(state["rangers"])
    ]
    for index in selected:
        destination = targets[index]["cell"]
        choices = []
        for unit_index, unit in enumerate(units):
            if unit_index not in ground_units:
                continue
            path = reconstruct_path(bfs_parents(graph, unit["route"][-1]), destination)
            choices.append((len(path) - 1, len(unit["route"]), unit_index, path))
        _, _, unit_index, path = min(choices)
        units[unit_index]["route"].extend(path[1:])
        units[unit_index]["targets"].append(destination)
    for unit in units:
        if unit["kind"] == "drone":
            unit["targets"] = [animal["cell"] for animal in targets]
    selected_metrics = next(item for item in comparison if item["strategy"] == strategy)
    return {
        "kind": "forest",
        "strategy": strategy,
        "coverage": [
            {**animal, "coverage": coverage[index], "threat": threats[index]}
            for index, animal in enumerate(targets)
        ],
        "sampled_cells": [targets[index]["cell"] for index in selected],
        "units": units,
        "comparison": comparison,
        "attacked_cell": selected_metrics["attacked_cell"],
        "defender_utility": selected_metrics["defender_utility"],
        "attacker_utility": selected_metrics["attacker_utility"],
        "total_steps": sum(len(unit["route"]) - 1 for unit in units),
        "resources": resources,
        "warnings": []
        if ground_units
        else [
            "No ground ranger: sensors can detect and drones can track, but no arrests are possible."
        ],
        "unreachable_targets": sum(not animal.get("lost") for animal in state["animals"]) - n,
        "planning_ms": (time.perf_counter() - started) * 1000,
        "scope": "Static one-target rational-attacker game; sampled patrol routes and multi-actor animation are separate toy illustrations",
        "sse_error": sse_error,
    }


def step_forest(request: dict[str, Any]) -> dict[str, Any]:
    """Advance sensor reports, reactive ranger dispatch and simulated interception.

    Args:
        request: Scene, previously computed route plan, and tick index.

    Returns:
        Updated actors and animals, patrol positions and human-readable events.
    """
    from asg.semester.response import advance_response

    graph = validate_forest(request["state"])
    return advance_response(request["state"], request["plan"], request.get("tick", 0), graph)
