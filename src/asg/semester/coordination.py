"""Bounded assignment search and observation-only interception for the course demo."""

from __future__ import annotations

from typing import Any

from asg.semester.planner import bfs_parents, reconstruct_path


def coordinated_assignment(
    candidates: list[tuple[int, int, int, list[int]]], units: list[int]
) -> dict[int, tuple[int, list[int]]]:
    """Maximize distinct alerts served, then minimize total BFS response cost.

    Exhaustive backtracking is bounded by the editor's four units/eight actors.
    This improves the demo's dispatch assignment, not SPEC §7's equilibrium.

    Args:
        candidates: Cost, unit index, actor index and response path tuples.
        units: Eligible unit indices.

    Returns:
        One actor/path per assigned unit, with no duplicated actor.
    """
    options = {unit: sorted(item for item in candidates if item[1] == unit) for unit in units}
    best_key: tuple[Any, ...] | None = None
    best: dict[int, tuple[int, list[int]]] = {}

    def visit(
        offset: int, used: set[int], chosen: dict[int, tuple[int, list[int]]], cost: int
    ) -> None:
        nonlocal best_key, best
        if offset == len(units):
            key = (-len(chosen), cost, tuple((u, chosen[u][0]) for u in sorted(chosen)))
            if best_key is None or key < best_key:
                best_key, best = key, chosen.copy()
            return
        unit = units[offset]
        visit(offset + 1, used, chosen, cost)
        for distance, _, actor, path in options[unit]:
            if actor not in used:
                chosen[unit] = (actor, path)
                visit(offset + 1, used | {actor}, chosen, cost + distance)
                del chosen[unit]

    visit(0, set(), {}, 0)
    return best


def interception_path(
    graph: dict[int, list[int]],
    current: int,
    actor: dict[str, Any],
    cols: int,
    tick: int,
    cadence: int,
    horizon: int,
) -> tuple[list[int], bool]:
    """Estimate an intercept from two observations, never actor ground truth.

    Args:
        graph: Passable grid adjacency list.
        current: Ranger's current cell.
        actor: Last-known report and at most two timestamped sighting cells.
        cols: Grid width for extracting observed cardinal heading.
        tick: Current simulation tick.
        cadence: Explicit synthetic actor movement interval.
        horizon: Maximum future ticks to consider.

    Returns:
        BFS route and whether it is an estimated lead interception. The heading
        model stops at obstacles and can be wrong when a target turns.
    """
    parents = bfs_parents(graph, current)
    last = actor["last_seen_cell"]
    chase = reconstruct_path(parents, last)
    history = actor.get("sighting_history", [])
    if len(history) < 2 or horizon == 0:
        return chase, False
    before, after = history[-2:]
    dr = after["cell"] // cols - before["cell"] // cols
    dc = after["cell"] % cols - before["cell"] % cols
    # Only infer a heading from consecutive adjacent observed positions.
    if abs(dr) + abs(dc) != 1:
        return chase, False
    predicted = last
    age = max(0, tick - actor.get("last_seen_tick", tick))
    elapsed_moves = 0
    for future in range(horizon + 1):
        moves = (age + future) // cadence
        while elapsed_moves < moves:
            following = predicted + dr * cols + dc
            if following not in graph.get(predicted, []):
                break
            predicted = following
            elapsed_moves += 1
        path = reconstruct_path(parents, predicted)
        if path and len(path) - 1 <= future:
            return path, predicted != last
    return chase, False
