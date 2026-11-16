"""Classroom closed loop: sensor sightings -> dispatch -> BFS -> ground arrest.

Static SSE coverage is an input to this heuristic simulation, not an equilibrium
of the moving multi-actor game. Sensors are perfect synthetic radius tests.
"""

from __future__ import annotations

import copy
from typing import Any

from asg.semester.coordination import coordinated_assignment, interception_path
from asg.semester.planner import bfs_parents, reconstruct_path


def _reports(state: dict[str, Any], positions: list[int]) -> dict[int, list[str]]:
    cols = state["cols"]
    sensors = [
        (cell, state.get("camera_range", 2), f"CCTV {i + 1}")
        for i, cell in enumerate(state.get("cameras", []))
    ]
    for index, (start, cell) in enumerate(zip(state["rangers"], positions, strict=True)):
        drone = state.get("patrol_types", {}).get(str(start)) == "drone"
        sensors.append((cell, 2 if drone else 1, f"{'Drone' if drone else 'Ranger'} {index + 1}"))
    return {
        cell: [
            name
            for origin, radius, name in sensors
            if abs(origin // cols - cell // cols) + abs(origin % cols - cell % cols) <= radius
        ]
        for cell in range(state["rows"] * cols)
    }


def advance_response(
    original: dict[str, Any], plan: dict[str, Any], tick: int, graph: dict[int, list[int]]
) -> dict[str, Any]:
    """Step deterministic synthetic sensing/response without using hidden actor positions.

    Sightings retain last-known cells. Drones observe and track; only rangers can
    arrest. The attacker ranks animal targets by static expected attacker utility,
    then follows BFS. Movement cadence is an explicit editable toy assumption.
    """
    if type(tick) is not int or not 0 <= tick <= 10000:
        raise ValueError("Invalid animation tick")
    state = copy.deepcopy(original)
    units = plan["units"]
    if not isinstance(units, list) or len(units) != len(state["rangers"]):
        raise ValueError("Route plan must contain one route per patrol unit")
    for start, unit in zip(state["rangers"], units, strict=True):
        route = unit["route"]
        if (
            not route
            or route[0] != start
            or len(route) > 4096
            or any(type(cell) is not int or cell not in graph for cell in route)
            or any(b not in graph[a] for a, b in zip(route, route[1:], strict=False))
        ):
            raise ValueError("Route contains an invalid or blocked step")
    previous = state.get("unit_positions", state["rangers"]).copy()
    if len(previous) != len(units) or any(
        type(cell) is not int or cell not in graph for cell in previous
    ):
        raise ValueError("Invalid current patrol positions")
    kinds = [state.get("patrol_types", {}).get(str(start), "ranger") for start in state["rangers"]]
    events: list[str] = []
    observed: list[int] = []

    def observe(positions: list[int], report_tick: int) -> dict[int, list[str]]:
        reports = _reports(state, positions)
        for index, actor in enumerate(state["poachers"]):
            if actor.get("status", "active") != "active":
                continue
            sources = reports[actor["cell"]]
            if sources:
                history = actor.setdefault("sighting_history", [])
                if not history or history[-1]["cell"] != actor["cell"]:
                    history.append({"cell": actor["cell"], "tick": report_tick})
                    actor["sighting_history"] = history[-2:]
                if not actor.get("detected"):
                    observed.append(index + 1)
                    events.append(
                        f"{' + '.join(sources)} detected P{index + 1} at cell {actor['cell']}; alert sent to rangers"
                    )
                    actor["first_seen_tick"] = report_tick
                actor.update(
                    detected=True,
                    last_seen_cell=actor["cell"],
                    last_seen_tick=report_tick,
                    seen_by=sources,
                )
        return reports

    observe(previous, tick)
    current_reports = _reports(state, previous)
    for index, actor in enumerate(state["poachers"]):
        last = actor.get("last_seen_cell")
        if (
            actor.get("status", "active") == "active"
            and last is not None
            and (
                (current_reports.get(last) and not current_reports[actor["cell"]])
                or tick - actor.get("last_seen_tick", tick) > state.get("track_memory", 8)
            )
        ):
            actor.pop("last_seen_cell", None)
            actor.pop("sighting_history", None)
            events.append(
                f"P{index + 1}: track expired or last-known cell searched empty; resume surveillance"
            )

    # A colocated ground ranger arrests before either actor can move or attack.
    def arrest(index: int, actor: dict[str, Any], ranger: int) -> None:
        actor["status"] = "caught"
        actor["caught_tick"] = tick + 1
        actor["caught_by"] = ranger + 1
        events.append(f"Ranger {ranger + 1} caught P{index + 1} at cell {actor['cell']}")

    for index, actor in enumerate(state["poachers"]):
        if actor.get("status", "active") == "active":
            for unit, cell in enumerate(previous):
                if kinds[unit] == "ranger" and cell == actor["cell"]:
                    arrest(index, actor, unit)
                    break

    alerts = [
        (index, actor)
        for index, actor in enumerate(state["poachers"])
        if actor.get("status", "active") == "active"
        and type(actor.get("last_seen_cell")) is int
        and actor["last_seen_cell"] in graph
    ]
    candidates = []
    predictions = {}
    for unit, cell in enumerate(previous):
        if kinds[unit] == "ranger":
            for index, actor in alerts:
                path, lead = interception_path(
                    graph,
                    cell,
                    actor,
                    state["cols"],
                    tick,
                    state.get("poacher_move_every", 3),
                    state.get("intercept_horizon", 6),
                )
                predictions[unit, index] = lead
                if path:
                    candidates.append((len(path), unit, index, path))
    assignments = coordinated_assignment(
        candidates, [i for i, kind in enumerate(kinds) if kind == "ranger"]
    )
    drone_candidates = []
    for unit, cell in enumerate(previous):
        if kinds[unit] == "drone":
            parents = bfs_parents(graph, cell)
            for index, actor in alerts:
                path = reconstruct_path(parents, actor["last_seen_cell"])
                if path:
                    drone_candidates.append((len(path), unit, index, path))
    drone_assignments = coordinated_assignment(
        drone_candidates, [i for i, kind in enumerate(kinds) if kind == "drone"]
    )

    missions = []
    positions = []
    routes = []
    visited = state.setdefault("search_visits", {})
    for unit, current in enumerate(previous):
        parents = bfs_parents(graph, current)
        mission, actor_id, lead = "Patrolling game allocation", None, False
        if unit in assignments:
            actor_id, path = assignments[unit]
            lead = predictions[unit, actor_id]
            mission = f"Intercept P{actor_id + 1} · {'estimated lead' if lead else 'last seen'} cell {path[-1]}"
        elif unit in drone_assignments:
            actor_id, path = drone_assignments[unit]
            mission = f"Tracking P{actor_id + 1} · reporting to rangers"
        else:
            # Continue through sampled patrol destinations; never freeze at route end.
            destinations = units[unit].get("targets", units[unit]["route"][-1:])
            candidates_to_visit = [
                cell
                for cell in destinations
                if cell != current and cell in parents and not visited.get(str(cell), 0)
            ]
            if candidates_to_visit:
                destination = min(
                    candidates_to_visit, key=lambda cell: (visited.get(str(cell), 0), cell)
                )
            else:
                # Coverage-driven stops exhausted: search the least recently visited cell.
                destination = min(
                    parents,
                    key=lambda cell: (
                        visited.get(str(cell), 0),
                        len(reconstruct_path(parents, cell)),
                        cell,
                    ),
                )
                mission = "Searching for unobserved intruders"
            path = reconstruct_path(parents, destination)
        next_cell = path[min(1, len(path) - 1)]
        positions.append(next_cell)
        visited[str(next_cell)] = tick + 1
        routes.append({"unit": unit + 1, "kind": kinds[unit], "route": path})
        missions.append(
            {
                "unit": unit + 1,
                "kind": kinds[unit],
                "mission": mission,
                "actor": actor_id + 1 if actor_id is not None else None,
                "destination": path[-1],
                "route_steps": len(path) - 1,
                "predicted": lead,
            }
        )
        old_assignment = state.get("dispatches", {}).get(str(unit))
        if actor_id is not None and old_assignment != actor_id:
            events.append(
                f"{'Drone' if kinds[unit] == 'drone' else 'Ranger'} {unit + 1}: {mission}"
            )
    state["dispatches"] = {
        str(item["unit"] - 1): item["actor"] - 1 for item in missions if item["actor"] is not None
    }

    coverage = {target["cell"]: target["coverage"] for target in plan.get("coverage", [])}
    old_actor_positions = [actor["cell"] for actor in state["poachers"]]
    cols = state["cols"]

    for index, actor in enumerate(state["poachers"]):
        if actor.get("status", "active") != "active":
            continue
        parents = bfs_parents(graph, actor["cell"])
        targets = [
            animal
            for animal in state["animals"]
            if not animal.get("lost") and animal["cell"] in parents
        ]

        # Threat proximity from rangers and drones
        r_p, c_p = divmod(actor["cell"], cols)
        danger_rangers = []
        for u, pos in enumerate(positions):
            if kinds[u] == "ranger":
                r_r, c_r = divmod(pos, cols)
                d = abs(r_p - r_r) + abs(c_p - c_r)
                danger_rangers.append((d, u, pos))

        danger_drones = []
        for u, pos in enumerate(positions):
            if kinds[u] == "drone":
                r_d, c_d = divmod(pos, cols)
                d = abs(r_p - r_d) + abs(c_p - c_d)
                danger_drones.append((d, u, pos))

        if targets:
            # Dynamic Target Attractiveness (Adversarial Stackelberg Best-Response)
            def dynamic_attractiveness(animal: dict[str, Any]) -> tuple[float, float, int]:
                x = coverage.get(animal["cell"], 0.0)
                drone_prox = min(
                    (
                        abs(animal["cell"] // cols - pos // cols)
                        + abs(animal["cell"] % cols - pos % cols)
                        for u, pos in enumerate(positions)
                        if kinds[u] == "drone"
                    ),
                    default=10,
                )
                eff_cov = min(1.0, x + (0.35 if drone_prox <= 2 else 0.0))
                target_info: dict[str, Any] = next(
                    (item for item in plan.get("coverage", []) if item["cell"] == animal["cell"]),
                    {},
                )
                reward = animal["value"] / 10 * (0.1 + 0.9 * target_info.get("threat", 0.05))
                attacker_val = round(reward * (1 - eff_cov) - state["capture_penalty"] * eff_cov, 8)
                defender_val = animal["value"] / 10 * ((state["protection_gain"] + 1) * eff_cov - 1)
                return attacker_val, defender_val, -animal["cell"]

            target = max(targets, key=dynamic_attractiveness)
            prev_target = actor.get("target_cell")
            actor["target_cell"] = target["cell"]

            min_ranger_dist = min((d for d, u, pos in danger_rangers), default=99)
            min_drone_dist = min((d for d, u, pos in danger_drones), default=99)

            if min_ranger_dist <= 2:
                tactical_state = "FLEEING_RANGER"
                tactic_detail = f"Fleeing Ranger pursuit (dist: {min_ranger_dist} cells)"
            elif min_drone_dist <= 2:
                tactical_state = "EVADING_DRONE"
                tactic_detail = f"Evading Drone search cone (dist: {min_drone_dist} cells)"
            elif prev_target is not None and prev_target != target["cell"]:
                tactical_state = "REROUTING"
                tactic_detail = f"Rerouted to {target['species']} at cell {target['cell']}"
            else:
                tactical_state = "INFILTRATING"
                tactic_detail = f"Advancing toward {target['species']} at cell {target['cell']}"

            actor["tactical_state"] = tactical_state
            actor["tactic_detail"] = tactic_detail

            if tick % state.get("poacher_move_every", 3) == 0:
                direct_path = reconstruct_path(parents, target["cell"])
                candidate_cells = graph.get(actor["cell"], [])

                # If target is within striking range (1 step), proceed to attack target
                if direct_path and len(direct_path) <= 2:
                    actor["cell"] = direct_path[1]
                elif (
                    tactical_state == "FLEEING_RANGER" and candidate_cells and actor.get("detected")
                ):
                    nearest_r_pos = min(danger_rangers, key=lambda x: x[0])[2]
                    r_parents = bfs_parents(graph, nearest_r_pos)
                    best_cell = max(
                        candidate_cells, key=lambda c: len(reconstruct_path(r_parents, c))
                    )
                    actor["cell"] = best_cell
                    events.append(
                        f"P{index + 1}: Evasive sprint away from Ranger to cell {best_cell}"
                    )
                elif tactical_state == "EVADING_DRONE" and candidate_cells and min_drone_dist <= 1:
                    nearest_d_pos = min(danger_drones, key=lambda x: x[0])[2]
                    target_c = target["cell"]

                    def drone_evade_score(
                        c: int, nd_pos: int = nearest_d_pos, tgt: int = target_c
                    ) -> float:
                        d_dist = abs(c // cols - nd_pos // cols) + abs(c % cols - nd_pos % cols)
                        t_dist = len(reconstruct_path(bfs_parents(graph, c), tgt))
                        return float(d_dist * 2.0 - t_dist)

                    best_cell = max(candidate_cells, key=drone_evade_score)
                    actor["cell"] = best_cell
                    events.append(
                        f"P{index + 1}: Detouring around Drone search beam to cell {best_cell}"
                    )
                else:
                    if direct_path and len(direct_path) > 1:
                        actor["cell"] = direct_path[1]
        for unit, now in enumerate(positions):
            if kinds[unit] == "ranger" and (
                actor["cell"] == now
                or (old_actor_positions[index] == now and actor["cell"] == previous[unit])
            ):
                arrest(index, actor, unit)
                break
        if actor.get("status") == "caught":
            continue
        for animal in state["animals"]:
            if not animal.get("lost") and actor["cell"] == animal["cell"]:
                animal["lost"] = True
                animal["lost_tick"] = tick + 1
                events.append(
                    f"P{index + 1} reached {animal['species']} at cell {animal['cell']}; wildlife lost"
                )
    reports = observe(positions, tick + 1)
    state["unit_positions"] = positions
    stats = state.setdefault("mission_stats", {"distance": 0, "detection_sources": {}})
    stats["distance"] += sum(a != b for a, b in zip(previous, positions, strict=True))
    for actor_id in observed:
        for source in state["poachers"][actor_id - 1].get("seen_by", []):
            stats["detection_sources"][source] = stats["detection_sources"].get(source, 0) + 1
    caught = [actor for actor in state["poachers"] if actor.get("status") == "caught"]
    latencies = [
        actor["caught_tick"] - actor["first_seen_tick"]
        for actor in caught
        if "first_seen_tick" in actor and "caught_tick" in actor
    ]
    outcome = {
        "ticks": tick + 1,
        "detected": sum(bool(a.get("detected")) for a in state["poachers"]),
        "caught": len(caught),
        "active": len(state["poachers"]) - len(caught),
        "wildlife_remaining": sum(not a.get("lost") for a in state["animals"]),
        "wildlife_lost": sum(bool(a.get("lost")) for a in state["animals"]),
        "patrol_distance": stats["distance"],
        "mean_detection_to_capture_ticks": sum(latencies) / len(latencies) if latencies else None,
    }
    telemetry_distances = []
    telemetry_tactics = []
    for p_idx, actor in enumerate(state["poachers"]):
        if actor.get("status", "active") == "active":
            for u_idx, pos in enumerate(positions):
                if kinds[u_idx] == "ranger":
                    p_parents = bfs_parents(graph, pos)
                    path = reconstruct_path(p_parents, actor["cell"])
                    d = len(path) - 1 if path else -1
                    telemetry_distances.append(
                        {
                            "ranger": u_idx + 1,
                            "poacher": p_idx + 1,
                            "distance": d,
                            "ranger_cell": pos,
                            "poacher_cell": actor["cell"],
                        }
                    )
            telemetry_tactics.append(
                {
                    "poacher": p_idx + 1,
                    "state": actor.get("tactical_state", "INFILTRATING"),
                    "detail": actor.get("tactic_detail", ""),
                    "target_cell": actor.get("target_cell"),
                }
            )

    return {
        "state": state,
        "tick": tick + 1,
        "positions": positions,
        "events": events,
        "visible_cells": [cell for cell, sources in reports.items() if sources],
        "new_observations": observed,
        "missions": missions,
        "response_routes": routes,
        "outcome": outcome,
        "telemetry": {
            "distances": telemetry_distances,
            "poacher_tactics": telemetry_tactics,
        },
        "alerts": [
            {
                "actor": index + 1,
                "cell": actor["last_seen_cell"],
                "seen_tick": actor.get("last_seen_tick", 0),
                "sources": actor.get("seen_by", []),
                "current": bool(reports[actor["cell"]]),
                "age": tick + 1 - actor.get("last_seen_tick", tick + 1),
            }
            for index, actor in enumerate(state["poachers"])
            if actor.get("status", "active") == "active" and "last_seen_cell" in actor
        ],
        "scope": "Synthetic radius sensors; static SSE patrol allocation plus heuristic BFS response. Only ground rangers arrest; dynamic outcomes have no equilibrium guarantee.",
    }
