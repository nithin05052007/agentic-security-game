"""Game integration, toy movement, input validation and camera lifecycle checks."""

import copy

import pytest

from asg.semester.forest import (
    default_forest,
    plan_forest,
    sensor_visibility,
    step_forest,
    validate_forest,
)
from asg.semester.planner import build_graph
from asg.semester.vision import VisionInputs


def test_sse_scene_feasible_best_response_and_routes():
    state = default_forest()
    plan = plan_forest(state)
    assert sum(target["coverage"] for target in plan["coverage"]) <= plan["resources"] + 1e-6
    assert all(0 <= target["coverage"] <= 1 for target in plan["coverage"])
    assert len(plan["sampled_cells"]) <= plan["resources"]
    assert len(plan["sampled_cells"]) == len(set(plan["sampled_cells"]))
    utilities = {item["strategy"]: item["defender_utility"] for item in plan["comparison"]}
    assert utilities["sse"] >= utilities["greedy"] - 1e-6
    assert utilities["sse"] >= utilities["uniform"] - 1e-6
    graph = build_graph(state["rows"], state["cols"], set(state["obstacles"]))
    for unit in plan["units"]:
        assert all(
            second in graph[first]
            for first, second in zip(unit["route"], unit["route"][1:], strict=False)
        )
    again = plan_forest(state)
    assert plan["units"] == again["units"]
    assert plan["coverage"] == again["coverage"]


@pytest.mark.parametrize("strategy", ["sse", "greedy", "uniform"])
def test_scene_strategy_and_toy_steps_are_deterministic(strategy):
    state = default_forest()
    state["strategy"] = strategy
    plan = plan_forest(state)
    request = {"state": state, "plan": plan, "tick": 0}
    first = step_forest(request)
    assert first == step_forest(request)
    assert request["state"] == state
    assert first["tick"] == 1
    for _ in range(20):
        request = {"state": first["state"], "plan": plan, "tick": first["tick"]}
        first = step_forest(request)


def test_actor_interception_happens_before_toy_attack():
    state = default_forest()
    state["animals"] = [{"cell": 1, "species": "deer", "value": 5}]
    state["poachers"] = [{"cell": 2, "status": "active"}]
    state["rangers"] = [0]
    state["patrol_types"] = {"0": "ranger"}
    state["poacher_move_every"] = 1
    state["obstacles"] = []
    state["water"] = []
    # Both move into cell 1 on this tick: the actor is caught, target survives.
    result = step_forest({"state": state, "plan": {"units": [{"route": [0, 1]}]}, "tick": 0})
    assert result["state"]["poachers"][0]["status"] == "caught"
    assert not result["state"]["animals"][0].get("lost")


def test_blocked_objects_and_invalid_routes_rejected():
    state = default_forest()
    state["obstacles"].append(state["animals"][0]["cell"])
    with pytest.raises(ValueError, match="blocked"):
        validate_forest(state)
    state = default_forest()
    state["rangers"] = [0]
    with pytest.raises(ValueError, match="invalid or blocked"):
        step_forest({"state": state, "plan": {"units": [{"route": [0, 99]}]}, "tick": 0})


def test_merging_poacher_cells_does_not_break_next_tick():
    state = default_forest()
    state["poachers"] = [{"cell": 18, "status": "active"}, {"cell": 18, "status": "active"}]
    assert validate_forest(state)


def test_camera_stop_releases_handle_and_models_are_local(tmp_path):
    processor = VisionInputs(tmp_path)
    assert processor.info()["models"][0]["available"] is False
    assert processor.camera is None

    class CameraFixture:
        released = False

        def release(self):
            self.released = True

    fixture = CameraFixture()
    processor.camera = fixture
    processor.stop_camera()
    assert fixture.released
    assert processor.camera is None
    processor.stop_camera()


def test_empty_scene_cannot_invent_game_results():
    state = copy.deepcopy(default_forest())
    state["animals"] = []
    with pytest.raises(ValueError, match="at least one reachable"):
        plan_forest(state)


def test_cctv_changes_sensor_observed_game_inputs():
    state = {
        "rows": 4,
        "cols": 4,
        "seed": 17,
        "round": 0,
        "strategy": "sse",
        "animals": [{"cell": 6, "species": "deer", "value": 5}],
        "poachers": [{"cell": 7, "status": "active"}],
        "rangers": [0],
        "obstacles": [],
        "cameras": [15],
        "camera_range": 1,
        "threat_knowledge": "sensors",
        "capture_penalty": 2.0,
        "protection_gain": 1.0,
    }
    assert 7 not in sensor_visibility(state, [0])
    assert plan_forest(state)["coverage"][0]["threat"] == pytest.approx(0.05)
    state["cameras"] = [11]
    assert 7 in sensor_visibility(state, [0])
    assert plan_forest(state)["coverage"][0]["threat"] == pytest.approx(0.5)


def test_drone_has_larger_explicit_toy_footprint_than_ground_ranger():
    state = default_forest()
    state["cameras"] = []
    state["rangers"] = [0]
    state["patrol_types"] = {"0": "ranger"}
    assert 2 not in sensor_visibility(state, [0])
    state["patrol_types"] = {"0": "drone"}
    assert 2 in sensor_visibility(state, [0])


def test_water_is_blocked_and_camera_range_is_validated():
    state = default_forest()
    assert set(state["water"]).issubset(state["obstacles"])
    state["camera_range"] = 20
    with pytest.raises(ValueError, match="CCTV range"):
        validate_forest(state)


def response_scene(drone=False):
    state = default_forest()
    state.update(
        rows=4,
        cols=4,
        obstacles=[],
        water=[],
        rangers=[0],
        patrol_types={"0": "drone" if drone else "ranger"},
        cameras=[6],
        camera_range=1,
        animals=[{"cell": 15, "species": "deer", "value": 5}],
        poachers=[{"cell": 7, "status": "active"}],
        poacher_move_every=3,
    )
    return state


def test_cctv_dispatches_ranger_off_original_route_and_arrest_is_ground_only():
    state = response_scene()
    plan = {"units": [{"route": [0, 4, 8, 12], "targets": [12]}]}
    first = step_forest({"state": state, "plan": plan, "tick": 0})
    assert first["missions"][0]["actor"] == 1
    assert first["positions"] == [1]  # CCTV alert overrides the original southward patrol.
    assert "CCTV 1" in first["state"]["poachers"][0]["seen_by"]
    assert any("alert sent" in event for event in first["events"])
    for tick in range(1, 20):
        first = step_forest({"state": first["state"], "plan": plan, "tick": tick})
        if first["state"]["poachers"][0]["status"] == "caught":
            break
    assert first["state"]["poachers"][0]["status"] == "caught"


def test_drone_colocation_never_arrests_and_uses_no_ground_coverage_budget():
    state = response_scene(drone=True)
    state["poachers"][0]["cell"] = 0
    plan = plan_forest(state)
    assert plan["resources"] == 0
    assert all(item["coverage"] == 0 for item in plan["coverage"])
    assert plan["warnings"]
    result = step_forest({"state": state, "plan": plan, "tick": 0})
    assert result["state"]["poachers"][0]["status"] == "active"
    assert result["state"]["poachers"][0]["detected"]


def test_hidden_poacher_coordinates_do_not_change_ranger_dispatch():
    state = response_scene()
    state["cameras"] = []
    plan = {"units": [{"route": [0, 4, 8, 12], "targets": [12]}]}
    first = step_forest({"state": state, "plan": plan, "tick": 0})
    state["poachers"][0]["cell"] = 11
    other = step_forest({"state": state, "plan": plan, "tick": 0})
    assert first["positions"] == other["positions"] == [4]
    assert first["missions"] == other["missions"]
    assert first["missions"][0]["actor"] is None


def test_stale_detection_flag_is_not_an_oracle_for_game_inputs():
    state = response_scene()
    state["cameras"] = []
    state["poachers"][0].update(detected=True)
    assert plan_forest(state)["coverage"][0]["threat"] == pytest.approx(0.05)


def test_default_response_is_repeatable_and_both_actors_can_be_caught():
    state = default_forest()
    plan = plan_forest(state)
    assert plan["resources"] == 1  # Drone is surveillance, ranger is the arrest resource.
    for tick in range(100):
        request = {"state": state, "plan": plan, "tick": tick}
        result = step_forest(request)
        assert result == step_forest(request)
        state = result["state"]
        if all(actor["status"] == "caught" for actor in state["poachers"]):
            break
    assert all(actor["status"] == "caught" for actor in state["poachers"])


def test_attacker_responds_to_coverage_instead_of_nearest_animal():
    state = response_scene(drone=True)
    state["poachers"] = [{"cell": 6, "status": "active"}]
    state["animals"] = [
        {"cell": 7, "species": "deer", "value": 5},
        {"cell": 15, "species": "lion", "value": 10},
    ]
    plan = {
        "units": [{"route": [0]}],
        "coverage": [
            {"cell": 7, "coverage": 1.0, "threat": 0.5},
            {"cell": 15, "coverage": 0.0, "threat": 0.5},
        ],
    }
    result = step_forest({"state": state, "plan": plan, "tick": 0})
    assert result["state"]["poachers"][0]["target_cell"] == 15


def test_invalid_movement_cadence_is_rejected():
    state = response_scene()
    state["poacher_move_every"] = 0
    with pytest.raises(ValueError, match="movement interval"):
        validate_forest(state)


def test_coordinated_assignment_avoids_greedy_total_cost_trap():
    from asg.semester.coordination import coordinated_assignment

    candidates = [(1, 0, 0, [0, 1]), (2, 0, 1, [0, 2]), (2, 1, 0, [3, 1]), (8, 1, 1, [3, 2])]
    assigned = coordinated_assignment(candidates, [0, 1])
    assert assigned[0][0] == 1
    assert assigned[1][0] == 0
    assert (
        sum(
            next(cost for cost, u, a, _ in candidates if u == unit and a == item[0])
            for unit, item in assigned.items()
        )
        == 4
    )


def test_assignment_maximizes_distinct_reachable_alerts_before_cost():
    from asg.semester.coordination import coordinated_assignment

    candidates = [(1, 0, 0, [0]), (2, 0, 1, [1]), (2, 1, 0, [2])]
    assigned = coordinated_assignment(candidates, [0, 1])
    assert {unit: item[0] for unit, item in assigned.items()} == {0: 1, 1: 0}
    assert coordinated_assignment([], [0, 1]) == {}


def test_heading_interception_uses_observations_not_hidden_cell():
    from asg.semester.coordination import interception_path

    graph = build_graph(4, 4, set())
    report = {
        "cell": 15,
        "last_seen_cell": 6,
        "last_seen_tick": 2,
        "sighting_history": [{"cell": 5, "tick": 1}, {"cell": 6, "tick": 2}],
    }
    path, predicted = interception_path(graph, 3, report, 4, 2, 1, 6)
    assert predicted
    assert path == [3, 7]
    report["cell"] = 12
    assert interception_path(graph, 3, report, 4, 2, 1, 6) == (path, predicted)
    assert interception_path(graph, 3, report, 4, 2, 1, 0)[0][-1] == 6


def test_prediction_stops_at_obstacles_and_does_not_wrap_rows():
    from asg.semester.coordination import interception_path

    graph = build_graph(4, 4, {7})
    report = {
        "last_seen_cell": 6,
        "last_seen_tick": 2,
        "sighting_history": [{"cell": 5, "tick": 1}, {"cell": 6, "tick": 2}],
    }
    path, predicted = interception_path(graph, 3, report, 4, 2, 1, 6)
    assert path[-1] == 6 and not predicted
    report["sighting_history"] = [{"cell": 3, "tick": 1}, {"cell": 4, "tick": 2}]
    report["last_seen_cell"] = 4
    assert not interception_path(graph, 0, report, 4, 2, 1, 6)[1]


def test_episode_metrics_are_actual_counts_and_no_latency_before_capture():
    state = response_scene()
    plan = {"units": [{"route": [0, 4, 8, 12], "targets": [12]}]}
    result = step_forest({"state": state, "plan": plan, "tick": 0})
    assert result["outcome"]["detected"] == 1
    assert result["outcome"]["caught"] == 0
    assert result["outcome"]["patrol_distance"] == 1
    assert result["outcome"]["mean_detection_to_capture_ticks"] is None
    for tick in range(1, 30):
        result = step_forest({"state": result["state"], "plan": plan, "tick": tick})
        if result["outcome"]["caught"]:
            break
    actor = result["state"]["poachers"][0]
    assert result["outcome"]["caught"] == 1
    assert result["outcome"]["active"] == 0
    assert (
        result["outcome"]["mean_detection_to_capture_ticks"]
        == actor["caught_tick"] - actor["first_seen_tick"]
    )


def test_old_unobserved_tracks_expire_without_using_hidden_position():
    state = response_scene()
    state["cameras"] = []
    state["track_memory"] = 2
    state["poachers"][0].update(
        last_seen_cell=10,
        last_seen_tick=0,
        detected=True,
        first_seen_tick=0,
        sighting_history=[{"cell": 10, "tick": 0}],
    )
    plan = {"units": [{"route": [0, 4, 8, 12], "targets": [12]}]}
    result = step_forest({"state": state, "plan": plan, "tick": 3})
    assert result["missions"][0]["actor"] is None
    assert any("track expired" in event for event in result["events"])


@pytest.mark.parametrize("field,value", [("intercept_horizon", -1), ("track_memory", 0)])
def test_advanced_response_settings_are_bounded(field, value):
    state = response_scene()
    state[field] = value
    with pytest.raises(ValueError, match=field):
        validate_forest(state)
