"""Correctness and local HTTP checks for the semester DSA delivery."""

import json
import shutil
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from asg.semester.planner import (
    bfs_parents,
    build_graph,
    make_scenario,
    plan_patrol,
    reconstruct_path,
)
from asg.semester.server import create_server
from asg.utils.provenance import verify_source_snapshot


def scenario():
    return {
        "rows": 3,
        "cols": 3,
        "seed": 17,
        "base": 0,
        "budget": 3,
        "patrol_units": 2,
        "obstacles": [1, 4],
        "threat": [0.5] * 9,
        "animal_value": list(range(1, 10)),
    }


def test_bfs_shortest_path_around_obstacles():
    graph = build_graph(3, 3, {1, 4})
    parents = bfs_parents(graph, 0)
    assert reconstruct_path(parents, 2) == [0, 3, 6, 7, 8, 5, 2]
    assert reconstruct_path(parents, 4) == []
    assert reconstruct_path(parents, 0) == [0]
    assert bfs_parents(graph, 4) == {}
    assert all(cell in graph[neighbour] for cell in graph for neighbour in graph[cell])


def test_heap_agrees_with_independent_sort_and_routes_are_legal():
    data = scenario()
    result = plan_patrol(data)
    graph = build_graph(3, 3, set(data["obstacles"]))
    expected = sorted(
        (cell for cell in bfs_parents(graph, data["base"]) if cell != data["base"]),
        key=lambda cell: (-data["threat"][cell] * data["animal_value"][cell], cell),
    )[: data["budget"]]
    assert [target["cell"] for target in result["selected"]] == expected
    assert result["total_steps"] == sum(len(unit["route"]) - 1 for unit in result["units"])
    for unit in result["units"]:
        assert unit["route"][0] == data["base"]
        assert all(b in graph[a] for a, b in zip(unit["route"], unit["route"][1:], strict=False))
        assert set(unit["targets"]).issubset(unit["route"])


def test_disconnected_and_tied_priority_cases():
    data = scenario()
    data["obstacles"] = [1, 3]
    result = plan_patrol(data)
    assert result["selected"] == []
    assert result["graph"]["reachable"] == 1
    assert result["total_steps"] == 0
    data["obstacles"] = []
    data["animal_value"] = [1] * 9
    assert [target["cell"] for target in plan_patrol(data)["selected"]] == [1, 2, 3]


@pytest.mark.parametrize(
    "change",
    [
        {"base": 1},
        {"threat": [0.5]},
        {"rows": True},
        {"budget": 0},
        {"animal_value": [float("nan")] * 9},
        {"obstacles": [-1]},
    ],
)
def test_invalid_scenario_rejected(change):
    with pytest.raises(ValueError):
        plan_patrol({**scenario(), **change})


def test_seeded_scenario_reproducible():
    config = {"rows": 10, "cols": 10, "seed": 17, "base": 0, "budget": 5, "patrol_units": 2}
    assert make_scenario(config) == make_scenario(config)
    assert plan_patrol(make_scenario(config)) == plan_patrol(make_scenario(config))


def test_http_demo_logs_real_plan_and_rejects_bad_input(tmp_path):
    root = Path(__file__).resolve().parents[2]
    files = [
        *list((root / "src/asg/semester").glob("*.py")),
        root / "src/asg/semester/index.html",
        root / "scripts/run_semester_demo.py",
        root / "configs/semester_demo.json",
        root / "src/asg/utils/provenance.py",
    ]
    for source in files:
        target = tmp_path / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    server = create_server(tmp_path, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url + "/api/health") as response:
            assert json.load(response)["status"] == "ready"
        with urlopen(url + "/") as response:
            assert b"Generate patrol plan" in response.read()
        request = Request(
            url + "/api/plan",
            data=json.dumps(scenario()).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request) as response:
            result = json.load(response)
        run = tmp_path / result["run_directory"]
        record = json.loads((run / "metrics.json").read_text())
        assert record["plan"]["selected"] == result["selected"]
        verify_source_snapshot(run, record["source_hash"])
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url + "/api/plan", data=b"[]"))
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            urlopen(
                Request(
                    url + "/api/vision/camera/start",
                    data=b"{}",
                    headers={
                        "Origin": "https://unrelated.example",
                        "Content-Type": "application/json",
                    },
                )
            )
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            urlopen(url + "/api/scenario?seed=-1")
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
