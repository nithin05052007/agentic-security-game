"""Portable DSA checks using unittest; no third-party test package required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asg.semester.planner import (  # noqa: E402
    bfs_parents,
    build_graph,
    make_scenario,
    plan_patrol,
    reconstruct_path,
)


class CourseAlgorithmChecks(unittest.TestCase):
    """Small independent examples a student can understand and rerun."""

    def setUp(self) -> None:
        self.config = {
            "rows": 10,
            "cols": 10,
            "seed": 17,
            "base": 0,
            "budget": 5,
            "patrol_units": 2,
        }

    def test_shortest_detour(self) -> None:
        graph = build_graph(3, 3, {1, 4})
        self.assertEqual(reconstruct_path(bfs_parents(graph, 0), 2), [0, 3, 6, 7, 8, 5, 2])

    def test_unreachable(self) -> None:
        graph = build_graph(3, 3, {1, 3})
        self.assertEqual(reconstruct_path(bfs_parents(graph, 0), 8), [])

    def test_heap_selection_matches_sort(self) -> None:
        data = make_scenario(self.config)
        result = plan_patrol(data)
        graph = build_graph(data["rows"], data["cols"], set(data["obstacles"]))
        expected = sorted(
            (cell for cell in bfs_parents(graph, 0) if cell != 0),
            key=lambda cell: (-data["threat"][cell] * data["animal_value"][cell], cell),
        )[: data["budget"]]
        self.assertEqual([item["cell"] for item in result["selected"]], expected)

    def test_routes_follow_graph_edges(self) -> None:
        data = make_scenario(self.config)
        graph = build_graph(data["rows"], data["cols"], set(data["obstacles"]))
        result = plan_patrol(data)
        for unit in result["units"]:
            for first, second in zip(unit["route"], unit["route"][1:], strict=False):
                self.assertIn(second, graph[first])

    def test_repeatability(self) -> None:
        self.assertEqual(
            plan_patrol(make_scenario(self.config)), plan_patrol(make_scenario(self.config))
        )

    def test_invalid_input(self) -> None:
        data = make_scenario(self.config)
        data["base"] = -1
        with self.assertRaises(ValueError):
            plan_patrol(data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
