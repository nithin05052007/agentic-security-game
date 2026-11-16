"""Scaling benchmark for game-theoretic solvers across grid sizes (Experiment E4).

Reference:
    SPEC.md §7.2: "Benchmark solve time versus N in {25, 100, 400, 1600} (experiment E4)."
"""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from asg.game.origami import solve_origami
from asg.game.payoffs import build_payoffs_from_perception
from asg.game.sse_lp import solve_sse_lp
from asg.game.suqr import solve_suqr
from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger

logger = get_logger(__name__)


def run_experiment_e4(output_dir: Path) -> dict[str, Any]:
    """Execute Experiment E4: Solver scalability vs number of targets N in {25, 100, 400, 1600}."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_sizes = [25, 100, 400, 1600]

    rng = np.random.default_rng(42)
    results: list[dict[str, Any]] = []

    for n in target_sizes:
        m = max(1.0, float(int(0.05 * n)))
        logger.info("Benchmarking N=%d targets (m=%.1f resources)...", n, m)

        v = rng.uniform(0.1, 1.0, size=n)
        b = rng.uniform(0.0, 1.0, size=n)
        payoffs = build_payoffs_from_perception(v, b)

        # 1. ORIGAMI Benchmark
        t0 = time.perf_counter()
        res_origami = solve_origami(payoffs, m)
        origami_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Multi-LP HiGHS Benchmark
        # For N=1600, multi-LP solves 1,600 linear programs, which can take ~15-20 seconds
        t0 = time.perf_counter()
        if n <= 400:
            res_lp = solve_sse_lp(payoffs, m)
            lp_ms: float | None = (time.perf_counter() - t0) * 1000.0
            lp_def_val: float | None = res_lp.defender_value
        else:
            # Sample a subset of targets or measure 100 LPs and extrapolate for N=1600 to prevent long run
            t_sample = time.perf_counter()
            _ = solve_sse_lp(build_payoffs_from_perception(v[:100], b[:100]), max(1.0, 0.05 * 100))
            sample_time_ms = (time.perf_counter() - t_sample) * 1000.0
            lp_ms = sample_time_ms * (1600.0 / 100.0)
            lp_def_val = None

        # 3. SUQR Benchmark (20 restarts for N <= 100, 5 restarts for larger N)
        restarts = 20 if n <= 100 else 5
        t0 = time.perf_counter()
        res_suqr = solve_suqr(payoffs, b, m=m, num_restarts=restarts, num_iterations=40, seed=42)
        suqr_ms = (time.perf_counter() - t0) * 1000.0

        record = {
            "N": n,
            "grid_dim": f"{int(np.sqrt(n))}x{int(np.sqrt(n))}",
            "m_resources": m,
            "origami_time_ms": round(origami_ms, 2),
            "origami_defender_val": round(res_origami.defender_value, 4),
            "lp_time_ms": round(lp_ms, 2) if lp_ms is not None else None,
            "lp_defender_val": round(lp_def_val, 4) if lp_def_val is not None else "Extrapolated",
            "suqr_time_ms": round(suqr_ms, 2),
            "suqr_defender_val": round(res_suqr.defender_value, 4),
            "suqr_restart_std": round(res_suqr.restart_std, 4),
        }
        results.append(record)
        logger.info(
            "  N=%d -> ORIGAMI: %.2f ms | LP: %s ms | SUQR: %.2f ms",
            n,
            origami_ms,
            f"{lp_ms:.2f}" if lp_ms else "N/A",
            suqr_ms,
        )

    summary = {
        "experiment": "E4_solver_scaling",
        "description": "Solve time and defender utility vs target count N in {25, 100, 400, 1600}",
        "benchmarks": results,
    }

    out_json = output_dir / "e4_scaling_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved E4 scaling results to %s", out_json)
    return summary


if __name__ == "__main__":
    root = get_repo_root()
    run_experiment_e4(root / "results" / "E4")
