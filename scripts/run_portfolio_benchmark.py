"""Reproduce a bounded paired-seed planning benchmark; no detector training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from asg.eval.run_experiments import run_episode
from asg.eval.stats import compute_bootstrap_ci, holm_bonferroni_correction, paired_wilcoxon_test
from asg.sim.baselines.b0_uniform import B0UniformPlanner
from asg.sim.baselines.b1_static_sse import B1StaticPriorSSEPlanner
from asg.sim.baselines.b2_binary_reactive import B2BinaryReactivePlanner
from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.b8_value_greedy import B8ValueGreedyPlanner
from asg.sim.env import GreenSecurityEnv
from asg.utils.config import get_repo_root

PLANNERS = {
    "uniform": B0UniformPlanner,
    "value_greedy": B8ValueGreedyPlanner,
    "reactive": B2BinaryReactivePlanner,
    "static_sse": B1StaticPriorSSEPlanner,
    "belief_sse": B4OursPlanner,
}


def main() -> None:
    """Run the frozen protocol and save all episodes, including negative outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/portfolio_benchmark.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["num_seeds"] < 20:
        raise ValueError("Portfolio comparisons require at least 20 paired seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    root = get_repo_root()
    files = [
        args.config,
        Path(__file__),
        *sorted((root / "src/asg").rglob("*.py")),
        *sorted((root / "data/calibration").glob("*.json")),
    ]
    hashes = {
        str(p.resolve().relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    manifest = {
        "status": "running",
        "git_sha": sha,
        "dirty_worktree": bool(dirty),
        "source_sha256": hashes,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "scope": config["scope"],
        "python": sys.version,
        "platform": platform.platform(),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "git_sha.txt").write_text(sha + "\n", encoding="utf-8")
    (args.output / "env.txt").write_text(
        "\n".join(
            sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
        ),
        encoding="utf-8",
    )
    rows = []
    summaries = []
    comparisons = []
    seeds = list(range(config["seed_start"], config["seed_start"] + config["num_seeds"]))
    for attacker in config["attackers"]:
        for sigma in config["noise_levels"]:
            paired = {}
            for name in config["planners"]:
                scores = []
                for seed in seeds:
                    env = GreenSecurityEnv(
                        **{
                            k: config[k]
                            for k in [
                                "grid_height",
                                "grid_width",
                                "budget",
                                "max_steps",
                                "arrival_rate",
                            ]
                        },
                        attacker_type=attacker,
                        noise_sigma=sigma,
                        seed=seed,
                    )
                    env.reset(seed=seed)
                    planner = PLANNERS[name](rng=np.random.default_rng(seed))
                    metrics = run_episode(env, planner)
                    # No-outcome episodes do not demonstrate successful protection.
                    value = (
                        metrics["fraction_value_protected"] if metrics["total_attacks"] else None
                    )
                    rows.append(
                        dict(
                            attacker=attacker,
                            sigma=sigma,
                            planner=name,
                            seed=seed,
                            evaluable=value is not None,
                            **metrics,
                        )
                    )
                    scores.append(value)
                paired[name] = scores
                valid = [v for v in scores if v is not None]
                mean, lo, hi = (
                    compute_bootstrap_ci(
                        valid, num_bootstraps=config["bootstrap_samples"], seed=config["seed_start"]
                    )
                    if valid
                    else (None, None, None)
                )
                summaries.append(
                    {
                        "attacker": attacker,
                        "sigma": sigma,
                        "planner": name,
                        "episodes": len(scores),
                        "evaluable": len(valid),
                        "mean": mean,
                        "ci_lower": lo,
                        "ci_upper": hi,
                    }
                )
                print(
                    f"{attacker} sigma={sigma} {name}: mean={mean} evaluable={len(valid)}",
                    flush=True,
                )
            for name in config["planners"]:
                if name == "belief_sse":
                    continue
                pairs = [
                    (a, b)
                    for a, b in zip(paired["belief_sse"], paired[name], strict=False)
                    if a is not None and b is not None
                ]
                a, b = np.array(pairs).T if pairs else (np.array([]), np.array([]))
                diff = a - b
                stat, p = paired_wilcoxon_test(a, b) if pairs else (None, None)
                comparisons.append(
                    {
                        "attacker": attacker,
                        "sigma": sigma,
                        "baseline": name,
                        "paired_n": len(pairs),
                        "mean_difference": float(diff.mean()) if len(diff) else None,
                        "wilcoxon_statistic": stat,
                        "p_value": p,
                        "paired_standardized_effect": float(diff.mean() / diff.std(ddof=1))
                        if len(diff) > 1 and diff.std(ddof=1) > 0
                        else None,
                    }
                )
    valid_tests = [row for row in comparisons if row["p_value"] is not None]
    _, adjusted = holm_bonferroni_correction([row["p_value"] for row in valid_tests])
    for row, p in zip(valid_tests, adjusted, strict=False):
        row["holm_p_value"] = p
    for name, records in [("episodes", rows), ("summary", summaries), ("comparisons", comparisons)]:
        (args.output / f"{name}.json").write_text(
            json.dumps(records, indent=2, allow_nan=False), encoding="utf-8"
        )
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    text = [
        "# Planning benchmark: corrected evaluator, historical sensor assumptions",
        "",
        config["scope"],
        "",
        "This is a fresh simulation run, not a fresh thermal-detector evaluation. Conditions and seeds were fixed before execution. All baseline comparisons use two-sided paired Wilcoxon tests with Holm correction across the complete comparison family.",
        "",
        "| Attacker | Noise | Planner | Evaluable episodes | Protected value mean [95% seed-bootstrap CI] |",
        "|---|---:|---|---:|---|",
    ]
    for row in summaries:
        interval = (
            f"{row['mean']:.4f} [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
            if row["mean"] is not None
            else "undefined"
        )
        text.append(
            f"| {row['attacker']} | {row['sigma']} | {row['planner']} | {row['evaluable']} | {interval} |"
        )
    text += [
        "",
        "## Interpretation limits",
        "",
        "- Historical sensor tables are frozen assumptions, not corrected-split perception evidence. At noise 0.1 their sensitivity and false-positive rate are both zero.",
        "- Protection uses the existing rounded episode metric. Intervals resample seeds, not reserves; these results cannot estimate real-world protection.",
        "- Outcomes depend on the policy because the simulated attacker responds to coverage. Shared random seeds improve comparability but do not hold attacker trajectories fixed.",
        "- An episode with no completed attack outcomes is excluded from protection estimates; its full metrics remain in episodes.json. Comparisons use complete pairs only.",
        "- B4 uses the historical persisted calibration and belief parameters. No parameter was retuned using these results.",
        "- Patrol assignments are abstract cell coverage; no battery or flight-route feasibility is evaluated.",
        "- Inspect comparisons.csv for paired effects and corrected p-values. A sophisticated planner is not assumed to win.",
        "",
        "Raw evidence: [episodes](episodes.json), [comparisons](comparisons.csv), [protocol](config.json), [provenance](manifest.json).",
    ]
    (args.output / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    manifest.update(status="complete", episodes=len(rows))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
