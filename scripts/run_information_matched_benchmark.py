"""Information-Matched Empirical Benchmark for ASG.

Addresses scientific review:
1. Every planner receives the exact same baseline ecological prior pi_0.
2. B1 is a real PAWS static-prior SSE planner (not flat uniform).
3. B4-NoDetect ablates camera perception to measure the exact value added by the detector.
4. B8 Value-Greedy tests non-game-theoretic ecological prioritization.
5. Fine-grained sigma sweep [0.00, 0.02, 0.05, 0.08, 0.10, 0.20].
"""

import json
from pathlib import Path

import numpy as np

from asg.eval.stats import compute_bootstrap_ci
from asg.sim.baselines.b0_uniform import B0UniformPlanner
from asg.sim.baselines.b1_static_sse import B1StaticPriorSSEPlanner
from asg.sim.baselines.b2_binary_reactive import B2BinaryReactivePlanner
from asg.sim.baselines.b3_legacy_agentic import B3LegacyAgenticPlanner
from asg.sim.baselines.b4_nodetect import B4NoDetectPlanner
from asg.sim.baselines.b4_ours import B4OursPlanner
from asg.sim.baselines.b5_oracle import B5OraclePlanner
from asg.sim.baselines.b8_value_greedy import B8ValueGreedyPlanner
from asg.sim.baselines.b9_hybrid_planner import B9CommitVsReactHybridPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv


def run_episode(env: GreenSecurityEnv, planner, seed: int) -> dict[str, float]:
    obs_dict, _ = env.reset(seed=seed)
    planner.reset()

    for step_num in range(env.max_steps):
        poacher_cids = [p.row * env.grid.width + p.col for p in env.attackers.active_poachers]
        sim_obs = SimObservation(
            step=step_num,
            uav_positions=obs_dict["uav_positions"],
            observed_mask=env.latest_observed_mask,
            human_detections=env.latest_human_detections,
            animal_detections=env.latest_animal_detections,
            animal_values=env.latest_animal_values,
            grid=env.grid,
            budget=env.budget,
            true_poacher_cells=poacher_cids,
            animal_prior=env.static_animal_prior,
        )
        coverage, action = planner.plan(sim_obs)
        obs_dict, reward, done, _, info = env.step_with_patrol(coverage, action)
        if done:
            break

    summary = info["metrics"]
    return {
        "fraction_value_protected": float(summary["fraction_value_protected"]),
        "attacks_prevented": float(summary["attacks_prevented"]),
        "attacks_succeeded": float(summary["attacks_succeeded"]),
        "patrol_waste_ratio": float(summary["patrol_waste_ratio"]),
    }


def main():
    print("=" * 70)
    print("STARTING INFORMATION-MATCHED BENCHMARK (20 SEEDS PER CONFIGURATION)")
    print("=" * 70)

    num_seeds = 20
    seeds = [42 + i * 17 for i in range(num_seeds)]
    noise_sigmas = [0.00, 0.02, 0.05, 0.08, 0.10, 0.20]

    planner_factories = {
        "B0_Uniform": lambda rng: B0UniformPlanner(rng=rng),
        "B1_Static_SSE": lambda rng: B1StaticPriorSSEPlanner(rng=rng),
        "B2_Reactive": lambda rng: B2BinaryReactivePlanner(rng=rng),
        "B3_Legacy": lambda rng: B3LegacyAgenticPlanner(rng=rng),
        "B4_NoDetect": lambda rng: B4NoDetectPlanner(rng=rng),
        "B4_Ours": lambda rng: B4OursPlanner(rng=rng),
        "B8_ValueGreedy": lambda rng: B8ValueGreedyPlanner(rng=rng),
        "B9_Hybrid": lambda rng: B9CommitVsReactHybridPlanner(rng=rng),
        "B5_Oracle": lambda rng: B5OraclePlanner(rng=rng),
    }

    results = {sigma: {p: [] for p in planner_factories} for sigma in noise_sigmas}

    for sigma in noise_sigmas:
        print(f"\n---> Evaluating Noise Level sigma = {sigma:.2f}")
        for p_name, p_factory in planner_factories.items():
            vals = []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                env = GreenSecurityEnv(
                    grid_height=8,
                    grid_width=8,
                    budget=2.0,
                    max_steps=30,
                    num_uavs=1,
                    noise_sigma=sigma,
                    seed=seed,
                )
                planner = p_factory(rng)
                metrics = run_episode(env, planner, seed)
                vals.append(metrics["fraction_value_protected"])

            mean_val, ci_low, ci_high = compute_bootstrap_ci(vals, num_bootstraps=1000)
            results[sigma][p_name] = {
                "values": vals,
                "mean": mean_val,
                "ci_95": [ci_low, ci_high],
            }
            print(f"  {p_name:<16}: {mean_val:.4f} [{ci_low:.4f}, {ci_high:.4f}]")

    # Save raw json
    out_dir = Path("results/E5_fair")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "e5_fair_benchmark.json"

    # Convert results for json serialization
    json_results = {}
    for sigma, p_dict in results.items():
        json_results[str(sigma)] = {}
        for p_name, data in p_dict.items():
            json_results[str(sigma)][p_name] = {
                "mean": data["mean"],
                "ci_95": data["ci_95"],
            }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(json_results, f, indent=2)

    print(f"\nSUCCESS: Results saved to {out_file}")

    # Generate Markdown Table
    md_table = [
        "# Information-Matched Benchmark (Fair Ecological Prior)\n",
        "| Noise $\\sigma$ | B0 Uniform | B1 Static SSE (PAWS) | B2 Reactive | B3 Legacy | B4 NoDetect | B8 Value Greedy | B4 ASG Pure Game | **B9 Commit-React Hybrid** | B5 Oracle |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for sigma in noise_sigmas:
        s_data = json_results[str(sigma)]
        row = (
            f"| $\\sigma = {sigma:.2f}$ | "
            f"{s_data['B0_Uniform']['mean']:.3f} | "
            f"{s_data['B1_Static_SSE']['mean']:.3f} | "
            f"{s_data['B2_Reactive']['mean']:.3f} | "
            f"{s_data['B3_Legacy']['mean']:.3f} | "
            f"{s_data['B4_NoDetect']['mean']:.3f} | "
            f"{s_data['B8_ValueGreedy']['mean']:.3f} | "
            f"{s_data['B4_Ours']['mean']:.3f} | "
            f"**{s_data['B9_Hybrid']['mean']:.3f}** | "
            f"{s_data['B5_Oracle']['mean']:.3f} |"
        )
        md_table.append(row)

    md_content = "\n".join(md_table)
    md_file = out_dir / "table_e5_fair.md"
    md_file.write_text(md_content, encoding="utf-8")
    print(f"Table saved to {md_file}\n")
    print(md_content)


if __name__ == "__main__":
    main()
