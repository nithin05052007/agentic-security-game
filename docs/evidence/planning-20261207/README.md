# Planning benchmark: corrected evaluator, historical sensor assumptions

Corrected cell-coverage simulation with frozen HISTORICAL detector-noise and calibration assumptions. Not current detector validation, real-world protection, or feasible UAV routing.

This is a fresh simulation run, not a fresh thermal-detector evaluation. Conditions and seeds were fixed before execution. All baseline comparisons use two-sided paired Wilcoxon tests with Holm correction across the complete comparison family.

| Attacker | Noise | Planner | Evaluable episodes | Protected value mean [95% seed-bootstrap CI] |
|---|---:|---|---:|---|
| rational | 0.0 | uniform | 20 | 0.4522 [0.3850, 0.5163] |
| rational | 0.0 | value_greedy | 20 | 0.5788 [0.5049, 0.6525] |
| rational | 0.0 | reactive | 20 | 0.7732 [0.7225, 0.8283] |
| rational | 0.0 | static_sse | 20 | 0.5685 [0.5123, 0.6278] |
| rational | 0.0 | belief_sse | 20 | 0.5736 [0.4955, 0.6502] |
| rational | 0.1 | uniform | 20 | 0.4522 [0.3850, 0.5163] |
| rational | 0.1 | value_greedy | 20 | 0.5788 [0.5049, 0.6525] |
| rational | 0.1 | reactive | 20 | 0.7090 [0.6470, 0.7661] |
| rational | 0.1 | static_sse | 20 | 0.5685 [0.5123, 0.6278] |
| rational | 0.1 | belief_sse | 20 | 0.5736 [0.4955, 0.6502] |
| suqr | 0.0 | uniform | 20 | 0.4279 [0.3669, 0.4897] |
| suqr | 0.0 | value_greedy | 20 | 0.4980 [0.4035, 0.5940] |
| suqr | 0.0 | reactive | 20 | 0.7407 [0.6631, 0.8127] |
| suqr | 0.0 | static_sse | 20 | 0.5166 [0.4282, 0.6031] |
| suqr | 0.0 | belief_sse | 20 | 0.4401 [0.3538, 0.5239] |
| suqr | 0.1 | uniform | 20 | 0.4279 [0.3669, 0.4897] |
| suqr | 0.1 | value_greedy | 20 | 0.4980 [0.4035, 0.5940] |
| suqr | 0.1 | reactive | 20 | 0.6746 [0.5804, 0.7660] |
| suqr | 0.1 | static_sse | 20 | 0.5166 [0.4282, 0.6031] |
| suqr | 0.1 | belief_sse | 20 | 0.4401 [0.3538, 0.5239] |

## Interpretation limits

- Historical sensor tables are frozen assumptions, not corrected-split perception evidence. At noise 0.1 their sensitivity and false-positive rate are both zero.
- Protection uses the existing rounded episode metric. Intervals resample seeds, not reserves; these results cannot estimate real-world protection.
- Outcomes depend on the policy because the simulated attacker responds to coverage. Shared random seeds improve comparability but do not hold attacker trajectories fixed.
- An episode with no completed attack outcomes is excluded from protection estimates; its full metrics remain in episodes.json. Comparisons use complete pairs only.
- B4 uses the historical persisted calibration and belief parameters. No parameter was retuned using these results.
- Patrol assignments are abstract cell coverage; no battery or flight-route feasibility is evaluated.
- Inspect comparisons.csv for paired effects and corrected p-values. A sophisticated planner is not assumed to win.

Raw evidence: [episodes](episodes.json), [comparisons](comparisons.csv), [protocol](config.json), [provenance](manifest.json).
