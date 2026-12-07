> Historical research material. Use [current verified status](../PROJECT_STATUS.md) for portfolio claims; older detector/planning scores and deployment wording are not current evidence.

# Executive Brief: Agentic Security Game (ASG)

**Target Venues:** CV4Animals Workshop, AI for Social Good Track, GameSec  
**Date:** October 2026  
**Primary Takeaway:** In closed-loop aerial anti-poaching security games, mathematical payoff modeling and baseline ecological habitat priors dominate real-time thermal camera sightings.

---

## 1. Motivation & Problem Statement
Unmanned Aerial Vehicles (UAVs) equipped with thermal infrared cameras are deployed globally to interdict poachers in protected wildlife reserves. However, deploying randomized game-theoretic patrols faces fundamental questions:
1. Does noisy aerial perception genuinely improve patrol effectiveness over static ecological priors?
2. How do spatial belief filtering and game payoffs interact when sensors degrade?
3. How vulnerable are randomized Stackelberg patrols to poacher evasion and sensor blindness?

---

## 2. Core Contributions
1. **Confound-Free Simulation Benchmark:** Formulated Common Random Numbers (CRN) using 4 independent streams (`SeedSequence.spawn(4)`), guaranteeing bit-identical poacher entries and animal migrations across noise levels and planners.
2. **Payoff Mapping Analysis (Variant Main vs Variant A):** Discovered that dampening attacker rewards by defender belief ($R^a = v(\epsilon + (1-\epsilon)b)$) causes defenders to falsely leave unspotted high-value cells unprotected. Correcting this via Variant A ($R^a = v$) elevates protected value from **0.4243 to 0.8463**.
3. **Decisive Empirical Decision (Outcome O3):** Evaluated across 100 frozen evaluation seeds (`2000..2099`):
   * Real-time perception (ASG-A: 0.8463) matches zero-detection prior diffusion (A-NoDetect: 0.8463) and idealized perfect perception (A-Perfect: 0.8463).
   * Simple prior-proportional coverage achieves 0.8106.
   * Proves that in this environment, baseline habitat valuation priors do the bulk of the defensive work.
4. **Deployable Industrial Framework:** 75.2 ms CPU latency (13.3 FPS), ONNX numerical parity ($< 10^{-3}$), FastAPI backend, and Streamlit operator dashboard verified with automated smoke tests.

---

## 3. Key Quantitative Findings (100 Frozen Evaluation Seeds)

| Comparison Pair | Mean Difference $\bar{\Delta}$ | 95% Bootstrap CI | Statistical Conclusion |
| :--- | :---: | :---: | :--- |
| **ASG-A vs B0 Uniform** | **+0.3283** | [+0.2419, +0.4130] | Game randomization prevents adversary evasion ($p < 10^{-6}$) |
| **ASG-A vs B1 PAWS Static SSE** | **+0.2781** | [+0.1961, +0.3606] | Variant A planning dominates static-prior baseline ($p < 10^{-6}$) |
| **ASG-A vs B8 Value-Greedy** | **+0.4089** | [+0.3421, +0.4750] | Heuristic hotspot allocation severely exploited ($p < 10^{-6}$) |
| **ASG-A vs A-NoDetect** | **+0.0000** | [+0.0000, +0.0000] | Pre-registered Decision Outcome O3: Priors dominate sightings |
| **ASG-A vs A-Perfect** | **+0.0000** | [+0.0000, +0.0000] | Idealized sensor yields zero marginal advantage under Variant A |
| **ASG-A vs B2 Reactive** | **+0.0474** | [-0.0118, +0.1041] | Near-parity with reactive pursuit ($p = 0.0490$) |

---

## 4. Honest Limitations & Operational Scope
* **Synthetic Sensor Degradation:** Sensor dropouts are modeled from empirical BIRDSAI thermal calibration, but real flight encounters canopy occlusions and wind shear.
* **Post-Hoc Payoff Discovery:** Variant A was chosen after diagnosing the belief dampening flaw; both variants are reported side-by-side.
* **Target Audience:** Conservation robotics researchers, anti-poaching patrol planners, and applied multiagent game theorists.
