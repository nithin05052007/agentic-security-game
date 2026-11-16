# C1 Integrity Audit: Is Belief Wired into the Game Payoffs?

**Date:** October 22, 2026  
**Evaluation Scope:** Codebase inspection, unit tests (`tests/unit/test_belief_wiring.py`), and 100-seed simulation audit (`scripts/measure_c1_wiring_metrics.py`).

> **Result status:** The code and unit-test observations are distinct from the 100-seed simulator outcomes. Those outcomes predate the corrected evaluator and require rerunning before being cited as current evidence.

---

## 1. Mathematical & Code Analysis

In `src/asg/game/payoffs.py` (`build_payoffs_from_perception`):
```python
if variant_a:
    Ra = v_eff.copy()
else:
    Ra = v_eff * (epsilon + (1.0 - epsilon) * b)

Pa = np.full(n, -abs(c_pen), dtype=float)
Rd = float(g_gain) * v_eff
Pd = -v_eff.copy()
```

### Finding:
- **Attacker-Model Misspecification (Variant Main vs Variant A):**
  Modulating attacker reward by defender camera belief ($R^a_i = v_i(\epsilon + (1-\epsilon)b_i)$ in Variant Main) is a fundamental **attacker-model misspecification**: it assumes poachers only value targets where the defender's drone has spotted them. When the defender solves an equilibrium against this misspecified adversary, it mistakenly presumes unspotted high-value targets face no threat, leaving them unpatrolled. Correcting this to independent animal valuations ($R^a_i = v_i$ in Variant A) eliminates this misspecification, properly defending high-value targets.
- **Variant A ($R^a = v$):** The threat belief vector $b \in [0, 1]^N$ produced by the Bayesian belief filter is **never included in the payoff matrix**.
  - Attacker reward $R^a_i = v_i$
  - Attacker penalty $P^a_i = -c_{\text{pen}}$
  - Defender reward $R^d_i = g \cdot v_i$
  - Defender penalty $P^d_i = -v_i$
  Consequently, Stackelberg equilibrium coverage $c^* = \text{ORIGAMI}(R^a, P^a, R^d, P^d, m)$ is purely a function of biodiversity values $v$ and patrol budget $m$.
- **Unit Test Verification:** `tests/unit/test_belief_wiring.py` proves:
  - Given two completely different threat belief vectors $b_1 \neq b_2$, Variant A payoffs satisfy $\Delta(R^a, P^a, R^d, P^d) = 0.0$ and $\Delta(c^*) = 0.0$.
  - Under Variant Main, belief changes $R^a$ and changes equilibrium coverage $c^*$.

---

## 2. Detection-Opportunity Statistics Across 100 Seeds

Measured across 100 frozen evaluation seeds (`2000..2099`) under Common Random Numbers on `GreenSecurityEnv`:

| Metric | Measured Value |
| :--- | :---: |
| **Total Poacher Incursions** | 40 incursions |
| **Mean True-Positive Detections / Episode** | 0.5100 detections |
| **Poachers Detected Before Attacking** | 2 of 40 (**5.00%**) |
| **Mean L1 Coverage Shift (Variant A vs NoDetect)** | 0.0158 (from dynamic animal sightings) |
| **Mean L1 Coverage Shift (Variant Main vs NoDetect)** | 0.0038 |

### Scientific Conclusion:
1. Under Variant A, the game solver's poacher belief channel is disconnected by construction.
2. Even in Variant Main, poachers move swiftly (attacking within 2–3 timesteps), resulting in only 5% of poachers being detected before completing an attack.
3. Therefore, real-time perception cannot meaningfully redirect patrols in this simulator regime; the optimal strategy is dominated by defending static high-value animal cells.

> [!NOTE] Poor-Parameterization & Regime Sensitivity Note
> In this specific simulation regime (5x5 grid, arrival rate 0.20, poachers attacking within 2–3 timesteps), perception is heavily bottlenecked by parameterization: poachers move too fast and arrive too rarely relative to UAV velocity and sensor coverage. This is an artifact of the simulated parameter regime rather than proof that perception cannot assist patrol planning in principle. In regimes with larger areas, slower poacher movement, higher arrival rates, or persistent tracking, real-time perception may play an active interdiction role.
