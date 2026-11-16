# C3 Integrity Audit: B1 (PAWS-Style Static SSE) versus A-NoDetect

**Date:** October 22, 2026  
**Audited Files:** `src/asg/sim/baselines/b1_static_sse.py`, `src/asg/sim/baselines/a_nodetect.py`, `scripts/inspect_c3_differences.py`.

> **Result status:** The numerical comparisons in this audit are historical simulator results. The evaluator has since been corrected; rerun before treating these values as current evidence.

---

## 1. Mathematical & Parameter Diff on Identical Seed (Seed 2000)

| Parameter / Payoff Component | Legacy `B1_Static_SSE` | `A-NoDetect` | `B1` under Variant A |
| :--- | :---: | :---: | :---: |
| **Payoff Formulation** | Variant Main ($R^a = v(\epsilon + (1-\epsilon)b_0)$) | Variant A ($R^a = v$) | Variant A ($R^a = v$) |
| **Capture Penalty ($c_{\text{pen}}$)** | $2.0$ | $1.0$ | $1.0$ |
| **Defender Gain ($g_{\text{gain}}$)** | $1.0$ | $1.0$ | $1.0$ |
| **Attacker Reward ($R^a_i$)** | $0.145 \cdot v_i$ | $v_i$ | $v_i$ |
| **Defender Penalty ($P^d_i$)** | $-v_i$ | $-v_i$ | $-v_i$ |
| **Solver** | `solve_origami` | `solve_origami` | `solve_origami` |
| **Sampler** | `sample_comb_patrol` | `sample_comb_patrol` | `sample_comb_patrol` |
| **Coverage Profile** | Near-uniform ($c_i \approx 0.0628$) | Top-target concentration | Top-target concentration |
| **Max Difference vs `A-NoDetect`** | $\Delta = 0.628$ | **$0.000000$ (Bit-identical)** | **$0.000000$ (Bit-identical)** |

---

## 2. Explanation of the Previous +0.278 Gap

In the previous report:
- `A-NoDetect` scored **0.8463**.
- `B1_Static_SSE` scored **0.5682**.
- Headline claim was stated as: `+0.2781 over PAWS-style static SSE`.

### Root Cause:
This gap was **entirely a payoff formulation artifact**, not an algorithmic or perception advantage:
1. Legacy B1 defaulted to `variant_a=False` and $c_{\text{pen}}=2.0$. Because $b_0 = 0.05$, the attacker's reward was suppressed by an order of magnitude ($R^a \approx 0.145 \cdot v$).
2. This flattened the Stackelberg equilibrium, spreading patrols thin across low-value cells.
3. When B1 is evaluated under the identical payoff formulation (Variant A, $R^a = v, c_{\text{pen}} = 1.0$), **`B1_VarA` produces coverage bit-for-bit identical to `A-NoDetect`** ($\Delta = 0.000000$).

### Reporting Action:
1. We add `B1_Static_SSE_VarA` (which achieves **0.8463**, exactly matching `A-NoDetect`).
2. We retain the old row as `B1_Static_SSE_Main (legacy)` (0.5682).
3. The headline "+0.278 over PAWS" is **completely removed**, and the text explicitly states that the gain was due to payoff modeling, confirming Decision Outcome O3.
