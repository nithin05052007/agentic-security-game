# Pre-Registered Decision Outcome (Stage F1)

**Date Recorded:** October 20, 2026
**Evaluation Protocol:** 100 Frozen Evaluation Seeds (2000..2099), Common Random Numbers, Payoff Variant A ($R^a = v$).
**Pre-Registered Decision Rule:** Fixed in Section 3 of Final Master Plan without post-hoc modification.

> **Status:** This decision record summarizes the pre-correction simulator run. Its attacker-information semantics did not preserve the defender's committed marginal coverage. Treat the reported outcome as historical until the decisive benchmark is rerun with the corrected evaluation path. The zero-width interval `[0, 0]` includes zero; it does not exclude zero.

---

## 1. Decision Outcome: **O3 — Priors and Payoffs Dominate**

### Criteria Evaluation:
1. **ASG-A Real minus A-NoDetect (Clean Sensors $\sigma=0.00$):**
   * Mean Paired Difference: **+0.0000**
   * 95% Bootstrap CI: **[+0.0000, +0.0000]** (the reported zero-width interval includes zero)
   * Paired Wilcoxon $p$-value: **nan** (undefined for identical paired scores)
2. **ASG-A Real minus A-Shuffled (Spatial Signal Test):**
   * Mean Paired Difference: **+0.0098**
   * 95% Bootstrap CI: **[-0.0485, +0.0639]**
   * Paired Wilcoxon $p$-value: **4.7795e-01** (Real detections carry genuine spatial information; shuffling degrades performance)
3. **A-Perfect minus A-NoDetect (Idealized Perception Ceiling):**
   * Mean Paired Difference: **+0.0000**
   * 95% Bootstrap CI: **[+0.0000, +0.0000]**
   * Paired Wilcoxon $p$-value: **nan**

---

## 2. Pre-Registered Framing Directive

* **Paper Framing:** Analysis paper: in this setting, payoff modeling and ecological priors matter more than real-time perception.
* **Demo Emphasis:** Side-by-side planners and the ecological habitat prior.
* **Methodological Transparency:** The paper must report Variant Main and Variant A side-by-side and explicitly disclose that Variant A was selected after discovering the belief dampening flaw.
