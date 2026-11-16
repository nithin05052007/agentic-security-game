> **Historical Q&A draft:** Simulator conclusions below predate the corrected evaluator and must be recomputed before being presented as current findings.

# Comprehensive Q&A Preparation: Anticipated Defense & Review Questions

This document prepares the research team to defend the methodology, findings, and trade-offs of the ASG project before peer reviewers and thesis committees.

---

### Q1: "Isn't evaluating planning inside a synthetic simulator circular?"
**Honest Answer:**
* *Yes, the simulation environment is a synthetic abstraction.* The dynamics of animal diffusion and intruder arrivals follow mathematical Poisson and Gaussian mixture models.
* *However, perception parameters are empirical:* Sensor detection sensitivity, false alarm rates, and score distributions are derived directly from empirical evaluation on real aerial thermal video from BIRDSAI.
* *Why this is necessary:* Running hundreds of live UAV flights with actual poachers is physically impossible and dangerous. The simulator provides a controlled testbed to isolate game-theoretic decision algorithms under Common Random Numbers. We explicitly state this as an operational limitation.

---

### Q2: "Why did you switch to Variant A post-hoc?"
**Honest Answer:**
* *Full transparency:* In preliminary runs, the default formulation (Variant Main: $R^a_i = v_i(\epsilon + (1-\epsilon)b_i)$) produced inferior performance compared to static baselines.
* *The mathematical root cause:* Modulating attacker reward by defender detection belief assumed that poachers only value an animal if the defender's drone has spotted them. This caused the defender to assume unspotted high-value cells were uninteresting to the poacher, leaving them unprotected.
* *Variant A ($R^a_i = v_i$):* Re-establishes game-theoretic consistency: poachers care about animal value regardless of whether they have been detected. We report both variants side-by-side in all tables to prevent confirmation bias.

---

### Q3: "Does real-time thermal perception actually help in this benchmark?"
**Honest Answer:**
* *Direct answer from pre-registered Decision Outcome O3:* Under Variant A, real-time camera detections provide zero marginal lift over zero-detection prior diffusion (`ASG-A` = 0.8463 vs `A-NoDetect` = 0.8463).
* *Why:* In a bounded 5x5 reserve with a strong ecological prior $\pi_0$, the optimal Stackelberg patrol allocation is dominated by protecting high-value animal targets. Detections arrive too late or are too sparse to alter the randomized equilibrium coverage.
* *Parameterization Note:* Poachers move swiftly across small grids (attacking in 2–3 steps) while arriving infrequently; only 5.0% are detected prior to attack. The near-zero marginal lift is therefore partly an artifact of this specific simulator parameter regime (fast attackers, narrow domain) rather than a proof that perception cannot help in larger or differently parameterized operational reserves.
* *The scientific value:* This is an important negative result that prevents conservation teams from wasting limited funding on expensive real-time tracking hardware when high-fidelity habitat mapping produces the same defensive protection.

---

### Q4: "Why does reactive pursuit nearly match your game-theoretic planner?"
**Honest Answer:**
* When sensors are clean, reactive tracking immediately chases verified targets. In small grids with few poachers, immediate pursuit achieves high interception rates (0.7990 to 0.8167).
* *The catch:* Reactive pursuit relies heavily on its fallback rule. When blind, if it falls back to the static habitat prior, it effectively behaves like a prior-guided planner. Furthermore, against strategic adversaries who deploy decoys or coordinate multiple entry points, deterministic reactive pursuit is easily exploited, whereas randomized Stackelberg coverage guarantees bounded worst-case protection.

---

### Q5: "Is a dataset of 1,057 images and 33 video sequences sufficient?"
**Honest Answer:**
* Aerial thermal video of wildlife is among the rarest datasets in computer vision due to flight permits, battery limits, and animal scarcity. BIRDSAI is the benchmark standard.
* *Sequence isolation:* We proved that random frame splitting caused 100% video sequence leakage in previous papers. By enforcing sequence-stratified splitting (zero sequence overlap), we established an honest baseline (mAP@0.5 = 0.5105). Evaluating on larger official splits is identified as future work.

---

### Q6: "Can this system run onboard a resource-constrained drone?"
**Honest Answer:**
* *What was measured:* The entire sense-update-plan loop runs in 75.22 ms (13.3 FPS) on a single laptop CPU core.
* *Drone deployment:* Fixed-wing or quadrotor UAVs carrying embedded companion computers (such as an NVIDIA Jetson Orin Nano or Raspberry Pi 5) could comfortably execute this pipeline. However, we claim only what was measured locally; hardware flight testing is listed under future work.

---

### Q7: "What did the human researcher do versus the AI assistant?"
**Honest Answer:**
* The human researcher defined the scientific scope, audited the mathematical formulations, diagnosed the simulator confound, formulated the pre-registered decision rules, and verified the empirical code.
* The AI assistant functioned as an interactive pair programmer executing refactorings, running simulation sweeps, computing bootstrap confidence intervals, and assembling documentation under strict review-driven controls.
