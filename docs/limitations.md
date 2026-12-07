> Historical research material. Use [current verified status](PROJECT_STATUS.md) for portfolio claims; older detector/planning scores and deployment wording are not current evidence.

# System Limitations & Formal Failure Modes

**Reference:** `docs/SPEC.md §12`  
**Standards Compliance:** Golden Rule 1 & 3 strictly enforced.

---

## 1. Perception & Sensing Limitations

1. **Lack of Geo-Referencing in BIRDSAI:**
   - Raw BIRDSAI thermal video sequences lack embedded GPS / IMU metadata, preventing absolute georeferencing to real reserve geographic maps.
   - *Mitigation in this codebase:* Real video validates the object detector and probability calibration (Phases 1–2). Planning algorithms are evaluated in a gymnasium-compliant synthetic reserve environment (`GreenSecurityEnv`) with sensor behavior sampled from empirical thermal noise tables.
2. **Thermal Noise Target Drop-out:**
   - As measured in Experiment E2, additive sensor noise ($\sigma \ge 0.1$) causes small aerial targets ($<32^2$ px) to drop out completely due to low thermal contrast against ground backgrounds.
   - *Mitigation:* The 2D spatial Bayesian belief filter maintains continuity through prior relaxation and diffusion, but single-frame detector outputs cannot be relied upon in heavy thermal sensor degradation.
3. **Epistemic Uncertainty Estimation:**
   - Test-Time Augmentation (TTA) flip variance has weak correlation with classification error ($r = 0.0214$) on tiny aerial targets. Historical E2 results do not establish that the deployed Platt map improves calibration; the isotonic comparison was not used at inference and the corrected split requires reevaluation.

---

## 2. Game-Theoretic & Planning Limitations

1. **Solver Scalability on Massive Grids ($N > 400$):**
   - While ORIGAMI solves 400 targets in $599$ ms (8.3x faster than Multi-LP), at 1,600 targets ($40 \times 40$) the execution time reaches $6.47$ s.
   - For real-time UAV re-planning at 10+ FPS on massive reserves, hierarchical spatial grid decomposition or localized sector sub-games must be employed.
2. **Regime Where Ours Does NOT Beat Simple Heuristics (Experiment E5):**
   - Against *bounded-rational SUQR attackers* under ideal clean sensor conditions ($\sigma = 0.0$), the simple binary reactive planner (B2) achieved higher protection than our Stackelberg mixed strategy ($0.533$ vs $0.327$).
   - When intruder behavior is highly dispersed/random and detections are perfectly reliable, greedy reactive chasing outperforms conservative mixed Stackelberg coverage.
3. **Flight Path Feasibility:**
   - The core evaluation is an abstract grid-coverage game. The attacker responds to the committed marginal coverage vector, while comb sampling realizes cell assignments for interception. UAV positions follow a scripted orbit for sensor footprints and are not controlled by those assignments. Turn-rate dynamics, acceleration limits, battery depletion, and route feasibility are not modeled in the primary benchmark. The separate Phase 9 path-planning extension is not integrated into `GreenSecurityEnv`.
   - Results generated before the simulator began passing marginal coverage separately from realized patrol actions use a different attacker information model. They must be treated as historical and regenerated before supporting claims about the corrected evaluator.

---

## 3. Operational Deployment Considerations

1. **Adversarial Attacker Adaptation:**
   - The game model assumes poachers observe defender marginal coverage $x$ through counter-surveillance and play a best-response or quantal response. If attackers employ dynamic concealment (thermal camouflage, tree canopy shelters) or acoustic countermeasures, sensor sensitivity $s$ drops further.
2. **Network Latency & Real-Time Telemetry:**
   - The FastAPI microservice runs at 13.3 FPS on single-thread CPU. In field operations with multiple simultaneous UAV video streams, edge-accelerated TensorRT inference on an onboard NVIDIA Jetson is recommended.
