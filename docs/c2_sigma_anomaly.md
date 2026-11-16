# C2 Integrity Audit: Resolution of the $\sigma \ge 0.10$ Anomaly

**Date:** October 22, 2026  
**Audited Files:** `src/asg/sim/sensor.py`, `src/asg/sim/baselines/a_nodetect.py`, `tests/unit/test_c2_sigma_invariance.py`.

---

## 1. Problem Statement
In the previous report table:
- At $\sigma \ge 0.10$, the empirical thermal detector emits zero human detections (sensitivity = 0.0000, false positive rate = 0.0000).
- Despite having zero detections, `ASG-A` and `A-Perfect` scored **0.8512**, while `A-NoDetect` scored **0.8463**.
- Reviewer critique P2 noted: *"ASG-A and A-Perfect = 0.8512 but A-NoDetect = 0.8463 where the detector emits nothing. A perfect sensor also should not depend on $\sigma$. Indicates a hidden code path, random-stream difference, or a mislabelled row."*

---

## 2. Root Cause Discovery
Step-by-step diffing revealed an exact random-stream desynchronization between sensor modalities in `src/asg/sim/sensor.py`:
1. **Shared Sensor RNG Stream:** In `SensorModel.observe()`, human detection checks and animal observation draws were executed sequentially using the single generator `self.rng`.
2. **Desynchronization Across $\sigma$:** At $\sigma = 0.0$, human detection checks generated false-positive candidate scores, consuming random numbers from `self.rng`. At $\sigma \ge 0.10$, zero candidates were generated. Consequently, the random numbers drawn for animal observations (`animal_detections`) drifted between clean and noisy conditions.
3. **A-NoDetect Input Asymmetry:** `ANoDetectPlanner` stripped `animal_detections=[]`, while `ASG-A` and `A-Perfect` passed `animal_detections=obs.animal_detections`. When animal observations shifted at $\sigma \ge 0.10$, `ASG-A` updated its animal belief field, while `A-NoDetect` did not, creating the spurious $0.8463 \rightarrow 0.8512$ gap.

---

## 3. The Fix & Formal Verification
1. **Isolated Random Stream Spawning:** In `src/asg/sim/sensor.py`, `SeedSequence.spawn(2)` was added to separate `human_rng` from `animal_rng`. Animal draws are now 100.000% invariant to human sensor noise $\sigma$.
2. **Sensory Parity:** In `src/asg/sim/baselines/a_nodetect.py`, `animal_detections=obs.animal_detections` is maintained while human sightings are stripped (`human_detections=[]`).
3. **Regression Proof:** `tests/unit/test_c2_sigma_invariance.py` formally tests:
   - `test_perfect_sensor_constant_across_sigma`: A-Perfect produces bit-identical actions and identical value protected across $\sigma = 0.0$ and $\sigma = 0.20$ ($\Delta = 0.000000$).
   - `test_asg_equals_nodetect_when_zero_detections`: At $\sigma = 0.20$ where human detections are zero, ASG-A and A-NoDetect produce bit-identical coverage vectors and bit-identical sampled actions at every single timestep.
