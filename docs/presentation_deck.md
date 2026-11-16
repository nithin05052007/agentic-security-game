# 10-Slide Deck Outline: Agentic Security Game (ASG)

**Presentation Time:** 10 to 12 minutes  
**Target:** Academic / Workshop Committee (AAMAS / GameSec / CV4Animals)  

> **Draft status:** Detector and simulator findings are historical pending reruns on the corrected split and evaluator. Do not present these numbers as current results or deployment evidence.

---

### Slide 1: Title & Overview
* **Title:** When Does Perception Help Patrol Planning? An Empirical Analysis of Attacker-Model Misspecification, Ecological Priors, and Sensor Quality in Aerial Security Games
* **Authors & Affiliation:** Research Team
* **One-Sentence Hook:** We investigate whether real-time thermal camera sightings genuinely improve game-theoretic UAV patrol planning over baseline ecological habitat priors.

---

### Slide 2: The Operational Problem (Anti-Poaching UAVs)
* Global wildlife poaching crisis; UAVs with thermal cameras deployed in African reserves.
* Operational challenges: Low resolution, thermal noise, high canopy occlusion, and strategic poachers who learn patrol schedules.
* The dilemma: Should drones react greedily to sightings, or randomize patrols via game theory?

---

### Slide 3: End-to-End System Pipeline
* Diagram: Raw Aerial Thermal Video $\to$ Calibrated YOLO26n $\to$ 2D Spatial Bayesian Belief Filter $\to$ Fast Exact ORIGAMI Game Solver $\to$ Discrete Patrol Sampler.
* Real-time efficiency: 75.2 ms per frame (13.3 FPS on a standard CPU).

---

### Slide 4: Scientific Integrity & The Simulator Confound
* The Confound: In preliminary benchmarks, detector-free planners showed varying scores across noise levels.
* The Cause: Shared pseudo-random number generator desynchronized world and poacher trajectories when sensor noise changed.
* The Fix: Common Random Numbers (CRN) using 4 decoupled streams (`SeedSequence.spawn(4)`). Proved 100.000% bit-identical invariance across all noise levels.

---

### Slide 5: The Payoff Mapping Bottleneck
* Formulation Challenge: How should real-time threat belief $b_i$ enter the game payoffs?
* The Flaw in Variant Main: $R^a_i = v_i(\epsilon + (1-\epsilon)b_i)$ assumed unspotted cells have low attacker value; the defender left high-biodiversity targets exposed!
* The Resolution (Variant A): $R^a_i = v_i$. Restores game consistency; ASG protected value jumps from **0.4243 to 0.8463**.

---

### Slide 6: Pre-Registered Decision Rule & The Decisive Test
* Locked Decision Rule: Does perception add value over baseline prior diffusion?
* Decisive Planners: ASG-A, A-NoDetect (blind), A-Perfect (ideal sensor), A-Shuffled (scrambled coordinates).
* **The Decision Outcome (O3):** A-NoDetect scores 0.8463, matching ASG-A (0.8463) and A-Perfect (0.8463).
* Finding: When payoff modeling is sound, baseline ecological priors ($\pi_0$) dominate real-time thermal sightings.

---

### Slide 7: High-Powered 100-Seed Paired Benchmark
* 100 Frozen Seeds (`2000..2099`), paired differences with 95% bootstrap CIs:
  * vs Uniform ($B_0$): **+0.3283** ($p < 10^{-6}$)
  * vs PAWS Static SSE ($B_1$): **+0.2781** ($p < 10^{-6}$)
  * vs Value-Greedy ($B_8$): **+0.4089** ($p < 10^{-6}$)
  * vs Reactive Pursuit ($B_2$): **+0.0474** ($p = 0.0490$)
  * vs A-NoDetect: **+0.0000** (CI [0.0000, 0.0000])

---

### Slide 8: Simulated Path-Planning Extension
* A separate path-planning extension models grid-step and battery constraints in simulation.
* No physical flight tests or UAV hardware validation have been performed.
* Robust interval-game results are historical simulation results and require protocol review before presentation.

---

### Slide 9: Service Components (Container Verification Pending)
* FastAPI microservice + Streamlit operator dashboard.
* Containerized with Docker Compose (`docker compose up`).
* Local API integration and headless dashboard checks pass on Windows outside the sandbox; Linux CI is configured to run them too.
* Verified 100% byte-identical preservation of legacy baseline scripts.

---

### Slide 10: Conclusion & Practical Recommendations for Conservation
* **Takeaway 1:** The historical benchmark suggested ecological priors were influential; rerun before treating this as a current finding.
* **Takeaway 2:** Historical planner comparisons are pending rerun with the corrected evaluator.
* **Takeaway 3:** Report protocol corrections and limitations alongside any future results.
