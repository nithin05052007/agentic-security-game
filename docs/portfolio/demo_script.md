> **Historical demo draft:** The evaluator, data split, and E6 wiring have since been corrected. Reported findings require reruns; do not present the old numbers as current evidence or deployment results.

# 3-Minute Video Demonstration Script & Recording Checklist

**Project:** ASG (Agentic Security Game)  
**Target Duration:** Exactly 3 minutes (180 seconds)  
**Deliverable:** Portfolio video demonstration for reviewers, faculty, and practitioners.

---

## 1. Pre-Recording Checklist

Before starting screen recording (OBS Studio / Loom / Camtasia, 1080p, 60 FPS):

- [ ] **Virtual Environment Active:** `.\venv\Scripts\activate` in terminal.
- [ ] **Test Parity Check:** Run `pytest tests/unit/test_api.py tests/unit/test_sim.py` to confirm clean test passes.
- [ ] **Terminal 1 (FastAPI Service):**
  ```powershell
  uvicorn asg.serve.api:app --host 0.0.0.0 --port 8000
  ```
  Verify `http://localhost:8000/health` returns `{"status":"ok","detector_ready":true}`.
- [ ] **Terminal 2 (Streamlit UI):**
  ```powershell
  streamlit run src/asg/serve/dashboard.py
  ```
  Open browser at `http://localhost:8501`.
- [ ] **Terminal 3 (Interactive Demo / Replay):** Ready for live commands.
- [ ] **Browser Tabs Arranged:**
  - Tab 1: Streamlit Dashboard (`http://localhost:8501`)
  - Tab 2: FastAPI Swagger Docs (`http://localhost:8000/docs`)
  - Tab 3: Generated Plot `results/E5/fig_e5_main_benchmark.png`
- [ ] **Audio Check:** Clear microphone input with noise cancellation enabled.

---

## 2. Minute-by-Minute Demonstration Script

```
+---------------------------------------------------------------------------------------+
| TIME      | VISUAL DISPLAY                     | SPOKEN AUDIO / VOICEOVER             |
+---------------------------------------------------------------------------------------+
| 0:00-0:30 | Title slide + Thermal flight clip  | Problem Motivation & Leakage Trap    |
| 0:30-1:15 | Streamlit Dashboard Live Replay    | Calibrated Perception & Belief Heatmap|
| 1:15-1:55 | Game Solver Execution & Waypoints  | ORIGAMI Optimization & Comb Sampling |
| 1:55-2:35 | Benchmark Plots (E3, E4, E5)       | Statistical Results & Honest Findings|
| 2:35-3:00 | API Docs & Code Architecture   | Prototype Components & Summary    |
+---------------------------------------------------------------------------------------+
```

---

### [0:00 – 0:30] Introduction & The Core Problem
**Visual:** Show title slide ("ASG: Closed-Loop Spatial Stackelberg Security Games for Anti-Poaching UAVs"), transitioning to raw aerial thermal infrared video clip from BIRDSAI.

**Voiceover:**
> *"Poaching threatens wildlife worldwide, but deploying autonomous surveillance drones in conservation reserves is notoriously difficult. Raw thermal imagery suffers from noise, blooming, and intermittent canopy occlusions. Furthermore, previous academic benchmarks suffered from a critical flaw: 100% video sequence leakage across train and test sets, exaggerating true detector performance.*  
> *Today, we introduce ASG—a research prototype for security-game patrol planning that bridges deep thermal computer vision with real-time Stackelberg game theory."*

---

### [0:30 – 1:15] Calibrated Perception & 2D Bayesian Spatial Belief
**Visual:** Switch to the Streamlit Dashboard (`http://localhost:8501`). Show bounding boxes and their raw and Platt-calibrated confidence values. Do not present the historical isotonic ECE comparison as a deployed improvement; the current calibration evaluation is pending a rerun on the corrected split.

**Voiceover:**
> *"Here on our interactive dashboard, we are streaming BIRDSAI thermal footage through YOLO26n. Detection scores are transformed with the persisted Platt calibrator before they update the belief filter. Our earlier E2 comparison showed that isotonic performed better than Platt on an old test split, but that comparison does not establish deployed calibration quality; we are rerunning E2 against the corrected split."*  
> *Rather than relying on naive heuristic decay, detections feed directly into a 2D spatial Bayesian belief filter. Notice how animal presence diffuses across adjacent cells with parameter lambda equals 0.10. Even when high thermal sensor noise causes instantaneous detections to drop out, our spatial memory tracks where the herd is moving."*

---

### [1:15 – 1:55] Fast Exact ORIGAMI Game Solver & Comb Sampling
**Visual:** Point to the patrol coverage panel. Avoid quoting solver timing or describing sampled cells as flight waypoints; those claims are not established by this historical demo draft.

**Voiceover:**
> *"The code includes an ORIGAMI solver and a marginal-preserving sampler. Historical isolated solver timings favored ORIGAMI on tested small grids, but those benchmarks do not establish dynamic flight performance. In the simulator, the sampler produces discrete cell assignments rather than flight routes."*

---

### [1:55 – 2:35] Empirical Validation & Honest Science
**Visual:** Switch to Tab 3 showing the benchmark figures: `results/E3/fig_e3_belief_ablation.png`, `results/E4/fig_e4_solver_scaling.png`, and `results/E5/fig_e5_main_benchmark.png`. Highlight the noise sweep comparison.

**Voiceover:**
> *"The figures shown here are historical. Detector-dependent and simulator results predate corrections to the split and evaluator; E6 also used the wrong payoff variant in one row. We are not presenting these values as current evidence. Reruns are required before drawing benchmark conclusions."*

---

### [2:35 – 3:00] Prototype Components & Conclusion
**Visual:** Show the API docs only when the service and model weights are available. Do not display historical test counts as current verification.

**Voiceover:**
> *"ASG is a research prototype for thermal perception and cell-based patrol planning. A historical local benchmark measured a 75-millisecond single-frame pipeline, but it did not test sustained video or UAV deployment. The detector and simulator results are being reevaluated after corrections to the data split and simulator handoff. Thank you."*

---

## 3. Post-Recording Quality Checklist
- [ ] Audio levels are balanced (no clipping, background hiss eliminated).
- [ ] Font size in code editor, browser, and terminal is easily legible at 1080p.
- [ ] All claims and metrics match `results/` artifacts exactly.
- [ ] Total video duration is within 2:50 – 3:05.
# Historical demo script

This script refers to detector calibration and split-dependent metrics produced before
the current whole-sequence split was installed. Refresh the metrics and demo assets before
presenting those claims. See `../walkthroughs/phase-1-sequence-split-correction.md`.

