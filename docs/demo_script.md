> **Historical runbook:** The split, simulator evaluator, and E6 variant wiring were corrected after this script was written. Do not present its benchmark claims or timed performance as current evidence. The live flow also requires external model weights and dataset files.

# 7-Minute Live Demo Runbook & Script

**Target Duration:** Exactly 7 minutes  
**Format:** Live Screen + Interactive Dashboard + Swagger API  
**Pre-Requisites:** Docker Compose running or local Streamlit + FastAPI pre-started; browser tab open at `http://localhost:8501`.

---

## Scripted Scene Progression

### Scene 1: Problem & Motivation (0:00 – 0:45)
* **Visual:** Museum-guard analogy slide on screen.
* **Spoken Narrative:**
  > *"Imagine a wildlife reserve the size of Manhattan patrolled by two UAVs. If the drones fly fixed routes, poachers wait for them to pass. If the drones react only to what they see, thermal dropouts and canopy cover leave poachers free to slaughter endangered animals. Today we demonstrate ASG: an end-to-end framework integrating deep thermal infrared perception, 2D Bayesian belief tracking, and game-theoretic patrol planning."*

### Scene 2: System Architecture & Thermal Inference (0:45 – 1:30)
* **Visual:** Dashboard: Raw BIRDSAI thermal frame with bounding boxes and calibrated class probabilities.
* **Spoken Narrative:**
  > *"Here is a BIRDSAI thermal frame processed by YOLO26. The inference pipeline applies the persisted Platt score transform before passing confidence into the belief filter. The old E2 isotonic comparison was not the deployed calibrator and must be rerun on the corrected split before making a calibration-improvement claim."*

### Scene 3: Spatial Belief & Patrol Coverage (1:30 – 2:30)
* **Visual:** Dashboard: Spatial threat belief heatmap alongside game-theoretic patrol allocation map.
* **Spoken Narrative:**
  > *"When a detection arrives, it doesn't just trigger an alarm—it updates a 2D Bayesian log-odds spatial filter. Gaussian diffusion models poacher transit, while prior relaxation gently returns unobserved cells to baseline. The ORIGAMI solver computes a security-game solution; any quoted timing is from a historical isolated solver benchmark, not this live pipeline."*

### Scene 4: Side-by-Side Live Planners on Identical Seed (2:30 – 3:30)
* **Visual:** Dashboard: Side-by-side display of Uniform, PAWS Static SSE, ASG, and Oracle running simultaneously on seed `2026`.
* **Spoken Narrative:**
  > *"Because we use Common Random Numbers, all four planners experience the exact same poacher intrusions and animal movements. The historical planner comparison needs to be rerun with the corrected evaluator before drawing an interdiction conclusion."*

### Scene 5: Interactive Noise Slider (3:30 – 4:15)
* **Visual:** Move noise slider from $\sigma=0.0$ to $\sigma=0.20$. Detections vanish; spatial belief smoothly persists.
* **Spoken Narrative:**
  > *"Watch what happens when thermal sensor noise increases. The prior noise sweep is historical and must be rerun with the corrected evaluator before making claims about protection during sensor dropouts."*

### Scene 6: REST API Call & Performance (4:15 – 5:00)
* **Visual:** Terminal or Swagger UI (`http://localhost:8000/docs`): Execute `POST /plan`.
* **Spoken Narrative:**
  > *"The API exposes a `POST /plan` route that returns cell coverage and a sampled cell assignment. Container execution and end-to-end latency have not been verified."*

### Scene 7: Results, Pre-Registered Decision, & Q&A (5:00 – 7:00)
* **Visual:** Summary table showing 100-seed paired benchmark results.
* **Spoken Narrative:**
  > *"The archived 100-seed results are historical and must be regenerated with the corrected evaluator before presentation. The current evidence does not support a refreshed benchmark conclusion. Thank you, and I welcome your questions."*
# Historical calibration claim notice

This script's ECE improvement claim describes isotonic calibration on the old test split.
The API and planner currently use the persisted Platt calibrator, which had higher ECE
than raw scores in that historical comparison. Do not present the old percentage as a
deployed improvement; rerun E2 on the corrected split first.

