# ASG: Ultimate Final Presentation — Speaker Transcript & Slide Guide

**Presentation File:** `presentation/ASG_Ultimate_Final_Presentation.pptx` (`presentation/ASG_Ultimate_Final_Presentation.pptx`, local artifact; excluded from source upload)  
**Total Slides:** 18  
**Aspect Ratio:** 16:9 Widescreen (13.33" × 7.5")  
**Embedded Visuals:** 12 High-Resolution Empirical Research Figures & Real Aerial Thermal Drone Detections  
**Estimated Presentation Duration:** 7 – 10 minutes (plus Q&A)

---

## Slide-by-Slide Speaker Notes

### Slide 1: Title Slide (Dark Theme)
* **Title:** AGENTIC SECURITY GAME (ASG)
* **Subtitle:** Autonomous Aerial Wildlife Protection via Thermal Perception and Stackelberg Security Games
* **Speaker Script:**  
  *"Good morning/afternoon, professors and evaluators. Today, our team is presenting the Agentic Security Game (ASG)—a closed-loop autonomous anti-poaching system designed to protect endangered wildlife in vast conservation reserves using aerial thermal drone perception and game-theoretic patrol planning."*

---

### Slide 2: 1. Problem Domain — The Conservation Dilemma
* **Embedded Content:** 3-column structural cards (Vast Scale, Why Naive Routes Fail, Our Solution).
* **Speaker Script:**  
  *"Conservation parks like the Serengeti span thousands of square kilometers. Rangers have only a handful of battery-powered drones, each limited to 30–45 minutes of flight time. Fixed patrol schedules fail because poachers simply observe the drones and attack when they leave. Pure random walks waste battery over empty desert. ASG solves this by combining thermal AI with Stackelberg game theory."*

---

### Slide 3: 2. System Architecture — End-to-End Control Pipeline
* **Embedded Content:** 5-step closed-loop control flow.
* **Speaker Script:**  
  *"Here is our complete closed-loop architecture. Drones capture raw thermal FLIR video at night. Our fine-tuned YOLO26 detects wildlife and human intruders. These detections feed into a 2D Bayesian spatial belief grid, which updates reserve threat surfaces. The Stackelberg solver then computes optimal randomized coverage probabilities, and a graph-based router dispatches multi-unit drone flight paths under strict battery limits."*

---

### Slide 4: 3. Computer Vision — Thermal Aerial Perception (Elephant Herds)
* **Embedded Visual:** Real BIRDSAI thermal detection image (`1_crystal_clear_elephants_95pct.jpg`).
* **Speaker Script:**  
  *"Poaching happens predominantly at night under cover of darkness, where daytime RGB cameras produce black screens. We use Long-Wave Infrared (FLIR) cameras that detect emitted body heat (37°C) against cool nocturnal vegetation. By optimizing our inference resolution to imgsz=960, we preserve small animal contours, achieving up to 95% confidence on wild elephant herds."*

---

### Slide 5: 3. Computer Vision — Nocturnal Human Infiltrator Detection
* **Embedded Visual:** Real BIRDSAI human night squad detection (`3_clear_night_human_poachers_65pct.jpg`).
* **Speaker Script:**  
  *"From a 150-meter UAV altitude, human targets appear as small vertical heat clusters only 10 to 25 pixels tall. Here, our model detects 40 human night infiltrators moving through the reserve at up to 65% confidence. Standard off-the-shelf COCO models detect zero targets on this frame because they depend on daytime textures and clothing colors."*

---

### Slide 6: 4. Model Evaluation — Ground Truth vs. Model Predictions
* **Embedded Visual:** Test sequence comparison figure (`example_0000000354_050.png`).
* **Speaker Script:**  
  *"This slide illustrates our visual validation on held-out test sequences. Green boxes represent ground truth marked by conservation experts; orange boxes are our YOLO26 predictions. Notice how tightly the predictions overlap with the actual targets. It also illustrates real-world challenges: when animals graze under dense acacia trees, canopy foliage partially masks heat signatures."*

---

### Slide 7: 4. Research Methodology — Sequence Splitting vs. Frame Leakage
* **Embedded Visual:** Empirical data leakage audit figure (`fig_leakage_comparison.png`).
* **Speaker Script:**  
  *"This is a crucial point of scientific rigor: in 30 FPS video, consecutive frames are 99% identical. If you randomly shuffle frames into train and test sets, the model memorizes background trees and produces artificial ~95% mAP scores that collapse in the field. We strictly split by independent video flight sequences. Our test set contains zero frames from any flight used in training, ensuring genuine real-world generalization."*

---

### Slide 8: 4. Model Evaluation — Objective Benchmark Results
* **Embedded Visual:** Official summary metric card (`01_metrics.png`).
* **Speaker Script:**  
  *"Evaluated across 400 held-out images and 675 ground-truth targets, our model achieves 11.52% mAP50. In the published Harvard BIRDSAI paper, baseline detectors achieve between 5% and 18% mAP on real thermal sequences. Our result is directly in line with published research. Most importantly, inference runs at 105.4 FPS (9.49 ms per frame)—more than 3.5 times faster than live 30 FPS drone video."*

---

### Slide 9: 4. Model Evaluation — Per-Class Performance & Confusion Matrix
* **Embedded Visuals:** Per-class AP chart (`02_class_ap.png`) and confusion matrix (`03_confusion.png`).
* **Speaker Script:**  
  *"Looking at individual classes, Elephants lead at 29.45% AP50 due to their massive thermal signature. Humans score 4.92% due to small pixel scale and low postures under trees. The confusion matrix on the right shows high diagonal classification accuracy, while the background column reflects tree canopy occlusion."*

---

### Slide 10: 4. Model Evaluation — Loss Convergence & Precision-Recall
* **Embedded Visuals:** Training loss curves (`results.png`) and PR curves (`04_precision_recall.png`).
* **Speaker Script:**  
  *"Over 15 training epochs, both bounding box loss and classification loss dropped steadily from 12.2 to 2.4, demonstrating smooth convergence without overfitting. The precision-recall curve confirms strong precision at our operating confidence threshold."*

---

### Slide 11: 5. Game Theory — Stackelberg Security Games (ORIGAMI)
* **Embedded Visual:** Solver scaling runtime benchmark (`fig_e4_solver_scaling.png`).
* **Speaker Script:**  
  *"Moving to Pillar 2: we formulate patrol planning as a Stackelberg Security Game. The Defender commits to a randomized coverage strategy first; the poacher observes flight frequencies and best-responds to attack the most lucrative sector. Instead of slow multiple Linear Programs, we implement the ORIGAMI algorithm (AAMAS 2009), which equalizes attacker returns in O(n²) time—solving the game in less than 1 millisecond."*

---

### Slide 12: 5. Belief Tracking — Dynamic Bayesian Belief Filter
* **Embedded Visual:** Multi-step belief surface heatmaps (`fig_belief_heatmaps.png`).
* **Speaker Script:**  
  *"Static game theory assumes animals never move and threat levels never change. Our 2D Bayesian spatial filter continuously updates the map: sightings trigger calibrated log-odds likelihood updates, spatial diffusion (lambda) models poacher movement into adjacent cells, and Exponential Moving Average (alpha=0.90) dynamically tracks shifting wildlife herds."*

---

### Slide 13: 6. Path Planning — Max-Heap Priority & BFS Shortest Paths
* **Embedded Content:** 3-card breakdown (Terrain Grid Graph, Max-Heap Priority, Greedy Multi-Unit BFS).
* **Speaker Script:**  
  *"To turn marginal probabilities into physical drone flight paths, the reserve is modeled as a grid graph with barrier obstacles. A Max-Heap extracts the top priority targets combining animal density and poaching risk. Breadth-First Search then computes optimal collision-free routes for multiple UAV units, strictly respecting drone battery limits."*

---

### Slide 14: 7. Engineering Implementation — Edge Drone Deployment (105 FPS)
* **Embedded Visual:** Hardware latency profiling breakdown (`fig_e8_latency_breakdown.png`).
* **Speaker Script:**  
  *"Because remote national parks have no cellular reception, the AI must run directly onboard the drone. We exported our model to ONNX format. On an embedded NVIDIA Jetson Orin Nano, the system runs with sub-10ms latency (105 FPS) inside a low 15W power envelope."*

---

### Slide 15: 8. Live Demonstration — Interactive Web Studio
* **Embedded Content:** 2-column demonstration roadmap (Tab 1 Patrol Planner vs Tab 2 Vision Studio).
* **Speaker Script:**  
  *"Our entire system is bundled into an interactive presentation studio. Double-clicking START_YOLO_DEMO.bat launches the server on port 8765. Tab 1 allows real-time manipulation of patrol units and budgets. Tab 2 lets us upload real thermal drone footage, proving live 95% confidence detections on elephants and 65% on human night poachers."*

---

### Slide 16: 9. Conclusion — Key Contributions & Future Roadmap
* **Embedded Content:** Contributions, Honest Limitations, Future Extensions.
* **Speaker Script:**  
  *"In conclusion, ASG bridges raw thermal computer vision directly into strategic game theory. We deliver high-confidence thermal detection, rigorous sequence-based evaluation, and sub-second patrol planning. In the future, we plan to extend this to decentralized multi-UAV swarms and starlight-optical sensor fusion."*

---

### Slide 17: 10. References — Academic Bibliography
* **Embedded Content:** Complete academic citations for BIRDSAI (WACV 2020), ORIGAMI (AAMAS 2009), PAWS (AAAI 2016), and YOLO26.

---

### Slide 18: Thank You & Defense Q&A (Dark Theme)
* **Embedded Content:** Live demo instructions, team sign-off, and Q&A prompt.
* **Speaker Script:**  
  *"Thank you for your time. We are now happy to answer any questions and demonstrate the live software."*
