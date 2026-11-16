# PerceptGuard: PPT content

This follows the 15-slide topic order of the supplied sugarcane presentation. Replace the sugarcane subject and Grad-CAM material with the content below. Bracketed identity fields need your details. Results use completed, logged runs. Do not write 90% accuracy: it has not been achieved.

## Slide 1 — Title

**PerceptGuard: Wildlife Monitoring and Patrol Planning**

**Using YOLO26, Stackelberg Game Theory and DSA**

Thermal object detection and a simulation of sensor-driven ranger interception

Team members: [Names and register numbers]
Department / institution: [Details]
Course: Data Structures and Algorithms
Guide: [Professor's name]

Presenter note: This is an academic prototype. The project contains actual model inference and a separate synthetic forest simulation.

## Slide 2 — 1. Abstract

- This project studies wildlife monitoring and patrol allocation with limited resources.
- YOLO26 detects human and animal objects in thermal images and returns bounding boxes with class scores.
- A Stackelberg security game allocates randomized coverage to animal target cells.
- In an editable forest simulation, CCTV and drones report sightings, and ground rangers use BFS routes to intercept simulated poachers.
- Saved metrics and mission logs document both successful outcomes and limitations.

Presenter note: Actual webcam/video inference is available as a separate demonstration. Synthetic sensors in the forest do not run YOLO on rendered sprites.

## Slide 3 — 2. Problem Statement

**Problem**

A limited ranger team cannot continuously protect every wildlife location. Fixed patrol patterns can become predictable, while thermal imagery contains small and difficult targets.

**Objectives**

- Detect and locate human and animal objects using YOLO26.
- Allocate limited ranger coverage using an exact Strong Stackelberg Equilibrium solver.
- Demonstrate sensor reports, coordinated dispatch and shortest-path interception.
- Evaluate detection quality and report simulated mission outcomes separately.

**Scope:** a classroom prototype with synthetic pursuit, rather than an autonomous field enforcement system.

## Slide 4 — 3. Related Research Papers

| Author / year | Research | Relevance to this project |
|---|---|---|
| Bondi et al., 2020 | BIRDSAI: A Dataset for Detection and Tracking in Aerial Thermal Infrared Videos. WACV. | Provides the thermal aerial imagery and annotations used for detector development. |
| Conitzer and Sandholm, 2006 | Computing the Optimal Strategy to Commit to. ACM EC. | Explains strategic commitment by a leader before a follower responds. |
| Fang et al., 2016 | Deploying PAWS: Field Optimization of the Protection Assistant for Wildlife Security. IAAI. | Shows how security games support wildlife patrol planning under real operational constraints. |

**Research gap addressed in the classroom prototype:** a demonstrable combination of thermal detection, static game allocation and editable DSA-based ranger response.

Presenter note: These are conference papers. Use “Related Research Papers” rather than labelling all of them journal papers. PAWS is related work, not a system we reproduced or proved superiority over. Full source links appear on Slide 14.

## Slide 5 — 4. Methodology: End-to-end Flow

**Detector workflow**

1. Prepare the annotated dataset.
2. Separate whole videos into train, validation and test splits.
3. Train YOLO and select a checkpoint using validation.
4. Evaluate the checkpoint on test images and inspect prediction examples.

**Forest simulation workflow**

1. Define the map, animal values and threat inputs.
2. Construct payoffs and solve for Stackelberg coverage.
3. Sample patrol destinations and generate sensor sightings.
4. Assign rangers and calculate BFS interception routes.

- Training, validation and test videos remain separate.
- The vision demo displays real model predictions.
- The forest simulation generates its own synthetic sightings.

Presenter note: The diagram has two branches. Do not connect the laptop camera directly to a real poacher identity or claim that live YOLO detections automatically drive the forest's sensor reports. Thermal replay also has an illustrative image-grid DSA mapping, not GPS navigation.

## Slide 6 — 4. Methodology: YOLO26 Detection Architecture

**Architecture:** input image, backbone, multi-scale feature fusion and detection head.

**Output:** bounding boxes, predicted classes and confidence scores.

- The backbone extracts visual features from the input image.
- Feature fusion combines information at different spatial scales.
- The detection head predicts object locations and class scores.
- The project uses detection models YOLO26n and YOLO26s, rather than a whole-image classification model.
- Thermal classes: dog, elephant, giraffe, human and lion.

**Project settings:** 640-pixel baseline input; 960-pixel recovery input; pretrained initialization; AdamW optimization; CUDA execution.

Presenter note: YOLO26 is a model family, not an architecture we designed from scratch. The family supports an optional NMS-free inference path, but avoid claiming a particular export mode or speedup for this project without measurement. Our actual training used AdamW, not every optimizer advertised for the model family. Scores are uncalibrated confidence scores. Dog and lion lack test support in the retained test split.

## Slide 7 — 4. Methodology: Core Code Map

| Core file(s) | Responsibility |
|---|---|
| perception/training.py | Validates inputs, trains YOLO and records checkpoint provenance. |
| perception/evaluation.py, detector.py | Runs the saved checkpoint on the test split and records detection metrics. |
| data/official.py, prepare_official.py, splits.py | Converts official annotations and maintains sequence-based splits. |
| game/payoffs.py, sse_lp.py | Constructs attacker/defender utilities and solves the exact static SSE. |
| semester/planner.py, coordination.py | Implements grid graphs, BFS and bounded coordinated assignment. |
| semester/forest.py, response.py | Connects static coverage with synthetic sensing and ranger pursuit. |

Presenter note: Paths are relative to src/asg/. The model architecture comes from Ultralytics. The frontend is optional for explaining the core algorithms.

## Slide 8 — 4. Methodology: Stackelberg Game Theory

- **Leader:** the defender, represented by the ranger patrol planner.
- **Follower:** an attacker choosing an animal target after observing coverage probabilities.
- **Decision:** coverage probability xᵢ for each target, subject to 0 ≤ xᵢ ≤ 1 and Σxᵢ ≤ m.
- **Solution:** an exact multi-LP Strong Stackelberg Equilibrium solver with attacker best-response constraints.
- **Tie rule:** when attacker utilities tie, choose the outcome favouring the defender.

**Expected utilities**

Uᴰᵢ = xᵢRᴰᵢ + (1 − xᵢ)Pᴰᵢ

Uᴬᵢ = xᵢPᴬᵢ + (1 − xᵢ)Rᴬᵢ

Presenter note: m counts ground-ranger resources. Drones supply surveillance support. For each candidate attacked target, the solver finds feasible coverage that makes it an attacker best response, then retains the best defender outcome. The payoff mapping uses animal value, configured threat inputs and a capture penalty. The moving multi-actor pursuit remains a heuristic extension, not a solved dynamic equilibrium.

## Slide 9 — 5. Results and Discussion: YOLO Prediction Examples

**Layout:** one large ground-truth/prediction comparison, followed by a short caption.

**Image A:** example_0000000357_050.png

- Left: dataset annotations.
- Right: actual saved YOLO26s predictions at confidence 0.25.
- The frame has four annotated objects and three model predictions. A prediction count alone does not establish correctness.

**Optional Image B:** example_0000000364_050.png

- The annotation contains one human object.
- The detector emits no prediction at the displayed threshold, illustrating a missed detection.

**Caption:** predictions remain imperfect; a high confidence score does not prove correctness.

Presenter note: Images come from fixed example positions in every held-out sequence, not a search for only successful frames. All example assets are in results/yolo-presentation/20261026T142350818437Z/.

## Slide 10 — 5. Results and Discussion: Detector Evaluation

**Evaluation:** 400 test images containing 675 annotated objects, using the same whole-video split.

| Metric | YOLO26n baseline | YOLO26s recovery | Head-only follow-up |
|---|---:|---:|---:|
| mAP@0.50 | 8.06% | 11.52% | 11.42% |
| mAP@0.50:0.95 | 3.22% | 3.97% | 3.81% |
| Precision | 10.31% | 23.38% | 21.43% |
| Recall | 21.67% | 17.92% | 18.89% |
| F1 | 13.97% | 20.29% | 20.08% |

- AP and precision increased, while recall decreased.
- Human AP@0.50 increased from 2.11% to 4.92%.
- Overall detection remains weak. The requested 90% target has not been achieved.

Presenter note: These are the completed evaluations identified in the evidence list. The final classification-head follow-up completed and did not improve test AP over the earlier recovery checkpoint. Do not substitute training or validation numbers for these test numbers. mAP differs from image-classification accuracy. SDK precision and recall summarize a particular operating-point choice. Dog and lion have no held-out test annotations, so their AP is unavailable. Use the saved confusion matrix or PR curve as an optional image on this slide; its confidence threshold differs from the display examples.

## Slide 11 — 5. Results and Discussion: Game and Simulation

**Static strategy comparison in the saved team scene**

| Strategy | Expected defender utility |
|---|---:|
| Stackelberg SSE | 0.0217 |
| Uniform | 0.0000 |
| Greedy | −0.7000 |

**Observed synthetic team episode**

- Two rangers and two drones responded to three simulated poachers.
- All three actors were caught after 17 simulation ticks.
- One wildlife target was lost.
- Mean first-detection-to-capture time: 7 simulation ticks.

Presenter note: Utilities are model values, not percentages. The captures come from one synthetic episode with explicitly slower actor movement. Do not call this 100% model accuracy or a general capture rate. The two tables measure different aspects: the static game's expectation and the heuristic pursuit's actual toy outcome. Insert advanced-response-studio.png as the supporting screenshot.

## Slide 12 — 5. Results and Discussion: DSA and Limitations

| Data structure / algorithm | Use |
|---|---|
| Adjacency-list graph | Represents passable reserve cells and their neighbours. |
| Queue and parent dictionary | BFS reachability and shortest paths. One BFS takes O(V + E). |
| Heap priority queue | Ranks targets in the separate greedy DSA planner. |
| Backtracking | Assigns distinct alerts to the bounded team, maximizing alerts served before minimizing total route cost. |

**Discussion**

- Detection quality limits reliable interpretation of real footage.
- Small objects, limited class support and new-video variation remain challenges.
- Synthetic sensors use perfect radius checks without occlusion or false detections.
- Static equilibrium guarantees do not extend to travel time or moving pursuit.

Presenter note: Individual BFS legs are shortest paths on an unweighted grid. Overall patrol scheduling is not a globally shortest tour. Assignment search is exponential in team size, so the editor bounds it to four mobile units and eight actors. Do not label exhaustive matching O(V + E).

## Slide 13 — 6. Conclusion

- The project demonstrates YOLO thermal detection and a separate editable wildlife-protection simulation.
- The exact Stackelberg solver allocates randomized ranger coverage under explicit payoff assumptions.
- Graphs, BFS and coordinated assignment support the sensor-to-ranger response.
- Logged detector results show modest improvements but substantial remaining errors.

**Future work**

Expand training diversity, audit difficult annotations and test on new independent sequences. Add realistic sensor noise and travel constraints before making operational claims.

Presenter note: A detected human is not automatically a poacher. There is no claim of field readiness, superiority to PAWS, or 90% detector accuracy.

## Slide 14 — References

1. Bondi, E., et al. (2020). BIRDSAI: A Dataset for Detection and Tracking in Aerial Thermal Infrared Videos. Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision.
   https://openaccess.thecvf.com/content_WACV_2020/html/Bondi_BIRDSAI_A_Dataset_for_Detection_and_Tracking_in_Aerial_Thermal_WACV_2020_paper.html
2. Conitzer, V., and Sandholm, T. (2006). Computing the Optimal Strategy to Commit to. Proceedings of the ACM Conference on Electronic Commerce, 82–90. https://doi.org/10.1145/1134707.1134717
3. Fang, F., et al. (2016). Deploying PAWS: Field Optimization of the Protection Assistant for Wildlife Security. Proceedings of the Twenty-Eighth Conference on Innovative Applications of Artificial Intelligence.
   https://www.cais.usc.edu/wp-content/uploads/2017/07/Fang-et-al-IAAI16_PAWS-1.pdf
4. Ultralytics. YOLO26 model documentation. Accessed 26 October 2026. https://docs.ultralytics.com/models/yolo26/
5. BIRDSAI dataset documentation and annotation format. https://lila.science/datasets/conservationdrones

Presenter note: Primary source pages were checked while preparing this content. The human should confirm final bibliography formatting and citation requirements before submission. External benchmark numbers are not project results.

## Slide 15 — Thank You

**Thank you**

**Questions and discussion**

PerceptGuard: Wildlife Monitoring and Patrol Planning

Optional final line: “Demonstration: detections, randomized coverage and ranger interception.”

---

## Evidence and image checklist

- Baseline detector: results/E1/20261025T155814984129Z/metrics.json
- Completed YOLO26s: results/detector_recovery_evaluation/20261026T142056936709Z/metrics.json
- Completed head-only follow-up: results/detector_recovery_evaluation/20261026T144630498062Z/metrics.json
- Detector figures: results/yolo-presentation/20261026T142350818437Z/01_metrics.png, 02_class_ap.png, 03_confusion.png and 04_precision_recall.png
- Detection examples: results/yolo-presentation/20261026T142350818437Z/example_0000000357_050.png and example_0000000364_050.png
- Simulation screenshot: outputs/verification/native-training/advanced-response-studio.png
- Simulation log: outputs/verification/native-training/advanced-response-smoke.json

Keep source paths in speaker notes, with source links on the references slide. Each result screenshot should retain its evaluation/model identity. Keep “validation” and “test” labels visible. Do not use your friend's classification numbers or Grad-CAM images for this project.


## Short viva notes

- **Why YOLO?** It returns locations and classes for multiple objects in one image. Whole-image classification would not locate them.
- **What is confidence?** A model score for a prediction, not the percentage of test images classified correctly.
- **Precision:** TP / (TP + FP). **Recall:** TP / (TP + FN). Matching requires a class and an IoU criterion.
- **IoU:** intersection area divided by union area for predicted and annotated boxes.
- **mAP50:** average precision across supported classes at IoU 0.50. **mAP50:95:** averages AP over IoU thresholds from 0.50 through 0.95.
- **Why randomize patrols?** The defender commits to coverage probabilities and accounts for the follower's best response, rather than always choosing the same target.
- **Is the full pursuit an SSE?** No. The static allocation uses exact SSE; the moving response uses BFS and bounded assignment heuristics.
- **Can a drone arrest someone?** No. Only a simulated ground ranger can trigger a capture.
- **Why BFS?** All passable grid edges have equal movement cost. BFS finds a shortest route in O(V + E).
- **What is the contribution?** Implementing and connecting data preparation, real detector evaluation, exact static security-game allocation and an explainable DSA simulation. The detector architecture comes from Ultralytics.
- **Why are results low?** The measurements show limited generalization, especially for small human/giraffe targets. The audit confirms small boxes and limited independent sequences, but does not prove one sole cause.
- **Was 90% reached?** No. Report the saved test results and the limitations honestly.
