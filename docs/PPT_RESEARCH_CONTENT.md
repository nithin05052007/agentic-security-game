# PerceptGuard — detailed presentation content

Prepared 26 October 2026. This is copy-ready content, not a PowerPoint file. It retains the reference presentation's sequence of abstract, problem, literature, methodology, implementation, results, conclusion and references, with expanded research sections. Use the **Slide text** on slides and **Presenter notes** for your explanation. All identities in brackets require your details.

## Before using this content

The four papers provide different foundations. They do not together prove that this project's proposed contribution is new or experimentally superior. Primary sources were checked; your final bibliography review is still pending. Paper numbers below preserve your numbering. The exact identity of your Paper 3 remains to be confirmed; the PAWS paper used here is explicitly identified.

The research proposal, implemented library and delivered semester demonstration have different scopes. In particular, the current forest simulation does not implement the full GUARDSS signaling game or automatically run thermal YOLO over its rendered actors. The latest completed detector results below remain poor. A longer expanded-data fit is running; replace result slides only after its completed evaluation is logged.

---

## Slide 1 — Title

### Slide text

**PerceptGuard: Confidence-Aware Wildlife Monitoring and Patrol Planning**

**YOLO26 Object Detection, Stackelberg Security Games and Graph-Based Ranger Response**

Semester III — Data Structures and Algorithms Project

Presented by: [Team members / register numbers]  
Department: [Department and institution]  
Guide: [Professor's name]

### Presenter notes

Our project addresses two related questions: where should limited patrol resources be allocated, and how should rangers respond after a sensor sighting? We demonstrate actual object detection and an editable forest simulation. Confidence-aware planning is the research direction; the following slides identify exactly which parts have been implemented and tested.

### Suggested visual

Three panels: a real thermal prediction, a patrol coverage grid, and the forest response screenshot. Caption the thermal and simulation panels separately.

## Slide 2 — Abstract

### Slide text

Wildlife protection requires both timely observation and effective allocation of limited patrol resources. This project combines a YOLO26 thermal detection component, a Stackelberg security-game solver and a graph-based simulation of ranger response. Human and animal detections provide spatial evidence; the game assigns coverage probabilities under a ranger budget. In the forest simulation, CCTV and drones report sightings, while ground rangers follow obstacle-aware routes to intercept simulated poachers. The research direction is to use observation-specific confidence while retaining a separate model of missed detections. Saved evaluations expose the detector's current limitations and support a reproducible academic demonstration.

### Presenter notes

Detection quality and planning quality are separate. A solver can correctly optimize its assumed game while a weak detector still supplies unreliable evidence. A human detection also does not establish criminal intent.

## Slide 3 — Problem Statement

### Slide text

- A reserve contains multiple wildlife targets but only a limited number of rangers and observation devices.
- Fixed patrol patterns can leave valuable targets insufficiently protected.
- Thermal detections can contain false alarms, missed objects and uncertain locations.
- A sighting is useful only if an available ranger can reach the relevant area in time.
- The challenge is to connect observation, resource allocation and feasible response without assuming perfect sensing.

**Project question:** How can uncertain visual evidence support patrol decisions and ranger interception in a resource-constrained reserve simulation?

### Presenter notes

The project does not claim that detecting a person identifies a poacher. In the simulation, actor roles are assigned explicitly. In a real setting, detections would support operator review and further verification.

## Slide 4 — Aim and Objectives

### Slide text

**Aim:** Build an explainable prototype for wildlife observation and strategic patrol planning.

1. Fine-tune and evaluate YOLO26 on sequence-separated thermal imagery.
2. Represent the reserve as a grid and traversable graph.
3. Allocate ranger coverage using a Strong Stackelberg Equilibrium formulation.
4. Coordinate sensor sightings and ranger movement using DSA algorithms.
5. Provide an editable simulation and separate webcam/video inference modes.
6. Study confidence-aware planning as an extension, with measured results and explicit limitations.

### Presenter notes

The first five objectives describe engineering components. The sixth is a research objective requiring a calibrated observation model and a controlled comparison before claiming a benefit.

## Slide 5 — Literature Review: Role of the Four Primary Papers

### Slide text

| Paper | Role in this project | What we must distinguish |
|---|---|---|
| **1 — GUARDSS** | Closest prior method; intended main research comparator | Its complete signaling game versus our present simplified proxy |
| **6 — Perrault et al.** | Historical motivation for imperfect-sensing research | A planning assumption versus actual detector performance |
| **3 — PAWS** | Strategic wildlife-patrol foundation | A PAWS-inspired baseline versus the original deployed system |
| **5 — Xu et al.** | Uncertainty-penalty template | Historical predictive uncertainty versus live visual evidence |

### Presenter notes

The following slides explain each role rather than presenting an unrelated list of papers. The exact Paper 3 version should be checked against your original reading list before final submission.

## Slide 6 — Paper 1: GUARDSS — Closest Prior Work

### Slide text

**Bondi et al., “To Signal or Not To Signal: Exploiting Uncertain Real-Time Information in Signaling Games for Security and Sustainability,” AAAI 2020.**

- Coordinates sensors, human patrollers, warning signals and defensive response.
- Accounts for imperfect sensing and uncertainty in how an attacker observes signals.
- Uses an aggregate false-negative parameter, γ, in the sensing model.
- Provides the closest research comparison for our proposed use of observation-specific evidence.

**Proposed distinction:** investigate calibrated detection-level evidence alongside a separately estimated missed-detection model.

**Current status:** a faithful full GUARDSS benchmark has not been completed.

### Presenter notes

GUARDSS already addresses uncertainty; our contribution cannot be “introducing uncertainty into security games.” The final paper's §3.1 defines γ as a missed-detection probability and Π as signaling-observation uncertainty. A confidence score attached to an emitted box is a different quantity. Our existing binary reactive baseline is a simplified proxy, not the paper's full solver.

### Source footer

[AAAI publisher record](https://ojs.aaai.org/index.php/AAAI/article/view/5493); [final paper, §3.1](https://ojs.aaai.org/index.php/AAAI/article/view/5493/5349).

## Slide 7 — Paper 6: Perrault et al. — Evidence for the Historical Gap

### Slide text

**Perrault, Fang, Sinha and Tambe, “AI for Social Impact: Learning and Planning in the Data-to-Deployment Pipeline,” AI Magazine, 2020.**

The discussion of the Sensor-Empowered Security Game states:

> “This model assumes that drones always detect a poacher when one is present”

- The passage motivates extending the planning model to imperfect detection.
- It concerns the coordination model described alongside SPOT.
- It does not say that the real SPOT detector achieves perfect accuracy.
- It provides historical motivation; later uncertainty-aware work, including GUARDSS, must still be acknowledged.

### Presenter notes

Use this quotation to explain why perception assumptions matter. Do not use it to claim that all existing anti-poaching systems assume perfect sensors. The relevant passage is in the SPOT section, PDF page 10.

### Source footer

[Author-hosted paper, SPOT section](https://crcs.seas.harvard.edu/sites/g/files/omnuum6171/files/crcs/files/2001.00088.pdf).

## Slide 8 — Paper 3: PAWS — Strategic Patrol Foundation

### Slide text

**Provisional Paper 3 identification:** Fang et al., “Deploying PAWS: Field Optimization of the Protection Assistant for Wildlife Security,” IAAI 2016.

- Applies security games to the allocation of wildlife patrol resources.
- Develops operational patrol planning with terrain, scheduling and uncertainty considerations.
- Motivates randomized coverage rather than a single predictable patrol pattern.

**Connection to our project:** the defender–attacker structure motivates our grid security game.

**Comparison scope:** a static-prior planner is PAWS-inspired; it is not a reproduction of the complete PAWS system.

### Presenter notes

Our classroom grid and shortest paths simplify a much richer patrol-planning problem. We cannot infer superiority over PAWS from a comparison with uniform coverage or a small greedy allocator. Confirm that this title matches your intended Paper 3.

### Source footer

[Fang et al., author-hosted paper](https://www.cais.usc.edu/wp-content/uploads/2017/07/Fang-et-al-IAAI16_PAWS-1.pdf).

## Slide 9 — Paper 5: Xu et al. — Uncertainty-Weighted Utility

### Slide text

**Xu et al., “Stay Ahead of Poachers: Illegal Wildlife Poaching Prediction and Patrol Planning Under Uncertainty with Field Test Evaluations,” full preprint, 2019.**

Equation (4), §VI.C:

**Uᵥ(cᵥ) = gᵥ(cᵥ) − β gᵥ(cᵥ) νᵥ(cᵥ)**

- **gᵥ(cᵥ):** predicted detection outcome as a function of patrol effort.
- **νᵥ(cᵥ):** uncertainty associated with the predictive model.
- **β:** controls the uncertainty penalty.

**Our inspiration:** examine a similar penalty for uncertain observation evidence. Its meaning and validation must be defined separately.

### Presenter notes

The paper's uncertainty comes from a model learned from historical patrol observations, including sparse and biased data. It is not YOLO confidence. Our proposed adaptation is not the same model or a reproduction of its field results. The current semester SSE objective does not directly implement this equation.

### Source footer

[Full paper, §VI.C, Equation (4)](https://arxiv.org/pdf/1903.06669). A shorter ICDE 2020 version exists; use the full version when locating this equation.

## Slide 10 — Research Gap and Proposed Contribution

### Slide text

**Gap to investigate:** aggregate sensor reliability does not describe the reliability of every individual visual observation.

**Proposed contribution:** an observation-aware connection between thermal perception and patrol planning that:

- Preserves detection-level scores instead of immediately reducing every alert to a binary event.
- Calibrates the reliability of emitted detections.
- Models missed detections separately.
- Maintains time-dependent spatial evidence.
- Tests whether the resulting decisions improve protection outcomes under matched conditions.

**Research hypothesis:** better use of visual evidence can improve decisions. This hypothesis remains to be demonstrated against faithful baselines.

### Presenter notes

Present this as a proposed extension and an evaluation question. Do not claim a literature-wide first, a proven replacement for GUARDSS, or that confidence integration alone establishes novelty. The complete proposed chain has not been validated by the current semester demonstration.

## Slide 11 — Important Definitions: Four Different Quantities

### Slide text

| Quantity | Meaning | Appropriate treatment |
|---|---|---|
| Raw YOLO score cₖ | Model score for an emitted detection | Calibrate and evaluate against labeled matches |
| Miss rate γ | Probability of no alert when a relevant object is present in the observed region | Estimate from detections and missed ground-truth objects |
| Predictive variance ν | Uncertainty in a learned historical prediction | Validate using the relevant predictive model |
| Temporal retention ρ | How strongly old evidence persists | Define a motion/forgetting model and test sensitivity |

**A high box score is not proof of poaching. A missing box is not proof of an empty cell.**

### Presenter notes

For clarity, use ρ on slides for temporal retention even though some legacy code calls its decay coefficient gamma. That decay coefficient is unrelated to GUARDSS's sensor miss rate. Do not substitute γ = 1 − cₖ: missed objects produce no box score at all.

## Slide 12 — System Architecture and Integration Status

### Slide text

**Research architecture**

Thermal frames → YOLO boxes and scores → calibration → grid evidence → temporal belief → game payoffs → strategic coverage → response evaluation

**Implemented demonstrations**

1. **Thermal replay:** actual YOLO detections → image-grid scores → classroom DSA planning.
2. **Forest simulation:** manually configured wildlife/actors → static SSE allocation → synthetic sensor reports → ranger interception.
3. **Webcam/video:** actual visual inference with a separately configured model.

**Status:** the complete calibrated chain is a research target; the current demonstrations do not establish its end-to-end performance.

### Presenter notes

Use solid arrows for demonstrated connections and dashed arrows for proposed integration. Do not draw one uninterrupted measured pipeline unless you also show the implementation boundary. Forest CCTV and drone sightings are simulated range checks; they are not YOLO predictions on the map artwork.

## Slide 13 — Dataset and Preparation

### Slide text

- **Dataset:** BIRDSAI aerial thermal imagery and annotations.
- **Project label set:** human, elephant, giraffe, dog and lion.
- Video sequences are assigned to separate splits before frames are selected.
- Boxes are converted to the YOLO training format.
- Leakage checks examine sequence, frame and image overlap.
- The expanded training attempt uses **4,124 training images**, with **400 validation** and **400 test images** preserved.

**Why sequence splitting matters:** adjacent frames from one video are strongly related and should not appear across training and test sets.

### Presenter notes

The expansion added frames from already assigned training sequences, not new independent videos. Held-out image and label files remain byte-identical. These split sizes describe our prepared subset, not the entire BIRDSAI dataset.

### Sources / evidence

[BIRDSAI paper](https://openaccess.thecvf.com/content_WACV_2020/html/Bondi_BIRDSAI_A_Dataset_for_Detection_and_Tracking_in_Aerial_Thermal_WACV_2020_paper.html). Project counts: `results/detector_training_expansion/20261026T150955211646Z/metrics.json`; split manifest: `data/splits/manifest_expanded_train_v1.json`.

## Slide 14 — YOLO26: Detection Methodology

### Slide text

**Input:** thermal image resized for inference.

**Processing:** convolutional feature extraction → multi-scale feature combination → object localization and class prediction.

**Output for each detection:**

- Bounding box: (x₁, y₁, x₂, y₂).
- Predicted object class.
- Raw confidence score.

**Why object detection:** the planner needs object locations, not only a single label for the entire frame.

### Presenter notes

This slide describes the functional stages of the detector. Avoid unsupported architecture claims copied from another model version. The friend’s sugarcane project is image classification; its top-1 accuracy and Grad-CAM output are not a substitute for detection evaluation. Our visible boxes and PR curves provide the relevant evidence.

### Source footer

[Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/). Exact run settings are saved in our run configuration; software-family capabilities are not all enabled in every run.

## Slide 15 — Training, Validation and Test Workflow

### Slide text

1. Verify source annotations and split integrity.
2. Initialize the detector from recorded pretrained/recovery weights.
3. Fine-tune using training images only.
4. Use validation metrics for checkpoint and candidate decisions.
5. Evaluate completed selected candidates on the held-out test set.
6. Save configuration, seed, source snapshot, versions, weights and metrics.

**Active improvement attempt:** YOLO26s, 960-pixel input, batch 4, seed 17, expanded training data, AdamW, up to 12 epochs within the authorized budget.

### Presenter notes

The running attempt is not a completed result. A fixed test split has already been consulted across earlier recovery attempts, so report the development history and avoid presenting the final test estimate as untouched by all model development. Git is deferred; archived source hashes provide provenance instead of an invented revision.

## Slide 16 — From Detections to Spatial Evidence

### Slide text

For an image of width W and height H:

**Box centre:** x꜀ = (x₁+x₂)/2; y꜀ = (y₁+y₂)/2

**Grid cell:** column = floor(C·x꜀/W); row = floor(R·y꜀/H), bounded to the grid.

**Current replay heuristic:**

- A human detection raises the cell's threat score using the highest raw score.
- Animal detections raise the cell's illustrative value score.
- Cells without detections retain an assumed background score.

**Scope:** this is image-plane mapping, not geographic localization or a calibrated probability map.

### Presenter notes

The current animal-value rule is 1 + 9 times the maximum animal confidence, with a baseline of 1. This is a classroom heuristic, not a conservation valuation model. A future model should separate species value from detection reliability and use calibrated camera geometry for real-world coordinates.

## Slide 17 — Proposed Confidence and Temporal Evidence Model

### Slide text

**Proposed research stage — not a completed experimental result**

- Fit a score calibrator on validation detections matched to ground truth.
- Estimate the probability that an emitted box is a correct detection.
- Estimate missed-detection and false-alarm behavior separately.
- Update each cell's evidence using the observation model and prior state.
- Reduce stale evidence toward a background prior as time passes.
- Distinguish unobserved cells from cells actively observed with no alert.

**Required validation:** reliability diagrams, calibration error, false alarms, missed detections and downstream outcomes.

### Presenter notes

Calibrated detection correctness still does not imply the probability of a poacher being present in a map cell. Localization, duplicate boxes, occlusion, movement and human intent are separate issues. Some library components exist, but this slide describes the intended integration and validation rather than claiming the current forest simulation performs this full inference.

## Slide 18 — Proposed Uncertainty-Penalty Adaptation

### Slide text

**Candidate planning score:**

**qᵢ(t) = rᵢ(t) − β rᵢ(t) sᵢ(t)**

- **rᵢ(t):** nonnegative observation-derived priority in cell i.
- **sᵢ(t):** explicitly defined uncertainty score, scaled to [0,1].
- **β ∈ [0,1]:** strength of the penalty.
- **qᵢ(t):** adjusted planning score, not automatically an equilibrium utility.

**Status:** a proposed adaptation inspired by Paper 5. The present semester SSE uses the payoff mapping on the next slide instead.

### Presenter notes

The penalty can suppress uncertain but genuinely dangerous regions. A fair study must test that trade-off, preserve baseline protection and compare against an exploration or robust alternative. Do not silently change an attacker's true reward just because the defender has weak evidence. Keep wildlife value, observation reliability and strategic preferences conceptually separate.

## Slide 19 — Stackelberg Security Game: Players and Payoffs

### Slide text

- **Leader / defender:** reserve authority allocating ranger coverage.
- **Follower / attacker:** modeled adversary choosing a target after observing the defender's strategy.
- **xᵢ:** probability that target i is protected.
- **m:** available ranger resource budget.

**Expected utilities if target i is attacked:**

**Uᴰᵢ(x) = xᵢRᴰᵢ + (1−xᵢ)Pᴰᵢ**

**Uᴬᵢ(x) = xᵢPᴬᵢ + (1−xᵢ)Rᴬᵢ**

**Feasibility:** 0 ≤ xᵢ ≤ 1; Σᵢxᵢ ≤ m.

### Presenter notes

Covered attacks benefit the defender and penalize the attacker; uncovered attacks do the reverse. The resource budget is for ground rangers in the current forest game. Drones observe and track but cannot arrest. These are target-coverage probabilities; the static optimization does not itself encode every travel-time constraint of the later moving simulation.

## Slide 20 — Actual Payoff Mapping and Strong Equilibrium Solver

### Slide text

**Implemented research-library mapping:**

Rᴬᵢ = vᵢ[ε + (1−ε)bᵢ]; Pᴬᵢ = −cₚₑₙ  
Rᴰᵢ = g·vᵢ; Pᴰᵢ = −vᵢ

vᵢ: animal-target value; bᵢ: threat-belief input; ε: reward floor; g: protection gain.

**Multiple-LP solution:**

1. Assume candidate target j is the attacker's best response.
2. Maximize Uᴰⱼ(x), subject to Uᴬⱼ(x) ≥ Uᴬᵢ(x) for every i and the resource constraints.
3. Solve for each candidate j.
4. Select the feasible solution with the highest defender value.

### Presenter notes

The strong equilibrium assumption breaks attacker ties in the defender's favor. The code also supports a variant with attacker reward based on wildlife value alone. The main mapping is a modeling assumption, not a measured fact about real poacher incentives. The demo supplies synthetic scores rather than fully calibrated threat beliefs. A valid SSE for the static game does not prove the dynamic episode is an equilibrium.

### Implementation evidence

`src/asg/game/payoffs.py`; `src/asg/game/sse_lp.py`.

## Slide 21 — Sensor-Driven Ranger Response

### Slide text

**Simulation loop:**

Sensor sighting → track update → ranger assignment → feasible route → movement → capture/outcome log

- CCTV and drones observe within configured simulated ranges.
- Tracks retain a last-known cell and expire after a memory limit.
- Observed heading supports bounded interception prediction.
- Available rangers are matched to response tasks.
- Ground rangers follow obstacle-aware paths; drones support observation.

**Capture rule:** only a ground ranger can catch a simulated poacher.

### Presenter notes

The operational response is separate from the equilibrium calculation. It uses observation-derived tracks rather than an omniscient view of hidden actors. The sensors are simplified range-based detectors without realistic occlusion or measured false-alarm behavior. The scene is editable, so outcomes depend on placements, movement cadence and available resources.

## Slide 22 — Data Structures and Algorithms Used

### Slide text

| Component | Structure / algorithm | Purpose |
|---|---|---|
| Reserve map | Grid, blocked-cell set, implicit graph | Represent locations and legal movement |
| Ranger routing | BFS, queue and parent map | Find a shortest path on the unweighted movement graph |
| Candidate prioritization | Heap / priority queue | Process high-priority candidates |
| Track memory | Dictionary keyed by track | Store sightings and timestamps |
| Coordinated response | Bounded assignment search | Match a small set of units and response tasks |
| Strategic allocation | Multiple linear programs | Enforce target best-response constraints |

**BFS cost:** O(V+E) time and O(V) auxiliary memory per search.

### Presenter notes

The BFS guarantee requires equal edge costs. If movement costs include slope, fuel or travel time, Dijkstra or another weighted-path algorithm is needed. Assignment search is deliberately bounded for small classroom teams and should not be described as scalable to arbitrary fleets. The LP handles strategic coverage; BFS handles physical routes.

## Slide 23 — Interface and Demonstration Modes

### Slide text

**Thermal replay**

- Process held-out thermal frames with recorded weights.
- Show actual bounding boxes, classes and raw confidence scores.

**Webcam / video inference**

- Demonstrate actual visual predictions with the configured camera model.
- Label the model and input source; webcam RGB performance is a separate domain.

**Editable forest simulation**

- Place wildlife, simulated poachers, rangers, drones, CCTV and obstacles.
- Inspect strategic coverage, sensor reports, paths, captures and wildlife loss.

### Presenter notes

The webcam uses a separately configured general visual model. It is not evidence that our thermal fine-tuning performs equally well on laptop-camera images. The current demo's thermal replay still points to its explicitly recorded checkpoint; newer recovery results do not silently replace it. Label every screenshot with the actual model used.

## Slide 24 — Experimental Setup and Measurement

### Slide text

**Detector evaluation**

- Held-out test subset: **400 images; 675 annotated objects**.
- Class support: elephant 375, giraffe 92, human 208; dog and lion absent.
- Report precision, recall, mAP50, mAP50:95 and supported per-class AP.
- Show both successful detections and misses.

**Planning / response evaluation**

- Inspect coverage feasibility and attacker best-response consistency.
- Log static defender utility separately from dynamic episode outcomes.
- Report captures, wildlife loss, response time in ticks and patrol movement.

### Presenter notes

Detector metrics do not provide a “game theory accuracy.” Static game utility and simulation outcomes answer different questions. Classes with no test ground truth should be marked not measured, not assigned an invented zero or perfect AP. Single episodes do not establish average performance or statistical superiority.

## Slide 25 — Results: Latest Completed Detector Evidence

### Slide text

**Completed YOLO26s recovery, 960-pixel input, seed 17**

| Metric | Held-out test result |
|---|---:|
| mAP@0.50 | **11.52%** |
| mAP@0.50:0.95 | **3.97%** |
| Mean precision | **23.38%** |
| Mean recall | **17.92%** |
| F1 from mean precision and recall | **20.29%** |
| Human AP@0.50 | **4.92%** |

**Interpretation:** thermal detection is not yet reliable enough for operational decisions. The requested 90% target has not been reached.

### Presenter notes

The subsequent completed head-only recovery reached 11.42% mAP50 and 3.81% mAP50:95, so it did not improve test AP. The expanded-data attempt is active; do not insert a forecast as a measured result. These are detection metrics, not the classification accuracy used in the friend's sugarcane presentation. The recovery checkpoint is not automatically the one loaded by the demo.

### Evidence and figure

`results/detector_recovery_evaluation/20261026T142056936709Z/metrics.json`  
`results/detector_recovery_evaluation/20261026T144630498062Z/metrics.json`  
Use `results/yolo-presentation/20261026T142350818437Z/01_metrics.png`.

## Slide 26 — Results: What the Detector Gets Right and Misses

### Slide text

**Visual evaluation should show:**

- Ground-truth boxes and predicted boxes in distinct colors.
- Correctly localized detections alongside missed objects.
- Class-specific AP and the precision–recall curve.
- The detection confidence threshold used for the displayed examples.

**Observed limitation:** human detection remains weak, which directly limits the anti-poaching motivation.

**Important distinction:** lowering a display threshold may show more boxes while also increasing false alarms; it does not establish better AP.

### Presenter notes

Use the exported comparison images without redrawing detections. Their display threshold is 0.25; the AP evaluator collects predictions at 0.001 across confidence rankings. Include the selected human-miss example as well as an example containing predictions. Counts of predicted boxes alone do not tell how many are correct.

### Figures

`results/yolo-presentation/20261026T142350818437Z/02_class_ap.png`  
`results/yolo-presentation/20261026T142350818437Z/03_confusion.png`  
`results/yolo-presentation/20261026T142350818437Z/04_precision_recall.png`  
Use the example comparisons supplied in that same folder.

## Slide 27 — Results: Static Planning and Dynamic Response

### Slide text

**Logged static-game comparison on the same initial scene**

| Strategy | Defender utility, arbitrary model units |
|---|---:|
| SSE | **0.0217** |
| Uniform | **0.0000** |
| Greedy | **−0.7000** |

**Logged team-response demonstration**

- 2 ground rangers, 2 drones and 3 simulated poachers.
- 3 simulated poachers caught; 1 wildlife loss.
- Episode ended after 17 ticks.
- Mean first-detection-to-capture time: 7 ticks.

**Scope:** one recorded demonstration; no claim of superiority over original PAWS or GUARDSS.

### Presenter notes

The static comparison and dynamic outcomes are different measurements in the log's team scenario. Their numbers must not be combined into a causal claim that SSE caused every capture. Ticks are simulation steps, not seconds. Capturing all actors did not prevent every wildlife loss, so this episode still exposes response limitations.

### Evidence and visual

`outputs/verification/native-training/advanced-response-smoke.json`  
`outputs/verification/native-training/advanced-response-studio.png`

## Slide 28 — Baselines and Validation Still Required

### Slide text

| Comparison | Present evidence | Required next step |
|---|---|---|
| SSE vs uniform / greedy | One logged static scene | Repeated matched scenarios |
| PAWS-style static prior | Simplified research baseline | Define differences from original PAWS |
| Binary reactive proxy | Simplified threshold-based allocator | Avoid calling it full GUARDSS |
| Full GUARDSS | No completed faithful benchmark | Reproduce signaling, response and uncertainty assumptions |
| Calibrated evidence vs raw scores | End-to-end benefit not established | Controlled ablations and repeated evaluation |

**Planned research protocol:** matched seeds and budgets, at least 20 simulation seeds, confidence intervals and corrected paired comparisons.

### Presenter notes

The 20-seed protocol is a project requirement for future research experiments, not a description of the current one-episode demo. To compare observation models fairly, keep the scenario, resources, attacker behavior and outcome definitions fixed. Do not mix a paper's published scores with our own utility scale.

## Slide 29 — Limitations and Future Work

### Slide text

**Current limitations**

- Poor held-out thermal detection, especially for humans.
- No evidence of 90% detection performance or superiority over the four papers.
- Image-grid mapping does not provide geographic coordinates.
- Synthetic sensors omit realistic occlusion and empirically measured errors.
- Static coverage does not guarantee feasible dynamic interception.
- Full calibrated evidence-to-GUARDSS integration remains unvalidated.

**Next steps:** complete the current fit, audit errors, validate calibration, model misses and false alarms, and evaluate faithful baselines under matched conditions.

### Presenter notes

The immediate goal is a clear academic prototype whose components and weaknesses can be explained. More training does not guarantee a large improvement. Broader sequence diversity, label quality, small-object handling and domain shift need investigation before claiming reliability.

## Slide 30 — Conclusion

### Slide text

- The project demonstrates thermal object inference, strategic target allocation and sensor-driven ranger response.
- The SSE solver includes attacker payoffs and best-response constraints.
- DSA connects the simulation to feasible movement through BFS, queues, dictionaries and bounded matching.
- The four primary papers motivate a confidence-aware research extension with distinct uncertainty models.
- Current results support an academic demonstration while exposing substantial detector and integration limitations.

**Takeaway:** useful wildlife protection requires reliable evidence, defensible strategic assumptions and feasible response together.

### Presenter notes

We can show what each component does and where it stops. We cannot yet claim a fully validated confidence-aware GUARDSS replacement, field effectiveness or a 90% detector.

## Slide 31 — References: Four Primary Papers

### Slide text

**[1] GUARDSS:** E. Bondi, H. Oh, H. Xu, F. Fang, B. Dilkina and M. Tambe, “To Signal or Not To Signal: Exploiting Uncertain Real-Time Information in Signaling Games for Security and Sustainability,” *Proceedings of AAAI*, 34(02), pp. 1369–1377, 2020. DOI: **10.1609/aaai.v34i02.5493**.

**[6] SPOT / SEG discussion:** A. Perrault, F. Fang, A. Sinha and M. Tambe, “AI for Social Impact: Learning and Planning in the Data-to-Deployment Pipeline,” *AI Magazine*, 41(4), pp. 3–16, 2020. DOI: **10.1609/aimag.v41i4.5296**.

**[3] PAWS — confirm intended version:** F. Fang et al., “Deploying PAWS: Field Optimization of the Protection Assistant for Wildlife Security,” *IAAI*, 2016.

**[5] Uncertainty penalty:** L. Xu et al., “Stay Ahead of Poachers: Illegal Wildlife Poaching Prediction and Patrol Planning Under Uncertainty with Field Test Evaluations,” **arXiv:1903.06669**, 2019. Full version contains the Equation (4) discussed here.

### Presenter notes

These retain your paper numbers. The publisher identifies the GUARDSS article by its full title. Paper 5 also has a shorter ICDE 2020 version; do not attach the full preprint's equation location to the shorter version without checking it. Final human bibliography review remains pending.

### Clickable sources

- [Paper 1 publisher](https://ojs.aaai.org/index.php/AAAI/article/view/5493)
- [Paper 6 author copy](https://crcs.seas.harvard.edu/sites/g/files/omnuum6171/files/crcs/files/2001.00088.pdf)
- [Paper 3 provisional author copy](https://www.cais.usc.edu/wp-content/uploads/2017/07/Fang-et-al-IAAI16_PAWS-1.pdf)
- [Paper 5 full version](https://arxiv.org/abs/1903.06669)

## Slide 32 — Supporting References and Questions

### Slide text

- E. Bondi et al., “BIRDSAI: A Dataset for Detection and Tracking in Aerial Thermal Infrared Videos,” *WACV*, 2020.
- V. Conitzer and T. Sandholm, “Computing the Optimal Strategy to Commit to,” *EC*, 2006.
- Ultralytics, YOLO26 model documentation; software version recorded in each project run.

**Thank you**

Questions and demonstration

### Presenter notes

Be ready to explain the distinction between a detector confidence, a sensor miss rate, a game payoff and a simulation outcome. Those distinctions are central to the project.

---

## Appendix A — Short answers for the viva

**Does this use Stackelberg game theory?**  
Yes. The static core solves multiple LPs with explicit attacker best-response constraints and defender-favorable tie breaking. The later moving response simulation has separate rules and is not a proven dynamic equilibrium.

**What is different from GUARDSS?**  
We propose evaluating observation-specific confidence and temporal evidence. GUARDSS already handles uncertainty, signaling and response. A full faithful comparison remains incomplete, and our binary proxy should not be presented as the original algorithm.

**Why not replace γ by 1 − confidence?**  
γ describes missed detections when an object is present. Confidence describes an emitted prediction. The quantities condition on different events, and a missed object produces no confidence score.

**What is borrowed from Xu et al.?**  
The idea of penalizing a predicted planning benefit by a scaled uncertainty term. Our candidate score requires its own definitions and experiments; the paper's historical predictive variance is different from visual detection reliability.

**Does YOLO detect poachers?**  
It predicts visual object classes such as human. Poacher roles are assigned in the simulation. Criminal intent is not a trained visual class or a verified output.

**Why does the friend's project show 97% while this result is lower?**  
It uses a different dataset and image-classification task. Object detection requires both correct class and localization and is evaluated using precision, recall and AP. Its accuracy cannot be reused as our result.

**Why show poor results?**  
They identify the actual bottleneck. Changing the label to “90% accuracy” would make the report incorrect and leave the model unreliable.

**What is our strongest DSA contribution?**  
The grid graph, shortest-path search, track lookup and small-team assignment connect observations to ranger movement in an inspectable simulation.

## Appendix B — Copy checklist

- Use slide text on the slides; keep long explanations in speaker notes.
- Keep separate sections for proposed research and demonstrated behavior.
- Label every image as real inference, ground truth or simulation.
- Keep both failures and successful visual predictions.
- Replace result numbers only from a completed logged evaluation.
- Confirm the exact Paper 3 citation and final bibliography before submission.
- Do not include hardcoded legacy benchmark values as experimental results.
- Do not describe the existing binary baseline as a faithful GUARDSS implementation.
- Do not describe an unmeasured result as 90% accuracy, deployment readiness or superiority.

## Evidence index

| Claim / asset | Repository path |
|---|---|
| Expanded split counts and leakage checks | `results/detector_training_expansion/20261026T150955211646Z/metrics.json` |
| Active fit, not a completed result | `outputs/expanded-detector/20261026T150920215168Z/state.json` |
| Completed recovery test | `results/detector_recovery_evaluation/20261026T142056936709Z/metrics.json` |
| Later head-only recovery test | `results/detector_recovery_evaluation/20261026T144630498062Z/metrics.json` |
| Detector charts and visual comparisons | `results/yolo-presentation/20261026T142350818437Z/` |
| Static-game and episode logs | `outputs/verification/native-training/advanced-response-smoke.json` |
| Forest screenshot | `outputs/verification/native-training/advanced-response-studio.png` |
| Actual payoff mapping | `src/asg/game/payoffs.py` |
| Actual SSE solver | `src/asg/game/sse_lp.py` |
| Actual detection-to-grid heuristic | `src/asg/semester/live.py` |
| Forest response and coordination | `src/asg/semester/response.py`, `src/asg/semester/coordination.py` |

Repository paths in this document are relative to the project folder for portability.
