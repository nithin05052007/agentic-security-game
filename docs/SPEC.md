# SPEC — Calibrated, Belief-Tracking Stackelberg Patrol Planning from Thermal UAV Vision

Working title (change freely): **PerceptGuard — calibrated perception-to-patrol planning for
green security**. Package name: `asg`.

Status legend used below: **[DECIDED]** build it this way · **[DEFAULT]** build it this way
unless the human changes it in §11 · **[OPTIONAL]** only if asked.

---
## 0. How to read this document
Each technical section starts with an *intuition* paragraph, then the formal definition.
Implement the formal definition. Where a choice is a research judgment call, it is
listed in §11 and must be confirmed by the human before the relevant phase starts.

---
## 1. Problem and intuition

**The setting.** A reserve is split into grid cells. A few patrol resources (rangers,
UAVs) can cover only a fraction of cells at a time. Poachers want to reach valuable
cells (where animals are). UAV thermal cameras give noisy evidence about where
poachers are right now.

**Intuition (museum guard).** A guard with cameras must choose which rooms to watch.
A *fixed route* is learnable by a thief, so the guard publicly commits to *randomized
odds* (a Stackelberg game: leader commits, follower best-responds). Cameras whisper
"60% sure someone is in room 7". A *binary rule* ("alarm only if >= 50%") throws that
away and flips on noise. Our approach: (1) make the camera's confidence *honest*
(calibration — a forecaster saying 70% should be right 70% of the time);
(2) keep a running *belief* per room that rises with evidence and relaxes toward a
baseline as time passes without evidence, because people move (Bayes filter);
(3) feed that belief into the game so the guard's odds shift toward where threat is
likely, without becoming predictable.

**Research claim to test (keep it narrow and falsifiable).**
> Calibrated detection confidences, fused through a Bayesian belief filter and used in a
> Stackelberg patrol game, improve protection outcomes over static-prior and
> binary-threshold planners under thermal sensor noise, in a closed-loop simulation
> whose detector behaviour is derived from a real thermal detector on BIRDSAI.

If experiments do not support this, report what *is* supported.

---
## 2. Known problems in the legacy prototype (must all be addressed)

| # | Problem | Fix (section) |
|---|---|---|
| 1 | LP has no attacker payoffs / best-response constraints -> not a true SSE | §7 |
| 2 | YOLO scores treated as probabilities, summed and clipped at 1.0 | §5, §6 |
| 3 | `sigma = 1 - max C` is a crude uncertainty proxy | §5 |
| 4 | "Static PAWS" and "binary GUARDSS" are simplified straw-man baselines | §9 (rename `*-style`, add stronger ones) |
| 5 | Evaluation is circular: self-designed noise sim, no seeds, no CIs | §8, §9 |
| 6 | Figure 1 shows decay curves, not utility; "optimal gamma" unsupported | §9 E3 |
| 7 | Threat weights mix "animal target value" with "poacher threat" | §7.1 |
| 8 | Detector mAP/per-class metrics absent; frame-level split risk | §4 |
| 9 | 5x5 toy grid; Sum x_i = 1 means a single resource | §7, §9 |
| 10 | No tests/CI, hardcoded `D:\` paths, "Deployment Ready" overclaim | §10 |
| 11 | GUARDSS citation unverified (the human must supply/verify the exact reference) | §13 |

---
## 3. Target architecture and repository layout

```
 thermal frames ──> [Detector YOLO26] ──> raw boxes+scores
                          │
                  [Calibrator] ──> calibrated p(TP) per box (+ uncertainty)
                          │
               [Grid mapper] ──> per-cell evidence (humans / animals)
                          │
              [Belief filter] ──> b_i(t): P(poacher threat in cell i)
                          │                v_i(t): animal value per cell
                          ▼
                 [Game builder] ──> payoffs (R/P for defender & attacker)
                          │
                  [Solver: SSE / SUQR] ──> coverage x_i, sum x_i <= m
                          │
          [Patrol sampler] ──> actual patrol cells this step ──> Simulator / Dashboard
```

```
agentic-security-game/
├── AGENTS.md  README.md  CHANGELOG.md  LICENSE  pyproject.toml  Makefile
├── configs/            # Hydra YAML: data/ detector/ calib/ belief/ game/ sim/ experiment/
├── src/asg/
│   ├── data/           # birdsai.py (parse), to_yolo.py, splits.py, leakage_check.py
│   ├── perception/     # detector.py, calibration.py, uncertainty.py, export.py
│   ├── belief/         # grid_mapping.py, decay.py (legacy baseline), bayes_filter.py
│   ├── game/           # payoffs.py, sse_lp.py, origami.py, suqr.py, robust.py, sampling.py
│   ├── sim/            # env.py (Gymnasium), attackers.py, sensors.py, baselines.py
│   ├── eval/           # metrics.py, stats.py, run_experiment.py, plots.py, tables.py
│   ├── serve/          # api.py (FastAPI), stream.py (video/RTSP), dashboard.py
│   └── utils/          # seed.py, logging.py, config.py, timing.py
├── tests/              # unit/ property/ integration/ regression/
├── legacy/             # ORIGINAL scripts, untouched
├── docs/               # SPEC.md TASKS.md model_card.md limitations.md reference/ walkthroughs/
├── results/            # git-ignored raw runs; selected figures tracked
├── notebooks/          # exploration only; no logic lives here
├── docker/ + Dockerfile
└── .github/workflows/ci.yml  .pre-commit-config.yaml
```

---
## 4. Data and detector

**Intuition.** If a detector is tested on frames from the *same video* it trained on, it
memorises backgrounds and looks better than it is. Split by whole videos.

- **[DECIDED]** Obtain BIRDSAI from its official source (the human downloads it; check
  the license terms). Parse annotations to a clean table
  (sequence_id, frame, bbox, class, source{real|synthetic}, day/night if available).
- **[DECIDED]** Convert to YOLO format. Split **by sequence**: train/val/test, stratified
  by class presence and real/synthetic. `leakage_check.py` must assert zero sequence
  overlap and be a CI test on the split manifest.
- **Constraint:** the bundled data has classes confined to single sequences (notably
  giraffe in sequence `0000000358`, and dog/human in `0000000371`). Whole-sequence
  separation therefore cannot place those classes in every split. Preserve the
  sequence boundary and report this limitation; do not split a video to force balance.
- **Measured subset provenance correction (2026-10-25):** official annotation
  directory listings map every bundled sequence to real data. Numeric IDs above
  300 do not imply synthetic data. Synthetic-source evaluation needs additional
  data and stays unsupported in this subset. Manifest v2 gives elephant/lion
  independent support in every split; v1 is retained for prior artifacts.
- **[DECIDED]** Train YOLO26n (existing) and compare YOLO26s and one non-YOLO26 reference
  (e.g. YOLO11n). >= 3 training seeds each. Try input size 640 vs 960/1024 (targets are
  small). Keep augmentation settings in config.
- **[DECIDED]** Report on the held-out test split: mAP@0.5, mAP@0.5:0.95, per-class AP,
  AP by object size, precision-recall curves, confusion matrix, inference latency.
  Report separately for real vs synthetic sequences.
- Class roles (resolves legacy problem 7): `human` = **threat evidence**; animal
  classes = **target-value evidence**. Animals are not threats.

---
## 5. Calibration and uncertainty

**Intuition.** Calibration makes "0.7" mean "right 70% of the time".

- **[DECIDED]** Detection-level calibration. On the validation split, match detections to
  ground truth at IoU >= 0.5 -> binary label (TP/FP). Fit a monotone map from raw score
  to P(TP): compare (a) Platt/temperature scaling, (b) isotonic regression. Calibrate
  per class (or with class as a feature) and select by held-out ECE. Fit on `val`,
  report on `test`.
- **[DECIDED]** Metrics: ECE (15 bins and adaptive bins), Brier score, reliability
  diagrams, NLL — before vs after, per class, and per noise level (§8).
- **[DEFAULT]** Epistemic uncertainty: deep ensemble of the 3 training seeds (or
  test-time augmentation if ensemble is too slow); uncertainty = variance of calibrated
  p across members. **[OPTIONAL]** split-conformal prediction for set-valued outputs.
- Replace legacy `sigma = 1 - max C` everywhere (keep it only as a named ablation).

---
## 6. Belief model (replaces ad hoc decay)

**Intuition.** A belief is a scoreboard per cell. Evidence moves it up in proportion to
how informative it is. With no evidence it relaxes toward a baseline, because people move.

Let `b_i(t)` = P(poacher threat in cell i at time t), `b0_i` = prior (uniform or from
historical/GIS data), `N(i)` = neighbours.

**Predict step** (mobility + forgetting), `lambda` = spatial diffusion, `kappa` = pull to prior:

    bbar_i = (1 - kappa) * [ (1 - lambda) * b_i(t-1) + lambda * mean_{j in N(i)} b_j(t-1) ] + kappa * b0_i

With lambda = 0 and no evidence this reproduces legacy exponential decay with
`gamma = 1 - kappa`; the legacy model is therefore a **special case** and is kept as a
baseline (`decay.py`).

**Update step** for a cell observed this step (in a UAV footprint). Work in log-odds,
`l = log(b/(1-b))`. Each calibrated human detection k with probability p_k in the cell
contributes a likelihood ratio, with pi = training prevalence of TPs among emitted
boxes (documented how estimated):

    LR_k = [p_k/(1-p_k)] / [pi/(1-pi)]
    l_i(t) = log(bbar_i/(1-bbar_i)) + tau * sum_k log(LR_k) + [no detection] * log( (1-s) / (1-f) )

- `s` = per-observation sensitivity, `f` = per-observation false-alarm rate, both
  estimated on validation under the same pipeline settings.
- `tau in (0,1]` tempers the conditional-independence assumption (detections in one
  cell are not independent); sweep it, default 0.5.
- Cells **not observed** this step get the predict step only (no negative evidence).
- Clip `b` to `[1e-4, 1-1e-4]` for numerical stability.

Required properties (unit/property tests): b stays in (0,1); more/higher-confidence
detections never decrease belief; with no observations and `kappa>0`, b converges
monotonically to `b0`; negative evidence lowers belief; legacy decay recovered when
lambda=0, no evidence.

**Animal value** `v_i(t)` per cell: smoothed (EMA) calibrated animal-detection mass,
normalised to [0,1], plus a static prior map. This is the *target value* in the game.

---
## 7. Game model

### 7.1 Payoffs  **[DEFAULT — confirm in §11]**
Targets = cells i = 1..N (N = H*W). Defender coverage `x_i in [0,1]`, `sum_i x_i <= m`
(m = patrol resource units; legacy used m = 1, which is a single resource).

    Defender: U^d_i(x) = x_i * Rd_i + (1 - x_i) * Pd_i     (Rd_i >= 0 > Pd_i)
    Attacker: U^a_i(x) = x_i * Pa_i + (1 - x_i) * Ra_i     (Pa_i < 0 < Ra_i)

Mapping from perception (**modelling assumption, state it in the paper and ablate it**):
- `Ra_i = v_i * (eps + (1 - eps) * b_i)` — attacker reward scales with animal value and
  with belief that poacher activity is present/nearby (eps small, e.g. 0.1).
- `Pa_i = -c_pen` (capture cost, constant or scaled by terrain).
- `Rd_i = +g * v_i` (value of protecting), `Pd_i = -v_i` (loss if attacked uncovered).
- Variant A (alt): `Ra_i = v_i` and belief only enters the SUQR attractiveness (§7.3).
Whichever mapping is used, keep one documented function in `payoffs.py`.

### 7.2 Strong Stackelberg Equilibrium (rational attacker)  **[DECIDED]**
**Intuition.** The defender publishes odds; the attacker picks the room that looks best
to them; the defender wants the version of the odds that, after the attacker's best pick
(ties broken in the defender's favour), is best for the defender.

For each candidate attacker target j solve LP_j:

    max_x  U^d_j(x)
    s.t.   U^a_j(x) >= U^a_i(x)   for all i
           sum_i x_i <= m,  0 <= x_i <= 1

SSE value = max_j value(LP_j) over feasible LPs; return its x*, j*. Implement with
`scipy.optimize.linprog(method="highs")` (drop PuLP/CBC; keep as optional). Also
implement **ORIGAMI** (exact, fast for this structure) and cross-check:
- Correctness tests: on >= 200 random small games (N <= 8), the multi-LP, ORIGAMI and a
  brute-force/MILP check agree on defender value within 1e-6.
- Property tests: coverage feasible; attacker best-response consistent; SSE defender
  value >= value of the maximin (zero-sum-style) strategy and >= uniform coverage.
- Scaling benchmark: solve time vs N in {25, 100, 400, 1600} (E4).

### 7.3 Bounded-rational attacker (SUQR)  **[DECIDED as primary evaluation attacker]**
Attack probabilities (softmax over a subjective utility), with `psi_i = log(b_i + 1e-3)`:

    q_i(x) = exp(w1*x_i + w2*Ra_i + w3*Pa_i + w4*psi_i) / sum_j exp(...)
    Defender maximises  sum_i q_i(x) * U^d_i(x)   s.t. the same coverage constraints

Expected signs: w1 < 0 (coverage deters), w2 > 0, w3 > 0 (Pa is negative so larger |Pa|
repels), w4 >= 0. **Do not cite specific "literature" parameter values from memory.**
Set magnitudes by a documented sweep, and test robustness to *misspecified* weights (E7).
The problem is non-convex: optimise with projected gradient (PyTorch autograd, projection
onto the capped simplex) with K >= 20 random restarts; report best-of-K and the restart
spread. **[OPTIONAL]** piecewise-linear MILP formulation as a cross-check on small N.

### 7.4 Robust variant  **[OPTIONAL]**
Interval belief `b_i in [b_lo_i, b_hi_i]` from the ensemble/credible interval; maximise
worst-case defender utility over the interval (interval-uncertainty security game).

### 7.5 From marginals to actions
`sampling.py`: sample an actual patrol assignment whose per-cell marginals equal `x`
(systematic/comb sampling), so the simulator uses realised patrols, not expectations.

### 7.6 Path feasibility  **[OPTIONAL, Phase 9]**
Replace cell coverage by mixed strategies over feasible patrol routes on a time-unrolled
graph (battery/turn/velocity limits), compact flow formulation + marginal decomposition.

---
## 8. Closed-loop simulator (the main evaluation instrument)

**Honesty note.** BIRDSAI videos have no geo-referencing, so real footage cannot give
a real reserve map. Therefore: (a) real data validates the *detector and calibration*;
(b) a *synthetic reserve simulator* evaluates the *planning*, with detector behaviour
emulated from the real detector; (c) a *replay mode* pushes real BIRDSAI sequences
through the full pipeline (image-plane grid) as a qualitative demonstration only.
These limits must be stated in the paper.

- **[DECIDED]** `GreenSecurityEnv` (Gymnasium API), seeded. Grid H x W (default 10x10;
  scaling tests 20x20, 40x40). Animal-density field from seeded Gaussian mixtures with
  slow drift. Poacher arrivals: Poisson process at boundary entry points; poachers walk
  toward a target chosen by an attacker model (rational best-response *or* SUQR),
  attack on arrival. An attack on a cell **fails** if the realised patrol covers it
  (or intercepts within radius r), else it succeeds.
- **Core simulator abstraction:** The current main environment evaluates marginal
  cell coverage, not UAV flight trajectories. The attacker responds to the committed
  marginal vector `x`; comb sampling realizes a discrete patrol `A`; an interception
  occurs when a poacher occupies a cell in `A`. UAV positions currently follow a
  scripted orbit used to define sensor footprints and are not constrained by `A`.
  Velocity, battery, route feasibility, and radius-based interception are not part of
  the core benchmark. The optional Phase 9 path-planning code is a separate extension
  and must not be represented as integrated into the primary evaluator.
- **[DECIDED]** Sensors: k UAVs each observe a footprint window per step (config).
  **Noise-conditioned empirical detector model:** for each noise level sigma in
  {0, 0.1, 0.2, 0.3, 0.4, 0.5} add Gaussian noise to val/test thermal frames (and optionally
  random dropout/occlusion), re-run the *real* detector, and store the empirical
  distributions of (a) calibrated scores for TPs, (b) scores for FPs, (c) per-object
  detection probability. The simulator samples detections from these. This ties the sim
  to the real detector and gives a meaningful "sensor noise" axis.
- **[DECIDED]** Metrics per episode: fraction of animal value protected (primary),
  attacks prevented/succeeded, mean time-to-first-detection of an intruder, mean
  time-to-intercept, defender cumulative utility, false-alarm patrol waste
  (patrol-steps on cells with no poacher within horizon), solve latency.
- **[DECIDED]** An **oracle** planner (knows true poacher positions) as an upper bound.

---
## 9. Baselines, experiments, statistics

Baselines (name honestly, document exactly what each does):
- B0 `uniform` — uniform random coverage.
- B1 `static-prior-SSE` — SSE using a fixed historical prior (a *PAWS-style* simplification;
  never call it "PAWS" without saying it is a reimplementation).
- B2 `binary-reactive` — threshold detections at tau_bin, reactive allocation to flagged
  cells (a *GUARDSS-style* simplification pending verified citation).
- B3 `legacy-agentic` — the original pipeline (raw scores, exp decay, original LP).
- B4 `ours` and ablations (below). B5 `oracle`.

Experiments (each = config + script + saved results + figure/table):
- **E1** Detector benchmark (§4). **E2** Calibration (§5), per noise level.
- **E3** Belief: none vs legacy exp-decay vs Bayes filter; sweep gamma/kappa/lambda/tau
  **on protection outcomes and detection latency** (not on decay curves).
- **E4** Solver correctness and scaling (§7.2).
- **E5** Main benchmark: planners x noise level x attacker model {rational, SUQR}.
- **E6** Factorial ablation: {raw, calibrated} x {no memory, exp decay, Bayes filter} x
  {rational-SSE, SUQR planner} x {with/without uncertainty term}; also payoff-mapping
  variants from §7.1.
- **E7** Robustness: misspecified SUQR weights; day/night and real<->synthetic shift;
  larger grids; more/fewer resources.
- **E8** Latency: ms and FPS per stage (detect / calibrate / belief / solve / total) on
  the available hardware. Only claim Jetson numbers if measured on a Jetson.

Statistics: >= 20 seeds per cell, mean +/- 95% bootstrap CI, paired Wilcoxon
signed-rank, Holm correction, report effect sizes. Fix seeds in config; log them.
Tables auto-generated to LaTeX/Markdown from `metrics.json`; figures only from saved results.

---
## 10. Engineering requirements

- `pyproject.toml` (PEP 621), pinned deps + lock; `Makefile` targets: `setup test lint
  type data train calibrate sim experiments figures reproduce docs`.
- `make reproduce` regenerates every table and figure from raw data/checkpoints.
- CI (GitHub Actions): ruff, mypy, pytest (CPU), split-leakage check, docs build.
- Pre-commit hooks (ruff, end-of-file, large-file guard). Conventional Commits.
- Docker image (CPU) + optional CUDA image. No absolute paths; Windows + Linux friendly.
- Experiment tracking: MLflow local file store **[DEFAULT]**; DVC for dataset/weights
  pointers **[OPTIONAL]**. Model weights not committed to git (release asset/HF hub).
- Serving: FastAPI `POST /frame` (image -> detections, calibrated scores, belief update,
  coverage) and `GET /belief`; video/RTSP adapter `stream.py`; Streamlit or Plotly Dash
  dashboard showing live belief heatmap and patrol coverage.
- Export: ONNX (+ TensorRT FP16 if a compatible NVIDIA GPU is available) with an
  accuracy-parity check (mAP drop <= tolerance in config) and latency table.
- Docs: `README.md` (architecture diagram, 5-minute quickstart, results summary with
  links to generated tables), `docs/model_card.md`, `docs/limitations.md`, `CITATION.cff`.
- Security/privacy hygiene: no secrets in repo; dataset license respected; no raw
  dataset redistribution.

---
## 11. Open decisions (human confirms; default shown)

| ID | Decision | Default | Status |
|---|---|---|---|
| D1 | Grid sizes | 10x10 main; 20x20, 40x40 scaling | CONFIRMED (2026-10-25) |
| D2 | Resource units m and UAV count/footprint | m = 5, 2 UAVs, 3x3 footprint | CONFIRMED (2026-10-25) |
| D3 | Primary evaluation attacker | SUQR (+ rational as secondary) | CONFIRMED (2026-10-25) |
| D4 | Payoff mapping (§7.1) | main mapping above; Variant A as ablation | CONFIRMED (2026-10-25) |
| D5 | Target venue / deadline | decide before Phase 6 | UNCONFIRMED |
| D6 | Compute budget / GPU details | RTX 5070 Laptop / 8,151 MiB; human authorizes needed training/run time, without a fixed numeric cap; measure a bounded pilot first | CONFIRMED (2026-10-25) |
| D7 | May the agent launch runs > 30 min unattended? | Authorized for necessary project training/runs by the human on 2026-10-25; use explicit bounded per-run settings | CONFIRMED |
| D8 | Repo license | MIT (source code only; dataset terms remain separate) | CONFIRMED (2026-11-16) |
| D9 | AI-assistance disclosure wording for the paper/report | follow venue and university policy | UNCONFIRMED |

D1–D4 were explicitly confirmed by the human in this chat on 2026-10-25.
This confirmation specifies future evaluation settings; it does not validate
historical experiments or turn existing demo defaults into research results.
For D6 the human selected a CUDA GPU. A subsequent local `nvidia-smi` probe found
an RTX 5070 Laptop GPU with 8,151 MiB memory and driver 610.88; the training time
budget was subsequently delegated: "take the needed time to training and run".
`venv/` retains CPU-only PyTorch; `venv-gpu/` has verified
PyTorch 2.14.1 with CUDA 13.0, tensor/NMS checks, and synthetic-frame inference. CUDA
package downloads over 1 GB and long runs require approval under AGENTS.md and
D7. The human explicitly approved the CUDA environment setup/download on
2026-10-25. The human subsequently authorized necessary training/run time while
explicitly leaving Git setup deferred. For this workspace, runs may use an explicit
`source_snapshot` provenance mode: save source bytes and a content-hashed manifest,
record Git as unavailable, and disclose this deviation from the Git-SHA protocol.
Do not fabricate a revision or initialize Git. The setup proposal and status are in
`docs/GPU_SETUP_PLAN.md`.

---
## 12. Limitations that MUST appear in the paper and `docs/limitations.md`
- Planning evaluation is in a synthetic simulator; BIRDSAI is not geo-referenced.
- Detector emulation uses empirical distributions from BIRDSAI; domain gap to real reserves.
- Payoff mapping from perception to game utilities is a modelling assumption.
- SUQR parameters are assumed/swept, not learned from real poaching data.
- Baselines are simplified re-implementations of published ideas.
- Calibration is dataset-specific and may drift under domain shift.

---
## 13. Reference candidates — the HUMAN must verify every one before citing
(Agent: copy to `docs/references_to_verify.md`; do not assert details beyond title/venue/year you can confirm from the actual paper.)
- BIRDSAI dataset paper (Bondi et al., WACV 2020).
- PAWS / "When security games go green" (Fang, Stone, Tambe, IJCAI 2015) and later PAWS deployment papers.
- Conitzer & Sandholm, "Computing the optimal strategy to commit to" (EC 2006).
- DOBSS (Paruchuri et al., AAMAS 2008); ORIGAMI (Kiekintveld et al., AAMAS 2009).
- SUQR (Nguyen, Yang, Azaria, Kraus, Tambe, AAAI 2013).
- Guo et al., "On calibration of modern neural networks" (ICML 2017).
- Angelopoulos & Bates, conformal prediction tutorial.
- Interval-uncertainty security games (Kiekintveld et al.).
- GUARDSS — **citation not verified; the human must supply the exact reference.**
- Ultralytics YOLO26 documentation.
