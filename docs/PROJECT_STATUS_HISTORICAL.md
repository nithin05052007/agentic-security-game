> Historical research material. Use [current verified status](PROJECT_STATUS.md) for portfolio claims; older detector/planning scores and deployment wording are not current evidence.

# Advanced semester response update

Coordinated bounded matching, observation-only predictive interception, track expiry,
operator-view hidden actors and exportable episode metrics are implemented.
296 tests pass; genuine preset/team logs are in advanced-response-smoke.json.
See docs/walkthroughs/advanced-response.md. Current local server session 82521,
port 8765; earlier session references below are historical. Research stays deferred.

# Wildlife response correction

CCTV/drone sightings now dispatch ground rangers using last-known cells and BFS.
Only ground rangers arrest; SSE resources count rangers. Live command panel and
editable actor cadence added. See docs/walkthroughs/wildlife-response.md.
Current server tool session 11355 on port 8765; older session references below
are historical. Research work remains deferred.

# Current project status

**Current course delivery: interactive wildlife studio.** Forest editing,
drones/rangers/CCTV, sensor observations, SSE/greedy/uniform comparison and toy
route animation are implemented. Vision Studio supports actual laptop webcam,
thermal replay and local file inputs. The camera was verified on CUDA and
released without saving images. The full suite passes **281 tests**.
See [the studio guide](STUDIO_GUIDE.md) and
[walkthrough](walkthroughs/wildlife-studio.md). Research execution stays deferred.

**Current delivery: semester-three DSA project, complete under the human's new
scope.** Start with [DSA_START_HERE.md](../DSA_START_HERE.md). A standard-library
local demo, written report, viva guide, tests and standalone submission ZIP are
provided; see [the walkthrough](walkthroughs/semester-dsa.md). The full suite
passes 267 tests. No further research execution is scheduled. The research
status below is historical/deferred and does not define the course submission.

Updated 2026-10-25. The source contains implementations across the planned phases,
but implementation presence does not establish completion of the research plan.
Serving corrections and the approved Phase 1 CUDA preparation are verified locally.

## Active execution

Phase 2 has started under the human's continuation instruction. The
[execution plan](PHASE2_EXECUTION_PLAN.md) fixes the calibration selection and
empirical-table protocol. A CUDA process is collecting resumable per-image raw
predictions in `results/E2_cache/20261025T161344194464Z`; this is not yet a fitted
calibrator or completed Phase 2. No omitted detector training was restarted.

The human-approved reduced Phase 1 scope is complete: three YOLO26n/640 seeds
(17, 29, 43), held-out evaluations, saved-result aggregate/figures, selected
checkpoint config, and local checks. See [the results](PHASE1_RESULTS.md) and
[walkthrough](walkthroughs/phase-1-reduced.md). Held-out accuracy is poor; this
supports no deployment or superiority claim. Model-family and complete resolution
comparisons were explicitly omitted. Original Phase 1 task 3 is not satisfied
in full; day/night metadata remains unvalidated.

The original 18-fit coordinator/matrix were intentionally stopped. Do not restart
them. Extra completed/interrupted artifacts and pre-cancellation ledgers remain.
The reduced ledger is `outputs/phase1-reduced/20261025T155641902683Z/state.json`.
The continuation schedule now follows the reduced scope rather than the old matrix.

CPU and CUDA-environment suites each pass 254 tests with no failures, errors or
skips. Ruff, formatting, mypy and primary sequence-leakage checks pass. Current
logs are in `outputs/verification/native-training/reduced-*`. The prior wheel
verification was against the earlier source and is historical, not a verification
of these latest reporting changes.

The full project remains incomplete. Fresh detector calibration/noise tables are
next, followed by later phases one at a time. Git remains explicitly deferred;
source snapshots are authorized. The official data acquisition is complete under
the approved cap; no additional data download is authorized.

## Verified locally

- The current CPU suite passes, including API integration and headless dashboard
  interactions. Windows loopback initialization requires running outside this
  environment's sandbox. See the [serving walkthrough](walkthroughs/phase-7-serving-integrity.md)
  for verification artifacts and scope.
- A separate `venv-gpu/` has verified CUDA tensor operations, torchvision NMS,
  and synthetic-frame YOLO inference on the RTX 5070. Both CPU and CUDA environments
  pass the current suite. See the [CUDA walkthrough](walkthroughs/phase-1-cuda-and-detector-reporting.md).
- Sequence leakage checks enforce whole-video separation, without rare-class
  exceptions. Dog, human, and giraffe do not have independent held-out sequences
  in the bundled subset.
- Official annotation listings identify every bundled sequence as real; the old
  numeric-ID synthetic heuristic was incorrect. Manifest v2 also moves one whole
  lion sequence to test, so elephant/lion have support in every split. See the
  [data provenance audit](DATA_PROVENANCE.md); manifest v1 remains preserved.
- Simulator regression checks preserve committed coverage for the attacker and
  use sampled patrols for interception. This is an abstract cell-coverage model.
- An offline wheel build and import check pass with existing local dependencies.
  Model weights and datasets are not bundled. Legacy Python copies still match.

## Required before current scientific results can be reported

1. Review and execute the remaining training matrix. D6/D7 now authorize necessary
   training/run time on the verified RTX 5070 Laptop GPU. A one-epoch BIRDSAI pilot
   completed on the corrected split; it is not a final E1 detector comparison.
2. Preserve provenance without initializing Git. The human explicitly left setup
   deferred and authorized proceeding. Source-snapshot mode archives source bytes
   and their manifest hash, records Git as unavailable, and detects changes.
   This deviation is disclosed; old artifacts cannot retroactively acquire a
   valid source snapshot or commit SHA.
3. Retrain the detector using the corrected sequence split. Evaluating old weights
   alone does not establish independence from their original training frames.
4. Regenerate calibration, detection-noise tables, and belief parameters using
   valid detector provenance. Current calibration does not identify its split hash.
   The bundled subset cannot establish human-detector calibration on independent
   human-containing validation/test sequences; more data or a documented narrower
   evaluation claim is needed.
5. Rerun the planned experiments with logged configurations, seeds, versions, and
   revision IDs. D1–D4 are now confirmed; the main payoff mapping remains primary,
   with Variant A as an ablation. Historical simulator results are not current evidence.
6. Generate tables, figures, confidence intervals, paired comparisons, and paper
   claims from those runs. Verify references, venue requirements (D5), repository
   license selection (D8), and AI-assistance disclosure (D9) with the human.

## Remaining engineering acceptance gaps

- Docker is unavailable on the current command path. A clean-machine image build
  and runtime check have not been performed.
- Dependency ranges and an environment snapshot do not constitute a portable lock.
  Windows GPU version constraints are recorded, but cross-platform hash-locked
  dependency resolution remains pending.
- `make train` now invokes the [training runner](TRAINING.md), with explicit Hydra
  settings and dry-run default. Its default requires clean Git; the authorized
  source-snapshot mode supports this Git-deferred workspace. Existing-weight
  evaluation is `make detector-eval`, now requiring a provenance-checked completed
  fit. Make's Python interpreter can select the GPU environment. The native SDK
  check fits artificial fixtures and verifies updates/checkpoints/evaluation export;
  a bounded BIRDSAI pilot also completed. See the [evaluation guide](DETECTOR_EVALUATION.md).
- E1 reports use completed timestamp records with matching provenance. Fixed
  fallback scores, percentages, and fabricated leakage bars have been removed.
  `make figures` defaults to current Phase 1 outputs; three reduced-scope
  held-out evaluations and their aggregate are saved. Standard COCO area/source export passes a native SDK fixture check;
  the full comparison matrix remains unmeasured, and synthetic-source AP lacks data.
- Offline belief-parameter estimation and sequence-replay scripts still need
  alignment with the shared manifest/calibrator and detector confidence settings
  before regenerated Phase 4 artifacts can be accepted.
- ONNX numerical output checks do not establish held-out labeled-test mAP parity.
- Sustained video/RTSP behavior, concurrent scenario isolation, target-hardware
  latency, and the Phase 7 coverage target need their own verification.
- Local test success does not establish that remote CI ran or that a fresh clone
  reproduces the complete research workflow.

Optional route-feasibility code remains separate from the primary evaluator.
No field deployment or flight-feasibility claim is established.
