# Expanded detector attempt authorized

Read docs/EXPANDED_DETECTOR_PLAN.md. The human accepted a longer attempt after
a 1–2 hour estimate. Inspect outputs/expanded-detector/*/state.json and its log.
No duplicate GPU fits, no source/config edits during frozen stages, no old matrix.
90% is aspirational and unachieved. Git remains deferred.

# Final detector attempt and PPT content completed

The deadline-bounded head-only fit and test evaluation finished. AP50 11.42%,
not 90%, and slightly below the earlier YOLO26s 11.52%. No further fits under
this deadline. Read docs/DETECTOR_FINAL_ATTEMPT.md.
User now needs PPT content, prepared as docs/PPT_CONTENT.md following the
15-slide supplied reference, with primary literature sources and genuine figures.
No application weights were silently replaced. Earlier active-run headers below
are historical; no training remains active.

# Final deadline-bounded detector attempt active

Read docs/DETECTOR_FINAL_ATTEMPT.md. A classification-head-only fit is running
(tool session 83811); do not duplicate fits or alter source/config while frozen.
Human has at most one hour for all work including PPT. Fit budget is 12 minutes.
After completion inspect the ledger, record the real result and stop new training.
90% is unachieved, never promise or fabricate it.

# Detector recovery completed; 90% target not reached

Read docs/DETECTOR_RECOVERY_RESULTS.md. Both fits and conditional evaluation have
finished. New YOLO26s test mAP50 11.52%, precision 23.38%, recall 17.92%.
Do not repeat fits or claim 90%. Default model was preserved because recall fell
and overall accuracy remains poor. No research matrix or automation was restarted.

# Focused detector recovery authorized on 2026-10-26

Read docs/DETECTOR_RECOVERY_PLAN.md. User explicitly requests detector improvement.
Inspect newest outputs/detector-recovery/*/state.json and recovery training log.
Do not duplicate active GPU work, change source/config during a fit, restart the
old matrix, or promise 90%. All earlier artifacts and default models remain intact.

# Advanced semester response update

Coordinated bounded matching, observation-only predictive interception, track expiry,
operator-view hidden actors and exportable episode metrics are implemented.
296 tests pass; genuine preset/team logs are in advanced-response-smoke.json.
See docs/walkthroughs/advanced-response.md. Current local server session 82521,
port 8765; earlier session references below are historical. Research stays deferred.

# Current correction: sensor-driven interception

CCTV/drone sightings now dispatch ground rangers using last-known cells and BFS.
Only ground rangers arrest; SSE resources count rangers. Live command panel and
editable actor cadence added. See docs/walkthroughs/wildlife-response.md.
Current server tool session 11355 on port 8765; older session references below
are historical. Research work remains deferred.

# Authorized continuation checkpoint — 2026-10-25

## CURRENT USER GOAL: semester DSA delivery (completed)

### Latest requested output: polished interactive wildlife studio

User explicitly requested real laptop webcam and a forest editor with drones,
rangers, CCTV, animals, simulated poachers, obstacles and game theory. Implemented
under `src/asg/semester/`; root page serves `studio.html` with `studio.js/.css`.
Prior demo is preserved as `/classic`. Current main live server is tool session
9765 on http://127.0.0.1:8765; staging session 74987 on 8766 may still hold a user's
edited scene. Do not interrupt the user's editor or camera unnecessarily.
The root studio has no camera active by default. Browser webcam controls and
actual CUDA person detection were verified, then Stop released the device.
Camera images are not saved. COCO model serves RGB camera/files; thermal model
serves recorded replay. No person is automatically labelled a poacher.

Exact existing multi-LP SSE is used on animal targets, compared with greedy and
uniform allocation. BFS routes and moving/capture events remain a separate toy.
Drone radius two, ranger radius one, CCTV adjustable Manhattan footprints; sensor
observations can gate threat inputs. Static utilities are not toy capture rates.
Full test suite: 281 passes, no failures/errors/skips. See studio-full-suite.xml,
studio-smoke.json, studio-final-smoke.json and studio-forest.png under
outputs/verification/native-training/. Guide: docs/STUDIO_GUIDE.md.
No training, downloads or recurring research automation were resumed.

The user additionally requested actual YOLO predictions together with paths.
This is implemented as `--live` / `START_YOLO_DEMO.bat`. Use the GPU environment
without `-S` for this mode. `/api/live/info` lists local replay sequences;
`/api/live/frame` runs actual inference, maps box centres into the grid, and
returns annotated JPEG plus computed paths and updated scenario. No training.
The current live server uses port 8765; verify live process before restarting.
The full suite now passes 269 tests. See `semester-live-smoke.json` and
`semester-yolo-output.jpg` under `outputs/verification/native-training/`.
The old manual course mode still needs only stdlib; the optional real replay
needs local model/data/dependencies. It is recorded-frame replay, not webcam,
GPS route planning or reliable human detection.

The human explicitly abandoned the fully validated research deliverable for now
and requested a semester-three DSA project within one hour. This supersedes ALL
research continuation instructions below. Do not resume model training,
calibration, matrix comparisons or research sweeps. The recurring automation
`continue-security-game-project` has been deleted.

Use `DSA_START_HERE.md` and `docs/walkthroughs/semester-dsa.md`. The course demo is
implemented, tested and packaged. The local standard-library server is running
on http://127.0.0.1:8765 (tool session 4114). No GPU or third-party packages needed.
The exact submission ZIP is recorded in
`outputs/verification/native-training/semester-package.json`.
The full suite passes 267 tests; the fresh extracted submission reproduces sample
routes with Python site packages disabled. Research data/results remain preserved.
Future work should follow the user's next course/demo request rather than the
deferred research roadmap. Student name/register number remain for the human to
fill in the supplied report.

The remaining text is historical context only.

## Superseding human scope change

### Phase 2 now active (supersedes the historical checkpoint below)

Read `docs/PHASE2_EXECUTION_PLAN.md`. The human's instruction to continue without
routine approvals authorizes this phase. Fixed class-label/score alignment in
the calibration collector, equal-score isotonic fitting, and silent unreadable
frame skipping, with regression tests. Lint/format/mypy pass; 13 targeted matching
and new calibration regressions pass. Full preflight suite log:
`outputs/verification/native-training/phase2-preflight-suite.xml`.

**Live CUDA raw-cache process: tool session 78247.**
`venv-gpu/Scripts/python.exe scripts/run_phase2_cache.py`
Log: `outputs/verification/native-training/phase2-cache.log`.
Run: `results/E2_cache/20261025T161344194464Z/metrics.json`.
Do not launch duplicates. Source/configuration must stay unchanged during this
cache run: its final guard checks the content hash. Documents/tests are excluded.
It verifies all three training archives/data/config/checkpoint inputs, records
per-frame hashes, boxes/classes/scores/GT, caches completed frames individually,
and checks inputs again. On a genuine interruption, inspect failure and verify
live identity before `--resume results/E2_cache/20261025T161344194464Z`.

The cache comprises clean val/test for all three seeds plus all six corruption
levels for seed 17 (16 cells, 400 images each). It is raw prediction collection,
not fitted calibration or Phase 2 completion. No additional training occurs.
Once it completes, implement the plan's group-held-out validation selection,
per-class calibrators and clean-test ensemble association; noise tables must use
validation only, leaving test for metrics. Preserve the historical global
calibration table. Do not run the old `calibration.py` E2 main: it still hardcodes
old weights/manifest and overwrites the historical table. Wire the new supported
runner to `make calibrate` only after implementing/verifying it.

The human explicitly chose to finish Phase 1 sooner with ONLY the three completed
YOLO26n/640 seeds 17, 29, 43. The 18-fit coordinator/matrix were stopped, their
pre-cancellation ledgers and all artifacts preserved. DO NOT restart them.
The reduced runner is `scripts/finish_phase1_reduced.py`; its active ledger is
`outputs/phase1-reduced/20261025T155641902683Z/state.json`.
Evaluation session 16073 has completed. Do not relaunch training or evaluation.
The reduced-scope acceptance review is complete; see docs/PHASE1_RESULTS.md.
An initial evaluation path-guard failure was fixed before evaluation started;
its log and failure history are retained. Resume skips verified completed work.
The automation prompt now follows this reduced scope. The three held-out evaluations, aggregate/tables/figures, downstream checkpoint
config, checks and walkthrough are complete. CPU and CUDA-environment suites
each pass 254 tests. Next work is Phase 2 planning and fresh calibration. Document the omitted comparisons instead of checking off
the full original training task. No model-family/resolution superiority claim.

The earlier checkpoint below is historical and superseded where it describes
the full matrix as active or required.

The user requests completion without further “next” commands. Continue actual
authorized work, one phase at a time, and do not mark research work complete from
engineering checks alone.

## Live processes and state

- Approved downloader completed, most recently tool session `85594`.
  State: `data/raw/birdsai-official/download_state.json`.
  Log: `outputs/verification/native-training/official-real-download.log`.
- Active approved coordinator tool session: `35783`.
  State: `outputs/phase1-pipeline/20261025T103056892467Z/state.json`.
  Launch log: `outputs/verification/native-training/pipeline-launch.log`.
  Its stage logs appear in that pipeline directory. It automatically proceeds
  from download completion to extraction/curation, expanded-data capacity and the
  final matrix. Do not launch duplicates.
- The frozen matrix is active:
  `outputs/phase1-matrix/20261025T111652987235Z/state.json`.
  Its source hash is `ab8a38b8951804105423f13a513e34d926016069604f9091593c87ea7a001013`.
  Do not modify source, scripts, configs, requirements or data metadata during it.
- Active heartbeat: `continue-security-game-project`, every 30 minutes, attached
  to this chat. The user explicitly approved the persistent schedule after the
  initial automatic-review rejection. Stay quiet during routine progress; act on
  failures, completion and required input.

Session IDs can expire; use recorded state/logs and verify live process identity
before any restart. The source/configuration must remain unchanged during the
frozen matrix. Documents are outside its source manifest; metrics and hashes are
the authority for interpreting results. Never fake Git provenance.

## Decisions and constraints

D1–D4 are confirmed. The user authorized necessary training/run time for D6/D7,
explicitly deferred Git, authorized hashed source snapshots, and approved only the
two official real-image archives under a 4.5 GB aggregate cap. No Git initialization,
push/PR, file deletion, system-wide package installation, or simulation-archive
download is authorized. Preserve `legacy/` and old datasets/results.

The full project is not complete. Phase 1 execution and acceptance come first;
later calibration/noise/belief/experiment artifacts must be regenerated from valid
new detector provenance. D5 (venue), D8 (license) and D9 (disclosure wording) still
need human decisions at their appropriate stages. Ask only when those decisions
actually affect required work, while completing independent authorized work.

## Key verified records

Both CPU and CUDA environments pass 248 tests with no skips. Native artificial
CUDA fitting and COCO export pass; real bundled-data one-epoch/capacity pilots
also pass. These are not final E1 comparisons. The offline wheel matches all
packaged Python sources; legacy copies match and credential-pattern scans are
clean. See `docs/verification/native-training-and-e1.json`.

Official directory listings disproved the old numeric-ID source heuristic: the
bundled subset is real-only. Bundled manifest v2 restores lion test support and
keeps v1 unchanged. The old pilot used v1 and must not be evaluated as independent
of v2. Official annotation metadata identifies independent human-containing
sequences; the expanded-data converter requires human support across at least
three training and two videos per held-out split. Curation is explicitly capped,
known-class and clean-frame only; it changes prevalence and the original official
partition. See `docs/OFFICIAL_DATA_SETUP_PLAN.md` and `configs/official_dataset.yaml`.

Windows sandboxing blocks some file renames and loopback initialization. Full
verification succeeds outside that sandbox; do not add blanket Windows skips.

## Latest completed data work and remaining Phase 1 review

The two approved archives total 4,033,495,843 bytes. A truncated test transfer was
resumed without discarding its partial file. The legacy anonymous Azure endpoint
requires bounded ranges; the downloader now uses explicit start/end bytes and
If-Match, checks returned ETag/range, and retains failure history. Download and
extraction are complete; no simulation archive was acquired.

The completed curated-data run is
`results/E1_official_data/20261025T111254022290Z/metrics.json`: 2,483 images,
1,683/400/400 split, human support across five/two/two independent sequence groups.
Original-label clean lion support is only two groups, so train/val is possible but
test AP is unsupported. The earlier proposed three-way lion constraint stopped a
data attempt; its failure/source/staging files are retained. Giraffe has three
eligible groups in this corpus. Do not infer original-label species coverage from
the separate bundled Roboflow dataset.

The expanded-data capacity run is
`results/E1_capacity_official/20261025T111338354567Z/metrics.json` and passed on CUDA
with requested AMP. The frozen matrix is now training its first cell. Per-fit
limits are 360 minutes; the overall operational envelope is 132 hours. These are
caps, not an ETA. Source/configuration remains frozen until execution finishes.

After the matrix, finish aggregate E1 reporting/uncertainty and acceptance review.
Align the standalone `asg.data.leakage_check` and `asg.data.to_yolo` CLI defaults
with the new primary profile; they retain historical defaults. The active data
preparer/training/evaluation use the explicit official manifest, and CI now tests
the primary profile's leakage/human support directly, so this does not affect the
running fits. Do not mutate source just to repair these CLI defaults mid-matrix.
