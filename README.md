# Agentic Security Game

**Thermal-perception research and reproducible patrol-planning experiments.**

This project connects object-detection evidence, a spatial belief filter, and Stackelberg security games. It also contains a separate classroom patrol planner using BFS and heaps.

The research question is whether uncertain perception and memory improve patrol decisions over simpler policies. Current evidence does not establish the full pipeline as the best planner or a reliable autonomous anti-poaching system.

## Start here

| Goal | Entry point |
|---|---|
| Inspect fresh planning results | [400-episode benchmark](docs/evidence/planning-20261207/README.md) |
| Run an interactive example without ML dependencies | `python scripts/run_semester_demo.py` |
| Understand detector limitations | [Detector recovery](docs/DETECTOR_RECOVERY_RESULTS.md) |
| Inspect verification and remaining work | [Current status](docs/PROJECT_STATUS.md) |
| Prepare an interview explanation | [Portfolio brief](docs/portfolio/results_brief.md) |

## Implemented components

- Whole-video split manifests and sequence-leakage checks.
- Detection matching, calibration metrics and training/evaluation provenance.
- Spatial belief updates, multi-LP and ORIGAMI solvers, and marginal-preserving patrol sampling.
- A seeded cell-coverage simulator with simpler baselines.
- FastAPI and dashboard components; detector inference requires local data and weights.

```mermaid
flowchart LR
  A[Thermal detections] --> B[Score transformation and spatial belief]
  B --> C[Security-game coverage probabilities]
  C --> D[Sampled patrol cells]
  D --> E[Synthetic coverage evaluation]
```

## Evidence, including negative results

The fresh benchmark uses 20 paired seeds in each of four attacker/noise conditions and compares five policies: 400 episodes. It uses the corrected evaluator but **historical sensor/calibration assumptions**, not newly validated thermal predictions. Configurations, raw episode metrics, hashes, confidence intervals and Holm-adjusted comparisons are included in the [run directory](docs/evidence/planning-20261207/README.md).

The reactive policy has the highest mean protected value in all four measured conditions. The belief-aware policy is not uniformly superior. This result is retained rather than tuning on the evaluation seeds. The simulator evaluates abstract cell coverage, not feasible drone routes or field deployment.

The separately reported detector recovery reached 11.52% held-out mAP50; human AP50 was 4.92%. Its raw local runs and weights are not included in this source distribution, so these are historical reported figures, not independently reproduced here. Fresh calibration and an independent sequence evaluation remain necessary.

The deleted dataset has now been reconstructed: **2,483 official thermal frames and labels**. A new bounded human-only pilot achieved **1.73% AP50**, versus **0.19%** for the pretrained person detector; performance remains poor. [Full pilot evidence and reproduction](docs/evidence/human-pilot-20261207/README.md) distinguish this new experiment from the historical five-class model.

## Reproduce source-only checks

Use Python 3.10 in an isolated environment. On Linux/macOS activate with `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,serve]"
python -m ruff check src/ tests/
python -m ruff format --check src/ tests/
python -m mypy src/asg/
python -m pytest tests/ -m "not gpu and not slow"
python scripts/check_docs.py
python scripts/check_semester_demo.py
```

The verified Windows package snapshot is in [requirements](requirements/portfolio-windows-py310.txt); it is not a universal lock. No GPU or thermal dataset is needed for these checks. A historical-results check is skipped when excluded local logs are absent.

## Reproduce the planning experiment

```powershell
python scripts/run_portfolio_benchmark.py --output results/portfolio/new-run
```

The output directory must be new. The [protocol](configs/portfolio_benchmark.json) fixes all conditions before execution. Runs save the revision, source/calibration hashes, package versions, all episodes and comparisons. No training or external download is performed.

## Classroom versus research inference

`python scripts/run_semester_demo.py` starts the independent synthetic DSA demonstration; see [DSA_START_HERE.md](DSA_START_HERE.md). Its animation does not measure detector quality.

The research API starts with `uvicorn asg.serve.api:app --host 127.0.0.1 --port 8000`. Without local weights, health is degraded and frame inference is unavailable. The service shares belief state across requests; multi-user isolation is not established. See [deployment scope](docs/DEPLOYMENT.md).

No field protection improvement, real-world poacher identification, flight control or production readiness is established. A human detection is not proof of poaching. See the [specification](docs/SPEC.md) and [historical overview](README_RESEARCH_HISTORY.md).

The source is MIT licensed; third-party datasets and models retain their own terms. Describe individual contributions truthfully; team metadata does not establish who implemented each component.
