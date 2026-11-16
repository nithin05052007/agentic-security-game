# Reduced Phase 1 results

The human approved using the three completed YOLO26n/640 training seeds instead
of completing the 18-fit model/resolution comparison. This is reduced-scope
Phase 1 completion, not completion of the original comparison or whole project.

The generated seed summary (`../results/E1_summary/20261025T160451299683Z/table_seed_summary.md`, local results; excluded from source upload)
records mean held-out SDK AP50:95 **0.03023** and human AP50:95 **0.01740** (fractions).
Mean AP50 is **0.07467**. These are poor held-out results; they do not support
deployment or a perception-performance claim. Exploratory seed-only intervals
resample three training seeds on one fixed test split. They do not quantify
uncertainty across new videos or reserves. No method comparison or significance
test is supported by this reduced experiment.

The primary data protocol uses 2,483 curated real images, with a whole-video
1,683/400/400 split. Independent human support is five/two/two sequence groups.
Evidence: curation metrics (`../results/E1_official_data/20261025T111254022290Z/metrics.json`, local results; excluded from source upload).
The split is custom, not the official benchmark partition. Clean known-class
frame selection changes prevalence. Dog and lion test AP, synthetic-source AP,
and large-object AP are unsupported. Day/night strata are not validated:
TODO: not yet measured.

The human fixed the cell at YOLO26n/640 to save time. Within it, the median
validation AP50:95 seed is 17; its checkpoint is configured in
`configs/detector/yolo26.yaml`. The selection record (`../results/E1_selection/reduced-20261025T155641902683Z/metrics.json`, local results; excluded from source upload)
was saved before test evaluation. This choice does not establish model-family
or resolution superiority. The extra completed 960px run and cancelled fifth run
remain preserved and excluded from the primary report.

Per-seed evaluation records, each with source/config/checkpoint/data provenance:

- Seed 17 (`../results/E1/20261025T155814984129Z/metrics.json`, local results; excluded from source upload)
- Seed 29 (`../results/E1/20261025T155919383793Z/metrics.json`, local results; excluded from source upload)
- Seed 43 (`../results/E1/20261025T160021463597Z/metrics.json`, local results; excluded from source upload)

Each folder includes raw curves/confusion and COCO inputs, per-class AP,
area/source metrics, and measured SDK per-image latency. Reciprocal latency is
not sustained video throughput. PNG figures are 300 DPI; vector PDFs are saved
alongside. The aggregate figure was visually inspected. Unsupported values are
null, not invented zeros.

Regeneration uses the two commands in the Makefile `figures` recipe:

```powershell
venv-gpu/Scripts/python.exe -m asg.eval.plots
venv-gpu/Scripts/python.exe -m asg.eval.tables
```

`make` is unavailable on this Windows command path, so its recipe was run directly.
All measurements derive from saved artifacts. Source snapshots replace unavailable
Git only under the human's explicit authorization. Initial pretraining overlap
is unaudited. See the [walkthrough](walkthroughs/phase-1-reduced.md) for verification
and the [current status](PROJECT_STATUS.md) for later work.
