# Recovered-data human detection pilot

Reconstructed 2,483 manifest-selected thermal frames and labels from the [official Conservation Drones source](https://lila.science/datasets/conservationdrones). See [recovery hashes](../data-recovery-20261207/summary.json). Data retains the source CDLA permissive terms; Ultralytics software/models retain their upstream terms. Images and weights are excluded from this repository.

A bounded three-epoch CPU pilot used 340 selected training frames, 400 validation frames and 400 historical test frames (208 human boxes). Training took 286.6 seconds. Selection used training labels only; checkpoint selection used validation. Five training sequences contain humans. Animals are background in this single-class task.

| Model | Human AP50 | Human AP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
| Pretrained person detector | 0.186% | 0.065% | 0.477% | 21.154% |
| Three-epoch fine-tuned detector | 1.729% | 0.697% | 6.949% | 8.173% |

**Detection remains poor.** Higher AP with lower reported recall does not establish an operational improvement. Precision/recall are evaluator-selected operating points, not a common deployment threshold. This pilot is not comparable to the historical five-class aggregate mAP. The historical test split has been inspected before; it is not untouched external validation. No planning experiment uses these new predictions. The five-class service model was not replaced with this incompatible one-class checkpoint.

The record includes configuration, model/source hashes, package versions and measured metrics. The recorded Git revision is the parent checkout; the source snapshot identifies the executed uncommitted script. Deleted original weights were not recovered; this is a new checkpoint stored locally.

Reproduce from the repository root with Python 3.10 and the documented dependencies:

```powershell
python scripts/recover_manifest_data.py
python scripts/rebuild_human_detector.py
```

Inspect script output paths before rerunning; preserve prior evidence. The recovery script caps downloads at 900 MB (this run downloaded 205 MB); the training pilot has an eight-minute cooperative budget. Next work should audit small-target labels and establish new independent sequence evaluation before selecting a larger training protocol.
