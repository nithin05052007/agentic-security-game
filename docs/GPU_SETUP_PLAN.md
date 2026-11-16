# CUDA environment setup — verified 2026-10-25

This prepares Phase 1 detector work. It does not launch detector training or
change any confirmed research setting. The human selected CUDA for D6; the time
budget was subsequently delegated by the human, who authorized necessary
training/run time on 2026-10-25. Execution uses bounded configurations.

## Observed local state

The local `nvidia-smi` query reports an NVIDIA GeForce RTX 5070 Laptop GPU,
8,151 MiB total memory, and driver 610.88. The working CPU environment reports
PyTorch `2.14.1+cpu`, `torch.version.cuda = None`, and CUDA unavailable.

## Completed setup

1. Create `venv-gpu/` inside this project.
2. Install PyTorch `2.14.1+cu130` and torchvision `0.29.1+cu130` from the official
   PyTorch CUDA 13.0 index, then install this project's declared dependencies.
   The official [torch wheel index](https://download.pytorch.org/whl/cu130/torch/)
   and [torchvision wheel index](https://download.pytorch.org/whl/cu130/torchvision/)
   list these Windows Python 3.10 builds.
3. Run `pip check`, verify `torch.cuda.is_available()`, check a small deterministic
   CUDA matrix product against CPU output, and save versions/device information.
4. Use the recorded result to prepare the corrected-split training plan. Any run
   expected to exceed 30 minutes needs the separate approval required by D7.

PyTorch's [CUDA packaging guidance](https://pytorch.org/blog/pytorch-2-12-release-blog/)
recommends CUDA 13.0 or newer wheels for Blackwell GPUs. Local checks established
working tensor operations, torchvision CUDA NMS, and synthetic-frame YOLO inference
on this GPU. They do not establish detector accuracy or training performance.

The direct CUDA package pins are in `requirements/gpu-windows-py310.txt`. They
are not a complete transitive dependency lock. The observed dependency versions
are in `requirements/gpu-windows-py310-constraints.txt`. Restoration commands,
run from this project directory:

```powershell
./venv/Scripts/python.exe -m venv venv-gpu
./venv-gpu/Scripts/python.exe -m pip install --upgrade pip
./venv-gpu/Scripts/python.exe -m pip install -r requirements/gpu-windows-py310.txt
./venv-gpu/Scripts/python.exe -m pip install -c requirements/gpu-windows-py310-constraints.txt -e ".[dev,serve]"
./venv-gpu/Scripts/python.exe -m pip check
./venv-gpu/Scripts/python.exe scripts/check_cuda.py --weights yolo26n.pt
```

## Approval and current scope

The CUDA packages can require more than 1 GB of downloads. AGENTS.md rule 5 says
"Ask before: downloads > 1 GB". The human explicitly approved this setup in this
chat on 2026-10-25. Installation and GPU verification completed successfully. The new
environment initially inherited pip 23.0.1, whose metadata handling rejected a
normalized dependency name; upgrading its local pip resolved that prerequisite.
The subsequent D6/D7 authorization covers necessary training/run time. Git stays
deferred; source snapshots record and disclose the alternative provenance.

## Verification artifacts

- `outputs/verification/cuda/cuda-check.json`: CUDA 13.0 available; tensor,
  torchvision NMS, and zero-image YOLO inference passed. The active predictor
  and output tensors are on `cuda:0`.
- `outputs/gpu-setup/download-check.json`: the downloaded PyTorch wheel matches
  the official SHA-256 checksum.
- `outputs/verification/cuda/pip-check.log`: no broken requirements.
- `outputs/verification/cuda/gpu-env-cpu-suite.xml`: 163 tests passed, no skips.
- `outputs/verification/serving-integrity/cpu-final.xml`: the same 163 tests passed
  in the preserved CPU environment, no skips.
- `outputs/verification/cuda/env.txt`: installed versions.

The initial model smoke check inspected the retained CPU wrapper rather than the
copied inference predictor. That check was corrected after inspecting the installed
Ultralytics implementation; its initial report is preserved in
`outputs/verification/cuda-initial-wrapper-check/cuda-check.json`. The API health
endpoint now also prefers the active predictor's device.

For details and remaining Phase 1 requirements, see the
[CUDA and detector reporting walkthrough](walkthroughs/phase-1-cuda-and-detector-reporting.md).
