# Legacy prototype — handoff summary (Oct 2026)

Source: the author's own handoff report (the original PDF should also be placed in
this folder as `legacy_handoff.pdf`). Everything below is **as claimed by the
prototype**, not independently verified. Phase 0 must re-run the code and confirm or
correct each claim.

## What it is
End-to-end pipeline: thermal frame -> fine-tuned YOLO26n detections -> map boxes to a
5x5 grid -> risk per cell -> Strong Stackelberg Equilibrium (SSE) LP (PuLP/CBC) ->
patrol coverage probabilities per cell. Re-solved every step ("agentic loop").

## Stack (as reported)
Python 3.10.11 (venv), PyTorch (CPU build reported), Ultralytics YOLO26n, PuLP + CBC,
NumPy, OpenCV, Matplotlib. Dataset: BIRDSAI thermal infrared. Classes used: human,
lion, elephant, dog, giraffe. Original repo path: `D:\agentic-security-game`.

## Original file manifest
| File | Function |
|---|---|
| `inference.py` | Scan validation frames, filter by confidence, extract boxes |
| `game_solver.py` | Base SSE LP via PuLP |
| `perception_game_loop.py` | Phase 4: live boxes -> 5x5 cells -> re-solve LP |
| `advanced_game_solver.py` | Phase 5: class threat multipliers + uncertainty penalty |
| `temporal_sim.py` | Phase 6: exponential risk decay (gamma = 0.85) over time steps |
| `benchmark.py` | Defender-utility curves vs "static PAWS" and "binary GUARDSS" baselines |
| `ablation_study.py` | Sensitivity to decay coefficient gamma |
| `runs/detect/yolo26_birdsai/best.pt` | Fine-tuned weights |
| `results/` | Exported figures |

## Original math (as reported)
Temporal risk: R_i(t) = min(1, gamma * R_i(t-1) + sum_{k in D_i(t)} C_k * w_cls(k)),
gamma = 0.85, class weights human 1.0, lion 0.4, elephant 0.3, dog/giraffe 0.2.

Uncertainty-adjusted risk: Rhat_i = R_i * (1 - 0.5 * sigma_i), sigma_i = 1 - max_k C_k.

LP: max U_D s.t. sum_i x_i = 1, x_i >= 0, U_D <= x_i(1 - Rhat_i) - (1 - x_i) Rhat_i.

## Claimed results (UNVERIFIED — re-derive in Phase 0/6)
- Defender utility U_D >= 0.73 at sensor noise sigma = 0.50 vs 0.44 (binary GUARDSS)
  and 0.55 (static PAWS).
- gamma = 0.85 "optimal" (the supporting figure only shows decay curves, not utility).
- Example allocation: target cell (1,2) 20.9%, other cells 3.3%.

## Known problems (to be fixed by this project; see SPEC §2)
Not a true Stackelberg game (no attacker payoffs/best response); detector scores are
uncalibrated; baselines are simplified reimplementations; evaluation is a
self-designed noise simulation without seeds/CIs; threat weights mix "target value"
with "threat"; 5x5 grid is a toy; no tests/CI; hardcoded Windows paths; report
overclaims ("Deployment Ready").

## Original roadmap ideas (kept as Tier-3 options)
QRE/SUQR attackers, POMDP; continuous trajectories + multi-UAV; GIS layers + acoustic
sensor fusion; TensorRT/Jetson edge deployment; RTSP streaming.
