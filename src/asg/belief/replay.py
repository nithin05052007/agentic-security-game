"""Qualitative replay of Bayesian spatial belief filter on real BIRDSAI test sequences.

Replays calibrated detector outputs across 3 real test sequences frame-by-frame,
comparing the spatial Bayesian belief filter against the legacy exponential decay
baseline. Generates publication-ready time-series and spatial heatmap figures.

Reference: SPEC §6, TASKS Phase 4.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO  # type: ignore[attr-defined]

from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter
from asg.belief.decay import ExponentialDecayFilter
from asg.belief.grid_mapping import GridSpec, bbox_to_cells
from asg.data.birdsai import CLASS_NAMES, CLASS_ROLES
from asg.utils.config import get_repo_root
from asg.utils.logging import get_logger

logger = get_logger(__name__)


def run_sequence_replay(
    sequences: list[str] | None = None,
    grid_size: int = 10,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute qualitative belief filter replay across 3 real sequences.

    Args:
        sequences: Sequence substrings to evaluate.
        grid_size: Dimension H=W of the spatial grid.
        output_dir: Directory to save figures and JSON metrics.

    Returns:
        Dictionary of trajectory metrics.
    """
    root = get_repo_root()
    if output_dir is None:
        output_dir = root / "results" / "belief"
    output_dir.mkdir(parents=True, exist_ok=True)

    if sequences is None:
        sequences = ["0000000060", "0000000062", "0000000067_0000000058"]

    # Load test split
    test_txt = root / "data" / "splits" / "test.txt"
    with open(test_txt, encoding="utf-8") as f:
        all_test_paths = [Path(line.strip()) for line in f if line.strip()]

    # Load model
    weights_path = root / "runs" / "detect" / "yolo26_birdsai" / "weights" / "best.pt"
    logger.info("Loading detector model from %s", weights_path)
    model = YOLO(str(weights_path))

    # Load belief params
    params_file = root / "data" / "calibration" / "belief_params.json"
    if params_file.exists():
        with open(params_file, encoding="utf-8") as f:
            b_params = json.load(f)
        pi = float(b_params.get("pi", 0.40))
        sensitivity = float(b_params.get("sensitivity", 0.3932))
        false_alarm = float(b_params.get("false_alarm", 0.0267))
    else:
        pi, sensitivity, false_alarm = 0.40, 0.3932, 0.0267

    grid = GridSpec(height=grid_size, width=grid_size)
    bayes_cfg = BayesFilterConfig(
        spatial_diffusion=0.10,
        prior_relaxation=0.05,
        pi=pi,
        sensitivity=sensitivity,
        false_alarm=false_alarm,
        tempering=0.50,
        animal_ema=0.90,
    )

    all_results: dict[str, Any] = {}
    final_states: dict[str, dict[str, np.ndarray]] = {}

    for seq_key in sequences:
        seq_paths = [p for p in all_test_paths if seq_key in p.name]
        # Sort by filename (frame order)
        seq_paths = sorted(seq_paths, key=lambda p: p.name)
        logger.info("Replaying sequence '%s' (%d frames)...", seq_key, len(seq_paths))

        bayes_filter = BayesianBeliefFilter(grid, config=bayes_cfg, prior_belief=0.05)
        legacy_filter = ExponentialDecayFilter(
            num_cells=grid.num_cells, gamma=0.85, prior_floor=0.05
        )

        frames_data: list[dict[str, Any]] = []

        for t, img_p in enumerate(seq_paths):
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            h, w = img.shape[:2]

            res_raw: Any = model(img, conf=0.15, verbose=False)
            res: Any = res_raw[0]

            human_detections: list[tuple[int, float]] = []
            animal_detections: list[tuple[int, float]] = []
            legacy_detections: list[tuple[int, float]] = []

            if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
                boxes: np.ndarray = res.boxes.xyxy.cpu().numpy()
                scores: np.ndarray = res.boxes.conf.cpu().numpy()
                classes: np.ndarray = res.boxes.cls.cpu().numpy().astype(int)

                for box, score, cls_id in zip(boxes, scores, classes, strict=False):
                    cls_name = CLASS_NAMES.get(cls_id, "unknown")
                    role = CLASS_ROLES.get(cls_name, "target_value")

                    # Map box to grid cells
                    norm_box = (box[0] / w, box[1] / h, box[2] / w, box[3] / h)
                    cell_weights = bbox_to_cells(norm_box, grid, method="area_overlap")

                    for cid, weight in cell_weights.items():
                        eff_score = float(score * weight)
                        if role == "threat":
                            human_detections.append((cid, eff_score))
                            legacy_detections.append((cid, eff_score))
                        else:
                            animal_detections.append((cid, eff_score))

            # Step Bayesian filter
            obs_mask = np.ones(grid.num_cells, dtype=bool)
            b_state, v_state = bayes_filter.step(
                observed_mask=obs_mask,
                human_detections=human_detections,
                animal_detections=animal_detections,
            )

            # Step Legacy filter
            l_state = legacy_filter.step(legacy_detections, mode="legacy_add")

            frames_data.append(
                {
                    "frame_idx": t,
                    "frame_file": img_p.name,
                    "num_threats": len(human_detections),
                    "num_animals": len(animal_detections),
                    "bayes_max_belief": float(np.max(b_state)),
                    "bayes_mean_belief": float(np.mean(b_state)),
                    "legacy_max_belief": float(np.max(l_state)),
                    "legacy_mean_belief": float(np.mean(l_state)),
                    "max_animal_value": float(np.max(v_state)),
                }
            )

        all_results[seq_key] = {
            "num_frames": len(frames_data),
            "frames": frames_data,
        }
        final_states[seq_key] = {
            "bayes": bayes_filter.belief.reshape((grid_size, grid_size)),
            "legacy": legacy_filter.state.reshape((grid_size, grid_size)),
            "animal": bayes_filter.animal_value.reshape((grid_size, grid_size)),
        }

    # Save trajectories JSON
    trajectories_file = output_dir / "replay_trajectories.json"
    with open(trajectories_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved replay trajectories to %s", trajectories_file)

    # Generate Publication Figures
    _plot_trajectories(all_results, output_dir)
    _plot_heatmaps(final_states, output_dir)

    return all_results


def _plot_trajectories(all_results: dict[str, Any], output_dir: Path) -> None:
    """Generate time series plots of belief trajectories."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

    colors = {
        "bayes_max": "#1f77b4",
        "legacy_max": "#d62728",
        "animal_max": "#2ca02c",
    }

    for idx, (seq_key, s_data) in enumerate(all_results.items()):
        ax = axes[idx]
        frames = s_data["frames"]
        x = [f["frame_idx"] for f in frames]
        b_max = [f["bayes_max_belief"] for f in frames]
        l_max = [f["legacy_max_belief"] for f in frames]
        v_max = [f["max_animal_value"] for f in frames]

        ax.plot(x, b_max, label="Bayesian Filter (Ours)", color=colors["bayes_max"], linewidth=2.0)
        ax.plot(
            x,
            l_max,
            label="Legacy Exponential Decay",
            color=colors["legacy_max"],
            linestyle="--",
            linewidth=1.8,
        )
        ax.plot(
            x,
            v_max,
            label="Animal Valuation EMA",
            color=colors["animal_max"],
            linestyle=":",
            linewidth=1.8,
        )

        clean_title = seq_key.split("_")[-1] if "_" in seq_key else seq_key
        ax.set_title(f"Sequence: {clean_title} ({len(x)} frames)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Video Frame Index", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Peak Spatial Mass / Belief", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(-0.02, 1.05)

    axes[0].legend(loc="upper right", framealpha=0.9, fontsize=9)
    fig.suptitle(
        "Empirical Qualitative Replay: Bayesian Belief vs Legacy Decay on Real BIRDSAI Sequences",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    fig_png = output_dir / "fig_belief_trajectories.png"
    fig_pdf = output_dir / "fig_belief_trajectories.pdf"
    plt.savefig(fig_png, dpi=300, bbox_inches="tight")
    plt.savefig(fig_pdf, bbox_inches="tight")
    plt.close()
    logger.info("Saved trajectory plots to %s and %s", fig_png, fig_pdf)


def _plot_heatmaps(final_states: dict[str, dict[str, np.ndarray]], output_dir: Path) -> None:
    """Generate 2D final spatial heatmaps comparing Bayesian vs Legacy vs Animal."""
    num_seqs = len(final_states)
    fig, axes = plt.subplots(num_seqs, 3, figsize=(12, 3.8 * num_seqs))

    if num_seqs == 1:
        axes = np.array([axes])

    for r, (seq_key, state_dict) in enumerate(final_states.items()):
        clean_title = seq_key.split("_")[-1] if "_" in seq_key else seq_key

        # Col 0: Bayesian Filter
        im0 = axes[r, 0].imshow(state_dict["bayes"], cmap="Reds", vmin=0.0, vmax=1.0)
        axes[r, 0].set_title(f"Seq {clean_title}: Bayes Threat Belief", fontsize=10)
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
        plt.colorbar(im0, ax=axes[r, 0], fraction=0.046, pad=0.04)

        # Col 1: Legacy Decay
        im1 = axes[r, 1].imshow(state_dict["legacy"], cmap="Oranges", vmin=0.0, vmax=1.0)
        axes[r, 1].set_title(f"Seq {clean_title}: Legacy Exp Decay", fontsize=10)
        axes[r, 1].set_xticks([])
        axes[r, 1].set_yticks([])
        plt.colorbar(im1, ax=axes[r, 1], fraction=0.046, pad=0.04)

        # Col 2: Animal Valuation EMA
        im2 = axes[r, 2].imshow(state_dict["animal"], cmap="Greens", vmin=0.0, vmax=1.0)
        axes[r, 2].set_title(f"Seq {clean_title}: Wildlife Valuation EMA", fontsize=10)
        axes[r, 2].set_xticks([])
        axes[r, 2].set_yticks([])
        plt.colorbar(im2, ax=axes[r, 2], fraction=0.046, pad=0.04)

    fig.suptitle(
        "Final Spatial Belief States on Real BIRDSAI Test Sequences (10x10 Grid)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    hm_png = output_dir / "fig_belief_heatmaps.png"
    hm_pdf = output_dir / "fig_belief_heatmaps.pdf"
    plt.savefig(hm_png, dpi=300, bbox_inches="tight")
    plt.savefig(hm_pdf, bbox_inches="tight")
    plt.close()
    logger.info("Saved heatmap plots to %s and %s", hm_png, hm_pdf)


if __name__ == "__main__":
    run_sequence_replay()
