"""Interactive Streamlit Surveillance & Patrol Dashboard for ASG.

Tab 1 shows qualitative thermal frames or raw optical webcam detections.
Tab 2 contains an independent browser illustration and a single Python episode.

Reference: SPEC §8, §10, TASKS Phase 7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from torchvision.ops import batched_nms  # type: ignore[import-untyped]
from ultralytics import YOLO  # type: ignore[attr-defined]

from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter
from asg.belief.grid_mapping import GridSpec, bbox_to_cells
from asg.data.splits import load_split_image_paths
from asg.game.origami import solve_origami
from asg.game.payoffs import build_payoffs_from_perception
from asg.game.sampling import sample_comb_patrol
from asg.perception.calibration import PlattCalibrator, load_platt_calibrator
from asg.sim.baselines import B4OursPlanner
from asg.sim.baselines.base import SimObservation
from asg.sim.env import GreenSecurityEnv
from asg.utils.config import get_model_weights_path, get_repo_root


def get_class_and_role(cls_id: int, model: Any) -> tuple[str, str]:
    """Map class ID from detector model to ASG domain role (threat, target_value, or neutral)."""
    try:
        raw_name = model.names[cls_id]
    except (KeyError, IndexError):
        raw_name = f"class_{cls_id}"
    name_clean = str(raw_name).strip().lower()

    if name_clean in ["human", "person"]:
        return "human", "threat"

    wildlife_classes = [
        "elephant",
        "giraffe",
        "lion",
        "dog",
        "cat",
        "horse",
        "sheep",
        "cow",
        "bear",
        "zebra",
        "bird",
    ]
    if name_clean in wildlife_classes:
        return name_clean, "target_value"

    return name_clean, "neutral"


def process_frame(
    img_bgr: np.ndarray,
    model: Any,
    calibrator: PlattCalibrator | None,
    grid: GridSpec,
    bayes_filter: BayesianBeliefFilter,
    conf_thresh: float,
    budget: float,
    is_webcam: bool = False,
    use_tiling: bool = False,
    *,
    rng: np.random.Generator,
) -> tuple[
    np.ndarray,
    list[tuple[int, float]],
    list[tuple[int, float]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Run perception, belief filtering, and game-theoretic patrol planning on a single frame."""
    h, w = img_bgr.shape[:2]
    proposal_thresh = min(0.12, conf_thresh)
    res_raw: Any = model(img_bgr, conf=proposal_thresh, verbose=False)
    res: Any = res_raw[0]

    human_dets: list[tuple[int, float]] = []
    animal_dets: list[tuple[int, float]] = []
    img_annotated = img_bgr.copy()

    # Sliced Aided Hyper Inference (SAHI) for thermal drone imagery
    if use_tiling and not is_webcam:
        tw, th = round(w * 0.65), round(h * 0.65)
        origins = [(0, 0), (w - tw, 0), (0, h - th), (w - tw, h - th)]
        crops = [img_bgr[y : y + th, x : x + tw] for x, y in origins]
        batch = model(crops, conf=proposal_thresh, verbose=False)
        combined = []
        if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
            combined.append(res.boxes.data.detach().cpu().numpy())
        for pred, (ox, oy) in zip(batch, origins, strict=False):
            if hasattr(pred, "boxes") and pred.boxes is not None and len(pred.boxes) > 0:
                cdata = pred.boxes.data.detach().cpu().numpy().copy()
                cdata[:, [0, 2]] += ox
                cdata[:, [1, 3]] += oy
                combined.append(cdata)
        if combined:
            all_data = np.concatenate(combined)
            tensor = torch.from_numpy(all_data)
            keep = batched_nms(tensor[:, :4], tensor[:, 4], tensor[:, 5].long(), 0.5)
            filtered = all_data[keep.numpy()]
            boxes: np.ndarray = filtered[:, :4]
            scores: np.ndarray = filtered[:, 4]
            classes: np.ndarray = filtered[:, 5].astype(int)
        else:
            boxes = np.empty((0, 4))
            scores = np.empty((0,))
            classes = np.empty((0,), dtype=int)
    elif hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
    else:
        boxes = np.empty((0, 4))
        scores = np.empty((0,))
        classes = np.empty((0,), dtype=int)

    if len(boxes) > 0:
        for box, score, cls_id in zip(boxes, scores, classes, strict=False):
            cls_name, role = get_class_and_role(cls_id, model)

            if role == "neutral":
                continue

            # Class-specific threshold: sensitive recall for stealthy poachers (0.14)
            min_score = min(0.14, conf_thresh) if role == "threat" else conf_thresh
            if score < min_score:
                continue

            if calibrator is not None and not is_webcam:
                cal_score = float(calibrator.predict(score)[0])
            else:
                cal_score = float(score)

            x1, y1, x2, y2 = (int(v) for v in box)
            if role == "threat":
                color = (0, 0, 255)
                label = f"HUMAN: {cls_name} {cal_score:.2f}"
            else:
                color = (0, 255, 0)
                label = f"WILDLIFE: {cls_name} {cal_score:.2f}"

            cv2.rectangle(img_annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img_annotated,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            norm_box = (box[0] / w, box[1] / h, box[2] / w, box[3] / h)
            weights = bbox_to_cells(norm_box, grid)
            for cid, wt in weights.items():
                eff = cal_score * wt
                if role == "threat":
                    human_dets.append((cid, eff))
                else:
                    animal_dets.append((cid, eff))

    obs_mask = np.ones(grid.num_cells, dtype=bool)
    b_threat, v_animal = bayes_filter.step(obs_mask, human_dets, animal_dets)

    payoffs = build_payoffs_from_perception(v_animal, b_threat, c_pen=2.0, g_gain=1.0)
    sol = solve_origami(payoffs, m=budget)
    realised_patrol = sample_comb_patrol(sol.coverage, rng=rng)

    return (
        img_annotated,
        human_dets,
        animal_dets,
        b_threat,
        sol.coverage,
        realised_patrol,
        float(sol.defender_value),
    )


def render_display(
    img_annotated: np.ndarray,
    human_dets: list[tuple[int, float]],
    animal_dets: list[tuple[int, float]],
    b_threat: np.ndarray,
    coverage: np.ndarray,
    realised_patrol: np.ndarray,
    defender_value: float,
    caption: str,
    col1: Any,
    col2: Any,
    grid: GridSpec,
) -> None:
    """Render annotated camera frame and side-by-side heatmaps."""
    with col1:
        st.subheader("📷 Camera Feed & Live AI Detections")
        img_rgb = cv2.cvtColor(img_annotated, cv2.COLOR_BGR2RGB)
        st.image(
            img_rgb, caption=caption, width="stretch", alt="Detector annotations on camera frame"
        )

        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Human cell contributions", len(human_dets))
        kpi2.metric("Wildlife cell contributions", len(animal_dets))
        kpi3.metric("Defender Utility", f"{defender_value:.3f}")

    with col2:
        st.subheader("🗺️ Spatial Belief & Patrol Allocation")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.5), dpi=150)

        shape = (grid.height, grid.width)
        im1 = ax1.imshow(b_threat.reshape(shape), cmap="Reds", vmin=0.0, vmax=1.0)
        ax1.set_title("Threat Belief State", fontsize=10)
        ax1.set_xticks([])
        ax1.set_yticks([])
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

        im2 = ax2.imshow(coverage.reshape(shape), cmap="Blues", vmin=0.0, vmax=1.0)
        ax2.set_title("Patrol Coverage (x)", fontsize=10)
        ax2.set_xticks([])
        ax2.set_yticks([])
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

        patrol_indices = np.where(realised_patrol > 0.5)[0]
        for pid in patrol_indices:
            ax2.plot(
                pid % grid.width, pid // grid.width, "yo", markersize=8, markeredgecolor="black"
            )

        plt.tight_layout()
        st.pyplot(fig, alt="Threat belief and marginal patrol coverage on the image grid")
        plt.close(fig)


def render_forest_simulation_tab(budget: float) -> None:
    """Tab 2: Interactive 2D Forest Reserve Simulation demonstrating Game Theory in action."""
    st.subheader("🌲 Interactive Forest Reserve Command: Game Theory in Action")
    st.markdown(
        "Directly interact with the national park reserve below. You can **drag and drop** wildlife (`🐘`), "
        "infiltrating poachers (`🦹`), stationary thermal camera traps (`📷`), and patrol UAVs (`🚁`). "
        "Paint trees (`🌲`) and click **'▶ Run Simulation'** to explore the animation. "
        "This independent browser illustration uses unseeded randomness and a simplified "
        "coverage rule. It does not run the Python solver or provide benchmark evidence."
    )

    sim_html_path = get_repo_root() / "src" / "asg" / "serve" / "static" / "forest_simulator.html"
    if sim_html_path.exists():
        st.iframe(sim_html_path, height=750, alt="Interactive reserve illustration")
    else:
        st.warning("Simulator HTML asset not found at src/asg/serve/static/forest_simulator.html.")

    with st.expander(
        "🔬 Run one synthetic Python episode",
        expanded=False,
    ):
        st.markdown(
            "Run GreenSecurityEnv with the existing Variant A demo planner. "
            "This is a single exploratory episode, not a logged multi-seed experiment. "
            "Patrol coverage is abstract; displayed UAV positions do not enforce flight constraints."
        )
        c1, c2, c3 = st.columns(3)
        grid_dim = c1.selectbox("Reserve Grid Dimension", [5, 8, 10], index=1)
        sim_seed = c2.number_input(
            "Simulation Seed (Reproducible)", min_value=1, max_value=9999, value=42
        )
        poacher_rate = c3.selectbox(
            "Poacher Arrival Intensity", ["Normal (0.20)", "High (0.60)", "Extreme (1.20)"], index=0
        )

        rate_val = 0.20 if "Normal" in poacher_rate else (0.60 if "High" in poacher_rate else 1.20)

        if st.button("Run Python episode", type="secondary"):
            env = GreenSecurityEnv(
                grid_height=grid_dim,
                grid_width=grid_dim,
                budget=budget,
                arrival_rate=rate_val,
                max_steps=15,
                seed=sim_seed,
            )
            planner = B4OursPlanner(variant_a=True, rng=np.random.default_rng(sim_seed))

            obs_dict, info = env.reset(seed=sim_seed)
            planner.reset()

            last_coverage = np.zeros(grid_dim * grid_dim)
            last_patrol = np.zeros(grid_dim * grid_dim)

            for step_idx in range(env.max_steps):
                sim_obs = SimObservation(
                    step=step_idx,
                    uav_positions=obs_dict["uav_positions"],
                    observed_mask=env.latest_observed_mask,
                    human_detections=env.latest_human_detections,
                    animal_detections=env.latest_animal_detections,
                    animal_values=env.latest_animal_values,
                    grid=env.grid,
                    budget=env.budget,
                    true_poacher_cells=[],
                    animal_prior=env.static_animal_prior,
                )
                coverage, action = planner.plan(sim_obs)
                last_coverage = coverage
                last_patrol = action
                obs_dict, _, done, _, info = env.step_with_patrol(coverage, action)
                if done:
                    break

            metrics = info["metrics"]

            sim_col1, sim_col2 = st.columns([1.1, 1.0])

            with sim_col1:
                st.markdown("#### 🗺️ Final Reserve State Grid")
                fig_map, ax = plt.subplots(figsize=(6, 6), dpi=150)

                animal_grid = env.latest_animal_values.reshape((grid_dim, grid_dim))
                im = ax.imshow(animal_grid, cmap="YlGn", vmin=0.0, vmax=1.0)
                plt.colorbar(
                    im, ax=ax, fraction=0.046, pad=0.04, label="Wildlife Concentration Value"
                )

                for r in range(grid_dim):
                    for c in range(grid_dim):
                        val = animal_grid[r, c]
                        if val > 0.45:
                            ax.plot(c, r, "go", markersize=12 * val, alpha=0.6)
                            ax.text(c, r, "W", fontsize=9, ha="center", va="center")

                for p in env.attackers.active_poachers:
                    ax.plot(
                        p.col,
                        p.row,
                        "rs",
                        markersize=14,
                        markeredgecolor="black",
                        markeredgewidth=1.5,
                    )
                    ax.text(p.col, p.row, "P", fontsize=9, ha="center", va="center")

                patrol_pts = np.where(last_patrol > 0.5)[0]
                for pid in patrol_pts:
                    pr = pid // grid_dim
                    pc = pid % grid_dim
                    ax.plot(
                        pc, pr, "y*", markersize=18, markeredgecolor="black", markeredgewidth=1.5
                    )
                    ax.text(pc, pr, "C", fontsize=9, ha="center", va="center")

                ax.set_title(
                    f"Reserve State at Step {env.current_step} ({grid_dim}x{grid_dim})", fontsize=11
                )
                ax.set_xticks(range(grid_dim))
                ax.set_yticks(range(grid_dim))
                ax.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig_map, alt="Final wildlife values, intruders, and sampled patrol cells")
                st.caption("W: wildlife value; P: intruder; C: sampled patrol cell.")
                plt.close(fig_map)

            with sim_col2:
                st.markdown("#### 📊 Equilibrium Marginal Coverage")
                fig_cov, ax_c = plt.subplots(figsize=(5.5, 3.5), dpi=150)
                im_c = ax_c.imshow(
                    last_coverage.reshape((grid_dim, grid_dim)), cmap="Blues", vmin=0.0, vmax=1.0
                )
                ax_c.set_title("Equilibrium Patrol Coverage c*(t)", fontsize=10)
                plt.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04, label="Coverage Marginal")
                ax_c.set_xticks([])
                ax_c.set_yticks([])
                plt.tight_layout()
                st.pyplot(fig_cov, alt="Final marginal patrol coverage in the synthetic reserve")
                plt.close(fig_cov)

                st.markdown("##### 🏆 Protection Metrics")
                res_val = float(metrics["fraction_value_protected"])
                waste_val = float(metrics["patrol_waste_ratio"])

                m1, m2 = st.columns(2)
                observed_value = float(metrics["value_protected"]) + float(
                    metrics["value_destroyed"]
                )
                m1.metric(
                    "Wildlife Value Protected",
                    f"{res_val * 100:.1f}%" if observed_value > 0 else "N/A (no attack value)",
                )
                m2.metric("Patrol Waste Ratio", f"{waste_val:.2f}")

                st.caption(
                    "No baseline comparison or statistical conclusion follows from this episode."
                )


def _load_detector(weights: Path) -> Any:
    """Reuse a detector within this browser session; never fetch missing weights."""
    if not weights.is_file():
        raise FileNotFoundError(f"Detector weights not found: {weights}")
    cache_key = (str(weights.resolve()), weights.stat().st_mtime_ns)
    cached = st.session_state.get("detector_cache")
    if cached is None or cached[0] != cache_key:
        model = YOLO(str(weights))
        st.session_state["detector_cache"] = (cache_key, model)
    return st.session_state["detector_cache"][1]


def render_perception_tab(budget: float, conf_thresh: float, seed: int) -> None:
    """Render qualitative perception independently of simulator availability (SPEC §8).

    Single-frame views start from the declared filter priors. They do not replay
    a temporal history when the user jumps between frames.
    """
    root = get_repo_root()
    st.sidebar.header("Camera source")
    input_source = st.sidebar.radio(
        "Select camera input",
        [
            "Pre-recorded thermal frame (BIRDSAI)",
            "Live laptop webcam (continuous stream)",
            "Live laptop webcam (snap photo)",
        ],
    )
    is_webcam = input_source != "Pre-recorded thermal frame (BIRDSAI)"
    # An optical webcam uses its own local optical detector, never thermal weights.
    if is_webcam:
        s_weights = root / "data" / "weights" / "initial" / "yolo26s.pt"
        weights = s_weights if s_weights.is_file() else (root / "yolo26n.pt")
    else:
        weights = get_model_weights_path()
    if not weights.is_file():
        st.warning(
            "Detector weights are unavailable for this source. "
            "The forest simulation tab remains available."
        )
        return

    grid = GridSpec(height=10, width=10)
    bayes_filter = BayesianBeliefFilter(grid=grid, config=BayesFilterConfig())
    rng = np.random.default_rng(seed)
    col1, col2 = st.columns([1.2, 1.0])

    if not is_webcam:
        try:
            frames = load_split_image_paths(root, "test")
            calibrator = load_platt_calibrator(
                root / "data" / "calibration" / "detector_noise_tables.json"
            )
        except (OSError, ValueError) as exc:
            st.warning(f"Thermal replay unavailable: {exc}")
            return
        if not frames:
            st.warning("The test split is empty. The forest simulation tab remains available.")
            return
        sequences = sorted({path.stem.split("_")[0] for path in frames})
        selected = st.sidebar.selectbox("Surveillance sequence", sequences)
        sequence_frames = sorted(path for path in frames if path.stem.split("_")[0] == selected)
        frame_idx = (
            st.sidebar.slider("Frame index", 0, len(sequence_frames) - 1, 0)
            if len(sequence_frames) > 1
            else 0
        )
        current_path = sequence_frames[frame_idx]
        image = cv2.imread(str(current_path))
        if image is None:
            st.error(f"Failed to read image at {current_path}")
            return
        st.caption(
            "Qualitative image-plane demonstration. Each selected frame starts from filter priors; "
            "the image grid has no reserve coordinates. Stored calibration requires reevaluation "
            "on the corrected sequence split. Human detections do not establish poaching activity."
        )
        model = _load_detector(weights)
        use_tiling = st.sidebar.checkbox(
            "🔭 Sliced Aerial Inference (SAHI Small-Target Booster)", value=True
        )
        processed = process_frame(
            image,
            model,
            calibrator,
            grid,
            bayes_filter,
            conf_thresh,
            budget,
            is_webcam=False,
            use_tiling=use_tiling,
            rng=rng,
        )
        render_display(*processed, f"Frame: {current_path.name}", col1, col2, grid)
        return

    st.caption(
        "Optical webcam demonstration with raw scores. Thermal calibration is not applied. "
        "Human detections do not establish poaching activity."
    )
    if input_source == "Live laptop webcam (snap photo)":
        photo = st.camera_input("Take a webcam snapshot")
        if photo is None:
            return
        image = cv2.imdecode(np.frombuffer(photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            st.error("Could not decode the webcam snapshot.")
            return
        model = _load_detector(weights)
        processed = process_frame(
            image, model, None, grid, bayes_filter, conf_thresh, budget, is_webcam=True, rng=rng
        )
        render_display(*processed, "Webcam snapshot", col1, col2, grid)
        return

    # Stream capture runs on the server host; it is opt-in so tab rendering never
    # opens a camera. A rerun after toggling off unwinds this block and releases it.
    st.caption("Continuous capture uses a camera attached to the server host.")
    if not st.sidebar.toggle("Start live camera stream", value=False):
        return
    model = _load_detector(weights)
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            st.error("Could not open the server webcam.")
            return
        frame_slot, plot_slot = col1.empty(), col2.empty()
        while cap.isOpened():
            ok, image = cap.read()
            if not ok or image is None:
                break
            processed = process_frame(
                image,
                model,
                None,
                grid,
                bayes_filter,
                conf_thresh,
                budget,
                is_webcam=True,
                rng=rng,
            )
            render_display(
                *processed,
                "Server webcam stream",
                frame_slot.container(),
                plot_slot.container(),
                grid,
            )
    finally:
        cap.release()


def main() -> None:
    st.set_page_config(page_title="ASG perception and patrol demos", layout="wide")
    st.title("Agentic Security Game (ASG)")
    st.sidebar.header("Patrol parameters")
    budget = st.sidebar.slider("Patrol budget (resource units)", 1.0, 5.0, 2.0, 0.5)
    conf_thresh = st.sidebar.slider("Detector confidence threshold", 0.05, 0.50, 0.25, 0.05)
    seed = int(st.sidebar.number_input("Patrol sampling seed", min_value=0, value=42))
    st.sidebar.caption("Python perception planner: ORIGAMI")
    tab1, tab2 = st.tabs(["Thermal perception and webcam", "Forest reserve simulation"])
    with tab1:
        render_perception_tab(budget, conf_thresh, seed)
    with tab2:
        render_forest_simulation_tab(budget)


if __name__ == "__main__":
    main()
