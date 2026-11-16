"""FastAPI inference microservice for agentic anti-poaching surveillance.

Provides REST endpoints:
- GET  /health: Service status and model availability
- POST /frame: Thermal image object detection and probability calibration
- GET  /belief: Current spatial threat belief and wildlife valuation maps
- POST /plan: Stackelberg game solving and discrete patrol waypoint allocation
- POST /reset: Reinitialization of spatial belief filters

Reference: SPEC §10, TASKS Phase 7.
"""

from __future__ import annotations

import base64
import io
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from ultralytics import YOLO  # type: ignore[attr-defined]

from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter
from asg.belief.grid_mapping import GridSpec, bbox_to_cells
from asg.data.birdsai import CLASS_NAMES, CLASS_ROLES
from asg.game.origami import solve_origami
from asg.game.payoffs import build_payoffs_from_perception
from asg.game.sampling import sample_comb_patrol
from asg.game.suqr import solve_suqr
from asg.perception.calibration import load_platt_calibrator
from asg.serve.schemas import (
    BeliefStateResponse,
    DetectionItem,
    FrameDetectionRequest,
    FrameDetectionResponse,
    HealthResponse,
    PatrolPlanRequest,
    PatrolPlanResponse,
)
from asg.utils.config import get_model_weights_path
from asg.utils.logging import get_logger

logger = get_logger(__name__)

# Global Service State
state: dict[str, Any] = {
    "model": None,
    "calibrator": None,
    "grid": GridSpec(height=10, width=10),
    "belief_filter": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager loading models and calibrators at startup."""
    weights_path = get_model_weights_path()
    state["model"] = None

    logger.info("Initializing ASG API Service...")
    if weights_path.is_file():
        logger.info("Loading YOLO detector from %s", weights_path)
        state["model"] = YOLO(str(weights_path))
    else:
        logger.warning(
            "Weights not found at %s. Detector unavailable; /frame will return HTTP 503.",
            weights_path,
        )

    # Every inference surface loads the same persisted Platt parameters.
    state["calibrator"] = load_platt_calibrator()

    # Initialize 2D Bayesian spatial belief filter
    state["belief_filter"] = BayesianBeliefFilter(
        grid=state["grid"],
        config=BayesFilterConfig(
            spatial_diffusion=0.10,
            prior_relaxation=0.05,
            pi=0.40,
            sensitivity=0.3932,
            false_alarm=0.0267,
            tempering=0.50,
            animal_ema=0.90,
        ),
        prior_belief=0.05,
        static_animal_prior=0.10,
    )
    logger.info("ASG Serving components initialized successfully.")
    try:
        yield
    finally:
        state["model"] = None
        state["calibrator"] = None
        state["belief_filter"] = None
        logger.info("Shutting down ASG API Service.")


app = FastAPI(
    title="Agentic Security Game (ASG) Surveillance Microservice",
    description="Real-time aerial thermal perception, Bayesian threat filtering, and Stackelberg patrol optimization.",
    version="0.7.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Check service health and model readiness."""
    model = state["model"]
    predictor = getattr(model, "predictor", None)
    device = getattr(predictor, "device", None)
    if device is None:
        device = getattr(model, "device", None)
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        version="0.7.0",
        model_loaded=model is not None,
        device=str(device) if device is not None else "unknown",
    )


@app.post("/reset")
def reset_belief() -> dict[str, str]:
    """Reset the Bayesian spatial belief filter to baseline prior."""
    if state["belief_filter"] is not None:
        state["belief_filter"].reset()
    return {"status": "reset_successful"}


@app.post("/frame", response_model=FrameDetectionResponse)
def process_frame(req: FrameDetectionRequest) -> FrameDetectionResponse:
    """Detect thermal targets in image, calibrate confidences, and update spatial belief filter."""
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="YOLO detector model not loaded.")

    t0 = time.perf_counter()

    # Decode base64 image
    try:
        img_bytes = base64.b64decode(req.image_base64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_np = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        h, w = img_np.shape[:2]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image base64 data: {e}") from e

    # Execute YOLO detection
    results = state["model"](img_np, conf=req.conf_threshold, verbose=False)[0]

    detections: list[DetectionItem] = []
    human_dets: list[tuple[int, float]] = []
    animal_dets: list[tuple[int, float]] = []
    num_threats = 0
    num_animals = 0

    grid = state["grid"]

    if len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy().astype(int)

        calibrator = state["calibrator"]

        for box, raw_score, cls_id in zip(boxes, scores, classes, strict=False):
            cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
            role = CLASS_ROLES.get(cls_name, "neutral")

            # Calibrate probability
            cal_prob = float(calibrator.predict(raw_score)[0]) if calibrator else float(raw_score)

            det_item = DetectionItem(
                box=[round(float(v), 2) for v in box],
                class_id=int(cls_id),
                class_name=cls_name,
                raw_confidence=round(float(raw_score), 4),
                calibrated_probability=round(cal_prob, 4),
            )
            detections.append(det_item)

            # Map to grid cells
            norm_box = (box[0] / w, box[1] / h, box[2] / w, box[3] / h)
            cell_weights = bbox_to_cells(norm_box, grid, method="area_overlap")

            for cid, weight in cell_weights.items():
                eff_score = cal_prob * weight
                if role == "threat":
                    human_dets.append((cid, eff_score))
                elif role == "target_value":
                    animal_dets.append((cid, eff_score))
            if role == "threat":
                num_threats += 1
            elif role == "target_value":
                num_animals += 1

    # Update Bayesian spatial belief filter
    b_filt: BayesianBeliefFilter = state["belief_filter"]
    if b_filt is not None:
        obs_mask = np.ones(grid.num_cells, dtype=bool)
        b_filt.step(
            observed_mask=obs_mask,
            human_detections=human_dets,
            animal_detections=animal_dets,
        )

    t1 = time.perf_counter()
    return FrameDetectionResponse(
        detections=detections,
        total_detections=len(detections),
        num_threats=num_threats,
        num_animals=num_animals,
        inference_time_ms=round((t1 - t0) * 1000.0, 2),
    )


@app.get("/belief", response_model=BeliefStateResponse)
def get_belief() -> BeliefStateResponse:
    """Retrieve the current 2D spatial belief filter state."""
    b_filt: BayesianBeliefFilter = state["belief_filter"]
    if b_filt is None:
        raise HTTPException(status_code=503, detail="Belief filter uninitialized.")

    threat_b = b_filt.belief.tolist()
    animal_v = b_filt.animal_value.tolist()

    return BeliefStateResponse(
        grid_height=state["grid"].height,
        grid_width=state["grid"].width,
        num_cells=state["grid"].num_cells,
        threat_belief=[round(float(v), 4) for v in threat_b],
        animal_valuation=[round(float(v), 4) for v in animal_v],
        max_threat_cell=int(np.argmax(b_filt.belief)),
        max_animal_cell=int(np.argmax(b_filt.animal_value)),
    )


@app.post("/plan", response_model=PatrolPlanResponse)
def compute_patrol_plan(req: PatrolPlanRequest) -> PatrolPlanResponse:
    """Solve security game given current spatial belief and return patrol action."""
    b_filt: BayesianBeliefFilter = state["belief_filter"]
    if b_filt is None:
        raise HTTPException(status_code=503, detail="Belief filter uninitialized.")

    t0 = time.perf_counter()
    n = state["grid"].num_cells

    payoffs = build_payoffs_from_perception(
        animal_values=b_filt.animal_value,
        threat_beliefs=b_filt.belief,
        c_pen=2.0,
        g_gain=1.0,
    )
    if req.solver == "uniform":
        coverage = np.full(n, min(1.0, req.budget / float(n)), dtype=np.float64)
        # SPEC §7.2: rational best response, breaking ties for the defender.
        attacker_values = coverage * payoffs.Pa + (1.0 - coverage) * payoffs.Ra
        defender_values = coverage * payoffs.Rd + (1.0 - coverage) * payoffs.Pd
        best_responses = np.isclose(attacker_values, np.max(attacker_values), atol=1e-9, rtol=0)
        u_d = float(np.max(defender_values[best_responses]))
    elif req.solver == "suqr":
        suqr_sol = solve_suqr(payoffs, threat_beliefs=b_filt.belief, m=req.budget, seed=req.seed)
        coverage = suqr_sol.coverage
        u_d = suqr_sol.defender_value
    else:
        sol = solve_origami(payoffs, m=req.budget)
        coverage = sol.coverage
        u_d = sol.defender_value

    # Sample discrete action
    action = sample_comb_patrol(coverage, rng=np.random.default_rng(req.seed))
    patrol_cells = list(np.where(action > 0.5)[0])

    t1 = time.perf_counter()
    return PatrolPlanResponse(
        coverage=[round(float(x), 4) for x in coverage],
        sampled_patrol_cells=[int(c) for c in patrol_cells],
        budget=req.budget,
        defender_expected_utility=round(float(u_d), 4),
        solver_time_ms=round((t1 - t0) * 1000.0, 2),
    )
