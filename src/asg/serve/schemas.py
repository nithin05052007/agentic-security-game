"""Pydantic data schemas for FastAPI serving and REST endpoints.

Reference: SPEC §10, TASKS Phase 7.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: Literal["healthy", "degraded"] = Field(
        "degraded",
        description="Service health state; degraded when detector weights are unavailable",
    )
    version: str = Field("0.7.0", description="API package semantic version")
    model_loaded: bool = Field(False, description="Whether YOLO detector model is loaded")
    device: str = Field("unknown", description="Compute device used for inference, when known")


class DetectionItem(BaseModel):
    """Single detected object instance."""

    box: list[float] = Field(..., description="[xmin, ymin, xmax, ymax] coordinates in pixels")
    class_id: int = Field(..., description="Integer class ID")
    class_name: str = Field(..., description="Class name (human, elephant, lion, etc.)")
    raw_confidence: float = Field(..., description="Raw detector output confidence in [0, 1]")
    calibrated_probability: float = Field(
        ...,
        description=(
            "Platt-transformed detector score in [0, 1]; calibration quality on the current "
            "split has not been established"
        ),
    )


class FrameDetectionRequest(BaseModel):
    """Request payload containing image data for thermal detection."""

    image_base64: str = Field(..., description="Base64-encoded image bytes (JPEG/PNG)")
    conf_threshold: float = Field(0.15, ge=0.01, le=0.99, description="Confidence threshold")


class FrameDetectionResponse(BaseModel):
    """Response containing detected objects and execution latency."""

    detections: list[DetectionItem]
    total_detections: int
    num_threats: int
    num_animals: int
    inference_time_ms: float


class BeliefStateResponse(BaseModel):
    """Current 2D spatial belief filter state."""

    grid_height: int
    grid_width: int
    num_cells: int
    threat_belief: list[float] = Field(
        ..., description="Flattened spatial threat probabilities in [0, 1]"
    )
    animal_valuation: list[float] = Field(
        ..., description="Flattened smoothed wildlife concentrations in [0, 1]"
    )
    max_threat_cell: int
    max_animal_cell: int


class PatrolPlanRequest(BaseModel):
    """Request payload to compute optimal patrol coverage."""

    budget: float = Field(2.0, ge=0.5, le=100.0, description="Available patrol resource units m")
    solver: Literal["origami", "suqr", "uniform"] = Field(
        "origami", description="Game solver algorithm"
    )
    seed: int = Field(42, ge=0, description="Seed for SUQR restarts and discrete patrol sampling")


class PatrolPlanResponse(BaseModel):
    """Optimized patrol allocation and sampled pure action."""

    coverage: list[float] = Field(
        ..., description="Continuous marginal coverage probabilities x in [0, 1]^N"
    )
    sampled_patrol_cells: list[int] = Field(
        ..., description="Realised discrete patrol targets A in {0, 1}^N"
    )
    budget: float
    defender_expected_utility: float
    solver_time_ms: float
