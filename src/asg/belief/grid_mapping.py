"""Spatial grid discretization and coordinate mapping utilities.

Maps continuous simulator coordinates, physical reserve bounds, or normalized
image-plane coordinates into discrete 2D grid cells and cell indices. Provides
bounding box overlap calculation and UAV sensor footprint masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    """Specification of a 2D spatial grid.

    Attributes:
        height: Number of rows in the grid (H).
        width: Number of columns in the grid (W).
        x_min: Minimum x-coordinate (e.g. 0.0).
        x_max: Maximum x-coordinate (e.g. 1.0 or reserve width in km).
        y_min: Minimum y-coordinate (e.g. 0.0).
        y_max: Maximum y-coordinate (e.g. 1.0 or reserve height in km).
    """

    height: int
    width: int
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0:
            raise ValueError(f"Grid dimensions must be positive, got ({self.height}, {self.width})")
        if self.x_max <= self.x_min:
            raise ValueError(f"x_max ({self.x_max}) must be greater than x_min ({self.x_min})")
        if self.y_max <= self.y_min:
            raise ValueError(f"y_max ({self.y_max}) must be greater than y_min ({self.y_min})")

    @property
    def num_cells(self) -> int:
        """Total number of targets/cells N = H * W."""
        return self.height * self.width

    @property
    def cell_width(self) -> float:
        """Horizontal spatial resolution."""
        return (self.x_max - self.x_min) / float(self.width)

    @property
    def cell_height(self) -> float:
        """Vertical spatial resolution."""
        return (self.y_max - self.y_min) / float(self.height)


def coords_to_cell(x: float, y: float, grid: GridSpec) -> tuple[int, int, int]:
    """Map a continuous point (x, y) to row, col, and flat cell index.

    Coordinates outside the grid bounds are clamped to the nearest edge cell.

    Args:
        x: X-coordinate.
        y: Y-coordinate.
        grid: Grid specification.

    Returns:
        Tuple of (row, col, cell_id) where cell_id = row * width + col.
    """
    col = int((x - grid.x_min) / grid.cell_width)
    row = int((y - grid.y_min) / grid.cell_height)

    # Clamp to grid bounds
    col = max(0, min(col, grid.width - 1))
    row = max(0, min(row, grid.height - 1))
    cell_id = row * grid.width + col
    return row, col, cell_id


def cell_to_coords(row: int, col: int, grid: GridSpec) -> tuple[float, float]:
    """Get the continuous center coordinates of a grid cell.

    Args:
        row: Row index (0 to height - 1).
        col: Column index (0 to width - 1).
        grid: Grid specification.

    Returns:
        Tuple of (center_x, center_y).
    """
    if not (0 <= row < grid.height and 0 <= col < grid.width):
        raise IndexError(
            f"Cell ({row}, {col}) out of bounds for grid of shape ({grid.height}, {grid.width})"
        )

    cx = grid.x_min + (col + 0.5) * grid.cell_width
    cy = grid.y_min + (row + 0.5) * grid.cell_height
    return cx, cy


def cell_id_to_coords(cell_id: int, grid: GridSpec) -> tuple[float, float]:
    """Get continuous center coordinates from a flat cell ID."""
    row = cell_id // grid.width
    col = cell_id % grid.width
    return cell_to_coords(row, col, grid)


def bbox_to_cells(
    bbox: tuple[float, float, float, float],
    grid: GridSpec,
    method: Literal["center", "area_overlap"] = "area_overlap",
) -> dict[int, float]:
    """Map a bounding box to affected cells with fractional mass weights.

    Args:
        bbox: Bounding box tuple (xmin, ymin, xmax, ymax).
        grid: Grid specification.
        method: Mapping method ('center' or 'area_overlap').

    Returns:
        Dict mapping cell_id -> fractional weight in [0, 1]. Sum of weights is 1.0.
    """
    xmin, ymin, xmax, ymax = bbox
    if xmax <= xmin or ymax <= ymin:
        # Degenerate box: map point
        _, _, cid = coords_to_cell(xmin, ymin, grid)
        return {cid: 1.0}

    if method == "center":
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        _, _, cid = coords_to_cell(cx, cy, grid)
        return {cid: 1.0}

    # Area overlap method
    r_start = max(0, int((ymin - grid.y_min) / grid.cell_height))
    r_end = min(grid.height - 1, int((ymax - grid.y_min) / grid.cell_height))
    c_start = max(0, int((xmin - grid.x_min) / grid.cell_width))
    c_end = min(grid.width - 1, int((xmax - grid.x_min) / grid.cell_width))

    cell_weights: dict[int, float] = {}
    total_area = 0.0

    for r in range(r_start, r_end + 1):
        cell_ymin = grid.y_min + r * grid.cell_height
        cell_ymax = cell_ymin + grid.cell_height
        overlap_y = max(0.0, min(ymax, cell_ymax) - max(ymin, cell_ymin))

        if overlap_y <= 0:
            continue

        for c in range(c_start, c_end + 1):
            cell_xmin = grid.x_min + c * grid.cell_width
            cell_xmax = cell_xmin + grid.cell_width
            overlap_x = max(0.0, min(xmax, cell_xmax) - max(xmin, cell_xmin))

            if overlap_x > 0:
                area = overlap_x * overlap_y
                cid = r * grid.width + c
                cell_weights[cid] = area
                total_area += area

    if total_area > 0.0:
        for cid in cell_weights:
            cell_weights[cid] /= total_area
    else:
        # Fallback to center
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        _, _, cid = coords_to_cell(cx, cy, grid)
        cell_weights = {cid: 1.0}

    return cell_weights


def get_fov_mask(
    uav_pos: tuple[float, float],
    fov_radius: float,
    grid: GridSpec,
    metric: Literal["euclidean", "chebyshev"] = "euclidean",
) -> np.ndarray:
    """Compute boolean observation mask of cells within UAV camera footprint.

    A cell is considered observed if its center is within fov_radius of uav_pos.

    Args:
        uav_pos: Position (x, y) of the UAV.
        fov_radius: Radius of the sensor field of view.
        grid: Grid specification.
        metric: Distance metric ('euclidean' for circular FoV, 'chebyshev' for square).

    Returns:
        1D boolean numpy array of shape (grid.num_cells,) indicating observed cells.
    """
    ux, uy = uav_pos
    cols = np.arange(grid.width)
    rows = np.arange(grid.height)
    cx = grid.x_min + (cols + 0.5) * grid.cell_width
    cy = grid.y_min + (rows + 0.5) * grid.cell_height

    # 2D coordinate meshgrid
    grid_x, grid_y = np.meshgrid(cx, cy)  # shape (H, W)

    dx = np.abs(grid_x - ux)
    dy = np.abs(grid_y - uy)

    if metric == "euclidean":
        dist_sq = dx**2 + dy**2
        mask_2d = dist_sq <= (fov_radius**2)
    elif metric == "chebyshev":
        mask_2d = np.maximum(dx, dy) <= fov_radius
    else:
        raise ValueError(f"Unknown metric '{metric}'")

    mask_flat: np.ndarray = np.asarray(mask_2d.flatten(), dtype=bool)
    return mask_flat
