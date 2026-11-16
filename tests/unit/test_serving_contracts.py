"""Serving regressions that run without sockets, model weights, or a GPU."""

import base64
import io
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from fastapi import HTTPException
from PIL import Image

from asg.belief.bayes_filter import BayesianBeliefFilter
from asg.belief.grid_mapping import GridSpec
from asg.game.suqr import SUQRResult
from asg.perception.calibration import PlattCalibrator
from asg.serve import api
from asg.serve.schemas import FrameDetectionRequest, PatrolPlanRequest


@pytest.fixture
def serving_state(monkeypatch: pytest.MonkeyPatch) -> BayesianBeliefFilter:
    """Isolate endpoint handlers from global API state and real detectors."""
    grid = GridSpec(height=2, width=2)
    belief_filter = BayesianBeliefFilter(grid, static_animal_prior=np.array([0.2, 0.4, 0.6, 0.8]))
    for key, value in {"grid": grid, "belief_filter": belief_filter, "calibrator": None}.items():
        monkeypatch.setitem(api.state, key, value)
    return belief_filter


@pytest.mark.parametrize("animal_class, expected_animals", [(1, 1), (99, 0)])
def test_frame_counts_objects_once_across_multiple_cells(
    monkeypatch, serving_state, animal_class, expected_animals
) -> None:
    """One box spanning four cells still counts as one detected object."""
    boxes = SimpleNamespace(
        xyxy=torch.tensor([[0.0, 0.0, 20.0, 20.0], [0.0, 0.0, 20.0, 20.0]]),
        conf=torch.tensor([0.9, 0.8]),
        cls=torch.tensor([3, animal_class]),
    )

    class Boxes:
        xyxy, conf, cls = boxes.xyxy, boxes.conf, boxes.cls

        def __len__(self) -> int:
            return 2

    monkeypatch.setitem(
        api.state, "model", lambda *args, **kwargs: [SimpleNamespace(boxes=Boxes())]
    )
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, format="PNG")
    request = FrameDetectionRequest(image_base64=base64.b64encode(buffer.getvalue()).decode())
    response = api.process_frame(request)
    assert response.total_detections == 2
    assert response.num_threats == 1
    assert response.num_animals == expected_animals


def test_frame_rejects_missing_detector_before_inference(monkeypatch) -> None:
    monkeypatch.setitem(api.state, "model", None)
    with pytest.raises(HTTPException) as error:
        api.process_frame(FrameDetectionRequest(image_base64="unused"))
    assert error.value.status_code == 503


def test_health_reports_predictor_device_instead_of_original_wrapper(monkeypatch) -> None:
    """Ultralytics can retain CPU weights while a copied predictor runs on CUDA."""
    model = SimpleNamespace(device="cpu", predictor=SimpleNamespace(device="cuda:0"))
    monkeypatch.setitem(api.state, "model", model)
    assert api.get_health().device == "cuda:0"


def test_frame_rejects_invalid_image(monkeypatch) -> None:
    detector = Mock()
    monkeypatch.setitem(api.state, "model", detector)
    with pytest.raises(HTTPException) as error:
        api.process_frame(FrameDetectionRequest(image_base64="not an image"))
    assert error.value.status_code == 400
    detector.assert_not_called()


def test_suqr_request_uses_suqr_result(monkeypatch, serving_state) -> None:
    """A requested solver must not be silently substituted with ORIGAMI."""
    expected = SUQRResult(-0.123, np.full(4, 0.25), np.full(4, 0.25), [-0.123], 0.0)
    solver = Mock(return_value=expected)
    origami = Mock(side_effect=AssertionError("Unexpected ORIGAMI dispatch"))
    monkeypatch.setattr(api, "solve_suqr", solver)
    monkeypatch.setattr(api, "solve_origami", origami)
    response = api.compute_patrol_plan(PatrolPlanRequest(solver="suqr", budget=1, seed=77))
    solver.assert_called_once()
    assert solver.call_args.kwargs["seed"] == 77
    np.testing.assert_array_equal(solver.call_args.kwargs["threat_beliefs"], serving_state.belief)
    np.testing.assert_array_equal(response.coverage, expected.coverage)
    assert response.defender_expected_utility == -0.123


def test_uniform_plan_reports_game_utility(serving_state) -> None:
    """Uniform coverage has an evaluated utility, rather than a placeholder zero."""
    response = api.compute_patrol_plan(PatrolPlanRequest(solver="uniform", budget=1))
    np.testing.assert_array_equal(response.coverage, np.full(4, 0.25))
    # The attacker chooses value 0.8; defender utility = (2 * 0.25 - 1) * 0.8.
    assert response.defender_expected_utility == pytest.approx(-0.4)


def test_uniform_plan_caps_coverage_when_budget_exceeds_grid(serving_state) -> None:
    response = api.compute_patrol_plan(PatrolPlanRequest(solver="uniform", budget=10))
    np.testing.assert_array_equal(response.coverage, np.ones(4))
    assert response.sampled_patrol_cells == [0, 1, 2, 3]


def test_plan_seed_repeats_discrete_patrol(serving_state) -> None:
    request = PatrolPlanRequest(solver="uniform", budget=1.5, seed=98)
    first, second = api.compute_patrol_plan(request), api.compute_patrol_plan(request)
    assert first.coverage == second.coverage
    assert first.sampled_patrol_cells == second.sampled_patrol_cells


def test_suqr_handler_runs_real_solver_on_small_grid(serving_state) -> None:
    response = api.compute_patrol_plan(PatrolPlanRequest(solver="suqr", budget=1, seed=19))
    assert np.isfinite(response.defender_expected_utility)
    assert all(0 <= value <= 1 for value in response.coverage)
    assert sum(response.coverage) <= 1.0002  # API rounds individual marginals to four decimals.


@pytest.mark.anyio
async def test_lifespan_does_not_reuse_detector_when_weights_disappear(
    monkeypatch, tmp_path
) -> None:
    """Restarting without weights must not retain a previously loaded detector."""
    monkeypatch.setitem(api.state, "model", object())
    monkeypatch.setattr(api, "get_model_weights_path", lambda: tmp_path / "absent.pt")
    monkeypatch.setattr(api, "load_platt_calibrator", lambda: PlattCalibrator())
    async with api.lifespan(api.app):
        assert api.get_health().status == "degraded"
        assert api.state["belief_filter"] is not None
    assert api.state["model"] is None
    assert api.state["calibrator"] is None
    assert api.state["belief_filter"] is None
