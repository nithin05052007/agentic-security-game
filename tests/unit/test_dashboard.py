"""Dashboard regression checks without a browser, GPU, or detector downloads."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import ultralytics
from streamlit.testing.v1 import AppTest

from asg.belief.bayes_filter import BayesianBeliefFilter
from asg.belief.grid_mapping import GridSpec
from asg.serve import dashboard
from asg.utils import config

DASHBOARD_PATH = Path(dashboard.__file__)


@pytest.fixture
def isolated_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(config, "get_repo_root", lambda: tmp_path)
    monkeypatch.delenv("ASG_MODEL_WEIGHTS", raising=False)
    monkeypatch.setattr(ultralytics, "YOLO", lambda *_args: pytest.fail("Unexpected model loading"))
    return tmp_path


def test_missing_model_still_renders_simulator(isolated_root) -> None:
    """Missing weights and calibration must not abort the independent tab."""
    app = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not app.exception
    assert any("weights are unavailable" in warning.value for warning in app.warning)
    assert len(app.tabs) == 2
    assert len(app.expander) == 1
    assert app.button[0].label == "Run Python episode"


@pytest.mark.parametrize("calibration_exists", [False, True])
def test_missing_calibration_or_empty_split_keeps_simulator(
    isolated_root, calibration_exists
) -> None:
    weights = isolated_root / "runs/detect/yolo26_birdsai/weights/best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"stub")
    split_dir = isolated_root / "data/splits"
    split_dir.mkdir(parents=True)
    (split_dir / "manifest_v1.json").write_text(json.dumps({"test_images": []}), encoding="utf-8")
    if calibration_exists:
        calib = isolated_root / "data/calibration/detector_noise_tables.json"
        calib.parent.mkdir(parents=True)
        calib.write_text(json.dumps({"platt_params": {"a": 1, "b": 0}}), encoding="utf-8")
    app = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not app.exception
    assert app.warning
    assert len(app.expander) == 1


def test_single_frame_replay_and_detector_reuse(isolated_root, monkeypatch) -> None:
    """A one-frame sequence needs no invalid equal-bound slider or model reload."""
    weights = isolated_root / "runs/detect/yolo26_birdsai/weights/best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"stub")
    image = isolated_root / "dataset/test/images/0000000060_0000_0001.jpg"
    image.parent.mkdir(parents=True)
    cv2.imwrite(str(image), np.zeros((20, 20, 3), dtype=np.uint8))
    split_dir = isolated_root / "data/splits"
    split_dir.mkdir(parents=True)
    (split_dir / "manifest_v1.json").write_text(
        json.dumps({"test_images": [image.name]}), encoding="utf-8"
    )
    calib = isolated_root / "data/calibration/detector_noise_tables.json"
    calib.parent.mkdir(parents=True)
    calib.write_text(json.dumps({"platt_params": {"a": 1, "b": 0}}), encoding="utf-8")
    loads = []

    def detector_factory(path):
        loads.append(path)
        return lambda *_args, **_kwargs: [SimpleNamespace(boxes=[])]

    monkeypatch.setattr(ultralytics, "YOLO", detector_factory)
    app = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not app.exception
    assert len(app.metric) == 3
    assert all(slider.label != "Frame index" for slider in app.slider)
    app.slider[0].set_value(2.5).run()
    assert not app.exception
    assert len(loads) == 1


def test_frame_processing_has_no_invented_wildlife_and_is_seeded() -> None:
    """Unknown classes must not become animals or trigger fabricated hot spots."""

    class Boxes:
        xyxy = torch.tensor([[0.0, 0.0, 20.0, 20.0]])
        conf = torch.tensor([0.9])
        cls = torch.tensor([0])

        def __len__(self) -> int:
            return 1

    class Detector:
        names = ["truck"]

        def __call__(self, *_args, **_kwargs):
            return [SimpleNamespace(boxes=Boxes())]

    grid = GridSpec(height=2, width=2)
    outputs = []
    for _ in range(2):
        belief = BayesianBeliefFilter(grid, static_animal_prior=0.0)
        output = dashboard.process_frame(
            np.zeros((20, 20, 3), dtype=np.uint8),
            Detector(),
            None,
            grid,
            belief,
            0.25,
            1,
            rng=np.random.default_rng(73),
        )
        outputs.append(output)
        assert output[1] == output[2] == []
        np.testing.assert_array_equal(belief.animal_value, np.zeros(4))
    np.testing.assert_array_equal(outputs[0][5], outputs[1][5])


def test_forest_episode_displays_only_computed_metrics() -> None:
    """The completed demo must not emit a canned baseline comparison."""

    def script():
        from asg.serve.dashboard import render_forest_simulation_tab

        render_forest_simulation_tab(budget=2)

    app = AppTest.from_function(script, default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 2
    assert not app.success
    assert not any("| Patrol Strategy |" in markdown.value for markdown in app.markdown)
