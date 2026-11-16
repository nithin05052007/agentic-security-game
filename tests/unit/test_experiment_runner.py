"""Regression tests for experiment-variant wiring."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from asg.eval import run_experiments


def test_e6_payoff_variant_a_is_passed_to_planner(monkeypatch, tmp_path: Path) -> None:
    """The Variant A ablation must instantiate the planner with that payoff mapping."""
    observed: list[tuple[bool, bool]] = []

    class FakeEnv:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def reset(self, *, seed: int) -> None:
            del seed

    class FakePlanner:
        def __init__(
            self, *, use_calibration: bool, variant_a: bool, rng: np.random.Generator
        ) -> None:
            del rng
            observed.append((use_calibration, variant_a))
            self.bayes_cfg = SimpleNamespace(spatial_diffusion=0.0)

    monkeypatch.setattr(run_experiments, "GreenSecurityEnv", FakeEnv)
    monkeypatch.setattr(run_experiments, "B4OursPlanner", FakePlanner)
    monkeypatch.setattr(
        run_experiments,
        "run_episode",
        lambda _env, _planner: {"fraction_value_protected": 0.5},
    )
    monkeypatch.setattr(run_experiments, "compute_bootstrap_ci", lambda _scores: (0.5, 0.4, 0.6))
    monkeypatch.setattr(
        run_experiments, "paired_wilcoxon_test", lambda *_args, **_kwargs: (0.0, 1.0)
    )
    monkeypatch.setattr(run_experiments, "compute_effect_size", lambda *_args: 0.0)

    result = run_experiments.run_experiment_e6(num_seeds=1, output_dir=tmp_path)

    assert observed == [(True, False), (False, False), (True, False), (True, True)]
    assert "payoff_variant_a" in result["variants"]
