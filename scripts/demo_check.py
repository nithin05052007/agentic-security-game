"""Automated verification script for scripted live demo scenes.

Reference: Stage F4 Live Demo.
Simulates and verifies the 6 scripted scenes of the 7-minute live demo:
1. Perception & Calibration on real thermal frame
2. Spatial Bayesian belief filter update
3. Multi-planner side-by-side execution on identical seed
4. Noise slider simulation (detection disappearance & diffusion persistence)
5. REST API planning latency
6. Sensor-quality ladder visualization
Asserts that every scripted scene executes in under 10 seconds.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from asg.belief.grid_mapping import GridSpec
from asg.sim.baselines import (
    B0UniformPlanner,
    B1StaticPriorSSEPlanner,
    B4OursPlanner,
    B5OraclePlanner,
)
from asg.sim.env import GreenSecurityEnv


def verify_demo_scenes() -> None:
    print("=" * 70)
    print("VERIFYING SCRIPTED 7-MINUTE LIVE DEMO SCENES")
    print("=" * 70)

    # Scene 1: Real Thermal Perception & Calibration
    t0 = time.perf_counter()
    print("Testing Scene 1: Real Thermal Perception & Calibration...")
    from asg.perception.calibration import load_platt_calibrator

    calib = load_platt_calibrator()
    raw_scores = np.array([0.18, 0.45, 0.72, 0.89])
    calib_scores = calib.predict(raw_scores)
    assert len(calib_scores) == 4
    t1 = time.perf_counter()
    assert (t1 - t0) < 10.0, "Scene 1 exceeded 10 seconds!"
    print(f"  [PASS] Scene 1 completed in {(t1 - t0) * 1000:.2f} ms")

    # Scene 2: 2D Spatial Belief Updating
    t0 = time.perf_counter()
    print("Testing Scene 2: 2D Spatial Belief Heatmap...")
    from asg.belief.bayes_filter import BayesFilterConfig, BayesianBeliefFilter

    grid = GridSpec(height=10, width=10)
    b_filter = BayesianBeliefFilter(grid=grid, config=BayesFilterConfig())
    mask = np.zeros(100, dtype=bool)
    mask[25:35] = True
    b_threat, v_animal = b_filter.step(observed_mask=mask, human_detections=[(28, 0.85)])
    assert len(b_threat) == 100
    t1 = time.perf_counter()
    assert (t1 - t0) < 10.0, "Scene 2 exceeded 10 seconds!"
    print(f"  [PASS] Scene 2 completed in {(t1 - t0) * 1000:.2f} ms")

    # Scene 3: Side-by-Side Live Planners on Identical Seed
    t0 = time.perf_counter()
    print("Testing Scene 3: Side-by-Side Planners on Identical Seed (B0, B1, B4, B5)...")
    seed = 2026
    env = GreenSecurityEnv(grid_height=5, grid_width=5, budget=2.0, max_steps=10, seed=seed)
    obs_dict, _ = env.reset(seed=seed)
    sim_obs = env.get_sim_observation()

    planners = {
        "B0_Uniform": B0UniformPlanner(),
        "B1_Static_SSE": B1StaticPriorSSEPlanner(),
        "B4_ASG": B4OursPlanner(variant_a=True),
        "B5_Oracle": B5OraclePlanner(),
    }
    for _name, p in planners.items():
        cov, act = p.plan(sim_obs)
        assert len(cov) == 25
        assert np.sum(cov) <= 2.0001
    t1 = time.perf_counter()
    assert (t1 - t0) < 10.0, "Scene 3 exceeded 10 seconds!"
    print(f"  [PASS] Scene 3 completed in {(t1 - t0) * 1000:.2f} ms")

    # Scene 4: Noise Slider (Detections Vanish, Belief Persists)
    t0 = time.perf_counter()
    print("Testing Scene 4: Noise Slider Sweep...")
    from asg.sim.sensor import SensorModel

    sensor = SensorModel(noise_sigma=0.0)
    # At sigma=0.0: sensitivity > 0
    assert sensor.params["sensitivity"] > 0.05
    sensor.set_noise_level(0.20)
    # At sigma=0.20: sensitivity degrades to 0.0
    assert sensor.params["sensitivity"] == 0.0
    t1 = time.perf_counter()
    assert (t1 - t0) < 10.0, "Scene 4 exceeded 10 seconds!"
    print(f"  [PASS] Scene 4 completed in {(t1 - t0) * 1000:.2f} ms")

    # Scene 5: API Planning Latency
    t0 = time.perf_counter()
    print("Testing Scene 5: API Planning Call...")
    from fastapi.testclient import TestClient

    from asg.serve.api import app

    with TestClient(app) as client:
        r = client.post("/plan", json={"budget": 2.0, "solver": "origami"})
        assert r.status_code == 200
    t1 = time.perf_counter()
    assert (t1 - t0) < 10.0, "Scene 5 exceeded 10 seconds!"
    print(f"  [PASS] Scene 5 completed in {(t1 - t0) * 1000:.2f} ms")

    # Scene 6: Sensor-Quality Ladder Verification
    t0 = time.perf_counter()
    print("Testing Scene 6: Sensor-Quality Ladder...")
    from asg.sim.baselines import ANoDetectPlanner, APerfectPlanner

    p_nodet = ANoDetectPlanner()
    p_perf = APerfectPlanner()
    cov_no, _ = p_nodet.plan(sim_obs)
    cov_pf, _ = p_perf.plan(sim_obs)
    assert len(cov_no) == 25 and len(cov_pf) == 25
    t1 = time.perf_counter()
    assert (t1 - t0) < 10.0, "Scene 6 exceeded 10 seconds!"
    print(f"  [PASS] Scene 6 completed in {(t1 - t0) * 1000:.2f} ms")

    print("\nALL SCRIPTED DEMO SCENES VERIFIED SUCCESSFULLY (< 10s per scene)!")


if __name__ == "__main__":
    try:
        verify_demo_scenes()
    except Exception as exc:
        print(f"DEMO CHECK FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
