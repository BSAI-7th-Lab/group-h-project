import numpy as np
from skimage import data

from modules.corners import (CornerProblem, harris_points, make_transformed,
                             prepare, repeatability, run_baseline, run_swarm)


def test_repeatability_identity():
    img = prepare(data.camera(), 128)
    pts = harris_points(img, 0.04, 0.01, 2)
    M = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    assert repeatability(pts, pts, M, img.shape) == 1.0


def test_fitness_in_range():
    img = prepare(data.camera(), 128)
    prob = CornerProblem(img)
    f = prob.fitness([0.04, 0.01, 2])
    assert 0.0 <= f <= 1.0


def test_swarm_and_baseline_run():
    img = prepare(data.camera(), 128)
    sw = run_swarm(img, seed=0, n_particles=5, iters=3)
    bl = run_baseline(img)
    assert sw["metrics"]["corners"] > 0
    assert set(sw["params"]) == {"k", "thr_ratio", "block_size"}
    assert "repeatability" in bl["shi_tomasi"]["metrics"]
