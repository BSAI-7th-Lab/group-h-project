import numpy as np

from metrics import edge_prf, pratt_fom
from modules.edges import run_swarm, run_baseline, synthetic_case


def test_metrics_perfect_match():
    _, gt = synthetic_case()
    m = edge_prf(gt, gt)
    assert m["f_measure"] == 1.0
    assert abs(pratt_fom(gt, gt) - 1.0) < 1e-9


def test_aco_finds_edges():
    img, gt = synthetic_case(size=128)
    r = run_swarm(img, gt, seed=0, cycles=2, steps=100)
    assert r["image"].shape == img.shape
    assert r["metrics"]["recall"] > 0.8
    assert r["metrics"]["f_measure"] > 0.5
    assert len(r["history"]) == 2


def test_aco_same_seed_same_result():
    img, _ = synthetic_case(size=64)
    a = run_swarm(img, seed=3, cycles=1, steps=50)["image"]
    b = run_swarm(img, seed=3, cycles=1, steps=50)["image"]
    assert np.array_equal(a, b)


def test_baselines_run():
    img, gt = synthetic_case(size=128)
    r = run_baseline(img, gt)
    assert "f_measure" in r["metrics"] and "f_measure" in r["sobel"]["metrics"]
