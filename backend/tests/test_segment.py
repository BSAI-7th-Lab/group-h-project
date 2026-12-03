"""Unit tests for Module 4: Multi-level Image Segmentation."""

import numpy as np
import pytest
from skimage import data as skdata

from metrics import dice_score, iou_score
from modules.segment import (
    SegmentationProblem,
    apply_thresholds,
    kapur_entropy,
    normalized_histogram,
    otsu_between_class_variance,
    prepare_grayscale,
    run_baseline,
    run_swarm,
)


@pytest.fixture
def small_camera() -> np.ndarray:
    return prepare_grayscale(skdata.camera(), size=(64, 64))


@pytest.fixture
def trimodal_image() -> np.ndarray:
    """Synthetic 64x64 image with 3 well-separated intensity modes (40, 128, 220)."""
    rng = np.random.default_rng(42)
    img = np.zeros((64, 64), dtype=np.uint8)
    img[:, :21] = np.clip(rng.normal(40, 5, (64, 21)), 0, 255).astype(np.uint8)
    img[:, 21:42] = np.clip(rng.normal(128, 5, (64, 21)), 0, 255).astype(np.uint8)
    img[:, 42:] = np.clip(rng.normal(220, 5, (64, 22)), 0, 255).astype(np.uint8)
    return img


def test_fast_scores_match_direct_formulas(small_camera):
    prob_otsu = SegmentationProblem(small_camera, k=3, objective="otsu")
    prob_kapur = SegmentationProblem(small_camera, k=3, objective="kapur")
    hist = normalized_histogram(small_camera)

    ts = [60, 130, 200]
    assert np.isclose(prob_otsu.otsu_score(ts), otsu_between_class_variance(hist, ts), atol=1e-9)
    assert np.isclose(prob_kapur.kapur_score(ts), kapur_entropy(hist, ts), atol=1e-9)


def test_thresholds_sorted_before_scoring(small_camera):
    prob = SegmentationProblem(small_camera, k=3, objective="otsu")
    assert prob.fitness([200, 50, 120]) == pytest.approx(prob.fitness([50, 120, 200]))
    assert prob.sorted_thresholds([200, 50, 120]) == [50, 120, 200]


@pytest.mark.parametrize("algo", ["pso", "firefly"])
@pytest.mark.parametrize("objective", ["otsu", "kapur"])
@pytest.mark.parametrize("k", [2, 3, 4])
def test_run_swarm_contract_and_non_decreasing_fitness(small_camera, algo, objective, k):
    res = run_swarm(small_camera, k=k, objective=objective, algo=algo, n_particles=12, iters=5, seed=0)

    assert set(["image", "params", "fitness", "history", "runtime", "metrics"]).issubset(res.keys())
    assert res["image"].shape == small_camera.shape
    assert res["image"].dtype == np.uint8
    assert res["labels"].shape == small_camera.shape

    ts = res["params"]["thresholds"]
    assert len(ts) == k
    assert ts == sorted(ts)
    assert all(1 <= t <= 254 for t in ts)

    assert len(res["history"]) == 6
    assert res["fitness"] >= res["history"][0]
    assert all(b >= a - 1e-12 for a, b in zip(res["history"], res["history"][1:]))

    for key in ("fitness", "otsu_variance", "kapur_entropy", "psnr", "ssim"):
        assert key in res["metrics"]
        assert np.isfinite(res["metrics"][key])


def test_run_baseline_contract(small_camera):
    for k in (1, 2, 3, 4):
        res = run_baseline(small_camera, k=k, objective="otsu")
        assert set(["image", "params", "runtime", "metrics"]).issubset(res.keys())
        assert res["image"].shape == small_camera.shape
        assert res["image"].dtype == np.uint8
        assert len(res["params"]["thresholds"]) == k
        assert res["params"]["thresholds"] == sorted(res["params"]["thresholds"])


def test_swarm_matches_multiotsu_on_trimodal(trimodal_image):
    base = run_baseline(trimodal_image, k=2, objective="otsu")
    pso = run_swarm(trimodal_image, k=2, objective="otsu", algo="pso", n_particles=20, iters=25, seed=7)
    fa = run_swarm(trimodal_image, k=2, objective="otsu", algo="firefly", n_particles=20, iters=25, seed=7)

    # Both PSO and Firefly should recover nearly the exact Otsu maximum
    assert pso["fitness"] >= 0.99 * base["metrics"]["otsu_variance"]
    assert fa["fitness"] >= 0.99 * base["metrics"]["otsu_variance"]


def test_seed_reproducibility(small_camera):
    r1 = run_swarm(small_camera, k=2, objective="otsu", algo="pso", n_particles=10, iters=5, seed=123)
    r2 = run_swarm(small_camera, k=2, objective="otsu", algo="pso", n_particles=10, iters=5, seed=123)
    assert r1["params"]["thresholds"] == r2["params"]["thresholds"]
    assert r1["fitness"] == pytest.approx(r2["fitness"])


def test_apply_thresholds_and_mask_metrics():
    img = np.array([[10, 20], [200, 240]], dtype=np.uint8)
    seg, labels = apply_thresholds(img, [100])
    assert labels.tolist() == [[0, 0], [1, 1]]
    assert seg.tolist() == [[15, 15], [220, 220]]

    gt = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    assert iou_score(labels, gt) == pytest.approx(1.0)
    assert dice_score(labels, gt) == pytest.approx(1.0)
    assert iou_score(np.zeros((2, 2)), gt) == pytest.approx(0.0)
    assert dice_score(np.zeros((2, 2)), gt) == pytest.approx(0.0)
