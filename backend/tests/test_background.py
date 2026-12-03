"""Unit tests for Module 7: PSO Background Removal."""

import cv2
import numpy as np
import pytest
from skimage import data as skdata

from modules.background import (
    BackgroundRemovalProblem,
    run_baseline,
    run_swarm,
)


@pytest.fixture
def synthetic_object_and_mask() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic 64x64 color image: bright circle foreground + noisy background speckles."""
    rng = np.random.default_rng(7)
    bg = np.clip(rng.normal(45, 10, (64, 64, 3)), 0, 255).astype(np.uint8)
    gt = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(gt, (32, 32), 18, 255, -1)

    img = bg.copy()
    fg_pixels = np.clip(rng.normal(210, 10, (64, 64, 3)), 0, 255).astype(np.uint8)
    img[gt > 0] = fg_pixels[gt > 0]

    # Add isolated small bright noise speckles in the background to test small-blob removal
    for y, x in [(5, 5), (6, 56), (57, 8), (55, 55), (10, 20), (50, 42)]:
        img[y : y + 2, x : x + 2] = 235

    return img, gt


@pytest.fixture
def small_coins() -> np.ndarray:
    img = skdata.coins()
    return cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)


def test_reuses_segmentation_problem_k1(small_coins):
    prob = BackgroundRemovalProblem(small_coins)
    assert prob.seg_problem.k == 1
    assert prob.seg_problem.objective == "otsu"


def test_run_swarm_contract_grayscale(small_coins):
    res = run_swarm(small_coins, n_particles=10, iters=5, seed=0)

    assert set(["image", "mask", "params", "fitness", "history", "runtime", "metrics"]).issubset(res.keys())
    assert res["image"].shape == small_coins.shape
    assert res["image"].dtype == np.uint8
    assert res["mask"].shape == small_coins.shape
    assert res["mask"].dtype == np.uint8
    assert set(np.unique(res["mask"])).issubset({0, 255})

    assert 1 <= res["params"]["threshold"] <= 254
    assert 3 <= res["params"]["kernel_size"] <= 15
    assert res["params"]["kernel_size"] % 2 == 1

    assert len(res["history"]) == 6
    assert res["fitness"] >= res["history"][0]


def test_run_swarm_color_with_gt_mask_beats_raw_otsu_blobs(synthetic_object_and_mask):
    img, gt = synthetic_object_and_mask
    sw = run_swarm(img, gt_mask=gt, n_particles=15, iters=15, seed=42)
    otsu = run_baseline(img, method="otsu", gt_mask=gt)

    assert sw["image"].shape == img.shape
    assert sw["image"].dtype == np.uint8
    assert sw["mask"].shape == gt.shape

    # PSO with morphology should eliminate small background speckles and achieve high IoU/Dice
    assert sw["metrics"]["iou"] >= 0.90
    assert sw["metrics"]["dice"] >= 0.94
    assert sw["metrics"]["small_blob_count"] <= otsu["metrics"]["small_blob_count"]
    assert sw["metrics"]["fitness"] >= otsu["metrics"]["fitness"]


@pytest.mark.parametrize("method", ["otsu", "grabcut"])
def test_run_baselines_contract(synthetic_object_and_mask, method):
    img, gt = synthetic_object_and_mask
    res = run_baseline(img, method=method, gt_mask=gt)

    assert set(["image", "mask", "params", "runtime", "metrics"]).issubset(res.keys())
    assert res["image"].shape == img.shape
    assert res["mask"].shape == gt.shape
    assert 0.0 <= res["metrics"]["iou"] <= 1.0
    assert 0.0 <= res["metrics"]["dice"] <= 1.0


def test_seed_reproducibility(small_coins):
    r1 = run_swarm(small_coins, n_particles=8, iters=5, seed=99)
    r2 = run_swarm(small_coins, n_particles=8, iters=5, seed=99)
    assert r1["params"] == r2["params"]
    assert r1["fitness"] == pytest.approx(r2["fitness"])
