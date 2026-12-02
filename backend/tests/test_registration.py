# backend/tests/test_registration.py
import numpy as np
import cv2
from backend.modules.registration import (
    run_swarm,
    run_baseline,
    apply_synthetic_transform,
    normalized_cross_correlation,
)


def _make_synthetic_pattern(size=64) -> np.ndarray:
    img = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (54, 54), 180, 2)
    cv2.circle(img, (32, 32), 12, 240, -1)
    cv2.line(img, (12, 48), (52, 16), 120, 2)
    return img


def test_registration_improves_alignment():
    ref = _make_synthetic_pattern(64)
    moving = apply_synthetic_transform(ref, angle=8.0, dx=4.0, dy=-3.0, scale=0.98)
    initial_ncc = normalized_cross_correlation(moving, ref)

    res_swarm = run_swarm(moving, ref, num_particles=12, iterations=6, seed=0)
    res_base = run_baseline(moving, ref)

    assert res_swarm["image"].shape == (64, 64)
    assert res_base["image"].shape == (64, 64)
    assert res_swarm["metrics"]["ncc"] >= initial_ncc