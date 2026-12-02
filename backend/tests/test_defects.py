# backend/tests/test_defects.py
import numpy as np
import cv2
from backend.modules.defects import run_swarm, run_baseline


def _make_synthetic_pattern(size=64) -> np.ndarray:
    img = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(img, (8, 8), (56, 56), 140, -1)
    cv2.circle(img, (32, 32), 10, 200, -1)
    return img


def test_defect_detection_finds_synthetic_defect():
    ref = _make_synthetic_pattern(64)
    test_img = ref.copy()
    gt_mask = np.zeros_like(ref)

    # Inject a bright synthetic defect patch
    test_img[20:30, 20:30] = 255
    gt_mask[20:30, 20:30] = 255

    res_swarm = run_swarm(test_img, ref, gt_mask=gt_mask, min_area=4, max_defect_pct=1.0)
    res_base = run_baseline(test_img, ref, gt_mask=gt_mask, max_defect_pct=1.0)

    assert res_swarm["image"].shape == (64, 64)
    assert res_base["image"].shape == (64, 64)
    assert res_swarm["metrics"]["verdict"] == "FAIL"
    assert res_swarm["metrics"]["f1"] > 0.7