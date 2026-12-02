import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt

# ===== Edge metrics (Sadia) =====

def _bin(img):
    return np.asarray(img) > 0


def edge_prf(pred, gt, tol=2):
    """Precision, recall and F-measure of an edge map with a pixel tolerance.
    A predicted edge pixel counts as correct if a ground-truth edge is within `tol` pixels."""
    pred, gt = _bin(pred), _bin(gt)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pr_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    n_pred, n_gt = pred.sum(), gt.sum()
    precision = (pred & gt_d).sum() / n_pred if n_pred else 0.0
    recall = (gt & pr_d).sum() / n_gt if n_gt else 0.0
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": float(precision), "recall": float(recall), "f_measure": float(f)}


def pratt_fom(pred, gt, alpha=1 / 9):
    """Pratt's Figure of Merit (1 = perfect). d = distance from each detected
    edge pixel to the nearest ground-truth edge pixel."""
    pred, gt = _bin(pred), _bin(gt)
    n_pred, n_gt = pred.sum(), gt.sum()
    if n_pred == 0 or n_gt == 0:
        return 0.0
    d = distance_transform_edt(~gt)
    return float(np.sum(1.0 / (1.0 + alpha * d[pred] ** 2)) / max(n_pred, n_gt))

# ===== end edge metrics =====
