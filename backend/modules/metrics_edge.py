"""Edge-detection metrics (Sadia's section): Pratt FOM, precision / recall / F-measure.

Kept in its own file so it never conflicts with the shared metrics.py (Amna).
metrics.py can re-export these:  from backend.modules.metrics_edge import pratt_fom, edge_prf
All inputs are binary edge maps (any non-zero pixel is an edge).
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def _bin(a):
    return np.asarray(a) > 0


def pratt_fom(detected, ideal, alpha=1.0 / 9.0) -> float:
    """Pratt's Figure of Merit in [0, 1]; 1 = detected edges equal the ideal edges.

    FOM = 1 / max(N_det, N_ideal) * sum_i 1 / (1 + alpha * d_i^2)
    where d_i is the distance of detected pixel i to the nearest ideal edge pixel.
    """
    det, ide = _bin(detected), _bin(ideal)
    n_det, n_ide = int(det.sum()), int(ide.sum())
    if n_det == 0 or n_ide == 0:
        return 0.0
    d = distance_transform_edt(~ide)  # distance to the nearest ideal edge pixel
    return float(np.sum(1.0 / (1.0 + alpha * d[det] ** 2)) / max(n_det, n_ide))


def edge_prf(detected, gt, tol=2.0) -> dict:
    """Precision, recall, F-measure with a pixel tolerance (default 2 px).

    precision = detected pixels within `tol` of a GT edge / detected pixels
    recall    = GT pixels within `tol` of a detected edge / GT pixels
    """
    det, ide = _bin(detected), _bin(gt)
    n_det, n_ide = int(det.sum()), int(ide.sum())
    if n_det == 0 or n_ide == 0:
        return {"precision": 0.0, "recall": 0.0, "f_measure": 0.0}
    d_to_gt = distance_transform_edt(~ide)
    d_to_det = distance_transform_edt(~det)
    p = float((d_to_gt[det] <= tol).sum() / n_det)
    r = float((d_to_det[ide] <= tol).sum() / n_ide)
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {"precision": p, "recall": r, "f_measure": float(f)}
