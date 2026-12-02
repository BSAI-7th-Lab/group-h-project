"""Module 5 - Edge detection with Ant Colony Optimization (Sadia).

Swarm : ACO builds a pheromone map over the pixel grid (core/aco.py); the map is
        thresholded with Otsu to give the edge map.
Fitness: Pratt FOM against ground truth (BSDS500 .mat or a drawn edge map). Without
        ground truth only the edge count is reported and fitness is 0.0.
Baseline: Canny (automatic thresholds) and Sobel (Otsu on the magnitude).

Run from the repo root:  python -m backend.modules.edges --image img.png [--gt gt_edges.png] [--seed 0]
"""
import time
import argparse
import numpy as np
import cv2
from skimage.filters import threshold_otsu

from backend.modules.aco import aco_edge_map
from backend.modules.metrics_edge import pratt_fom, edge_prf


def _to_gray_256(img, size=256):
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def load_bsds_gt(mat_path, size=256) -> np.ndarray:
    """Union of all human boundaries in a BSDS500 .mat file, resized to size x size (bool)."""
    from scipy.io import loadmat
    gts = loadmat(mat_path)["groundTruth"][0]
    acc = None
    for g in gts:
        b = g["Boundaries"][0, 0].astype(np.uint8)
        acc = b if acc is None else np.maximum(acc, b)
    acc = cv2.resize(acc, (size, size), interpolation=cv2.INTER_NEAREST)
    return acc > 0


def _auto_canny(gray, sigma=0.33):
    med = float(np.median(gray))
    lo, hi = int(max(0, (1 - sigma) * med)), int(min(255, (1 + sigma) * med))
    return cv2.Canny(gray, lo, hi), {"low": lo, "high": hi}


def _sobel(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mag8 = np.clip(mag / max(mag.max(), 1e-9) * 255, 0, 255).astype(np.uint8)
    t = float(threshold_otsu(mag8))
    return ((mag8 > t) * 255).astype(np.uint8), {"threshold": t}


def _score(edges, reference, ref_name, tol=2.0):
    m = {} if reference is None else {**edge_prf(edges, reference, tol=tol),
                                      "fom": pratt_fom(edges, reference)}
    m["edge_count"] = int((edges > 0).sum())
    m["reference"] = ref_name
    return m


def _reference(gray, gt):
    """Ground truth if given. Without GT there is no unbiased reference (scoring Canny
    against Canny would be meaningless), so only the edge count is reported."""
    if gt is None:
        return None, "none"
    g = np.asarray(gt)
    if g.shape != gray.shape:
        g = cv2.resize(g.astype(np.uint8), gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return g > 0, "ground_truth"


def run_swarm(image, gt=None, seed=None, n_ants=None, steps=100, alpha=1.0, beta=2.0,
              rho=0.1, cycles=5, **kw) -> dict:
    gray = _to_gray_256(image)
    ref, ref_name = _reference(gray, gt)
    t0 = time.time()
    res = aco_edge_map(gray, n_ants=n_ants, steps=steps, alpha=alpha, beta=beta, rho=rho,
                       cycles=cycles, seed=seed)
    ph8 = np.clip(res["pheromone"] * 255, 0, 255).astype(np.uint8)
    thr = float(threshold_otsu(ph8))
    edges = ((ph8 > thr) * 255).astype(np.uint8)
    metrics = _score(edges, ref, ref_name)
    return {"image": edges, "pheromone": res["pheromone"], "params": {**res["params"], "otsu": thr},
            "fitness": metrics.get("fom", 0.0), "history": res["history"],
            "runtime": time.time() - t0, "metrics": metrics}


def run_baseline(image, gt=None, **kw) -> dict:
    """Canny is the primary baseline; Sobel is returned under 'all'."""
    gray = _to_gray_256(image)
    ref, ref_name = _reference(gray, gt)
    out = {}
    for name, fn in (("canny", _auto_canny), ("sobel", _sobel)):
        t0 = time.time()
        edges, params = fn(gray)
        out[name] = {"image": edges, "params": params, "runtime": time.time() - t0,
                     "metrics": _score(edges, ref, ref_name)}
    main = dict(out["canny"])
    main["all"] = out
    return main


if __name__ == "__main__":  # python -m backend.modules.edges --image ... [--gt ...]
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="input image (default: skimage cameraman)")
    ap.add_argument("--gt", help="ground-truth edge image (png) or BSDS .mat file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", help="folder to save edge maps (optional)")
    a = ap.parse_args()
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"cannot read {a.image}")
    else:
        from skimage import data
        img = data.camera()
    gt = None
    if a.gt:
        gt = load_bsds_gt(a.gt) if a.gt.endswith(".mat") else cv2.imread(a.gt, 0) > 0
    sw, bl = run_swarm(img, gt, seed=a.seed), run_baseline(img, gt)
    print("ACO   :", {k: round(v, 4) if isinstance(v, float) else v for k, v in sw["metrics"].items()},
          f"runtime={sw['runtime']:.2f}s")
    for n, r in bl["all"].items():
        print(f"{n:6}:", {k: round(v, 4) if isinstance(v, float) else v for k, v in r["metrics"].items()},
              f"runtime={r['runtime']:.4f}s")
    if a.save:
        import os
        os.makedirs(a.save, exist_ok=True)
        cv2.imwrite(os.path.join(a.save, "aco.png"), sw["image"])
        cv2.imwrite(os.path.join(a.save, "canny.png"), bl["image"])
