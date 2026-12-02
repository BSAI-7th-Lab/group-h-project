"""Module 5 - Edge detection with Ant Colony Optimization.

Swarm:     ACO pheromone map (core/aco.py), thresholded with Otsu on sqrt(pheromone).
Baselines: Canny (automatic thresholds) and Sobel (Otsu on gradient magnitude).
Metrics:   precision, recall, F-measure (2-pixel tolerance) and Pratt FOM
           against BSDS500 ground truth, or a synthetic ground truth.

Run from the backend/ folder:
    python -m modules.edges --image data/bsds/images/test/2018.jpg --gt data/bsds/gt/test/2018.mat
    python -m modules.edges --demo          # synthetic image, no dataset needed
"""
import argparse
import time

import cv2
import numpy as np

from core.aco import run_aco_edges
from metrics import edge_prf, pratt_fom

WORK_SIZE = 256


# ---------- helpers ----------

def prepare(image, size=WORK_SIZE):
    """Grayscale uint8, long side at most `size` pixels (keeps aspect ratio)."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = image.shape
    s = size / max(h, w)
    if s < 1:  # only shrink big images, never enlarge
        image = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return image.astype(np.uint8)


def load_bsds_gt(mat_path, shape=None):
    """Union of all annotators' boundaries from a BSDS500 .mat file, resized to `shape`."""
    from scipy.io import loadmat
    gts = loadmat(mat_path)["groundTruth"][0]
    edges = np.zeros_like(gts[0]["Boundaries"][0][0], dtype=np.uint8)
    for g in gts:
        edges |= g["Boundaries"][0][0].astype(np.uint8)
    if shape is not None and edges.shape != shape:
        edges = cv2.resize(edges * 255, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) > 0
    return edges.astype(bool)


def synthetic_case(size=WORK_SIZE, noise_sigma=0, seed=0):
    """Image with a rectangle, a circle and a triangle, plus its exact edge map."""
    img = np.full((size, size), 60, np.uint8)
    cv2.rectangle(img, (30, 40), (110, 130), 180, -1)
    cv2.circle(img, (180, 90), 45, 120, -1)
    cv2.fillPoly(img, [np.array([[60, 220], [140, 160], [220, 230]])], 220)
    gt = cv2.Canny(img, 10, 20) > 0           # exact on a clean, flat-shaded image
    if noise_sigma:
        rng = np.random.default_rng(seed)
        img = np.clip(img + rng.normal(0, noise_sigma, img.shape), 0, 255).astype(np.uint8)
    return img, gt


def _threshold(score_map):
    """Otsu threshold on a [0, 1] map -> boolean edge map (used for Sobel)."""
    u8 = (score_map * 255).astype(np.uint8)
    _, b = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b > 0


def _threshold_pheromone(tau):
    """Otsu on sqrt(pheromone). Pheromone is very skewed, so plain Otsu keeps too few
    pixels. Tested: BSDS500 F 0.52 (plain Otsu 0.38); synthetic F 0.998 clean, 0.905 noisy."""
    u = (np.sqrt(np.clip(tau, 0, 1)) * 255).astype(np.uint8)
    t, _ = cv2.threshold(u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return u > t


def _metrics(edges, gt):
    if gt is None:
        return {"edge_pixels": int(edges.sum())}
    m = edge_prf(edges, gt, tol=2)
    m["fom"] = pratt_fom(edges, gt)
    m["edge_pixels"] = int(edges.sum())
    return m


# ---------- swarm and baselines ----------

def run_swarm(image, gt=None, algo="aco", seed=None, **aco_params) -> dict:
    """ACO edge detection. aco_params: n_ants, cycles, steps, alpha, beta, rho, phi."""
    img = prepare(image)
    tau, history, runtime = run_aco_edges(img, seed=seed, **aco_params)
    edges = _threshold_pheromone(tau)
    params = {"cycles": 6, "steps": 300, "alpha": 1.0, "beta": 2.0, "rho": 0.1, "phi": 0.05}
    params.update(aco_params)
    return {"image": (edges * 255).astype(np.uint8), "pheromone": tau, "params": params,
            "fitness": history[-1], "history": history, "runtime": runtime,
            "metrics": _metrics(edges, gt)}


def run_canny(image, gt=None) -> dict:
    img = prepare(image)
    t = time.time()
    blur = cv2.GaussianBlur(img, (5, 5), 1.0)
    med = float(np.median(blur))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    edges = cv2.Canny(blur, lo, hi) > 0
    return {"image": (edges * 255).astype(np.uint8), "params": {"low": lo, "high": hi},
            "runtime": time.time() - t, "metrics": _metrics(edges, gt)}


def run_sobel(image, gt=None) -> dict:
    img = prepare(image)
    t = time.time()
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    edges = _threshold(mag / mag.max() if mag.max() > 0 else mag)
    return {"image": (edges * 255).astype(np.uint8), "params": {"ksize": 3},
            "runtime": time.time() - t, "metrics": _metrics(edges, gt)}


def run_baseline(image, gt=None) -> dict:
    """Main baseline for the comparison table (Canny); Sobel is reported alongside."""
    out = run_canny(image, gt)
    out["sobel"] = run_sobel(image, gt)
    return out


# ---------- command line ----------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ACO edge detection vs Canny/Sobel")
    ap.add_argument("--image")
    ap.add_argument("--gt", help="BSDS500 .mat ground-truth file")
    ap.add_argument("--demo", action="store_true", help="use a synthetic image")
    ap.add_argument("--noise", type=float, default=0, help="Gaussian noise sigma for --demo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", help="folder to save edge images")
    a = ap.parse_args()

    if a.demo or not a.image:
        img, gt = synthetic_case(noise_sigma=a.noise)
    else:
        img = prepare(cv2.imread(a.image, cv2.IMREAD_GRAYSCALE))
        gt = load_bsds_gt(a.gt, img.shape) if a.gt else None

    aco = run_swarm(img, gt, seed=a.seed)
    canny = run_canny(img, gt)
    sobel = run_sobel(img, gt)
    for name, r in [("ACO", aco), ("Canny", canny), ("Sobel", sobel)]:
        print(f"{name:6s} runtime {r['runtime']:.2f}s  {r['metrics']}")
    if a.save:
        import os
        os.makedirs(a.save, exist_ok=True)
        cv2.imwrite(f"{a.save}/aco.png", aco["image"])
        cv2.imwrite(f"{a.save}/pheromone.png", (aco["pheromone"] * 255).astype(np.uint8))
        cv2.imwrite(f"{a.save}/canny.png", canny["image"])
        cv2.imwrite(f"{a.save}/sobel.png", sobel["image"])
