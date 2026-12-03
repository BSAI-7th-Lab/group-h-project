"""Module 7 - Foreground Extraction / Background Removal via PSO.

Swarm:     Optimizes foreground threshold (reusing SegmentationProblem with k=1)
           and morphological kernel size in [3, 15] using PSO.
Fitness:   Between-class variance (class separation of the post-morphology mask)
           minus a small-blob fragmentation penalty.
Baselines: Otsu thresholding and OpenCV GrabCut.

Run from the backend/ directory:
    python -m modules.background --demo coins
    python -m modules.background --image path/to/image.png --baseline grabcut
"""

from __future__ import annotations

import argparse
import time
from typing import Sequence

import cv2
import numpy as np

try:
    from metrics import dice_score, iou_score
except ImportError:  # pragma: no cover
    from backend.metrics import dice_score, iou_score

try:
    from modules.segment import Problem, SegmentationProblem, optimize, prepare_grayscale
except ImportError:  # pragma: no cover
    from backend.modules.segment import Problem, SegmentationProblem, optimize, prepare_grayscale


def _prepare_input_image(image: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Validate/normalize grayscale (H, W) or color (H, W, 3) uint8 image."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D grayscale or 3D color image, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 and arr.min() >= 0.0:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)

    if size is not None and (arr.shape[1], arr.shape[0]) != size:
        arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
    return arr


def _odd_kernel_size(value: float, low: int = 3, high: int = 15) -> int:
    k = int(round(float(value)))
    k = max(low, min(high, k))
    if k % 2 == 0:
        k = k + 1 if k < high else k - 1
    return k


def apply_mask_to_image(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep foreground pixels where mask > 0 and zero out background."""
    fg = mask > 0
    if image.ndim == 3:
        return np.where(fg[:, :, None], image, 0).astype(np.uint8)
    return np.where(fg, image, 0).astype(np.uint8)


def mask_between_class_variance(gray: np.ndarray, mask: np.ndarray) -> float:
    """Compute Otsu-style between-class variance induced by a binary mask."""
    fg = mask > 0
    n_total = fg.size
    n_fg = int(fg.sum())
    n_bg = n_total - n_fg
    if n_fg == 0 or n_bg == 0:
        return 0.0

    gray_f = gray.astype(np.float64)
    w_fg = n_fg / n_total
    w_bg = n_bg / n_total
    mu_fg = float(gray_f[fg].mean())
    mu_bg = float(gray_f[~fg].mean())
    return float(w_fg * w_bg * (mu_fg - mu_bg) ** 2)


def analyze_blobs(mask: np.ndarray, min_blob_ratio: float = 0.005) -> tuple[int, int, float]:
    """Return (total_components, small_blob_count, small_blob_area_ratio)."""
    binary = (mask > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    total_components = max(0, num_labels - 1)
    if total_components == 0:
        return 0, 0, 0.0

    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(4, int(round(min_blob_ratio * mask.size)))
    small_mask = areas < min_area
    small_count = int(small_mask.sum())
    fg_total = int(areas.sum())
    small_area_ratio = float(areas[small_mask].sum() / fg_total) if fg_total > 0 else 0.0
    return total_components, small_count, small_area_ratio


class BackgroundRemovalProblem(Problem):
    """PSO problem optimizing foreground threshold (via k=1 SegmentationProblem) and morph kernel."""

    def __init__(
        self,
        image: np.ndarray,
        invert: bool = False,
        min_blob_ratio: float = 0.005,
        blob_penalty_weight: float | None = None,
    ):
        super().__init__(
            bounds=[(1, 254), (3, 15)],
            names=["threshold", "kernel_size"],
            integer=[0, 1],
        )
        self.original = _prepare_input_image(image)
        self.gray = prepare_grayscale(self.original)
        self.invert = bool(invert)
        self.min_blob_ratio = float(min_blob_ratio)

        # Explicitly reuse Module 4 (Segmentation) with k = 1
        self.seg_problem = SegmentationProblem(self.gray, k=1, objective="otsu")

        img_var = float(np.var(self.gray.astype(np.float64)))
        self.blob_penalty_weight = (
            float(blob_penalty_weight) if blob_penalty_weight is not None else max(0.025 * img_var, 10.0)
        )
        self._fitness_cache: dict[tuple[int, int], float] = {}

    def decode(self, x: Sequence[float]) -> dict:
        clipped = self.clip(np.asarray(x, dtype=float))
        threshold = self.seg_problem.sorted_thresholds([clipped[0]])[0]
        kernel_size = _odd_kernel_size(clipped[1], low=3, high=15)
        return {"threshold": threshold, "kernel_size": kernel_size}

    def build_mask(self, x: Sequence[float]) -> np.ndarray:
        params = self.decode(x)
        labels = self.seg_problem.segment_labels([params["threshold"]])
        raw_mask = ((labels == 0) if self.invert else (labels > 0)).astype(np.uint8) * 255

        k = params["kernel_size"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        return cleaned

    def apply(self, x: Sequence[float]) -> np.ndarray:
        return apply_mask_to_image(self.original, self.build_mask(x))

    def evaluate_mask(self, mask: np.ndarray) -> dict:
        fg_ratio = float((mask > 0).mean())
        bcv = mask_between_class_variance(self.gray, mask)
        n_comp, n_small, small_area_ratio = analyze_blobs(mask, min_blob_ratio=self.min_blob_ratio)

        if fg_ratio <= 1e-4 or fg_ratio >= 1.0 - 1e-4:
            fitness = -1e6
        else:
            penalty = self.blob_penalty_weight * (n_small + 10.0 * small_area_ratio)
            fitness = bcv - penalty

        return {
            "fitness": float(fitness),
            "between_class_variance": float(bcv),
            "num_components": int(n_comp),
            "small_blob_count": int(n_small),
            "foreground_ratio": float(fg_ratio),
        }

    def fitness(self, x: Sequence[float]) -> float:
        params = self.decode(x)
        key = (params["threshold"], params["kernel_size"])
        cached = self._fitness_cache.get(key)
        if cached is not None:
            return cached
        mask = self.build_mask(x)
        score = self.evaluate_mask(mask)["fitness"]
        self._fitness_cache[key] = score
        return score


def _attach_gt_metrics(metrics: dict, mask: np.ndarray, gt_mask: np.ndarray | None) -> dict:
    if gt_mask is not None:
        metrics["iou"] = float(iou_score(mask, gt_mask))
        metrics["dice"] = float(dice_score(mask, gt_mask))
    return metrics


def run_swarm(
    image: np.ndarray,
    algo: str = "pso",
    invert: bool = False,
    gt_mask: np.ndarray | None = None,
    seed: int | None = None,
    n_particles: int = 20,
    iters: int = 30,
    min_blob_ratio: float = 0.005,
    blob_penalty_weight: float | None = None,
    **kw,
) -> dict:
    """Optimize foreground threshold + morphology kernel with PSO."""
    prob = BackgroundRemovalProblem(
        image,
        invert=invert,
        min_blob_ratio=min_blob_ratio,
        blob_penalty_weight=blob_penalty_weight,
    )
    res = optimize(prob, algo=algo, n_particles=n_particles, iters=iters, seed=seed, **kw)
    params = prob.decode(res.best_x)
    mask = prob.build_mask(res.best_x)
    out = apply_mask_to_image(prob.original, mask)
    metrics = _attach_gt_metrics(prob.evaluate_mask(mask), mask, gt_mask)

    return {
        "image": out,
        "mask": mask,
        "params": {**params, "invert": bool(invert), "algo": algo.lower()},
        "fitness": float(res.best_fitness),
        "history": [float(v) for v in res.history],
        "runtime": float(res.runtime),
        "metrics": metrics,
    }


def _grabcut_mask(image: np.ndarray, iter_count: int = 5, margin_ratio: float = 0.1) -> np.ndarray:
    """Run OpenCV GrabCut initialized with a centered bounding rectangle."""
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image.copy()

    h, w = bgr.shape[:2]
    mx = max(1, int(round(w * margin_ratio)))
    my = max(1, int(round(h * margin_ratio)))
    rect = (mx, my, max(1, w - 2 * mx), max(1, h - 2 * my))

    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(bgr, gc_mask, rect, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_RECT)

    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return fg


def run_baseline(
    image: np.ndarray,
    method: str = "otsu",
    invert: bool = False,
    gt_mask: np.ndarray | None = None,
    grabcut_iters: int = 5,
    min_blob_ratio: float = 0.005,
    blob_penalty_weight: float | None = None,
) -> dict:
    """Run Otsu or GrabCut baseline for background removal."""
    method_key = method.lower()
    if method_key not in ("otsu", "grabcut"):
        raise ValueError(f"Unsupported baseline method '{method}'. Expected 'otsu' or 'grabcut'.")

    prob = BackgroundRemovalProblem(
        image,
        invert=invert,
        min_blob_ratio=min_blob_ratio,
        blob_penalty_weight=blob_penalty_weight,
    )
    t0 = time.perf_counter()
    if method_key == "otsu":
        flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        thresh_val, mask = cv2.threshold(prob.gray, 0, 255, flag + cv2.THRESH_OTSU)
        params = {"method": "otsu", "threshold": int(round(thresh_val)), "invert": bool(invert)}
    else:
        mask = _grabcut_mask(prob.original, iter_count=grabcut_iters)
        params = {"method": "grabcut", "grabcut_iters": int(grabcut_iters)}

    out = apply_mask_to_image(prob.original, mask)
    runtime = time.perf_counter() - t0
    metrics = _attach_gt_metrics(prob.evaluate_mask(mask), mask, gt_mask)

    return {
        "image": out,
        "mask": mask,
        "params": params,
        "runtime": float(runtime),
        "metrics": metrics,
    }


def _load_demo_image(name: str = "coins", size: tuple[int, int] = (256, 256)) -> np.ndarray:
    from skimage import data as skdata

    loaders = {
        "coins": skdata.coins,
        "camera": skdata.camera,
        "astronaut": skdata.astronaut,
        "moon": skdata.moon,
        "cat": skdata.cat,
    }
    if name not in loaders:
        raise ValueError(f"Unknown demo image '{name}'. Choose from {list(loaders)}")
    img = loaders[name]()
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return _prepare_input_image(img, size=size)


def main() -> None:
    ap = argparse.ArgumentParser(description="Module 7: PSO Background Removal")
    ap.add_argument("--image", help="Path to input image (color or grayscale)")
    ap.add_argument("--mask", help="Optional path to binary ground-truth foreground mask")
    ap.add_argument("--demo", nargs="?", const="coins", help="Built-in skimage image (coins, camera, astronaut, moon, cat)")
    ap.add_argument("--invert", action="store_true", help="Treat darker intensities as foreground")
    ap.add_argument("--baseline", choices=["otsu", "grabcut", "both"], default="both")
    ap.add_argument("--particles", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.image:
        raw = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        img = _prepare_input_image(raw, size=(256, 256))
    else:
        img = _load_demo_image(args.demo or "coins", size=(256, 256))

    gt_mask = None
    if args.mask:
        raw_m = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if raw_m is None:
            raise FileNotFoundError(f"Could not read mask: {args.mask}")
        gt_mask = (prepare_grayscale(raw_m, size=(256, 256)) > 127).astype(np.uint8) * 255

    sw = run_swarm(
        img,
        invert=args.invert,
        gt_mask=gt_mask,
        seed=args.seed,
        n_particles=args.particles,
        iters=args.iters,
    )
    print(f"Swarm (PSO)       | params={sw['params']} | metrics={sw['metrics']} | time={sw['runtime']:.4f}s")

    methods = ["otsu", "grabcut"] if args.baseline == "both" else [args.baseline]
    for method in methods:
        base = run_baseline(img, method=method, invert=args.invert, gt_mask=gt_mask)
        print(f"Baseline ({method:7s}) | params={base['params']} | metrics={base['metrics']} | time={base['runtime']:.4f}s")


if __name__ == "__main__":
    main()
