"""Module 4 - Multi-level Image Segmentation via Swarm Intelligence.

Swarm:     Optimizes k thresholds in [1, 254] (k = 1, 2, 3, 4; sorted before scoring)
           using Particle Swarm Optimization (PSO) or Firefly Algorithm.
Fitness:   Otsu between-class variance (default) or Kapur maximum entropy.
Baseline:  scikit-image `threshold_multiotsu`.

Run from the backend/ directory:
    python -m modules.segment --demo --k 3 --algo pso
    python -m modules.segment --image path/to/image.png --k 3 --objective kapur --algo firefly
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np
from skimage.filters import threshold_multiotsu

try:
    from metrics import psnr, ssim
except ImportError:  # pragma: no cover - fallback when imported as backend.modules.segment
    from backend.metrics import psnr, ssim

try:  # Shared swarm engine (Amna's core/problem.py + core/__init__.py)
    from core import optimize
    from core.problem import Problem
except ImportError:  # Standalone fallback until shared core/ is merged into dev

    class Problem:
        """Base class. Subclasses set bounds and implement fitness(). Higher fitness = better."""

        def __init__(self, bounds, names=None, integer=None):
            self.bounds = np.array(bounds, dtype=float)
            self.dim = len(bounds)
            self.names = names or [f"x{i}" for i in range(self.dim)]
            self.integer = integer or []

        def clip(self, x):
            x = np.clip(np.array(x, dtype=float), self.bounds[:, 0], self.bounds[:, 1])
            for i in self.integer:
                x[i] = round(x[i])
            return x

        def fitness(self, x) -> float:
            raise NotImplementedError

        def decode(self, x) -> dict:
            return dict(zip(self.names, self.clip(np.array(x, dtype=float)).tolist()))

    @dataclass
    class Result:
        best_x: list
        best_params: dict
        best_fitness: float
        history: list = field(default_factory=list)
        runtime: float = 0.0
        algo: str = ""

    def _run_pso(
        problem: Problem,
        n_particles: int = 30,
        iters: int = 50,
        seed: int | None = None,
        w_start: float = 0.9,
        w_end: float = 0.4,
        c1: float = 1.5,
        c2: float = 1.5,
        **_,
    ) -> Result:
        """Global-best PSO with linearly decaying inertia weight."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
        span = np.maximum(hi - lo, 1e-9)
        v_max = 0.25 * span

        x = rng.uniform(lo, hi, size=(n_particles, problem.dim))
        v = rng.uniform(-0.1 * span, 0.1 * span, size=(n_particles, problem.dim))

        fit = np.array([float(problem.fitness(p)) for p in x], dtype=float)
        pbest_x = x.copy()
        pbest_f = fit.copy()

        g_idx = int(np.argmax(pbest_f))
        gbest_x = pbest_x[g_idx].copy()
        gbest_f = float(pbest_f[g_idx])
        history = [gbest_f]

        for it in range(iters):
            w = w_start - (w_start - w_end) * (it / max(iters - 1, 1))
            r1 = rng.random((n_particles, problem.dim))
            r2 = rng.random((n_particles, problem.dim))
            v = w * v + c1 * r1 * (pbest_x - x) + c2 * r2 * (gbest_x - x)
            v = np.clip(v, -v_max, v_max)
            x = np.clip(x + v, lo, hi)

            for i in range(n_particles):
                f_val = float(problem.fitness(x[i]))
                if f_val > pbest_f[i]:
                    pbest_f[i] = f_val
                    pbest_x[i] = x[i].copy()
                    if f_val > gbest_f:
                        gbest_f = f_val
                        gbest_x = x[i].copy()
            history.append(gbest_f)

        best_clipped = problem.clip(gbest_x)
        return Result(
            best_x=best_clipped.tolist(),
            best_params=problem.decode(best_clipped),
            best_fitness=gbest_f,
            history=history,
            runtime=time.perf_counter() - t0,
            algo="pso",
        )

    def _run_firefly(
        problem: Problem,
        n_particles: int = 30,
        iters: int = 50,
        seed: int | None = None,
        beta0: float = 1.0,
        gamma: float = 1.0,
        alpha: float = 0.25,
        alpha_decay: float = 0.96,
        **_,
    ) -> Result:
        """Firefly Algorithm using span-normalized attraction distance."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
        span = np.maximum(hi - lo, 1e-9)

        x = rng.uniform(lo, hi, size=(n_particles, problem.dim))
        intensity = np.array([float(problem.fitness(p)) for p in x], dtype=float)

        best_idx = int(np.argmax(intensity))
        best_x = x[best_idx].copy()
        best_f = float(intensity[best_idx])
        history = [best_f]
        step_scale = alpha

        for _ in range(iters):
            for i in range(n_particles):
                moved = False
                for j in range(n_particles):
                    if intensity[j] > intensity[i]:
                        diff = (x[j] - x[i]) / span
                        r2 = float(np.dot(diff, diff))
                        beta = beta0 * np.exp(-gamma * r2)
                        noise = step_scale * span * (rng.random(problem.dim) - 0.5)
                        x[i] = np.clip(x[i] + beta * (x[j] - x[i]) + noise, lo, hi)
                        moved = True
                if not moved:
                    # Slight local random walk for the brightest firefly
                    noise = 0.25 * step_scale * span * (rng.random(problem.dim) - 0.5)
                    candidate = np.clip(x[i] + noise, lo, hi)
                    cand_f = float(problem.fitness(candidate))
                    if cand_f > intensity[i]:
                        x[i] = candidate
                        intensity[i] = cand_f
                else:
                    intensity[i] = float(problem.fitness(x[i]))

                if intensity[i] > best_f:
                    best_f = float(intensity[i])
                    best_x = x[i].copy()

            step_scale *= alpha_decay
            history.append(best_f)

        best_clipped = problem.clip(best_x)
        return Result(
            best_x=best_clipped.tolist(),
            best_params=problem.decode(best_clipped),
            best_fitness=best_f,
            history=history,
            runtime=time.perf_counter() - t0,
            algo="firefly",
        )

    def _run_random_search(
        problem: Problem,
        n_particles: int = 30,
        iters: int = 50,
        seed: int | None = None,
        **_,
    ) -> Result:
        """Simple random search fallback."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]

        samples = rng.uniform(lo, hi, size=(n_particles, problem.dim))
        fits = np.array([float(problem.fitness(s)) for s in samples], dtype=float)
        idx = int(np.argmax(fits))
        best_x = samples[idx].copy()
        best_f = float(fits[idx])
        history = [best_f]

        for _ in range(iters):
            batch = rng.uniform(lo, hi, size=(n_particles, problem.dim))
            batch_fits = np.array([float(problem.fitness(s)) for s in batch], dtype=float)
            b_idx = int(np.argmax(batch_fits))
            if batch_fits[b_idx] > best_f:
                best_f = float(batch_fits[b_idx])
                best_x = batch[b_idx].copy()
            history.append(best_f)

        best_clipped = problem.clip(best_x)
        return Result(
            best_x=best_clipped.tolist(),
            best_params=problem.decode(best_clipped),
            best_fitness=best_f,
            history=history,
            runtime=time.perf_counter() - t0,
            algo="random",
        )

    def optimize(
        problem: Problem,
        algo: str = "pso",
        n_particles: int = 30,
        iters: int = 50,
        seed: int | None = None,
        **kw,
    ) -> Result:
        algo_key = algo.lower()
        if algo_key == "pso":
            return _run_pso(problem, n_particles=n_particles, iters=iters, seed=seed, **kw)
        if algo_key == "firefly":
            return _run_firefly(problem, n_particles=n_particles, iters=iters, seed=seed, **kw)
        if algo_key in ("random", "random_search"):
            return _run_random_search(problem, n_particles=n_particles, iters=iters, seed=seed, **kw)
        raise ValueError(f"Unsupported swarm algorithm '{algo}'. Expected 'pso', 'firefly', or 'random'.")


def prepare_grayscale(image: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Convert an image to a 2D uint8 grayscale array, optionally resizing to (W, H)."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0 and arr.min() >= 0.0:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)

    if size is not None and (arr.shape[1], arr.shape[0]) != size:
        arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
    return arr


def normalized_histogram(gray: np.ndarray) -> np.ndarray:
    """Return a 256-bin normalized intensity probability distribution."""
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = counts.sum()
    return counts / total if total > 0 else np.zeros(256, dtype=np.float64)


def _normalize_thresholds(thresholds: Iterable[float]) -> list[int]:
    vals = [int(round(float(t))) for t in thresholds]
    vals = [max(1, min(254, v)) for v in vals]
    vals.sort()
    return vals


def otsu_between_class_variance(hist: np.ndarray, thresholds: Sequence[int]) -> float:
    """Compute multi-level Otsu between-class variance for sorted thresholds.

    Class intervals follow `np.digitize(image, bins=thresholds)`:
    [0, t1), [t1, t2), ..., [tk, 256).
    """
    ts = _normalize_thresholds(thresholds)
    p = np.asarray(hist, dtype=np.float64)
    levels = np.arange(256, dtype=np.float64)
    mu_total = float(np.dot(p, levels))

    edges = [0, *ts, 256]
    sigma_b2 = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        omega = float(p[a:b].sum())
        if omega <= 1e-12:
            continue
        mu_c = float(np.dot(p[a:b], levels[a:b])) / omega
        sigma_b2 += omega * (mu_c - mu_total) ** 2
    return float(sigma_b2)


def kapur_entropy(hist: np.ndarray, thresholds: Sequence[int]) -> float:
    """Compute multi-level Kapur maximum entropy for sorted thresholds."""
    ts = _normalize_thresholds(thresholds)
    p = np.asarray(hist, dtype=np.float64)

    edges = [0, *ts, 256]
    total_entropy = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = p[a:b]
        omega = float(seg.sum())
        if omega <= 1e-12:
            continue
        probs = seg / omega
        nz = probs > 0
        total_entropy += float(-np.sum(probs[nz] * np.log(probs[nz])))
    return float(total_entropy)


def apply_thresholds(gray: np.ndarray, thresholds: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a grayscale image using sorted thresholds.

    Each pixel is assigned to class `labels` in {0, ..., k} via `np.digitize`,
    and the segmented uint8 image assigns each class its mean gray intensity.
    """
    img = prepare_grayscale(gray)
    ts = _normalize_thresholds(thresholds)
    labels = np.digitize(img, bins=ts).astype(np.uint8)
    out = np.zeros_like(img, dtype=np.uint8)
    for cls in range(len(ts) + 1):
        mask = labels == cls
        if np.any(mask):
            out[mask] = int(round(float(img[mask].mean())))
    return out, labels


class SegmentationProblem(Problem):
    """Multi-level thresholding optimization problem for PSO / Firefly."""

    def __init__(self, image: np.ndarray, k: int = 2, objective: str = "otsu"):
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")
        obj = objective.lower()
        if obj not in ("otsu", "kapur"):
            raise ValueError(f"Unsupported objective '{objective}'. Expected 'otsu' or 'kapur'.")

        super().__init__(
            bounds=[(1, 254)] * int(k),
            names=[f"t{i + 1}" for i in range(int(k))],
            integer=list(range(int(k))),
        )
        self.image = prepare_grayscale(image)
        self.k = int(k)
        self.objective = obj

        # Precompute cumulative histogram tables for O(k) fitness evaluations
        self.hist = normalized_histogram(self.image)
        levels = np.arange(256, dtype=np.float64)
        self._omega_c = np.concatenate(([0.0], np.cumsum(self.hist)))
        self._mu_c = np.concatenate(([0.0], np.cumsum(self.hist * levels)))
        self._mu_t = float(self._mu_c[256])

        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(self.hist > 0, self.hist * np.log(self.hist), 0.0)
        self._plogp_c = np.concatenate(([0.0], np.cumsum(plogp)))

    def sorted_thresholds(self, x: Sequence[float]) -> list[int]:
        clipped = self.clip(np.asarray(x, dtype=float))
        return sorted(int(round(v)) for v in clipped)

    def decode(self, x: Sequence[float]) -> dict:
        ts = self.sorted_thresholds(x)
        return {f"t{i + 1}": t for i, t in enumerate(ts)}

    def otsu_score(self, thresholds: Sequence[int]) -> float:
        edges = [0, *thresholds, 256]
        sigma_b2 = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            omega = float(self._omega_c[b] - self._omega_c[a])
            if omega <= 1e-12:
                continue
            mu_c = float(self._mu_c[b] - self._mu_c[a]) / omega
            sigma_b2 += omega * (mu_c - self._mu_t) ** 2
        return float(sigma_b2)

    def kapur_score(self, thresholds: Sequence[int]) -> float:
        edges = [0, *thresholds, 256]
        total_h = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            omega = float(self._omega_c[b] - self._omega_c[a])
            if omega <= 1e-12:
                continue
            plogp_sum = float(self._plogp_c[b] - self._plogp_c[a])
            total_h += float(np.log(omega) - plogp_sum / omega)
        return float(total_h)

    def fitness(self, x: Sequence[float]) -> float:
        ts = self.sorted_thresholds(x)
        if self.objective == "otsu":
            return self.otsu_score(ts)
        return self.kapur_score(ts)

    def apply(self, x: Sequence[float]) -> np.ndarray:
        out, _ = apply_thresholds(self.image, self.sorted_thresholds(x))
        return out

    def segment_labels(self, x: Sequence[float]) -> np.ndarray:
        _, labels = apply_thresholds(self.image, self.sorted_thresholds(x))
        return labels


def run_swarm(
    image: np.ndarray,
    k: int = 2,
    objective: str = "otsu",
    algo: str = "pso",
    seed: int | None = None,
    n_particles: int = 30,
    iters: int = 50,
    **kw,
) -> dict:
    """Optimize k multi-level segmentation thresholds with PSO or Firefly."""
    prob = SegmentationProblem(image, k=k, objective=objective)
    res = optimize(prob, algo=algo, n_particles=n_particles, iters=iters, seed=seed, **kw)
    thresholds = prob.sorted_thresholds(res.best_x)
    out, labels = apply_thresholds(prob.image, thresholds)

    otsu_val = prob.otsu_score(thresholds)
    kapur_val = prob.kapur_score(thresholds)
    return {
        "image": out,
        "labels": labels,
        "params": {
            "thresholds": thresholds,
            "k": int(k),
            "objective": prob.objective,
            "algo": algo.lower(),
            **prob.decode(thresholds),
        },
        "fitness": float(res.best_fitness),
        "history": [float(v) for v in res.history],
        "runtime": float(res.runtime),
        "metrics": {
            "fitness": float(res.best_fitness),
            "otsu_variance": float(otsu_val),
            "kapur_entropy": float(kapur_val),
            "psnr": float(psnr(out, prob.image)),
            "ssim": float(ssim(out, prob.image)),
        },
    }


def run_baseline(image: np.ndarray, k: int = 2, objective: str = "otsu") -> dict:
    """Run scikit-image `threshold_multiotsu` baseline for k thresholds (k+1 classes)."""
    prob = SegmentationProblem(image, k=k, objective=objective)
    t0 = time.perf_counter()
    unique_vals = np.unique(prob.image)
    if len(unique_vals) <= k:
        thresholds = _normalize_thresholds(np.linspace(1, 254, k))
    else:
        raw_ts = threshold_multiotsu(prob.image, classes=int(k) + 1)
        thresholds = _normalize_thresholds(raw_ts)
    out, labels = apply_thresholds(prob.image, thresholds)
    runtime = time.perf_counter() - t0

    otsu_val = prob.otsu_score(thresholds)
    kapur_val = prob.kapur_score(thresholds)
    fit_val = otsu_val if prob.objective == "otsu" else kapur_val
    return {
        "image": out,
        "labels": labels,
        "params": {
            "thresholds": thresholds,
            "k": int(k),
            "objective": prob.objective,
            "method": "threshold_multiotsu",
            **prob.decode(thresholds),
        },
        "runtime": float(runtime),
        "metrics": {
            "fitness": float(fit_val),
            "otsu_variance": float(otsu_val),
            "kapur_entropy": float(kapur_val),
            "psnr": float(psnr(out, prob.image)),
            "ssim": float(ssim(out, prob.image)),
        },
    }


def _load_demo_image(name: str = "camera", size: tuple[int, int] = (256, 256)) -> np.ndarray:
    from skimage import data as skdata

    loaders = {
        "camera": skdata.camera,
        "coins": skdata.coins,
        "astronaut": skdata.astronaut,
        "moon": skdata.moon,
        "text": skdata.text,
    }
    if name not in loaders:
        raise ValueError(f"Unknown demo image '{name}'. Choose from {list(loaders)}")
    return prepare_grayscale(loaders[name](), size=size)


def main() -> None:
    ap = argparse.ArgumentParser(description="Module 4: Swarm multi-level image segmentation")
    ap.add_argument("--image", help="Path to input image")
    ap.add_argument("--demo", nargs="?", const="camera", help="Built-in skimage image (camera, coins, astronaut, moon, text)")
    ap.add_argument("--k", type=int, default=2, help="Number of thresholds (default: 2)")
    ap.add_argument("--objective", choices=["otsu", "kapur"], default="otsu")
    ap.add_argument("--algo", choices=["pso", "firefly", "both"], default="both")
    ap.add_argument("--particles", type=int, default=30)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.image:
        raw = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        img = prepare_grayscale(raw, size=(256, 256))
    else:
        img = _load_demo_image(args.demo or "camera", size=(256, 256))

    base = run_baseline(img, k=args.k, objective=args.objective)
    print(f"Baseline (multiotsu) | thresholds={base['params']['thresholds']} | metrics={base['metrics']} | time={base['runtime']:.4f}s")

    algos = ["pso", "firefly"] if args.algo == "both" else [args.algo]
    for algo in algos:
        res = run_swarm(
            img,
            k=args.k,
            objective=args.objective,
            algo=algo,
            seed=args.seed,
            n_particles=args.particles,
            iters=args.iters,
        )
        print(
            f"Swarm ({algo:7s})    | thresholds={res['params']['thresholds']} | "
            f"metrics={res['metrics']} | time={res['runtime']:.4f}s"
        )


if __name__ == "__main__":
    main()
