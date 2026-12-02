"""Module 6 - Corner detection with PSO-tuned Harris.

Swarm:     PSO tunes Harris k, threshold ratio and blockSize.
Fitness:   repeatability between the image and a rotated + noisy copy (known transform),
           scaled down when too few corners are found (so "1 perfect corner" can't win).
Baselines: Harris (OpenCV defaults), Shi-Tomasi, FAST.

Run from the backend/ folder:
    python -m modules.corners --image data/standard/camera.png
    python -m modules.corners --demo
"""
import argparse
import time

import cv2
import numpy as np

try:  # shared swarm engine (Amna's core/problem.py + core/__init__.py)
    from core import optimize
    from core.problem import Problem
except ImportError:  # fallback so this module works before the engine is merged
    from dataclasses import dataclass, field

    class Problem:
        def __init__(self, bounds, names=None, integer=None):
            self.bounds = np.array(bounds, dtype=float)
            self.dim = len(bounds)
            self.names = names or [f"x{i}" for i in range(self.dim)]
            self.integer = integer or []

        def clip(self, x):
            x = np.clip(np.array(x, float), self.bounds[:, 0], self.bounds[:, 1])
            for i in self.integer:
                x[i] = round(x[i])
            return x

        def decode(self, x):
            return dict(zip(self.names, self.clip(x).tolist()))

    @dataclass
    class _Result:
        best_x: list
        best_params: dict
        best_fitness: float
        history: list = field(default_factory=list)
        runtime: float = 0.0
        algo: str = "pso_fallback"

    def optimize(problem, algo="pso", n_particles=20, iters=30, seed=None, w=0.7, c1=1.5, c2=1.5, **_):
        """Minimal global-best PSO used only until the shared engine is in the repo."""
        t0 = time.time()
        rng = np.random.default_rng(seed)
        lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
        x = rng.uniform(lo, hi, (n_particles, problem.dim))
        v = np.zeros_like(x)
        fit = np.array([problem.fitness(p) for p in x])
        pb, pbf = x.copy(), fit.copy()
        g = int(np.argmax(pbf))
        hist = [float(pbf[g])]
        for _ in range(iters):
            r1, r2 = rng.random(x.shape), rng.random(x.shape)
            v = w * v + c1 * r1 * (pb - x) + c2 * r2 * (pb[g] - x)
            x = np.clip(x + v, lo, hi)
            fit = np.array([problem.fitness(p) for p in x])
            better = fit > pbf
            pb[better], pbf[better] = x[better], fit[better]
            g = int(np.argmax(pbf))
            hist.append(float(pbf[g]))
        best = problem.clip(pb[g])
        return _Result(best.tolist(), problem.decode(best), float(pbf[g]), hist, time.time() - t0)

WORK_SIZE = 256
MATCH_TOL = 3.0        # pixels: a corner is "repeated" if found within this distance
TARGET_CORNERS = 50    # below this many corners the fitness is scaled down
MAX_CORNERS = 500      # keep only the strongest corners


# ---------- helpers ----------

def prepare(image, size=WORK_SIZE):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = image.shape
    s = size / max(h, w)
    if s < 1:  # only shrink big images, never enlarge
        image = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return image.astype(np.uint8)


def make_transformed(image, angle=15.0, noise_sigma=5.0, seed=0):
    """Rotated + noisy copy of the image and the 2x3 affine matrix that maps points."""
    h, w = image.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    warped = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(seed)
    warped = np.clip(warped + rng.normal(0, noise_sigma, warped.shape), 0, 255).astype(np.uint8)
    return warped, M


def harris_points(image, k, thr_ratio, block_size):
    """Harris corners with non-max suppression. Returns (N, 2) array of (x, y)."""
    resp = cv2.cornerHarris(np.float32(image), int(block_size), 3, float(k))
    if resp.max() <= 0:
        return np.empty((0, 2))
    local_max = resp == cv2.dilate(resp, np.ones((5, 5), np.uint8))
    mask = local_max & (resp > thr_ratio * resp.max())
    ys, xs = np.nonzero(mask)
    if len(xs) > MAX_CORNERS:
        keep = np.argsort(resp[ys, xs])[::-1][:MAX_CORNERS]
        ys, xs = ys[keep], xs[keep]
    return np.stack([xs, ys], axis=1).astype(float)


def repeatability(pts1, pts2, M, shape, tol=MATCH_TOL):
    """Share of corners from image 1 found again in image 2 after mapping by M.
    Only corners that land inside image 2 are counted."""
    if len(pts1) == 0 or len(pts2) == 0:
        return 0.0
    h, w = shape
    mapped = np.hstack([pts1, np.ones((len(pts1), 1))]) @ M.T
    inside = (mapped[:, 0] >= 0) & (mapped[:, 0] < w) & (mapped[:, 1] >= 0) & (mapped[:, 1] < h)
    mapped = mapped[inside]
    if len(mapped) == 0:
        return 0.0
    d = np.linalg.norm(mapped[:, None, :] - pts2[None, :, :], axis=2)
    close = d <= tol
    # count matches on both sides so one corner can't be matched many times (keeps result <= 1)
    matched = min(close.any(axis=1).sum(), close.any(axis=0).sum())
    return float(matched / min(len(mapped), len(pts2)))


def _metrics(pts1, pts2, M, shape):
    return {"corners": int(len(pts1)), "repeatability": repeatability(pts1, pts2, M, shape)}


def draw(image, pts, color=(0, 0, 255)):
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for x, y in pts.astype(int):
        cv2.circle(out, (int(x), int(y)), 3, color, 1)
    return out


# ---------- swarm problem ----------

class CornerProblem(Problem):
    """Parameters: Harris k, threshold ratio (of max response), blockSize."""

    def __init__(self, image, angle=15.0, noise_sigma=5.0, seed=0):
        super().__init__(bounds=[(0.04, 0.15), (0.001, 0.1), (2, 7)],
                         names=["k", "thr_ratio", "block_size"], integer=[2])
        self.image = image
        self.warped, self.M = make_transformed(image, angle, noise_sigma, seed)

    def detect(self, x, img=None):
        k, thr, bs = self.clip(x)
        return harris_points(self.image if img is None else img, k, thr, bs)

    def fitness(self, x):
        p1 = self.detect(x)
        p2 = self.detect(x, self.warped)
        rep = repeatability(p1, p2, self.M, self.image.shape)
        count_factor = min(1.0, len(p1) / TARGET_CORNERS)
        return rep * count_factor


def run_swarm(image, algo="pso", seed=None, n_particles=20, iters=30, **kw) -> dict:
    img = prepare(image)
    prob = CornerProblem(img, seed=0 if seed is None else seed)
    res = optimize(prob, algo=algo, n_particles=n_particles, iters=iters, seed=seed, **kw)
    pts = prob.detect(res.best_x)
    pts2 = prob.detect(res.best_x, prob.warped)
    return {"image": draw(img, pts), "points": pts, "params": res.best_params,
            "fitness": res.best_fitness, "history": res.history, "runtime": res.runtime,
            "metrics": _metrics(pts, pts2, prob.M, img.shape)}


# ---------- baselines ----------

def _shi_tomasi(img):
    c = cv2.goodFeaturesToTrack(img, maxCorners=200, qualityLevel=0.01, minDistance=5)
    return np.empty((0, 2)) if c is None else c.reshape(-1, 2)


def _fast(img):
    kps = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True).detect(img)
    return np.array([kp.pt for kp in kps]) if kps else np.empty((0, 2))


def run_baseline(image, seed=0) -> dict:
    """Harris with OpenCV defaults (main baseline); Shi-Tomasi and FAST alongside."""
    img = prepare(image)
    warped, M = make_transformed(img, seed=seed)
    out = {}
    for name, fn in [("harris", lambda im: harris_points(im, 0.04, 0.01, 2)),
                     ("shi_tomasi", _shi_tomasi), ("fast", _fast)]:
        t = time.time()
        p1, p2 = fn(img), fn(warped)
        out[name] = {"image": draw(img, p1), "points": p1, "runtime": time.time() - t,
                     "metrics": _metrics(p1, p2, M, img.shape)}
    main = out.pop("harris")
    main["params"] = {"k": 0.04, "thr_ratio": 0.01, "block_size": 2}
    main.update(out)
    return main


# ---------- command line ----------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PSO-tuned Harris vs Harris/Shi-Tomasi/FAST")
    ap.add_argument("--image")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--algo", default="pso")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save")
    a = ap.parse_args()

    if a.demo or not a.image:
        from skimage import data
        img = prepare(data.camera())
    else:
        img = prepare(cv2.imread(a.image, cv2.IMREAD_GRAYSCALE))

    sw = run_swarm(img, algo=a.algo, seed=a.seed)
    bl = run_baseline(img)
    print(f"PSO-Harris  params {sw['params']}  {sw['metrics']}  {sw['runtime']:.2f}s")
    print(f"Harris      {bl['metrics']}")
    print(f"Shi-Tomasi  {bl['shi_tomasi']['metrics']}")
    print(f"FAST        {bl['fast']['metrics']}")
    if a.save:
        import os
        os.makedirs(a.save, exist_ok=True)
        cv2.imwrite(f"{a.save}/corners_pso.png", sw["image"])
        cv2.imwrite(f"{a.save}/corners_harris.png", bl["image"])
