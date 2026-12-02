"""Module 6 - Corner detection: PSO-tuned Harris (Sadia).

Swarm optimises (PSO, backend/modules/pso.py): Harris k in [0.04, 0.15], response-threshold ratio in [0.001, 0.1],
                  blockSize in [2, 7] (integer).
Fitness         : repeatability between the image and a rotated + noisy copy, mixed with the
                  normalised response strength of the detected corners.
Baselines       : Harris default, Shi-Tomasi, FAST.

Run from the repo root:  python -m backend.modules.corners --image img.png [--seed 0]
"""
import time
import argparse
import numpy as np
import cv2

from backend.modules.pso import particle_swarm_optimization

MAX_CORNERS = 300   # keep only the strongest: stops "more corners = easier to match" cheating
MIN_CORNERS = 20    # fewer than this -> fitness 0 (degenerate solution)
TOL = 2.0           # matching tolerance in pixels
W_REP, W_STR = 0.7, 0.3


def _to_gray_256(img, size=256):
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def make_transformed(gray, angle=15.0, sigma=10.0, seed=42):
    """Rotated + noisy copy used to measure repeatability. Returns (copy, 2x3 matrix)."""
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rot = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(seed)
    noisy = np.clip(rot.astype(float) + rng.normal(0, sigma, rot.shape), 0, 255).astype(np.uint8)
    return noisy, M


def harris_corners(gray, k, ratio, block, max_corners=MAX_CORNERS):
    """Harris response -> thresholded local maxima. Returns (points Nx2 as (x, y), strengths)."""
    R = cv2.cornerHarris(np.float32(gray), int(block), 3, float(k))
    rmax = float(R.max())
    if rmax <= 0:
        return np.zeros((0, 2)), np.zeros(0)
    peaks = (R == cv2.dilate(R, np.ones((3, 3), np.uint8))) & (R > ratio * rmax)
    ys, xs = np.nonzero(peaks)
    s = R[ys, xs]
    order = np.argsort(-s)[:max_corners]
    return np.stack([xs[order], ys[order]], 1).astype(float), s[order] / rmax


def repeatability(p1, p2, M, shape, tol=TOL):
    """Fraction of corners of image 1 (mapped through M) that have a corner of image 2 within tol.

    Only corners that stay inside the frame after the transform count; normalised by the
    smaller of the two corner counts (standard definition)."""
    if len(p1) == 0 or len(p2) == 0:
        return 0.0
    h, w = shape
    q = p1 @ M[:, :2].T + M[:, 2]
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    q = q[inside]
    if len(q) == 0:
        return 0.0
    dist = np.linalg.norm(q[:, None, :] - p2[None, :, :], axis=2)
    nearest, d = dist.argmin(1), dist.min(1)
    matched = len(np.unique(nearest[d <= tol]))  # one match per corner of image 2 -> never > 1
    return float(matched / max(1, min(len(q), len(p2))))


class CornerProblem:
    """Search space + fitness for PSO: x = [k, ratio, blockSize]; higher fitness = better."""
    bounds = [(0.04, 0.15), (0.001, 0.1), (2, 7)]
    names = ["k", "ratio", "blockSize"]

    def __init__(self, gray, angle=15.0, sigma=10.0, seed=42):
        self.gray = gray
        self.copy, self.M = make_transformed(gray, angle, sigma, seed)

    def decode(self, x):
        """Clip to the bounds and round blockSize to an integer."""
        x = np.clip(np.asarray(x, float), [b[0] for b in self.bounds], [b[1] for b in self.bounds])
        return float(x[0]), float(x[1]), int(round(x[2]))

    def evaluate(self, x):
        k, ratio, block = self.decode(x)
        p1, s1 = harris_corners(self.gray, k, ratio, block)
        p2, _ = harris_corners(self.copy, k, ratio, block)
        rep = repeatability(p1, p2, self.M, self.gray.shape)
        strength = float(np.mean(np.sqrt(s1))) if len(s1) else 0.0  # sqrt: raw ratios are tiny
        return rep, strength, len(p1)

    def fitness(self, x):
        rep, strength, n = self.evaluate(x)
        if n < MIN_CORNERS:
            return 0.0
        return W_REP * rep + W_STR * strength


def _overlay(gray, pts):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), -1)
    return out


def _metrics(prob, pts, p2):
    return {"repeatability": repeatability(pts, p2, prob.M, prob.gray.shape),
            "corner_count": int(len(pts))}


def run_swarm(image, seed=42, num_particles=10, iterations=20, **kw) -> dict:
    gray = _to_gray_256(image)
    prob = CornerProblem(gray)
    t0 = time.time()
    res = particle_swarm_optimization(prob.fitness, prob.bounds, num_particles=num_particles,
                                      iterations=iterations, seed=seed, **kw)
    k, ratio, block = prob.decode(res["best_position"])
    pts, _ = harris_corners(gray, k, ratio, block)
    p2, _ = harris_corners(prob.copy, k, ratio, block)
    return {"image": _overlay(gray, pts), "points": pts,
            "params": {"k": k, "ratio": ratio, "blockSize": block},
            "fitness": res["best_fitness"], "history": res["fitness_history"],
            "runtime": time.time() - t0, "metrics": _metrics(prob, pts, p2)}


def _fast(gray, thr=20, max_corners=MAX_CORNERS):
    kp = cv2.FastFeatureDetector_create(threshold=thr, nonmaxSuppression=True).detect(gray, None)
    kp = sorted(kp, key=lambda p: -p.response)[:max_corners]
    return np.array([p.pt for p in kp], float).reshape(-1, 2)


def _shi_tomasi(gray, max_corners=MAX_CORNERS):
    c = cv2.goodFeaturesToTrack(gray, max_corners, 0.01, 5)
    return np.zeros((0, 2)) if c is None else c.reshape(-1, 2).astype(float)


def run_baseline(image, **kw) -> dict:
    """Harris default is the primary baseline; Shi-Tomasi and FAST are returned under 'all'."""
    gray = _to_gray_256(image)
    prob = CornerProblem(gray)
    dets = {"harris_default": (lambda g: harris_corners(g, 0.04, 0.01, 3)[0], {"k": 0.04, "ratio": 0.01, "blockSize": 3}),
            "shi_tomasi": (_shi_tomasi, {"qualityLevel": 0.01, "minDistance": 5}),
            "fast": (_fast, {"threshold": 20})}
    out = {}
    for name, (fn, params) in dets.items():
        t0 = time.time()
        pts = fn(gray)
        rt = time.time() - t0
        out[name] = {"image": _overlay(gray, pts), "params": params, "runtime": rt,
                     "metrics": _metrics(prob, pts, fn(prob.copy))}
    main = dict(out["harris_default"])
    main["all"] = out
    return main


if __name__ == "__main__":  # python -m backend.modules.corners --image ... --algo pso
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="input image (default: skimage cameraman)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"cannot read {a.image}")
    else:
        from skimage import data
        img = data.camera()
    sw, bl = run_swarm(img, seed=a.seed), run_baseline(img)
    print(f"{'PSO':15}", sw["params"], {k: round(v, 3) for k, v in sw["metrics"].items()},
          f"fitness={sw['fitness']:.3f} runtime={sw['runtime']:.2f}s")
    for n, r in bl["all"].items():
        print(f"{n:15}", r["params"], {k: round(v, 3) for k, v in r["metrics"].items()},
              f"runtime={r['runtime']:.4f}s")
