#!/usr/bin/env python3
"""
TASK 3 - IMAGE SHARPENING (PSO)             SwarmVision Inspector

What it does
  * Sharpens each image with an unsharp mask whose 3 parameters are tuned
    by Particle Swarm Optimization (PSO).
  * Compares against the classical baseline: standard unsharp mask
    (sigma=1.0, amount=1.0, threshold=0).
  * Runs PSO N independent times per image (default 30), reports mean +- std.

How it works
  Unsharp mask:  sharpened = image + amount * (image - blurred)
    radius    (Gaussian sigma) - size of the details that get boosted
    amount                     - strength of the boost
    threshold                  - differences smaller than this are ignored
                                 (this is what stops noise being amplified)

  Fitness (to MAXIMISE), as in the proposal "Laplacian variance without
  noise gain":
      F = log(LapVar_out / LapVar_in)                 <- reward sharpness
          - lam * max(0, noise_out/noise_in - 1)       <- punish noise gain
          - mu  * fraction_of_clipped_pixels           <- punish halos/overshoot
  Noise is estimated with Immerkaer's fast method (no reference needed).

  Colour images: only the L (lightness) channel in LAB is sharpened.

Run
  python task03_sharpening.py --input path/to/CBSD68 --output out_sharpening
  python task03_sharpening.py --input path/to/CBSD68 --max-images 5 --runs 30

Needs:  pip install numpy opencv-python matplotlib scikit-image
"""
import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
BOUNDS = [(0.5, 5.0),    # radius (sigma)
          (0.1, 3.0),    # amount
          (0.0, 20.0)]   # threshold (gray levels)
PARAM_NAMES = ["radius", "amount", "threshold"]
METRICS = ["fitness", "lap_var", "tenengrad", "noise", "psnr_vs_orig", "ssim_vs_orig", "clipped"]


# --------------------------------------------------------------------------
# 1. Generic PSO (maximises `fitness`)
# --------------------------------------------------------------------------
def pso(fitness, bounds, n_particles=20, iters=30, w_max=0.9, w_min=0.4,
        c1=1.5, c2=1.5, seed=None):
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    span = hi - lo
    dim = len(bounds)
    x = lo + rng.random((n_particles, dim)) * span
    v = (rng.random((n_particles, dim)) - 0.5) * span * 0.2
    fit = np.array([fitness(p) for p in x])
    pbest, pfit = x.copy(), fit.copy()
    gbest, gfit = pbest[pfit.argmax()].copy(), pfit.max()
    history = [gfit]
    vmax = 0.5 * span
    for t in range(iters):
        w = w_max - (w_max - w_min) * t / max(1, iters - 1)
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        v = np.clip(w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x), -vmax, vmax)
        x = np.clip(x + v, lo, hi)
        fit = np.array([fitness(p) for p in x])
        better = fit > pfit
        pbest[better], pfit[better] = x[better], fit[better]
        if pfit.max() > gfit:
            gfit, gbest = pfit.max(), pbest[pfit.argmax()].copy()
        history.append(gfit)
    return gbest, gfit, np.array(history)


# --------------------------------------------------------------------------
# 2. Sharpening + quality measures   (L is float32 in 0..255)
# --------------------------------------------------------------------------
def unsharp(L, radius, amount, threshold):
    """Returns (sharpened_unclipped, clipped_fraction)."""
    blur = cv2.GaussianBlur(L, (0, 0), radius)
    detail = L - blur
    detail = np.where(np.abs(detail) >= threshold, detail, 0.0)
    out = L + amount * detail
    clipped = float(np.mean((out < 0) | (out > 255)))
    return np.clip(out, 0, 255).astype(np.float32), clipped


def lap_var(L):
    return float(cv2.Laplacian(L, cv2.CV_32F).var())


def tenengrad(L):
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


_IMM = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def noise_sigma(L):
    """Immerkaer (1996) fast noise-level estimate."""
    h, w = L.shape
    conv = cv2.filter2D(L, cv2.CV_32F, _IMM)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2.0) / (6.0 * (h - 2) * (w - 2)) * np.abs(conv).sum())


class Scorer:
    """Pre-computes the 'before' values so fitness evaluations stay fast."""
    def __init__(self, L, lam=1.0, mu=5.0):
        self.L, self.lam, self.mu = L, lam, mu
        self.lap0 = lap_var(L) + 1e-6
        self.noise0 = noise_sigma(L) + 1e-6

    def fitness(self, params):
        out, clipped = unsharp(self.L, *params)
        gain = math.log((lap_var(out) + 1e-6) / self.lap0)
        noise_excess = max(0.0, noise_sigma(out) / self.noise0 - 1.0)
        return gain - self.lam * noise_excess - self.mu * clipped

    def report(self, out, clipped):
        lv, nz = lap_var(out), noise_sigma(out)
        gain = math.log((lv + 1e-6) / self.lap0)
        fit = gain - self.lam * max(0.0, nz / self.noise0 - 1.0) - self.mu * clipped
        return {"fitness": fit, "lap_var": lv, "tenengrad": tenengrad(out), "noise": nz,
                "psnr_vs_orig": float(cv2.PSNR(self.L, out, 255.0)) if not np.array_equal(self.L, out) else 99.0,
                "ssim_vs_orig": float(structural_similarity(self.L, out, data_range=255.0)),
                "clipped": clipped}


# --------------------------------------------------------------------------
# 3. Per-image pipeline
# --------------------------------------------------------------------------
def list_images(path, limit=None):
    p = Path(path)
    files = [p] if p.is_file() else sorted(
        f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)
    return files[:limit] if limit else files


def with_new_L(lab, L):
    out = lab.copy()
    out[..., 0] = np.clip(L + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def crop_center(img, size=160):
    h, w = img.shape[:2]
    y, x = max(0, h // 2 - size // 2), max(0, w // 2 - size // 2)
    return img[y:y + size, x:x + size]


def process_image(path, args, out_dir):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"  ! could not read {path}")
        return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32)
    sc = Scorer(L, args.lam, args.mu)

    result = {"Original": {k: (v, 0.0) for k, v in sc.report(L, 0.0).items()}}
    base_out, base_clip = unsharp(L, 1.0, 1.0, 0.0)           # standard unsharp mask
    result["Unsharp(std)"] = {k: (v, 0.0) for k, v in sc.report(base_out, base_clip).items()}

    runs = []
    t0 = time.time()
    for r in range(args.runs):
        runs.append(pso(sc.fitness, BOUNDS, args.particles, args.iters, seed=args.seed + r))
    elapsed = (time.time() - t0) / args.runs

    per_run = []
    for best, _, _ in runs:
        out, clipped = unsharp(L, *best)
        per_run.append(sc.report(out, clipped))
    result["PSO"] = {m: (float(np.mean([d[m] for d in per_run])),
                         float(np.std([d[m] for d in per_run]))) for m in METRICS}
    result["PSO"]["runtime_s"] = (elapsed, 0.0)

    best_i = int(np.argmax([r[1] for r in runs]))
    best_params = runs[best_i][0]
    pso_out, _ = unsharp(L, *best_params)
    stem = Path(path).stem
    cv2.imwrite(str(out_dir / f"{stem}_pso_sharpened.png"), with_new_L(lab, pso_out))

    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    items = [("Original", L), ("Standard unsharp", base_out), ("PSO (best run)", pso_out)]
    for j, (title, im) in enumerate(items):
        ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(title)
        ax[1, j].imshow(crop_center(im), cmap="gray", vmin=0, vmax=255)
        ax[1, j].set_title("zoom (centre crop)")
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}_comparison.png", dpi=110)
    plt.close(fig)

    H = np.array([r[2] for r in runs])
    fig, a = plt.subplots(figsize=(5, 3.5))
    m, s = H.mean(0), H.std(0)
    a.plot(m, label="mean of runs")
    a.fill_between(range(len(m)), m - s, m + s, alpha=0.25, label="± std")
    a.set_xlabel("iteration")
    a.set_ylabel("best fitness")
    a.set_title(f"PSO convergence ({args.runs} runs)")
    a.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}_convergence.png", dpi=110)
    plt.close(fig)

    result["best_params"] = dict(zip(PARAM_NAMES, [round(float(v), 3) for v in best_params]))
    return result


def main():
    ap = argparse.ArgumentParser(description="Task 3: PSO image sharpening")
    ap.add_argument("--input", required=True, help="image file or folder (e.g. CBSD68)")
    ap.add_argument("--output", default="out_sharpening")
    ap.add_argument("--max-images", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--particles", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--lam", type=float, default=1.0, help="noise-gain penalty weight")
    ap.add_argument("--mu", type=float, default=5.0, help="clipping/overshoot penalty weight")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = list_images(args.input, args.max_images)
    if not files:
        raise SystemExit("No images found in --input")
    print(f"Sharpening {len(files)} image(s), {args.runs} PSO runs each ...")

    rows, agg = [], {}
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}")
        res = process_image(f, args, out_dir)
        if res is None:
            continue
        params = res.pop("best_params")
        for method, md in res.items():
            row = {"image": f.name, "method": method}
            for m, (mu, sd) in md.items():
                row[f"{m}_mean"], row[f"{m}_std"] = round(mu, 4), round(sd, 4)
                agg.setdefault((method, m), []).append(mu)
            if method == "PSO":
                row["best_params"] = params
            rows.append(row)

    cols = ["image", "method"] + [f"{m}_{s}" for m in METRICS + ["runtime_s"] for s in ("mean", "std")] + ["best_params"]
    with open(out_dir / "sharpening_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)

    show = ["fitness", "lap_var", "noise", "psnr_vs_orig", "ssim_vs_orig"]
    print("\n=== Average over images ===  (lap_var up = sharper, noise down = better)")
    print(f"{'method':14s}" + "".join(f"{m:>15s}" for m in show))
    for method in ["Original", "Unsharp(std)", "PSO"]:
        print(f"{method:14s}" + "".join(f"{np.mean(agg[(method, m)]):15.3f}" for m in show))
    print(f"\nSaved images, plots and sharpening_results.csv in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
