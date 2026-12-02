#!/usr/bin/env python3
"""
TASK 1 - IMAGE ENHANCEMENT (PSO)            SwarmVision Inspector
=====================================================================
What it does
  * Enhances the contrast of each image with a 5-parameter transform whose
    parameters are tuned by Particle Swarm Optimization (PSO).
  * Compares against the classical baselines: Histogram Equalization (HE)
    and CLAHE.
  * Runs PSO N independent times per image (default 30) and reports
    mean +- std, as the proposal requires.

How it works (read this once, it explains everything)
  1. Colour images are converted to LAB. Only the L (lightness) channel is
     enhanced, so colours do not shift.
  2. The transform has 5 parameters:
        gamma   - brightens / darkens mid-tones
        p_low   - percentile clipped at the dark end   (contrast stretch)
        p_high  - percentile clipped at the bright end (contrast stretch)
        gain    - steepness of an S-curve (sigmoid)
        mix     - how much S-curve vs plain gamma curve to use (0..1)
  3. Fitness (to MAXIMISE) = log(log(sum of edge intensity))
                              * (number of edge pixels / total pixels)
                              * entropy
     This is the standard edge-intensity / edge-count / entropy fitness from
     the proposal. A small penalty is subtracted when too many pixels are
     saturated (pure black/white), because otherwise PSO "cheats" by
     blowing out contrast.
  4. PSO proposes parameter sets, we score them, and keep the best.

Run
  python task01_enhancement.py --input path/to/CBSD68 --output out_enhancement
  python task01_enhancement.py --input path/to/CBSD68 --max-images 5 --runs 30

Needs:  pip install numpy opencv-python matplotlib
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

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
METRICS = ["fitness", "entropy", "edge_count", "edge_intensity", "contrast"]
BOUNDS = [(0.4, 2.5),    # gamma
          (0.0, 5.0),    # p_low  (percentile)
          (95.0, 100.0),  # p_high (percentile)
          (1.0, 12.0),   # sigmoid gain
          (0.0, 1.0)]    # mix
PARAM_NAMES = ["gamma", "p_low", "p_high", "gain", "mix"]


# --------------------------------------------------------------------------
# 1. Generic PSO (maximises `fitness`)
# --------------------------------------------------------------------------
def pso(fitness, bounds, n_particles=20, iters=30, w_max=0.9, w_min=0.4,
        c1=1.5, c2=1.5, seed=None):
    """Standard PSO with linearly decreasing inertia weight.
    v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x);  x = x + v
    Returns (best_params, best_fitness, convergence_history)."""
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
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -vmax, vmax)
        x = np.clip(x + v, lo, hi)
        fit = np.array([fitness(p) for p in x])
        better = fit > pfit
        pbest[better], pfit[better] = x[better], fit[better]
        if pfit.max() > gfit:
            gfit, gbest = pfit.max(), pbest[pfit.argmax()].copy()
        history.append(gfit)
    return gbest, gfit, np.array(history)


# --------------------------------------------------------------------------
# 2. Enhancement transform + metrics
# --------------------------------------------------------------------------
def enhance_transform(L, params):
    """L: float32 image in [0,1]. Returns enhanced float32 in [0,1]."""
    gamma, p_low, p_high, gain, mix = params
    lo, hi = np.percentile(L, [p_low, p_high])
    if hi - lo < 1e-3:
        return L.copy()
    s = np.clip((L - lo) / (hi - lo), 0, 1)          # contrast stretch
    g = s ** gamma                                    # gamma curve
    sig = 1.0 / (1.0 + np.exp(-gain * (g - 0.5)))     # S-curve ...
    s0 = 1.0 / (1.0 + math.exp(gain * 0.5))
    s1 = 1.0 / (1.0 + math.exp(-gain * 0.5))
    sig = (sig - s0) / (s1 - s0)                      # ... rescaled to [0,1]
    return np.clip((1 - mix) * g + mix * sig, 0, 1).astype(np.float32)


def entropy(u8):
    p = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    p /= p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def edge_stats(u8):
    """Sobel magnitude, Otsu-thresholded -> (edge pixel count, edge intensity sum)."""
    gx = cv2.Sobel(u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(u8, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    t, _ = cv2.threshold(np.clip(mag, 0, 255).astype(np.uint8), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = mag > t
    return int(edges.sum()), float(mag[edges].sum())


def metrics(img01):
    """All numbers we report for one enhanced (or baseline) luminance image."""
    u8 = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    n_edges, e_sum = edge_stats(u8)
    h = entropy(u8)
    e_term = math.log(math.log(e_sum + math.e))       # >= 0 always
    fit = e_term * (n_edges / u8.size) * h
    saturated = float(np.mean((u8 <= 2) | (u8 >= 253)))
    fit *= max(0.0, 1.0 - 2.0 * max(0.0, saturated - 0.05))  # anti-cheating penalty
    return {"fitness": fit, "entropy": h, "edge_count": n_edges,
            "edge_intensity": e_sum, "contrast": float(u8.std())}


# --------------------------------------------------------------------------
# 3. Helpers
# --------------------------------------------------------------------------
def list_images(path, limit=None):
    p = Path(path)
    files = [p] if p.is_file() else sorted(
        f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)
    return files[:limit] if limit else files


def with_new_L(lab, L01):
    out = lab.copy()
    out[..., 0] = np.clip(L01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def process_image(path, args, out_dir):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"  ! could not read {path}")
        return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L_u8 = lab[..., 0]
    L01 = L_u8.astype(np.float32) / 255.0

    # ---- baselines ----
    he = cv2.equalizeHist(L_u8).astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L_u8).astype(np.float32) / 255.0
    base = {"Original": L01, "HistEq": he, "CLAHE": clahe}
    result = {k: {m: (v, 0.0) for m, v in metrics(img).items()} for k, img in base.items()}

    # ---- PSO, N independent runs ----
    fit_fn = lambda p: metrics(enhance_transform(L01, p))["fitness"]
    runs = []
    t0 = time.time()
    for r in range(args.runs):
        best, bfit, hist = pso(fit_fn, BOUNDS, args.particles, args.iters, seed=args.seed + r)
        runs.append((best, bfit, hist))
    elapsed = (time.time() - t0) / args.runs

    per_run = [metrics(enhance_transform(L01, b)) for b, _, _ in runs]
    result["PSO"] = {m: (float(np.mean([d[m] for d in per_run])),
                         float(np.std([d[m] for d in per_run]))) for m in METRICS}
    result["PSO"]["runtime_s"] = (elapsed, 0.0)

    # ---- save pictures ----
    best_idx = int(np.argmax([r[1] for r in runs]))
    best_params = runs[best_idx][0]
    pso_img = enhance_transform(L01, best_params)
    stem = Path(path).stem
    cv2.imwrite(str(out_dir / f"{stem}_pso_enhanced.png"), with_new_L(lab, pso_img))

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, (title, im) in zip(ax, [("Original", L01), ("Hist. Eq.", he),
                                   ("CLAHE", clahe), ("PSO (best run)", pso_img)]):
        a.imshow(im, cmap="gray", vmin=0, vmax=1)
        a.set_title(title)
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

    result["best_params"] = dict(zip(PARAM_NAMES, [round(float(v), 4) for v in best_params]))
    return result


def main():
    ap = argparse.ArgumentParser(description="Task 1: PSO image enhancement")
    ap.add_argument("--input", required=True, help="image file or folder (e.g. CBSD68)")
    ap.add_argument("--output", default="out_enhancement")
    ap.add_argument("--max-images", type=int, default=5,
                    help="how many images to process (30 runs x each is slow; raise later)")
    ap.add_argument("--runs", type=int, default=30, help="independent PSO runs per image")
    ap.add_argument("--particles", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = list_images(args.input, args.max_images)
    if not files:
        raise SystemExit("No images found in --input")
    print(f"Enhancing {len(files)} image(s), {args.runs} PSO runs each ...")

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
    with open(out_dir / "enhancement_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)

    print("\n=== Average over images (higher is better for all) ===")
    print(f"{'method':10s}" + "".join(f"{m:>16s}" for m in METRICS))
    for method in ["Original", "HistEq", "CLAHE", "PSO"]:
        print(f"{method:10s}" + "".join(f"{np.mean(agg[(method, m)]):16.3f}" for m in METRICS))
    print(f"\nSaved images, plots and enhancement_results.csv in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
