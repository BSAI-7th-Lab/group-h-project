"""Experiments for modules 5 (ACO edges) and 6 (PSO-Harris corners). Run from backend/.

    python experiments/run_edges_corners.py                 # full: 30 runs
    python experiments/run_edges_corners.py --runs 3        # quick check

Edges:   BSDS500 subset (data/bsds_subset.txt), clean + Gaussian noise sigma 10/20/30,
         ACO (one row per seed) vs Canny and Sobel, scored against human ground truth.
Corners: data/standard/*.png + the BSDS500 subset, PSO-Harris (one row per seed)
         vs Harris, Shi-Tomasi and FAST, scored by repeatability.
Output:  experiments/results/edges.csv, corners.csv and a mean ± std summary printed.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules import corners, edges  # noqa: E402

RESULTS = "experiments/results"
SIGMAS = [0, 10, 20, 30]


def bsds_ids():
    with open("data/bsds_subset.txt") as f:
        return [line.strip() for line in f if line.strip()]


def add_noise(img, sigma, seed=42):
    if sigma == 0:
        return img
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def run_edges(runs):
    rows = []
    for i in bsds_ids():
        img = edges.prepare(cv2.imread(f"data/bsds/images/{i}.jpg", cv2.IMREAD_GRAYSCALE))
        gt = edges.load_bsds_gt(f"data/bsds/gt/{i}.mat", img.shape)
        for s in SIGMAS:
            noisy = add_noise(img, s)
            for seed in range(runs):
                r = edges.run_swarm(noisy, gt, seed=seed)
                rows.append({"image": i, "sigma": s, "method": "ACO", "seed": seed,
                             "runtime": r["runtime"], **r["metrics"]})
            for name, fn in [("Canny", edges.run_canny), ("Sobel", edges.run_sobel)]:
                r = fn(noisy, gt)
                rows.append({"image": i, "sigma": s, "method": name, "seed": -1,
                             "runtime": r["runtime"], **r["metrics"]})
        print(f"edges: {i} done")
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS}/edges.csv", index=False)
    summary = df.groupby(["sigma", "method"])[["f_measure", "fom", "precision", "recall", "runtime"]]
    print("\nEDGES (mean ± std over images and runs)")
    print(summary.agg(["mean", "std"]).round(3).to_string())


def run_corners(runs):
    paths = sorted(glob.glob("data/standard/*.png")) + [f"data/bsds/images/{i}.jpg" for i in bsds_ids()]
    rows = []
    for p in paths:
        img = corners.prepare(cv2.imread(p, cv2.IMREAD_GRAYSCALE))
        name = os.path.splitext(os.path.basename(p))[0]
        for seed in range(runs):
            r = corners.run_swarm(img, seed=seed)
            rows.append({"image": name, "method": "PSO-Harris", "seed": seed, "runtime": r["runtime"],
                         "fitness": r["fitness"], **r["metrics"], **r["params"]})
        b = corners.run_baseline(img)
        for method, res in [("Harris", b), ("Shi-Tomasi", b["shi_tomasi"]), ("FAST", b["fast"])]:
            rows.append({"image": name, "method": method, "seed": -1,
                         "runtime": res["runtime"], **res["metrics"]})
        print(f"corners: {name} done")
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS}/corners.csv", index=False)
    print("\nCORNERS (mean ± std)")
    print(df.groupby("method")[["repeatability", "corners", "runtime"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--only", choices=["edges", "corners"])
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    if a.only != "corners":
        run_edges(a.runs)
    if a.only != "edges":
        run_corners(a.runs)
