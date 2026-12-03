"""Experiment runner for Module 7 (Background Removal): PSO vs Otsu vs GrabCut.

Evaluates:
  1. 5 standard images (256x256): coins, camera, astronaut, moon, cat
  2. 2 synthetic color foreground objects with exact ground-truth masks (measuring IoU & Dice)
  3. 30-run PSO benchmark (seeds 0..29) + Otsu & GrabCut baselines saved to CSV.

Usage (from repo root):
    python experiments/run_background.py
    python experiments/run_background.py --runs 30
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from skimage import data as skdata

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from modules.background import _prepare_input_image, run_baseline, run_swarm  # noqa: E402


def _make_synthetic_cases(size: int = 256) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Create color images with known ground-truth masks + small background speckles."""
    rng = np.random.default_rng(42)
    cases: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # Case 1: Bright circular object on noisy dark textured background
    bg1 = np.clip(rng.normal(45, 14, (size, size, 3)), 0, 255).astype(np.uint8)
    gt1 = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(gt1, (size // 2, size // 2), size // 4, 255, -1)
    fg1 = np.clip(rng.normal([205, 185, 160], 14, (size, size, 3)), 0, 255).astype(np.uint8)
    img1 = np.where(gt1[:, :, None] > 0, fg1, bg1).astype(np.uint8)
    for _ in range(25):
        y, x = int(rng.integers(4, size - 8)), int(rng.integers(4, size - 8))
        if gt1[y, x] == 0:
            img1[y : y + 3, x : x + 3] = 230
    cases["synth_circle"] = (img1, gt1)

    # Case 2: Multi-part foreground (ellipse + rectangle) on noisy dark background
    bg2 = np.clip(rng.normal(50, 15, (size, size, 3)), 0, 255).astype(np.uint8)
    gt2 = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(gt2, (size // 2 - 20, size // 2), (55, 38), 15, 0, 360, 255, -1)
    cv2.rectangle(gt2, (size // 2 + 10, size // 2 - 35), (size // 2 + 75, size // 2 + 40), 255, -1)
    fg2 = np.clip(rng.normal([190, 215, 180], 15, (size, size, 3)), 0, 255).astype(np.uint8)
    img2 = np.where(gt2[:, :, None] > 0, fg2, bg2).astype(np.uint8)
    for _ in range(30):
        y, x = int(rng.integers(4, size - 8)), int(rng.integers(4, size - 8))
        if gt2[y, x] == 0:
            img2[y : y + 3, x : x + 3] = 225
    cases["synth_shapes"] = (img2, gt2)
    return cases


def load_benchmark_images(size: tuple[int, int] = (256, 256)) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    items: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for name, fn in [
        ("coins", skdata.coins),
        ("camera", skdata.camera),
        ("astronaut", skdata.astronaut),
        ("moon", skdata.moon),
        ("cat", skdata.cat),
    ]:
        img = fn()
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        items[name] = (_prepare_input_image(img, size=size), None)

    for name, (img, gt) in _make_synthetic_cases(size=size[0]).items():
        items[name] = (img, gt)
    return items


def run_benchmark(
    runs: int = 30,
    n_particles: int = 16,
    iters: int = 25,
    out_dir: Path | None = None,
) -> list[dict]:
    out_dir = out_dir or (REPO_ROOT / "experiments" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_benchmark_images((256, 256))

    fieldnames = [
        "image",
        "method",
        "seed",
        "fitness",
        "between_class_variance",
        "num_components",
        "small_blob_count",
        "foreground_ratio",
        "iou",
        "dice",
        "runtime",
        "params",
    ]
    rows: list[dict] = []

    for img_name, (img, gt_mask) in dataset.items():
        for base_method in ("otsu", "grabcut"):
            base = run_baseline(img, method=base_method, gt_mask=gt_mask)
            m = base["metrics"]
            rows.append(
                {
                    "image": img_name,
                    "method": f"baseline_{base_method}",
                    "seed": -1,
                    "fitness": round(m["fitness"], 4),
                    "between_class_variance": round(m["between_class_variance"], 4),
                    "num_components": m["num_components"],
                    "small_blob_count": m["small_blob_count"],
                    "foreground_ratio": round(m["foreground_ratio"], 4),
                    "iou": round(m["iou"], 4) if "iou" in m else "",
                    "dice": round(m["dice"], 4) if "dice" in m else "",
                    "runtime": round(base["runtime"], 6),
                    "params": json.dumps(base["params"]),
                }
            )

        for seed in range(runs):
            sw = run_swarm(img, gt_mask=gt_mask, seed=seed, n_particles=n_particles, iters=iters)
            m = sw["metrics"]
            rows.append(
                {
                    "image": img_name,
                    "method": "pso",
                    "seed": seed,
                    "fitness": round(m["fitness"], 4),
                    "between_class_variance": round(m["between_class_variance"], 4),
                    "num_components": m["num_components"],
                    "small_blob_count": m["small_blob_count"],
                    "foreground_ratio": round(m["foreground_ratio"], 4),
                    "iou": round(m["iou"], 4) if "iou" in m else "",
                    "dice": round(m["dice"], 4) if "dice" in m else "",
                    "runtime": round(sw["runtime"], 6),
                    "params": json.dumps(sw["params"]),
                }
            )

    out_path = out_dir / f"background_pso_{runs}runs.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {runs}-run background removal benchmark to {out_path} ({len(rows)} rows)")

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)

    print("\nAggregate mean +/- std across all 7 images:")
    print(f"{'method':<18} {'fitness':<22} {'small_blobs':<16} {'iou (GT imgs)':<18} {'runtime(s)':<18}")
    for method, grp in sorted(groups.items()):
        fit_s = f"{np.mean([r['fitness'] for r in grp]):.2f} +/- {np.std([r['fitness'] for r in grp]):.2f}"
        blob_s = f"{np.mean([r['small_blob_count'] for r in grp]):.2f} +/- {np.std([r['small_blob_count'] for r in grp]):.2f}"
        ious = [r["iou"] for r in grp if r["iou"] != ""]
        iou_s = f"{np.mean(ious):.4f} +/- {np.std(ious):.4f}" if ious else "n/a"
        rt_s = f"{np.mean([r['runtime'] for r in grp]):.4f} +/- {np.std([r['runtime'] for r in grp]):.4f}"
        print(f"{method:<18} {fit_s:<22} {blob_s:<16} {iou_s:<18} {rt_s:<18}")

    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--particles", type=int, default=16)
    ap.add_argument("--iters", type=int, default=25)
    a = ap.parse_args()
    run_benchmark(runs=a.runs, n_particles=a.particles, iters=a.iters)
