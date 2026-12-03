"""Experiment runner for Module 4 (Segmentation): PSO vs Firefly vs Multi-Otsu baseline.

Runs:
  1. Multi-image comparison across 5 standard scikit-image images (256x256)
     for k = 2, 3, 4 and objectives = otsu, kapur.
  2. 30-run benchmark (seeds 0..29) for the main setting (k=3, Otsu & Kapur, PSO vs Firefly)
     saving CSVs under experiments/results/.

Usage (from repo root):
    python experiments/run_segment.py
    python experiments/run_segment.py --runs 30 --k 3
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from skimage import data as skdata

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from modules.segment import prepare_grayscale, run_baseline, run_swarm  # noqa: E402


STANDARD_IMAGES = {
    "camera": skdata.camera,
    "coins": skdata.coins,
    "astronaut": skdata.astronaut,
    "moon": skdata.moon,
    "text": skdata.text,
}


def load_standard_images(size: tuple[int, int] = (256, 256)) -> dict:
    return {name: prepare_grayscale(fn(), size=size) for name, fn in STANDARD_IMAGES.items()}


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    runs: int = 30,
    main_k: int = 3,
    n_particles: int = 25,
    iters: int = 40,
    out_dir: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    out_dir = out_dir or (REPO_ROOT / "experiments" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    images = load_standard_images((256, 256))

    # 1. Multi-k summary across all 5 images (k = 2, 3, 4; Otsu & Kapur; PSO, Firefly, Baseline)
    summary_fields = [
        "image",
        "k",
        "objective",
        "method",
        "seed",
        "fitness",
        "otsu_variance",
        "kapur_entropy",
        "psnr",
        "ssim",
        "runtime",
        "params",
    ]
    summary_rows: list[dict] = []
    for img_name, img in images.items():
        for k in (2, 3, 4):
            for objective in ("otsu", "kapur"):
                base = run_baseline(img, k=k, objective=objective)
                summary_rows.append(
                    {
                        "image": img_name,
                        "k": k,
                        "objective": objective,
                        "method": "multiotsu_baseline",
                        "seed": -1,
                        "fitness": round(base["metrics"]["fitness"], 6),
                        "otsu_variance": round(base["metrics"]["otsu_variance"], 6),
                        "kapur_entropy": round(base["metrics"]["kapur_entropy"], 6),
                        "psnr": round(base["metrics"]["psnr"], 4),
                        "ssim": round(base["metrics"]["ssim"], 6),
                        "runtime": round(base["runtime"], 6),
                        "params": json.dumps(base["params"]["thresholds"]),
                    }
                )
                for algo in ("pso", "firefly"):
                    res = run_swarm(
                        img,
                        k=k,
                        objective=objective,
                        algo=algo,
                        seed=0,
                        n_particles=n_particles,
                        iters=iters,
                    )
                    summary_rows.append(
                        {
                            "image": img_name,
                            "k": k,
                            "objective": objective,
                            "method": algo,
                            "seed": 0,
                            "fitness": round(res["fitness"], 6),
                            "otsu_variance": round(res["metrics"]["otsu_variance"], 6),
                            "kapur_entropy": round(res["metrics"]["kapur_entropy"], 6),
                            "psnr": round(res["metrics"]["psnr"], 4),
                            "ssim": round(res["metrics"]["ssim"], 6),
                            "runtime": round(res["runtime"], 6),
                            "params": json.dumps(res["params"]["thresholds"]),
                        }
                    )

    summary_path = out_dir / "segment_multi_k_comparison.csv"
    _write_csv(summary_path, summary_rows, summary_fields)

    # 2. 30-run benchmark (seeds 0..runs-1) for main setting (k = main_k)
    run_fields = [
        "image",
        "k",
        "objective",
        "algo",
        "seed",
        "fitness",
        "otsu_variance",
        "kapur_entropy",
        "psnr",
        "ssim",
        "runtime",
        "params",
    ]
    run_rows: list[dict] = []
    for img_name, img in images.items():
        for objective in ("otsu", "kapur"):
            base = run_baseline(img, k=main_k, objective=objective)
            run_rows.append(
                {
                    "image": img_name,
                    "k": main_k,
                    "objective": objective,
                    "algo": "baseline_multiotsu",
                    "seed": -1,
                    "fitness": round(base["metrics"]["fitness"], 6),
                    "otsu_variance": round(base["metrics"]["otsu_variance"], 6),
                    "kapur_entropy": round(base["metrics"]["kapur_entropy"], 6),
                    "psnr": round(base["metrics"]["psnr"], 4),
                    "ssim": round(base["metrics"]["ssim"], 6),
                    "runtime": round(base["runtime"], 6),
                    "params": json.dumps(base["params"]["thresholds"]),
                }
            )
            for algo in ("pso", "firefly"):
                for seed in range(runs):
                    res = run_swarm(
                        img,
                        k=main_k,
                        objective=objective,
                        algo=algo,
                        seed=seed,
                        n_particles=n_particles,
                        iters=iters,
                    )
                    run_rows.append(
                        {
                            "image": img_name,
                            "k": main_k,
                            "objective": objective,
                            "algo": algo,
                            "seed": seed,
                            "fitness": round(res["fitness"], 6),
                            "otsu_variance": round(res["metrics"]["otsu_variance"], 6),
                            "kapur_entropy": round(res["metrics"]["kapur_entropy"], 6),
                            "psnr": round(res["metrics"]["psnr"], 4),
                            "ssim": round(res["metrics"]["ssim"], 6),
                            "runtime": round(res["runtime"], 6),
                            "params": json.dumps(res["params"]["thresholds"]),
                        }
                    )

    runs_path = out_dir / f"segment_k{main_k}_{runs}runs.csv"
    _write_csv(runs_path, run_rows, run_fields)

    print(f"Saved multi-k comparison to {summary_path} ({len(summary_rows)} rows)")
    print(f"Saved {runs}-run benchmark to {runs_path} ({len(run_rows)} rows)")

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in run_rows:
        groups[(row["objective"], row["algo"])].append(row)

    print("\nAggregate mean +/- std across 5 images:")
    print(f"{'objective':<10} {'algo':<20} {'fitness':<22} {'psnr':<18} {'ssim':<18} {'runtime(s)':<18}")
    for (obj, algo), grp in sorted(groups.items()):
        fmt = lambda key: f"{np.mean([r[key] for r in grp]):.4f} +/- {np.std([r[key] for r in grp]):.4f}"
        print(f"{obj:<10} {algo:<20} {fmt('fitness'):<22} {fmt('psnr'):<18} {fmt('ssim'):<18} {fmt('runtime'):<18}")

    return summary_rows, run_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--particles", type=int, default=25)
    ap.add_argument("--iters", type=int, default=40)
    a = ap.parse_args()
    run_benchmark(runs=a.runs, main_k=a.k, n_particles=a.particles, iters=a.iters)
