# backend/modules/eval_reg_defects.py
import os
import glob
import csv
import numpy as np
import cv2
from backend.modules import registration, defects


def _find_benchmark_images(num_images: int = 5):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif")
    found = []
    for root_dir in ("backend/tests/CBSD68", "data"):
        for ext in exts:
            found.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))
    # Deduplicate and sort deterministically
    unique_imgs = sorted(set(found))
    return unique_imgs[:num_images]


def _make_fallback_images(num_images: int = 5):
    """Deterministic structured test patterns if no dataset images are present on disk."""
    samples = []
    for idx in range(num_images):
        rng = np.random.default_rng(100 + idx)
        img = rng.integers(40, 80, size=(256, 256), dtype=np.uint8)
        cv2.rectangle(img, (30 + idx * 5, 30), (210, 210 - idx * 5), 180, 3)
        cv2.circle(img, (128, 128), 35 + idx * 4, 220, -1)
        for step in range(40, 220, 25):
            cv2.line(img, (step, 40), (step, 215), 140, 1)
        samples.append((f"synthetic_sample_{idx}.png", img))
    return samples


def run_benchmark(
    num_images: int = 5,
    num_runs: int = 30,
    out_csv: str = "experiments/results/registration_defects_30runs.csv",
):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    image_paths = _find_benchmark_images(num_images)

    if image_paths:
        dataset = [
            (os.path.basename(p), cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (256, 256)))
            for p in image_paths
        ]
        print(f"Loaded {len(dataset)} images from disk: {[name for name, _ in dataset]}")
    else:
        dataset = _make_fallback_images(num_images)
        print(f"No image files found on disk; using {len(dataset)} deterministic synthetic patterns.")

    gt_angle, gt_dx, gt_dy, gt_scale = 10.0, 8.0, -6.0, 0.96

    rows = []
    for img_name, ref in dataset:
        # Inject synthetic defect on test sample, then apply synthetic misalignment
        defective = ref.copy()
        gt_mask = np.zeros_like(ref)
        defective[110:135, 115:140] = np.clip(defective[110:135, 115:140].astype(int) + 90, 0, 255).astype(np.uint8)
        gt_mask[110:135, 115:140] = 255

        moving = registration.apply_synthetic_transform(defective, angle=gt_angle, dx=gt_dx, dy=gt_dy, scale=gt_scale)
        gt_mask_warped = registration.apply_synthetic_transform(gt_mask, angle=gt_angle, dx=gt_dx, dy=gt_dy, scale=gt_scale)

        base_reg = registration.run_baseline(moving, ref)
        base_def = defects.run_baseline(base_reg["image"], ref, valid_mask=base_reg["mask"], gt_mask=gt_mask_warped)

        for seed in range(num_runs):
            swarm_reg = registration.run_swarm(moving, ref, num_particles=25, iterations=40, seed=seed)
            swarm_def = defects.run_swarm(swarm_reg["image"], ref, valid_mask=swarm_reg["mask"], gt_mask=gt_mask_warped)

            p = swarm_reg["params"]
            rows.append({
                "image": img_name,
                "seed": seed,
                "pso_ncc": round(swarm_reg["metrics"]["ncc"], 4),
                "base_ncc": round(base_reg["metrics"]["ncc"], 4),
                "angle_err": round(abs(p["angle"] - gt_angle), 3),
                "dx_err": round(abs(p["dx"] - gt_dx), 3),
                "dy_err": round(abs(p["dy"] - gt_dy), 3),
                "scale_err": round(abs(p["scale"] - gt_scale), 4),
                "pso_reg_time": round(swarm_reg["runtime"], 4),
                "swarm_def_f1": swarm_def["metrics"].get("f1", 0.0),
                "base_def_f1": base_def["metrics"].get("f1", 0.0),
                "swarm_verdict": swarm_def["metrics"]["verdict"],
            })

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {out_csv}")
    print(f"Mean PSO NCC: {np.mean([r['pso_ncc'] for r in rows]):.4f} vs Baseline NCC: {np.mean([r['base_ncc'] for r in rows]):.4f}")
    print(f"Mean Defect F1 (Swarm): {np.mean([r['swarm_def_f1'] for r in rows]):.4f} vs Baseline F1: {np.mean([r['base_def_f1'] for r in rows]):.4f}")


if __name__ == "__main__":
    run_benchmark(num_images=5, num_runs=30)