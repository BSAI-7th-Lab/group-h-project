import time
import argparse
import numpy as np
import cv2
from backend.core.problem import Problem
from backend.modules.pso import particle_swarm_optimization


def build_similarity_matrix(angle_deg: float, dx: float, dy: float, scale: float, center: tuple) -> np.ndarray:
    """Builds a 2x3 similarity transform matrix (rotation + uniform scale around center, plus shift)."""
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0, 2] += dx
    M[1, 2] += dy
    return M


def warp_with_mask(image: np.ndarray, M: np.ndarray):
    """Warps image using affine matrix M and returns (warped_image, valid_overlap_mask)."""
    h, w = image.shape[:2]
    warped = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full((h, w), 255, dtype=np.uint8)
    mask = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return warped, mask


def normalized_cross_correlation(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray = None) -> float:
    """Computes Normalized Cross-Correlation (NCC) in [-1, 1] over overlapping pixels."""
    if mask is not None:
        if np.count_nonzero(mask) < 50:
            return -1.0
        a = img1[mask].astype(np.float64)
        b = img2[mask].astype(np.float64)
    else:
        a = img1.astype(np.float64).ravel()
        b = img2.astype(np.float64).ravel()

    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def _make_registration_objective(moving: np.ndarray, reference: np.ndarray):
    """Returns a fitness callable maximizing NCC over [angle, dx, dy, scale]."""
    h, w = reference.shape[:2]
    center = (w / 2.0, h / 2.0)

    def objective(x) -> float:
        angle, dx, dy, scale = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        M = build_similarity_matrix(angle, dx, dy, scale, center)
        warped, mask = warp_with_mask(moving, M)
        return normalized_cross_correlation(warped, reference, mask)

    return objective


def run_swarm(
    moving: np.ndarray,
    reference: np.ndarray,
    num_particles: int = 30,
    iterations: int = 50,
    seed: int = 42,
    coarse_to_fine: bool = True,
    **kw
) -> dict:
    """Coarse-to-fine PSO image registration against a golden reference."""
    t0 = time.time()
    h, w = reference.shape[:2]
    center = (w / 2.0, h / 2.0)
    max_shift = max(w, h) * 0.16
    wide_bounds = [(-30.0, 30.0), (-max_shift, max_shift), (-max_shift, max_shift), (0.85, 1.15)]

    objective = _make_registration_objective(moving, reference)

    if coarse_to_fine and iterations >= 10:
        coarse_iters = max(5, int(iterations * 0.6))
        fine_iters = max(5, iterations - coarse_iters)

        # Stage 1: Coarse search across full transform range
        prob_coarse = Problem(objective, wide_bounds)
        res_coarse = particle_swarm_optimization(
            problem=prob_coarse,
            num_particles=num_particles,
            iterations=coarse_iters,
            seed=seed,
        )

        # Stage 2: Fine search tightly centered around coarse winner
        ca, cdx, cdy, cs = res_coarse["best_position"]
        fine_bounds = [
            (max(-30.0, ca - 5.0), min(30.0, ca + 5.0)),
            (max(-max_shift, cdx - 6.0), min(max_shift, cdx + 6.0)),
            (max(-max_shift, cdy - 6.0), min(max_shift, cdy + 6.0)),
            (max(0.85, cs - 0.05), min(1.15, cs + 0.05)),
        ]
        prob_fine = Problem(objective, fine_bounds)
        fine_seed = None if seed is None else seed + 1000
        res = particle_swarm_optimization(
            problem=prob_fine,
            num_particles=num_particles,
            iterations=fine_iters,
            seed=fine_seed,
        )
        history = list(res_coarse["fitness_history"]) + list(res["fitness_history"])
    else:
        prob = Problem(objective, wide_bounds)
        res = particle_swarm_optimization(
            problem=prob,
            num_particles=num_particles,
            iterations=iterations,
            seed=seed,
        )
        history = list(res["fitness_history"])

    angle, dx, dy, scale = [float(v) for v in res["best_position"]]
    M = build_similarity_matrix(angle, dx, dy, scale, center)
    aligned, mask = warp_with_mask(moving, M)
    runtime = time.time() - t0
    mse = float(np.mean((aligned[mask].astype(float) - reference[mask].astype(float)) ** 2)) if np.any(mask) else 0.0

    return {
        "image": aligned,
        "mask": mask.astype(np.uint8) * 255,
        "matrix": M,
        "params": {"angle": angle, "dx": dx, "dy": dy, "scale": scale},
        "fitness": float(res["best_fitness"]),
        "history": history,
        "runtime": runtime,
        "metrics": {
            "ncc": normalized_cross_correlation(aligned, reference, mask),
            "mse": mse,
        },
    }


def run_baseline(moving: np.ndarray, reference: np.ndarray) -> dict:
    """Classical baseline: ORB feature matching + RANSAC partial affine estimation."""
    t0 = time.time()
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(moving, None)
    kp2, des2 = orb.detectAndCompute(reference, None)

    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    inliers = 0

    if des1 is not None and des2 is not None and len(kp1) >= 4 and len(kp2) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
        good = matches[: max(10, int(len(matches) * 0.5))]
        if len(good) >= 3:
            pts_mov = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_ref = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            est_M, inlier_mask = cv2.estimateAffinePartial2D(
                pts_mov, pts_ref, method=cv2.RANSAC, ransacReprojThreshold=3.0
            )
            if est_M is not None:
                M = est_M
                inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0

    aligned, mask = warp_with_mask(moving, M)
    runtime = time.time() - t0

    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = float(np.degrees(np.arctan2(-M[0, 1], M[0, 0])))
    dx, dy = float(M[0, 2]), float(M[1, 2])
    mse = float(np.mean((aligned[mask].astype(float) - reference[mask].astype(float)) ** 2)) if np.any(mask) else 0.0

    return {
        "image": aligned,
        "mask": mask.astype(np.uint8) * 255,
        "matrix": M,
        "params": {"angle": angle, "dx": dx, "dy": dy, "scale": scale, "inliers": inliers},
        "runtime": runtime,
        "metrics": {
            "ncc": normalized_cross_correlation(aligned, reference, mask),
            "mse": mse,
        },
    }


def apply_synthetic_transform(image: np.ndarray, angle=12.0, dx=10.0, dy=-8.0, scale=0.95) -> np.ndarray:
    """Generates a misaligned test image with a known ground-truth transform for evaluation."""
    h, w = image.shape[:2]
    M = build_similarity_matrix(angle, dx, dy, scale, (w / 2.0, h / 2.0))
    warped, _ = warp_with_mask(image, M)
    return warped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to misaligned test image")
    ap.add_argument("--ref", required=True, help="Path to golden reference image")
    a = ap.parse_args()

    img = cv2.resize(cv2.imread(a.image, cv2.IMREAD_GRAYSCALE), (256, 256))
    ref = cv2.resize(cv2.imread(a.ref, cv2.IMREAD_GRAYSCALE), (256, 256))
    print("Swarm:", run_swarm(img, ref, seed=0)["metrics"])
    print("Baseline:", run_baseline(img, ref)["metrics"])