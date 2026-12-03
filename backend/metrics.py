"""Shared evaluation metrics for SwarmVision Inspector."""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ===== Base metrics =====

def psnr(image: np.ndarray, reference: np.ndarray, data_range: int = 255) -> float:
    """Peak Signal-to-Noise Ratio (dB) between two images."""
    img = np.asarray(image, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if np.array_equal(img, ref):
        return float("inf")
    return float(peak_signal_noise_ratio(ref, img, data_range=data_range))


def ssim(image: np.ndarray, reference: np.ndarray, data_range: int = 255) -> float:
    """Structural Similarity Index (SSIM) between two images."""
    img = np.asarray(image)
    ref = np.asarray(reference)
    min_dim = min(img.shape[:2])
    win_size = min(7, min_dim if min_dim % 2 == 1 else max(3, min_dim - 1))
    channel_axis = -1 if img.ndim == 3 else None
    return float(
        structural_similarity(
            ref,
            img,
            data_range=data_range,
            win_size=win_size,
            channel_axis=channel_axis,
        )
    )

# ===== end base metrics =====


# ===== Segmentation & Background metrics (Saim) =====

def _to_bool_mask(mask: np.ndarray) -> np.ndarray:
    return np.asarray(mask) > 0


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Intersection over Union (Jaccard index) for binary foreground masks."""
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shapes must match, got {pred.shape} and {gt.shape}")
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Dice similarity coefficient (F1 score) for binary foreground masks."""
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shapes must match, got {pred.shape} and {gt.shape}")
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)

# ===== end segmentation & background metrics =====
