import time
import argparse
import numpy as np
import cv2


def compute_defect_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray = None,
    valid_mask: np.ndarray = None,
    max_defect_pct: float = 2.0,
) -> dict:
    """Computes defect area %, connected defect count, Pass/Fail verdict, and optional GT F1/IoU."""
    pred_bin = (pred_mask > 0).astype(np.uint8)
    if valid_mask is not None:
        valid_bin = (valid_mask > 0).astype(np.uint8)
        pred_bin = cv2.bitwise_and(pred_bin, valid_bin)
        total_pixels = max(1, int(np.count_nonzero(valid_bin)))
    else:
        total_pixels = pred_bin.size

    defect_pixels = int(np.count_nonzero(pred_bin))
    defect_area_pct = (defect_pixels / total_pixels) * 100.0
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(pred_bin, connectivity=8)
    defect_count = max(0, num_labels - 1)

    verdict = "FAIL" if defect_area_pct > max_defect_pct else "PASS"

    metrics = {
        "defect_pixels": defect_pixels,
        "defect_area_pct": round(defect_area_pct, 4),
        "defect_count": defect_count,
        "verdict": verdict,
    }

    if gt_mask is not None:
        gt_bin = (gt_mask > 0).astype(np.uint8)
        if valid_mask is not None:
            gt_bin = cv2.bitwise_and(gt_bin, valid_bin)
        tp = int(np.count_nonzero(np.logical_and(pred_bin == 1, gt_bin == 1)))
        fp = int(np.count_nonzero(np.logical_and(pred_bin == 1, gt_bin == 0)))
        fn = int(np.count_nonzero(np.logical_and(pred_bin == 0, gt_bin == 1)))

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = (2 * precision * recall) / (precision + recall + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        metrics.update({
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "iou": round(float(iou), 4),
        })

    return metrics


def draw_defect_overlay(image: np.ndarray, defect_mask: np.ndarray) -> np.ndarray:
    """Draws red defect contours and yellow bounding boxes onto the image for UI visualization."""
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    contours, _ = cv2.findContours((defect_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 0, 255), 1)
    for cnt in contours:
        if cv2.contourArea(cnt) >= 4:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 1)
    return vis


def run_swarm(
    aligned: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray = None,
    gt_mask: np.ndarray = None,
    min_area: int = 12,
    max_defect_pct: float = 2.0,
    **kw
) -> dict:
    """
    Registered difference + Gaussian smoothing + Otsu thresholding + morphological filtering.
    Consumes Module 12 registered output.
    """
    t0 = time.time()

    blur_aligned = cv2.GaussianBlur(aligned, (3, 3), 0)
    blur_ref = cv2.GaussianBlur(reference, (3, 3), 0)
    diff = cv2.absdiff(blur_aligned, blur_ref)

    if valid_mask is not None:
        kernel_border = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        eroded_valid = cv2.erode((valid_mask > 0).astype(np.uint8) * 255, kernel_border, iterations=1)
        diff = cv2.bitwise_and(diff, eroded_valid)
    else:
        eroded_valid = None

    otsu_thresh, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    effective_thresh = max(float(otsu_thresh), 25.0)
    _, raw_mask = cv2.threshold(diff, effective_thresh, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
    final_mask = np.zeros_like(clean_mask)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            final_mask[labels == label_id] = 255

    metrics = compute_defect_metrics(final_mask, gt_mask=gt_mask, valid_mask=eroded_valid, max_defect_pct=max_defect_pct)
    overlay = draw_defect_overlay(aligned, final_mask)
    runtime = time.time() - t0

    return {
        "image": final_mask,
        "overlay": overlay,
        "diff": diff,
        "params": {"threshold": round(effective_thresh, 2), "min_area": min_area, "max_defect_pct": max_defect_pct},
        "fitness": metrics.get("f1", 100.0 - metrics["defect_area_pct"]),
        "history": [],
        "runtime": runtime,
        "metrics": metrics,
    }


def run_baseline(
    aligned: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray = None,
    gt_mask: np.ndarray = None,
    thresh: int = 30,
    max_defect_pct: float = 2.0,
) -> dict:
    """Classical baseline: simple absolute pixel differencing with a fixed threshold."""
    t0 = time.time()
    diff = cv2.absdiff(aligned, reference)
    if valid_mask is not None:
        diff = cv2.bitwise_and(diff, (valid_mask > 0).astype(np.uint8) * 255)

    _, defect_mask = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    metrics = compute_defect_metrics(defect_mask, gt_mask=gt_mask, valid_mask=valid_mask, max_defect_pct=max_defect_pct)
    overlay = draw_defect_overlay(aligned, defect_mask)
    runtime = time.time() - t0

    return {
        "image": defect_mask,
        "overlay": overlay,
        "diff": diff,
        "params": {"threshold": thresh, "max_defect_pct": max_defect_pct},
        "runtime": runtime,
        "metrics": metrics,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to registered test image")
    ap.add_argument("--ref", required=True, help="Path to golden reference image")
    ap.add_argument("--gt", default=None, help="Optional path to ground-truth defect mask")
    a = ap.parse_args()

    img = cv2.resize(cv2.imread(a.image, cv2.IMREAD_GRAYSCALE), (256, 256))
    ref = cv2.resize(cv2.imread(a.ref, cv2.IMREAD_GRAYSCALE), (256, 256))
    gt = cv2.resize(cv2.imread(a.gt, cv2.IMREAD_GRAYSCALE), (256, 256)) if a.gt else None

    print("Defect Detection:", run_swarm(img, ref, gt_mask=gt)["metrics"])
    print("Simple Diff Baseline:", run_baseline(img, ref, gt_mask=gt)["metrics"])