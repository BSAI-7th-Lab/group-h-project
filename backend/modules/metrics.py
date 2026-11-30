
import numpy as np
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from backend.modules.validation import validate_image


def validate_image_pair(original, processed):
    """Validate two images before comparing them."""

    validate_image(original)
    validate_image(processed)

    if original.shape != processed.shape:
        raise ValueError(
            "Original and processed images must have identical dimensions."
        )


def calculate_mse(original, processed):
    """
    Calculate Mean Squared Error.

    Lower MSE means less pixel-wise difference.
    """
    validate_image_pair(original, processed)

    difference = (
        original.astype(np.float64)
        - processed.astype(np.float64)
    )

    return float(np.mean(difference ** 2))


def calculate_psnr(original, processed):
    """
    Calculate Peak Signal-to-Noise Ratio in decibels.

    Higher PSNR generally means better reconstruction.
    Identical images produce infinite PSNR.
    """
    validate_image_pair(original, processed)

    mse = calculate_mse(original, processed)

    if mse == 0:
        return float("inf")

    return float(10 * np.log10((255.0 ** 2) / mse))


def calculate_ssim(original, processed):
    """
    Calculate Structural Similarity Index.

    Values closer to 1 indicate greater structural similarity.
    """
    validate_image_pair(original, processed)

    if min(original.shape[:2]) < 7:
        raise ValueError(
            "Images must be at least 7x7 pixels for SSIM."
        )

    if original.ndim == 3:
        score = structural_similarity(
            original,
            processed,
            data_range=255,
            channel_axis=-1
        )
    else:
        score = structural_similarity(
            original,
            processed,
            data_range=255
        )

    return float(score)


def calculate_fitness(
    original,
    processed,
    weight=0.5
):
    """
    Calculate the project's weighted fitness score.

    F = weight * PSNR
        + (1 - weight) * 100 * SSIM

    Higher fitness is better.
    """
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Weight must be between 0 and 1.")

    psnr = calculate_psnr(original, processed)
    ssim = calculate_ssim(original, processed)

    fitness = (
        weight * psnr
        + (1 - weight) * 100 * ssim
    )

    return float(fitness)


def evaluate_image(original, processed, weight=0.5):
    """
    Calculate all quality measurements together.

    Returns a dictionary suitable for experiment reports.
    """
    return {
        "mse": calculate_mse(original, processed),
        "psnr": calculate_psnr(original, processed),
        "ssim": calculate_ssim(original, processed),
        "fitness": calculate_fitness(
            original,
            processed,
            weight
        )
    }
