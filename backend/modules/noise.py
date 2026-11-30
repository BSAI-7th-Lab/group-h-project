
import numpy as np
from backend.modules.validation import validate_image

def add_gaussian_noise(image, sigma=20, seed=None):
    """
    Add Gaussian noise to an image.

    Parameters:
        image: Original clean image.
        sigma: Noise standard deviation.
        seed: Random seed for repeatable experiments.

    Returns:
        Noisy image in uint8 format.
    """
    validate_image(image)

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma must be a positive finite number.")

    if seed is not None and (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, bool)
    ):
        raise TypeError("Seed must be an integer or None.")

    # Create a random number generator
    rng = np.random.default_rng(seed)

    # Generate Gaussian noise
    noise = rng.normal(
        loc=0,
        scale=sigma,
        size=image.shape
    )

    # Add noise and keep pixel values between 0 and 255
    noisy_image = np.clip(
        image.astype(np.float32) + noise,
        0,
        255
    )

    return noisy_image.astype(np.uint8)


def generate_noisy_versions(
    image,
    sigmas=(10, 20, 30),
    seed=42
):
    """
    Generate multiple noisy versions of the same clean image.

    Returns:
        Dictionary containing sigma values and noisy images.

        Example:
        {
            10: noisy_image_10,
            20: noisy_image_20,
            30: noisy_image_30
        }
    """
    validate_image(image)

    if not sigmas:
        raise ValueError("At least one sigma value is required.")

    results = {}

    for sigma in sigmas:
        noisy_image = add_gaussian_noise(
            image,
            sigma=sigma,
            seed=seed
        )

        results[sigma] = noisy_image

    return results
