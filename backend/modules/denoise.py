
import cv2
import numpy as np

from backend.modules.validation import validate_image


def median_filter(image, kernel_size=3):
    """
    Remove noise using a median filter.

    kernel_size: Size of the neighbourhood (3, 5, 7, etc.).
    """
    validate_image(image)

    if isinstance(kernel_size, bool) or not isinstance(
        kernel_size, (int, np.integer)
    ):
        raise TypeError("Kernel size must be an integer.")

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be an odd number >= 3.")

    denoised_image = cv2.medianBlur(image, kernel_size)

    return denoised_image


def bilateral_filter(
    image,
    diameter=9,
    sigma_color=75,
    sigma_space=75
):
    """
    Reduce noise while preserving image edges.

    diameter: Neighbourhood diameter.
    sigma_color: How different pixel colours can be combined.
    sigma_space: How far neighbouring pixels can influence each other.
    """
    validate_image(image)

    if isinstance(diameter, bool) or not isinstance(
        diameter, (int, np.integer)
    ):
        raise TypeError("Diameter must be an integer.")

    if diameter < 1:
        raise ValueError("Diameter must be at least 1.")

    for name, value in [
        ("sigma_color", sigma_color),
        ("sigma_space", sigma_space)
    ]:
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} must be a number.")

        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} must be finite and greater than zero."
            )

    denoised_image = cv2.bilateralFilter(
        image,
        diameter,
        sigma_color,
        sigma_space
    )

    return denoised_image
