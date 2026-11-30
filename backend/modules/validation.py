
import numpy as np


def validate_image(image):
    """
    Validate a grayscale or 3-channel color image.

    Requirements:
    - Input must be a NumPy array.
    - Data type must be uint8.
    - Grayscale images must have 2 dimensions.
    - Color images must have 3 channels.
    """

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.dtype != np.uint8:
        raise TypeError("Image must have uint8 data type.")

    if image.ndim == 2:
        return

    if image.ndim == 3 and image.shape[2] == 3:
        return

    raise ValueError(
        "Image must be grayscale or a 3-channel color image."
    )
