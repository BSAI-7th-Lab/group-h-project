
import cv2
import numpy as np
import matplotlib.pyplot as plt

from backend.modules.noise import (
    add_gaussian_noise,
    generate_noisy_versions
)


# Create a sample grayscale image
image = np.zeros((256, 256), dtype=np.uint8)

cv2.rectangle(image, (40, 40), (120, 120), 180, -1)
cv2.circle(image, (180, 180), 45, 255, -1)
cv2.line(image, (20, 220), (230, 20), 120, 5)


# Generate images with three noise levels
noisy_images = generate_noisy_versions(
    image,
    sigmas=(10, 20, 30),
    seed=42
)


# Test reproducibility
repeat_image = add_gaussian_noise(
    image,
    sigma=20,
    seed=42
)

assert np.array_equal(repeat_image, noisy_images[20])

print("Reproducibility test: PASSED")


# Display results
titles = [
    "Clean Image",
    "Gaussian Sigma 10",
    "Gaussian Sigma 20",
    "Gaussian Sigma 30"
]

images = [
    image,
    noisy_images[10],
    noisy_images[20],
    noisy_images[30]
]

plt.figure(figsize=(12, 8))

for i, (title, img) in enumerate(zip(titles, images)):
    plt.subplot(2, 2, i + 1)
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()


print("\nAll noise generation tests completed.")
