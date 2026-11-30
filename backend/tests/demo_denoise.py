
import cv2
import numpy as np
import matplotlib.pyplot as plt

from backend.modules.denoise import (
    median_filter,
    bilateral_filter,
    calculate_psnr,
    calculate_ssim
)


# 1. Create original grayscale image
image = np.zeros((256, 256), dtype=np.uint8)

cv2.rectangle(image, (40, 40), (120, 120), 180, -1)
cv2.circle(image, (180, 180), 45, 255, -1)
cv2.line(image, (20, 220), (230, 20), 120, 5)


# 2. Add Gaussian noise
np.random.seed(42)

noise = np.random.normal(0, 20, image.shape)

noisy_image = np.clip(
    image.astype(np.float32) + noise,
    0,
    255
).astype(np.uint8)


# 3. Apply filters
median_result = median_filter(noisy_image, 3)

bilateral_result = bilateral_filter(
    noisy_image,
    diameter=9,
    sigma_color=75,
    sigma_space=75
)


# 4. Calculate PSNR
median_psnr = calculate_psnr(image, median_result)
bilateral_psnr = calculate_psnr(image, bilateral_result)

# 5. Calculate SSIM
median_ssim = calculate_ssim(image, median_result)
bilateral_ssim = calculate_ssim(image, bilateral_result)


# 6. Print results
print("\n----- DENOISING RESULTS -----")

print("\nMedian Filter:")
print("PSNR:", round(median_psnr, 2), "dB")
print("SSIM:", round(median_ssim, 4))

print("\nBilateral Filter:")
print("PSNR:", round(bilateral_psnr, 2), "dB")
print("SSIM:", round(bilateral_ssim, 4))


# 7. Display images
titles = [
    "Original Image",
    "Noisy Image",
    "Median Filter",
    "Bilateral Filter"
]

images = [
    image,
    noisy_image,
    median_result,
    bilateral_result
]

plt.figure(figsize=(12, 8))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(images[i], cmap="gray", vmin=0, vmax=255)
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
