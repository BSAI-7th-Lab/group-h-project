
import unittest
import numpy as np

from backend.modules.noise import (
    add_gaussian_noise,
    generate_noisy_versions
)


class TestNoiseGeneration(unittest.TestCase):

    def setUp(self):
        self.gray_image = np.full((100, 100), 128, dtype=np.uint8)

        self.color_image = np.full(
            (100, 100, 3),
            128,
            dtype=np.uint8
        )

    def test_gaussian_noise_grayscale(self):
        result = add_gaussian_noise(
            self.gray_image,
            sigma=20,
            seed=42
        )

        self.assertEqual(result.shape, self.gray_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertFalse(np.array_equal(result, self.gray_image))

    def test_gaussian_noise_color(self):
        result = add_gaussian_noise(
            self.color_image,
            sigma=20,
            seed=42
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_reproducibility(self):
        first = add_gaussian_noise(self.gray_image, sigma=20, seed=42)
        second = add_gaussian_noise(self.gray_image, sigma=20, seed=42)

        np.testing.assert_array_equal(first, second)

    def test_different_seeds(self):
        first = add_gaussian_noise(self.gray_image, sigma=20, seed=42)
        second = add_gaussian_noise(self.gray_image, sigma=20, seed=99)

        self.assertFalse(np.array_equal(first, second))

    def test_generate_multiple_noise_levels(self):
        results = generate_noisy_versions(
            self.gray_image,
            sigmas=(10, 20, 30),
            seed=42
        )

        self.assertEqual(set(results.keys()), {10, 20, 30})

        for image in results.values():
            self.assertEqual(image.shape, self.gray_image.shape)
            self.assertEqual(image.dtype, np.uint8)

    def test_invalid_sigma(self):
        with self.assertRaises(ValueError):
            add_gaussian_noise(self.gray_image, sigma=0)

        with self.assertRaises(ValueError):
            add_gaussian_noise(self.gray_image, sigma=-10)

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            add_gaussian_noise(np.array([]), sigma=20)


if __name__ == "__main__":
    unittest.main()
