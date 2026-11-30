
import unittest
import numpy as np

from backend.modules.metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
    calculate_fitness,
    evaluate_image
)


class TestImageMetrics(unittest.TestCase):

    def setUp(self):
        # Create a sample clean image
        self.original = np.zeros((128, 128), dtype=np.uint8)

        self.original[20:80, 20:80] = 180
        self.original[85:115, 85:115] = 255

        # Create a noisy version
        rng = np.random.default_rng(42)

        noise = rng.normal(
            0,
            20,
            self.original.shape
        )

        self.noisy = np.clip(
            self.original.astype(np.float32) + noise,
            0,
            255
        ).astype(np.uint8)

    def test_mse(self):
        result = calculate_mse(
            self.original,
            self.original
        )

        self.assertEqual(result, 0)

    def test_psnr(self):
        result = calculate_psnr(
            self.original,
            self.original
        )

        self.assertTrue(np.isinf(result))

    def test_ssim(self):
        result = calculate_ssim(
            self.original,
            self.original
        )

        self.assertAlmostEqual(result, 1.0, places=5)

    def test_noisy_image_metrics(self):
        mse = calculate_mse(
            self.original,
            self.noisy
        )

        psnr = calculate_psnr(
            self.original,
            self.noisy
        )

        ssim = calculate_ssim(
            self.original,
            self.noisy
        )

        self.assertGreater(mse, 0)
        self.assertGreater(psnr, 0)
        self.assertLess(ssim, 1)

    def test_fitness(self):
        result = calculate_fitness(
            self.original,
            self.noisy,
            weight=0.5
        )

        self.assertTrue(np.isfinite(result))

    def test_complete_evaluation(self):
        results = evaluate_image(
            self.original,
            self.noisy
        )

        self.assertEqual(
            set(results.keys()),
            {"mse", "psnr", "ssim", "fitness"}
        )

    def test_different_image_sizes(self):
        smaller = np.zeros((64, 64), dtype=np.uint8)

        with self.assertRaises(ValueError):
            calculate_psnr(self.original, smaller)

    def test_invalid_weight(self):
        with self.assertRaises(ValueError):
            calculate_fitness(
                self.original,
                self.noisy,
                weight=1.5
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
