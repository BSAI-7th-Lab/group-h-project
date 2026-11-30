
import unittest
import numpy as np
from backend.modules.denoise import bilateral_filter
from backend.modules.metrics import calculate_fitness

from backend.modules.noise import add_gaussian_noise
from backend.modules.denoise_pso import (
    decode_parameters,
    optimize_bilateral_parameters
)


class TestPSODenoising(unittest.TestCase):

    def setUp(self):
        # Create a simple clean image with visible shapes.
        self.clean_image = np.zeros((64, 64), dtype=np.uint8)

        self.clean_image[10:30, 10:30] = 150
        self.clean_image[35:55, 35:55] = 220

        # Add reproducible Gaussian noise.
        self.noisy_image = add_gaussian_noise(
            self.clean_image,
            sigma=20,
            seed=42
        )

    def test_decode_parameters(self):
        parameters = decode_parameters(
            np.array([8.2, 75.0, 90.0])
        )

        self.assertEqual(parameters["diameter"] % 2, 1)
        self.assertGreaterEqual(parameters["diameter"], 3)
        self.assertLessEqual(parameters["diameter"], 15)

        self.assertEqual(parameters["sigma_color"], 75.0)
        self.assertEqual(parameters["sigma_space"], 90.0)

    def test_optimized_denoising_returns_image(self):
        result = optimize_bilateral_parameters(
            self.noisy_image,
            self.clean_image,
            num_particles=5,
            iterations=5,
            seed=42
        )

        self.assertEqual(
            result["denoised_image"].shape,
            self.clean_image.shape
        )

        self.assertEqual(
            result["denoised_image"].dtype,
            np.uint8
        )

    def test_optimized_parameters_are_valid(self):
        result = optimize_bilateral_parameters(
            self.noisy_image,
            self.clean_image,
            num_particles=5,
            iterations=5,
            seed=42
        )

        parameters = result["parameters"]

        self.assertTrue(3 <= parameters["diameter"] <= 15)
        self.assertEqual(parameters["diameter"] % 2, 1)

        self.assertTrue(10 <= parameters["sigma_color"] <= 150)
        self.assertTrue(10 <= parameters["sigma_space"] <= 150)

    def test_fitness_history_is_non_decreasing(self):
        result = optimize_bilateral_parameters(
            self.noisy_image,
            self.clean_image,
            num_particles=5,
            iterations=5,
            seed=42
        )

        history = result["fitness_history"]

        for previous, current in zip(history, history[1:]):
            self.assertGreaterEqual(current, previous)


    def test_pso_result_is_never_worse_than_baseline(self):

        result = optimize_bilateral_parameters(
            self.noisy_image,
            self.clean_image,
            num_particles=5,
            iterations=5,
            seed=42
        )

        # Calculate standard bilateral result.
        baseline_image = bilateral_filter(
            self.noisy_image,
            diameter=9,
            sigma_color=75,
            sigma_space=75
        )

        baseline_fitness = calculate_fitness(
            self.clean_image,
            baseline_image
        )

        # Selected result must be at least as good as baseline.
        self.assertGreaterEqual(
            result["best_fitness"],
            baseline_fitness
        )

        # Check selected method.
        self.assertIn(
            result["selected_method"],
            ["Bilateral", "PSO_Bilateral"]
        )

        # If baseline wins, returned image must match baseline.
        if result["selected_method"] == "Bilateral":

            np.testing.assert_array_equal(
                result["denoised_image"],
                baseline_image
            )

            self.assertEqual(
                result["parameters"]["diameter"], 9
            )

        print("\nPSO baseline safeguard test passed.")


    def test_invalid_image_dimensions(self):
        small_image = np.zeros((5, 5), dtype=np.uint8)

        with self.assertRaises(ValueError):
            optimize_bilateral_parameters(
                small_image,
                small_image
            )

    def test_different_image_shapes(self):
        wrong_reference = np.zeros((32, 32), dtype=np.uint8)

        with self.assertRaises(ValueError):
            optimize_bilateral_parameters(
                self.noisy_image,
                wrong_reference
            )


if __name__ == "__main__":
    unittest.main()
