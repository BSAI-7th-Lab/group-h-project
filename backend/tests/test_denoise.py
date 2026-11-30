
import unittest
import numpy as np

from backend.modules.denoise import median_filter, bilateral_filter


class TestDenoising(unittest.TestCase):

    def setUp(self):
        # Create a sample grayscale image
        self.gray_image = np.zeros((100, 100), dtype=np.uint8)
        self.gray_image[25:75, 25:75] = 200

        # Create a sample color image
        self.color_image = np.zeros((100, 100, 3), dtype=np.uint8)
        self.color_image[25:75, 25:75] = [255, 100, 50]

    def test_median_filter_grayscale(self):
        result = median_filter(self.gray_image, kernel_size=3)

        self.assertEqual(result.shape, self.gray_image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_median_filter_color(self):
        result = median_filter(self.color_image, kernel_size=3)

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_bilateral_filter_grayscale(self):
        result = bilateral_filter(self.gray_image)

        self.assertEqual(result.shape, self.gray_image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_bilateral_filter_color(self):
        result = bilateral_filter(self.color_image)

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_image(self):
        invalid_image = np.array([])

        with self.assertRaises(ValueError):
            median_filter(invalid_image)

        with self.assertRaises(ValueError):
            bilateral_filter(invalid_image)
    def test_median_kernel_wrong_type(self):
        with self.assertRaises(TypeError):
            median_filter(self.gray_image, kernel_size=3.5)

        with self.assertRaises(TypeError):
            median_filter(self.gray_image, kernel_size=True)

        with self.assertRaises(TypeError):
            median_filter(self.gray_image, kernel_size="3")


    def test_invalid_bilateral_parameters(self):
        with self.assertRaises(ValueError):
            bilateral_filter(self.gray_image, diameter=0)

        with self.assertRaises(ValueError):
            bilateral_filter(self.gray_image, sigma_color=0)

        with self.assertRaises(ValueError):
            bilateral_filter(self.gray_image, sigma_space=0)

    def test_bilateral_wrong_parameter_types(self):
        with self.assertRaises(TypeError):
            bilateral_filter(self.gray_image, diameter=3.5)

        with self.assertRaises(TypeError):
            bilateral_filter(self.gray_image, diameter=True)

        with self.assertRaises(TypeError):
            bilateral_filter(self.gray_image, sigma_color="75")

        with self.assertRaises(TypeError):
            bilateral_filter(self.gray_image, sigma_space=False)

    def test_bilateral_invalid_sigma_values(self):
        invalid_values = [
            float("nan"),
            float("inf"),
            float("-inf"),
            -10,
            0
    ]

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    bilateral_filter(self.gray_image, sigma_color=value)

                with self.assertRaises(ValueError):
                    bilateral_filter(self.gray_image, sigma_space=value)


if __name__ == "__main__":
    unittest.main()
