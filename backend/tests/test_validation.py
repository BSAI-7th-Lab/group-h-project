import unittest
import numpy as np

from backend.modules.validation import validate_image


class TestImageValidation(unittest.TestCase):

    def test_valid_grayscale_image(self):
        image = np.zeros((100, 100), dtype=np.uint8)
        validate_image(image)

    def test_valid_color_image(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        validate_image(image)

    def test_non_numpy_input(self):
        with self.assertRaises(TypeError):
            validate_image([[1, 2], [3, 4]])

    def test_empty_image(self):
        image = np.array([], dtype=np.uint8)

        with self.assertRaises(ValueError):
            validate_image(image)

    def test_wrong_data_type(self):
        image = np.zeros((100, 100), dtype=np.float32)

        with self.assertRaises(TypeError):
            validate_image(image)

    def test_one_dimensional_image(self):
        image = np.zeros((100,), dtype=np.uint8)

        with self.assertRaises(ValueError):
            validate_image(image)

    def test_four_channel_image(self):
        image = np.zeros((100, 100, 4), dtype=np.uint8)

        with self.assertRaises(ValueError):
            validate_image(image)


if __name__ == "__main__":
    unittest.main()