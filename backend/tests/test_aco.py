import unittest
import numpy as np

from backend.modules.aco import aco_edge_map


def make_image(n=64):
    img = np.full((n, n), 50, np.uint8)
    img[16:48, 16:48] = 200
    return img


class TestACO(unittest.TestCase):

    def test_shapes_and_range(self):
        r = aco_edge_map(make_image(), seed=0, cycles=3)
        self.assertEqual(r["pheromone"].shape, (64, 64))
        self.assertTrue(0.0 <= r["pheromone"].min() and r["pheromone"].max() <= 1.0)
        self.assertEqual(len(r["history"]), 3)

    def test_default_ant_count_is_sqrt_mn(self):
        r = aco_edge_map(make_image(), seed=0, cycles=1)
        self.assertEqual(r["params"]["n_ants"], 64)

    def test_seed_is_reproducible(self):
        a = aco_edge_map(make_image(), seed=3, cycles=2)["pheromone"]
        b = aco_edge_map(make_image(), seed=3, cycles=2)["pheromone"]
        self.assertTrue(np.array_equal(a, b))

    def test_pheromone_concentrates_on_edge(self):
        img = make_image()
        ph = aco_edge_map(img, seed=0, cycles=5)["pheromone"]
        edge = np.zeros(img.shape, bool); edge[15:18, 16:48] = True
        flat = np.zeros(img.shape, bool); flat[26:38, 26:38] = True
        self.assertGreater(ph[edge].mean(), ph[flat].mean())

    def test_flat_image_does_not_crash(self):
        r = aco_edge_map(np.full((32, 32), 100, np.uint8), seed=0, cycles=1)
        self.assertTrue(np.isfinite(r["pheromone"]).all())

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            aco_edge_map(np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            aco_edge_map(np.zeros((16, 16, 3)))


if __name__ == "__main__":
    unittest.main()
