import unittest
import numpy as np
from skimage import data

from backend.modules.corners import (run_swarm, run_baseline, CornerProblem, harris_corners,
                                     repeatability, _to_gray_256)

KEYS = {"image", "params", "runtime", "metrics"}


class TestCorners(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.img = _to_gray_256(data.camera())
        cls.result = run_swarm(cls.img, seed=0, num_particles=6, iterations=4)

    def test_swarm_contract(self):
        r = self.result
        self.assertTrue((KEYS | {"fitness", "history"}) <= set(r))
        self.assertEqual(r["image"].shape, (256, 256, 3))
        self.assertTrue({"repeatability", "corner_count"} <= set(r["metrics"]))
        self.assertLessEqual(r["metrics"]["repeatability"], 1.0)

    def test_fitness_not_worse_than_start(self):
        self.assertGreaterEqual(self.result["history"][-1], self.result["history"][0])

    def test_params_within_bounds(self):
        p = self.result["params"]
        self.assertTrue(0.04 <= p["k"] <= 0.15)
        self.assertTrue(0.001 <= p["ratio"] <= 0.1)
        self.assertTrue(2 <= p["blockSize"] <= 7)
        self.assertIsInstance(p["blockSize"], int)

    def test_seed_is_reproducible(self):
        again = run_swarm(self.img, seed=0, num_particles=6, iterations=4)
        self.assertEqual(again["params"], self.result["params"])

    def test_baseline_contract(self):
        b = run_baseline(self.img)
        self.assertTrue(KEYS <= set(b))
        self.assertTrue({"harris_default", "shi_tomasi", "fast"} <= set(b["all"]))
        for r in b["all"].values():
            self.assertTrue(0.0 <= r["metrics"]["repeatability"] <= 1.0)

    def test_flat_image_scores_zero(self):
        flat = CornerProblem(np.full((256, 256), 90, np.uint8))
        self.assertEqual(flat.fitness([0.05, 0.01, 3]), 0.0)

    def test_repeatability_identity_and_bounds(self):
        pts = np.array([[10., 10.], [50., 60.], [100., 30.]])
        M = np.array([[1., 0., 0.], [0., 1., 0.]])
        self.assertEqual(repeatability(pts, pts, M, (128, 128)), 1.0)
        self.assertEqual(repeatability(pts, pts + 20, M, (128, 128)), 0.0)
        self.assertEqual(repeatability(pts, np.zeros((0, 2)), M, (128, 128)), 0.0)

    def test_harris_finds_square_corners(self):
        g = np.zeros((64, 64), np.uint8); g[16:48, 16:48] = 255
        pts, _ = harris_corners(g, 0.04, 0.05, 3)
        self.assertGreaterEqual(len(pts), 4)


if __name__ == "__main__":
    unittest.main()
