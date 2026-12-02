import unittest
import numpy as np
import cv2

from backend.modules.edges import run_swarm, run_baseline
from backend.modules.metrics_edge import pratt_fom, edge_prf

KEYS = {"image", "params", "runtime", "metrics"}


def make_scene():
    img = np.full((256, 256), 60, np.uint8); gt = np.zeros((256, 256), np.uint8)
    cv2.rectangle(img, (40, 40), (130, 120), 180, -1); cv2.rectangle(gt, (40, 40), (130, 120), 255, 1)
    cv2.circle(img, (180, 160), 50, 120, -1); cv2.circle(gt, (180, 160), 50, 255, 1)
    return img, gt > 0


class TestEdges(unittest.TestCase):

    def setUp(self):
        self.img, self.gt = make_scene()

    def test_swarm_contract_and_shape(self):
        r = run_swarm(self.img, self.gt, seed=0, cycles=3)
        self.assertTrue((KEYS | {"fitness", "history"}) <= set(r))
        self.assertEqual(r["image"].shape, (256, 256))
        self.assertEqual(r["image"].dtype, np.uint8)
        self.assertTrue({"precision", "recall", "f_measure", "fom"} <= set(r["metrics"]))

    def test_baseline_contract(self):
        b = run_baseline(self.img, self.gt)
        self.assertTrue(KEYS <= set(b))
        self.assertTrue({"canny", "sobel"} <= set(b["all"]))

    def test_swarm_finds_real_edges(self):
        m = run_swarm(self.img, self.gt, seed=0)["metrics"]
        self.assertGreater(m["precision"], 0.8)
        self.assertGreater(m["fom"], 0.5)

    def test_swarm_beats_empty_map(self):
        self.assertGreater(run_swarm(self.img, self.gt, seed=0)["fitness"],
                           pratt_fom(np.zeros_like(self.gt), self.gt))

    def test_no_ground_truth_reports_count_only(self):
        m = run_swarm(self.img, seed=0, cycles=2)["metrics"]
        self.assertEqual(m["reference"], "none")
        self.assertNotIn("fom", m)
        self.assertGreater(m["edge_count"], 0)

    def test_accepts_color_and_other_sizes(self):
        big = cv2.cvtColor(cv2.resize(self.img, (300, 200)), cv2.COLOR_GRAY2BGR)
        self.assertEqual(run_swarm(big, seed=0, cycles=1)["image"].shape, (256, 256))

    def test_metrics_perfect_and_empty(self):
        self.assertEqual(pratt_fom(self.gt, self.gt), 1.0)
        self.assertEqual(edge_prf(self.gt, self.gt)["f_measure"], 1.0)
        self.assertEqual(pratt_fom(np.zeros_like(self.gt), self.gt), 0.0)
        self.assertEqual(edge_prf(np.zeros_like(self.gt), self.gt)["f_measure"], 0.0)

    def test_metrics_tolerance(self):
        gt = np.zeros((50, 50), bool); gt[:, 25] = True
        shifted = np.zeros_like(gt); shifted[:, 27] = True
        self.assertEqual(edge_prf(shifted, gt, tol=2)["f_measure"], 1.0)
        self.assertEqual(edge_prf(shifted, gt, tol=1)["f_measure"], 0.0)
        self.assertLess(pratt_fom(shifted, gt), 1.0)


if __name__ == "__main__":
    unittest.main()
