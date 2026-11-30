
import csv
import tempfile
import unittest
from pathlib import Path
import shutil

import cv2
import numpy as np

from backend.modules.experiment import run_experiment


class TestExperimentPipeline(unittest.TestCase):

    def test_complete_experiment(self):

        with tempfile.TemporaryDirectory() as temp:

            root = Path(temp)

            input_dir = root / "input"
            output_dir = root / "output"

            input_dir.mkdir()

            # Create a grayscale test image.
            gray = np.zeros((128, 128), dtype=np.uint8)
            gray[20:90, 20:90] = 180
            gray[95:115, 95:115] = 255

            cv2.imwrite(str(input_dir / "gray.png"), gray)

            # Create a color test image.
            color = np.zeros((128, 128, 3), dtype=np.uint8)
            color[20:90, 20:90] = (255, 0, 0)
            color[60:110, 60:110] = (0, 255, 0)

            cv2.imwrite(str(input_dir / "color.png"), color)

            # Run the experiment at two noise levels.
            report = run_experiment(
                input_dir=input_dir,
                output_dir=output_dir,
                sigmas=(10, 20),
                seed=42
            )

            # Two images x two noise levels x four methods.
            self.assertEqual(len(report["results"]), 16)

            self.assertEqual(len(report["errors"]), 0)

            # Check CSV files.
            self.assertTrue(report["results_file"].exists())
            self.assertTrue(report["errors_file"].exists())

            # Read CSV and verify all four methods.
            with open(
                report["results_file"],
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                csv_rows = list(csv.DictReader(file))

            methods = {
                row["method"] for row in csv_rows
            }

            self.assertEqual(
                methods,
                {"Noisy", "Median", "Bilateral", "PSO_Bilateral"}
            )

            # Check that PSO parameters were recorded.
            pso_rows = [
                row for row in csv_rows
                if row["method"] == "PSO_Bilateral"
            ]

            self.assertEqual(len(pso_rows), 4)

            for row in pso_rows:
                self.assertNotEqual(row["diameter"], "")
                self.assertNotEqual(row["sigma_color"], "")
                self.assertNotEqual(row["sigma_space"], "")

            # Check that all output images were saved.
            saved_images = list(output_dir.rglob("*.png"))

            self.assertEqual(len(saved_images), 16)

            print("\nPipeline test completed successfully.")



    def test_cbsd68_real_images(self):

        project_root = Path(__file__).resolve().parents[2]

        dataset_dir = (
            project_root
            / "backend"
            / "tests"
            / "CBSD68"
            / "original_png"
        )

        image_paths = sorted(dataset_dir.glob("*.png"))[:3]

        self.assertEqual(len(image_paths), 3)

        output_dir = (
            project_root
            / "backend"
            / "tests"
            / "cbsd68_test_output"
        )

        with tempfile.TemporaryDirectory() as temp:

            input_dir = Path(temp) / "input"
            input_dir.mkdir()

            # Copy only three clean images into temporary input.
            for image_path in image_paths:
                shutil.copy2(
                    image_path,
                    input_dir / image_path.name
                )

            report = run_experiment(
                input_dir=input_dir,
                output_dir=output_dir,
                sigmas=(10, 20, 30),
                seed=42,
                pso_particles=10,
                pso_iterations=20
            )

        # 3 images x 3 noise levels x 4 methods.
        self.assertEqual(len(report["results"]), 36)
        self.assertEqual(len(report["errors"]), 0)
        self.assertTrue(report["results_file"].exists())

        print("\nCBSD68 REAL IMAGE TEST PASSED")
        print(f"Images tested: {len(image_paths)}")
        print(f"Metric records: {len(report['results'])}")
        print(f"Results: {report['results_file']}")


    def test_missing_input_directory(self):

        with tempfile.TemporaryDirectory() as temp:

            missing = Path(temp) / "missing"

            with self.assertRaises(NotADirectoryError):
                run_experiment(
                    input_dir=missing,
                    output_dir=Path(temp) / "output"
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
