import csv
from pathlib import Path

import cv2

from backend.modules.validation import validate_image
from backend.modules.noise import add_gaussian_noise

from backend.modules.denoise import (
    median_filter,
    bilateral_filter
)

from backend.modules.denoise_pso import (
    optimize_bilateral_parameters
)

from backend.modules.metrics import evaluate_image


SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
}


def load_image(image_path, grayscale=False):
    """Load and validate a grayscale or color image."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if grayscale:
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )
    else:
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_UNCHANGED
        )

        if image is not None and image.ndim == 3:
            if image.shape[2] == 4:
                image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGRA2BGR
                )
            elif image.shape[2] != 3:
                raise ValueError(
                    f"Unsupported image channels: {image.shape[2]}"
                )

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    validate_image(image)

    return image


def save_image(image, output_path):
    """Save an image and verify that saving succeeded."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:
        raise IOError(
            f"Could not save image: {output_path}"
        )


def run_experiment(
    input_dir,
    output_dir,
    sigmas=(10, 20, 30),
    seed=42,
    fitness_weight=0.5,
    median_kernel=3,
    bilateral_diameter=9,
    bilateral_sigma_color=75,
    bilateral_sigma_space=75,
    pso_particles=10,
    pso_iterations=20
):
    """
    Run a complete image-denoising experiment.

    Methods compared:
        1. Noisy
        2. Median
        3. Bilateral
        4. PSO_Bilateral

    PSO optimizes bilateral-filter parameters using
    the clean reference image and the project's fitness formula.

    Results are saved in results.csv.
    Summary averages are saved in summary.csv.
    Errors are saved in errors.csv.
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist: {input_dir}"
        )

    if not sigmas:
        raise ValueError("At least one noise level is required.")

    if len(set(sigmas)) != len(sigmas):
        raise ValueError("Noise levels must be unique.")

    if seed is not None and (
        isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise TypeError("Seed must be an integer or None.")

    if not 0 <= fitness_weight <= 1:
        raise ValueError("Fitness weight must be between 0 and 1.")

    if (
        isinstance(median_kernel, bool)
        or not isinstance(median_kernel, int)
        or median_kernel < 3
        or median_kernel % 2 == 0
    ):
        raise ValueError("Median kernel must be an odd integer >= 3.")

    image_paths = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No supported images found in {input_dir}"
        )

    results = []
    errors = []

    for image_index, image_path in enumerate(image_paths):

        try:
            original = load_image(image_path)

            relative_path = image_path.relative_to(input_dir)

            for sigma in sigmas:

                current_seed = (
                    None if seed is None
                    else seed + image_index * 1000 + int(sigma)
                )

                # Generate Gaussian noise.
                noisy = add_gaussian_noise(
                    original,
                    sigma=sigma,
                    seed=current_seed
                )

                # Classical median filtering.
                median_result = median_filter(
                    noisy,
                    kernel_size=median_kernel
                )

                # Classical bilateral filtering.
                bilateral_result = bilateral_filter(
                    noisy,
                    diameter=bilateral_diameter,
                    sigma_color=bilateral_sigma_color,
                    sigma_space=bilateral_sigma_space
                )

                # PSO-optimized bilateral filtering.
                pso_result = optimize_bilateral_parameters(
                    noisy_image=noisy,
                    reference_image=original,
                    num_particles=pso_particles,
                    iterations=pso_iterations,
                    weight=fitness_weight,
                    seed=current_seed
                )

                pso_image = pso_result["denoised_image"]
                pso_parameters = pso_result["parameters"]

                # Store all four methods.
                methods = {
                    "Noisy": {
                        "image": noisy,
                        "parameters": {}
                    },
                    "Median": {
                        "image": median_result,
                        "parameters": {}
                    },
                    "Bilateral": {
                        "image": bilateral_result,
                        "parameters": {}
                    },
                    "PSO_Bilateral": {
                        "image": pso_image,
                        "parameters": pso_parameters
                    }
                }

                experiment_folder = (
                    output_dir
                    / relative_path.parent
                    / relative_path.stem
                    / f"sigma_{sigma}"
                )

                experiment_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # Evaluate and save every method.
                for method_name, method_data in methods.items():

                    processed = method_data["image"]
                    parameters = method_data["parameters"]

                    metrics = evaluate_image(
                        original,
                        processed,
                        weight=fitness_weight
                    )

                    output_path = (
                        experiment_folder
                        / f"{method_name.lower()}.png"
                    )

                    save_image(
                        processed,
                        output_path
                    )

                    results.append({
                        "image": str(relative_path),
                        "noise_sigma": sigma,
                        "method": method_name,
                        "mse": metrics["mse"],
                        "psnr": metrics["psnr"],
                        "ssim": metrics["ssim"],
                        "fitness": metrics["fitness"],
                        "diameter": parameters.get("diameter", ""),
                        "sigma_color": parameters.get("sigma_color", ""),
                        "sigma_space": parameters.get("sigma_space", ""),
                        "output_path": str(output_path)
                    })

            print(f"Completed: {relative_path}")

        except Exception as error:
            errors.append({
                "image": str(image_path),
                "error": str(error)
            })

            print(f"Skipped: {image_path} - {error}")

    # Save experiment results.
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_file = output_dir / "results.csv"

    result_columns = [
        "image",
        "noise_sigma",
        "method",
        "mse",
        "psnr",
        "ssim",
        "fitness",
        "diameter",
        "sigma_color",
        "sigma_space",
        "output_path"
    ]

    with open(
        results_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=result_columns
        )

        writer.writeheader()
        writer.writerows(results)

    # Generate aggregate summary by noise level and method.
    grouped_results = {}

    for result in results:
        key = (
            result["noise_sigma"],
            result["method"]
        )

        grouped_results.setdefault(key, []).append(result)

    summary_rows = []

    for (noise_sigma, method), group in sorted(
        grouped_results.items(),
        key=lambda item: (
            float(item[0][0]),
            str(item[0][1])
        )
    ):
        count = len(group)

        summary_rows.append({
            "noise_sigma": noise_sigma,
            "method": method,
            "image_count": count,
            "mean_mse": sum(
                float(row["mse"]) for row in group
            ) / count,
            "mean_psnr": sum(
                float(row["psnr"]) for row in group
            ) / count,
            "mean_ssim": sum(
                float(row["ssim"]) for row in group
            ) / count,
            "mean_fitness": sum(
                float(row["fitness"]) for row in group
            ) / count
        })

    summary_file = output_dir / "summary.csv"

    summary_columns = [
        "noise_sigma",
        "method",
        "image_count",
        "mean_mse",
        "mean_psnr",
        "mean_ssim",
        "mean_fitness"
    ]

    with open(
        summary_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_columns
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    # Save errors separately.
    errors_file = output_dir / "errors.csv"

    with open(
        errors_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["image", "error"]
        )

        writer.writeheader()
        writer.writerows(errors)

    print("\n========== EXPERIMENT SUMMARY ==========")
    print(f"Images discovered: {len(image_paths)}")
    print(f"Images with errors: {len(errors)}")
    print(f"Successful metric records: {len(results)}")
    print(f"Results saved to: {results_file}")
    print(f"Summary saved to: {summary_file}")
    print(f"Errors saved to: {errors_file}")

    return {
        "results": results,
        "errors": errors,
        "results_file": results_file,
        "errors_file": errors_file,
        "summary_file": summary_file,
        "summary": summary_rows
    }