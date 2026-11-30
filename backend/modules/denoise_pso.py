
import numpy as np

from backend.modules.metrics import (
    validate_image_pair,
    calculate_fitness,
    evaluate_image
)

from backend.modules.denoise import bilateral_filter
from backend.modules.pso import particle_swarm_optimization


def decode_parameters(position):
    """
    Convert continuous PSO positions into valid bilateral parameters.
    Diameter must be an odd integer.
    """

    raw_diameter, sigma_color, sigma_space = position

    diameter = 2 * round((raw_diameter - 3) / 2) + 3
    diameter = int(np.clip(diameter, 3, 15))

    return {
        "diameter": diameter,
        "sigma_color": float(sigma_color),
        "sigma_space": float(sigma_space)
    }


def optimize_bilateral_parameters(
    noisy_image,
    reference_image,
    num_particles=10,
    iterations=20,
    weight=0.5,
    seed=42
):
    """
    Optimize bilateral-filter parameters using PSO.

    Compare the PSO result against standard bilateral filtering.
    Return whichever result has the higher fitness.
    """

    validate_image_pair(reference_image, noisy_image)

    if min(noisy_image.shape[:2]) < 7:
        raise ValueError(
            "Images must be at least 7x7 pixels for SSIM."
        )

    if isinstance(weight, bool) or not isinstance(
        weight, (int, float, np.integer, np.floating)
    ):
        raise TypeError("Weight must be a number.")

    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Weight must be between 0 and 1.")

    # Step 1: Calculate standard bilateral result.
    baseline_parameters = {
        "diameter": 9,
        "sigma_color": 75,
        "sigma_space": 75
    }

    baseline_image = bilateral_filter(
        noisy_image,
        **baseline_parameters
    )

    baseline_fitness = calculate_fitness(
        reference_image,
        baseline_image,
        weight=weight
    )

    # Step 2: Define PSO search boundaries.
    bounds = [
        (3, 15),
        (10, 150),
        (10, 150)
    ]

    # Step 3: Define the objective function.
    def objective_function(position):

        parameters = decode_parameters(position)

        denoised = bilateral_filter(
            noisy_image,
            diameter=parameters["diameter"],
            sigma_color=parameters["sigma_color"],
            sigma_space=parameters["sigma_space"]
        )

        return calculate_fitness(
            reference_image,
            denoised,
            weight=weight
        )

    # Step 4: Run PSO.
    pso_result = particle_swarm_optimization(
        objective_function=objective_function,
        bounds=bounds,
        num_particles=num_particles,
        iterations=iterations,
        seed=seed
    )

    pso_parameters = decode_parameters(
        pso_result["best_position"]
    )

    pso_image = bilateral_filter(
        noisy_image,
        diameter=pso_parameters["diameter"],
        sigma_color=pso_parameters["sigma_color"],
        sigma_space=pso_parameters["sigma_space"]
    )

    pso_fitness = calculate_fitness(
        reference_image,
        pso_image,
        weight=weight
    )

    # Step 5: Select the better result.
    if baseline_fitness >= pso_fitness:

        final_image = baseline_image
        final_parameters = baseline_parameters
        selected_method = "Bilateral"

    else:

        final_image = pso_image
        final_parameters = pso_parameters
        selected_method = "PSO_Bilateral"

    # Step 6: Calculate final evaluation metrics.
    metrics = evaluate_image(
        reference_image,
        final_image,
        weight=weight
    )

    return {
        "parameters": final_parameters,
        "denoised_image": final_image,
        "best_fitness": metrics["fitness"],
        "fitness_history": pso_result["fitness_history"],
        "metrics": metrics,
        "selected_method": selected_method
    }
