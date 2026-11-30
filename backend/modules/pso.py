
import numpy as np


def particle_swarm_optimization(
    objective_function,
    bounds,
    num_particles=10,
    iterations=20,
    inertia=0.7,
    cognitive=1.5,
    social=1.5,
    seed=42
):
    """
    Maximize an objective function using Particle Swarm Optimization.

    Parameters:
        objective_function: Function that evaluates a particle.
        bounds: List of (minimum, maximum) values for each dimension.
        num_particles: Number of particles in the swarm.
        iterations: Number of optimization iterations.
        inertia: Controls previous particle velocity.
        cognitive: Controls attraction to personal best.
        social: Controls attraction to global best.
        seed: Random seed for reproducible results.

    Returns:
        Dictionary containing the best position, best fitness,
        and fitness history.
    """

    if not callable(objective_function):
        raise TypeError("Objective function must be callable.")

    if not isinstance(bounds, (list, tuple)) or len(bounds) == 0:
        raise ValueError("Bounds must be a non-empty list of ranges.")

    if isinstance(num_particles, bool) or not isinstance(num_particles, (int, np.integer)):
        raise TypeError("Number of particles must be an integer.")

    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)):
        raise TypeError("Iterations must be an integer.")

    if num_particles < 2:
        raise ValueError("At least two particles are required.")

    if iterations < 1:
        raise ValueError("At least one iteration is required.")

    for name, value in [
        ("inertia", inertia),
        ("cognitive", cognitive),
        ("social", social)
    ]:
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} must be a number.")

        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("Seed must be an integer or None.")

    validated_bounds = []

    for bound in bounds:
        if not isinstance(bound, (list, tuple)) or len(bound) != 2:
            raise ValueError("Each bound must contain a minimum and maximum.")

        lower, upper = bound

        for value in (lower, upper):
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError("Bound values must be numbers.")

            if not np.isfinite(value):
                raise ValueError("Bound values must be finite.")

        if lower >= upper:
            raise ValueError("Each minimum must be smaller than its maximum.")

        validated_bounds.append((float(lower), float(upper)))

    lower_bounds = np.array(
        [bound[0] for bound in validated_bounds]
    )

    upper_bounds = np.array(
        [bound[1] for bound in validated_bounds]
    )

    dimensions = len(validated_bounds)

    rng = np.random.default_rng(seed)

    # Initialize particle positions randomly.
    positions = rng.uniform(
        lower_bounds,
        upper_bounds,
        size=(num_particles, dimensions)
    )

    # Initialize particle velocities.
    velocity_limits = 0.2 * (upper_bounds - lower_bounds)

    velocities = rng.uniform(
        -velocity_limits,
        velocity_limits,
        size=(num_particles, dimensions)
    )

    personal_best_positions = positions.copy()

    personal_best_fitness = np.full(
        num_particles,
        -np.inf
    )

    global_best_position = None
    global_best_fitness = -np.inf

    fitness_history = []

    # Evaluate the initial particles.
    for i in range(num_particles):
        fitness = objective_function(positions[i].copy())

        if isinstance(fitness, bool) or not isinstance(
            fitness, (int, float, np.integer, np.floating)
        ):
            raise TypeError("Objective function must return a numeric value.")

        fitness = float(fitness)

        if np.isnan(fitness) or fitness == -np.inf:
            raise ValueError("Objective returned an invalid fitness value.")

        personal_best_fitness[i] = fitness

        if fitness > global_best_fitness:
            global_best_fitness = fitness
            global_best_position = positions[i].copy()

    fitness_history.append(global_best_fitness)

    # Main PSO optimization loop.
    for _ in range(iterations):

        for i in range(num_particles):

            r1 = rng.random(dimensions)
            r2 = rng.random(dimensions)

            # Update particle velocity.
            velocities[i] = (
                inertia * velocities[i]
                + cognitive * r1 * (
                    personal_best_positions[i] - positions[i]
                )
                + social * r2 * (
                    global_best_position - positions[i]
                )
            )

            # Limit velocity.
            velocities[i] = np.clip(
                velocities[i],
                -velocity_limits,
                velocity_limits
            )

            # Update particle position.
            positions[i] += velocities[i]

            # Keep particles inside search boundaries.
            positions[i] = np.clip(
                positions[i],
                lower_bounds,
                upper_bounds
            )

            fitness = objective_function(positions[i].copy())

            if isinstance(fitness, bool) or not isinstance(
                fitness, (int, float, np.integer, np.floating)
            ):
                raise TypeError("Objective function must return a numeric value.")

            fitness = float(fitness)

            if np.isnan(fitness) or fitness == -np.inf:
                raise ValueError("Objective returned an invalid fitness value.")

            # Update personal best.
            if fitness > personal_best_fitness[i]:
                personal_best_fitness[i] = fitness
                personal_best_positions[i] = positions[i].copy()

            # Update global best.
            if fitness > global_best_fitness:
                global_best_fitness = fitness
                global_best_position = positions[i].copy()

        fitness_history.append(global_best_fitness)

    return {
        "best_position": global_best_position.tolist(),
        "best_fitness": float(global_best_fitness),
        "fitness_history": fitness_history
    }
