
import unittest
import numpy as np

from backend.modules.pso import particle_swarm_optimization


class TestPSO(unittest.TestCase):

    def test_pso_finds_optimum(self):
        # Maximum occurs at x=3, y=5.
        def objective(position):
            return -(
                (position[0] - 3) ** 2
                + (position[1] - 5) ** 2
            )

        result = particle_swarm_optimization(
            objective_function=objective,
            bounds=[(0, 10), (0, 10)],
            num_particles=20,
            iterations=100,
            seed=42
        )

        self.assertAlmostEqual(
            result["best_position"][0], 3, delta=0.5
        )
        self.assertAlmostEqual(
            result["best_position"][1], 5, delta=0.5
        )

    def test_particles_stay_within_bounds(self):
        def objective(position):
            return -np.sum(position ** 2)

        result = particle_swarm_optimization(
            objective,
            bounds=[(1, 5), (2, 8)],
            seed=42
        )

        position = result["best_position"]

        self.assertTrue(1 <= position[0] <= 5)
        self.assertTrue(2 <= position[1] <= 8)

    def test_reproducible_results(self):
        def objective(position):
            return -np.sum(position ** 2)

        first = particle_swarm_optimization(
            objective, [(-5, 5), (-5, 5)], seed=42
        )

        second = particle_swarm_optimization(
            objective, [(-5, 5), (-5, 5)], seed=42
        )

        self.assertEqual(
            first["best_position"],
            second["best_position"]
        )

        self.assertEqual(
            first["best_fitness"],
            second["best_fitness"]
        )

    def test_fitness_history_is_non_decreasing(self):
        def objective(position):
            return -np.sum(position ** 2)

        result = particle_swarm_optimization(
            objective, [(-5, 5), (-5, 5)], seed=42
        )

        history = result["fitness_history"]

        for previous, current in zip(history, history[1:]):
            self.assertGreaterEqual(current, previous)

    def test_invalid_particle_count(self):
        with self.assertRaises(ValueError):
            particle_swarm_optimization(
                lambda x: -np.sum(x ** 2),
                [(0, 5)],
                num_particles=1
            )

    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            particle_swarm_optimization(
                lambda x: -np.sum(x ** 2),
                [(5, 1)]
            )


if __name__ == "__main__":
    unittest.main()
