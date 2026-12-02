import numpy as np

from core.binary_pso import run as binary_pso
from modules.classifier import (FeatureSelectionProblem, extract_features, feature_names,
                                run_baseline, run_swarm)


class OnesProblem:
    """Toy problem: best answer is bits 0-4 on, rest off."""
    dim = 20

    def fitness(self, bits):
        target = np.zeros(self.dim); target[:5] = 1
        return -np.abs(np.asarray(bits) - target).sum()


def test_binary_pso_solves_toy_problem():
    res = binary_pso(OnesProblem(), n_particles=20, iters=60, seed=0)
    assert res.best_fitness >= -1
    assert len(res.history) == 61
    assert res.history[-1] >= res.history[0]


def test_feature_vector():
    img = (np.random.default_rng(0).random((200, 150)) * 255).astype(np.uint8)
    f = extract_features(img)
    assert f.shape == (len(feature_names()),) and np.isfinite(f).all()


def _toy_data(n=90, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    X = rng.normal(size=(n, 12))
    X[:, 0] += y * 3  # only features 0 and 1 carry the class
    X[:, 1] -= y * 3
    return X, y


def test_selection_finds_informative_features():
    X, y = _toy_data()
    sw = run_swarm(X, y, seed=0, n_particles=10, iters=10)
    assert {0, 1} & set(sw["selected"])
    assert sw["metrics"]["accuracy"] > 0.8
    bl = run_baseline(X, y, seed=0, k=sw["params"]["n_selected"])
    assert "accuracy" in bl["anova_k"]["metrics"]


def test_fitness_prefers_fewer_features_at_equal_accuracy():
    X, y = _toy_data()
    p = FeatureSelectionProblem(X, y)
    few = np.zeros(12, np.int8); few[[0, 1]] = 1
    many = np.ones(12, np.int8)
    assert p.fitness(few) >= p.fitness(many)
