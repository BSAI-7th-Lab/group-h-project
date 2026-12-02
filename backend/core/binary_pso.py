"""Binary Particle Swarm Optimization (Kennedy & Eberhart, 1997).

Each particle is a bit string (1 = feature selected). Velocities are real numbers;
a sigmoid turns each velocity into the probability that the bit is 1.

Usage:
    from core.binary_pso import run
    res = run(problem, n_particles=20, iters=30, seed=0)
`problem` needs `.dim` (number of bits) and `.fitness(bits) -> float` (higher = better).
"""
import time

import numpy as np

try:  # same Result object as the rest of the engine (core/__init__.py)
    from core import Result
except ImportError:  # lets this file be tested before the engine is merged
    from dataclasses import dataclass, field

    @dataclass
    class Result:
        best_x: list
        best_params: dict
        best_fitness: float
        history: list = field(default_factory=list)
        runtime: float = 0.0
        algo: str = ""


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def run(problem, n_particles=20, iters=30, seed=None, w_start=0.9, w_end=0.4,
        c1=2.0, c2=2.0, v_max=6.0, init_prob=0.5, init_masks=None, **_):
    """Returns Result: best_x = bit list, best_params = {"selected": [indexes], "n_selected": k}.
    init_masks: optional list of bit arrays used as the first particles (e.g. filter-ranked
    subsets), the rest start random with P(bit = 1) = init_prob."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    d = problem.dim
    x = (rng.random((n_particles, d)) < init_prob).astype(np.int8)
    for i, m in enumerate((init_masks or [])[:n_particles]):
        x[i] = np.asarray(m, dtype=np.int8)
    x[x.sum(axis=1) == 0, rng.integers(0, d)] = 1  # never start with an empty subset
    v = rng.uniform(-1, 1, (n_particles, d))

    fit = np.array([problem.fitness(p) for p in x])
    pbest, pbest_fit = x.copy(), fit.copy()
    g = int(np.argmax(fit))
    gbest, gbest_fit = x[g].copy(), float(fit[g])
    history = [gbest_fit]

    for it in range(iters):
        w = w_start - (w_start - w_end) * it / max(1, iters - 1)  # inertia goes 0.9 -> 0.4
        r1, r2 = rng.random((n_particles, d)), rng.random((n_particles, d))
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -v_max, v_max)
        x = (rng.random((n_particles, d)) < _sigmoid(v)).astype(np.int8)
        empty = x.sum(axis=1) == 0
        if empty.any():
            x[empty, rng.integers(0, d)] = 1

        fit = np.array([problem.fitness(p) for p in x])
        better = fit > pbest_fit
        pbest[better], pbest_fit[better] = x[better], fit[better]
        g = int(np.argmax(pbest_fit))
        if pbest_fit[g] > gbest_fit:
            gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])
        history.append(gbest_fit)

    selected = np.flatnonzero(gbest).tolist()
    return Result(best_x=gbest.tolist(),
                  best_params={"selected": selected, "n_selected": len(selected)},
                  best_fitness=gbest_fit, history=history,
                  runtime=time.time() - t0, algo="binary_pso")
