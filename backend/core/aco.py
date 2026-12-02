"""Ant Colony Optimization for edge detection.

Based on the ACO edge detector of Nezamabadi-pour et al. (2006) and Tian et al. (2008):
ants walk on the pixel grid, prefer pixels with high local intensity variation (heuristic
eta) and lay pheromone there. After a few cycles the pheromone map highlights edges.

Main entry point: run_aco_edges(image, ...) -> (pheromone_map, history)
"""
import time

import numpy as np
from numba import njit

# 8-neighbourhood offsets (row, col)
_DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int64)
_DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int64)


def heuristic(image):
    """Local intensity variation at every pixel, normalised to [0, 1].

    Sum of absolute differences between opposite pixel pairs around (i, j) in a
    5x5 window (horizontal, vertical, both diagonals and the four knight-move pairs)."""
    img = image.astype(np.float64)
    if img.max() > 1:
        img = img / 255.0
    p = np.pad(img, 2, mode="reflect")
    h, w = img.shape

    def s(dr, dc):  # shifted view of the padded image
        return p[2 + dr:2 + dr + h, 2 + dc:2 + dc + w]

    v = (np.abs(s(-1, -1) - s(1, 1)) + np.abs(s(-1, 1) - s(1, -1))
         + np.abs(s(-1, 0) - s(1, 0)) + np.abs(s(0, -1) - s(0, 1))
         + np.abs(s(-2, -1) - s(2, 1)) + np.abs(s(-2, 1) - s(2, -1))
         + np.abs(s(-1, -2) - s(1, 2)) + np.abs(s(1, -2) - s(-1, 2)))
    m = v.max()
    return v / m if m > 0 else v


@njit(cache=True)
def _construct(tau, eta, pos_r, pos_c, steps, alpha, beta, rho, phi, tau0, memory, dr, dc):
    """One construction cycle: every ant takes `steps` moves.
    Local update when an ant moves onto a pixel: tau = (1 - rho) * tau + rho * eta.
    Global decay after each step: tau = (1 - phi) * tau + phi * tau0."""
    h, w = tau.shape
    n_ants = pos_r.shape[0]
    mem = memory.shape[1]
    weights = np.zeros(8)
    for _ in range(steps):
        for a in range(n_ants):
            r, c = pos_r[a], pos_c[a]
            total = 0.0
            for k in range(8):
                nr, nc = r + dr[k], c + dc[k]
                weights[k] = 0.0
                if nr < 0 or nr >= h or nc < 0 or nc >= w:
                    continue
                visited = False
                for m in range(mem):  # short memory stops ants walking back and forth
                    if memory[a, m] == nr * w + nc:
                        visited = True
                        break
                if visited:
                    continue
                wgt = (tau[nr, nc] ** alpha) * ((eta[nr, nc] + 1e-6) ** beta)
                weights[k] = wgt
                total += wgt
            if total == 0.0:  # boxed in: jump to a random pixel
                nr, nc = np.random.randint(0, h), np.random.randint(0, w)
            else:  # roulette-wheel choice of neighbour
                pick = np.random.random() * total
                acc = 0.0
                chosen = 7
                for k in range(8):
                    acc += weights[k]
                    if acc >= pick and weights[k] > 0:
                        chosen = k
                        break
                nr, nc = r + dr[chosen], c + dc[chosen]
            for m in range(mem - 1, 0, -1):
                memory[a, m] = memory[a, m - 1]
            memory[a, 0] = nr * w + nc
            pos_r[a], pos_c[a] = nr, nc
            tau[nr, nc] = (1.0 - rho) * tau[nr, nc] + rho * eta[nr, nc]
        for i in range(h):
            for j in range(w):
                tau[i, j] = (1.0 - phi) * tau[i, j] + phi * tau0
    return tau


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


def run_aco_edges(image, n_ants=None, cycles=6, steps=300, alpha=1.0, beta=2.0,
                  rho=0.1, phi=0.05, tau0=1e-4, memory=8, seed=None):
    """Run ACO on a grayscale image. Returns (pheromone_map in [0, 1], history, runtime).

    history = mean pheromone on the top-10% pixels after each cycle (a simple
    convergence curve for the UI and the report)."""
    t = time.time()
    eta = heuristic(image)
    h, w = eta.shape
    if n_ants is None:
        n_ants = int(np.sqrt(h * w))
    rng = np.random.default_rng(seed)
    _seed(int(rng.integers(0, 2**31 - 1)))
    tau = np.full((h, w), tau0)
    pos_r = rng.integers(0, h, n_ants).astype(np.int64)
    pos_c = rng.integers(0, w, n_ants).astype(np.int64)
    mem = -np.ones((n_ants, memory), dtype=np.int64)
    history = []
    for _ in range(cycles):
        tau = _construct(tau, eta, pos_r, pos_c, steps, alpha, beta, rho, phi, tau0, mem, _DR, _DC)
        top = np.sort(tau.ravel())[-max(1, tau.size // 10):]
        history.append(float(top.mean()))
    tmax = tau.max()
    tau_n = (tau - tau.min()) / (tmax - tau.min()) if tmax > tau.min() else tau * 0
    return tau_n, history, time.time() - t
