"""Ant Colony Optimization for edge detection (Nezamabadi-pour et al., 2006).

ACO is NOT a general parameter optimiser here: ants walk over the pixel grid and
build a pheromone map. Strong edges end up with high pheromone.

    P_ij = tau_j^alpha * eta_j^beta / sum_k (tau_k^alpha * eta_k^beta)     (k in 8-neighbourhood)
    tau  <- (1 - rho) * tau + rho * eta   at every visited pixel (+ global evaporation per cycle)

eta is the local intensity-variation heuristic (8 opposite-pixel differences in a 5x5 window).
The inner ant loop is compiled with Numba (@njit): pure Python would need minutes per image.
"""
import time
import numpy as np
from numba import njit

# (row, col) offsets of the 8 neighbours
_NB = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]], dtype=np.int64)


@njit(cache=True)
def _heuristic(img):
    """Local intensity variation eta in [0, 1] (Nezamabadi-pour 2006, eq. for V_c)."""
    h, w = img.shape
    v = np.zeros((h, w))
    vmax = 0.0
    for i in range(2, h - 2):
        for j in range(2, w - 2):
            s = (abs(img[i - 2, j - 1] - img[i + 2, j + 1]) + abs(img[i - 2, j + 1] - img[i + 2, j - 1])
                 + abs(img[i - 1, j - 2] - img[i + 1, j + 2]) + abs(img[i - 1, j - 1] - img[i + 1, j + 1])
                 + abs(img[i - 1, j] - img[i + 1, j]) + abs(img[i - 1, j + 1] - img[i + 1, j - 1])
                 + abs(img[i - 1, j + 2] - img[i + 1, j - 2]) + abs(img[i, j - 1] - img[i, j + 1]))
            v[i, j] = s
            if s > vmax:
                vmax = s
    if vmax > 0:
        v /= vmax
    return v


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _run_cycles(eta, tau, nb, n_ants, steps, alpha, beta, rho, cycles):
    h, w = eta.shape
    hist = np.zeros(cycles)
    probs = np.zeros(8)
    visited = np.zeros((steps + 1, 2), dtype=np.int64)
    for c in range(cycles):
        for _ in range(n_ants):
            r = np.random.randint(2, h - 2)
            q = np.random.randint(2, w - 2)
            visited[0, 0] = r
            visited[0, 1] = q
            nvis = 1
            for _s in range(steps):
                total = 0.0
                for k in range(8):
                    rr, qq = r + nb[k, 0], q + nb[k, 1]
                    probs[k] = 0.0
                    if rr < 1 or rr >= h - 1 or qq < 1 or qq >= w - 1:
                        continue
                    seen = False
                    for t in range(nvis):  # tabu memory: don't revisit pixels on this walk
                        if visited[t, 0] == rr and visited[t, 1] == qq:
                            seen = True
                            break
                    if seen:
                        continue
                    p = (tau[rr, qq] ** alpha) * (eta[rr, qq] ** beta)
                    probs[k] = p
                    total += p
                if total <= 0.0:  # flat region: pick uniformly among allowed moves
                    cnt = 0
                    for k in range(8):
                        rr, qq = r + nb[k, 0], q + nb[k, 1]
                        ok = not (rr < 1 or rr >= h - 1 or qq < 1 or qq >= w - 1)
                        if ok:
                            for t in range(nvis):
                                if visited[t, 0] == rr and visited[t, 1] == qq:
                                    ok = False
                                    break
                        probs[k] = 1.0 if ok else 0.0
                        cnt += 1 if ok else 0
                    if cnt == 0:
                        break
                    total = float(cnt)
                u = np.random.random() * total
                acc = 0.0
                pick = 7
                for k in range(8):
                    acc += probs[k]
                    if probs[k] > 0.0 and u <= acc:
                        pick = k
                        break
                if probs[pick] <= 0.0:  # numerical safety net
                    for k in range(8):
                        if probs[k] > 0.0:
                            pick = k
                r += nb[pick, 0]
                q += nb[pick, 1]
                visited[nvis, 0] = r
                visited[nvis, 1] = q
                nvis += 1
                tau[r, q] = (1.0 - rho) * tau[r, q] + rho * eta[r, q]  # deposit
        # global evaporation, then record mean pheromone for the convergence curve
        for i in range(h):
            for j in range(w):
                tau[i, j] *= (1.0 - rho)
        hist[c] = tau.mean()
    return hist


def aco_edge_map(image, n_ants=None, steps=100, alpha=1.0, beta=2.0, rho=0.1,
                 cycles=5, tau0=1e-3, seed=None):
    """Run ACO on a grayscale image.

    Returns dict(pheromone, eta, history, runtime, params). `pheromone` is normalised to [0, 1].
    n_ants defaults to sqrt(M*N) as in the paper (and the task spec).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("aco_edge_map expects a 2-D grayscale image")
    h, w = img.shape
    if h < 8 or w < 8:
        raise ValueError("image too small for ACO (need at least 8x8)")
    if n_ants is None:
        n_ants = int(round(np.sqrt(h * w)))
    t0 = time.time()
    if seed is not None:
        _seed(int(seed))
    eta = _heuristic(img)
    tau = np.full((h, w), tau0, dtype=np.float64)
    hist = _run_cycles(eta, tau, _NB, int(n_ants), int(steps), float(alpha), float(beta),
                       float(rho), int(cycles))
    m = tau.max()
    ph = tau / m if m > 0 else tau
    return {"pheromone": ph, "eta": eta, "history": hist.tolist(), "runtime": time.time() - t0,
            "params": {"n_ants": int(n_ants), "steps": int(steps), "alpha": alpha, "beta": beta,
                       "rho": rho, "cycles": int(cycles)}}
