"""Quantiles of the limiting null distributions used by
``sp.coint_level_shift`` (embedded in ``timeseries/_lst_tables.py``).

``tr{(int B dB')' (int B B')^{-1} (int B dB')}`` with ``B`` a ``d``-dimensional
Brownian motion (no trend) or ``B(s) - s B(1)`` and its increments (trend).
Random walks of 1000 steps, 100,000 draws per dimension.
Run: python _generate_lst_quantiles.py (about ten minutes on two cores)
"""

import sys

import numpy as np
from numba import njit, prange, set_num_threads

P = [0.99, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.075, 0.05]
P += [0.025, 0.01, 0.005, 0.001]


@njit(parallel=True, fastmath=True, cache=False)
def draws(d, steps, reps, bridge, seed):
    out = np.empty(reps)
    for r in prange(reps):
        np.random.seed(seed + r)
        e = np.empty((steps, d))
        for t in range(steps):
            for j in range(d):
                e[t, j] = np.random.normal()
        if bridge:
            for j in range(d):
                e[:, j] -= e[:, j].mean()
        S = np.zeros((d, d))
        N = np.zeros((d, d))
        w = np.zeros(d)
        for t in range(steps):
            for i in range(d):
                for j in range(d):
                    N[i, j] += w[i] * e[t, j]
                    S[i, j] += w[i] * w[j]
            for j in range(d):
                w[j] += e[t, j]
        out[r] = np.trace(N.T @ np.linalg.solve(S, N))
    return out


if __name__ == "__main__":
    set_num_threads(2)
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    for name, bridge in (("c", False), ("ct", True)):
        for d in range(1, 9):
            x = draws(d, 1000, reps, bridge, 1_000_000 * d)
            q = np.quantile(x, 1.0 - np.array(P))
            print(name, d, " ".join(f"{v:.3f}" for v in q), flush=True)
