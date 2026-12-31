"""Halton draws of ``sp.mixlogit`` (Bhat 2003 scrambling by a uniform shift)."""

from __future__ import annotations

import numpy as np

from .._deferred import stats

# fmt: off
_PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97,
]
# fmt: on


def _halton(n: int, base: int, skip: int = 10) -> np.ndarray:
    """Generate ``n`` Halton points in base ``base`` (drops first ``skip``)."""
    total = n + skip
    out = np.zeros(total)
    for i in range(total):
        f = 1.0
        r = 0.0
        k = i + 1
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        out[i] = r
    return out[skip:]


def _halton_draws(
    n_draws: int,
    n_dim: int,
    n_ind: int,
    seed: int = 0,
    burn: int = 10,
    shift: bool = True,
) -> np.ndarray:
    """
    Halton draws reshaped to ``(n_ind, n_draws, n_dim)``.

    Dimension d uses prime ``_PRIMES[d]``; the first ``burn`` points of each
    sequence are discarded and individual i takes the next ``n_draws``
    consecutive points.  With ``shift=True`` one uniform shift per
    dimension (seeded by ``seed``) is added modulo 1 (randomised-start
    Halton, Bhat 2003).  ``burn=15, shift=False`` is exactly the draw
    matrix of Stata ``mixlogit`` (Hole 2007): ``invnormal(halton(nrep,
    krnd, 1 + burn + nrep*(n-1)))`` for individual n.
    """
    total = n_ind * n_draws
    U2 = np.empty((total, n_dim))
    for d in range(n_dim):
        U2[:, d] = _halton(total, _PRIMES[d % len(_PRIMES)], skip=burn)
    if shift:
        rng = np.random.default_rng(seed)
        U_shifted = (U2 + rng.uniform(0.0, 1.0, size=(1, n_dim))) % 1.0
    else:
        U_shifted = U2
    # Clip to avoid Φ⁻¹(0) = -∞ / Φ⁻¹(1) = +∞
    U_clipped = np.clip(U_shifted, 1e-12, 1.0 - 1e-12)
    U3 = U_clipped.reshape(n_ind, n_draws, n_dim)
    return np.asarray(stats.norm.ppf(U3), dtype=float)
