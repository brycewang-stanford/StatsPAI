"""Power-of-two rescaling so that optimisers do not see the units of the data.

A likelihood maximised with bounds, start values, stopping rules or
finite-difference steps in fixed units gives different answers for the same
data in dollars and in thousands of dollars.  The estimators that use these
helpers divide the outcome or the covariates by the scales returned here, fit,
and map the estimates and their covariance back.

The scales are powers of two, so the division is exact, and they are 1 for a
column whose size is already within ``[lo, hi]``: ordinary data are fitted
exactly as they are.
"""

from __future__ import annotations

import numpy as np


def unit_scale(s: float, lo: float, hi: float) -> float:
    """Nearest power of two to ``s``, or 1 when ``s`` is within ``[lo, hi]``."""
    if not np.isfinite(s) or s <= 0.0 or lo <= s <= hi:
        return 1.0
    return float(2.0 ** np.round(np.log2(s)))


def column_scales(
    X: np.ndarray,
    lo: float = 2.0**-4,
    hi: float = 2.0**4,
    *,
    centred: bool = False,
) -> np.ndarray:
    """:func:`unit_scale` of the size of each column of ``X``.

    The size is the root mean square, or with ``centred=True`` the standard
    deviation.  Constant columns get 1.
    """
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.ones(X.shape[1])
    sd = X.std(axis=0)
    size = sd if centred else np.sqrt(np.mean(X * X, axis=0))
    # A constant column has an SD of rounding size only.
    constant = sd <= 1e-12 * np.abs(X).max(axis=0)
    return np.array(
        [1.0 if c else unit_scale(float(v), lo, hi) for c, v in zip(constant, size)]
    )


def unscale_matrix(M: np.ndarray, D: np.ndarray) -> np.ndarray:
    """``diag(D) M diag(D)``: the covariance of ``D * theta``."""
    return np.asarray(D[:, None] * M * D[None, :], dtype=float)
