"""Multivariate normal draws that one seed determines on every platform.

``numpy.random.Generator.multivariate_normal`` factors the covariance by SVD
unless told otherwise. Singular vectors are defined up to sign, and the sign
is the LAPACK build's choice, so the same seed gave one stream on macOS and
another on Linux. Both are draws from the right distribution, but a seeded
result could not be reproduced on another machine.

The lower Cholesky factor with a non-negative diagonal is unique, so these
draws agree across platforms up to rounding.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

__all__ = ["cholesky_psd", "draw_mvn"]

# A pivot this small against the largest variance is rounding, not variance.
_PIVOT_RTOL = 1e-12


def cholesky_psd(cov: np.ndarray) -> np.ndarray:
    """Lower ``L`` with ``L L' = cov`` for a positive semi-definite ``cov``.

    A direction without variance gets a zero column, where
    ``np.linalg.cholesky`` raises. A pivot that is negative beyond rounding
    means ``cov`` is not a covariance matrix: it is set to zero and a
    ``RuntimeWarning`` says so, as NumPy does for its own draws.
    """
    a = np.asarray(cov, dtype=float)
    a = (a + a.T) / 2.0
    try:
        return np.asarray(np.linalg.cholesky(a))
    except np.linalg.LinAlgError:
        pass
    p = a.shape[0]
    tol = _PIVOT_RTOL * max(float(np.max(np.abs(np.diag(a)), initial=0.0)), 0.0)
    L = np.zeros_like(a)
    indefinite = False
    for j in range(p):
        pivot = a[j, j] - L[j, :j] @ L[j, :j]
        if pivot <= tol:
            indefinite = indefinite or pivot < -1e4 * tol
            continue
        L[j, j] = np.sqrt(pivot)
        L[j + 1 :, j] = (a[j + 1 :, j] - L[j + 1 :, :j] @ L[j, :j]) / L[j, j]
    if indefinite:
        warnings.warn(
            "covariance is not positive semi-definite; the directions with "
            "negative variance are drawn without noise.",
            RuntimeWarning,
            stacklevel=3,
        )
    return np.asarray(L)


def draw_mvn(
    rng: np.random.Generator,
    mean: np.ndarray,
    cov: np.ndarray,
    size: Optional[int] = None,
) -> np.ndarray:
    """``N(mean, cov)`` draws: ``(p,)``, or ``(size, p)`` with ``size``."""
    mu = np.asarray(mean, dtype=float)
    L = cholesky_psd(cov)
    if size is None:
        return np.asarray(mu + L @ rng.standard_normal(mu.size))
    return np.asarray(mu + rng.standard_normal((int(size), mu.size)) @ L.T)
