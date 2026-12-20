"""Power-of-two rescaling so that optimisers do not see the units of the data.

A likelihood maximised with bounds, start values, stopping rules or
finite-difference steps in fixed units gives different answers for the same
data in dollars and in thousands of dollars.  The estimators that use these
helpers divide the outcome or the covariates by the scales returned here, fit,
and map the estimates and their covariance back.

The scales are powers of two, so the division is exact. Those of
:func:`unit_scale` and :func:`column_scales` are 1 for a column whose size is
already within ``[lo, hi]``: ordinary data are fitted exactly as they are.
:func:`binary_scale` and :func:`column_sizes` always scale to the nearest power.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "binary_scale",
    "column_scales",
    "column_sizes",
    "unit_scale",
    "unscale_matrix",
]


def binary_scale(size: Any) -> np.ndarray:
    """The power of two nearest (in ratio) to each entry; 1 for 0, inf, NaN.

    Dividing by it changes the exponent of a floating point number and none
    of its digits: the arithmetic on rescaled data is the same whatever power
    of two the data were multiplied by.

    Examples
    --------
    >>> from statspai.core._units import binary_scale
    >>> binary_scale([0.9, 1000.0, 0.0]).tolist()
    [1.0, 1024.0, 1.0]
    """
    size = np.asarray(size, dtype=float)
    ok = np.isfinite(size) & (size > 0)
    mantissa, exponent = np.frexp(np.where(ok, size, 1.0))
    exponent = exponent - (mantissa < np.sqrt(0.5))
    return np.asarray(np.where(ok, np.ldexp(1.0, exponent), 1.0))


def column_sizes(X: np.ndarray) -> np.ndarray:
    """:func:`binary_scale` of the root mean square of each column."""
    return binary_scale(np.sqrt(np.mean(np.asarray(X, dtype=float) ** 2, axis=0)))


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
