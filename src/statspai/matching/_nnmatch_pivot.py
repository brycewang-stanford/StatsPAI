"""Which bias-adjustment covariate ``teffects nnmatch`` omits.

When the matched units of one arm make the bias-adjustment regression
rank deficient, Stata's ``teffects nnmatch, biasadj()`` does not omit the
later member of the dependent set (the ``_rmcoll`` rule that
:func:`statspai.core._collinear.independent_columns` follows). Black-box
runs against Stata 18 (``tests/test_b6_matching_nnmatch_pivot.py``) are
reproduced by a pivoted sweep instead: on the weighted, mean-centred
cross-product of the covariates over the rows with positive weight, the
covariate with the largest remaining (residual) sum of squares is swept
next, and the covariates left when every remaining one is explained are
the omitted ones. A covariate built as an average of others (a composite
score next to its subscales) is therefore the one omitted, wherever it
sits in the list.

Where two candidates leave exactly the same residual (a full set of
category indicators: once one is swept the others are mirror images),
Stata's pick is decided by floating-point rounding and no rule
reproduces it. This module then keeps the one listed first, so the
result is deterministic.
"""

from __future__ import annotations

from typing import List

import numpy as np

#: a covariate is explained once less than this share of its centred sum
#: of squares is left (the tolerance of ``core._collinear``)
_TOL = 1e-9
#: residuals this close (relative) count as tied
_TIE = 1e-9


def stata_pivot_order(X: np.ndarray, w: np.ndarray) -> List[int]:
    """Scan order of the columns of ``X`` that mimics Stata's omission.

    Parameters
    ----------
    X : np.ndarray
        ``(n, k)`` covariates of the regression, without the constant.
    w : np.ndarray
        Length-``n`` regression weights; rows with ``w <= 0`` are ignored.

    Returns
    -------
    list of int
        Column positions: the swept covariates in pivot order, then the
        explained remainder in their original order. Feeding this
        order to :func:`statspai.core._collinear.independent_columns`
        (after the constant) omits the remainder.
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    use = w > 0
    A = X[use]
    ww = w[use]
    k = A.shape[1]
    if k == 0 or ww.sum() <= 0:
        return list(range(k))
    M = A - (ww @ A) / ww.sum()
    C = M.T @ (ww[:, None] * M)
    base = np.diag(C).copy()
    remaining = list(range(k))
    order: List[int] = []
    while remaining:
        live = [j for j in remaining if C[j, j] > _TOL * base[j]]
        if not live:
            break
        top = max(C[j, j] for j in live)
        # earliest listed among the (near-)tied largest residuals
        pick = next(j for j in live if C[j, j] >= top * (1.0 - _TIE))
        order.append(pick)
        remaining.remove(pick)
        col = C[:, pick].copy()
        C = C - np.outer(col, col) / col[pick]
    return order + remaining


__all__ = ["stata_pivot_order"]
