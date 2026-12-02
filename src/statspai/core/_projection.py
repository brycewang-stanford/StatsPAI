"""Residuals of a block of columns on a tall design, without an SVD.

``M - W (W'W)^{-1} W'M`` is what the IV fit and its diagnostics ask for a
dozen times per call, each time through ``numpy.linalg.lstsq`` (an SVD of
the ``n x k`` design). With ``n`` near a million and a hundred dummies that
is most of the run time. The cross-product ``W'W`` costs one BLAS call and
its Cholesky factor nothing, but solving the normal equations squares the
condition number of ``W``. Two things make it safe here:

* a certificate. The columns are scaled to unit length first, and the
  Cholesky factor of the scaled cross-product must have every diagonal
  entry above ``_MIN_PIVOT``. The squared entry is the share of a column
  left after projecting on the columns before it, computed to about
  ``k * eps``; a design that is ill conditioned enough for the normal
  equations to lose digits fails the test and takes the SVD as before.
* a second pass. The projection is applied twice. What the first pass
  leaves in the column space (of relative size ``cond^2 * eps``) is
  removed by the second, so the residuals are accurate to the square of
  that, below the error of the SVD route for any design that passes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve

#: smallest Cholesky pivot of the unit-length cross-product that the
#: normal-equations route accepts (a column with at least one millionth of
#: its sum of squares left after the columns before it)
_MIN_PIVOT = 1e-3

#: rows per column below which the SVD is cheap enough to keep
_TALL = 8


def gram_residualize(M: np.ndarray, W: np.ndarray) -> Optional[np.ndarray]:
    """Residuals of ``M`` on ``W`` by certified normal equations.

    Returns ``None`` when the certificate fails (short, rank-deficient or
    ill-conditioned ``W``, or non-finite entries); the caller then uses an
    orthogonal factorisation.
    """
    W = np.asarray(W, dtype=float)
    M = np.asarray(M, dtype=float)
    if W.ndim != 2 or W.shape[1] == 0 or W.shape[0] < _TALL * W.shape[1]:
        return None
    gram = W.T @ W
    length = np.sqrt(np.diag(gram))
    if not np.all(np.isfinite(length)) or not np.all(length > 0):
        return None
    try:
        chol = np.linalg.cholesky(gram / np.outer(length, length))
    except np.linalg.LinAlgError:
        return None
    if not np.diag(chol).min() >= _MIN_PIVOT:
        return None
    scale = length[:, None] if M.ndim == 2 else length
    out = M
    for _ in range(2):
        coef = cho_solve((chol, True), (W.T @ out) / scale) / scale
        out = out - W @ coef
    return np.asarray(out, dtype=float)


def residualize(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Residuals from the least-squares regression of ``M`` on ``W``."""
    W = np.asarray(W, dtype=float)
    if W.size == 0 or W.shape[1] == 0:
        return np.asarray(M)
    fast = gram_residualize(M, W)
    if fast is not None:
        return fast
    M = np.asarray(M, dtype=float)
    return np.asarray(M - W @ np.linalg.lstsq(W, M, rcond=None)[0], dtype=float)


def group_sums(values: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    """Column sums of ``values`` within each group, shape ``(n_groups, k)``.

    The same sums as ``np.add.at(out, codes, values)``, rows added in the
    same order, through one sparse product instead of an unbuffered ufunc
    loop (10 to 50 times faster on a wide score matrix).
    """
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    rows = np.asarray(codes)
    if rows.size and rows.min() < 0:  # numpy indexing counts those from the end
        rows = np.where(rows < 0, rows + int(n_groups), rows)
    pick = sparse.csr_matrix(
        (np.ones(n), (rows, np.arange(n))), shape=(int(n_groups), n)
    )
    out: np.ndarray = np.asarray(pick @ values)
    return out
