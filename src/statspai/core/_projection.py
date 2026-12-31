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

:class:`TallGram` keeps the factor, so that an estimator that projects on one
design many times (2SLS, LIML and their diagnostics) forms ``W'W`` once.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from .._deferred import sparse
from ._linalg import lstsq as _lstsq

#: smallest Cholesky pivot of the unit-length cross-product that the
#: normal-equations route accepts (a column with at least one millionth of
#: its sum of squares left after the columns before it)
_MIN_PIVOT = 1e-3

#: rows per column below which the SVD is cheap enough to keep
_TALL = 8

#: ``n * k * k`` from which an estimator takes :class:`TallGram` in place of
#: its orthogonal factorisation. Below it the factorisation costs a few
#: milliseconds, so the two routes are not worth telling apart there.
_LARGE = 2e7


def _certified_cholesky(
    gram: np.ndarray, min_pivot: float = _MIN_PIVOT
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(L, length)`` with ``L L' = gram`` after scaling to unit columns.

    ``None`` when a column is zero or not finite, the matrix is not positive
    definite, or a pivot is below ``min_pivot`` (see the module docstring).
    """
    length = np.sqrt(np.diag(gram))
    if not np.all(np.isfinite(length)) or not np.all(length > 0):
        return None
    try:
        chol = np.linalg.cholesky(gram / np.outer(length, length))
    except np.linalg.LinAlgError:
        return None
    if not np.diag(chol).min() >= min_pivot:
        return None
    return chol, length


def weighted_gram(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``X' diag(w) X`` for ``w >= 0``, by blocks of rows through BLAS."""
    k = X.shape[1]
    root = np.sqrt(weights)
    out = np.zeros((k, k))
    step = 32_768
    for lo in range(0, X.shape[0], step):
        part = X[lo : lo + step] * root[lo : lo + step, None]
        out += part.T @ part
    return out


#: A column is recentred when its mean is more than this many standard deviations.
FAR_FROM_ZERO = 1e3


def _far_columns(
    X: np.ndarray, low: np.ndarray, high: np.ndarray, far: float
) -> List[int]:
    """Columns whose mean is above ``far`` standard deviations."""
    # sd >= range / sqrt(2 n): only candidates need the sd itself
    near = np.maximum(np.abs(low), np.abs(high)) * np.sqrt(2.0 * X.shape[0])
    return [
        int(j)
        for j in np.flatnonzero((high > low) & (near > far * (high - low)))
        if abs(X[:, j].mean()) > far * X[:, j].std()
    ]


def origin_shift(X: np.ndarray, far: float = FAR_FROM_ZERO) -> Optional[np.ndarray]:
    """What to subtract from each column before fixed effects are absorbed.

    ``None`` when no column is far from zero, so that every other design is
    computed as before to the last bit; otherwise the mean of the columns
    that are, and zero for the rest. Fixed effects absorb the shift, so it
    changes neither the residualised columns nor the slopes. It matters
    because an iterative projection stops at a fraction of ``max|x|``: for a
    Unix timestamp that varies by days, ``1e-8 * max|x|`` is 17 seconds of
    slack, and rounding takes the rest (``sp.hdfe_ols`` was off by half).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        return None
    columns = _far_columns(X, X.min(axis=0), X.max(axis=0), far)
    if not columns:
        return None
    shift = np.zeros(X.shape[1])
    shift[columns] = X[:, columns].mean(axis=0)
    return shift


def recentre(
    X: np.ndarray, far: float = FAR_FROM_ZERO
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """``(X T, T)`` for a design with an intercept and columns far from zero.

    A Unix timestamp has a mean of 1.7e9 and may vary by a few units only:
    next to the intercept the normal equations then have no correct digit.
    Subtracting the mean is exact in floating point and changes nothing but
    the intercept, so the fit runs on ``X T`` and ``b = T c``,
    ``V = T V_c T'`` are the numbers of the original columns.

    ``(X, None)`` where there is nothing to do, so that every other design
    is computed as before to the last bit. ``far`` is the ratio of mean to
    standard deviation from which a column counts as far from zero; an
    estimator with numeric derivatives needs a smaller one than least squares.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] < 2 or X.shape[0] < 2:
        return X, None
    low, high = X.min(axis=0), X.max(axis=0)
    ones = np.flatnonzero((low == high) & (low != 0.0))
    if ones.size != 1:
        return X, None
    columns = _far_columns(X, low, high, far)
    if not columns:
        return X, None
    T = np.eye(X.shape[1])
    Z = X.copy(order="K")
    for j in columns:
        m = float(X[:, j].mean())
        Z[:, j] -= m
        T[ones[0], j] = -m / low[ones[0]]
    return Z, T


def recentre_unless(X: np.ndarray, tested: Any) -> np.ndarray:
    """``recentre(X)`` for a test on the columns ``tested``.

    The test of a slope does not depend on the origin of any column; that of
    the intercept does, so the design is then left as it is.
    """
    Z, T = recentre(X)
    if T is None or not np.array_equal(T[tested], np.eye(T.shape[0])[tested]):
        return np.asarray(X, dtype=np.float64)
    return Z


def is_least_squares_fit(X: np.ndarray, y: np.ndarray, coef: np.ndarray) -> bool:
    """Whether ``coef`` is the least-squares solution of ``y`` on ``X``.

    The two fits are compared by their fitted values, relative to the spread
    of ``y``. Coefficients cannot be compared with one tolerance when their
    columns are in different units: the constant of a fit with a Unix
    timestamp is of the order 1e9 and would hide any other difference.
    """
    near, _ = recentre(X)
    length = np.linalg.norm(near, axis=0)
    near = near / np.where(length > 0, length, 1.0)
    best = near @ _lstsq(near, y, rcond=None)[0]
    gap = float(np.max(np.abs(best - X @ coef), initial=0.0))
    spread = float(np.max(np.abs(y - np.mean(y)), initial=0.0))
    rounding = float(np.max(np.abs(X) @ np.abs(coef), initial=0.0))
    return gap <= 1e-6 * spread + 1e-12 * rounding


class TallGram:
    """Least squares on one tall design, its cross-product formed once.

    Built by :meth:`of`, which returns ``None`` for a design that is small,
    short, rank deficient or ill conditioned; the caller then keeps its
    orthogonal factorisation. Every solve is followed by one step of
    refinement on the residuals, so the coefficients carry the error of a
    backward-stable solver and not that of the normal equations.
    """

    __slots__ = ("W", "gram", "chol", "length", "_inverse")

    def __init__(
        self, W: np.ndarray, gram: np.ndarray, chol: np.ndarray, length: np.ndarray
    ) -> None:
        self.W, self.gram, self.chol, self.length = W, gram, chol, length
        self._inverse: Optional[np.ndarray] = None

    @classmethod
    def of(cls, W: np.ndarray, gram: Optional[np.ndarray] = None) -> "TallGram | None":
        """The factor of ``W``, or ``None`` when the route does not apply."""
        W = np.asarray(W, dtype=float)
        if W.ndim != 2 or W.shape[1] == 0 or W.shape[0] < _TALL * W.shape[1]:
            return None
        if W.size * W.shape[1] < _LARGE:
            return None
        if gram is None:
            gram = W.T @ W
        factor = _certified_cholesky(gram)
        return None if factor is None else cls(W, gram, *factor)

    def leading(self, k: int) -> "TallGram | None":
        """The factor of the first ``k`` columns, at no further cost."""
        if k == 0:
            return None
        return TallGram(
            self.W[:, :k], self.gram[:k, :k], self.chol[:k, :k], self.length[:k]
        )

    def solve(self, B: np.ndarray) -> np.ndarray:
        """``(W'W)^{-1} B``."""
        scale = self.length[:, None] if B.ndim == 2 else self.length
        out: np.ndarray = cho_solve((self.chol, True), B / scale) / scale
        return out

    def fit(self, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Coefficients and residuals of the regression of ``M`` on ``W``."""
        M = np.asarray(M, dtype=float)
        coef = self.solve(self.W.T @ M)
        resid = M - self.W @ coef
        step = self.solve(self.W.T @ resid)
        return coef + step, np.asarray(resid - self.W @ step, dtype=float)

    def residualize(self, M: np.ndarray) -> np.ndarray:
        """Residuals of ``M`` on ``W``."""
        return self.fit(M)[1]

    def project(self, M: np.ndarray) -> np.ndarray:
        """Fitted values of ``M`` on ``W``."""
        return np.asarray(np.asarray(M, dtype=float) - self.fit(M)[1], dtype=float)

    def inverse(self) -> np.ndarray:
        """``(W'W)^{-1}``, symmetric."""
        if self._inverse is None:
            half = solve_triangular(
                self.chol,
                np.diag(1.0 / self.length),
                lower=True,
                check_finite=False,
            )
            self._inverse = np.asarray(half.T @ half, dtype=float)
        return self._inverse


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
    factor = _certified_cholesky(W.T @ W)
    if factor is None:
        return None
    chol, length = factor
    scale = length[:, None] if M.ndim == 2 else length
    out = M
    for _ in range(2):
        coef = cho_solve((chol, True), (W.T @ out) / scale) / scale
        out = out - W @ coef
    return np.asarray(out, dtype=float)


def unit_lstsq(W: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of ``M`` on ``W``, solved on unit columns.

    ``numpy.linalg.lstsq`` discards directions whose singular value is below
    ``n * eps`` times the largest one, so on a design with a constant and a
    Unix timestamp it drops the constant, or the timestamp's variation, once
    ``n`` is in the thousands. With columns of unit length the cut-off
    measures dependence and not units.
    """
    length = np.sqrt(np.einsum("ij,ij->j", W, W))
    length = np.where(length > 0, length, 1.0)
    coef = _lstsq(W / length, M, rcond=None)[0]
    return np.asarray(coef / (length[:, None] if M.ndim == 2 else length))


def whitener(X: np.ndarray) -> np.ndarray:
    """Upper triangular ``T`` such that the columns of ``X T`` are orthonormal.

    Estimators that solve in ``X T`` and map back with ``T`` lose digits in
    proportion to the condition number of the unit-length columns, and not to
    the square of the condition number of the raw ones. With a constant and a
    Unix timestamp that is the difference between twelve digits and none.
    Raises ``LinAlgError`` when a column is zero or an exact combination of
    the ones before it, as ``numpy.linalg.inv`` of the cross-product may.
    """
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    if X.shape[0] < k:
        raise np.linalg.LinAlgError("fewer rows than columns")
    length = np.sqrt(np.einsum("ij,ij->j", X, X))
    if not np.all(np.isfinite(length)) or not np.all(length > 0):
        raise np.linalg.LinAlgError("a column is zero or not finite")
    if X.shape[0] >= _TALL * k and X.size * k >= _LARGE:
        # Cholesky twice: the second pass removes what the first one, on a
        # certified cross-product, leaves away from orthonormal
        factor = _certified_cholesky(X.T @ X)
        if factor is not None:
            first = solve_triangular(factor[0].T, np.eye(k), lower=False)
            first /= factor[1][:, None]
            basis = X @ first
            again = np.linalg.cholesky(basis.T @ basis)
            return np.asarray(
                first @ solve_triangular(again.T, np.eye(k), lower=False),
                dtype=float,
            )
    R = np.linalg.qr(X / length, mode="r")
    if not np.all(np.diag(R) != 0):
        raise np.linalg.LinAlgError("Singular matrix")
    inverse = solve_triangular(R, np.eye(k), lower=False, check_finite=False)
    return np.asarray(inverse / length[:, None], dtype=float)


def gram_inverse(X: np.ndarray) -> np.ndarray:
    """``(X'X)^{-1}`` through :func:`whitener`."""
    T = whitener(X)
    return np.asarray(T @ T.T, dtype=float)


def residualize(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Residuals from the least-squares regression of ``M`` on ``W``."""
    W = np.asarray(W, dtype=float)
    if W.size == 0 or W.shape[1] == 0:
        return np.asarray(M)
    fast = gram_residualize(M, W)
    if fast is not None:
        return fast
    M = np.asarray(M, dtype=float)
    return np.asarray(M - W @ unit_lstsq(W, M), dtype=float)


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
