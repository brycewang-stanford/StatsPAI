"""Penalised GLMs on a sparse (or dense) design, by coordinate descent.

The solver of :func:`statspai.gamma_lasso`, :func:`statspai.dmr` and the
scipy-sparse input of :func:`statspai.glmnet`: minimises

``-loglik(a + X b + offset) / n + sum_j l1_j |b_j| + sum_j l2_j b_j^2 / 2``

for a Gaussian, binomial or Poisson outcome. The columns are visited in
compressed-column form, so a sweep costs the number of non-zeros. They are
never centred: the weighted column means enter the updates instead, which is
the same iteration as on centred columns and keeps the matrix sparse.

The compiled loops are in ``_sparse_glm_cd``, which is loaded on the first fit:
``import statspai`` must not load numba.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, xlogy

from .._deferred import sparse
from ..exceptions import DataInsufficient, MethodIncompatibility

FAMILIES = ("gaussian", "binomial", "poisson")


@dataclass
class Design:
    """A regressor matrix in compressed-column form with its moments."""

    csc: Any
    names: List[str]

    def __post_init__(self) -> None:
        M = sparse.csc_matrix(self.csc, dtype=float)
        M.sort_indices()
        self.csc = M
        self.n, self.p = M.shape
        self.mean = np.asarray(M.mean(axis=0)).ravel()
        sq = np.asarray(M.multiply(M).mean(axis=0)).ravel()
        var = sq - self.mean**2
        # a constant column: rounding leaves a variance of order eps * mean^2
        var[var <= 1e-14 * np.maximum(sq, 1e-300)] = 0.0
        self.sd = np.sqrt(var)
        self.indptr = M.indptr.astype(np.int64)
        self.indices = M.indices.astype(np.int64)
        self.values = M.data

    def rows(self, mask: np.ndarray) -> "Design":
        return Design(self.csc[np.flatnonzero(mask)], self.names)

    def dot(self, b: np.ndarray) -> np.ndarray:
        return np.asarray(self.csc @ b)

    def tdot(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(self.csc.T @ u)


def is_matrix(data: Any) -> bool:
    """A scipy sparse matrix or a two-dimensional array, not a DataFrame."""
    return sparse.issparse(data) or (isinstance(data, np.ndarray) and data.ndim == 2)


def matrix_names(p: int, x: Optional[Sequence[str]], function: str) -> List[str]:
    if x is None:
        return [f"x{j}" for j in range(p)]
    names = [x] if isinstance(x, str) else [str(v) for v in x]
    if len(names) != p:
        raise MethodIncompatibility(
            f"{function}: x holds {len(names)} names for {p} columns.",
            recovery_hint="With a matrix, x names every column, or is None.",
        )
    return names


def read_matrix(
    data: Any, y: Any, x: Optional[Sequence[str]], function: str
) -> Tuple[Design, np.ndarray, np.ndarray]:
    """``(design, outcome, rows kept)`` for matrix input: ``y`` is a vector
    and ``x`` the column names. Rows with a missing outcome are dropped."""
    if isinstance(y, str):
        raise MethodIncompatibility(
            f"{function}: with a matrix of predictors, y must be the vector "
            "of outcomes, not a name.",
            recovery_hint="Pass y=outcome_array (one value per row).",
        )
    M = sparse.csr_matrix(data, dtype=float)
    yv = np.asarray(y, dtype=float).ravel()
    if len(yv) != M.shape[0]:
        raise MethodIncompatibility(
            f"{function}: y has {len(yv)} values for {M.shape[0]} rows.",
            recovery_hint="One outcome per row of the matrix.",
        )
    if not np.all(np.isfinite(M.data)):
        raise MethodIncompatibility(
            f"{function}: the matrix holds missing or infinite values.",
            recovery_hint="Drop or impute those rows first.",
        )
    names = matrix_names(M.shape[1], x, function)
    keep = np.isfinite(yv)
    return Design(M[np.flatnonzero(keep)], names), yv[keep], keep


def read_frame(
    data: pd.DataFrame, cols: Sequence[str], x: Sequence[str], function: str
) -> Tuple[Design, np.ndarray]:
    """``(design, rows kept)`` from the columns ``x`` of a DataFrame; rows
    with a missing value in ``cols`` (which include ``x``) are dropped.
    pandas sparse columns are read without being made dense."""
    keep = data[list(cols)].notna().all(axis=1).to_numpy()
    part = data.loc[keep, list(x)]
    if all(isinstance(t, pd.SparseDtype) for t in part.dtypes):
        M = part.sparse.to_coo().tocsc().astype(float)
    else:
        try:
            M = sparse.csc_matrix(part.to_numpy(dtype=float))
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                f"{function}: the predictors must be numeric.",
                recovery_hint="Encode categorical predictors as indicators.",
            ) from exc
    if M.shape[0] < 3:
        raise DataInsufficient(f"{function}: fewer than three complete rows.")
    return Design(M, list(x)), keep


def deviance(y: np.ndarray, eta: np.ndarray, family: str) -> float:
    """Deviance (twice the gap to the saturated log likelihood); for a
    Gaussian outcome the residual sum of squares."""
    if family == "gaussian":
        return float(np.sum((y - eta) ** 2))
    if family == "binomial":
        # log(1 + exp(eta)) without overflow; y may be a share in [0, 1]
        ll = y * eta - np.logaddexp(0.0, eta)
        sat = xlogy(y, y) + xlogy(1.0 - y, 1.0 - y)
        return float(2.0 * np.sum(sat - ll))
    with np.errstate(over="ignore"):
        mu = np.exp(eta)
    return float(2.0 * np.sum(xlogy(y, y) - y - (y * eta - mu)))


def mean_response(eta: np.ndarray, family: str) -> np.ndarray:
    if family == "binomial":
        return np.asarray(expit(eta))
    if family == "poisson":
        return np.asarray(np.exp(eta))
    return np.asarray(eta)


class Solver:
    """Penalised fits of one outcome on one design, warm started."""

    def __init__(
        self,
        design: Design,
        y: np.ndarray,
        family: str,
        *,
        intercept: bool = True,
        offset: Optional[np.ndarray] = None,
        tol: float = 1e-10,
        max_iter: int = 100_000,
    ) -> None:
        self.d, self.y, self.family = design, y, family
        self.n = design.n
        self.intercept, self.max_iter = intercept, max_iter
        self.offset = np.zeros(self.n) if offset is None else offset
        self.tol = tol
        self._m, self._h = np.empty(design.p), np.empty(design.p)
        self._sw = 0.0
        self._const_w: Optional[np.ndarray] = None
        if family == "gaussian":
            self._const_w = np.ones(self.n)
            self._weights(self._const_w)
            self.scale = float(np.var(y - self.offset)) or 1.0
        else:
            self.scale = 1.0

    def _weights(self, w: np.ndarray) -> None:
        from ._sparse_glm_cd import _moments

        d = self.d
        self._sw = _moments(
            d.indptr, d.indices, d.values, w, self.intercept, self._m, self._h
        )
        # constant columns stay out of the fit
        self._h[d.sd <= 0.0] = 0.0

    def eta(self, a: float, b: np.ndarray) -> np.ndarray:
        return np.asarray(a + self.offset + self.d.dot(b))

    def gradient(self, eta: np.ndarray) -> np.ndarray:
        """``X'(y - mu) / n``, the score of the coefficients."""
        u = self.y - mean_response(eta, self.family)
        return np.asarray(self.d.tdot(u) / self.n)

    def curvature(self) -> np.ndarray:
        """Centred weighted sums of squares over ``n`` at the last fit."""
        return np.asarray(self._h / self.n)

    def _inner(
        self,
        w: np.ndarray,
        r: np.ndarray,
        b: np.ndarray,
        l1: np.ndarray,
        l2: np.ndarray,
        tol: float,
    ) -> Tuple[float, int]:
        from ._sparse_glm_cd import _cd_csc

        d, shift = self.d, 0.0
        if self.intercept:
            shift = float(w @ r) / self._sw
            r -= shift
        c, it = _cd_csc(
            d.indptr,
            d.indices,
            d.values,
            w,
            self._sw,
            self._m,
            self._h,
            r,
            b,
            l1 * self.n,
            l2 * self.n,
            tol,
            self.max_iter,
        )
        return shift - c, it

    def fit(
        self, a: float, b: np.ndarray, l1: np.ndarray, l2: np.ndarray
    ) -> Tuple[float, np.ndarray, bool]:
        """Minimiser from the start ``(a, b)``."""
        b = b.copy()
        # tol is the largest change of a standardised linear index
        if self.family == "gaussian":
            assert self._const_w is not None
            r = self.y - self.eta(a, b)
            tol = self.tol**2 * self.scale * self.n
            da, it = self._inner(self._const_w, r, b, l1, l2, tol)
            return a + da, b, it > 0

        def objective(eta: np.ndarray, beta: np.ndarray) -> float:
            pen = float(l1 @ np.abs(beta) + 0.5 * l2 @ beta**2)
            return float(deviance(self.y, eta, self.family) / (2.0 * self.n) + pen)

        eta = self.eta(a, b)
        value = objective(eta, b)
        for _ in range(200):
            mu = mean_response(eta, self.family)
            w = mu * (1.0 - mu) if self.family == "binomial" else mu
            w = np.maximum(w, 1e-10 * max(float(w.max()), 1e-10))
            self._weights(w)
            r = (self.y - mu) / w
            new = b.copy()
            da, it = self._inner(w, r, new, l1, l2, self.tol**2 * 1e-2 * self.n)
            step_a, step_b = da, new - b
            step = self.eta(step_a, step_b) - self.offset
            size, t = float(np.sqrt(np.mean(w * step**2))), 1.0
            while True:
                eta_new = eta + t * step
                val = objective(eta_new, b + t * step_b)
                if np.isfinite(val) and val <= value + 1e-12 * (abs(value) + 1.0):
                    break
                t /= 2.0
                if t < 1e-10:
                    return a, b, size < 1e-6
            a, eta, value = a + t * step_a, eta_new, val
            # a full step lands exactly on the zeros of the inner problem
            b = new if t == 1.0 else b + t * step_b
            if t == 1.0 and size < self.tol * 10.0:
                return a, b, it > 0
        return a, b, False

    def null(self, free: np.ndarray) -> Tuple[float, np.ndarray, bool]:
        """The fit with only the intercept and the ``free`` columns."""
        l1 = np.where(free, 0.0, 1e300)
        a = 0.0
        if self.intercept:
            if self.family == "gaussian":
                a = float(np.mean(self.y - self.offset))
            elif self.family == "binomial":
                p = float(np.clip(self.y.mean(), 1e-6, 1 - 1e-6))
                a = float(np.log(p / (1 - p)))
            else:
                a = float(np.log(self.y.sum() / np.exp(self.offset).sum()))
        return self.fit(a, np.zeros(self.d.p), l1, np.zeros(self.d.p))
