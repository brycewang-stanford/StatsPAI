"""One gamma-lasso path on one design (shared by ``gamma_lasso`` and ``dmr``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import gamma as gamma_dist

from ._sparse_glm import Design, Solver, deviance


@dataclass
class GammaPath:
    """Arrays along the path, one row per penalty."""

    lambdas: np.ndarray
    a0: np.ndarray
    beta: np.ndarray
    deviance: np.ndarray
    df: np.ndarray
    converged: bool
    n: int
    family: str

    def minus2ll(self) -> np.ndarray:
        """``-2 log L`` up to a constant: ``n log(RSS / n)`` for a Gaussian
        outcome (the variance profiled out), the deviance otherwise."""
        if self.family == "gaussian":
            with np.errstate(divide="ignore"):
                return np.asarray(self.n * np.log(self.deviance / self.n))
        return self.deviance

    def criterion(self, name: str) -> np.ndarray:
        """AIC, BIC or the corrected AIC of Hurvich and Tsai."""
        m, d, n = self.minus2ll(), self.df, float(self.n)
        if name == "aic":
            return np.asarray(m + 2.0 * d)
        if name == "bic":
            return np.asarray(m + np.log(n) * d)
        room = n - d - 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            out = m + 2.0 * d * n / room
        return np.where(room > 0, out, np.inf)


def gamma_path(
    d: Design,
    y: np.ndarray,
    family: str,
    gamma: float,
    penalty_factor: np.ndarray,
    *,
    lambdas: Optional[np.ndarray] = None,
    n_lambda: int = 100,
    ratio: float = 0.01,
    standardize: bool = True,
    offset: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 100_000,
) -> GammaPath:
    """Fit the path. ``penalty_factor`` multiplies the penalty of each
    column; with ``standardize`` it is further multiplied by the standard
    deviation (divisor ``n``)."""
    # The constant takes up the level of the offset: beside one of 40 the
    # search of a logit starts where every probability is 0 or 1.
    level = 0.0 if offset is None else float(np.mean(offset))
    if offset is not None:
        offset = offset - level
    s = Solver(d, y, family, offset=offset, tol=tol, max_iter=max_iter)
    cost = penalty_factor * (d.sd if standardize else 1.0)
    free = cost <= 0.0
    pen = ~free & (d.sd > 0.0)
    a, b, ok = s.null(free)
    eta = s.eta(a, b)
    score = np.abs(s.gradient(eta))
    start = score.copy()  # |score| of each column while its coefficient is zero
    auto = lambdas is None
    if lambdas is None:
        top = float((score[pen] / cost[pen]).max()) if pen.any() else 1.0
        lambdas = np.geomspace(top, ratio * top, int(n_lambda))
    T = len(lambdas)
    A, B = np.empty(T), np.zeros((T, d.p))
    dev, df = np.empty(T), np.empty(T)
    zero = np.zeros(d.p)
    for t, lam in enumerate(lambdas):
        weight = 1.0 / (1.0 + gamma * np.abs(b))
        if not (auto and t == 0):  # the null model solves the first one
            a, b, good = s.fit(a, b, lam * cost * weight, zero)
            ok = ok and good
        eta = s.eta(a, b)
        dev[t] = deviance(y, eta, family)
        score = np.abs(s.gradient(eta))
        start = np.where(b == 0.0, score, start)
        A[t], B[t] = a, b
        df[t] = 1.0 + float(free.sum())
        if gamma <= 0.0:
            df[t] += np.count_nonzero(b[pen])
        elif lam <= 0.0:
            df[t] += float(pen.sum())
        elif pen.any():
            # Prior probability that the penalty of the column is below its
            # score at zero: a Gamma(n lam / gamma, 1 / gamma) penalty on the
            # standardised coefficient, in units of the dispersion.
            phi = dev[t] / d.n if family == "gaussian" else 1.0
            z = start[pen] / cost[pen] * d.n / phi
            shape = d.n * lam / (gamma * phi)
            df[t] += float(gamma_dist.cdf(z, shape, scale=gamma).sum())
    return GammaPath(np.asarray(lambdas), A - level, B, dev, df, ok, d.n, family)
