"""Working models for a mediator or a post-treatment confounder.

``fit_density(X, v, w, family)`` returns an object whose ``pdf(X, v)`` is the
fitted probability (density) of the values ``v`` at the regressors ``X``.
The weighting estimators need it at counterfactual regressors, so the design
matrix is always passed in.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.special import gammaln

from .._deferred import stats
from ..exceptions import ConvergenceFailure, MethodIncompatibility
from . import _med_core as mc

FAMILIES = ("logit", "ologit", "poisson", "linear")


class Density:
    """A fitted conditional distribution."""

    def __init__(
        self,
        family: str,
        beta: np.ndarray,
        sigma: float = 1.0,
        cuts: Optional[np.ndarray] = None,
        levels: Optional[np.ndarray] = None,
    ) -> None:
        self.family, self.beta, self.sigma = family, beta, sigma
        self.cuts, self.levels = cuts, levels

    def pdf(self, X: np.ndarray, v: np.ndarray) -> np.ndarray:
        eta = X @ self.beta
        if self.family == "logit":
            p = mc.expit(eta)
            return np.asarray(np.where(v == 1, p, 1.0 - p))
        if self.family == "linear":
            return np.asarray(stats.norm.pdf(v, loc=eta, scale=self.sigma))
        if self.family == "poisson":
            return np.asarray(np.exp(v * eta - np.exp(eta) - gammaln(v + 1.0)))
        assert self.cuts is not None and self.levels is not None
        upper = np.concatenate([self.cuts, [np.inf]])
        lower = np.concatenate([[-np.inf], self.cuts])
        k = np.searchsorted(self.levels, v)
        return np.asarray(mc.expit(upper[k] - eta) - mc.expit(lower[k] - eta))

    def mean(self, X: np.ndarray) -> np.ndarray:
        """``E[v | X]``."""
        eta = X @ self.beta
        if self.family == "linear":
            return np.asarray(eta)
        if self.family == "logit":
            return np.asarray(mc.expit(eta))
        if self.family == "poisson":
            return np.asarray(np.exp(eta))
        assert self.levels is not None
        out = np.zeros(len(eta))
        for v in self.levels:
            out += v * self.pdf(X, np.full(len(eta), v))
        return out


def default_family(v: np.ndarray) -> str:
    """``'logit'`` for a 0/1 variable, ``'linear'`` otherwise."""
    return "logit" if np.isin(v, (0.0, 1.0)).all() else "linear"


def check_family(v: np.ndarray, family: str, name: str, function: str) -> str:
    fam = mc.check_choice(family, FAMILIES, "model", function)
    bad = (
        (fam == "logit" and not np.isin(v, (0.0, 1.0)).all())
        or (fam == "poisson" and ((v < 0) | (v != np.round(v))).any())
        or (fam == "ologit" and len(np.unique(v)) > 30)
    )
    if bad:
        raise MethodIncompatibility(
            f"{function}: a {fam!r} model does not fit the values of {name!r}.",
            recovery_hint="'logit' needs 0/1, 'poisson' non-negative integers, "
            "'ologit' a few ordered levels, 'linear' a continuous variable.",
            diagnostics={"variable": name, "n_values": int(len(np.unique(v)))},
        )
    return fam


def _poisson(X: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(np.average(v, weights=w), 1e-8))
    for _ in range(100):
        mu = np.exp(X @ beta)
        H = (X * (w * mu)[:, None]).T @ X
        step = np.linalg.solve(H, X.T @ (w * (v - mu)))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-11 * (1.0 + np.max(np.abs(beta))):
            return beta
    raise ConvergenceFailure(
        "mediation: a Poisson model did not converge.",
        recovery_hint="Check the counts for extreme values.",
    )


def _ologit(X: np.ndarray, v: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Ordered logit through ``sp.ologit`` (cut points, no constant)."""
    import pandas as pd

    from ..regression.multinomial import ologit

    if np.ptp(w) > 1e-12:
        raise MethodIncompatibility(
            "mediation: the 'ologit' working model does not take weights.",
            recovery_hint="Dichotomize the variable or drop weights=.",
        )
    levels = np.unique(v)
    names = [f"x{j}" for j in range(1, X.shape[1])]
    frame = pd.DataFrame(X[:, 1:], columns=names)
    frame["v"] = np.searchsorted(levels, v)
    b = ologit(data=frame, y="v", x=names).params
    cuts = b[[c for c in b.index if str(c).startswith("/cut")]].to_numpy(dtype=float)
    beta = np.concatenate([[0.0], b[names].to_numpy(dtype=float)])
    return beta, cuts, levels


def fit_density(X: np.ndarray, v: np.ndarray, w: np.ndarray, family: str) -> Density:
    """Maximum-likelihood fit; ``X`` carries the constant in column 0."""
    if family == "logit":
        return Density(family, mc.logit_fit(X, v, w))
    if family == "poisson":
        return Density(family, _poisson(X, v, w))
    if family == "ologit":
        beta, cuts, levels = _ologit(X, v, w)
        return Density(family, beta, cuts=cuts, levels=levels)
    beta = mc.wls(X, v, w)
    r = v - X @ beta
    # root mean squared error with the degrees of freedom of the regression; a
    # row of weight zero is not an observation (R lm, Stata regress)
    used = w > 0
    dof = int(np.count_nonzero(used)) - X.shape[1]
    sigma = float(np.sqrt(np.sum(w * r * r) / np.mean(w[used]) / dof))
    return Density(family, beta, sigma=max(sigma, 1e-300))
