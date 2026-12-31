"""Generalized linear models on generated regressors: quasi-likelihood fits
and the covariance of stacked estimating equations.

:func:`statspai.rcal` and :func:`statspai.qvf` fit a GLM to a regressor that
an earlier step estimated. Stacking the estimating equations of the two steps,
``sum_i phi_i(theta) = 0``, gives the covariance ``A^{-1} B A^{-T}`` with
``A = sum d phi_i / d theta'`` and ``B = sum phi_i phi_i'``, which carries the
estimation error of the first step. ``A`` is exact: the equations are
complex-step safe.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..core.results import EconometricResults
from ..exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ..regression._complex_special import expit, norm_cdf

FAMILIES = (
    "gaussian",
    "logit",
    "probit",
    "cloglog",
    "poisson",
    "nbreg",
    "gamma",
)
_DISPERSED = ("gaussian", "gamma")
_ROOT_2PI = float(np.sqrt(2.0 * np.pi))


class Glm:
    """Mean, its derivative and the variance function, complex-safe. The
    link is the identity (``gaussian``), logit, probit, cloglog or the log
    (``poisson``, ``nbreg``, ``gamma``)."""

    def __init__(self, family: str, nb_alpha: float, who: str) -> None:
        key = {"normal": "gaussian", "binomial": "logit", "nbinomial": "nbreg"}.get(
            str(family).lower(), str(family).lower()
        )
        if key not in FAMILIES:
            raise MethodIncompatibility(
                f"sp.{who}: family must be one of {list(FAMILIES)}; got {family!r}.",
                recovery_hint="Use 'poisson' for a count and 'logit' for a 0/1 "
                "outcome.",
            )
        if not float(nb_alpha) > 0:
            raise MethodIncompatibility(
                f"sp.{who}: nb_alpha must be positive; got {nb_alpha!r}.",
                recovery_hint="Use family='poisson' without overdispersion.",
            )
        self.family, self.a, self.who = key, float(nb_alpha), who

    def parts(self, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(mu, d mu / d eta, V(mu))``."""
        f = self.family
        if f == "gaussian":
            one = np.ones_like(eta)
            return eta, one, one
        if f in ("logit", "probit", "cloglog"):
            if f == "logit":
                m = expit(eta)
                d = m * (1.0 - m)
            elif f == "probit":
                m, d = norm_cdf(eta), np.exp(-0.5 * eta * eta) / _ROOT_2PI
            else:
                d = np.exp(eta - np.exp(eta))
                m = -np.expm1(-np.exp(eta))
            return m, d, m * (1.0 - m)
        m = np.exp(eta)
        v = {"poisson": m, "gamma": m * m, "nbreg": m + self.a * m * m}[f]
        return m, m, v

    def check(self, y: np.ndarray) -> None:
        bad = ""
        if self.family in ("logit", "probit", "cloglog"):
            bad = "" if np.isin(y, (0.0, 1.0)).all() else "a 0/1 outcome"
        elif self.family in ("poisson", "nbreg"):
            bad = "" if (y >= 0).all() else "a non-negative outcome"
        elif self.family == "gamma":
            bad = "" if (y > 0).all() else "a positive outcome"
        if bad:
            raise MethodIncompatibility(
                f"sp.{self.who}: family={self.family!r} needs {bad}.",
                recovery_hint="Recode the outcome, or use family='gaussian'.",
            )

    def score(self, beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        m, d, v = self.parts(X @ beta)
        return np.asarray(X * ((y - m) * d / v)[:, None])

    def fit(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fisher scoring with step halving on the size of the score."""
        n, k = X.shape
        if self.family == "gaussian":
            return np.asarray(_lstsq(X, y, rcond=None)[0])
        # one scoring step from a working response gives the start
        if self.family in ("logit", "probit", "cloglog"):
            m0 = (y + 0.5) / 2.0
            e0 = (
                stats.norm.ppf(m0) if self.family == "probit" else np.log(m0 / (1 - m0))
            )
            if self.family == "cloglog":
                e0 = np.log(-np.log(1.0 - m0))
        else:
            e0 = np.log(y + 0.1 * max(float(np.mean(y)), 1e-8))
        beta: np.ndarray = _lstsq(X, e0, rcond=None)[0]

        def size(b: np.ndarray) -> Tuple[float, np.ndarray]:
            with np.errstate(all="ignore"):
                m, d, v = self.parts(X @ b)
                g = X.T @ ((y - m) * d / v)
                H = (X.T * (d * d / v)) @ X
            if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
                return np.inf, beta
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return np.inf, beta
            return float(g @ step), step

        crit, step = size(beta)
        for _ in range(200):
            if not np.isfinite(crit):
                break
            if crit < 1e-22 * n:
                return beta
            t = 1.0
            for _half in range(30):
                new = beta + t * step
                c, s = size(new)
                if c < crit:
                    break
                t *= 0.5
            else:
                if crit < 1e-14 * n:
                    return beta
                break
            beta, crit, step = new, c, s
        raise ConvergenceFailure(
            f"sp.{self.who}: the {self.family} fit did not converge.",
            recovery_hint="Check for separation in the outcome, or rescale the "
            "regressors.",
        )

    def naive_cov(self, beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Inverse information, times the Pearson dispersion for the Gaussian
        and gamma families."""
        m, d, v = self.parts(X @ beta)
        V = np.linalg.inv((X.T * (d * d / v)) @ X)
        if self.family in _DISPERSED:
            n, k = X.shape
            V = V * float(np.sum((y - m) ** 2 / v)) / (n - k)
        return np.asarray(V)


def stacked_covariance(
    phi: Callable[[np.ndarray], np.ndarray],
    theta: np.ndarray,
    clusters: Optional[np.ndarray],
    who: str,
    repeat: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sandwich covariance of the roots of ``sum phi_i(theta) = 0``; with
    clusters, the factor ``G / (G - 1)``. ``repeat`` are frequency weights
    already multiplied into ``phi``: a row stands for that many."""
    P = theta.size
    A = np.empty((P, P))
    for j in range(P):
        t = theta.astype(complex)
        t[j] += 1e-30j
        A[:, j] = np.imag(phi(t).sum(axis=0)) / 1e-30
    S = np.real(phi(theta))
    factor = 1.0
    if repeat is not None and clusters is None:
        S = S / np.sqrt(repeat)[:, None]
    if clusters is not None:
        codes = pd.factorize(pd.Series(clusters))[0]
        G = int(codes.max()) + 1
        if G < 2:
            raise DataInsufficient(
                f"sp.{who}: clustered standard errors need two clusters.",
                recovery_hint="Choose another cluster variable.",
            )
        T = np.zeros((G, P))
        np.add.at(T, codes, S)
        S, factor = T, G / (G - 1.0)
    d = np.sqrt(np.maximum(np.einsum("ij,ij->i", A, A), 1e-300))
    e = np.sqrt(
        np.maximum(np.einsum("ij,ij->j", A / d[:, None], A / d[:, None]), 1e-300)
    )
    scaled = A / np.outer(d, e)
    if not np.all(np.isfinite(scaled)) or np.linalg.cond(scaled) > 1e13:
        raise NumericalInstability(
            f"sp.{who}: the stacked estimating equations are singular at the "
            "estimate.",
            recovery_hint="A regressor may be collinear with the others.",
        )
    R = np.linalg.solve(scaled, (S / d).T) / e[:, None]
    return np.asarray(factor * R @ R.T)


def bootstrap_covariance(
    refit: Callable[[np.ndarray], np.ndarray],
    n: int,
    clusters: Optional[np.ndarray],
    reps: int,
    seed: Any,
    who: str,
) -> Tuple[np.ndarray, int]:
    """Covariance over resamples of rows, or of whole clusters. Resamples in
    which the fit fails are counted and left out."""
    if isinstance(reps, bool) or int(reps) < 2:
        raise MethodIncompatibility(
            f"sp.{who}: reps must be at least 2; got {reps!r}.",
            recovery_hint="Use 200 or more.",
        )
    rng = np.random.default_rng(seed)
    groups: List[np.ndarray] = []
    if clusters is not None:
        codes = pd.factorize(pd.Series(clusters))[0]
        order = np.argsort(codes, kind="stable")
        groups = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    out, failed = [], 0
    for _ in range(int(reps)):
        if groups:
            pick = rng.integers(0, len(groups), size=len(groups))
            rows = np.concatenate([groups[g] for g in pick])
        else:
            rows = rng.integers(0, n, size=n)
        try:
            out.append(refit(rows))
        except (ConvergenceFailure, np.linalg.LinAlgError, NumericalInstability):
            failed += 1
    if len(out) < max(2, int(reps) // 2):
        raise ConvergenceFailure(
            f"sp.{who}: {failed} of {reps} bootstrap fits failed.",
            recovery_hint="Use vce='robust'.",
        )
    return np.atleast_2d(np.cov(np.array(out), rowvar=False, ddof=1)), failed


def build_result(
    beta: np.ndarray,
    V: np.ndarray,
    names: List[str],
    X: np.ndarray,
    y: np.ndarray,
    depvar: Any,
    glm: Glm,
    info: Dict[str, Any],
    alpha: float,
    diagnostics: Dict[str, Any],
) -> EconometricResults:
    diag = np.diag(V)
    index = pd.Index(names)
    n, k = X.shape
    data_info: Dict[str, Any] = {
        "nobs": n,
        "df_model": k - 1,
        "df_resid": n - k,
        "dependent_var": depvar,
        "var_names": names,
        "var_cov": V,
        "X": X,
        "y": y,
        "fitted_values": glm.parts(X @ beta)[0],
        "inference": "z",
    }
    return EconometricResults(
        params=pd.Series(beta, index=index),
        std_errors=pd.Series(np.sqrt(np.maximum(diag, 0.0)), index=index),
        model_info=dict(info, family=glm.family, alpha=alpha),
        data_info=data_info,
        diagnostics=diagnostics,
    )
