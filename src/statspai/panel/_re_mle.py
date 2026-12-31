"""Random-effects panel regression by Gaussian maximum likelihood.

``y_it = x_it'b + u_i + e_it`` with ``u_i ~ N(0, sigma_u^2)`` and ``e_it ~
N(0, sigma_e^2)``. The point estimates are those of the random-intercept
mixed model (:func:`statspai.mixed` with ``method='ml'``), found here by
maximising the likelihood concentrated in the one ratio ``sigma_u^2 /
sigma_e^2``: given the ratio, ``b`` is a GLS fit on panel sums and
``sigma_e^2`` a mean square, so the cost does not grow with the number of
panels the way a general mixed-model fit does. The standard
errors come from the observed information of the full likelihood in ``(b,
sigma_u^2, sigma_e^2)``, which is what Stata's ``xtreg, mle`` reports; they
differ slightly from the GLS standard errors ``(X'V^{-1}X)^{-1}`` of the
mixed-model fit, which treat the variance components as known.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["fit_re_mle", "re_loglik", "re_information", "re_scores"]


def _panel_sums(
    resid: np.ndarray, codes: np.ndarray, n: int
) -> Tuple[np.ndarray, np.ndarray]:
    total = np.zeros(n)
    np.add.at(total, codes, resid)
    squares = np.zeros(n)
    np.add.at(squares, codes, resid**2)
    return total, squares


def re_loglik(
    y: np.ndarray,
    X: np.ndarray,
    codes: np.ndarray,
    beta: np.ndarray,
    s2u: float,
    s2e: float,
) -> float:
    """Log likelihood of the Gaussian random-effects model."""
    n = int(codes.max()) + 1
    T = np.bincount(codes, minlength=n).astype(float)
    S, SS = _panel_sums(y - X @ beta, codes, n)
    D = s2e + T * s2u
    ll = -0.5 * (
        T * np.log(2.0 * np.pi)
        + (T - 1.0) * np.log(s2e)
        + np.log(D)
        + (SS - s2u * S**2 / D) / s2e
    )
    return float(ll.sum())


def re_information(
    y: np.ndarray,
    X: np.ndarray,
    codes: np.ndarray,
    beta: np.ndarray,
    s2u: float,
    s2e: float,
) -> np.ndarray:
    """Observed information (minus the Hessian of the log likelihood) in
    ``(beta, sigma_u^2, sigma_e^2)``, evaluated at the given values."""
    n = int(codes.max()) + 1
    k = X.shape[1]
    T = np.bincount(codes, minlength=n).astype(float)
    S, SS = _panel_sums(y - X @ beta, codes, n)
    xsum = np.zeros((n, k))
    np.add.at(xsum, codes, X)
    D = s2e + T * s2u
    a = s2u / D
    H = np.zeros((k + 2, k + 2))
    # beta block: -X'V^{-1}X
    H[:k, :k] = -(X.T @ X - (xsum * a[:, None]).T @ xsum) / s2e
    # beta with the variances (the score in beta is zero at the optimum)
    H[:k, k] = H[k, :k] = -((s2e / D**2 * S)[:, None] * xsum).sum(axis=0) / s2e
    H[:k, k + 1] = H[k + 1, :k] = ((s2u / D**2 * S)[:, None] * xsum).sum(axis=0) / s2e
    # variance block
    H[k, k] = -0.5 * np.sum(-(T**2) / D**2 + 2.0 * T * S**2 / D**3)
    H[k, k + 1] = H[k + 1, k] = -0.5 * np.sum(-T / D**2 + 2.0 * S**2 / D**3)
    curve = 2.0 * (s2e * D - (D + s2e) ** 2) / (s2e**3 * D**3)
    H[k + 1, k + 1] = -0.5 * np.sum(
        -(T - 1.0) / s2e**2 - 1.0 / D**2 + 2.0 * SS / s2e**3 + s2u * S**2 * curve
    )
    return -H


def re_scores(
    y: np.ndarray,
    X: np.ndarray,
    codes: np.ndarray,
    beta: np.ndarray,
    s2u: float,
    s2e: float,
) -> np.ndarray:
    """Score of each panel's log likelihood in ``(beta, sigma_u^2,
    sigma_e^2)``, one row per panel; the rows sum to zero at the MLE."""
    n = int(codes.max()) + 1
    k = X.shape[1]
    T = np.bincount(codes, minlength=n).astype(float)
    resid = y - X @ beta
    S, SS = _panel_sums(resid, codes, n)
    xsum = np.zeros((n, k))
    np.add.at(xsum, codes, X)
    xr = np.zeros((n, k))
    np.add.at(xr, codes, X * resid[:, None])
    D = s2e + T * s2u
    g_beta = (xr - (s2u / D * S)[:, None] * xsum) / s2e
    g_u = -0.5 * (T / D - S**2 / D**2)
    g_e = -0.5 * (
        (T - 1.0) / s2e
        + 1.0 / D
        - SS / s2e**2
        + s2u * S**2 * (D + s2e) / (D**2 * s2e**2)
    )
    return np.column_stack([g_beta, g_u, g_e])


def _concentrated_fit(
    y: np.ndarray, X: np.ndarray, codes: np.ndarray
) -> Tuple[np.ndarray, float, float]:
    """Maximum-likelihood ``(beta, sigma_u^2, sigma_e^2)``.

    With ``r = sigma_u^2 / sigma_e^2`` the inverse covariance of panel ``i``
    is ``(I - a_i 11') / sigma_e^2``, ``a_i = r / (1 + T_i r)``, so the GLS
    normal equations need only ``X'X``, ``X'y`` and the panel sums.
    """
    n = int(codes.max()) + 1
    N, k = X.shape
    T = np.bincount(codes, minlength=n).astype(float)
    xsum = np.zeros((n, k))
    np.add.at(xsum, codes, X)
    ysum = np.zeros(n)
    np.add.at(ysum, codes, y)
    xtx, xty, yty = X.T @ X, X.T @ y, float(y @ y)

    def at(r: float) -> Tuple[np.ndarray, float]:
        a = r / (1.0 + T * r)
        A = xtx - (xsum * a[:, None]).T @ xsum
        b = xty - xsum.T @ (a * ysum)
        beta = np.linalg.solve(A, b)
        q = yty - float(a @ ysum**2) - float(beta @ b)
        return beta, max(q, np.finfo(float).tiny) / N

    def neg_profile(log_r: float) -> float:
        r = float(np.exp(log_r))
        _, s2e = at(r)
        return float(0.5 * (N * np.log(s2e) + np.log1p(T * r).sum()))

    def neg_score(log_r: float) -> float:
        # d neg_profile / d log r; beta and s2e are at their optimum given r,
        # so only the direct dependence on r counts
        r = float(np.exp(log_r))
        beta, _ = at(r)
        S, SS = _panel_sums(y - X @ beta, codes, n)
        w = 1.0 + T * r
        s2e = float(SS.sum() - (r / w) @ S**2) / N
        return float(0.5 * r * ((T / w).sum() - (S**2 / w**2).sum() / s2e))

    best = optimize.minimize_scalar(
        neg_profile, bounds=(-30.0, 30.0), method="bounded", options={"xatol": 1e-13}
    )
    # Comparing values of the likelihood locates its maximum to about the
    # square root of the rounding error only, and where the search stops
    # differs across platforms. The root of the score has full precision.
    log_r = float(best.x)
    for width in (1e-5, 1e-4, 1e-3, 1e-2):
        low, high = log_r - width, log_r + width
        if neg_score(low) < 0.0 < neg_score(high):
            log_r = float(optimize.brentq(neg_score, low, high, xtol=1e-15))
            break
    r = float(np.exp(log_r))
    _, s2e_pooled = at(0.0)
    if 0.5 * N * np.log(s2e_pooled) <= best.fun:
        r = 0.0  # the likelihood is highest on the boundary sigma_u = 0
    beta, s2e = at(r)
    return beta, r * s2e, s2e


def fit_re_mle(
    data: pd.DataFrame,
    dep_var: str,
    indep_vars: List[str],
    entity: str,
    alpha: float,
    cluster: Optional[str] = None,
) -> Dict[str, Any]:
    """Estimates and the pieces a result is assembled from.

    ``cluster`` (a column in which every panel is nested; the entity itself
    for ``vce(robust)``) gives Stata's ``xtreg, mle vce(cluster)``: the
    sandwich ``H^-1 (G/(G-1) sum_g s_g s_g') H^-1`` of the panel scores
    summed within cluster, ``H`` the observed information.
    """
    cols = [entity, dep_var] + list(indep_vars)
    if cluster is not None and cluster not in cols:
        cols.append(cluster)
    frame = data[cols].dropna()
    if frame[entity].nunique() < 2:
        raise DataInsufficient(
            "sp.panel(method='mle') needs at least two panels.",
            recovery_hint="Check the entity column.",
        )
    if int(frame[entity].value_counts().max()) < 2:
        # sigma_u^2 and sigma_e^2 enter the likelihood only through their
        # sum when every panel has one observation
        raise DataInsufficient(
            "sp.panel(method='mle') needs a panel observed more than once: "
            "with one observation per unit sigma_u is not identified.",
            recovery_hint="Use sp.regress on a single cross-section.",
            diagnostics={"max_obs_per_unit": 1},
        )
    y = frame[dep_var].to_numpy(dtype=float)
    X = np.column_stack(
        [np.ones(len(frame)), frame[list(indep_vars)].to_numpy(dtype=float)]
    )
    codes, _ = pd.factorize(frame[entity], sort=True)
    names = ["const"] + list(indep_vars)
    beta, s2u, s2e = _concentrated_fit(y, X, codes)
    k = len(names)
    ll = re_loglik(y, X, codes, beta, s2u, s2e)
    information = re_information(y, X, codes, beta, s2u, s2e)
    if s2u > 0:
        cov_full = np.linalg.inv(information)
    else:
        # On the boundary the score of sigma_u^2 is not zero and its curvature says
        # nothing about the coefficients: they have the variance of the model
        # without the random effect, as in ``mixed``.
        free = np.delete(np.arange(k + 2), k)
        cov_full = np.full((k + 2, k + 2), np.nan)
        cov_full[np.ix_(free, free)] = np.linalg.inv(information[np.ix_(free, free)])
    n_clusters = None
    if cluster is not None:
        if s2u <= 0:
            raise DataInsufficient(
                "sp.panel(method='mle', cluster/robust): sigma_u is "
                "estimated on the boundary (zero), where the panel scores "
                "of sigma_u^2 do not define a sandwich variance.",
                recovery_hint="Use method='pooled' with cluster=, as the "
                "random effect is not supported by the data.",
                diagnostics={"sigma_u": 0.0},
            )
        g_codes, _ = pd.factorize(frame[cluster], sort=True)
        per_unit = pd.Series(g_codes).groupby(codes).nunique()
        if int(per_unit.max()) > 1:
            raise MethodIncompatibility(
                f"sp.panel(method='mle'): the panels are not nested within "
                f"the clusters of {cluster!r} (a unit spans several "
                "clusters); Stata's xtreg, mle refuses the same.",
                recovery_hint="Cluster on the entity or on a variable that "
                "is constant within each unit.",
                diagnostics={"cluster": cluster},
            )
        scores = re_scores(y, X, codes, beta, s2u, s2e)
        unit_cluster = np.zeros(scores.shape[0], dtype=int)
        unit_cluster[codes] = g_codes
        n_clusters = int(g_codes.max()) + 1
        if n_clusters < 2:
            raise DataInsufficient(
                "sp.panel(method='mle', cluster=...): one cluster only.",
                recovery_hint="Cluster on a variable with two or more values.",
                diagnostics={"n_clusters": n_clusters},
            )
        sums = np.zeros((n_clusters, scores.shape[1]))
        np.add.at(sums, unit_cluster, scores)
        meat = sums.T @ sums * n_clusters / (n_clusters - 1.0)
        cov_full = cov_full @ meat @ cov_full
    cov = cov_full[:k, :k]
    sigma_u, sigma_e = float(np.sqrt(s2u)), float(np.sqrt(s2e))
    # delta method from the variances to the standard deviations
    sigma_u_se = float(np.sqrt(cov_full[k, k]) / (2.0 * sigma_u)) if s2u > 0 else np.nan
    sigma_e_se = float(np.sqrt(cov_full[k + 1, k + 1]) / (2.0 * sigma_e))

    # comparison models: pooled OLS (sigma_u = 0) and the constant-only model
    resid_ols = y - X @ _lstsq(X, y, rcond=None)[0]
    n_obs = y.size
    ll_ols = (
        -0.5 * n_obs * (np.log(2.0 * np.pi * (resid_ols @ resid_ols) / n_obs) + 1.0)
    )
    ones = X[:, :1]
    ll_null = re_loglik(y, ones, codes, *_concentrated_fit(y, ones, codes))
    lr_model = 2.0 * (ll - ll_null)
    lr_sigma_u = max(2.0 * (ll - ll_ols), 0.0)
    return {
        "names": names,
        "beta": beta,
        "cov": cov,
        "nobs": int(n_obs),
        "n_groups": int(codes.max()) + 1,
        "fitted": X @ beta,
        "residuals": y - X @ beta,
        "n_clusters": n_clusters,
        "model_info": {
            "sigma_u": sigma_u,
            "sigma_e": sigma_e,
            "sigma_u_se": sigma_u_se,
            "sigma_e_se": sigma_e_se,
            "rho": s2u / (s2u + s2e),
            "ll": ll,
            "ll_null": ll_null,
            "ll_ols": float(ll_ols),
            "lr_chi2": float(lr_model),
            "lr_df": len(indep_vars),
            "lr_pvalue": float(stats.chi2.sf(lr_model, len(indep_vars))),
            # H0: sigma_u = 0 is on the boundary: a 50:50 mixture of chi2(0)
            # and chi2(1)
            "lr_sigma_u": float(lr_sigma_u),
            "lr_sigma_u_pvalue": (
                float(0.5 * stats.chi2.sf(lr_sigma_u, 1)) if lr_sigma_u > 0 else 1.0
            ),
        },
    }
