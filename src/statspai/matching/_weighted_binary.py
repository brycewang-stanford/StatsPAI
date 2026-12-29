"""Weighted logit / probit for a propensity score: Stata ``probit t x [pw=w]``.

Used where a routine fits its score with sampling weights and uses the
weights nowhere else: Becker and Ichino's ``pscore ... [pw=]`` and
``attnd ... [pweight=]`` (``sp.pscore(weights=)``, ``sp.psmatch2(weights=)``).
The coefficients maximise ``sum_i w_i l_i(b)``; their covariance is the
robust sandwich Stata reports with ``[pw=]``,
``n / (n - 1) H^-1 (sum_i w_i^2 g_i g_i') H^-1``.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy.special import expit
from scipy.stats import norm

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import ConvergenceWarning, MethodIncompatibility

__all__ = ["weighted_binary_fit"]


def _pieces(model: str, eta: np.ndarray, t: np.ndarray) -> tuple:
    """Per-row log-likelihood, score residual and curvature at ``eta``."""
    if model == "probit":
        eta = np.clip(eta, -37.0, 37.0)
        log_p, log_q = norm.logcdf(eta), norm.logcdf(-eta)
        ll = np.where(t == 1, log_p, log_q)
        logpdf = norm.logpdf(eta)
        lam = np.where(t == 1, np.exp(logpdf - log_p), -np.exp(logpdf - log_q))
        return ll, lam, lam * (lam + eta)
    ll = t * eta - np.logaddexp(0.0, eta)
    p = expit(eta)
    return ll, t - p, p * (1.0 - p)


def weighted_binary_fit(
    X: np.ndarray,
    t: np.ndarray,
    w: np.ndarray,
    model: str = "logit",
    *,
    max_iter: int = 200,
) -> Dict[str, Any]:
    """Weighted maximum likelihood of ``P(t = 1 | X) = F(a + X b)``.

    Parameters
    ----------
    X : ndarray, shape (n, k)
        Covariates, without a constant.
    t : ndarray
        0/1 outcome.
    w : ndarray
        Positive sampling weights.
    model : {'logit', 'probit'}

    Returns
    -------
    dict
        ``beta`` (constant first), ``vcov`` (robust, ``[pw=]``),
        ``pscore`` (fitted probabilities), ``index``, ``loglik``.

    Raises
    ------
    MethodIncompatibility
        When the weights are not positive or the covariates are collinear.
    """
    X = np.asarray(X, dtype=float).reshape(len(t), -1)
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise MethodIncompatibility(
            "weights must be finite and strictly positive.",
            recovery_hint="Drop the rows with a zero or missing weight.",
        )
    n, k = X.shape
    mean = X.mean(axis=0) if k else np.zeros(0)
    sd = X.std(axis=0) if k else np.zeros(0)
    if k and np.any(sd <= 1e-12 * np.maximum(np.abs(mean), 1.0)):
        raise MethodIncompatibility(
            "the weighted score model has a constant covariate.",
            recovery_hint="Drop the constant covariate.",
        )
    Z = np.column_stack([np.ones(n), (X - mean) / np.where(sd > 0, sd, 1.0)])
    if _matrix_rank(Z) < Z.shape[1]:
        raise MethodIncompatibility(
            "the covariates of the weighted score model are collinear.",
            recovery_hint="Drop the redundant covariate.",
        )
    g: np.ndarray = np.zeros(Z.shape[1])
    ll, resid, curv = _pieces(model, Z @ g, t)
    loglik = float(np.sum(w * ll))
    converged = False
    for _ in range(max_iter):
        grad = Z.T @ (w * resid)
        H = (Z * (w * curv)[:, None]).T @ Z
        delta = np.linalg.solve(H, grad)
        step = 1.0
        for _ in range(40):
            trial = g + step * delta
            new = _pieces(model, Z @ trial, t)
            new_ll = float(np.sum(w * new[0]))
            if np.isfinite(new_ll) and new_ll >= loglik - 1e-12 * abs(loglik):
                break
            step /= 2.0
        gain = new_ll - loglik
        g, (ll, resid, curv), loglik = trial, new, new_ll
        if abs(float(grad @ delta)) < 1e-12 or abs(gain) <= 1e-15 * (abs(loglik) + 1.0):
            converged = True
            break
    if not converged:
        import warnings

        warnings.warn(
            f"the weighted {model} score model did not converge.",
            ConvergenceWarning,
            stacklevel=3,
        )
    # back to the covariates as given
    back = np.zeros((k + 1, k + 1))
    back[0, 0] = 1.0
    for j in range(k):
        back[j + 1, j + 1] = 1.0 / sd[j]
        back[0, j + 1] = -mean[j] / sd[j]
    H = (Z * (w * curv)[:, None]).T @ Z
    Hinv = np.linalg.inv(H)
    scores = Z * (w * resid)[:, None]
    meat = scores.T @ scores
    V = Hinv @ meat @ Hinv * n / (n - 1.0)
    index = Z @ g
    pscore = norm.cdf(index) if model == "probit" else expit(index)
    return {
        "beta": back @ g,
        "vcov": back @ V @ back.T,
        "pscore": np.asarray(pscore, dtype=float),
        "index": index,
        "loglik": loglik,
        "converged": converged,
    }
