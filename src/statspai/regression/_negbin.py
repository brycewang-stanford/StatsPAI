"""Joint (beta, ln-dispersion) likelihood derivatives for negative binomial.

Stata's ``nbreg`` estimates ``(beta, lnalpha)`` -- or ``(beta, lndelta)``
under ``dispersion(constant)`` -- jointly, and every standard error it
reports comes from that joint parameter vector:

* ``vce(oim)``: the inverse observed information of the joint vector, whose
  beta block is *not* the ``(X' W X)^{-1}`` of the IRLS weights because the
  observed cross-derivative between beta and the dispersion is non-zero;
* ``vce(robust)`` / ``vce(cluster)``: the sandwich built from the joint
  per-observation scores, with Stata's N/(N-1) and G/(G-1) factors.

``sp.nbreg`` previously used the IRLS weight matrix as the bread and the
Poisson residual ``y - mu`` as the score.  The NB2 score for beta is
``x (y - mu) / (1 + alpha mu)``; omitting the denominator inflated the robust
and cluster standard errors by ~5% on moderately overdispersed data.

The derivatives of both are analytic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..core._linalg import pinv as _pinv
from ._nb_loglik import nb2_size_derivatives, nb_log_pmf

__all__ = ["NegBinJoint", "negbin_joint", "nb1_obs_loglik", "nb2_obs_loglik"]


def nb2_obs_loglik(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    """Per-observation NB2 log-likelihood at ``theta = (beta, ln alpha)``.

    ``Var(y) = mu + alpha mu^2``. Complex-step safe.
    """
    mu = np.exp(X @ theta[:-1] + offset)
    m = np.exp(-theta[-1])
    # size m = 1 / alpha; accurate as alpha -> 0 (see _nb_loglik)
    return nb_log_pmf(y, mu, m)


def nb1_obs_loglik(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    """Per-observation NB1 log-likelihood at ``theta = (beta, ln delta)``.

    ``Var(y) = mu (1 + delta)``, i.e. size ``mu / delta`` and success
    probability ``1 / (1 + delta)``. Complex-step safe.
    """
    mu = np.exp(X @ theta[:-1] + offset)
    delta = np.exp(theta[-1])
    # size r = mu / delta, so mu / r = delta; accurate as delta -> 0
    return nb_log_pmf(y, mu, mu / delta)


def _nb2_scores_hessian(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray, offset: np.ndarray, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic NB2 per-observation scores ``(n, k+1)`` and total Hessian."""
    mu = np.exp(X @ theta[:-1] + offset)
    a = np.exp(theta[-1])
    m = 1.0 / a
    d = 1.0 + a * mu
    # dl/dm and d2l/dm2, with m = 1/alpha; without cancellation as alpha -> 0
    dl_dm, d2l_dm2 = nb2_size_derivatives(y, mu, np.full_like(mu, m))
    scores = np.column_stack([X * ((y - mu) / d)[:, None], -m * dl_dm]) * w[:, None]
    k = X.shape[1]
    H = np.empty((k + 1, k + 1))
    H[:k, :k] = -(X * (w * mu * (1.0 + a * y) / d**2)[:, None]).T @ X
    cross = -(X * (w * a * mu * (y - mu) / d**2)[:, None]).sum(axis=0)
    H[:k, k] = cross
    H[k, :k] = cross
    H[k, k] = float(np.sum(w * (m * dl_dm + m**2 * d2l_dm2)))
    return scores, H


def _nb1_scores_hessian(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray, offset: np.ndarray, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic NB1 per-observation scores ``(n, k+1)`` and total Hessian.

    NB1 is the NB likelihood with size ``m = mu / delta``. ``dl`` and ``d2l``
    are its derivatives in the size at fixed ``mu``
    (:func:`nb2_size_derivatives`, no cancellation as ``delta -> 0``). With
    ``eta = ln mu`` and ``t = ln delta``::

        dl/deta      = m dl + (y - mu) / (1 + delta)
        dl/dt        = -m dl
        d2l/deta2    = dl/deta + q
        d2l/deta dt  = -(dl/deta + q) - mu / (1 + delta)
        d2l/dt2      = dl/deta + q + mu / (1 + delta)
                       - delta (y - mu) / (1 + delta)^2
        q            = m^2 d2l - (mu delta + y) / (1 + delta)^2

    The Hessian was a central difference with a step of 1e-5 in every
    coefficient. For a regressor with values in the hundreds that step is too
    coarse, and the standard errors depended on its units (5e-5).
    """
    mu = np.exp(X @ theta[:-1] + offset)
    delta = float(np.exp(theta[-1]))
    d = 1.0 + delta
    m = mu / delta
    dl_dm, d2l_dm2 = nb2_size_derivatives(y, mu, m)
    s_eta = m * dl_dm + (y - mu) / d
    scores = np.column_stack([X * s_eta[:, None], -m * dl_dm]) * w[:, None]
    h_ee = s_eta + m**2 * d2l_dm2 - (mu * delta + y) / d**2
    k = X.shape[1]
    H = np.empty((k + 1, k + 1))
    H[:k, :k] = (X * (w * h_ee)[:, None]).T @ X
    cross = (X * (w * (-h_ee - mu / d))[:, None]).sum(axis=0)
    H[:k, k] = cross
    H[k, :k] = cross
    H[k, k] = float(np.sum(w * (h_ee + mu / d - delta * (y - mu) / d**2)))
    return scores, H


@dataclass(frozen=True)
class NegBinJoint:
    """Joint NegBin optimum and the pieces of its variance.

    ``bread`` is the inverse observed information of ``theta`` and ``scores``
    the per-observation score contributions, both over ``(beta, ln
    dispersion)``; pass them to ``core._vcov.ml_vcov``.
    """

    beta: np.ndarray
    dispersion: float
    mu: np.ndarray
    theta: np.ndarray
    scores: np.ndarray
    bread: np.ndarray
    gradient_norm: float
    newton_steps: int


def negbin_joint(
    y: np.ndarray,
    X: np.ndarray,
    offset: Optional[np.ndarray],
    beta: np.ndarray,
    dispersion: float,
    *,
    weights: Optional[np.ndarray] = None,
    nb2: bool = True,
    maxiter: int = 50,
) -> NegBinJoint:
    """Polish a NegBin fit to the joint MLE and return its variance pieces.

    Starting from the profile-likelihood estimates ``(beta, dispersion)``,
    runs step-halving Newton iterations on the joint log-likelihood until
    the step is below ``1e-10`` relative. The profile fit stops on a
    relative-change rule for the dispersion alone, which leaves the joint
    gradient at a level visible in the fifth significant digit of the
    standard errors; Newton removes it. When the dispersion sits at its
    lower boundary (``<= 1e-8``, i.e. the data are not overdispersed) the
    log-dispersion is unbounded below and no polishing is attempted.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n = y.shape[0]
    offset = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    loglik = nb2_obs_loglik if nb2 else nb1_obs_loglik
    parts = _nb2_scores_hessian if nb2 else _nb1_scores_hessian

    def total_ll(t: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            return float(np.sum(w * np.real(loglik(t, y, X, offset))))

    theta = np.append(
        np.asarray(beta, dtype=float), np.log(max(float(dispersion), 1e-300))
    )
    scores, H = parts(theta, y, X, offset, w)
    steps = 0
    if dispersion > 1e-8:
        ll = total_ll(theta)
        for _ in range(maxiter):
            try:
                step = np.linalg.solve(H, scores.sum(axis=0))
            except np.linalg.LinAlgError:
                break
            candidate = theta - step
            ll_new = total_ll(candidate)
            halvings = 0
            while not (np.isfinite(ll_new) and ll_new >= ll - 1e-12 * abs(ll)):
                if halvings == 40:
                    break
                step = step / 2.0
                candidate = theta - step
                ll_new = total_ll(candidate)
                halvings += 1
            if halvings == 40:
                break
            theta, ll = candidate, ll_new
            scores, H = parts(theta, y, X, offset, w)
            steps += 1
            if np.max(np.abs(step)) < 1e-10 * (1.0 + np.max(np.abs(theta))):
                break

    try:
        bread = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        bread = _pinv(-H)
    beta_hat = theta[:-1]
    return NegBinJoint(
        beta=beta_hat,
        dispersion=float(np.exp(theta[-1])),
        mu=np.exp(X @ beta_hat + offset),
        theta=theta,
        scores=scores,
        bread=bread,
        gradient_norm=float(np.linalg.norm(scores.sum(axis=0))),
        newton_steps=steps,
    )
