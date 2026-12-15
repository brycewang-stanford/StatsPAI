"""Intercept-only log-likelihoods of the models that do not store one.

``sp.fitstat`` compares a fit with the same model after every regressor is
removed. Zero-inflated, hurdle and tobit results do not carry that number,
so it is computed here from the outcome alone.

*Two-part count models.* "Intercept-only" means a constant in **both**
equations (the definition of SPost's ``fitstat`` and of ``pscl::pR2`` in
R; Stata's own ``e(ll_0)`` after ``zip`` / ``zinb`` keeps the inflation
regressors). A model with a free zero probability reproduces the observed
share of zeros exactly, so its likelihood is a Bernoulli part for
zero / positive plus a zero-truncated count model with a constant. That is
the null of a hurdle model at once, and the null of a zero-inflated model
whenever the truncated model predicts fewer zeros than observed. When it
predicts more, the inflation probability is at its bound of zero and the
null is the plain count model.

*Tobit.* The censored-normal likelihood in Olsen's parameters
``(mu / sigma, 1 / sigma)`` is globally concave, so a Newton search from
any start reaches the maximum.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..exceptions import ConvergenceFailure, DataInsufficient

__all__ = ["twopart_null_loglik", "tobit_null_loglik"]


def _truncated_poisson_null(y: np.ndarray) -> Tuple[float, float]:
    """``(lambda, loglik)`` of a zero-truncated Poisson with a constant."""
    from scipy import optimize, special

    mean = float(np.mean(y))
    if mean <= 1.0:
        # every positive count is 1: the supremum is lambda -> 0, where
        # P(Y = 1 | Y > 0) = 1
        return 0.0, 0.0

    def gap(lam: float) -> float:
        return float(lam / -np.expm1(-lam) - mean)

    lam = float(optimize.brentq(gap, 1e-10, mean, xtol=1e-14, rtol=1e-15))
    ll = np.sum(y * np.log(lam) - lam - special.gammaln(y + 1.0)) - y.size * np.log(
        -np.expm1(-lam)
    )
    return lam, float(ll)


def _negbin_const_fit(
    y: np.ndarray, truncated: bool
) -> Optional[Tuple[float, float, float]]:
    """``(mu, alpha, loglik)`` of an NB2 model with a constant.

    ``None`` when the likelihood keeps rising as ``alpha -> 0`` (no
    overdispersion), where the Poisson model is the limit.
    """
    from scipy import optimize

    from ..regression._nb_loglik import nb_log_pmf

    values, counts = np.unique(y, return_counts=True)

    def nll(theta: np.ndarray) -> float:
        mu, size = np.exp(theta[0]), np.exp(-theta[1])
        total = float(counts @ nb_log_pmf(values, mu, size))
        if truncated:
            log_p0 = float(nb_log_pmf(np.zeros(1), mu, size)[0])
            total -= y.size * float(np.log(-np.expm1(log_p0)))
        return float(-total / y.size)

    best = None
    mean = float(np.mean(y))
    for ln_alpha in (-1.0, 0.5, 2.0):
        start = np.array([np.log(max(mean - 0.5 * truncated, 0.1)), ln_alpha])
        fit = optimize.minimize(
            nll,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-15, "maxiter": 4000},
        )
        if np.isfinite(fit.fun) and (best is None or fit.fun < best.fun):
            best = fit
    if best is None:
        raise ConvergenceFailure(
            "fitstat: the null negative binomial model did not converge.",
            recovery_hint="Compare nested models with sp.lrtest instead.",
        )
    if best.x[1] < -14.0:
        return None
    return float(np.exp(best.x[0])), float(np.exp(best.x[1])), -best.fun * y.size


def twopart_null_loglik(y: np.ndarray, negbin: bool, inflated: bool) -> float:
    """Log-likelihood of a two-part count model with constants only.

    Parameters
    ----------
    y : ndarray
        Outcome of the estimation sample.
    negbin : bool
        Negative binomial (NB2) instead of Poisson counts.
    inflated : bool
        Zero-inflated model (the zero probability can only be raised above
        the count model's) instead of a hurdle (any zero probability).
    """
    from scipy import special

    y = np.asarray(y, dtype=float)
    n, n0 = y.size, int(np.sum(y == 0))
    pos = y[y > 0]
    if pos.size == 0:
        raise DataInsufficient(
            "fitstat: every outcome is zero, so no count model is identified.",
            recovery_hint="Check the outcome column.",
        )
    share = n0 / n
    zero_part = float(special.xlogy(n0, share) + special.xlogy(n - n0, 1.0 - share))

    lam, ll_count = _truncated_poisson_null(pos)
    p0 = float(np.exp(-lam))
    if negbin:
        nb = _negbin_const_fit(pos, truncated=True)
        if nb is not None:
            mu, alpha, ll_count = nb
            p0 = float(np.exp(-np.log1p(alpha * mu) / alpha))
    if not inflated or p0 <= share:
        return zero_part + ll_count

    # the zero-inflation probability is at its bound: plain count model
    mean = float(np.mean(y))
    ll = float(np.sum(special.xlogy(y, mean) - mean - special.gammaln(y + 1.0)))
    if negbin:
        nb = _negbin_const_fit(y, truncated=False)
        if nb is not None:
            ll = max(ll, nb[2])
    return ll


def tobit_null_loglik(
    y: np.ndarray, lower: Optional[float], upper: Optional[float]
) -> float:
    """Log-likelihood of a tobit model with a constant only."""
    from scipy import optimize, special

    y = np.asarray(y, dtype=float)
    lo = np.zeros(y.size, bool) if lower is None else y <= lower
    hi = np.zeros(y.size, bool) if upper is None else y >= upper
    mid = y[~(lo | hi)]
    if mid.size < 2 or np.ptp(mid) == 0.0:
        raise DataInsufficient(
            "fitstat: the intercept-only tobit needs two distinct uncensored "
            "outcomes.",
            recovery_hint="Check the censoring limits.",
        )
    center, scale = float(mid.mean()), float(mid.std())
    z = (mid - center) / scale
    n_lo, n_hi = int(lo.sum()), int(hi.sum())
    c_lo = 0.0 if lower is None else (lower - center) / scale
    c_hi = 0.0 if upper is None else (upper - center) / scale
    const = mid.size * (-0.5 * np.log(2.0 * np.pi) - np.log(scale))

    def nll(p: np.ndarray) -> Tuple[float, np.ndarray]:
        # p = (mu / sigma, ln(1 / sigma)) in centred, scaled units
        g, h = p[0], np.exp(p[1])
        e = h * z - g
        value = mid.size * p[1] - 0.5 * float(e @ e)
        dg, dh = float(e.sum()), mid.size - h * float(e @ z)
        for n_c, c, sign in ((n_lo, c_lo, 1.0), (n_hi, c_hi, -1.0)):
            if n_c:
                q = sign * (h * c - g)
                log_cdf = float(special.log_ndtr(q))
                mills = float(np.exp(-0.5 * q * q - log_cdf) / np.sqrt(2.0 * np.pi))
                value += n_c * log_cdf
                dg -= n_c * mills * sign
                dh += n_c * mills * sign * h * c
        return -value / y.size, np.array([-dg, -dh]) / y.size

    fit = optimize.minimize(
        nll, np.zeros(2), jac=True, method="BFGS", options={"gtol": 1e-11}
    )
    if not np.all(np.abs(fit.jac) < 1e-6):
        raise ConvergenceFailure(
            "fitstat: the intercept-only tobit model did not converge.",
            recovery_hint="Check the censoring limits and the outcome's scale.",
        )
    return float(const - fit.fun * y.size)
