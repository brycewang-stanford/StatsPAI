"""Constant-only ("null") models behind the LR chi2 and pseudo R2 of
``sp.poisson`` and ``sp.nbreg``.

Stata's ``poisson`` / ``nbreg`` and R's ``glm`` compare a fit with the
model that keeps the constant *and the offset* (``offset()`` /
``exposure()``): its log-likelihood is ``e(ll_0)``, and R's null deviance
is taken at its fitted means. Without an offset the constant-only mean is
the sample mean; with one it is not, and the sample mean gives a different
(and much worse) baseline.

The Poisson null has a closed form: ``mu_i = exp(o_i) * sum(w y) /
sum(w exp(o_i))``. The negative binomial null maximises the likelihood
over the constant and the dispersion together.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from scipy import optimize

__all__ = ["poisson_null_mu", "negbin_null_loglik"]


def _has_offset(offset: Optional[np.ndarray]) -> bool:
    return offset is not None and bool(np.any(np.asarray(offset) != 0.0))


def poisson_null_mu(
    y: np.ndarray, offset: Optional[np.ndarray], weights: Optional[np.ndarray]
) -> np.ndarray:
    """Fitted means of the Poisson model with a constant and the offset."""
    y = np.asarray(y, dtype=float)
    w = np.ones(y.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    if not _has_offset(offset):
        return np.full(y.shape[0], np.average(y, weights=w))
    off = np.asarray(offset, dtype=float)
    # exp(o - max o) keeps the ratio finite whatever the offset's scale
    shift = float(np.max(off))
    e = np.exp(off - shift)
    out: np.ndarray = e * (np.sum(w * y) / np.sum(w * e))
    return out


def negbin_null_loglik(
    y: np.ndarray,
    offset: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    loglik: Callable[[np.ndarray, np.ndarray, float, Optional[np.ndarray]], float],
    fit: Callable[..., Tuple[np.ndarray, np.ndarray, float, bool, int]],
    poisson_loglik: Callable[[np.ndarray, np.ndarray, Optional[np.ndarray]], float],
) -> float:
    """Log-likelihood of the NB model with a constant, the offset and a
    free dispersion.

    ``loglik(y, mu, dispersion, weights)`` is the model's log-likelihood,
    ``fit(y, X, offset=, weights=)`` its profile fitter and
    ``poisson_loglik`` the Poisson one. The dispersion search is bounded
    below at ``1e-8``; where the data are not overdispersed the supremum is
    the Poisson limit, and the NB log-density at ``alpha = 1e-8`` has lost
    digits to ``lgamma(y + 1/alpha) - lgamma(1/alpha)``, so the larger of
    the NB maximum and the Poisson null is returned.
    """
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    mu_pois = poisson_null_mu(y, offset, weights)
    ll_pois = poisson_loglik(y, mu_pois, weights)
    if not _has_offset(offset):
        # the constant-only NB maximum keeps the sample mean
        def neg_ll(log_a: float) -> float:
            return -loglik(y, mu_pois, float(np.exp(log_a)), weights)

        res = optimize.minimize_scalar(
            neg_ll, bounds=(np.log(1e-8), np.log(1e4)), method="bounded"
        )
        ll_nb = -float(res.fun)
    else:
        _, mu, disp, _, _ = fit(
            y, np.ones((n, 1)), offset=np.asarray(offset, dtype=float), weights=weights
        )
        ll_nb = loglik(y, mu, disp, weights)
    if not np.isfinite(ll_nb):
        return ll_pois
    return max(ll_nb, ll_pois)
