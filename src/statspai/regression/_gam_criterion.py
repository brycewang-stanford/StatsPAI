"""Pieces of the smoothing-parameter criterion of :func:`sp.gam`.

The restricted likelihood of a non-Gaussian additive model is a Laplace
approximation, and its determinant is that of the *observed* information
at the mode (Wood 2011, section 3). With a canonical link this is the
Fisher information that penalised IRLS already uses. With any other link
the weight of observation ``i`` is the Fisher weight times

    alpha_i = 1 + (y_i - mu_i) (V'(mu_i) / V(mu_i) + g''(mu_i) / g'(mu_i)).

The dispersion of a family with a free scale is part of that likelihood
too. It drops out in closed form for the Gaussian and the inverse
Gaussian; for the gamma it is found by solving one equation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import special

from .._deferred import optimize


def _derivative(fun: Any, mu: np.ndarray, room: np.ndarray) -> np.ndarray:
    """Fourth-order central difference with a step in proportion to ``room``."""
    h = 1e-3 * room
    near = fun(mu + h) - fun(mu - h)
    far = fun(mu + 2.0 * h) - fun(mu - 2.0 * h)
    return np.asarray((8.0 * near - far) / (12.0 * h), dtype=float)


def _room(mu: np.ndarray, bounded: bool) -> np.ndarray:
    """Distance to the nearest edge of the support of the mean."""
    if bounded:
        return np.asarray(np.maximum(np.minimum(mu, 1.0 - mu), 1e-12))
    return np.asarray(np.maximum(np.abs(mu), 1e-8))


def observed_weight_ratio(
    y: np.ndarray, mu: np.ndarray, fam: Any, lnk: Any, *, bounded: bool
) -> np.ndarray:
    """Observed over Fisher weight of each observation (``alpha_i`` above)."""
    room = _room(mu, bounded)
    v1 = _derivative(fam.variance, mu, room) / fam.variance(mu)
    g2 = _derivative(lnk.deriv, mu, room) / lnk.deriv(mu)
    return np.asarray(1.0 + (y - mu) * (v1 + g2), dtype=float)


def mean_in_range(eta: np.ndarray, family: str, lnk: Any) -> bool:
    """Whether every mean implied by ``eta`` is one the family can have."""
    if not lnk.valid_eta(eta):
        return False
    mu = np.asarray(eta if lnk.name == "identity" else lnk.inverse(eta))
    if not np.all(np.isfinite(mu)):
        return False
    if family == "gaussian":
        return True
    if family == "binomial":
        return bool(np.all((mu >= 0.0) & (mu <= 1.0)))
    return bool(np.all(mu > 0.0))


def gamma_profile(d_pen: float, n: int, null_dim: int) -> float:
    """Dispersion part of the gamma restricted likelihood, minimised.

    Minus the log restricted likelihood holds
    ``D_p / (2 phi) - l_s(phi) - (M0 / 2) log(phi)`` with ``l_s(phi) = n
    (-lgamma(1 / phi) - log(phi) / phi - 1 / phi)`` the log likelihood of
    the saturated model up to a constant.
    """

    def slope(log_phi: float) -> float:
        phi = np.exp(log_phi)
        k = 1.0 / phi
        return float(
            n * (np.log(k) - special.digamma(k)) - 0.5 * null_dim * phi - 0.5 * d_pen
        )

    start = np.log(max(d_pen, 1e-300) / max(n - null_dim, 1))
    lo, hi = start - 1.0, start + 1.0
    for _ in range(60):
        if slope(lo) < 0.0:
            break
        lo -= 1.0
    for _ in range(60):
        if slope(hi) > 0.0:
            break
        hi += 1.0
    if not (slope(lo) < 0.0 < slope(hi)):
        return float("inf")
    log_phi = float(optimize.brentq(slope, lo, hi, xtol=1e-14, rtol=1e-14))
    phi = float(np.exp(log_phi))
    ls = n * (-special.gammaln(1.0 / phi) - log_phi / phi - 1.0 / phi)
    return float(0.5 * d_pen / phi - ls - 0.5 * null_dim * log_phi)


def dispersion(
    y: np.ndarray,
    mu: np.ndarray,
    fam: Any,
    *,
    resid_df: float,
    bounded: bool,
) -> float:
    """Pearson estimate of the scale with the correction ``mgcv`` applies.

    The Pearson statistic over the residual degrees of freedom is divided
    by ``1 + s``, ``s`` the mean of ``V'(mu) (y - mu) / V(mu)``. That
    takes out the part of its variance that comes from the skewness of the
    outcome; ``s`` is zero for a constant variance function.
    """
    resid = y - mu
    v = fam.variance(mu)
    phi = float(np.sum(resid**2 / v)) / resid_df
    s = float(np.mean(_derivative(fam.variance, mu, _room(mu, bounded)) * resid / v))
    return phi / (1.0 + s) if s > -1.0 else phi
