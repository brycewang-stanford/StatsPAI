"""Tweedie family of ``sp.glm``: variance ``phi mu^p``.

For ``1 < p < 2`` the outcome is a Poisson sum of gamma variables: exactly
zero with probability ``exp(-lambda)`` and continuous above. Its density is
the mixture written out,

    f(y) = sum_n Poisson(n; lambda) Gamma(y; n a, tau),
    lambda = mu^(2-p) / (phi (2-p)),  a = (2-p) / (p-1),
    tau = phi (p-1) mu^(p-1),

summed over the terms that matter around the largest one
[@dunn2005series]. The power is a number or is chosen by maximising the
profile likelihood over ``(1, 2)``.
"""

from __future__ import annotations

from typing import Any, Callable, Tuple

import numpy as np
from scipy import optimize, special

__all__ = [
    "tweedie_log_density",
    "tweedie_profile_phi",
    "tweedie_unit_deviance",
    "estimate_tweedie_power",
]

#: search interval of the power; the likelihood is that of a mixture whose
#: components degenerate at either end
POWER_RANGE = (1.01, 1.99)


def tweedie_unit_deviance(y: np.ndarray, mu: np.ndarray, p: float) -> np.ndarray:
    """``2 int_mu^y (y - t) / t^p dt`` (powers 1 and 2 by their limits)."""
    y = np.asarray(y, dtype=float)
    if p == 1.0:
        return np.asarray(2.0 * (special.xlogy(y, y / mu) - (y - mu)))
    if p == 2.0:
        with np.errstate(divide="ignore"):
            return np.asarray(2.0 * (-np.log(y / mu) + (y - mu) / mu))
    with np.errstate(divide="ignore", invalid="ignore"):
        first = y ** (2.0 - p) / ((1.0 - p) * (2.0 - p))
        return np.asarray(
            2.0
            * (first - y * mu ** (1.0 - p) / (1.0 - p) + mu ** (2.0 - p) / (2.0 - p))
        )


def tweedie_log_density(
    y: np.ndarray, mu: np.ndarray, phi: Any, p: float
) -> np.ndarray:
    """Log density (log probability at zero) for ``1 < p < 2``."""
    y, mu, phi = np.broadcast_arrays(
        np.asarray(y, dtype=float), np.asarray(mu, float), np.asarray(phi, float)
    )
    lam = mu ** (2.0 - p) / (phi * (2.0 - p))
    out = -lam.astype(float)
    pos = y > 0
    if not pos.any():
        return np.asarray(out)
    yp, lp = y[pos], lam[pos]
    a = (2.0 - p) / (p - 1.0)
    tau = (phi * (p - 1.0) * mu ** (p - 1.0))[pos]
    # ln of term n: n b - ln n! - ln Gamma(n a) + const
    b = np.log(lp) + a * np.log(yp / tau)
    # the largest term: b = ln n + a ln(n a), from Stirling
    top = np.maximum(np.exp((b - a * np.log(a)) / (1.0 + a)), 1.0)
    half = np.ceil(12.0 * np.sqrt(top / (1.0 + a)) + 12.0)
    first = np.maximum(np.floor(top - half), 1.0)
    width = int(np.max(np.ceil(top + half) - first)) + 1
    big = np.full(yp.shape, -np.inf)
    total = np.zeros(yp.shape)
    for j in range(width):
        n = first + j
        term = n * b - special.gammaln(n + 1.0) - special.gammaln(n * a)
        peak = np.maximum(big, term)
        total = total * np.exp(big - peak) + np.exp(term - peak)
        big = peak
    out[pos] = -lp - yp / tau - np.log(yp) + big + np.log(total)
    return np.asarray(out)


def tweedie_profile_phi(
    y: np.ndarray, mu: np.ndarray, weights: np.ndarray, p: float
) -> Tuple[float, float]:
    """``(phi, log-likelihood)`` maximising over ``phi`` at the fitted
    means; a prior weight divides the dispersion."""
    start = float(np.sum(weights * (y - mu) ** 2 / mu**p) / max(np.sum(weights > 0), 1))

    def loss(lnphi: float) -> float:
        phi = np.exp(lnphi) / weights[live]
        return -float(np.sum(tweedie_log_density(y[live], mu[live], phi, p)))

    live = weights > 0
    centre = np.log(start)
    res = optimize.minimize_scalar(
        loss,
        bounds=(centre - 4.0, centre + 4.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(np.exp(res.x)), -float(res.fun)


def estimate_tweedie_power(
    refit: Callable[[float], np.ndarray], y: np.ndarray, weights: np.ndarray
) -> Tuple[float, float]:
    """``(p, log-likelihood)`` maximising the profile likelihood; ``refit(p)``
    returns the fitted means at that power."""

    def loss(p: float) -> float:
        return -tweedie_profile_phi(y, refit(float(p)), weights, float(p))[1]

    grid = np.linspace(1.05, 1.95, 10)
    values = [loss(p) for p in grid]
    i = int(np.argmin(values))
    lo = POWER_RANGE[0] if i == 0 else grid[i - 1]
    hi = POWER_RANGE[1] if i == len(grid) - 1 else grid[i + 1]
    res = optimize.minimize_scalar(
        loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-9}
    )
    return float(res.x), -float(res.fun)
