"""Probability-weighted-moment estimators of the GPD and the GEV."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..exceptions import IdentificationFailure
from .lmoments import sample_pwm


def fit_gpd_pwm(excess: np.ndarray, function: str) -> Tuple[np.ndarray, np.ndarray]:
    """Hosking and Wallis (1987) with plotting positions ``(i - 0.35) / n``;
    returns ``(xi, beta)`` and their asymptotic covariance (NaN when ``xi >=
    1/2``)."""
    y = np.sort(excess)
    n = y.size
    p = (np.arange(1, n + 1) - 0.35) / n
    a0 = float(y.mean())
    a1 = float(np.mean(y * (1.0 - p)))
    if not a0 - 2.0 * a1 > 0:
        raise IdentificationFailure(
            f"{function}: the probability-weighted moments of the excesses do not "
            "correspond to a generalised Pareto distribution.",
            recovery_hint="Use method='ml' or another threshold.",
        )
    xi = 2.0 - a0 / (a0 - 2.0 * a1)
    beta = 2.0 * a0 * a1 / (a0 - 2.0 * a1)
    V: np.ndarray = np.full((2, 2), np.nan)
    if xi < 0.5:
        # in Hosking and Wallis's sign, k = -xi
        d = (1.0 - 2.0 * xi) * (3.0 - 2.0 * xi) * n
        V[0, 0] = (1.0 - xi) * (2.0 - xi) ** 2 * (1.0 - xi + 2.0 * xi**2)
        V[1, 1] = beta**2 * (7.0 - 18.0 * xi + 11.0 * xi**2 - 2.0 * xi**3)
        V[0, 1] = V[1, 0] = (
            -beta * (2.0 - xi) * (2.0 - 6.0 * xi + 7.0 * xi**2 - 2.0 * xi**3)
        )
        V = V / d
    return np.array([xi, beta]), V


def _gev_from_pwm(b: np.ndarray) -> np.ndarray:
    """``(xi, sigma, mu)`` that reproduce ``b0, b1, b2``."""
    from scipy.optimize import brentq
    from scipy.special import gamma

    target = (3.0 * b[2] - b[0]) / (2.0 * b[1] - b[0])

    def ratio(xi: float) -> float:
        if abs(xi) < 1e-7:
            l2, l3 = np.log(2.0), np.log(3.0)
            return float(l3 / l2 * (1.0 + 0.5 * xi * (l3 - l2)))
        return float((3.0**xi - 1.0) / (2.0**xi - 1.0))

    xi = float(brentq(lambda v: ratio(v) - target, -30.0, 1.0 - 1e-9, xtol=1e-14))
    d = 2.0 * b[1] - b[0]
    if abs(xi) < 1e-7:
        sigma = d / np.log(2.0)
        return np.array([xi, sigma, b[0] - 0.5772156649015329 * sigma])
    g = gamma(1.0 - xi)
    sigma = d * xi / (g * (2.0**xi - 1.0))
    return np.array([xi, sigma, b[0] - sigma * (g - 1.0) / xi])


def fit_gev_pwm(maxima: np.ndarray, function: str) -> Tuple[np.ndarray, np.ndarray]:
    """Hosking, Wallis and Wood (1985), with the exact equation for the
    shape; covariance by the delta method from the influence functions of the
    sample moments (NaN when ``xi >= 1/2``, where they have no variance)."""
    b, infl = sample_pwm(maxima, 3)
    d = 2.0 * b[1] - b[0]
    lo, hi = 1.0 + 1e-12, 2.0 - 1e-9
    if not d > 0 or not lo < (3.0 * b[2] - b[0]) / d < hi:
        raise IdentificationFailure(
            f"{function}: the probability-weighted moments of the maxima do not "
            "correspond to a GEV distribution with a finite mean.",
            recovery_hint="Use method='ml'.",
        )
    theta = _gev_from_pwm(b)
    n = maxima.size
    if theta[0] >= 0.5:
        return theta, np.full((3, 3), np.nan)
    J = np.empty((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1e-6 * d
        J[:, k] = (_gev_from_pwm(b + e) - _gev_from_pwm(b - e)) / (2.0 * e[k])
    W = infl @ J.T
    return theta, W.T @ W / (n - 1) / n
