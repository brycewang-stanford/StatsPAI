"""Likelihoods and maximum-likelihood fits of the GPD and the GEV.

Log densities are complex-safe (see
:mod:`statspai.regression._optim_helpers`); points outside the support
get ``-inf``.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Tuple

import numpy as np

from ..exceptions import ConvergenceWarning, MethodIncompatibility

_XI_ZERO = 1e-10


def gpd_logpdf(y: np.ndarray, xi: Any, beta: Any) -> Any:
    """Log density of the GPD at the excesses ``y`` (complex-safe)."""
    arg = 1.0 + xi * y / beta
    inside = np.real(arg) > 0
    safe = np.where(inside, arg, 1.0)
    if abs(np.real(xi)) < _XI_ZERO:
        val = -np.log(beta) - y / beta
    else:
        val = -np.log(beta) - (1.0 + 1.0 / xi) * np.log(safe)
    return np.where(inside, val, -np.inf)


def gev_logpdf(m: np.ndarray, xi: Any, sigma: Any, mu: Any) -> Any:
    """Log density of the GEV at the maxima ``m`` (complex-safe)."""
    z = (m - mu) / sigma
    if abs(np.real(xi)) < _XI_ZERO:
        return -np.log(sigma) - z - np.exp(-z)
    arg = 1.0 + xi * z
    inside = np.real(arg) > 0
    safe = np.where(inside, arg, 1.0)
    val = -np.log(sigma) - (1.0 + 1.0 / xi) * np.log(safe) - safe ** (-1.0 / xi)
    return np.where(inside, val, -np.inf)


def _fit(
    obs: Callable[[Any], Any],
    natural: Callable[[Any], Any],
    starts: list,
    to_natural: Callable[[np.ndarray], np.ndarray],
    function: str,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    from ..regression._optim_helpers import (
        inverse_information,
        ml_fit,
        ml_scores_hessian,
    )

    best: Any = None
    for u0 in starts:
        with np.errstate(all="ignore"):
            u, _s, _h, conv, _g, _it = ml_fit(obs, np.asarray(u0, dtype=float))
            ll = float(np.sum(np.real(obs(u))))
        if np.isfinite(ll) and (best is None or ll > best[1]):
            best = (u, ll, conv)
    if best is None:
        raise MethodIncompatibility(
            f"{function}: no starting value gave a finite likelihood.",
            recovery_hint="Check the data for extreme outliers or ties.",
        )
    u, _ll, conv = best
    theta = to_natural(u)
    with np.errstate(all="ignore"):
        _scores, H = ml_scores_hessian(natural, theta)
        ll = float(np.sum(np.real(natural(theta))))
    vcov = inverse_information(H)
    if not conv:
        warnings.warn(
            f"{function}: the optimiser did not reach a maximum; the estimates "
            "and standard errors are not valid (converged=False).",
            ConvergenceWarning,
            stacklevel=4,
        )
    return theta, vcov, ll, bool(conv)


def fit_gpd_ml(
    excess: np.ndarray, function: str
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """ML fit of ``(xi, beta)`` to positive excesses; returns theta, vcov, ll."""
    s = float(np.mean(excess))
    y = excess / s

    def obs(u: Any) -> Any:
        return gpd_logpdf(y, u[0], np.exp(u[1]))

    def natural(t: Any) -> Any:
        return gpd_logpdf(excess, t[0], t[1])

    m, v = float(np.mean(y)), float(np.var(y))
    xi0 = 0.5 * (1.0 - m * m / v) if v > 0 else 0.1
    beta0 = 0.5 * m * (m * m / v + 1.0) if v > 0 else 1.0
    starts = [[xi0, np.log(max(beta0, 1e-3))], [0.1, 0.0], [-0.1, 0.0]]

    def to_natural(u: np.ndarray) -> np.ndarray:
        return np.array([float(np.real(u[0])), s * float(np.exp(np.real(u[1])))])

    return _fit(obs, natural, starts, to_natural, function)


def fit_gev_ml(
    maxima: np.ndarray, function: str
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """ML fit of ``(xi, sigma, mu)`` to block maxima; returns theta, vcov, ll."""
    c = float(np.mean(maxima))
    s = float(np.std(maxima))
    if not s > 0:
        raise MethodIncompatibility(
            f"{function}: the block maxima are all equal.",
            recovery_hint="Use longer blocks or check the series.",
        )
    m = (maxima - c) / s

    def obs(u: Any) -> Any:
        return gev_logpdf(m, u[0], np.exp(u[1]), u[2])

    def natural(t: Any) -> Any:
        return gev_logpdf(maxima, t[0], t[1], t[2])

    sig0 = np.sqrt(6.0) / np.pi
    mu0 = -0.5772156649 * sig0
    starts = [[xi0, np.log(sig0), mu0] for xi0 in (0.1, -0.1, 0.3)]

    def to_natural(u: np.ndarray) -> np.ndarray:
        u = np.real(u)
        return np.array([u[0], s * np.exp(u[1]), c + s * u[2]], dtype=float)

    return _fit(obs, natural, starts, to_natural, function)


def rlargest_logpdf(m: np.ndarray, xi: Any, sigma: Any, mu: Any) -> Any:
    """Log density of the ``r`` largest values of each block (rows of ``m``,
    in decreasing order): ``exp(-t_r) prod t_k^(1 + xi) / sigma`` with ``t = (1
    + xi z)^(-1/xi)``. A row may end in NaN: its block then has fewer values.
    Complex-safe."""
    seen = np.isfinite(m)
    count = seen.sum(axis=1)
    last = np.take_along_axis(m, count[:, None] - 1, axis=1)
    z = (np.where(seen, m, last) - mu) / sigma
    if abs(np.real(xi)) < _XI_ZERO:
        logt = -z
        inside = np.ones(m.shape[0], dtype=bool)
    else:
        arg = 1.0 + xi * z
        ok = np.real(arg) > 0
        inside = ok.all(axis=1)
        logt = -np.log(np.where(ok, arg, 1.0)) / xi
    val = (
        (1.0 + xi) * (logt * seen).sum(axis=1)
        - count * np.log(sigma)
        - np.exp(logt[:, -1])
    )
    return np.where(inside, val, -np.inf)


def fit_rlargest_ml(
    top: np.ndarray, function: str
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """ML fit of ``(xi, sigma, mu)`` to the ``r`` largest values per block."""
    c = float(np.mean(top[:, 0]))
    s = float(np.std(top[:, 0]))
    if not s > 0:
        raise MethodIncompatibility(
            f"{function}: the block maxima are all equal.",
            recovery_hint="Use longer blocks or check the series.",
        )
    m = (top - c) / s

    def obs(u: Any) -> Any:
        return rlargest_logpdf(m, u[0], np.exp(u[1]), u[2])

    def natural(t: Any) -> Any:
        return rlargest_logpdf(top, t[0], t[1], t[2])

    sig0 = np.sqrt(6.0) / np.pi
    mu0 = -0.5772156649 * sig0
    low = float(np.nanmin(m))
    starts = []
    for xi0 in (0.1, -0.1, 0.3, 0.02):
        sig = sig0
        # every value must be inside the support
        if xi0 > 0 and 1.0 + xi0 * (low - mu0) / sig <= 0:
            sig = 1.1 * xi0 * (mu0 - low)
        if xi0 < 0 and 1.0 + xi0 * (float(np.nanmax(m)) - mu0) / sig <= 0:
            sig = -1.1 * xi0 * (float(np.nanmax(m)) - mu0)
        starts.append([xi0, np.log(sig), mu0])

    def to_natural(u: np.ndarray) -> np.ndarray:
        u = np.real(u)
        return np.array([u[0], s * np.exp(u[1]), c + s * u[2]], dtype=float)

    return _fit(obs, natural, starts, to_natural, function)


def gev_return_level(theta: np.ndarray, k: float) -> float:
    """Level exceeded with probability ``1 / k`` by one block maximum."""
    xi, sigma, mu = (float(v) for v in theta)
    yp = -np.log(1.0 - 1.0 / k)
    if abs(xi) < _XI_ZERO:
        return float(mu - sigma * np.log(yp))
    return float(mu + sigma / xi * (yp ** (-xi) - 1.0))


def gev_return_level_profile_ci(
    maxima: np.ndarray, theta: np.ndarray, ll_max: float, k: float, conf: float
) -> Tuple[float, float]:
    """Profile-likelihood interval of the ``k``-block return level."""
    from scipy import optimize

    from .._deferred import stats

    yp = -np.log(1.0 - 1.0 / k)
    crit = 0.5 * float(stats.chi2.ppf(conf, 1))
    s = float(np.std(maxima))

    def profile(level: float, start: np.ndarray) -> Tuple[float, np.ndarray]:
        def nll(v: np.ndarray) -> float:
            xi, sigma = float(v[0]), s * float(np.exp(v[1]))
            if abs(xi) < _XI_ZERO:
                mu = level + sigma * np.log(yp)
            else:
                mu = level - sigma / xi * (yp ** (-xi) - 1.0)
            with np.errstate(all="ignore"):
                val = float(np.sum(gev_logpdf(maxima, xi, sigma, mu)))
            if np.isfinite(val):
                return -val
            # Outside the support: a wall that slopes back towards it, so
            # the simplex can walk in from an infeasible start.
            arg = 1.0 + xi * (maxima - mu) / sigma
            return 1e10 * (1.0 + float(np.sum(np.maximum(-arg, 0.0))))

        best = optimize.minimize(
            nll,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
        )
        best = optimize.minimize(
            nll,
            best.x,
            method="Nelder-Mead",
            options={"xatol": 1e-12, "fatol": 1e-13, "maxiter": 4000},
        )
        return -float(best.fun), np.asarray(best.x)

    level0 = gev_return_level(theta, k)
    v0 = np.array([float(theta[0]), np.log(float(theta[1]) / s)])
    scale = max(float(theta[1]), 1e-12)

    def best_profile(level: float, starts: list) -> Tuple[float, np.ndarray]:
        found = [profile(level, st) for st in starts]
        return max(found, key=lambda item: item[0])

    bounds = []
    for direction in (-1.0, 1.0):
        # Walk outward with warm starts: from the MLE's shape and scale a
        # distant level puts maxima outside the support, so each profile
        # starts from the optimum at the previous level.
        prev_level, prev_v = level0, v0
        step = 0.25 * scale
        far = np.nan
        far_v = v0
        for _ in range(80):
            level = prev_level + direction * step
            ll_p, v = best_profile(level, [prev_v, v0])
            if ll_max - ll_p - crit > 0:
                far, far_v = level, v
                break
            prev_level, prev_v = level, v
            step *= 1.4
        if not np.isfinite(far):
            bounds.append(np.inf * direction)
            continue
        anchor_v = prev_v

        def gap(level: float) -> float:
            return ll_max - best_profile(level, [anchor_v, far_v])[0] - crit

        bounds.append(
            float(optimize.brentq(gap, *sorted((prev_level, far)), xtol=1e-10 * scale))
        )
    return bounds[0], bounds[1]
