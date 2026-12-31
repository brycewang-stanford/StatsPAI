"""Densities, quantiles and tail means of the return distributions.

Every log density takes a (possibly complex) parameter vector in the
natural parameterisation and is written with complex-safe primitives, so
:func:`statspai.regression._optim_helpers.ml_fit` can differentiate it by
the complex step. Branches on the sign of an argument look at its real
part only.

Parameterisations (``z = (x - mean) / sd``):

* ``normal``: ``(mean, sd)``.
* ``t``: location-scale Student t ``(m, s, df)``, as MASS ``fitdistr(x,
  "t")``; ``s`` is a scale, not the standard deviation.
* ``std``: Student t with mean ``mean`` and standard deviation ``sd``
  (``nu > 2``), as fGarch ``dstd``.
* ``ged``: generalised error distribution with mean ``mean`` and standard
  deviation ``sd``, ``nu > 0`` (``nu = 2`` is normal), as fGarch ``dged``.
* ``sstd`` / ``sged``: the Fernandez-Steel skewed versions of ``std`` /
  ``ged`` (skewness ``xi > 0``, ``xi = 1`` symmetric), re-centred and
  re-scaled so that ``mean`` and ``sd`` are the mean and the standard
  deviation, as fGarch ``dsstd`` / ``dsged``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import numpy as np
from scipy import integrate, special

from .._deferred import stats

_LOG2PI = float(np.log(2.0 * np.pi))

#: Parameter names of each distribution, in the order of the vector.
PARAM_NAMES: Dict[str, Tuple[str, ...]] = {
    "normal": ("mean", "sd"),
    "t": ("m", "s", "df"),
    "std": ("mean", "sd", "nu"),
    "ged": ("mean", "sd", "nu"),
    "sstd": ("mean", "sd", "nu", "xi"),
    "sged": ("mean", "sd", "nu", "xi"),
}


def _abs(u: Any) -> Any:
    """``|u|`` that keeps the imaginary part of a complex-step argument."""
    return u * np.where(np.real(u) < 0, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Unit-variance symmetric bases: log density, first absolute moment
# ---------------------------------------------------------------------------


def _std_base_logpdf(u: Any, nu: Any) -> Any:
    """Log density of a Student t scaled to unit variance (``nu > 2``)."""
    return (
        special.loggamma((nu + 1.0) / 2.0)
        - special.loggamma(nu / 2.0)
        - 0.5 * np.log(np.pi * (nu - 2.0))
        - (nu + 1.0) / 2.0 * np.log(1.0 + u * u / (nu - 2.0))
    )


def _std_base_m1(nu: Any) -> Any:
    """``E|Z|`` of the unit-variance Student t."""
    return (
        2.0
        * np.sqrt(nu - 2.0)
        * np.exp(special.loggamma((nu + 1.0) / 2.0) - special.loggamma(nu / 2.0))
        / (np.sqrt(np.pi) * (nu - 1.0))
    )


def _ged_lambda(nu: Any) -> Any:
    return np.sqrt(
        2.0 ** (-2.0 / nu)
        * np.exp(special.loggamma(1.0 / nu) - special.loggamma(3.0 / nu))
    )


def _ged_base_logpdf(u: Any, nu: Any) -> Any:
    """Log density of the unit-variance generalised error distribution."""
    lam = _ged_lambda(nu)
    return (
        np.log(nu)
        - np.log(lam)
        - (1.0 + 1.0 / nu) * np.log(2.0)
        - special.loggamma(1.0 / nu)
        - 0.5 * _abs(u / lam) ** nu
    )


def _ged_base_m1(nu: Any) -> Any:
    """``E|Z|`` of the unit-variance GED."""
    return (
        _ged_lambda(nu)
        * 2.0 ** (1.0 / nu)
        * np.exp(special.loggamma(2.0 / nu) - special.loggamma(1.0 / nu))
    )


_BASES: Dict[str, Tuple[Callable[..., Any], Callable[..., Any]]] = {
    "sstd": (_std_base_logpdf, _std_base_m1),
    "sged": (_ged_base_logpdf, _ged_base_m1),
}


def _skew_moments(m1: Any, xi: Any) -> Tuple[Any, Any]:
    """Mean and standard deviation of the Fernandez-Steel skewed base."""
    mu = m1 * (xi - 1.0 / xi)
    sigma = np.sqrt((1.0 - m1 * m1) * (xi * xi + 1.0 / (xi * xi)) + 2.0 * m1 * m1 - 1.0)
    return mu, sigma


# ---------------------------------------------------------------------------
# Log densities in the natural parameterisation (complex-safe)
# ---------------------------------------------------------------------------


def logpdf(dist: str, x: np.ndarray, theta: Any) -> Any:
    """Per-observation log density of ``dist`` at parameters ``theta``."""
    if dist == "normal":
        mean, sd = theta[0], theta[1]
        z = (x - mean) / sd
        return -0.5 * _LOG2PI - np.log(sd) - 0.5 * z * z
    if dist == "t":
        m, s, df = theta[0], theta[1], theta[2]
        z = (x - m) / s
        return (
            special.loggamma((df + 1.0) / 2.0)
            - special.loggamma(df / 2.0)
            - 0.5 * np.log(df * np.pi)
            - np.log(s)
            - (df + 1.0) / 2.0 * np.log(1.0 + z * z / df)
        )
    if dist == "std":
        mean, sd, nu = theta[0], theta[1], theta[2]
        return _std_base_logpdf((x - mean) / sd, nu) - np.log(sd)
    if dist == "ged":
        mean, sd, nu = theta[0], theta[1], theta[2]
        return _ged_base_logpdf((x - mean) / sd, nu) - np.log(sd)
    if dist in _BASES:
        base_logpdf, base_m1 = _BASES[dist]
        mean, sd, nu, xi = theta[0], theta[1], theta[2], theta[3]
        mu, sigma = _skew_moments(base_m1(nu), xi)
        y = (x - mean) / sd * sigma + mu
        u = np.where(np.real(y) >= 0, y / xi, y * xi)
        return (
            np.log(2.0 / (xi + 1.0 / xi))
            + base_logpdf(u, nu)
            + np.log(sigma)
            - np.log(sd)
        )
    raise KeyError(dist)


# ---------------------------------------------------------------------------
# Distribution functions and quantiles (real parameters)
# ---------------------------------------------------------------------------


def _base_frozen(dist: str, nu: float) -> Any:
    """Frozen scipy distribution of the unit-variance symmetric base."""
    if dist in ("std", "sstd"):
        return stats.t(nu, scale=float(np.sqrt((nu - 2.0) / nu)))
    return stats.gennorm(nu, scale=float(_ged_lambda(nu) * 2.0 ** (1.0 / nu)))


def cdf(dist: str, q: Any, theta: np.ndarray) -> np.ndarray:
    """Distribution function of ``dist`` at ``q``."""
    q = np.asarray(q, dtype=float)
    if dist == "normal":
        return np.asarray(stats.norm.cdf(q, theta[0], theta[1]))
    if dist == "t":
        return np.asarray(stats.t.cdf((q - theta[0]) / theta[1], theta[2]))
    mean, sd, nu = float(theta[0]), float(theta[1]), float(theta[2])
    base = _base_frozen(dist, nu)
    if dist in ("std", "ged"):
        return np.asarray(base.cdf((q - mean) / sd))
    xi = float(theta[3])
    mu, sigma = _skew_moments(float(_BASES[dist][1](nu)), xi)
    y = (q - mean) / sd * sigma + mu
    k = 1.0 + xi * xi
    lower = 2.0 / k * base.cdf(y * xi)
    upper = 1.0 / k + 2.0 * xi * xi / k * (base.cdf(y / xi) - 0.5)
    return np.asarray(np.where(y < 0, lower, upper))


def ppf(dist: str, p: Any, theta: np.ndarray) -> np.ndarray:
    """Quantile function of ``dist`` at probabilities ``p``."""
    p = np.asarray(p, dtype=float)
    if dist == "normal":
        return np.asarray(stats.norm.ppf(p, theta[0], theta[1]))
    if dist == "t":
        return np.asarray(theta[0] + theta[1] * stats.t.ppf(p, theta[2]))
    mean, sd, nu = float(theta[0]), float(theta[1]), float(theta[2])
    base = _base_frozen(dist, nu)
    if dist in ("std", "ged"):
        return np.asarray(mean + sd * base.ppf(p))
    xi = float(theta[3])
    mu, sigma = _skew_moments(float(_BASES[dist][1](nu)), xi)
    k = 1.0 + xi * xi
    p0 = 1.0 / k
    with np.errstate(invalid="ignore"):
        y_low = base.ppf(p * k / 2.0) / xi
        y_up = xi * base.ppf(0.5 + (p - p0) * k / (2.0 * xi * xi))
    y = np.where(p < p0, y_low, y_up)
    return np.asarray(mean + sd * (y - mu) / sigma)


def pdf(dist: str, q: Any, theta: np.ndarray) -> np.ndarray:
    """Density of ``dist`` at ``q``."""
    q = np.asarray(q, dtype=float)
    return np.asarray(np.exp(np.real(logpdf(dist, q, np.asarray(theta, float)))))


def tail_mean(dist: str, alpha: float, theta: np.ndarray) -> float:
    """Expected shortfall: the mean beyond the ``alpha`` quantile.

    For ``alpha < 0.5`` the lower tail ``E[X | X <= q_alpha]``; for
    ``alpha > 0.5`` the upper tail ``E[X | X >= q_alpha]``. Closed forms
    for the normal and Student t families, numerical integration of
    ``x f(x)`` otherwise.
    """
    theta = np.asarray(theta, dtype=float)
    upper = alpha > 0.5
    tail = 1.0 - alpha if upper else alpha
    if dist in ("normal", "t", "std"):
        if dist == "normal":
            loc, scale = float(theta[0]), float(theta[1])
            zq = float(stats.norm.ppf(tail))
            es = -float(stats.norm.pdf(zq)) / tail
        else:
            nu = float(theta[2])
            loc = float(theta[0])
            scale = (
                float(theta[1])
                if dist == "t"
                else float(theta[1] * np.sqrt((nu - 2.0) / nu))
            )
            tq = float(stats.t.ppf(tail, nu))
            es = -float(stats.t.pdf(tq, nu)) / tail * (nu + tq * tq) / (nu - 1.0)
        return float(loc - scale * es) if upper else float(loc + scale * es)
    q = float(ppf(dist, alpha, theta))

    def integrand(v: float) -> float:
        return float(v * pdf(dist, v, theta))

    if upper:
        val, _err = integrate.quad(integrand, q, np.inf, limit=200)
    else:
        val, _err = integrate.quad(integrand, -np.inf, q, limit=200)
    return float(val / tail)


# ---------------------------------------------------------------------------
# Hessian of a density with a kink
# ---------------------------------------------------------------------------


def kink(dist: str, theta: Any) -> Any:
    """Where the log density of ``dist`` is not smooth (complex-safe)."""
    if dist in ("ged", "vg"):
        return theta[0]
    mean, sd, nu, xi = theta
    mu, sigma = _skew_moments(_BASES[dist][1](nu), xi)
    return mean - sd * mu / sigma


def kinked_hessian(
    dist: str,
    f: Callable[[Any], Any],
    x: np.ndarray,
    theta: np.ndarray,
    H: np.ndarray,
) -> np.ndarray:
    """``H`` with the derivatives that move the kink taken on one side of it.

    The skewed laws, ``ged`` and ``vg`` have a second (or a higher)
    derivative that jumps or diverges at the kink. A common difference step
    carries it across the nearest observations. Here the step of each
    observation stays below a hundredth of its distance to the kink. ``f``
    maps the parameters, which may hold one value per observation, to the
    log densities.
    """
    k = theta.size
    eps = 1e-30
    at = float(np.real(kink(dist, theta)))
    away = np.abs(x - at)
    away = np.where(away > 0, away, np.inf)
    out = np.array(H, dtype=float)
    for j in range(k):
        tc = theta.astype(complex)
        tc[j] += 1j * eps
        moves = abs(float(np.imag(kink(dist, tc)))) / eps
        if not moves > 1e-8:
            continue
        # 1e-3 standard errors, with the information of the smooth formula
        base = 1e-3 / np.sqrt(max(-H[j, j], 1e-300))
        step = np.minimum(base, away / (100.0 * moves))
        diffs = []
        for h in (step, 2.0 * step):
            col = np.empty(k)
            for m in range(k):
                side = []
                for sign in (1.0, -1.0):
                    vec = [complex(v) for v in theta]
                    vec[m] += 1j * eps
                    vec[j] = vec[j] + sign * h
                    side.append(np.imag(f(vec)) / eps)
                col[m] = float(np.sum((side[0] - side[1]) / (2.0 * h)))
            diffs.append(col)
        column = (4.0 * diffs[0] - diffs[1]) / 3.0
        out[:, j] = column
        out[j, :] = column
    return out
