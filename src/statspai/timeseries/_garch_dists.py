"""Innovation distributions of :func:`statspai.garch`.

Every distribution is standardised to mean zero and unit variance, so
``eps_t = sigma_t z_t`` has conditional variance ``sigma2_t``:

* ``'normal'``: the standard normal;
* ``'t'``: Student t with ``nu > 2`` degrees of freedom scaled by
  ``sqrt((nu - 2) / nu)``;
* ``'skewt'``: the Fernandez-Steel skewed version of that t, recentred
  and rescaled to mean zero and unit variance (fGarch / rugarch
  ``'sstd'``). With ``g`` the unit-variance t density, the raw variable
  has density ``2 / (xi + 1 / xi) [g(x / xi) 1(x >= 0) + g(x xi) 1(x <
  0)]``, mean ``m1 (xi - 1 / xi)`` and variance ``xi^2 + xi^-2 - 1 -
  m1^2 (xi - 1 / xi)^2`` with ``m1 = E|T|`` the mean absolute value of
  the unit-variance t. ``xi = 1`` is the symmetric t; ``xi > 1`` puts
  more mass on the right.

``'t_scale'`` is the exception: Student t itself, ``eps_t = sigma_t T_nu``,
for any ``nu > 0``. ``sigma2_t`` is then the squared scale; the variance is
``sigma2_t nu / (nu - 2)`` and exists only for ``nu > 2``.

The functions take the distribution parameters as a tuple: ``()`` for
the normal, ``(nu,)`` for the t, ``(nu, xi)`` for the skewed t.
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
from scipy.special import gammaln

from .._deferred import integrate, stats
from ..exceptions import MethodIncompatibility

#: number of parameters each distribution adds at the end of theta
N_DIST_PARAMS = {"normal": 0, "t": 1, "skewt": 2, "t_scale": 1}


def _t_log_density(u: np.ndarray, nu: float) -> np.ndarray:
    """Log density of the unit-variance Student t at ``u``."""
    out: np.ndarray = (
        gammaln((nu + 1.0) / 2.0)
        - gammaln(nu / 2.0)
        - 0.5 * np.log(np.pi * (nu - 2.0))
        - 0.5 * (nu + 1.0) * np.log1p(u * u / (nu - 2.0))
    )
    return out


def _skew_moments(nu: float, xi: float) -> Tuple[float, float]:
    """Mean and standard deviation of the raw Fernandez-Steel variable."""
    m1 = float(
        2.0
        * np.sqrt(nu - 2.0)
        * np.exp(gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0))
        / (np.sqrt(np.pi) * (nu - 1.0))
    )
    mean = m1 * (xi - 1.0 / xi)
    var = xi * xi + 1.0 / (xi * xi) - 1.0 - mean * mean
    return mean, float(np.sqrt(var))


def log_density(z: np.ndarray, dist: str, extra: Tuple[float, ...]) -> np.ndarray:
    """Log density of the standardised innovation at ``z``."""
    z = np.asarray(z, float)
    if dist == "normal":
        out: np.ndarray = -0.5 * (np.log(2.0 * np.pi) + z * z)
        return out
    nu = float(extra[0])
    if dist == "t":
        return _t_log_density(z, nu)
    if dist == "t_scale":
        out = (
            gammaln((nu + 1.0) / 2.0)
            - gammaln(nu / 2.0)
            - 0.5 * np.log(np.pi * nu)
            - 0.5 * (nu + 1.0) * np.log1p(z * z / nu)
        )
        return out
    xi = float(extra[1])
    mean, sd = _skew_moments(nu, xi)
    x = sd * z + mean
    scaled = np.where(x >= 0.0, x / xi, x * xi)
    out = np.log(sd) + np.log(2.0 / (xi + 1.0 / xi)) + _t_log_density(scaled, nu)
    return out


def loglik_terms(
    eps: np.ndarray, s2: np.ndarray, dist: str, extra: Tuple[float, ...]
) -> np.ndarray:
    """Per-observation log-likelihood ``log f(eps / sigma) - log sigma``."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if dist == "normal":
            out: np.ndarray = -0.5 * (np.log(2 * np.pi) + np.log(s2) + eps * eps / s2)
            return out
        sd = np.sqrt(s2)
        out = log_density(eps / sd, dist, extra) - np.log(sd)
        return out


def cdf(z: float, dist: str, extra: Tuple[float, ...]) -> float:
    """Distribution function of the standardised innovation."""
    if dist == "normal":
        return float(stats.norm.cdf(z))
    nu = float(extra[0])
    if dist == "t_scale":
        return float(stats.t.cdf(z, nu))
    c = float(np.sqrt((nu - 2.0) / nu))
    if dist == "t":
        return float(stats.t.cdf(z / c, nu))
    xi = float(extra[1])
    mean, sd = _skew_moments(nu, xi)
    x = sd * z + mean
    if x < 0.0:
        return float(2.0 / (xi * xi + 1.0) * stats.t.cdf(xi * x / c, nu))
    p0 = 1.0 / (1.0 + xi * xi)
    return float(
        p0 + 2.0 * xi * xi / (1.0 + xi * xi) * (stats.t.cdf(x / xi / c, nu) - 0.5)
    )


def quantile(p: float, dist: str, extra: Tuple[float, ...]) -> float:
    """Quantile of the standardised innovation (the inverse of :func:`cdf`)."""
    if dist == "normal":
        return float(stats.norm.ppf(p))
    nu = float(extra[0])
    if dist == "t_scale":
        return float(stats.t.ppf(p, nu))
    c = float(np.sqrt((nu - 2.0) / nu))
    if dist == "t":
        return float(stats.t.ppf(p, nu) * c)
    xi = float(extra[1])
    mean, sd = _skew_moments(nu, xi)
    p0 = 1.0 / (1.0 + xi * xi)
    if p < p0:
        x = float(stats.t.ppf(p * (xi * xi + 1.0) / 2.0, nu)) * c / xi
    else:
        u = 0.5 + (p - p0) * (1.0 + xi * xi) / (2.0 * xi * xi)
        x = xi * float(stats.t.ppf(u, nu)) * c
    return (x - mean) / sd


def _expect(
    fun: Callable[[float], float], dist: str, extra: Tuple[float, ...]
) -> float:
    """``E fun(z)`` by numerical integration over the density."""

    def integrand(z: float) -> float:
        return float(fun(z) * np.exp(log_density(np.array([z]), dist, extra)[0]))

    lo, _ = integrate.quad(integrand, -np.inf, 0.0, limit=200)
    hi, _ = integrate.quad(integrand, 0.0, np.inf, limit=200)
    return float(lo + hi)


def abs_moment(delta: float, dist: str, extra: Tuple[float, ...]) -> float:
    """``E |z|^delta`` of the standardised innovation."""
    if dist == "normal":
        return float(
            2.0 ** (delta / 2.0) * np.exp(gammaln((delta + 1.0) / 2.0)) / np.sqrt(np.pi)
        )
    if dist == "t":
        nu = float(extra[0])
        if delta >= nu:
            return float("inf")
        return float(
            (nu - 2.0) ** (delta / 2.0)
            * np.exp(
                gammaln((delta + 1.0) / 2.0)
                + gammaln((nu - delta) / 2.0)
                - gammaln(nu / 2.0)
            )
            / np.sqrt(np.pi)
        )
    return _expect(lambda z: abs(z) ** delta, dist, extra)


def power_news_moment(
    gamma: float, delta: float, dist: str, extra: Tuple[float, ...]
) -> float:
    """``E (|z| - gamma z)^delta``: the expected news term of an APARCH
    model. For a symmetric distribution it is ``((1 - gamma)^delta + (1 +
    gamma)^delta) / 2 * E|z|^delta``."""
    if dist in ("normal", "t"):
        half = 0.5 * ((1.0 - gamma) ** delta + (1.0 + gamma) ** delta)
        return float(half * abs_moment(delta, dist, extra))
    return _expect(lambda z: (abs(z) - gamma * z) ** delta, dist, extra)


def tail_mean(alpha: float, dist: str, extra: Tuple[float, ...]) -> float:
    """``E[z | z <= q_alpha]`` for ``alpha < 0.5``, ``E[z | z >= q_alpha]``
    for ``alpha > 0.5``: the expected shortfall of the standardised
    innovation, by numerical integration."""
    if dist == "t_scale" and not float(extra[0]) > 1.0:
        raise MethodIncompatibility(
            f"expected_shortfall: a Student t with nu = {float(extra[0]):.3f} "
            "has no mean, so the shortfall is infinite.",
            recovery_hint="Report value_at_risk instead.",
        )
    q = quantile(alpha, dist, extra)

    def integrand(z: float) -> float:
        return float(z * np.exp(log_density(np.array([z]), dist, extra)[0]))

    if alpha < 0.5:
        val, _ = integrate.quad(integrand, -np.inf, q, limit=200)
        return float(val / alpha)
    val, _ = integrate.quad(integrand, q, np.inf, limit=200)
    return float(val / (1.0 - alpha))
