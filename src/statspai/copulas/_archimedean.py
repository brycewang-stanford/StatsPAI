"""Archimedean copulas: generators, densities, dependence and sampling.

A copula ``C(u) = psi(phi(u1) + ... + phi(ud))`` with ``phi = psi^-1``. Its
density is ``|psi^(d)(sum phi(u_j))| * prod |phi'(u_j)|``; the derivatives of
the generator follow from polynomial recursions, so no symbolic algebra is
needed.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, List, Tuple

import numpy as np

ARCHIMEDEAN = ("clayton", "gumbel", "frank", "joe")


def _logsum_poly(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    """log of a polynomial with coefficients ``coef[0..m]`` at ``x > 0``."""
    out = np.zeros_like(x)
    for c in coef[::-1]:
        out = out * x + c
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.log(out))


def _gumbel_poly(a: float, d: int) -> np.ndarray:
    """``(-1)^d psi^(d)(t) = psi(t) t^-d Q(t^a)`` for ``psi = exp(-t^a)``."""
    Q: np.ndarray = np.zeros(d + 1)
    Q[0] = 1.0
    k = np.arange(d + 1)
    for n in range(d):
        new = (n - a * k) * Q
        new[1:] += a * Q[:-1]
        Q = new
    return Q


def _joe_poly(a: float, d: int) -> np.ndarray:
    """``(-1)^(d-1) D^d[y^a] = y^a R(z)`` with ``y = 1 - exp(-t)`` and
    ``z = (1 - y) / y``."""
    R = np.zeros(d + 1)
    R[0] = 1.0
    k = np.arange(d + 1)
    for n in range(d):
        # D[y^a R] = y^a (a z R - z (1 + z) R'), signs flipped each time
        new = np.zeros(d + 1)
        new -= k * R
        new[1:] += (a - k[:-1]) * R[:-1]
        R = new if n == 0 else -new
    return R


@lru_cache(maxsize=32)
def _eulerian(n: int) -> Tuple[float, ...]:
    """Eulerian numbers ``A(n, 0..n-1)``."""
    row: List[float] = [1.0]
    for m in range(2, n + 1):
        row = [
            (k + 1) * (row[k] if k < m - 1 else 0.0)
            + (m - k) * (row[k - 1] if k > 0 else 0.0)
            for k in range(m)
        ]
    return tuple(row)


def logpdf(family: str, U: np.ndarray, theta: float) -> np.ndarray:
    """Log density at the rows of ``U`` in the open unit cube."""
    d = U.shape[1]
    lu = np.log(U)
    if family == "clayton":
        # log(1 + sum(u^-theta - 1)) on the log scale
        top = (-theta * lu).max(axis=1)
        s = np.exp(-theta * lu - top[:, None]).sum(axis=1) - (d - 1) * np.exp(-top)
        log_t = top + np.log(s)
        return np.asarray(
            np.log1p(theta * np.arange(1, d)).sum()
            - (1.0 + theta) * lu.sum(axis=1)
            - (d + 1.0 / theta) * log_t
        )
    if family == "gumbel":
        if theta == 1.0:
            return np.zeros(U.shape[0])
        a = 1.0 / theta
        x = -lu
        lx = np.log(x)
        top = theta * lx.max(axis=1)
        lt = top + np.log(np.exp(theta * lx - top[:, None]).sum(axis=1))
        ta = np.exp(a * lt)
        return np.asarray(
            -ta
            - d * lt
            + _logsum_poly(_gumbel_poly(a, d), ta)
            + d * np.log(theta)
            + ((theta - 1.0) * lx - lu).sum(axis=1)
        )
    if family == "joe":
        if theta == 1.0:
            return np.zeros(U.shape[0])
        a = 1.0 / theta
        lv = np.log1p(-U)  # log(1 - u)
        p = -np.expm1(theta * lv)  # 1 - (1-u)^theta = exp(-phi)
        lz = np.log(p).sum(axis=1)  # log exp(-t)
        y = -np.expm1(lz)
        ly = np.log(y)
        z = np.exp(lz - ly)
        return np.asarray(
            a * ly
            + _logsum_poly(_joe_poly(a, d), z)
            + d * np.log(theta)
            + ((theta - 1.0) * lv - np.log(p)).sum(axis=1)
        )
    if family == "frank":
        if theta == 0.0:
            return np.zeros(U.shape[0])
        if d == 2:
            e = -np.expm1(-theta)
            ab = np.expm1(-theta * U[:, 0]) * np.expm1(-theta * U[:, 1])
            return np.asarray(
                np.log(theta * e) - theta * U.sum(axis=1) - 2.0 * np.log(np.abs(e - ab))
            )
        le = np.log(-np.expm1(-theta))
        lh = (1 - d) * le + np.log(-np.expm1(-theta * U)).sum(axis=1)
        h = np.exp(lh)
        # Li_{-(d-1)}(h) = sum_k A(d-1, k) h^(k+1) / (1 - h)^d
        num = _logsum_poly(np.array(_eulerian(d - 1)), h)
        return np.asarray(
            (d - 1) * (np.log(theta) - le)
            + num
            - d * np.log1p(-h)
            - theta * U.sum(axis=1)
        )
    raise KeyError(family)


def cdf(family: str, U: np.ndarray, theta: float) -> np.ndarray:
    """Distribution function; coordinates may be 0 or 1."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if family == "clayton":
            s = (U ** (-theta)).sum(axis=1) - (U.shape[1] - 1)
            out = s ** (-1.0 / theta)
        elif family == "gumbel":
            t = ((-np.log(U)) ** theta).sum(axis=1)
            out = np.exp(-(t ** (1.0 / theta)))
        elif family == "joe":
            p = np.prod(-np.expm1(theta * np.log1p(-U)), axis=1)
            out = -np.expm1(np.log1p(-p) / theta)
        else:
            if theta == 0.0:
                return np.asarray(np.prod(U, axis=1))
            e = np.expm1(-theta)
            h = np.prod(np.expm1(-theta * U), axis=1) / e ** (U.shape[1] - 1)
            out = -np.log1p(h) / theta
    out = np.where(np.any(U <= 0, axis=1), 0.0, out)
    return np.asarray(np.where(np.all(U >= 1, axis=1), 1.0, out))


def _debye1(x: float) -> float:
    from scipy.integrate import quad

    if abs(x) < 1e-4:
        return 1.0 - x / 4.0 + x * x / 36.0
    # the integrand has no mass left beyond 60
    top = min(abs(x), 60.0)
    val = quad(lambda s: s / np.expm1(s) if s else 1.0, 0.0, top, epsabs=1e-13)[0]
    return float(val / abs(x) + (abs(x) / 2.0 if x < 0 else 0.0))


def tau(family: str, theta: float) -> float:
    """Kendall's tau of a pair."""
    if family == "clayton":
        return theta / (theta + 2.0)
    if family == "gumbel":
        return 1.0 - 1.0 / theta
    if family == "frank":
        if abs(theta) < 1e-6:
            return theta / 9.0
        return 1.0 - 4.0 / theta * (1.0 - _debye1(theta))
    from scipy.special import digamma, polygamma

    if abs(theta - 2.0) < 1e-6:
        return float(1.0 - polygamma(1, 2.0))
    return float(
        1.0 + 2.0 / (2.0 - theta) * (digamma(2.0) - digamma(2.0 / theta + 1.0))
    )


def theta_from_tau(family: str, t: float) -> float:
    """Inverse of :func:`tau`."""
    if family == "clayton":
        return 2.0 * t / (1.0 - t)
    if family == "gumbel":
        return 1.0 / (1.0 - t)
    from scipy.optimize import brentq

    if family == "frank":
        if t == 0:
            return 0.0
        root = brentq(lambda s: tau("frank", s) - abs(t), 1e-8, 1e4, xtol=1e-13)
        return float(np.sign(t) * root)
    return float(brentq(lambda s: tau("joe", s) - t, 1.0, 1e4, xtol=1e-13))


def tails(family: str, theta: float) -> Tuple[float, float]:
    """Lower and upper tail-dependence coefficient of a pair."""
    if family == "clayton":
        return float(2.0 ** (-1.0 / theta)), 0.0
    if family in ("gumbel", "joe"):
        return 0.0, float(2.0 - 2.0 ** (1.0 / theta))
    return 0.0, 0.0


def _frailty(family: str, theta: float, n: int, rng: np.random.Generator) -> Any:
    """The mixing variable whose Laplace transform is the generator."""
    if family == "clayton":
        return rng.gamma(1.0 / theta, size=n)
    a = 1.0 / theta
    if family == "gumbel":  # positive stable, Chambers-Mallows-Stuck
        if a == 1.0:
            return np.ones(n)
        angle = np.pi * rng.uniform(size=n)
        e = rng.exponential(size=n)
        return (
            np.sin(a * angle)
            / np.sin(angle) ** (1.0 / a)
            * (np.sin((1.0 - a) * angle) / e) ** ((1.0 - a) / a)
        )
    if family == "frank":
        return rng.logseries(-np.expm1(-theta), size=n).astype(float)
    # Sibuya(a): P(V > k) = prod_{i<=k} (1 - a / i); a uniform mixture of
    # geometric draws with success probability from a beta distribution
    if a == 1.0:
        return np.ones(n)
    p = rng.gamma(a, size=n)
    p = p / (p + rng.gamma(1.0 - a, size=n))
    p = np.maximum(p, 1e-300)
    u = rng.uniform(size=n)
    return np.floor(np.log(u) / np.log1p(-p)) + 1.0


def sample(
    family: str, theta: float, n: int, d: int, rng: np.random.Generator
) -> np.ndarray:
    """``n`` draws of dimension ``d``."""
    if family == "frank" and theta == 0.0:
        return rng.uniform(size=(n, d))
    if family == "frank" and theta < 0.0:  # d = 2, by inversion
        u, w = rng.uniform(size=n), rng.uniform(size=n)
        g = np.exp(-theta * u)
        v = -np.log1p(w * np.expm1(-theta) / (w + (1.0 - w) * g)) / theta
        return np.column_stack([u, np.clip(v, 0.0, 1.0)])
    V = _frailty(family, theta, n, rng)
    t = rng.exponential(size=(n, d)) / V[:, None]
    if family == "clayton":
        U = np.exp(-np.log1p(t) / theta)
    elif family == "gumbel":
        U = np.exp(-(t ** (1.0 / theta)))
    elif family == "frank":
        U = -np.log1p(np.exp(-t) * np.expm1(-theta)) / theta
    else:
        U = -np.expm1(np.log(-np.expm1(-t)) / theta)
    return np.asarray(U)
