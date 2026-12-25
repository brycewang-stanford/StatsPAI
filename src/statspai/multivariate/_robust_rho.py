"""Bounded loss functions of multivariate S-, M- and MM-estimators and the
constants that make them consistent at the normal distribution."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Tuple

import numpy as np


def normal_mean(f: Callable[[np.ndarray], np.ndarray], p: int, knots: tuple) -> float:
    """``E f(D)`` with ``D^2`` chi-squared with ``p`` degrees of freedom, by
    Gauss-Legendre panels split at ``knots``."""
    from scipy.stats import chi

    x, w = np.polynomial.legendre.leggauss(60)
    top = float(chi.isf(1e-18, p))
    edges = sorted({0.0, *[k for k in knots if 0 < k < top], top})
    edges = [
        *[a + (b - a) * j / 4 for a, b in zip(edges, edges[1:]) for j in range(4)],
        top,
    ]
    total = 0.0
    for a, b in zip(edges, edges[1:]):
        d = 0.5 * (b - a) * x + 0.5 * (a + b)
        total += 0.5 * (b - a) * float(w @ (f(d) * chi.pdf(d, p)))
    return total


# Tukey's biweight: rho(d) = d^2/2 - d^4/(2 c^2) + d^6/(6 c^4), c^2/6 beyond c


def biweight_rho(d: np.ndarray, c: float) -> np.ndarray:
    u = np.minimum(np.abs(d) / c, 1.0) ** 2
    return np.asarray(c * c / 6.0 * (3.0 * u - 3.0 * u**2 + u**3))


def biweight_weight(d: np.ndarray, c: float) -> np.ndarray:
    """``psi(d) / d``."""
    return np.asarray(np.where(np.abs(d) < c, (1.0 - (d / c) ** 2) ** 2, 0.0))


def biweight_slope(d: np.ndarray, c: float) -> np.ndarray:
    """``psi'(d)``."""
    u = (d / c) ** 2
    return np.asarray(np.where(np.abs(d) < c, (1.0 - u) * (1.0 - 5.0 * u), 0.0))


@lru_cache(maxsize=64)
def biweight_s_constants(p: int, breakdown: float) -> Tuple[float, float]:
    """``(c, b)`` with ``b = E rho(D; c) = breakdown * rho(inf; c)``."""
    from scipy.optimize import brentq

    def gap(c: float) -> float:
        return (
            normal_mean(lambda d: biweight_rho(d, c), p, (c,)) - breakdown * c * c / 6
        )

    c = float(brentq(gap, 0.05, 200.0 * np.sqrt(p), xtol=1e-12))
    return c, breakdown * c * c / 6.0


def biweight_efficiency(p: int, c: float, shape: bool) -> float:
    """Asymptotic efficiency at the normal of the location or the shape of an
    M-estimator with Tukey's biweight (Lopuhaa 1989)."""

    def psi(d: np.ndarray) -> np.ndarray:
        return np.asarray(d * biweight_weight(d, c))

    if shape:
        num = normal_mean(lambda d: psi(d) ** 2 * d**2, p, (c,))
        den = normal_mean(
            lambda d: biweight_slope(d, c) * d**2 + (p + 1) * psi(d) * d, p, (c,)
        )
        return den**2 / (p * (p + 2) * num)
    num = normal_mean(lambda d: psi(d) ** 2, p, (c,)) / p
    den = normal_mean(
        lambda d: (1 - 1 / p) * biweight_weight(d, c) + biweight_slope(d, c) / p,
        p,
        (c,),
    )
    return den**2 / num


@lru_cache(maxsize=64)
def biweight_mm_constant(p: int, efficiency: float, shape: bool) -> float:
    from scipy.optimize import brentq

    return float(
        brentq(
            lambda c: biweight_efficiency(p, c, shape) - efficiency,
            0.5 + 0.5 * np.sqrt(p),
            200.0 * np.sqrt(p),
            xtol=1e-11,
        )
    )


# Rocke's translated biweight: quadratic up to M, then a biweight descent


def tbiweight_rho(d: np.ndarray, c: float, M: float) -> np.ndarray:
    d = np.abs(d)
    mid = (
        M**2 / 2
        - M**2 * (M**4 - 5 * M**2 * c**2 + 15 * c**4) / (30 * c**4)
        + d**2 * (0.5 + M**4 / (2 * c**4) - M**2 / c**2)
        + d**3 * (4 * M / (3 * c**2) - 4 * M**3 / (3 * c**4))
        + d**4 * (3 * M**2 / (2 * c**4) - 1 / (2 * c**2))
        - 4 * M * d**5 / (5 * c**4)
        + d**6 / (6 * c**4)
    )
    return np.asarray(
        np.where(
            d < M,
            d**2 / 2,
            np.where(d > M + c, M**2 / 2 + c * (5 * c + 16 * M) / 30, mid),
        )
    )


def tbiweight_weight(d: np.ndarray, c: float, M: float) -> np.ndarray:
    if c <= 0:
        return np.asarray((np.abs(d) <= M).astype(float))
    u = np.clip((np.abs(d) - M) / c, 0.0, 1.0)
    return np.asarray((1.0 - u**2) ** 2)


@lru_cache(maxsize=64)
def tbiweight_constants(p: int, breakdown: float, reject: float) -> Tuple[float, float]:
    """``(c, M)`` with breakdown point ``breakdown`` and a share ``reject`` of
    normal observations beyond ``M + c`` (Rocke 1996).

    The two demands are compatible for a range of breakdown points only: with
    ``reject = 0.05``, 0.32 to 0.54 for two variables and 0.51 to 0.81 for
    eight. Outside it the nearest end is used, a pure biweight (``M = 0``) or
    hard rejection (``c = 0``), as in R ``rrcov::CovMest``.
    """
    from scipy.optimize import brentq
    from scipy.stats import chi

    end = float(chi.isf(reject, p))

    def gap(M: float) -> float:
        c = end - M
        top = M**2 / 2 + c * (5 * c + 16 * M) / 30
        return (
            normal_mean(lambda d: tbiweight_rho(d, c, M), p, (M, end)) - breakdown * top
        )

    # the breakdown point falls as M grows from 0 to the rejection point
    # (c = 0 itself is out of reach of tbiweight_rho, which divides by c^4)
    lo, hi = 0.0, 0.98 * end
    if gap(lo) <= 0:
        return end, 0.0
    while gap(hi) >= 0:
        hi = (hi + end) / 2
        if hi > 0.9995 * end:
            return 0.0, end
    M = float(brentq(gap, lo, hi, xtol=1e-12))
    return end - M, M
