"""Bivariate standard-normal CDF shared by the bivariate-probit family.

``binormal_cdf(h, k, rho) = Pr(X <= h, Y <= k)`` for standard normals with
correlation ``rho``, vectorised over observations and complex-step safe (no
dtype casts, no clipping), so the ML estimators that use it get exact
per-observation scores from :func:`._optim_helpers.complex_step_scores`.

It evaluates Sheppard's identity

    Phi2(h, k; rho) = Phi(h) Phi(k)
        + 1 / (2 pi) * int_0^{arcsin rho}
          exp(-(h^2 - 2 h k sin t + k^2) / (2 cos^2 t)) dt

by Gauss-Legendre quadrature. Integrating over ``t = arcsin r`` instead of
``r`` removes the ``1 / sqrt(1 - r^2)`` singularity of the density at
``|r| -> 1``: with 32 nodes the error is below 1e-14 up to ``|rho| = 0.99``.
Beyond, the integrand is a step near the end of the interval that a fixed rule
misses (1e-9 at 0.999, 5e-5 at 0.999999). There the integral runs from the
known value at ``|rho| = 1`` instead. For ``rho > 0``, with ``s = cos t``,
``d = h - k`` and ``S = sqrt(1 - rho^2)``,

    Phi2 = Phi(min(h, k)) - 1 / (2 pi) * int_0^S exp(-d^2 / (2 s^2)) g(s) ds,
    g(s) = exp(-h k / (1 + sqrt(1 - s^2))) / sqrt(1 - s^2).

The first two terms of the even series of ``g`` integrate in closed form, and
only the remainder, of order ``s^4``, goes to the quadrature. ``rho < 0``
follows from ``Phi2(h, k; rho) = Phi(h) - Phi2(h, -k; -rho)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import special

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)
_S = 0.5 * (_NODES + 1.0)  # [-1, 1] -> [0, 1]
_W = 0.5 * _WEIGHTS


#: ``|rho|`` from which the integral starts at the end of the interval
_NEAR_ONE = 0.99


def _near_one(h: np.ndarray, k: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """:func:`binormal_cdf` for ``|rho| > _NEAR_ONE`` (see the module docstring)."""
    positive = np.real(rho) > 0
    k = np.where(positive, k, -k)
    d = h - k
    d = np.where(np.real(d) < 0, -d, d)
    S = np.sqrt((1.0 - rho) * (1.0 + rho))
    at_one = np.real(S) == 0
    S = np.where(at_one, 1.0, S)
    hk = h * k
    x = d / S
    # one exponent, so that a very negative h k cannot overflow by itself
    top = np.exp(-0.5 * (x * x + hk))
    # int exp(-d^2 / 2 s^2) ds and int s^2 exp(-d^2 / 2 s^2) ds over (0, S),
    # both without the factor exp(-x^2 / 2)
    i0 = S - d * np.sqrt(np.pi / 2.0) * special.erfcx(x / np.sqrt(2.0))
    i2 = (S**3 - d * d * i0) / 3.0
    c2 = 0.5 - hk / 8.0
    integral = top * (i0 + c2 * i2)
    for s_j, w_j in zip(_S, _W):
        s = S * s_j
        c = np.sqrt(1.0 - s * s)
        # hk / (1 + c) - hk / 2, without cancellation
        shift = hk * s * s / (2.0 * (1.0 + c) ** 2)
        rest = np.exp(-shift) / c - 1.0 - c2 * s * s
        with np.errstate(over="ignore"):
            integral = integral + w_j * S * rest * np.exp(-0.5 * ((d / s) ** 2 + hk))
    integral = np.where(at_one, 0.0, integral) / (2.0 * np.pi)
    lower = np.where(np.real(h) < np.real(k), h, k)
    end = np.where(positive, special.ndtr(lower), special.ndtr(h) - special.ndtr(lower))
    return np.asarray(np.where(positive, end - integral, end + integral))


def binormal_cdf(h: Any, k: Any, rho: Any) -> np.ndarray:
    """``Pr(X <= h, Y <= k)`` for a standard bivariate normal, corr ``rho``."""
    h = np.asarray(h)
    k = np.asarray(k)
    rho = np.asarray(rho)
    if rho.ndim == 0:
        rho = rho * np.ones(h.shape)
    near = np.abs(np.real(rho)) > _NEAR_ONE
    if near.any():
        h, k, rho, near = np.broadcast_arrays(h, k, rho, near)
        kind = np.result_type(h, k, rho, float)
        out = np.empty(h.shape, dtype=kind)
        out[near] = _near_one(h[near], k[near], rho[near])
        if not near.all():
            out[~near] = binormal_cdf(h[~near], k[~near], rho[~near])
        return out
    a = np.arcsin(rho)
    hh_kk = h * h + k * k
    hk2 = 2.0 * h * k
    integral = np.zeros(h.shape, dtype=np.result_type(h, k, rho, float))
    for s_j, w_j in zip(_S, _W):
        t = a * s_j
        integral = integral + w_j * np.exp(
            -(hh_kk - hk2 * np.sin(t)) / (2.0 * np.cos(t) ** 2)
        )
    return np.asarray(special.ndtr(h) * special.ndtr(k) + a * integral / (2.0 * np.pi))


__all__ = ["binormal_cdf"]
