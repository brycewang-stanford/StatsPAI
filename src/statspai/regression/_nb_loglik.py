"""Negative binomial log-probability without cancellation near the boundary.

With size ``r`` (``1 / alpha`` for NB2, ``mu / delta`` for NB1) the log
probability is

    lgamma(y + r) - lgamma(r) - lgamma(y + 1)
        + r log(r / (r + mu)) + y log(mu / (r + mu)).

Taken as written, both ``lgamma(y + r) - lgamma(r)`` (terms of size
``r log r``) and ``r log(r / (r + mu))`` (``r`` times the log of a number
next to 1) lose about ``eps r`` per observation as the dispersion goes to
its boundary 0. The functions here use the equivalent form

    E(y, r) + y log mu - (y + r) log1p(mu / r) - lgamma(y + 1),

with ``E(y, r) = lgamma(y + r) - lgamma(r) - y log r`` computed by
Stirling's formula for ``r >= 15``. Every function accepts complex input,
so the likelihoods that are differentiated by complex step can use them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import special

__all__ = [
    "lgamma_ratio_excess",
    "nb2_size_derivatives",
    "nb_log_pmf",
    "nb_log_pmf_zero",
]

# Below this size the direct lgamma difference loses nothing and the
# Stirling series is not yet accurate.
_STIRLING_FROM = 15.0


def _log1p(z: Any) -> Any:
    """``log1p`` that keeps its accuracy for complex input.

    numpy takes ``log1p`` of a complex number as ``log(1 + z)``, which loses
    the relative accuracy of a small ``z``. With ``z = a + ib``, the real part
    is ``log1p(2a + a^2 + b^2) / 2`` and the imaginary part ``atan2(b, 1 + a)``.
    """
    if not np.iscomplexobj(z):
        return np.log1p(z)
    a, b = np.real(z), np.imag(z)
    return 0.5 * np.log1p(2.0 * a + a * a + b * b) + 1j * np.arctan2(b, 1.0 + a)


def _stirling_remainder(x: Any) -> Any:
    """``lgamma(x) - ((x - 1/2) log x - x + log(2 pi) / 2)`` for ``x >= 15``.

    The asymptotic series to the ``x^-9`` term; the first omitted term,
    ``691 / (360360 x^11)``, is below 3e-16 at ``x = 15``.
    """
    z = 1.0 / (x * x)
    return (
        1.0 / 12.0
        - z
        * (1.0 / 360.0 - z * (1.0 / 1260.0 - z * (1.0 / 1680.0 - z * (1.0 / 1188.0))))
    ) / x


def lgamma_ratio_excess(y: Any, r: Any) -> np.ndarray:
    """``lgamma(y + r) - lgamma(r) - y log r`` without cancellation.

    For ``r >= 15`` (real part) it is ``(y + r - 1/2) log1p(y / r) - y``
    plus the difference of the Stirling remainders, whose rounding is of
    size ``eps y``; below, the direct difference. Matches the exact sum
    ``sum_{j<y} log1p(j / r)`` (integer ``y``) to 1e-13 at any ``r``.
    Complex-step safe.
    """
    y_arr, r_arr = np.broadcast_arrays(np.asarray(y), np.asarray(r))
    dtype = np.result_type(y_arr.dtype, r_arr.dtype, np.float64)
    out = np.empty(y_arr.shape, dtype=dtype)
    big = np.real(r_arr) >= _STIRLING_FROM
    small = ~big
    if np.any(small):
        ys, rs = y_arr[small], r_arr[small]
        lg = special.loggamma if np.iscomplexobj(out) else special.gammaln
        out[small] = lg(ys + rs) - lg(rs) - ys * np.log(rs)
    if np.any(big):
        yb, rb = y_arr[big], r_arr[big]
        out[big] = (
            (yb + rb - 0.5) * _log1p(yb / rb)
            - yb
            + _stirling_remainder(yb + rb)
            - _stirling_remainder(rb)
        )
    return out


def nb_log_pmf(y: Any, mu: Any, r: Any) -> np.ndarray:
    """Log probability of ``y`` under a negative binomial with mean ``mu``
    and size ``r``, accurate as ``r`` grows (the Poisson limit).

    ``mu`` must be positive; complex-step safe.
    """
    y = np.asarray(y)
    return np.asarray(
        lgamma_ratio_excess(y, r)
        + y * np.log(mu)
        - (y + r) * _log1p(mu / r)
        - special.gammaln(np.real(y) + 1.0)
    )


def nb_log_pmf_zero(mu: Any, r: Any) -> np.ndarray:
    """``log P(Y = 0) = r log(r / (r + mu)) = -r log1p(mu / r)``."""
    return np.asarray(-r * _log1p(mu / r))


def _log1p_minus_x(u: np.ndarray) -> np.ndarray:
    """``log1p(u) - u`` without cancellation for small ``|u|`` (real)."""
    out = np.asarray(np.log1p(u) - u, dtype=float)
    small = np.abs(u) < 0.125
    if np.any(small):
        us = u[small]
        # -u^2/2 + u^3/3 - ... to u^20; the first omitted term is 1e-18
        # of the sum at |u| = 1/8
        acc = np.zeros_like(us)
        for k in range(20, 1, -1):
            acc = us * acc + (-1.0) ** (k + 1) / k
        out[small] = acc * us * us
    return out


def _digamma_tail(x: np.ndarray) -> np.ndarray:
    """``log x - 1/(2x) - digamma(x)`` for ``x >= 15`` (to ``x^-12``)."""
    z = 1.0 / (x * x)
    tail = z * (
        1.0 / 12.0
        - z
        * (
            1.0 / 120.0
            - z
            * (
                1.0 / 252.0
                - z * (1.0 / 240.0 - z * (1.0 / 132.0 - z * (691.0 / 32760.0)))
            )
        )
    )
    return np.asarray(tail)


def _trigamma_tail(x: np.ndarray) -> np.ndarray:
    """``trigamma(x) - 1/x - 1/(2 x^2)`` for ``x >= 15`` (to ``x^-13``)."""
    z = 1.0 / (x * x)
    tail = (
        z
        / x
        * (
            1.0 / 6.0
            - z
            * (
                1.0 / 30.0
                - z
                * (
                    1.0 / 42.0
                    - z * (1.0 / 30.0 - z * (5.0 / 66.0 - z * (691.0 / 2730.0)))
                )
            )
        )
    )
    return np.asarray(tail)


def nb2_size_derivatives(
    y: np.ndarray, mu: np.ndarray, m: np.ndarray
) -> "tuple[np.ndarray, np.ndarray]":
    """First and second derivative of the NB log probability in the size.

    ``dl/dm = digamma(y + m) - digamma(m) + log(m / (m + mu)) + (mu - y) /
    (m + mu)`` and ``d2l/dm2 = trigamma(y + m) - trigamma(m) + 1/m - 1/(m +
    mu) - (mu - y) / (m + mu)^2`` are ``O(m^-2)`` and ``O(m^-3)`` sums of
    ``O(1/m)`` terms. For ``m >= 15`` they are rearranged without
    cancellation: with ``u = (y - mu) / (m + mu)``,

        dl/dm   = [log1p(u) - u] + y / (2 m (y + m)) - [t(y + m) - t(m)]
        d2l/dm2 = (mu - y)^2 / ((m + mu)^2 (y + m))
                  - y (2m + y) / (2 m^2 (y + m)^2) + [v(y + m) - v(m)],

    ``t`` and ``v`` the asymptotic tails of digamma and trigamma. Real input.
    """
    y_a, mu_a, m_a = np.broadcast_arrays(
        np.asarray(y, dtype=float),
        np.asarray(mu, dtype=float),
        np.asarray(m, dtype=float),
    )
    d1 = np.empty(y_a.shape)
    d2 = np.empty(y_a.shape)
    big = m_a >= _STIRLING_FROM
    small = ~big
    if np.any(small):
        ys, mus, ms = y_a[small], mu_a[small], m_a[small]
        d1[small] = (
            special.digamma(ys + ms)
            - special.digamma(ms)
            + np.log(ms / (ms + mus))
            + (mus - ys) / (ms + mus)
        )
        d2[small] = (
            special.polygamma(1, ys + ms)
            - special.polygamma(1, ms)
            + 1.0 / ms
            - 1.0 / (ms + mus)
            - (mus - ys) / (ms + mus) ** 2
        )
    if np.any(big):
        yb, mub, mb = y_a[big], mu_a[big], m_a[big]
        u = (yb - mub) / (mb + mub)
        d1[big] = (
            _log1p_minus_x(u)
            + yb / (2.0 * mb * (yb + mb))
            - (_digamma_tail(yb + mb) - _digamma_tail(mb))
        )
        d2[big] = (
            (mub - yb) ** 2 / ((mb + mub) ** 2 * (yb + mb))
            - yb * (2.0 * mb + yb) / (2.0 * mb * mb * (yb + mb) ** 2)
            + (_trigamma_tail(yb + mb) - _trigamma_tail(mb))
        )
    return d1, d2
