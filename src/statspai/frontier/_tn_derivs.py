"""Analytic derivatives of the normal / truncated-normal frontier likelihood.

The density of :func:`._core.loglik_truncated_normal` depends on the
parameters through four numbers per observation: the residual ``e``,
``U = ln sigma_u``, ``V = ln sigma_v`` and the mean ``m`` of the truncated
normal, each linear in its own block of coefficients. With
``p = sigma_u^2 / sigma^2`` and ``q = 1 - p``::

    ll = const - ln sigma - c^2 / 2 + ln Phi(a) - ln Phi(b)
    c  = (e - sign m) / sigma,    b = m / sigma_u
    a  = m sigma_v / (sigma_u sigma) + sign e sigma_u / (sigma_v sigma)

Differences of the summed likelihood, which the other distributions use, are
not enough here: ``m`` is often nearly free (a standard error of several
units), and rounding then moved the standard errors of ``m``, of
``ln sigma_u`` and of the constant by 1e-6 to 4e-6 of their size, by another
amount on each platform.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from scipy import special

_SQRT2 = np.sqrt(2.0)
_SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)

# (row, column) of the second derivatives in the order e, U, V, m
_PAIRS = [(i, j) for i in range(4) for j in range(i, 4)]


def _hazard(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """First two derivatives of ``ln Phi``: ``h = phi / Phi``, ``-h (x + h)``."""
    up, down = np.maximum(x, 0.0), np.minimum(x, 0.0)
    h = np.where(
        x > 0.0,
        np.exp(-0.5 * up * up) / (np.sqrt(2.0 * np.pi) * special.ndtr(up)),
        _SQRT_2_OVER_PI / special.erfcx(-down / _SQRT2),
    )
    return h, -h * (x + h)


def index_derivatives(
    e: np.ndarray, su: np.ndarray, sv: np.ndarray, m: np.ndarray, sign: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Gradient ``(4, n)`` and Hessian ``(4, 4, n)`` in ``(e, U, V, m)``."""
    s2 = su**2 + sv**2
    s = np.sqrt(s2)
    p, q = su**2 / s2, sv**2 / s2
    pq = p * q
    r = sv / su
    c = (e - sign * m) / s
    a_m, a_e = r / s, sign / (r * s)
    A, B = m * a_m, e * a_e
    a, b = A + B, m / su
    zero = np.zeros_like(s)

    # first and second derivatives of ln sigma, c, a and b
    d_c = np.array([1.0 / s, -p * c, -q * c, -sign / s])
    d_a = np.array([a_e, q * B - (1.0 + p) * A, p * A - (1.0 + q) * B, a_m])
    d_b = np.array([zero, -b, zero, 1.0 / su])
    dd_c = {
        (0, 1): -p / s,
        (0, 2): -q / s,
        (1, 1): (p * p - 2.0 * pq) * c,
        (1, 2): 3.0 * pq * c,
        (1, 3): sign * p / s,
        (2, 2): (q * q - 2.0 * pq) * c,
        (2, 3): sign * q / s,
    }
    dd_a = {
        (0, 1): q * a_e,
        (0, 2): -(1.0 + q) * a_e,
        (1, 1): ((1.0 + p) ** 2 - 2.0 * pq) * A + (q * q - 2.0 * pq) * B,
        (1, 2): (2.0 * pq - p * (1.0 + p)) * A + (2.0 * pq - q * (1.0 + q)) * B,
        (1, 3): -(1.0 + p) * a_m,
        (2, 2): (p * p - 2.0 * pq) * A + ((1.0 + q) ** 2 - 2.0 * pq) * B,
        (2, 3): p * a_m,
    }
    dd_b = {(1, 1): b, (1, 3): -1.0 / su}
    dd_s = {(1, 1): 2.0 * pq, (1, 2): -2.0 * pq, (2, 2): 2.0 * pq}

    h_a, k_a = _hazard(a)
    h_b, k_b = _hazard(b)
    grad = -c * d_c + h_a * d_a - h_b * d_b
    grad[1] -= p
    grad[2] -= q
    hess = np.empty((4, 4, s.size))
    for i, j in _PAIRS:
        ij = (i, j)
        v = -d_c[i] * d_c[j] + k_a * d_a[i] * d_a[j] - k_b * d_b[i] * d_b[j]
        v = v - c * dd_c.get(ij, 0.0) + h_a * dd_a.get(ij, 0.0)
        v = v - h_b * dd_b.get(ij, 0.0) - dd_s.get(ij, 0.0)
        hess[i, j] = hess[j, i] = v
    return grad, hess


def negloglik_derivatives(
    e: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    m: np.ndarray,
    sign: int,
    X: np.ndarray,
    W: Optional[np.ndarray],
    R: Optional[np.ndarray],
    Z: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of the negative log-likelihood.

    ``W``, ``R`` and ``Z`` are the designs of ``ln sigma_u``, ``ln sigma_v``
    and ``m``; ``None`` is a constant.
    """
    grad, hess = index_derivatives(e, su, sv, m, sign)
    one = np.ones((e.size, 1))
    blocks = [-X] + [one if D is None else D for D in (W, R, Z)]
    g = np.concatenate([D.T @ grad[i] for i, D in enumerate(blocks)])
    H = np.block(
        [
            [Di.T @ (hess[i, j][:, None] * Dj) for j, Dj in enumerate(blocks)]
            for i, Di in enumerate(blocks)
        ]
    )
    return -g, -0.5 * (H + H.T)


def newton_finish(
    f: Callable[[np.ndarray], float],
    derivatives: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    x: np.ndarray,
    bounds: list,
    max_steps: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Last Newton steps with analytic derivatives, from a finished search.

    Returns the point and the Hessian there, or ``x`` and ``None`` where the
    derivatives do not describe a maximum in the interior (a standard
    deviation at zero): the caller then keeps the difference Hessian.
    """
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    # The gradient decides. The value of f only has to show no real loss: its
    # own rounding error is larger than what these steps gain.
    start, f0 = x, f(x)
    slack = 1e-10 * max(abs(f0), 1.0)
    for _ in range(max_steps):
        with np.errstate(all="ignore"):
            g, H = derivatives(x)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            return start, None
        try:
            np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            return start, None
        step = np.linalg.solve(H, g)
        size = float(np.sqrt(max(float(g @ step), 0.0)))  # in standard errors
        if size <= 1e-10:
            break
        cand = x - step
        # The search ended within 0.01 standard errors; a longer step means
        # that the quadratic does not hold here.
        inside = bool(np.all(cand > lo) and np.all(cand < hi))
        if size > 0.1 or not inside or not f(cand) <= f0 + slack:
            return start, None
        x = cand
    return x, derivatives(x)[1]
