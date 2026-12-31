"""Null distribution of Moran's I of regression residuals.

For residuals ``e = M eps`` with ``eps ~ N(0, s2 I)`` and ``M = I - X(X'X)^-1
X'``, Moran's I is a ratio of quadratic forms, ``I = eps'M B M eps /
eps'M eps`` with ``B`` the symmetrised (and scaled) weights matrix. With
``g_1 .. g_m`` (``m = n - k``) the eigenvalues of ``M B M`` on the residual
space, ``P(I > I0) = P(sum_j (g_j - I0) chi2_1 > 0)``, so no moment
approximation is needed:

* :func:`exact_upper` inverts the characteristic function
  ([@imhof1961computing]);
* :func:`saddlepoint_upper` is the Barndorff-Nielsen form of the
  Lugannani-Rice approximation used by [@tiefelsdorf2002saddlepoint].

Eigenvalues are passed with multiplicities: the local statistics have two
nonzero eigenvalues and ``m - 2`` zeros.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import integrate, optimize

from ..._deferred import stats as sp_stats


def saddlepoint_upper(
    gamma: np.ndarray, I0: float, mult: Optional[np.ndarray] = None
) -> Tuple[float, float, float, float]:
    """``(z, omega, r, u)`` with ``P(I > I0)`` approximated by ``1 - Phi(z)``.

    ``omega`` solves ``sum tau / (1 - 2 omega tau) = 0`` for ``tau = gamma -
    I0``; ``r = sign(omega) sqrt(sum log(1 - 2 omega tau))``, ``u = omega
    sqrt(2 sum tau^2 / (1 - 2 omega tau)^2)`` and ``z = r - log(r / u) / r``.
    """
    tau = np.asarray(gamma, dtype=float) - float(I0)
    h = np.ones_like(tau) if mult is None else np.asarray(mult, dtype=float)
    keep = h > 0
    tau, h = tau[keep], h[keep]
    lo_t, hi_t = float(tau.min()), float(tau.max())
    if hi_t <= 0.0:  # I0 at or above the largest attainable value
        return np.inf, np.nan, np.nan, np.nan
    if lo_t >= 0.0:
        return -np.inf, np.nan, np.nan, np.nan
    scale = max(abs(lo_t), hi_t)
    t = tau / scale
    lo, hi = 1.0 / (2.0 * t.min()), 1.0 / (2.0 * t.max())

    def slope(w: float) -> float:
        return float(np.sum(h * t / (1.0 - 2.0 * w * t)))

    # slope increases from -inf to +inf on (lo, hi)
    gap = 1e-12 * (hi - lo)
    a, b = lo + gap, hi - gap
    if slope(a) >= 0.0 or slope(b) <= 0.0:
        return (
            (-np.inf if slope(a) >= 0.0 else np.inf),
            np.nan,
            np.nan,
            np.nan,
        )
    w = float(optimize.brentq(slope, a, b, xtol=1e-15, rtol=1e-14, maxiter=500))
    d = 1.0 - 2.0 * w * t
    r = float(np.sign(w) * np.sqrt(max(float(np.sum(h * np.log(d))), 0.0)))
    k2 = 2.0 * float(np.sum(h * t**2 / d**2))
    u = float(w * np.sqrt(k2))
    if abs(r) < 1e-4:
        # log(r / u) / r -> -K''' / (6 K''^1.5) as omega -> 0
        k3 = 8.0 * float(np.sum(h * t**3 / d**3))
        z = r + k3 / (6.0 * k2**1.5)
    else:
        z = r - float(np.log(r / u)) / r
    return float(z), w / scale, r, u


def exact_upper(
    gamma: np.ndarray, I0: float, mult: Optional[np.ndarray] = None
) -> float:
    """``P(I > I0)`` by Imhof's inversion integral.

    The integrand ``sin(theta(u)) / (u rho(u))`` is mapped to the unit
    interval by ``u = s / (1 - s)`` after scaling the eigenvalues to unit
    root mean square, where it is smooth and bounded.
    """
    lam = np.asarray(gamma, dtype=float) - float(I0)
    h = np.ones_like(lam) if mult is None else np.asarray(mult, dtype=float)
    keep = (h > 0) & (lam != 0.0)
    lam, h = lam[keep], h[keep]
    if lam.size == 0:
        return 0.5
    if np.all(lam < 0):
        return 0.0
    if np.all(lam > 0):
        return 1.0
    lam = lam / np.sqrt(float(np.sum(h * lam**2)))

    def integrand(s: float) -> float:
        if s <= 0.0:
            return 0.5 * float(np.sum(h * lam))
        v = s / (1.0 - s)
        lu = lam * v
        theta = 0.5 * float(np.sum(h * np.arctan(lu)))
        log_rho = 0.25 * float(np.sum(h * np.log1p(lu * lu)))
        if log_rho > 700.0:
            return 0.0
        return float(np.sin(theta) * np.exp(-log_rho) / (s * (1.0 - s)))

    total = 0.0
    edges = (0.0, 0.5, 0.75, 0.9, 0.97, 1.0 - 1e-12)
    for a, b in zip(edges[:-1], edges[1:]):
        part, _ = integrate.quad(integrand, a, b, limit=400, epsabs=1e-13, epsrel=1e-11)
        total += part
    return float(min(max(0.5 + total / np.pi, 0.0), 1.0))


def two_sided(upper: float, alternative: str) -> float:
    """p-value from ``P(I > I0)``; two-sided is twice the smaller tail."""
    if alternative == "greater":
        return float(upper)
    if alternative == "less":
        return float(1.0 - upper)
    return float(min(1.0, 2.0 * min(upper, 1.0 - upper)))


def deviate(upper: float) -> float:
    """Standard normal deviate with upper tail ``upper``."""
    return float(sp_stats.norm.isf(upper))


def residual_basis(X: np.ndarray) -> Tuple[np.ndarray, int]:
    """Orthonormal basis ``Q`` of the column space of ``X`` and its rank."""
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    rank = int(np.sum(s > s.max() * max(X.shape) * np.finfo(float).eps))
    return U[:, :rank], rank


def residual_eigenvalues(B: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The ``n - k`` eigenvalues of ``M B M`` on the residual space.

    ``B`` is symmetric and ``M = I - QQ'``. ``M B M`` has ``k`` further
    eigenvalues equal to zero, with eigenvectors in the span of ``Q``; they
    are removed by shifting those directions out of the spectrum.
    """
    BQ = B @ Q
    MBM = B - BQ @ Q.T - Q @ BQ.T + Q @ (Q.T @ BQ) @ Q.T
    shift = 10.0 * (1.0 + float(np.abs(B).sum(axis=1).max()))
    ev = np.linalg.eigvalsh(0.5 * (MBM + MBM.T) + shift * (Q @ Q.T))
    k = Q.shape[1]
    return np.asarray(ev[: ev.size - k], dtype=float)
