"""Direct plug-in bandwidths for density estimation and local linear fits.

The unknown functionals in the asymptotically optimal bandwidth are
themselves estimated by kernels, with pilot bandwidths that start from a
simple reference.

* Density: ``h = [R(K) / (mu2(K)^2 psi4 n)]^(1/5)`` with ``psi4 = int f''^2``
  estimated in two stages ([@sheather1991reliable], [@wand1994kernel]
  section 3.6).
* Local linear regression: ``h = [R(K) s2 (b - a) / (mu2(K)^2 theta22
  n)]^(1/5)`` with ``theta22 = int m''^2 f`` from a local cubic fit and
  ``s2`` from a local linear one ([@ruppert1995effective]).

Both are computed on the data themselves. R ``KernSmooth`` (2.23) bins the
data on a grid of 401 points, cuts the pilot Gaussian kernels of ``dpill``
off at four bandwidths, and by default (``truncate = TRUE``) leaves the
largest observation out of ``dpik``; with ``truncate = FALSE``, a fine grid
and the same cut-off its results are these.
"""

from __future__ import annotations

from math import factorial, pi, sqrt

import numpy as np
from numpy.polynomial import hermite_e

from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from ._np_kernels import continuous_kernel

__all__ = ["dpi_density_bandwidth", "dpi_regression_bandwidth", "density_functional"]

_PAIRS = 2_000_000


def density_functional(x: np.ndarray, r: int, g: float) -> float:
    """``psi_r = int f^(r) f`` by a Gaussian kernel with bandwidth ``g``:
    ``n^-2 sum_ij phi^(r)((x_i - x_j) / g) / g^(r+1)``, the terms ``i = j``
    included (their bias is what the pilot bandwidth balances)."""
    n = x.size
    coef = np.zeros(r + 1)
    coef[r] = 1.0
    total = 0.0
    step = max(1, _PAIRS // n)
    for i in range(0, n, step):
        u = (x[i : i + step, None] - x[None, :]) / g
        # phi^(r) = (-1)^r He_r phi, and r is even
        total += float(np.sum(hermite_e.hermeval(u, coef) * np.exp(-0.5 * u * u)))
    return float(total / (sqrt(2.0 * pi) * n**2 * g ** (r + 1)))


def _kernel_constant(kernel: str, fn: str) -> float:
    """``[R(K) / mu2(K)^2]^(1/5)``."""
    k = continuous_kernel(kernel, 2, fn)
    return float((k.roughness / k.moment**2) ** 0.2)


def dpi_density_bandwidth(
    x: np.ndarray, kernel: str = "gaussian", stages: int = 2
) -> float:
    """Plug-in bandwidth of a kernel density (R ``KernSmooth::dpik``)."""
    fn = "sp.kdensity"
    n = x.size
    q75, q25 = np.percentile(x, [75, 25]) if n else (0.0, 0.0)
    scale = min(float(np.std(x, ddof=1)), float(q75 - q25) / 1.349) if n > 1 else 0.0
    if not scale > 0:
        raise DataInsufficient(
            f"{fn}: bw_method='dpi' needs a positive standard deviation and "
            "interquartile range.",
            recovery_hint="More than half of the values are tied; pass a "
            "numeric bandwidth or use sp.histogram.",
        )
    z = x / scale
    # normal reference for the functional of order 2 * stages + 4 ...
    r = 2 * stages + 4
    psi = (-1) ** (r // 2) * factorial(r)
    psi = psi / (2.0 ** (r + 1) * factorial(r // 2) * sqrt(pi))
    # ... then one kernel estimate per stage, down to psi_4
    for s in range(r - 2, 2, -2):
        top = (-1) ** (s // 2) * factorial(s) / (2.0 ** (s // 2) * factorial(s // 2))
        g = (-2.0 * top / (sqrt(2.0 * pi) * psi * n)) ** (1.0 / (s + 3))
        psi = density_functional(z, s, g)
        if not psi * (-1) ** (s // 2) > 0:
            raise NumericalInstability(
                f"{fn}: bw_method='dpi' found a density functional with the "
                "wrong sign.",
                recovery_hint="Use bw_method='sheather-jones' or 'silverman'.",
            )
    return float(scale * _kernel_constant(kernel, fn) * (psi * n) ** -0.2)


def _blocked_quartics(
    x: np.ndarray, y: np.ndarray, blocks: int
) -> tuple[float, float, float]:
    """``(RSS, s2, theta24)`` of quartic fits within equal-count blocks of
    the sorted data; ``theta24 = mean(m'' m'''')``."""
    n = x.size
    size = n // blocks
    rss = cross = 0.0
    for j in range(blocks):
        lo = j * size
        hi = n if j == blocks - 1 else lo + size
        xb, yb = x[lo:hi], y[lo:hi]
        if np.unique(xb).size < 6:
            return np.inf, np.nan, np.nan
        fit = np.polynomial.Polynomial.fit(xb, yb, 4)
        e = yb - fit(xb)
        rss += float(e @ e)
        cross += float(np.sum(fit.deriv(2)(xb) * fit.deriv(4)(xb)))
    return rss, rss / (n - 5 * blocks), cross / n


def _local_fit(
    x0: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    h: float,
    degree: int,
    want: int,
    reach: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian local polynomial estimate of ``m^(want)`` at ``x0``, with
    (for ``x0`` = ``x``) the diagonals of ``S`` and of ``S S'``."""
    m = x0.size
    est, diag, sq = np.empty(m), np.full(m, np.nan), np.empty(m)
    step = max(1, _PAIRS // x.size)
    scale = factorial(want) / h**want
    for i in range(0, m, step):
        u = (x[None, :] - x0[i : i + step, None]) / h
        w = np.exp(-0.5 * u * u) * (np.abs(u) <= reach)
        Z = np.stack([u**j for j in range(degree + 1)], axis=2)
        A = np.einsum("mn,mnp,mnq->mpq", w, Z, Z, optimize=True)
        # a row of the inverse, by symmetric solves
        e = np.zeros((A.shape[0], degree + 1, 1))
        e[:, want, 0] = 1.0
        row = np.linalg.solve(A, e)[:, :, 0]
        L = w * np.einsum("mp,mnp->mn", row, Z) * scale
        est[i : i + step] = L @ y
        diag[i : i + step] = row[:, 0] * scale
        sq[i : i + step] = np.einsum("mn,mn->m", L, L)
    return est, diag, sq


def dpi_regression_bandwidth(
    x: np.ndarray,
    y: np.ndarray,
    kernel: str = "gaussian",
    degree: int = 1,
    reach: float = np.inf,
) -> float:
    """Ruppert-Sheather-Wand bandwidth of a local linear fit (R
    ``KernSmooth::dpill``, with its settings: 1% of the data trimmed at
    each end, at most five blocks of at least 20 observations, 5% of the
    range left out at each end in ``theta22``). ``reach``: pilot kernels are
    cut off at this many bandwidths; KernSmooth uses 4."""
    fn = "sp.lpoly"
    if degree != 1:
        raise MethodIncompatibility(
            f"{fn}: bandwidth='dpi' is the plug-in rule of the local linear fit; "
            f"degree={degree} has another optimal rate.",
            recovery_hint="Use degree=1, or bandwidth='rot' or 'cv'.",
        )
    constant = _kernel_constant(kernel, fn)
    order = np.argsort(x, kind="stable")
    cut = int(np.floor(0.01 * x.size))
    keep = order[cut : x.size - cut]
    x, y = x[keep], y[keep]
    n = x.size
    if n < 20 or np.unique(x).size < 10:
        raise DataInsufficient(
            f"{fn}: bandwidth='dpi' fits blocked quartics and needs at least 20 "
            "observations with ten distinct x.",
            recovery_hint="Pass a numeric bandwidth.",
            diagnostics={"n": int(n)},
        )
    width = float(x[-1] - x[0])
    most = max(min(n // 20, 5), 1)
    fits = [_blocked_quartics(x, y, j) for j in range(1, most + 1)]
    while len(fits) > 1 and not np.isfinite(fits[-1][0]):
        fits.pop()  # ties leave a block without a quartic
    s2_max = fits[-1][1]
    size = float(np.mean((y - y.mean()) ** 2))
    if not s2_max > 1e-20 * max(size, 1e-300):
        raise NumericalInstability(
            f"{fn}: bandwidth='dpi': blocked quartics fit y without error.",
            recovery_hint="y is a smooth function of x; pass a small numeric "
            "bandwidth.",
        )
    cp = [f[0] / s2_max - (n - 10 * (j + 1)) for j, f in enumerate(fits)]
    _, s2, theta24 = fits[int(np.argmin(cp))]
    # pilot for theta22: AMSE-optimal for the local cubic estimate of m''
    g = s2 * width / (abs(theta24) * n)
    g = ((3.0 / 8.0 if theta24 < 0 else 15.0 / 16.0) * g / sqrt(pi)) ** (1.0 / 7.0)
    inner = (x >= x[0] + 0.05 * width) & (x <= x[-1] - 0.05 * width)
    m2, _, _ = _local_fit(x[inner], x, y, g, 3, 2, reach)
    theta22 = float(np.sum(m2**2)) / n
    if not (np.isfinite(theta22) and theta22 > 0):
        raise NumericalInstability(
            f"{fn}: bandwidth='dpi': the curvature of the regression is not "
            "identified at the pilot bandwidth.",
            recovery_hint="Use bandwidth='cv' or a number.",
        )
    # pilot for the error variance
    c3 = 0.5 + 2.0 * sqrt(2.0) - 4.0 / 3.0 * sqrt(3.0)
    c3 = (4.0 * c3 / sqrt(2.0 * pi)) ** (1.0 / 9.0)
    lam = c3 * (s2**2 * width / (theta22 * n) ** 2) ** (1.0 / 9.0)
    fit, diag, sq = _local_fit(x, x, y, lam, 1, 0, reach)
    s2 = float(np.sum((y - fit) ** 2)) / (n - 2.0 * float(diag.sum()) + float(sq.sum()))
    return float(constant * (s2 * width / (theta22 * n)) ** 0.2)
