"""Cross-validated bandwidths for ``sp.kdensity`` and ``sp.lpoly``.

Density: least-squares cross-validation (``'lscv'``) minimises
``int f_h^2 - (2/n) sum_i f_{h,-i}(x_i)`` and likelihood cross-validation
(``'lcv'``) maximises ``sum_i log f_{h,-i}(x_i)`` (R np ``npudensbw``,
``bwmethod = "cv.ls"`` / ``"cv.ml"``).

Regression: least-squares cross-validation (``'cv'``) minimises
``(1/n) sum_i (y_i - g_{h,-i}(x_i))^2`` and the corrected AIC (``'aicc'``)
of Hurvich, Simonoff and Tsai minimises ``log s2 + (1 + tr H / n) / (1 -
(tr H + 2) / n)`` with ``s2 = (1/n) sum_i (y_i - g_h(x_i))^2`` (R np
``npregbw``, ``bwmethod = "cv.ls"`` / ``"cv.aic"``).

Each criterion is evaluated exactly (no binning) on a log-spaced grid of
bandwidths and the best grid point is refined with Brent's method between
its neighbours. Both criteria can have several local minima; the grid
keeps the search global within its range, and a minimum on the edge of
the range warns.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability

KernelFn = Callable[[np.ndarray, str], np.ndarray]

#: Half-width of the support of each compact kernel (``None``: Gaussian).
_SUPPORT: Dict[str, float] = {
    "epanechnikov": 1.0,
    "uniform": 1.0,
    "triangular": 1.0,
    "biweight": 1.0,
    "triweight": 1.0,
    "cosine": 1.0,
    "epan": float(np.sqrt(5.0)),
}

_GRID_POINTS = 150
_N_REFINE = 3
_N_FINE = 40


# ---------------------------------------------------------------------------
# kernel self-convolution  (K * K)(t) = int K(u) K(t - u) du
# ---------------------------------------------------------------------------


def _conv_quadrature(kernel_fn: KernelFn, kernel: str, t: float) -> float:
    """``(K*K)(t)`` by Gauss-Legendre on the pieces between the kinks."""
    c = _SUPPORT[kernel]
    t = abs(t)
    lo, hi = t - c, c
    if hi <= lo:
        return 0.0
    cuts = sorted({lo, hi, *[b for b in (0.0, t) if lo < b < hi]})
    nodes, wts = np.polynomial.legendre.leggauss(24)
    total = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        u = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        total += (
            0.5
            * (b - a)
            * float(np.sum(wts * kernel_fn(u, kernel) * kernel_fn(t - u, kernel)))
        )
    return total


@lru_cache(maxsize=None)
def _conv_pieces(kernel: str) -> Tuple[Tuple[float, float, object], ...]:
    """Chebyshev fits of ``(K*K)(t)`` on ``[0, c]`` and ``[c, 2c]``.

    Every compact kernel here except the cosine is a polynomial in ``|u|``
    of degree at most 6, so its self-convolution is a polynomial of degree
    at most 13 on each piece and the fit of degree 13 on 40 Chebyshev
    nodes reproduces it to rounding; the cosine kernel is fitted to
    degree 30 (error below 1e-15).
    """
    from .kdensity import _kernel_fn as kfn

    c = _SUPPORT[kernel]
    deg = 30 if kernel == "cosine" else 13
    pieces = []
    for a, b in ((0.0, c), (c, 2.0 * c)):
        k = np.arange(80)
        tt = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(np.pi * (k + 0.5) / 80)
        vals = np.array([_conv_quadrature(kfn, kernel, float(t)) for t in tt])
        fit = np.polynomial.Chebyshev.fit(tt, vals, deg, domain=[a, b])
        pieces.append((a, b, fit))
    return tuple(pieces)


def kernel_convolution(kernel: str, t: np.ndarray) -> np.ndarray:
    """``(K*K)(t)`` for the kernels of ``sp.kdensity``."""
    t = np.abs(np.asarray(t, dtype=float))
    if kernel == "gaussian":
        return np.asarray(np.exp(-0.25 * t * t) / (2.0 * np.sqrt(np.pi)))
    if kernel not in _SUPPORT:
        raise MethodIncompatibility(f"no cross-validation for kernel {kernel!r}")
    out = np.zeros_like(t)
    for a, b, fit in _conv_pieces(kernel):
        m = (t >= a) & (t <= b) if a == 0.0 else (t > a) & (t < b)
        if m.any():
            out[m] = fit(t[m])  # type: ignore[operator]
    return out


# ---------------------------------------------------------------------------
# search over a bandwidth grid
# ---------------------------------------------------------------------------


def _minimise(
    f: Callable[[float], float],
    h_lo: float,
    h_hi: float,
    what: str,
    jagged: bool = False,
) -> Tuple[float, float]:
    """Global grid search in ``log h``, then Brent between the neighbours of
    each of the ``_N_REFINE`` lowest local minima on the grid; the best
    refined point wins. With ``jagged`` (compact kernels, whose criteria
    have kinks wherever a pair enters the support, and so many shallow
    local minima) each bracket is first scanned on a finer grid of
    ``_N_FINE`` points and Brent works between the neighbours of the best
    of those."""
    grid = np.exp(np.linspace(np.log(h_lo), np.log(h_hi), _GRID_POINTS))
    vals = np.array([f(float(h)) for h in grid])
    if not np.any(np.isfinite(vals)):
        raise NumericalInstability(
            f"{what}: the criterion is not finite at any bandwidth in "
            f"[{h_lo:.4g}, {h_hi:.4g}].",
            recovery_hint="Pass a numeric bandwidth or use another kernel.",
        )
    i = int(np.nanargmin(np.where(np.isfinite(vals), vals, np.inf)))
    if i in (0, _GRID_POINTS - 1):
        warnings.warn(
            f"{what}: the criterion is smallest at the "
            f"{'lower' if i == 0 else 'upper'} end of the bandwidth search "
            f"range [{h_lo:.4g}, {h_hi:.4g}]; the selected bandwidth "
            f"{grid[i]:.4g} is that end point, not an interior minimum.",
            RuntimeWarning,
            stacklevel=4,
        )
        return float(grid[i]), float(vals[i])
    v = np.where(np.isfinite(vals), vals, np.inf)
    interior = np.arange(1, _GRID_POINTS - 1)
    local = interior[
        (v[interior] <= v[interior - 1]) & (v[interior] <= v[interior + 1])
    ]
    local = local[np.argsort(v[local], kind="stable")][:_N_REFINE]
    best_h, best_v = float(grid[i]), float(vals[i])
    for j in local:
        lo, hi = np.log(grid[j - 1]), np.log(grid[j + 1])
        if jagged:
            fine = np.linspace(lo, hi, _N_FINE)
            fv = np.array([f(float(np.exp(u))) for u in fine])
            fv = np.where(np.isfinite(fv), fv, np.inf)
            k = int(np.argmin(fv))
            if fv[k] < best_v:
                best_h, best_v = float(np.exp(fine[k])), float(fv[k])
            lo, hi = fine[max(k - 1, 0)], fine[min(k + 1, _N_FINE - 1)]
        res = minimize_scalar(
            lambda s: f(float(np.exp(s))),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-9},
        )
        if np.isfinite(res.fun) and res.fun < best_v:
            best_h, best_v = float(np.exp(res.x)), float(res.fun)
    return best_h, best_v


# ---------------------------------------------------------------------------
# density: LSCV and likelihood CV
# ---------------------------------------------------------------------------


def _pair_diffs(x: np.ndarray) -> np.ndarray:
    """``x_i - x_j`` for ``i < j``."""
    i, j = np.triu_indices(x.size, k=1)
    return np.asarray(x[i] - x[j])


def density_cv_objective(
    x: np.ndarray, h: float, kernel: str, method: str, kernel_fn: KernelFn
) -> float:
    """LSCV score or minus the leave-one-out log likelihood at ``h``."""
    n = x.size
    k0 = float(kernel_fn(np.zeros(1), kernel)[0])
    if method == "lscv":
        d = _pair_diffs(x) / h
        kk0 = float(kernel_convolution(kernel, np.zeros(1))[0])
        int_f2 = (n * kk0 + 2.0 * np.sum(kernel_convolution(kernel, d))) / (n * n * h)
        loo = 2.0 * np.sum(kernel_fn(d, kernel)) / (n * (n - 1) * h)
        return float(int_f2 - 2.0 * loo)
    # likelihood CV: f_{-i}(x_i) = sum_{j != i} K((x_i - x_j)/h) / ((n-1) h)
    total = np.zeros(n)
    step = max(1, 2_000_000 // n)
    for start in range(0, n, step):
        u = (x[start : start + step, None] - x[None, :]) / h
        total[start : start + step] = kernel_fn(u, kernel).sum(axis=1) - k0
    dens = total / ((n - 1) * h)
    if np.any(dens <= 0):
        return float("inf")
    return float(-np.sum(np.log(dens)))


def density_cv_bandwidth(
    x: np.ndarray, kernel: str, method: str, kernel_fn: KernelFn, h_ref: float
) -> Tuple[float, float]:
    """``(h, criterion)`` minimising LSCV or minus the LOO log likelihood."""
    n = x.size
    if n < 3:
        raise DataInsufficient(
            f"bw_method={method!r} needs at least 3 observations.",
            recovery_hint="Pass a numeric bandwidth.",
        )
    if n > 20_000:
        raise MethodIncompatibility(
            f"bw_method={method!r} evaluates all n^2 = {n * n:.3g} pairs per "
            "bandwidth; it is limited to n <= 20000.",
            recovery_hint="Use bw_method='sheather-jones' or 'silverman'.",
        )
    if kernel != "gaussian" and kernel not in _SUPPORT:
        raise MethodIncompatibility(f"Unknown kernel: {kernel}")
    spread = float(np.ptp(x))
    if not spread > 0 or not h_ref > 0:
        raise DataInsufficient(
            f"bw_method={method!r} needs data with a positive spread.",
            recovery_hint="Pass a numeric bandwidth.",
        )
    h_lo, h_hi = h_ref / 50.0, max(4.0 * h_ref, spread)

    def f(h: float) -> float:
        return density_cv_objective(x, h, kernel, method, kernel_fn)

    return _minimise(
        f, h_lo, h_hi, f"sp.kdensity(bw_method={method!r})", kernel != "gaussian"
    )


# ---------------------------------------------------------------------------
# local polynomial regression: LSCV and AICc
# ---------------------------------------------------------------------------


def lpoly_fit_at_data(
    x: np.ndarray,
    y: np.ndarray,
    h: float,
    degree: int,
    kernel: str,
    kernel_fn: KernelFn,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fitted values ``g_h(x_i)`` and leverages ``H_ii`` at the data points.

    ``H_ii = K(0) [(X'W X)^{-1}]_{00}`` for the local design at ``x_i``
    (the design uses ``(x_j - x_i) / h``, which leaves the intercept and
    ``H_ii`` unchanged and keeps ``X'W X`` well scaled). Returns NaN rows
    where a local fit is not identified.
    """
    n = x.size
    p = degree + 1
    k0 = float(kernel_fn(np.zeros(1), kernel)[0])
    fit = np.full(n, np.nan)
    lev = np.full(n, np.nan)
    step = max(1, 1_000_000 // n)
    for start in range(0, n, step):
        stop = min(n, start + step)
        m = stop - start
        d = (x[None, :] - x[start:stop, None]) / h  # (m, n): (x_j - x_i) / h
        w = kernel_fn(d, kernel)
        s = np.empty((m, 2 * degree + 1))
        t = np.empty((m, p))
        wd = w.copy()
        wyd = w * y[None, :]
        for k in range(2 * degree + 1):
            s[:, k] = wd.sum(axis=1)
            if k < p:
                t[:, k] = wyd.sum(axis=1)
                wyd *= d
            wd *= d
        ok = (w > 0).sum(axis=1) >= p
        if degree == 0:
            ok &= s[:, 0] > 0
            fit[start:stop][ok] = t[ok, 0] / s[ok, 0]
            lev[start:stop][ok] = k0 / s[ok, 0]
            continue
        A = np.empty((m, p, p))
        for r in range(p):
            A[:, r, :] = s[:, r : r + p]
        rows = np.flatnonzero(ok)
        inv = np.full((m, p, p), np.nan)
        try:
            inv[rows] = np.linalg.inv(A[rows])
        except np.linalg.LinAlgError:
            for i in rows:
                try:
                    inv[i] = np.linalg.inv(A[i])
                except np.linalg.LinAlgError:
                    ok[i] = False
        # 1-norm condition number of each local X'WX
        cond = np.abs(A).sum(axis=1).max(axis=1) * np.abs(inv).sum(axis=1).max(axis=1)
        ok &= np.isfinite(cond) & (cond < 1e12)
        fit[start:stop][ok] = np.einsum("mk,mk->m", inv[ok, 0, :], t[ok])
        lev[start:stop][ok] = k0 * inv[ok, 0, 0]
    return fit, lev


def lpoly_cv_objective(
    x: np.ndarray,
    y: np.ndarray,
    h: float,
    degree: int,
    kernel: str,
    method: str,
    kernel_fn: KernelFn,
) -> float:
    """Least-squares CV score or AICc at ``h`` (``inf`` where undefined)."""
    n = x.size
    fit, lev = lpoly_fit_at_data(x, y, h, degree, kernel, kernel_fn)
    if not (np.all(np.isfinite(fit)) and np.all(np.isfinite(lev))):
        return float("inf")
    resid = y - fit
    if method == "cv":
        denom = 1.0 - lev
        if np.any(denom <= 1e-12):
            return float("inf")
        return float(np.mean((resid / denom) ** 2))
    tr = float(np.sum(lev))
    s2 = float(np.mean(resid * resid))
    if not s2 > 0 or tr + 2.0 >= n:
        return float("inf")
    return float(np.log(s2) + (1.0 + tr / n) / (1.0 - (tr + 2.0) / n))


def lpoly_cv_bandwidth(
    x: np.ndarray,
    y: np.ndarray,
    degree: int,
    kernel: str,
    method: str,
    kernel_fn: KernelFn,
    h_ref: float,
) -> Tuple[float, float]:
    """``(h, criterion)`` minimising the LSCV score or AICc of ``sp.lpoly``."""
    n = x.size
    if n < degree + 3:
        raise DataInsufficient(
            f"bandwidth={method!r} needs more than degree + 2 = {degree + 2} "
            "observations.",
            recovery_hint="Pass a numeric bandwidth.",
        )
    if n > 20_000:
        raise MethodIncompatibility(
            f"bandwidth={method!r} fits n local regressions at every "
            "bandwidth; it is limited to n <= 20000.",
            recovery_hint="Use bandwidth='rot' or a numeric bandwidth.",
        )
    spread = float(np.ptp(x))
    if not spread > 0 or not h_ref > 0:
        raise DataInsufficient(
            f"bandwidth={method!r} needs x with a positive spread.",
            recovery_hint="Pass a numeric bandwidth.",
        )
    h_lo, h_hi = h_ref / 50.0, max(4.0 * h_ref, spread)

    def f(h: float) -> float:
        return lpoly_cv_objective(x, y, h, degree, kernel, method, kernel_fn)

    return _minimise(
        f, h_lo, h_hi, f"sp.lpoly(bandwidth={method!r})", kernel != "gaussian"
    )
