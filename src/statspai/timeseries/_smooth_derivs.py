"""Derivatives of a smooth log-likelihood in units of its own curvature.

:mod:`._garch_numerics` differences with steps relative to the size of the
parameters. Those are the right steps next to a kink, but on a smooth
likelihood a second difference with a step of 1e-4 of the parameter loses
half of the digits: the standard errors of ``sp.rcar`` were off in the fifth.
Here the step of a parameter is a fraction of ``1 / sqrt(curvature)``, the
distance over which the log-likelihood falls by one half, so the difference is
large against rounding and the truncation error is removed by Richardson
extrapolation. The result does not depend on the units of the parameters.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from . import _garch_numerics as _gn

Scalar = Callable[[np.ndarray], float]
Terms = Callable[[np.ndarray], np.ndarray]

#: smallest step of the differences, in curvature units. The error left by the
#: extrapolation falls with its sixth power (1e-5 of a DCC standard error at
#: 1/32, 1e-7 at 1/64), the rounding error rises with its inverse square (5e-8
#: at 1/128).
_STEP = 1.0 / 96.0


def _units(fun: Scalar, theta: np.ndarray, scale: np.ndarray) -> Optional[np.ndarray]:
    """``1 / sqrt(d2 fun / d theta_i^2)`` for the negative log-likelihood
    ``fun``, or None when a curvature is not positive."""
    f0 = fun(theta)
    h = _gn.steps(theta, scale, 1e-4)
    for _ in range(3):  # each pass takes the step from the curvature found
        d = np.empty(theta.size)
        for i in range(theta.size):
            up, down = theta.copy(), theta.copy()
            up[i] += h[i]
            down[i] -= h[i]
            d[i] = (fun(up) - 2.0 * f0 + fun(down)) / h[i] ** 2
        if not (np.all(np.isfinite(d)) and np.all(d > 0)):
            return None
        unit = 1.0 / np.sqrt(d)
        h = _STEP * unit
    return np.asarray(unit)


def _scores(terms: Terms, theta: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Per-observation scores with respect to ``theta / unit``."""
    cols = []
    for i in range(theta.size):
        levels = []
        for h in (_STEP, 2.0 * _STEP, 4.0 * _STEP):
            up, down = theta.copy(), theta.copy()
            up[i] += h * unit[i]
            down[i] -= h * unit[i]
            levels.append((terms(up) - terms(down)) / (2.0 * h))
        a, b = (4.0 * levels[0] - levels[1]) / 3.0, (4.0 * levels[1] - levels[2]) / 3.0
        cols.append((16.0 * a - b) / 15.0)
    return np.column_stack(cols)


def _hessian(fun: Scalar, theta: np.ndarray, unit: np.ndarray) -> Optional[np.ndarray]:
    """Second derivatives with respect to ``theta / unit``. None when the
    wider steps leave the region where ``fun`` is defined, or when the levels
    of the extrapolation disagree (the likelihood is not smooth there)."""
    levels = [
        _gn._second_differences(fun, theta, h * unit) * np.outer(unit, unit)
        for h in (_STEP, 2.0 * _STEP, 4.0 * _STEP)
    ]
    if not all(np.all(np.isfinite(v)) for v in levels):
        return None
    a, b = (4.0 * levels[0] - levels[1]) / 3.0, (4.0 * levels[1] - levels[2]) / 3.0
    if np.max(np.abs(a - b)) > 1e-3:
        return None
    return np.asarray((16.0 * a - b) / 15.0)


def smooth_information(
    fun: Scalar, theta: np.ndarray, scale: np.ndarray
) -> Optional[np.ndarray]:
    """Hessian of the negative log-likelihood ``fun`` at ``theta``, or None
    when ``fun`` is not smooth there or is flat in a parameter."""
    unit = _units(fun, theta, scale)
    H = None if unit is None else _hessian(fun, theta, unit)
    if unit is None or H is None:
        return None
    return np.asarray(H / np.outer(unit, unit))


def information(fun: Scalar, theta: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """:func:`smooth_information`, or the plain numerical Hessian without it."""
    H = smooth_information(fun, theta, scale)
    if H is None:
        return _gn.numeric_hessian(fun, theta, scale, richardson=True)
    return H


def scores(
    fun: Scalar, terms: Terms, theta: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Per-observation scores of the log-likelihood ``terms`` at ``theta``."""
    unit = _units(fun, theta, scale)
    if unit is not None:
        out = _scores(terms, theta, unit) / unit
        if np.all(np.isfinite(out)):
            return np.asarray(out)
    return _gn.numeric_scores(terms, theta, scale)


def polish(
    objective: Scalar,
    raw: Scalar,
    terms: Terms,
    theta: np.ndarray,
    scale: np.ndarray,
    max_iter: int = 8,
) -> np.ndarray:
    """Newton steps from a point next to the maximum until the gradient, in
    curvature units, is lost in rounding.

    The arguments are those of :func:`._garch_numerics.newton_polish`, which
    stops at a decrement of 1e-12, that is 1e-6 standard errors away.
    ``theta`` is returned as it came when the likelihood is not smooth or not
    concave there.
    """
    theta = np.asarray(theta, dtype=float)
    unit = _units(raw, theta, scale)
    H = None if unit is None else _hessian(raw, theta, unit)
    if unit is None or H is None:
        return theta
    try:
        np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        return theta
    f0 = objective(theta)
    g, size = _move(terms, theta, unit, H)
    for _ in range(max_iter):
        if not (np.isfinite(size) and size > 1e-10):
            break
        cand = theta + g * unit
        fc = objective(cand)
        if not (np.isfinite(fc) and fc <= f0 + 1e-13 * max(1.0, abs(f0))):
            break
        g_new, size_new = _move(terms, cand, unit, H)
        if not size_new < size:
            break
        theta, f0, g, size = cand, min(f0, fc), g_new, size_new
    return theta


def _move(
    terms: Terms, theta: np.ndarray, unit: np.ndarray, H: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Newton step in curvature units and its largest element."""
    g = np.asarray(np.linalg.solve(H, _scores(terms, theta, unit).sum(axis=0)))
    return g, float(np.max(np.abs(g)))
