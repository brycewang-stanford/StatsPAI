"""Objectives of Honore's trimmed estimators, and their minimisers.

Everything is written for pairs ``(y1, y2, dx)`` of observations of one
unit with the outcome censored or truncated at zero from below, and
``u = dx'b``. Differencing the latent equations would remove the unit
effect; with a limited outcome the pair is compared only where both latent
differences are visible, ``-y2 < u < y1``.

===========  =====  ====================================================
sample       loss   contribution of a pair
===========  =====  ====================================================
censored     lsq    ``(y1 - y2 - u)^2`` inside; linear outside, with the
                    slope at the boundary (convex, smooth)
censored     lad    ``|y1 - y2 - u|`` if both are positive, ``(y1 - u)+``
                    if ``y2 = 0``, ``(y2 + u)+`` if ``y1 = 0`` (convex)
truncated    lsq    ``(y1 - y2 - u)^2`` inside; ``y2^2`` above, ``y1^2``
                    below (bounded, not convex)
truncated    lad    ``|y1 - y2 - u|`` inside; ``y2`` above, ``y1`` below
===========  =====  ====================================================

The truncated objectives are differences of two convex functions, the
untrimmed loss minus what it adds outside, and are minimised by linearising
the second one (each step decreases the objective).
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, IdentificationFailure

__all__ = ["Pairs", "minimise", "objective", "sandwich_parts"]


class Pairs(NamedTuple):
    y1: np.ndarray
    y2: np.ndarray
    dx: np.ndarray
    weight: np.ndarray


def objective(p: Pairs, b: np.ndarray, sample: str, loss: str) -> float:
    u = p.dx @ b
    r = p.y1 - p.y2 - u
    above, below = u >= p.y1, u <= -p.y2
    if sample == "censored" and loss == "lad":
        value = np.where(
            (p.y1 > 0) & (p.y2 > 0),
            np.abs(r),
            np.where(p.y1 > 0, np.maximum(p.y1 - u, 0.0), 0.0)
            + np.where(p.y2 > 0, np.maximum(p.y2 + u, 0.0), 0.0),
        )
    elif loss == "lad":
        value = np.where(above, p.y2, np.where(below, p.y1, np.abs(r)))
    elif sample == "censored":
        value = np.where(
            above,
            p.y2**2 + 2.0 * p.y2 * (u - p.y1),
            np.where(below, p.y1**2 - 2.0 * p.y1 * (u + p.y2), r**2),
        )
    else:
        value = np.where(above, p.y2**2, np.where(below, p.y1**2, r**2))
    return float(p.weight @ value)


def sandwich_parts(p: Pairs, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Scores per pair and Hessian of half the censored lsq objective."""
    u = p.dx @ b
    r = np.clip(p.y1 - p.y2 - u, -p.y2, p.y1)
    inside = (u > -p.y2) & (u < p.y1)
    D = p.dx[inside]
    return p.dx * r[:, None], D.T @ (D * p.weight[inside][:, None])


def _censored_lsq(p: Pairs, b: np.ndarray) -> np.ndarray:
    """Damped Newton on a convex, piecewise quadratic function."""
    k = p.dx.shape[1]
    scale = p.dx.T @ (p.dx * p.weight[:, None]) + 1e-300 * np.eye(k)
    f = objective(p, b, "censored", "lsq")
    ridge = 0.0
    for _ in range(500):
        score, H = sandwich_parts(p, b)
        g = score.T @ p.weight
        if np.max(np.abs(g) / np.sqrt(np.diag(scale))) <= 1e-12 * (1 + np.sqrt(f)):
            return b
        while True:
            step = _lstsq(H + ridge * scale, g, rcond=None)[0]
            new = b + step
            f_new = objective(p, new, "censored", "lsq")
            if f_new <= f * (1 + 1e-14):
                break
            ridge = max(10 * ridge, 1e-6)
            if ridge > 1e8:
                return b  # no descent left at working precision
        ridge = 0.0 if ridge <= 1e-6 else ridge / 10
        small = np.max(np.abs(step) * np.sqrt(np.diag(scale))) <= 1e-13 * np.sqrt(f)
        b, f = new, f_new
        if small:
            return b
    raise ConvergenceFailure(
        "sp.xttobit_fe: the trimmed least squares objective did not converge.",
        recovery_hint="Check for regressors that barely vary within units.",
    )


def _lad_program(p: Pairs, tilt: Optional[np.ndarray], untrimmed: bool) -> np.ndarray:
    """Weighted LAD as a linear program; ``tilt'b`` is subtracted."""
    n, k = p.dx.shape
    up = (p.y1 > 0) | untrimmed  # the side (y1 - y2 - u)+ counts
    down = (p.y2 > 0) | untrimmed
    d = p.y1 - p.y2
    rows = []
    rhs = []
    cols = sparse.identity(n, format="csr")
    X = sparse.csr_matrix(p.dx)
    # e >= d - dx b  and  e >= -(d - dx b)
    rows.append(sparse.hstack([-X[up], -cols[up]]))
    rhs.append(-d[up])
    rows.append(sparse.hstack([X[down], -cols[down]]))
    rhs.append(d[down])
    c = np.r_[np.zeros(k) if tilt is None else -tilt, p.weight]
    out = linprog(
        c,
        A_ub=sparse.vstack(rows, format="csr"),
        b_ub=np.concatenate(rhs),
        bounds=[(None, None)] * k + [(0, None)] * n,
        method="highs",
    )
    if out.status == 3:
        raise IdentificationFailure(
            "sp.xttobit_fe: the trimmed LAD objective has no minimum; the "
            "censored pairs do not bound a coefficient.",
            recovery_hint="Drop a regressor with little within variation, or "
            "use loss='lsq'.",
        )
    if out.status != 0:
        raise ConvergenceFailure(f"sp.xttobit_fe: linear program: {out.message}")
    return np.asarray(out.x[:k])


def _truncated(p: Pairs, b: np.ndarray, loss: str) -> np.ndarray:
    """Concave-convex procedure from ``b``."""
    f = objective(p, b, "truncated", loss)
    A = p.dx.T @ (p.dx * p.weight[:, None])
    base = p.dx.T @ (p.weight * (p.y1 - p.y2))
    for _ in range(2000):
        u = p.dx @ b
        above, below = u > p.y1, u < -p.y2
        if loss == "lsq":
            # derivative of (u - y1)^2 + 2 y2 (u - y1), halved
            slope = np.where(above, u - p.y1 + p.y2, 0.0)
            slope += np.where(below, u + p.y2 - p.y1, 0.0)
            new = np.linalg.solve(A, base + p.dx.T @ (p.weight * slope))
        else:
            tilt = p.dx.T @ (p.weight * (above.astype(float) - below))
            new = _lad_program(p, tilt, untrimmed=True)
        f_new = objective(p, new, "truncated", loss)
        moved = np.max(np.abs(new - b))
        if f_new >= f * (1 - 1e-15) and (loss == "lad" or moved < 1e-12):
            return new if f_new <= f else b
        b, f = new, min(f, f_new)
        if moved <= 1e-13 * (1 + np.max(np.abs(b))):
            return b
    raise ConvergenceFailure(
        "sp.xttobit_fe: the truncated objective did not converge.",
        recovery_hint="Use loss='lad', or check the overlap of the pairs.",
    )


def minimise(
    p: Pairs, sample: str, loss: str, start: Optional[np.ndarray] = None
) -> np.ndarray:
    """Coefficients minimising the trimmed objective.

    The truncated objectives can have several local minima: without
    ``start`` the search runs from the difference regression, zero, and
    twice the former (truncation attenuates), and keeps the lowest.
    """
    k = p.dx.shape[1]
    if sample == "censored":
        if loss == "lad":
            return _lad_program(p, None, untrimmed=False)
        return _censored_lsq(p, np.zeros(k) if start is None else start)
    if start is not None:
        return _truncated(p, start, loss)
    w = np.sqrt(p.weight)[:, None]
    ols = _lstsq(p.dx * w, (p.y1 - p.y2) * w[:, 0], rcond=None)[0]
    found = [_truncated(p, b0, loss) for b0 in (ols, np.zeros(k), 2.0 * ols)]
    values = [objective(p, b, sample, loss) for b in found]
    return found[int(np.argmin(values))]
