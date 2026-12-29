"""Exact lasso weights for ``sp.synth(method="sparse")``.

Donor paths in levels are nearly collinear. Coordinate descent then creeps: on
California's 38 donors it was still 3 packs away from the solution after 1,000
sweeps. The active set here is solved by linear algebra instead, so the number
of steps is the number of donors that enter or leave.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceWarning
from ._core import pow2_scale


def _kkt(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """Largest violation of the optimality conditions, relative to ``lam``."""
    g = X.T @ (y - X @ w)
    miss = np.where(w != 0.0, np.abs(g - lam * np.sign(w)), np.abs(g) - lam)
    return float(np.max(miss)) / lam


def _active_set(X: np.ndarray, y: np.ndarray, lam: float, w: np.ndarray) -> np.ndarray:
    """Minimise ``0.5 ||y - X w||^2 + lam ||w||_1`` from the start ``w``.

    Within an orthant the objective is quadratic. Solve it there, walk towards
    that solution to the best point among it and the sign changes on the way,
    and let the worst violated donor in when the current set is optimal. Every
    step lowers the objective, so no set comes back.
    """

    def objective(v: np.ndarray) -> float:
        r = y - X @ v
        return 0.5 * float(r @ r) + lam * float(np.abs(v).sum())

    w = w.copy()
    size = np.linalg.norm(X, axis=0)
    for _ in range(50 * X.shape[1] + 100):
        g = X.T @ (y - X @ w)
        on, sign = w != 0.0, np.sign(w)
        # The rounding error of g, below which a small penalty cannot be met;
        # without it the search spins on a set that is already solved.
        noise = np.linalg.norm(y) + float(size @ np.abs(w))
        tol = max(1e-10 * lam, 16 * np.finfo(float).eps * float(size.max()) * noise)
        if not on.any() or np.max(np.abs(g[on] - lam * sign[on])) <= tol:
            out = np.where(on, 0.0, np.abs(g))
            j = int(np.argmax(out))
            if out[j] <= lam + tol:
                break
            on[j], sign[j] = True, np.sign(g[j])
        idx = np.flatnonzero(on)
        c = g[idx] - lam * sign[idx]
        _, s, vt = np.linalg.svd(X[:, idx], full_matrices=False)
        keep = s > 1e-11 * s[0]
        z = vt[keep] @ c
        flat = c - vt[keep].T @ z
        if np.linalg.norm(flat) > 1e-7 * max(float(np.linalg.norm(c)), 1e-3 * lam):
            step, ends = flat, []  # no curvature: on to a sign change
        else:
            step, ends = vt[keep].T @ (z / s[keep] ** 2), [1.0]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = np.where(w[idx] != 0.0, -w[idx] / step, np.inf)
        ends += [t for t in cross if 0.0 < t < (1.0 if ends else np.inf)]
        best, value = w, np.inf
        for t in ends:
            v = w.copy()
            v[idx] = np.where(cross == t, 0.0, w[idx] + t * step)
            if objective(v) < value:
                best, value = v, objective(v)
        if np.array_equal(best, w):
            break
        w = best
    return w


def lasso_path(X: np.ndarray, y: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """Weights that minimise ``0.5 ||y - X w||^2 + lam ||w||_1``.

    Parameters
    ----------
    X : (P, J) donor matrix.
    y : (P,) treated unit.
    lambdas : penalties, in any order.

    Returns
    -------
    (len(lambdas), J) array.
    """
    unit = pow2_scale(X)
    X, y = np.asarray(X, float) / unit, np.asarray(y, float) / unit
    out = np.zeros((len(lambdas), X.shape[1]))
    w = np.zeros(X.shape[1])
    top = float(np.max(np.abs(X.T @ y)))
    for i in np.argsort(-np.asarray(lambdas, float), kind="stable"):
        lam = float(lambdas[i]) / unit**2
        if lam <= 0.0:  # no penalty: least squares, smallest norm
            out[i] = _lstsq(X, y, rcond=None)[0]
            continue
        if lam >= top:
            continue
        w = _active_set(X, y, lam, w)
        out[i] = w
        if _kkt(X, y, w, lam) > 1e-6:
            warnings.warn(
                "sp.synth(method='sparse'): the lasso weights did not reach the "
                f"optimum at penalty {float(lambdas[i]):.6g}.",
                ConvergenceWarning,
                stacklevel=2,
            )
    return out
