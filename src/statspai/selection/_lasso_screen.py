"""Lasso path on a long grid, for the cross-validation of :func:`shrinkage`.

Solves ``(1/2n)||y - Zb||^2 + alpha ||b||_1`` at each penalty of a decreasing
grid, warm started, on the Gram matrix. Two devices keep it fast when there
are more predictors than rows and the penalty is small, where plain
coordinate descent needs thousands of sweeps:

* the sequential strong rule leaves out predictors that are almost surely
  zero, and the Karush-Kuhn-Tucker condition ``|z_j'r| / n <= alpha`` is then
  checked on every one of them, violators added and the fit repeated;
* after a few dozen sweeps the support and its signs are usually right, and
  given those the solution is a linear system. It is solved, and kept when
  it has the signs it was solved for (or moved to the best point on the way
  there, which lowers the objective), so the sweeps do not have to creep to
  the limit.

Neither changes the problem: the fit is accepted on its duality gap, the
criterion of scikit-learn's ``lasso_path``, at the caller's tolerance.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

_SWEEPS = 30  # sweeps between two direct solves


def _duality_gap(
    b: np.ndarray, grad: np.ndarray, zy: np.ndarray, yy: float, alpha: float
) -> float:
    """Duality gap of ``(1/2n)||y - Zb||^2 + alpha |b|_1``, times ``n``;
    ``grad = Z'(y - Zb)`` and ``zy = Z'y``, all unscaled, ``alpha`` times n."""
    rr = yy - float(b @ zy) - float(b @ grad)  # ||y - Zb||^2
    rr = max(rr, 0.0)
    ry = yy - float(b @ zy)  # (y - Zb)'y
    top = float(np.abs(grad).max())
    c = min(1.0, alpha / top) if top > 0 else 1.0
    return 0.5 * rr * (1.0 + c * c) + alpha * float(np.abs(b).sum()) - c * ry


def _direct(
    G: np.ndarray, zy: np.ndarray, b: np.ndarray, alpha: float
) -> Tuple[np.ndarray, bool]:
    """One Newton step on the support of ``b`` with its signs held fixed;
    stops at the sign change that gives the lowest objective. The flag says
    whether the full step was taken."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve

    act = np.flatnonzero(b)
    GA = G[np.ix_(act, act)]
    old = b[act]
    sign = np.sign(old)
    rhs = zy[act] - alpha * sign
    try:
        target = cho_solve(cho_factor(GA, lower=True, check_finite=False), rhs)
    except LinAlgError:
        return b, False
    if not np.all(np.isfinite(target)):
        return b, False
    out = b.copy()
    if np.all(target * sign > 0):
        out[act] = target
        return out, True
    step = target - old
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = np.where(target * sign <= 0, -old / step, np.inf)
    # The objective along the segment, with sign changes allowed: piecewise
    # quadratic and convex, so walk the crossings until it turns up.
    slope = float(step @ (GA @ old - rhs))
    curve = float(step @ (GA @ step))
    taken = 0.0
    for j in np.argsort(hit):
        t = min(float(hit[j]), 1.0)
        best = -slope / curve if curve > 0 else t
        if best <= t or t >= 1.0:
            taken = min(max(best, taken), 1.0)
            break
        taken = t
        slope += 2.0 * alpha * abs(float(step[j]))
    moved = old + taken * step
    moved[np.abs(hit - taken) <= 1e-14 * max(taken, 1.0)] = 0.0
    out[act] = moved
    return out, False


def lasso_path_strong(
    Z: np.ndarray,
    yc: np.ndarray,
    alphas: np.ndarray,
    tol: float,
    max_iter: int = 100_000,
) -> np.ndarray:
    """Lasso coefficients at each of ``alphas`` (decreasing; scikit-learn's
    scaling ``(1/2n)||y - Zb||^2 + alpha ||b||_1``), shape
    ``(len(alphas), p)``. ``tol`` bounds the duality gap relative to
    ``y'y``."""
    from ._gram_cd import gram_lasso

    n, p = Z.shape
    G = np.ascontiguousarray(Z.T @ Z)
    G = (G + G.T) / 2.0
    zy = Z.T @ yc
    yy = float(yc @ yc)
    beta = np.zeros(p)
    out = np.zeros((len(alphas), p))
    grad = zy.copy()
    previous = float(np.abs(grad).max())
    for i, a in enumerate(alphas):
        alpha = float(a) * n
        keep = (np.abs(grad) >= 2.0 * alpha - previous) | (beta != 0.0)
        sweeps = 0
        while True:
            idx = np.flatnonzero(keep)
            if idx.size:
                Gs = np.ascontiguousarray(G[np.ix_(idx, idx)])
                cs = zy[idx]
                b = beta[idx].copy()
                g = cs - Gs @ b
                l1 = np.full(idx.size, alpha)
                l2 = np.zeros(idx.size)
                while _duality_gap(b, g, cs, yy, alpha) > tol * yy:
                    gram_lasso(Gs, g, b, l1, l2, 1e-16 * yy / n, _SWEEPS)
                    sweeps += _SWEEPS
                    if sweeps >= max_iter:
                        break
                    if 0 < np.count_nonzero(b) < n:
                        b, _ = _direct(Gs, cs, b, alpha)
                    g = cs - Gs @ b
                beta = np.zeros(p)
                beta[idx] = b
            grad = zy - G[:, idx] @ beta[idx] if idx.size else zy.copy()
            violators = ~keep & (np.abs(grad) > alpha)
            if not violators.any() or sweeps >= max_iter:
                break
            keep |= violators
        previous = alpha
        out[i] = beta
    return out
