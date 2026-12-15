"""Dense convex quadratic programme with linear constraints.

``min 0.5 x'Dx - d'x`` subject to ``A_eq x = b_eq`` and ``A_in x >= b_in`` by
the dual active-set method of Goldfarb and Idnani (1983), written from the
paper. The unconstrained minimum is the start; violated constraints enter one
at a time, so no feasible starting point is needed and an infeasible problem
is recognised. A singular ``D`` is handled by proximal steps, each of them a
strictly convex programme.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.linalg import solve_triangular

from ..exceptions import ConvergenceFailure, MethodIncompatibility


def _infeasible(function: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"{function}: no portfolio satisfies all constraints.",
        recovery_hint="Relax the bounds, the linear constraints or the target; "
        "e.g. the upper bounds must sum to at least the budget, and "
        "target_return must be attainable.",
    )


def _solve_strict(
    D: np.ndarray,
    d: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    n_eq: int,
    function: str,
) -> Tuple[np.ndarray, List[int]]:
    """Goldfarb-Idnani for positive definite ``D``; rows of ``A`` of unit
    length, the first ``n_eq`` of them equalities."""
    n = d.size
    L = np.linalg.cholesky(D)

    def half(v: np.ndarray) -> np.ndarray:
        out: np.ndarray = solve_triangular(L, v, lower=True)
        return out

    def back(v: np.ndarray) -> np.ndarray:
        out: np.ndarray = solve_triangular(L, v, lower=True, trans=1)
        return out

    x = back(half(d))
    AL = half(A.T) if A.shape[0] else np.zeros((n, 0))  # columns L^{-1} a_j
    active: List[int] = []
    sign: List[float] = []
    u: np.ndarray = np.zeros(0)
    max_iter = 50 * (n + A.shape[0]) + 100
    for _ in range(max_iter):
        slack = A @ x - b
        tol = 1e-12 * (1.0 + np.abs(b) + float(np.abs(x).max(initial=0.0)))
        viol = np.where(np.arange(slack.size) < n_eq, np.abs(slack), -slack)
        viol[active] = -np.inf
        pending = [j for j in range(n_eq) if j not in active]
        if pending:
            p = pending[0]
        else:
            p = int(np.argmax(viol)) if viol.size else -1
            if p < 0 or viol[p] <= tol[p]:
                return x, active
        sgn = -1.0 if p < n_eq and slack[p] > 0 else 1.0
        c = sgn * AL[:, p]
        s_p = sgn * float(slack[p])
        mult = 0.0
        while True:
            if active:
                B = AL[:, active] * np.asarray(sign)
                Q, R = np.linalg.qr(B)
                qc = Q.T @ c
                r = solve_triangular(R, qc)
                resid = c - Q @ qc
            else:
                r = np.zeros(0)
                resid = c
            zn = float(resid @ resid)
            full = np.inf if zn <= 1e-22 * float(c @ c) else -s_p / zn
            free = [k for k, j in enumerate(active) if j >= n_eq and r[k] > 0]
            ratios = [u[k] / r[k] for k in free]
            partial = min(ratios) if ratios else np.inf
            if p < n_eq and zn <= 1e-22 * float(c @ c) and abs(s_p) <= tol[p]:
                # an equality implied by the ones already active
                raise _Redundant(p)
            step = min(full, partial)
            if not np.isfinite(step):
                raise _infeasible(function)
            u = u - step * r
            mult += step
            if np.isfinite(full):
                x = x + step * back(resid)
                s_p = s_p + step * zn
            if step == full:
                active.append(p)
                sign.append(sgn)
                u = np.append(u, mult)
                break
            drop = free[int(np.argmin(ratios))]
            del active[drop]
            del sign[drop]
            u = np.delete(u, drop)
    raise ConvergenceFailure(
        f"{function}: the quadratic programme did not finish in {max_iter} "
        "active-set changes.",
        recovery_hint="Check for nearly duplicate assets or constraints.",
    )


class _Redundant(Exception):
    """An equality constraint that repeats the others; carries its row."""


def _polish(
    D: np.ndarray, d: np.ndarray, A: np.ndarray, b: np.ndarray, active: List[int]
) -> Optional[np.ndarray]:
    """Solve the KKT equations of the final active set once more."""
    if not active:
        return None
    n, m = d.size, len(active)
    N = A[active]
    K = np.zeros((n + m, n + m))
    K[:n, :n] = D
    K[:n, n:] = N.T
    K[n:, :n] = N
    try:
        sol: np.ndarray = np.linalg.solve(K, np.concatenate([d, b[active]]))
    except np.linalg.LinAlgError:
        return None
    return sol[:n]


def solve_qp(
    D: np.ndarray,
    d: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    A_in: np.ndarray,
    b_in: np.ndarray,
    function: str,
) -> np.ndarray:
    """Minimise ``0.5 x'Dx - d'x`` s.t. ``A_eq x = b_eq``, ``A_in x >= b_in``."""
    D = 0.5 * (np.asarray(D, dtype=float) + np.asarray(D, dtype=float).T)
    d = np.asarray(d, dtype=float)
    n = d.size
    scale = float(np.trace(D)) / n
    if not scale > 0:
        raise MethodIncompatibility(
            f"{function}: the quadratic form is zero.",
            recovery_hint="Check the covariance matrix.",
        )
    D, d = D / scale, d / scale
    A = np.vstack([A_eq.reshape(-1, n), A_in.reshape(-1, n)])
    b = np.concatenate([np.ravel(b_eq), np.ravel(b_in)]).astype(float)
    n_eq = A_eq.reshape(-1, n).shape[0]
    norms = np.sqrt(np.einsum("ij,ij->i", A, A))
    null = norms <= 1e-300
    if null.any():
        bad = np.where(np.arange(b.size) < n_eq, np.abs(b) > 0, b > 0) & null
        if bad.any():
            raise _infeasible(function)
        n_eq -= int(null[:n_eq].sum())
        A, b, norms = A[~null], b[~null], norms[~null]
    A, b = A / norms[:, None], b / norms
    evals = np.linalg.eigvalsh(D)
    if evals[0] < -1e-8 * evals[-1]:
        raise MethodIncompatibility(
            f"{function}: the covariance matrix is not positive semi-definite.",
            recovery_hint="Use a covariance matrix estimated from complete rows.",
            diagnostics={"min_eigenvalue": float(evals[0] * scale)},
        )
    singular = bool(evals[0] < 1e-11 * evals[-1])
    ridge = 1e-4 * evals[-1] if singular else 0.0
    keep = np.arange(b.size)

    def strict(dd: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        nonlocal keep, n_eq
        while True:
            try:
                return _solve_strict(
                    D + ridge * np.eye(n), dd, A[keep], b[keep], n_eq, function
                )
            except _Redundant as exc:
                keep = np.delete(keep, int(exc.args[0]))
                n_eq -= 1

    x, active = strict(d)
    if singular:
        for _ in range(500):
            new, active = strict(d + ridge * x)
            moved = float(np.abs(new - x).max())
            x = new
            if moved <= 1e-13 * (1.0 + float(np.abs(x).max())):
                break
        return x
    better = _polish(D, d, A[keep], b[keep], active)
    if better is not None:
        slack = A[keep] @ better - b[keep]
        if np.all(slack[n_eq:] >= -1e-11) and np.abs(better - x).max() < 1e-6:
            x = better
    return x
