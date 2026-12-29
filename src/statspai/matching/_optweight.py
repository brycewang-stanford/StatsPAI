"""Stable balancing weights: ``sp.weightit(method='optweight')``.

The weights closest to uniform (least squares, so the effective sample size
is as large as possible) among the non-negative weights that

* sum to each weighted group's size;
* keep every balance term's weighted group mean within ``tols`` of the
  comparison: for the ATE, the weighted difference between two groups is
  at most ``tols`` and the midpoint of their weighted means equals the
  full-sample mean exactly (so with three or more groups every weighted
  mean equals the full-sample mean); for the ATT (ATC), each weighted non-focal
  mean is within ``tols`` of the unweighted focal mean, and (with more
  than two groups) the weighted non-focal means are within ``tols`` of
  each other.

Tolerances are raw differences for 0/1 terms and standardized differences
for the others: divided by the square root of the average of the group
variances (ATE) or by the focal group's standard deviation (ATT), both
with divisor ``n - 1``. These conventions were read off R ``optweight``
2.0.1 output (GPL: used as a black box, documentation and outputs only);
they are the defaults of ``optweight(..., estimand, tols, min.w)``.

The inequality constraints become equalities with non-negative slack
variables, and the quadratic programme is solved exactly by the
active-set solver of :mod:`statspai.matching._energy`.

References
----------
[@zubizarreta2015stable]
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from ._energy import solve_qp


def _tol_vector(tols: object, n_terms: int, names: List[str]) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(tols, dtype=float))
    if arr.size == 1:
        arr = np.full(n_terms, float(arr[0]))
    if arr.size != n_terms:
        raise MethodIncompatibility(
            f"weightit(method='optweight'): tols has {arr.size} values for "
            f"{n_terms} balance terms {names}.",
            recovery_hint="Pass one tolerance, or one per balance term.",
        )
    if not np.all(np.isfinite(arr)) or (arr < 0).any():
        raise MethodIncompatibility(
            "weightit(method='optweight'): tols must be finite and non-negative.",
            recovery_hint="Use e.g. tols=0.01 (0 asks for exact balance).",
        )
    return arr


def _independent_rows(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Drop equality rows that are linear combinations of the others (a
    factor's base-level indicator is implied by the group sums), checking
    that the dropped rows are consistent."""
    from scipy.linalg import qr

    _, R, piv = qr(A.T, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    rank = int((diag > 1e-10 * max(1.0, float(diag.max(initial=0.0)))).sum())
    keep = np.sort(piv[:rank])
    A_k, b_k = A[keep], b[keep]
    if rank < A.shape[0]:
        coef = _lstsq(A_k.T, A.T, rcond=None)[0]
        if np.abs(coef.T @ b_k - b).max() > 1e-8 * max(1.0, float(np.abs(b).max())):
            raise MethodIncompatibility(
                "weightit(method='optweight'): the exact balance constraints "
                "contradict each other.",
                recovery_hint="Drop duplicated or collinear balance terms.",
            )
    return A_k, b_k


def optweight_weights(
    M: np.ndarray,
    names: List[str],
    G: np.ndarray,
    K: int,
    estimand: str,
    focal: Optional[int],
    *,
    tols: object = 0.0,
    min_w: float = 1e-8,
) -> np.ndarray:
    """Least-squares balancing weights for a categorical treatment.

    ``M`` holds the balance terms (one column each), ``G`` the group codes
    ``0..K-1``. ``estimand`` is ``'ATE'`` or ``'ATT'`` with
    ``focal`` the code of the target group (the ATC passes the control
    group as focal).
    """
    n, J = M.shape
    tol = _tol_vector(tols, J, names)
    sizes = np.bincount(G, minlength=K).astype(float)
    binary = np.array([np.isin(M[:, j], (0.0, 1.0)).all() for j in range(J)])

    def sd(rows: np.ndarray, j: int) -> float:
        return float(M[rows, j].std(ddof=1))

    if estimand == "ATE":
        scale = np.array(
            [
                (
                    1.0
                    if binary[j]
                    else np.sqrt(np.mean([sd(G == k, j) ** 2 for k in range(K)]))
                )
                for j in range(J)
            ]
        )
        free = np.arange(n)
        weighted = list(range(K))
    else:
        assert focal is not None
        fmask = G == focal
        scale = np.array([1.0 if binary[j] else sd(fmask, j) for j in range(J)])
        free = np.flatnonzero(~fmask)
        weighted = [k for k in range(K) if k != focal]
    scale = np.where(scale > 0, scale, 1.0)
    Ms = M / scale  # standardized terms: tolerances are in these units
    g = G[free]
    nf = len(free)
    a = {k: (g == k) / sizes[k] for k in weighted}  # w_free -> weighted mean

    eq_rows: List[np.ndarray] = []
    eq_rhs: List[float] = []
    ineq: List[Tuple[np.ndarray, float, float]] = []  # (row, constant, tol)
    for k in weighted:
        eq_rows.append((g == k).astype(float))
        eq_rhs.append(sizes[k])
    Mf = Ms[free]
    if estimand == "ATE":
        # every pair of weighted means within tols, and the midpoint of each
        # pair equal to the full-sample mean (with three or more groups the
        # midpoints pin every mean to the target: exact balance)
        target = Ms.mean(axis=0)
        for i, k in enumerate(weighted):
            for h in weighted[i + 1 :]:
                for j in range(J):
                    eq_rows.append(0.5 * (a[k] + a[h]) * Mf[:, j])
                    eq_rhs.append(float(target[j]))
                    ineq.append(((a[h] - a[k]) * Mf[:, j], 0.0, float(tol[j])))
    else:
        # every pair of groups within tols: each weighted group against the
        # (unweighted) focal group, and the weighted groups against each other
        fmean = Ms[G == focal].mean(axis=0)
        for k in weighted:
            for j in range(J):
                ineq.append((a[k] * Mf[:, j], float(fmean[j]), float(tol[j])))
        for i, k in enumerate(weighted):
            for h in weighted[i + 1 :]:
                for j in range(J):
                    ineq.append(((a[k] - a[h]) * Mf[:, j], 0.0, float(tol[j])))

    # A zero tolerance is an equality: as a slack pair it would force both
    # zero-cost slacks onto their bound, a degenerate programme that the
    # active-set solver could not finish on some BLAS builds (tols=0 on Linux).
    for r, const, t in ineq:
        if t == 0.0:
            eq_rows.append(r)
            eq_rhs.append(const)
    ineq = [item for item in ineq if item[2] != 0.0]

    # z = [w_free, u, v]:  row w - c + u = tol,  -(row w - c) + v = tol
    m = len(ineq)
    nz = nf + 2 * m
    rows = [np.concatenate([r, np.zeros(2 * m)]) for r in eq_rows]
    rhs = list(eq_rhs)
    for i, (r, const, t) in enumerate(ineq):
        up = np.zeros(nz)
        up[:nf] = r
        up[nf + i] = 1.0
        lo = np.zeros(nz)
        lo[:nf] = -r
        lo[nf + m + i] = 1.0
        rows += [up, lo]
        rhs += [t + const, t - const]
    A, b = _independent_rows(np.array(rows), np.array(rhs, dtype=float))
    # objective sum (w - 1)^2 on the weights; the slacks carry no cost
    P = np.zeros((nz, nz))
    P[np.arange(nf), np.arange(nf)] = 2.0
    c = np.zeros(nz)
    c[:nf] = -2.0
    lb = np.concatenate([np.full(nf, float(min_w)), np.zeros(2 * m)])
    try:
        z = solve_qp(P, c, A, b, lb)
    except MethodIncompatibility as exc:
        raise MethodIncompatibility(
            "weightit(method='optweight'): no weights at or above min_w "
            "satisfy the balance tolerances; the groups overlap too little "
            "for balance this tight.",
            recovery_hint="Raise tols=, balance fewer terms, or lower min_w.",
            diagnostics={"tols": tol.tolist(), "terms": list(names)},
        ) from exc
    w = np.ones(n)
    w[free] = z[:nf]
    return w
