"""Radial DEA scores of all units at once, for the bootstrap.

The ``K`` programs of one technology share the columns of the reference
units and differ only in the right-hand side and in the column of the score,
and the basis has at most ``m + n + 1`` elements. A primal simplex that
carries all ``K`` small bases together needs one batched solve and one matrix
product per pivot, which is far cheaper than ``K`` calls of a general solver.
The right-hand side is perturbed to avoid cycling at degenerate vertices; the
score is read from the optimal basis with the original right-hand side, so
the perturbation does not enter the result. Programs that do not finish are
solved by HiGHS.
"""

from __future__ import annotations

import numpy as np

from ._dea_lp import solve


def radial_scores(
    X: np.ndarray,
    Y: np.ndarray,
    X0: np.ndarray,
    Y0: np.ndarray,
    rts: str,
    orientation: str,
    maxiter: int = 400,
) -> np.ndarray:
    """``E`` (``orientation="in"``) or ``F`` (``"out"``) of ``(X0, Y0)``.

    Row ``k`` of ``(X, Y)`` must be a multiple of row ``k`` of ``(X0, Y0)`` in
    the inputs (``"in"``) or outputs (``"out"``) and equal in the rest: the
    reference set of the bootstrap. That gives every program its first basis.
    ``rts`` is one of ``vrs``, ``crs``, ``drs``, ``irs``.
    """
    K, m = X0.shape
    n = Y0.shape[1]
    J = X.shape[0]
    inward = orientation == "in"
    row_sum = rts != "crs"
    d = m + n + int(row_sum)
    # rows: Y'l - s_y = y (or e y); x-rows: e x - X'l - s_x = 0, or
    # -X'l - s_x = -x; last: sum l +- s_0 = 1
    ref = np.vstack([Y.T, -X.T] + ([np.ones((1, J))] if row_sum else []))  # d x J
    b = np.zeros((K, d))
    score = np.zeros((K, d))  # column of the score
    if inward:
        b[:, :n] = Y0
        score[:, n : n + m] = X0
        sign = 1.0  # minimise the score
    else:
        b[:, n : n + m] = -X0
        score[:, :n] = -Y0
        sign = -1.0
    if row_sum:
        b[:, -1] = 1.0
    # slack columns: -1 in their own row; the last row has +1 (drs) or -1 (irs)
    n_slack = m + n + int(rts in ("drs", "irs"))
    slack_sign = -np.ones(n_slack)
    if rts == "drs":
        slack_sign[-1] = 1.0
    # columns are numbered: 0 the score, 1..J units, J+1.. slacks
    first = np.arange(K)
    with np.errstate(divide="ignore", invalid="ignore"):
        if inward:
            ratio = np.where(X0 > 0, X / X0, -np.inf)
            tight = n + np.argmax(ratio, axis=1)
        else:
            ratio = np.where(Y0 > 0, Y / Y0, np.inf)
            tight = np.argmin(ratio, axis=1)
    basis = np.empty((K, d), dtype=int)
    basis[:, 0] = 0
    basis[:, 1] = 1 + first
    slack_rows = np.tile(np.arange(m + n), (K, 1))
    keep = slack_rows != tight[:, None]
    if not row_sum:
        # constant returns: the own weight is pinned by one more tight row
        other = n if not inward else 0
        alt = np.argmax(Y0, axis=1) if inward else other + np.argmax(X0, axis=1)
        keep &= slack_rows != alt[:, None]
    basis[:, 2:] = J + 1 + slack_rows[keep].reshape(K, d - 2)
    scale = np.abs(b).max(axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    # relax every row a little, by different amounts
    nudge = np.zeros((K, d))
    nudge[:, : m + n] = -scale * 1e-9 * rng.uniform(0.5, 1.0, size=(K, m + n))
    b_run = b + nudge
    out = np.full(K, np.nan)
    active = np.arange(K)
    B = np.empty((K, d, d))

    def column(k: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Columns ``j`` (one per program ``k``) as a ``len(k) x d`` array."""
        C = np.zeros((k.size, d))
        is_score = j == 0
        is_unit = (j > 0) & (j <= J)
        is_slack = j > J
        C[is_score] = score[k[is_score]]
        C[is_unit] = ref[:, j[is_unit] - 1].T
        r = j[is_slack] - J - 1
        C[np.nonzero(is_slack)[0], r] = slack_sign[r]
        return C

    for pos in range(d):
        B[:, :, pos] = column(first, basis[:, pos])
    cost = np.zeros((K, d))
    cost[:, 0] = sign
    for _ in range(maxiter):
        if active.size == 0:
            break
        Ba = B[active]
        try:
            pi = np.linalg.solve(np.swapaxes(Ba, 1, 2), cost[active][:, :, None])[
                :, :, 0
            ]
        except np.linalg.LinAlgError:
            break
        # reduced costs: -pi'a for units and slacks (their cost is zero)
        red_unit = -(pi @ ref)
        red_slack = -(pi[:, :n_slack] * slack_sign)
        red_score = sign - np.sum(pi * score[active], axis=1)
        red = np.column_stack([red_score, red_unit, red_slack])
        size = 1e-10 * np.maximum(1.0, np.abs(pi).max(axis=1))
        enter = np.argmin(red, axis=1)
        low = red[np.arange(active.size), enter]
        done = low >= -size
        if done.any():
            k = active[done]
            xb = np.linalg.solve(B[k], b[k][:, :, None])[:, :, 0]
            at = basis[k] == 0
            val = np.where(at, xb, 0.0).sum(axis=1)
            ok = at.any(axis=1) & (xb.min(axis=1) > -1e-6 * np.abs(xb).max(axis=1))
            out[k[ok]] = val[ok]
        active, enter = active[~done], enter[~done]
        if active.size == 0:
            break
        Ba = B[active]
        a = column(active, enter)
        rhs = np.stack([b_run[active], a], axis=2)
        both = np.linalg.solve(Ba, rhs)
        xb, dirn = np.maximum(both[:, :, 0], 0.0), both[:, :, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(dirn > 1e-11, xb / dirn, np.inf)
        leave = np.argmin(step, axis=1)
        idx = np.arange(active.size)
        ok = np.isfinite(step[idx, leave])
        active, enter, leave, a = active[ok], enter[ok], leave[ok], a[ok]
        basis[active, leave] = enter
        B[active, :, leave] = a
        cost[active, leave] = np.where(enter == 0, sign, 0.0)
    rest = np.nonzero(~np.isfinite(out))[0]
    if rest.size:
        zero = np.zeros(J)
        for k in rest:
            if inward:
                sol = solve(X, Y, np.zeros(m), Y0[k], rts, zero, a=-X0[k], e_cost=1.0)
            else:
                sol = solve(X, Y, X0[k], np.zeros(n), rts, zero, c=Y0[k], e_cost=-1.0)
            out[k] = sol.value
    return out
