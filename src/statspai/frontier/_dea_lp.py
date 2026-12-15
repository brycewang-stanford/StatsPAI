"""Linear programs behind ``sp.dea``, ``sp.dea_optimal`` and ``sp.malmquist``.

``X`` (K x m) and ``Y`` (K x n) are the units that span the technology. A
point ``(x, y)`` is feasible when ``X'l <= x`` and ``Y'l >= y`` for intensity
weights ``l`` in a set that depends on the returns to scale:

=========  ============================================================
``vrs``    ``l >= 0``, ``sum l = 1``
``drs``    ``l >= 0``, ``sum l <= 1``
``irs``    ``l >= 0``, ``sum l >= 1``
``crs``    ``l >= 0``
``fdh``    one ``l_j = 1``, the others zero
``fdh+``   one ``l_j`` in ``[low, high]``, the others zero
``add``    ``l`` nonnegative integers, not all zero
``irs2``   each ``l_j`` is zero or at least one, not all zero
=========  ============================================================

``fdh`` and ``fdh+`` are solved by enumeration, the next two as mixed-integer
programs, the rest by HiGHS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog

from ..exceptions import MethodIncompatibility, NumericalInstability

RTS = ("vrs", "crs", "drs", "irs", "fdh", "fdh+", "add", "irs2")
CONVEX = ("vrs", "crs", "drs", "irs")
INTEGER = ("add", "irs2")


@dataclass
class Program:
    """One unit; ``status`` is ``optimal``, ``infeasible`` or ``unbounded``."""

    value: float
    lam: np.ndarray
    u: np.ndarray
    v: np.ndarray
    gamma: float
    status: str


def _sum_rows(rts: str, K: int) -> Tuple[Optional[np.ndarray], float, bool]:
    """Row on ``sum l``: coefficients (as ``<=`` or ``=``), bound, equality."""
    if rts == "vrs":
        return np.ones(K), 1.0, True
    if rts == "drs":
        return np.ones(K), 1.0, False
    if rts in ("irs", "add", "irs2"):
        return -np.ones(K), -1.0, False
    return None, 0.0, False


def solve(
    X: np.ndarray,
    Y: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    rts: str,
    cost: np.ndarray,
    a: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    e_cost: float = 0.0,
    e_free: bool = False,
) -> Program:
    """Minimise ``cost'l + e_cost * e`` over the technology.

    Constraints ``X'l + a e <= bx`` and ``-Y'l + c e <= -by``. ``a`` / ``c``
    absent means there is no ``e``. ``u`` / ``v`` are the nonnegative
    multipliers of the two blocks, ``gamma`` the one of ``sum l``.
    """
    K, m, n = X.shape[0], X.shape[1], Y.shape[1]
    has_e = a is not None or c is not None
    A = np.vstack([X.T, -Y.T])
    b = np.concatenate([bx, -by])
    obj = np.asarray(cost, dtype=float)
    if has_e:
        col = np.concatenate(
            [np.zeros(m) if a is None else a, np.zeros(n) if c is None else c]
        )
        A = np.column_stack([A, col])
        obj = np.append(obj, e_cost)
    row, bound, equal = _sum_rows(rts, K)
    A_eq = b_eq = None
    if row is not None:
        full = np.append(row, 0.0) if has_e else row
        if equal:
            A_eq, b_eq = full[None, :], np.array([bound])
        else:
            A = np.vstack([A, full])
            b = np.append(b, bound)
    none = Program(
        np.nan, np.full(K, np.nan), np.full(m, np.nan), np.full(n, np.nan), np.nan, ""
    )
    if rts in INTEGER:
        return _solve_integer(A, b, obj, X, Y, bx, by, rts, has_e, e_free, none)
    limits = [(0.0, None)] * K + ([(None, None) if e_free else (0.0, None)] * has_e)
    for method in ("highs", "highs-ds", "highs-ipm"):
        res = linprog(
            obj, A_ub=A, b_ub=b, A_eq=A_eq, b_eq=b_eq, bounds=limits, method=method
        )
        if res.status in (0, 2, 3):
            break
    if res.status == 2:
        none.status = "infeasible"
        return none
    if res.status == 3:
        none.status = "unbounded"
        return none
    if res.status != 0:
        raise NumericalInstability(
            f"DEA: the linear program could not be solved ({res.message}).",
            recovery_hint="Rescale the inputs and outputs, and check for units "
            "with inputs or outputs near zero.",
        )
    dual = -np.asarray(res.ineqlin.marginals, dtype=float)
    if row is None:
        gamma = 0.0
    elif equal:
        gamma = float(res.eqlin.marginals[0])
    else:
        gamma = -float(dual[m + n]) * float(np.sign(row[0]))
    lam = np.maximum(np.asarray(res.x[:K], dtype=float), 0.0)
    value = float(res.x[K]) if has_e else float(res.fun)
    return Program(value, lam, dual[:m], dual[m : m + n], gamma, "optimal")


def _solve_integer(
    A: np.ndarray,
    b: np.ndarray,
    obj: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    rts: str,
    has_e: bool,
    e_free: bool,
    none: Program,
) -> Program:
    """``l_j`` integer (``add``) or ``l_j = 0`` or ``l_j >= 1`` (``irs2``)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    K = X.shape[0]
    # Nothing is gained by scaling unit j beyond what covers every output of
    # the evaluated point on its own, nor can it use more than its inputs.
    with np.errstate(divide="ignore", invalid="ignore"):
        cover = np.where(Y > 0, np.maximum(by, 0.0) / Y, 0.0).max(axis=1)
    big = np.maximum(np.ceil(cover), 1.0)
    if has_e and np.any(A[X.shape[1] : X.shape[1] + Y.shape[1], K] > 0):
        # outputs are expanded: the inputs bound the weights instead
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(X > 0, bx / np.where(X > 0, X, 1.0), np.inf).min(axis=1)
        big = np.where(np.isfinite(room), np.maximum(np.floor(room + 1e-9), 0.0), big)
        if rts == "irs2":
            big = np.where(np.isfinite(room), np.where(room >= 1, room, 0.0), big)
    lo_e = -np.inf if e_free else 0.0
    if rts == "add":
        lower = np.zeros(K)
        upper = big
        integrality = np.ones(K)
        if has_e:
            lower, upper = np.append(lower, lo_e), np.append(upper, np.inf)
            integrality = np.append(integrality, 0)
        cons = [LinearConstraint(A, -np.inf, b)]
    else:
        p = K + int(has_e)
        pad = np.hstack([A, np.zeros((A.shape[0], K))])
        link = np.zeros((2 * K, p + K))
        link[:K, :K] = -np.eye(K)
        link[:K, p:] = np.eye(K)  # z_j <= l_j
        link[K:, :K] = np.eye(K)
        link[K:, p:] = -np.diag(big)  # l_j <= big_j z_j
        cons = [
            LinearConstraint(
                np.vstack([pad, link]), -np.inf, np.append(b, np.zeros(2 * K))
            )
        ]
        lower = np.zeros(p + K)
        upper = np.concatenate([big, [np.inf] * int(has_e), np.ones(K)])
        if has_e:
            lower[K] = lo_e
        integrality = np.concatenate([np.zeros(p), np.ones(K)])
        obj = np.append(obj, np.zeros(K))
    res = milp(
        obj,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=cons,
        options={"mip_rel_gap": 1e-12},
    )
    if res.status == 2:
        none.status = "infeasible"
        return none
    if res.status == 3:
        none.status = "unbounded"
        return none
    if res.x is None:
        raise NumericalInstability(
            f"DEA: the integer program could not be solved ({res.message}).",
            recovery_hint="Use a convex technology (rts='vrs', 'crs', ...).",
        )
    none.value = float(res.x[K]) if has_e else float(res.fun)
    none.lam = np.maximum(res.x[:K], 0.0)
    none.status = "optimal"
    return none


def enumerate_peers(
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    kind: str,
    low: float,
    high: float,
    dx: Optional[np.ndarray] = None,
    dy: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, str]:
    """``fdh`` / ``fdh+``: the best single peer scaled by ``s`` in [low, high]."""
    tol = 1e-12
    K = X.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind in ("in", "graph"):
            need = np.where(y > 0, np.where(Y > 0, y / Y, np.inf), 0.0).max(axis=1)
            use = np.where(x > 0, X / x, np.where(X > 0, np.inf, 0.0)).max(axis=1)
        if kind == "in":
            s = np.maximum(need, low)
            score = np.where(s <= high * (1 + tol), s * use, np.inf)
            j = int(np.argmin(score))
        elif kind == "graph":
            # min over s of max(s * use, need / s)
            s = np.clip(np.sqrt(need / np.maximum(use, 1e-300)), low, high)
            score = np.maximum(s * use, need / s)
            j = int(np.argmin(score))
        elif kind == "out":
            room = np.where(X > 0, x / np.where(X > 0, X, 1.0), np.inf).min(axis=1)
            s = np.minimum(room, high)
            make = np.where(y > 0, Y / np.where(y > 0, y, 1.0), np.inf).min(axis=1)
            score = np.where(s >= low * (1 - tol), s * make, -np.inf)
            j = int(np.argmax(score))
        else:
            assert dx is not None and dy is not None
            s, score = _directional_peer(X, Y, x, y, dx, dy, low, high)
            j = int(np.argmax(score))
    lam = np.zeros(K)
    best = float(score[j])
    if not np.isfinite(best):
        return best, np.full(K, np.nan), "infeasible"
    lam[j] = float(s[j])
    return best, lam, "optimal"


def _directional_peer(
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    low: float,
    high: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Largest ``e`` with ``s X_j <= x - e dx`` and ``s Y_j >= y + e dy``.

    For a fixed peer, ``e(s)`` is the minimum of lines in ``s``: concave, so
    the best ``s`` is an end point or a crossing of two lines.
    """
    K = X.shape[0]
    if low == high:
        with np.errstate(divide="ignore", invalid="ignore"):
            gx = low * -X + x
            gy = low * Y - y
            part = np.hstack(
                [
                    np.where(dx > 0, gx / dx, np.where(gx >= -1e-12, np.inf, -np.inf)),
                    np.where(dy > 0, gy / dy, np.where(gy >= -1e-12, np.inf, -np.inf)),
                ]
            )
        return np.full(K, low), np.asarray(part.min(axis=1))
    s_best = np.full(K, low)
    e_best = np.full(K, -np.inf)
    tol = 1e-10
    for j in range(K):
        lo, hi = low, high
        lines: List[Tuple[float, float]] = []
        for q, need, d, sign in (
            *((X[j, i], x[i], dx[i], 1.0) for i in range(x.size)),
            *((Y[j, r], y[r], dy[r], -1.0) for r in range(y.size)),
        ):
            # sign=1: s q <= need - e d;  sign=-1: s q >= need + e d
            if d > 0:
                lines.append((sign * need / d, -sign * q / d))
            elif sign > 0:
                if q > 0:
                    hi = min(hi, need / q)
                elif need < 0:
                    hi = -np.inf
            elif need > 0:
                lo = max(lo, need / q) if q > 0 else np.inf
        if lo > hi * (1 + tol):
            continue
        hi = max(hi, lo)
        cand = [lo, hi]
        for p in range(len(lines)):
            for q2 in range(p + 1, len(lines)):
                (a0, a1), (b0, b1) = lines[p], lines[q2]
                if a1 != b1:
                    cross = (b0 - a0) / (a1 - b1)
                    if lo < cross < hi:
                        cand.append(cross)
        vals = [min(a0 + a1 * s for a0, a1 in lines) for s in cand]
        k = int(np.argmax(vals))
        s_best[j], e_best[j] = cand[k], vals[k]
    return s_best, e_best


def graph_efficiency(
    X: np.ndarray, Y: np.ndarray, x: np.ndarray, y: np.ndarray, rts: str
) -> Program:
    """Smallest ``G`` with ``(G x, y / G)`` feasible, without bisection.

    ``G`` solves ``t(y / G) = G`` where ``t`` is the input efficiency, convex
    and piecewise linear in the outputs. The multipliers at ``G_k`` give a
    supporting plane, whose own solution is the next ``G``; the sequence
    increases to the solution and stops after finitely many planes.
    """
    zero = np.zeros(X.shape[0])
    first = solve(X, Y, np.zeros_like(x), y, rts, zero, a=-x, e_cost=1.0)
    other = solve(X, Y, x, np.zeros_like(y), rts, zero, c=y, e_cost=-1.0)
    if first.status != "optimal" or other.status != "optimal" or other.value <= 0:
        first.status = "infeasible"
        first.value = np.nan
        return first
    G = max(first.value, 1.0 / other.value)
    if rts == "crs":
        G = float(np.sqrt(first.value))
    sol = first
    for _ in range(200):
        shrunk = solve(
            X, Y, np.zeros_like(x), y / G * (1 - 1e-13), rts, zero, a=-x, e_cost=1.0
        )
        if shrunk.status != "optimal":
            break
        sol = shrunk
        a = float(sol.v @ y)
        step = 0.5 * (sol.gamma + np.sqrt(sol.gamma**2 + 4.0 * a))
        done = abs(step - G) <= 1e-13 * G
        G = max(step, G)
        if done:
            break
    sol.value = float(G)
    return sol


def check_rts(rts: str, fn: str, allowed: Tuple[str, ...] = RTS) -> str:
    key = str(rts).lower()
    if key not in allowed:
        raise MethodIncompatibility(
            f"{fn}: rts must be one of {allowed}; got {rts!r}.",
            recovery_hint="'vrs' is the BCC model, 'crs' the CCR model.",
        )
    return key
