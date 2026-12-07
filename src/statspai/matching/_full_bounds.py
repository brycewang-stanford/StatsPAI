"""Optimal full matching with limits on the ratio of controls to treated.

``optmatch::fullmatch(min.controls, max.controls, omit.fraction)`` solves
the minimum-cost flow of [@hansen2006optimal]: each treated unit
sends ``max`` units of flow, at least ``min`` of them through pairings
with controls (capacity one each) and the rest to an overflow node; each
control passes one unit to a sink (the controls that are matched) and up
to ``1 / min - 1`` more to the overflow node, so that a control can serve
several treated units only when the lower limit allows it. The sink
takes exactly ``(1 - omit_fraction)`` of the controls. Limits below one
control per treated unit are handled by transposing the problem.

The flow is found by successive shortest augmenting paths (Dijkstra on
reduced costs), compiled with numba as in ``_mcf.py``. The rounding
of the limits to whole numbers or their reciprocals, the transposition,
the treatment of units without a permitted partner and the recovery
``optmatch`` applies when the limits cannot all be met follow
``optmatch`` 0.10.8 (MIT licence), so that the same call states the same
problem; the distances are used exactly where ``optmatch`` rounds them to
a tolerance.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility

try:  # numba is a core dependency; the fallback keeps imports safe.
    from numba import njit  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - numba missing

    def njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        def wrap(fn: Any) -> Any:
            return fn

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return wrap


__all__ = ["bounded_full_match_sets"]

_Solution = Optional[Tuple[np.ndarray, np.ndarray, float]]


@njit(cache=True)
def _ssp(
    c: np.ndarray, mxc: int, mnc: int, mxr: int, n_mc: int
) -> Tuple[np.ndarray, int]:
    """Successive shortest paths on the optmatch network.

    Nodes: source, rows, columns, the overflow node ``End``, ``Sink`` and
    a terminal. Arcs: source -> row (capacity ``mxc``), row -> column
    (capacity 1, cost ``c``; absent where ``c`` is ``inf``), row -> End
    (``mxc - mnc``), column -> End (``mxr - 1``), column -> Sink (1),
    End -> terminal (``nt * mxc - n_mc``) and Sink -> terminal
    (``n_mc``). Dijkstra on reduced costs with node potentials; every
    initial cost is non-negative, so zero potentials are a valid start.
    Returns the 0/1 pairing flows and ``0``, or ``1`` when the supply
    cannot all be routed (no flow meets the limits).
    """
    nt, nc = c.shape
    src = 0
    r0 = 1
    c0 = 1 + nt
    end = 1 + nt + nc
    snk = end + 1
    term = end + 2
    n_nodes = term + 1
    x = np.zeros((nt, nc), np.bool_)
    fs = np.zeros(nt, np.int64)
    fo = np.zeros(nt, np.int64)
    fe = np.zeros(nc, np.int64)
    fk = np.zeros(nc, np.int64)
    f_end = 0
    f_snk = 0
    cap_end = nt * mxc - n_mc
    pot = np.zeros(n_nodes)
    dist = np.empty(n_nodes)
    prev = np.empty(n_nodes, np.int64)
    done = np.empty(n_nodes, np.bool_)
    remaining = nt * mxc
    while remaining > 0:
        dist[:] = np.inf
        prev[:] = -1
        done[:] = False
        dist[src] = 0.0
        heap = [(0.0, src)]
        reached = False
        while len(heap) > 0:
            d, v = heapq.heappop(heap)
            if done[v]:
                continue
            done[v] = True
            if v == term:
                reached = True
                break
            base = d + pot[v]
            # candidate arcs out of v: (head, cost)
            if v == src:
                for i in range(nt):
                    if fs[i] < mxc:
                        u = r0 + i
                        nd = max(base - pot[u], d)
                        if nd < dist[u]:
                            dist[u] = nd
                            prev[u] = v
                            heapq.heappush(heap, (nd, u))
            elif v < c0:  # row
                i = v - r0
                for j in range(nc):
                    u = c0 + j
                    if not x[i, j] and not done[u] and c[i, j] < np.inf:
                        nd = max(base + c[i, j] - pot[u], d)
                        if nd < dist[u]:
                            dist[u] = nd
                            prev[u] = v
                            heapq.heappush(heap, (nd, u))
                if fo[i] < mxc - mnc:
                    nd = max(base - pot[end], d)
                    if nd < dist[end]:
                        dist[end] = nd
                        prev[end] = v
                        heapq.heappush(heap, (nd, end))
                if fs[i] > 0 and not done[src]:
                    nd = max(base - pot[src], d)
                    if nd < dist[src]:
                        dist[src] = nd
                        prev[src] = v
                        heapq.heappush(heap, (nd, src))
            elif v < end:  # column
                j = v - c0
                for i in range(nt):
                    u = r0 + i
                    if x[i, j] and not done[u]:
                        nd = max(base - c[i, j] - pot[u], d)
                        if nd < dist[u]:
                            dist[u] = nd
                            prev[u] = v
                            heapq.heappush(heap, (nd, u))
                if fe[j] < mxr - 1:
                    nd = max(base - pot[end], d)
                    if nd < dist[end]:
                        dist[end] = nd
                        prev[end] = v
                        heapq.heappush(heap, (nd, end))
                if fk[j] < 1:
                    nd = max(base - pot[snk], d)
                    if nd < dist[snk]:
                        dist[snk] = nd
                        prev[snk] = v
                        heapq.heappush(heap, (nd, snk))
            elif v == end:
                for i in range(nt):
                    u = r0 + i
                    if fo[i] > 0 and not done[u]:
                        nd = max(base - pot[u], d)
                        if nd < dist[u]:
                            dist[u] = nd
                            prev[u] = v
                            heapq.heappush(heap, (nd, u))
                for j in range(nc):
                    u = c0 + j
                    if fe[j] > 0 and not done[u]:
                        nd = max(base - pot[u], d)
                        if nd < dist[u]:
                            dist[u] = nd
                            prev[u] = v
                            heapq.heappush(heap, (nd, u))
                if f_end < cap_end:
                    nd = max(base - pot[term], d)
                    if nd < dist[term]:
                        dist[term] = nd
                        prev[term] = v
                        heapq.heappush(heap, (nd, term))
            else:  # Sink
                for j in range(nc):
                    u = c0 + j
                    if fk[j] > 0 and not done[u]:
                        nd = max(base - pot[u], d)
                        if nd < dist[u]:
                            dist[u] = nd
                            prev[u] = v
                            heapq.heappush(heap, (nd, u))
                if f_snk < n_mc:
                    nd = max(base - pot[term], d)
                    if nd < dist[term]:
                        dist[term] = nd
                        prev[term] = v
                        heapq.heappush(heap, (nd, term))
        if not reached:
            return x, 1
        far = dist[term]
        for v in range(n_nodes):
            pot[v] += dist[v] if dist[v] < far else far

        # bottleneck of the path
        amount = remaining
        v = term
        while v != src:
            p = prev[v]
            if v == term:
                room = cap_end - f_end if p == end else n_mc - f_snk
            elif p == src:
                room = mxc - fs[v - r0]
            elif p < c0:  # leaving a row
                if v == src:
                    room = fs[p - r0]
                elif v == end:
                    room = mxc - mnc - fo[p - r0]
                else:
                    room = 1
            elif p < end:  # leaving a column
                j = p - c0
                if v == end:
                    room = mxr - 1 - fe[j]
                elif v == snk:
                    room = 1 - fk[j]
                else:
                    room = 1
            elif p == end:
                room = fo[v - r0] if v < c0 else fe[v - c0]
            else:  # leaving Sink
                room = fk[v - c0]
            if room < amount:
                amount = room
            v = p
        # push it
        v = term
        while v != src:
            p = prev[v]
            if v == term:
                if p == end:
                    f_end += amount
                else:
                    f_snk += amount
            elif p == src:
                fs[v - r0] += amount
            elif p < c0:
                i = p - r0
                if v == src:
                    fs[i] -= amount
                elif v == end:
                    fo[i] += amount
                else:
                    x[i, v - c0] = True
            elif p < end:
                j = p - c0
                if v == end:
                    fe[j] += amount
                elif v == snk:
                    fk[j] += amount
                else:
                    x[v - r0, j] = False
            elif p == end:
                if v < c0:
                    fo[v - r0] -= amount
                else:
                    fe[v - c0] -= amount
            else:
                fk[v - c0] -= amount
            v = p
        remaining -= amount
    return x, 0


def _flow_solution(
    c: np.ndarray, max_rows: int, max_cols: int, min_cols: int, frac: float
) -> _Solution:
    """Minimum-cost flow on the matchable units; ``None`` when infeasible.

    Rows send ``max_cols`` units: between ``min_cols`` and ``max_cols``
    to controls. A column takes at most ``max_rows`` rows, and exactly
    ``round(n_cols * frac)`` columns reach the sink.
    """
    nt, nc = c.shape
    mxc, mnc, mxr = int(round(max_cols)), int(round(min_cols)), int(round(max_rows))
    if mnc > 1:
        mxr = 1
    if mxc < mnc or min(mxc, mnc, mxr) < 1:
        return None
    n_mc = int(np.round(nc * frac))
    if (
        (mxr > 1 and nt / mxr > n_mc)
        or (mxr == 1 and nt * mnc > n_mc)
        or (nt * mxc < n_mc)
    ):
        return None
    x, status = _ssp(np.ascontiguousarray(c, dtype=float), mxc, mnc, mxr, n_mc)
    if status:
        return None
    ri, ci = np.nonzero(x)
    x = np.ones(len(ri), dtype=bool)
    edges = list(zip(ri[x].tolist(), ci[x].tolist()))
    # Zero-distance ties can leave an edge whose two ends are both in other
    # edges; dropping it keeps the cost and every limit (a row keeps at
    # least ``mnc`` pairings because ``mnc > 1`` forces columns of degree
    # one) and makes each component a star.
    deg_t = np.bincount(ri[x], minlength=nt)
    deg_c = np.bincount(ci[x], minlength=nc)
    kept = []
    for i, j in sorted(edges, key=lambda e: -c[e[0], e[1]]):
        if deg_t[i] > max(1, mnc) and deg_c[j] > 1:
            deg_t[i] -= 1
            deg_c[j] -= 1
        else:
            kept.append((i, j))
    parent = np.arange(nt + nc)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    total = 0.0
    for i, j in kept:
        total += float(c[i, j])
        ra, rb = find(i), find(nt + j)
        if ra != rb:
            parent[rb] = ra
    in_set = np.r_[deg_t > 0, deg_c > 0]
    roots = np.array([find(k) for k in range(nt + nc)])
    labels = np.full(nt + nc, -1, dtype=np.int64)
    _, labels[in_set] = np.unique(roots[in_set], return_inverse=True)
    return labels[:nt], labels[nt:], total


def _regular(
    c: np.ndarray, min_cpt: float, max_cpt: float, omit: Optional[float]
) -> _Solution:
    """``optmatch``'s regular full-matching problem: drop units without a
    permitted partner, adjust the omitted fraction for them, round the
    limits and solve."""
    nrows, ncols = c.shape
    finite = np.isfinite(c)
    r_ok, c_ok = finite.any(axis=1), finite.any(axis=0)
    rfeas, cfeas = int(r_ok.sum()), int(c_ok.sum())
    if cfeas < ncols and omit is not None and omit > 0 and cfeas > 0:
        omit = (omit * ncols - (ncols - cfeas)) / cfeas
        if omit <= 0:
            omit = None
    frac = 1.0 if omit is None else 1.0 - omit
    if (
        math.floor(min_cpt) > math.ceil(max_cpt)
        or math.ceil(1.0 / min_cpt) < math.floor(1.0 / max_cpt)
        or rfeas == 0
        or cfeas == 0
    ):
        return None
    sol = _flow_solution(
        c[np.ix_(r_ok, c_ok)],
        max_rows=math.ceil(1.0 / min_cpt),
        max_cols=math.ceil(max_cpt),
        min_cols=max(1, math.floor(min_cpt)),
        frac=frac,
    )
    if sol is None:
        return None
    lab_r = np.full(nrows, -1, dtype=np.int64)
    lab_c = np.full(ncols, -1, dtype=np.int64)
    lab_r[r_ok], lab_c[c_ok] = sol[0], sol[1]
    return lab_r, lab_c, sol[2]


def _one(c: np.ndarray, mn: float, mx: float, omit: Optional[float]) -> _Solution:
    """One solve, transposing when the limits are below one control."""
    nrow, ncol = c.shape
    if (omit is not None and omit >= 0) or (omit is None and mx > 0.5):
        sol = _regular(c, max(mn, 1.0 / nrow), min(mx, ncol), omit)
        return sol
    # the limits of the transposed problem are taken with the dimensions of
    # the original one, as optmatch does
    max_cpt = min(1.0 / mn if mn > 0 else math.inf, ncol)
    sol = _regular(
        c.T, max(1.0 / mx, 1.0 / nrow), max_cpt, None if omit is None else -omit
    )
    if sol is None:
        return None
    return sol[1], sol[0], sol[2]


def bounded_full_match_sets(
    cost: np.ndarray,
    min_controls: float = 0.0,
    max_controls: float = math.inf,
    omit_fraction: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, object]]:
    """Optimal full matching with limits on the ratio of controls to treated.

    Parameters
    ----------
    cost : ndarray, shape (n_treated, n_control)
        Non-negative distances; ``inf`` forbids a pairing.
    min_controls, max_controls : float
        Least and greatest number of controls per treated unit in a
        matched set. As in ``optmatch``, a ``min_controls`` that is not a
        whole number or the reciprocal of one is rounded down to one, and
        ``max_controls`` up.
    omit_fraction : float, optional
        Positive: the fraction of controls left unmatched; negative: the
        fraction of treated units. ``None`` leaves out only units without
        a permitted partner, unless the limits cannot be met that way.

    Returns
    -------
    set_treated, set_control : ndarray of int
        Matched-set labels, ``-1`` for an unmatched unit.
    total : float
        Sum of the matched distances.
    info : dict
        ``omit_fraction`` actually used and ``recovered`` (the limits could
        not be met with every unit matched, and controls were left out as
        ``optmatch`` does: as many as the sets of the unlimited match
        would shed when trimmed to ``max_controls``).

    Notes
    -----
    Raises ``MethodIncompatibility`` when no matching meets the limits.
    """
    c = np.array(cost, dtype=float)
    nrow, ncol = c.shape
    mn, mx = float(min_controls), float(max_controls)
    if not (math.isfinite(mn) and mn >= 0) or not mx > 0 or mn > mx:
        raise MethodIncompatibility(
            "full_match: need 0 <= min_controls <= max_controls, "
            f"max_controls > 0 and min_controls finite; got {min_controls!r}, "
            f"{max_controls!r}.",
            recovery_hint="For instance min_controls=1, max_controls=4.",
        )
    if omit_fraction is not None:
        omf = float(omit_fraction)
        if not -1 < omf < 1 or omf == 0:
            raise MethodIncompatibility(
                "full_match: omit_fraction must lie in (-1, 1) and not be 0.",
                recovery_hint="Use None to match every unit that can be.",
            )
        if (omf > 0 and mx < 1) or (omf < 0 and mn > 1):
            raise MethodIncompatibility(
                "full_match: a positive omit_fraction needs max_controls >= 1 "
                "and a negative one min_controls <= 1.",
                recovery_hint="Change the sign of omit_fraction or the limits.",
            )
    else:
        omf = None
    recovered = False
    used = omf
    sol: _Solution = None
    tried = False
    if mx * nrow >= ncol * (1.0 - (omf if omf is not None else 0.0)):
        sol, tried = _one(c, mn, mx, omf), True
    if sol is None and math.isfinite(mx) and mx >= 1:
        trial: _Solution
        if mn == 0 and omf is None:
            from .full import full_match_sets

            trial = full_match_sets(c)
        else:
            trial = _one(c, mn, math.inf, omf)
        n_ctrl = 0.0
        if trial is not None:
            st, sc, _ = trial
            for g in np.unique(st[st >= 0]):
                n_ctrl += min(float((sc == g).sum()), mx)
        if n_ctrl > 0:
            used = 1.0 - n_ctrl / ncol
            sol, recovered = _one(c, mn, mx, used), True
        elif not tried:
            sol = _one(c, mn, mx, omf)
    elif sol is None and not tried:
        sol = _one(c, mn, mx, omf)
    if sol is None:
        raise MethodIncompatibility(
            "full_match: no full matching meets min_controls="
            f"{min_controls!r} and max_controls={max_controls!r}.",
            recovery_hint="Relax the limits or the caliper, or set " "omit_fraction.",
            diagnostics={"n_treated": nrow, "n_control": ncol},
        )
    return sol[0], sol[1], sol[2], {"omit_fraction": used, "recovered": recovered}
