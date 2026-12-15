"""Threshold search and regime regressions of ``sp.tar``."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._nlts_common import lag_matrix
from ._tar_core import candidate_cuts, nested_rss

#: each regime keeps at least this many residual degrees of freedom
MIN_DF = 5


def constants(constant: Any) -> Tuple[bool, bool]:
    if isinstance(constant, (bool, np.bool_)):
        return bool(constant), bool(constant)
    try:
        c1, c2 = constant
        if all(isinstance(c, (bool, np.bool_)) for c in (c1, c2)):
            return bool(c1), bool(c2)
    except (TypeError, ValueError):
        pass
    raise MethodIncompatibility(
        f"tar: constant must be True, False or a pair of them, got {constant!r}.",
        recovery_hint="constant=(False, True) drops the low regime's constant.",
    )


def _criteria(
    rss: np.ndarray, n: np.ndarray, const: bool, select: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Smallest ``n ln(rss / n) + 2 k`` over the admissible orders and the
    order that attains it, at every threshold. ``rss`` has one column per
    number of regressors."""
    k_all = np.arange(rss.shape[1])
    lags = k_all - int(const)
    keep = lags >= 0 if select else k_all == rss.shape[1] - 1
    tiny = np.finfo(float).tiny
    with np.errstate(divide="ignore"):
        val = n[:, None] * np.log(np.maximum(rss[:, keep], tiny) / n[:, None])
    val = val + 2.0 * k_all[keep]
    best = np.argmin(val, axis=1)
    return val[np.arange(n.size), best], lags[keep][best]


def search_threshold(
    y: np.ndarray,
    z: np.ndarray,
    p: Tuple[int, int],
    delay: int,
    start: int,
    const: Tuple[bool, bool],
    trim: Tuple[float, float],
    method: str,
    select: bool,
) -> Dict[str, Any]:
    """Best threshold for one delay on the sample ``t = start .. n-1``."""
    n = y.size
    Y = y[start:]
    zt = z[start - delay : n - delay]
    order = np.argsort(zt, kind="stable")
    zs, Ys = zt[order], Y[order]
    X = []
    for c, pj in zip(const, p):
        lags = lag_matrix(y, pj, start)
        X.append(np.column_stack([np.ones(Y.size), lags]) if c else lags)
    cuts = candidate_cuts(zs, *trim, X[0].shape[1] + MIN_DF, X[1].shape[1] + MIN_DF)
    if cuts.size == 0:
        raise DataInsufficient(
            f"tar: no candidate threshold leaves enough of the {Y.size} "
            "observations in both regimes.",
            recovery_hint="Lower the orders or trim, or use a longer series.",
            diagnostics={"n_used": int(Y.size), "orders": list(p)},
        )
    low = nested_rss(X[0][order], Ys, cuts)
    high = nested_rss(X[1][order][::-1], Ys[::-1], Y.size - cuts)
    nl, nh = cuts.astype(float), (Y.size - cuts).astype(float)
    if method == "cls":
        crit = low[:, -1] + high[:, -1]
        k1, k2 = np.full(cuts.size, p[0]), np.full(cuts.size, p[1])
    else:
        a1, k1 = _criteria(low, nl, const[0], select)
        a2, k2 = _criteria(high, nh, const[1], select)
        crit = a1 + a2
    i = int(np.argmin(crit))
    return {
        "threshold": float(zs[cuts[i] - 1]),
        "orders": (int(k1[i]), int(k2[i])),
        "crit": float(crit[i]),
        "grid": pd.DataFrame(
            {"threshold": zs[cuts - 1], "criterion": crit, "n_low": cuts}
        ),
    }


def regime_fit(
    y: np.ndarray, rows: np.ndarray, start: int, order: int, const: bool
) -> Dict[str, Any]:
    X = lag_matrix(y, order, start)
    if const:
        X = np.column_stack([np.ones(X.shape[0]), X])
    names = (["_cons"] if const else []) + [f"L{j}" for j in range(1, order + 1)]
    Xr, yr = X[rows], y[start:][rows]
    nobs, k = Xr.shape
    if nobs <= k:
        raise DataInsufficient(
            f"tar: {nobs} observations in one regime for {k} coefficients.",
            recovery_hint="Move the threshold or lower the orders.",
        )
    if k:
        Q, R = np.linalg.qr(Xr)
        d = np.abs(np.diag(R))
        if d.min() <= 1e-10 * d.max():
            raise MethodIncompatibility(
                "tar: the lags are collinear within one regime.",
                recovery_hint="Lower the order of that regime or drop its constant.",
            )
        b = np.linalg.solve(R, Q.T @ yr)
        Rinv = np.linalg.inv(R)
        xtxi = Rinv @ Rinv.T
    else:
        b, xtxi = np.zeros(0), np.zeros((0, 0))
    res = yr - Xr @ b
    rss = float(res @ res)
    s2 = rss / (nobs - k)
    return {
        "names": names,
        "b": b,
        "se": np.sqrt(s2 * np.diag(xtxi)),
        "rss": rss,
        "s2": s2,
        "n": nobs,
        "res": res,
        "fit": yr - res,
    }


def orders_at(
    y: np.ndarray,
    z: np.ndarray,
    p: Tuple[int, int],
    d: int,
    start: int,
    const: Tuple[bool, bool],
    r: float,
    select: bool,
) -> Tuple[int, int]:
    """Orders at a given threshold (by AIC when ``select``)."""
    low = z[start - d : y.size - d] <= r
    out: List[int] = []
    for rows, pj, c in ((low, p[0], const[0]), (~low, p[1], const[1])):
        nobs = int(rows.sum())
        if nobs < pj + int(c) + 1:
            raise DataInsufficient(
                f"tar: threshold={r:g} leaves {nobs} observations in one regime.",
                recovery_hint="Move the threshold inside the range of the data.",
            )
        if not select:
            out.append(pj)
            continue
        X = lag_matrix(y, pj, start)
        if c:
            X = np.column_stack([np.ones(X.shape[0]), X])
        rss = nested_rss(X[rows], y[start:][rows], np.array([nobs]))
        out.append(int(_criteria(rss, np.array([float(nobs)]), c, True)[1][0]))
    return out[0], out[1]
