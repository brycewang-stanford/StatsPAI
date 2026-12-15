"""Cost, revenue and profit optima over a DEA technology: ``sp.dea_optimal``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..exceptions import AssumptionWarning, MethodIncompatibility
from ._dea_data import _peer_range, columns_of, quantities, scales, unit_labels
from ._dea_lp import check_rts, solve
from .dea import evaluate

__all__ = ["dea_optimal", "DEAOptimalResult"]

_OBJECTIVES = ("cost", "revenue", "profit")
_RTS = ("vrs", "crs", "drs", "irs", "fdh", "fdh+")


@dataclass
class DEAOptimalResult(ResultProtocolMixin):
    """Optimal quantities and the decomposition of :func:`dea_optimal`.

    Attributes
    ----------
    table : pd.DataFrame
        ``actual`` and ``optimal`` cost (revenue, profit) and the
        efficiencies, one row per unit.
    quantities : pd.DataFrame
        Optimal inputs and / or outputs.
    lambdas : pd.DataFrame
        Weights of the units that make the optimum.
    objective, rts : str

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x1": [2., 3., 6.], "x2": [5., 3., 2.],
    ...                    "y": [1., 1., 1.]})
    >>> res = sp.dea_optimal(df, ["x1", "x2"], "y", input_prices=[1.0, 2.0])
    >>> isinstance(res, sp.DEAOptimalResult)
    True
    """

    table: pd.DataFrame
    quantities: pd.DataFrame
    lambdas: pd.DataFrame
    objective: str
    rts: str

    _citation_keys = ("farrell1957measurement",)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per unit."""
        out = self.table.copy()
        out.insert(0, "unit", out.index)
        return out.reset_index(drop=True)

    def summary(self) -> str:
        t = self.table
        lines = [
            f"DEA {self.objective} optimum",
            "=" * 60,
            f"Technology : {self.rts}",
            f"Units      : {len(t)}",
            f"Total      : actual {t['actual'].sum():.6g}, "
            f"optimal {t['optimal'].sum():.6g}",
        ]
        for col in ("technical", "allocative", "overall"):
            if col in t:
                v = t[col].to_numpy(dtype=float)
                v = v[np.isfinite(v)]
                if v.size:
                    lines.append(
                        f"{col.capitalize():<11}: mean {v.mean():.4f}  "
                        f"min {v.min():.4f}  max {v.max():.4f}"
                    )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _prices(
    value: Any, goods: List[str], data: pd.DataFrame, name: str, fn: str
) -> np.ndarray:
    K = len(data)
    if value is None:
        raise MethodIncompatibility(
            f"{fn}: this objective needs {name}.",
            recovery_hint=f"Pass {name}= as columns of data or as numbers.",
        )
    if isinstance(value, dict):
        missing = [g for g in goods if g not in value]
        if missing:
            raise MethodIncompatibility(
                f"{fn}: {name} has no price for {missing}.",
                recovery_hint="Give every good a price.",
            )
        value = [value[g] for g in goods]
    if isinstance(value, str):
        value = [value]
    items: List[Any] = list(value) if not np.isscalar(value) else [value]
    if len(items) != len(goods):
        raise MethodIncompatibility(
            f"{fn}: {name} has {len(items)} prices for {len(goods)} goods.",
            recovery_hint=f"In the order {goods}.",
        )
    cols = [
        (
            quantities(data, [v], name, fn)[:, 0]
            if isinstance(v, str)
            else np.full(K, float(v))
        )
        for v in items
    ]
    out = np.column_stack(cols)
    if not np.all(np.isfinite(out)) or np.any(out < 0):
        raise MethodIncompatibility(
            f"{fn}: {name} must be finite and nonnegative.",
            recovery_hint="Check the price columns.",
        )
    return out


@records_call("dea_optimal")
def dea_optimal(
    data: pd.DataFrame,
    inputs: Union[str, Sequence[str]],
    outputs: Union[str, Sequence[str]],
    *,
    input_prices: Any = None,
    output_prices: Any = None,
    objective: Literal["cost", "revenue", "profit"] = "cost",
    rts: Literal["vrs", "crs", "drs", "irs", "fdh", "fdh+"] = "vrs",
    id: Optional[str] = None,
    peer_range: Any = 0.15,
) -> DEAOptimalResult:
    """Cheapest inputs, best-paid outputs or most profitable plan in a DEA technology.

    The gap between actual and minimal cost has two parts. Technical: the
    unit uses more of everything than needed. Allocative: at the prices it
    faces, its input mix is wrong. ``sp.dea`` sees only the first.

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit, quantities in levels.
    inputs : str or list of str
        Columns with the quantities used (nonnegative).
    outputs : str or list of str
        Columns with the quantities produced (nonnegative).
    input_prices : list, dict or str
        Prices in the order of ``inputs``: columns (each unit has its own
        prices) or numbers (common prices). A dict maps the good to either.
        Needed for cost and profit.
    output_prices : list, dict or str
        Prices in the order of ``outputs``, in the same forms. Needed for
        revenue and profit.
    objective : {"cost", "revenue", "profit"}, default "cost"
        ``"cost"``: the cheapest inputs that make the unit's outputs.
        ``"revenue"``: the best-paid outputs from its inputs. ``"profit"``:
        both free.
    rts : {"vrs", "crs", "drs", "irs", "fdh", "fdh+"}, default "vrs"
        Technology, as in :func:`dea`. Profit has no maximum under ``"crs"``
        and ``"irs"`` when some unit makes a profit; that is reported as
        infinite with a warning.
    id : str, optional
        Column with the names of the units.
    peer_range : float or (float, float), default 0.15
        Scales allowed by ``rts="fdh+"``.

    Returns
    -------
    DEAOptimalResult
        ``table`` has ``actual``, ``optimal`` and, for cost and revenue,
        ``technical``, ``allocative`` and ``overall`` efficiency, with
        ``overall = technical * allocative`` and all three at most 1. For
        profit it has ``gap`` (optimal minus actual) and ``overall =
        actual / optimal``.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"unit": list("ABCD"), "x1": [2., 3., 6., 6.],
    ...                    "x2": [5., 3., 2., 6.], "y": [1., 1., 1., 1.]})
    >>> res = sp.dea_optimal(df, ["x1", "x2"], "y", input_prices=[1.0, 2.0],
    ...                      id="unit")
    >>> res.table["optimal"].tolist()
    [9.0, 9.0, 9.0, 9.0]
    >>> res.table["overall"].round(3).tolist()
    [0.75, 1.0, 0.9, 0.5]
    >>> res.table["technical"].round(3).tolist()
    [1.0, 1.0, 1.0, 0.5]

    See Also
    --------
    dea : technical efficiency without prices.

    References
    ----------
    [@farrell1957measurement], [@bogetoft2011benchmarking].
    """
    fn = "sp.dea_optimal"
    rts_ = check_rts(rts, fn, _RTS)
    if objective not in _OBJECTIVES:
        raise MethodIncompatibility(
            f"{fn}: objective must be one of {_OBJECTIVES}; got {objective!r}.",
            recovery_hint="'cost' needs input_prices, 'revenue' output_prices.",
        )
    xs = columns_of(inputs, "inputs", fn)
    ys = columns_of(outputs, "outputs", fn)
    X = quantities(data, xs, "inputs", fn)
    Y = quantities(data, ys, "outputs", fn)
    labels = unit_labels(data, id, fn)
    K, m, n = X.shape[0], X.shape[1], Y.shape[1]
    w = (
        _prices(input_prices, xs, data, "input_prices", fn)
        if objective != "revenue"
        else np.zeros((K, m))
    )
    p = (
        _prices(output_prices, ys, data, "output_prices", fn)
        if objective != "cost"
        else np.zeros((K, n))
    )
    low, high = _peer_range(peer_range, fn) if rts_ == "fdh+" else (1.0, 1.0)
    cx, cy = scales(X), scales(Y)
    Xs, Ys = X / cx, Y / cy
    lam = np.zeros((K, K))
    best = np.full(K, np.nan)
    unbounded = 0
    for k in range(K):
        unit_cost = X @ w[k] - Y @ p[k]
        if rts_ in ("fdh", "fdh+"):
            value, j, s = _best_single(
                X, Y, X[k], Y[k], unit_cost, objective, low, high
            )
            lam[k, j] = s
            best[k] = value
            continue
        big = np.full(m, np.inf), np.full(n, -np.inf)
        bx = Xs[k] if objective == "revenue" else big[0]
        by = Ys[k] if objective == "cost" else big[1]
        keep_x, keep_y = np.isfinite(bx), np.isfinite(by)
        norm = max(float(np.abs(unit_cost).mean()), 1e-300)
        sol = solve(
            Xs[:, keep_x], Ys[:, keep_y], bx[keep_x], by[keep_y], rts_, unit_cost / norm
        )
        if sol.status == "unbounded":
            unbounded += 1
            best[k], lam[k] = -np.inf, np.nan
            continue
        best[k], lam[k] = float(unit_cost @ sol.lam), sol.lam
    if unbounded:
        warnings.warn(
            f"{fn}: profit has no maximum for {unbounded} unit(s): under "
            f"rts={rts_!r} a profitable unit can be scaled up without limit.",
            AssumptionWarning,
            stacklevel=3,
        )
    actual = np.sum(X * w, axis=1) - np.sum(Y * p, axis=1)
    table = pd.DataFrame(index=labels)
    with np.errstate(divide="ignore", invalid="ignore"):
        if objective == "cost":
            te = evaluate(X, Y, X, Y, rts_, "in", param=(low, high))["eff"]
            ce = best / actual
            table["actual"], table["optimal"] = actual, best
            table["technical"], table["allocative"], table["overall"] = te, ce / te, ce
            cols, Q = xs, lam @ X
        elif objective == "revenue":
            f = evaluate(X, Y, X, Y, rts_, "out", param=(low, high))["eff"]
            re = actual / best
            table["actual"], table["optimal"] = -actual, -best
            table["technical"], table["allocative"] = 1.0 / f, re * f
            table["overall"] = re
            cols, Q = ys, lam @ Y
        else:
            table["actual"], table["optimal"] = -actual, -best
            table["gap"] = actual - best
            share = np.where(np.isfinite(best) & (best < 0), actual / best, np.nan)
            table["overall"] = share
            cols, Q = xs + ys, np.hstack([lam @ X, lam @ Y])
    return DEAOptimalResult(
        table=table,
        quantities=pd.DataFrame(Q, index=labels, columns=cols),
        lambdas=pd.DataFrame(lam, index=labels, columns=labels),
        objective=objective,
        rts=rts_,
    )


def _best_single(
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    unit_cost: np.ndarray,
    objective: str,
    low: float,
    high: float,
) -> Any:
    """Cheapest single peer, scaled within ``[low, high]``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        need = np.where(y > 0, np.where(Y > 0, y / Y, np.inf), 0.0).max(axis=1)
        room = np.where(X > 0, x / np.where(X > 0, X, 1.0), np.inf).min(axis=1)
    lo = np.maximum(low, need) if objective == "cost" else np.full(len(X), low)
    hi = np.minimum(high, room) if objective == "revenue" else np.full(len(X), high)
    s = np.where(unit_cost >= 0, lo, hi)
    value = np.where(lo <= hi * (1 + 1e-12), s * unit_cost, np.inf)
    j = int(np.argmin(value))
    return float(value[j]), j, float(s[j])
