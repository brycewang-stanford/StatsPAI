"""Data envelopment analysis: ``sp.dea``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
)
from ._dea_data import _peer_range, columns_of, quantities, scales, unit_labels
from ._dea_lp import CONVEX, check_rts, enumerate_peers, graph_efficiency, solve

__all__ = ["dea", "DEAResult"]

_ORIENTATIONS = ("in", "out", "graph", "in-out", "additive")
_ALIASES = {"input": "in", "output": "out", "hyperbolic": "graph", "both": "in-out"}

RTSKind = Literal["vrs", "crs", "drs", "irs", "fdh", "fdh+", "add", "irs2"]


# --------------------------------------------------------------------- data


@dataclass
class DEAResult(ResultProtocolMixin):
    """Efficiencies, peers, slacks and shadow prices from :func:`dea`.

    Attributes
    ----------
    efficiency : pd.Series
        Score of each unit. Input and graph orientation: at most 1, the
        factor by which the inputs could be multiplied. Output orientation:
        at least 1, the factor by which the outputs could be multiplied.
        Directional: the number of direction vectors to the frontier.
        Additive: the sum of the slacks.
    table : pd.DataFrame
        ``efficiency``, ``status``, ``slack_sum``, ``n_peers`` and, with
        ``scale=True``, ``crs_efficiency``, ``scale_efficiency`` and
        ``returns``.
    lambdas : pd.DataFrame
        Intensity weights, evaluated units by reference units.
    slacks : pd.DataFrame or None
        Remaining input excess (``s_<input>``) and output shortfall
        (``s_<output>``) at the projected point.
    duals : pd.DataFrame or None
        Multipliers ``u_<input>``, ``v_<output>`` and ``gamma`` (of the
        restriction on the sum of the weights).
    targets : pd.DataFrame
        Frontier point each unit is compared with, slacks removed.
    rts, orientation : str
    superefficiency : bool

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [20., 40., 40., 60., 70., 50.],
    ...                    "y": [20., 30., 50., 40., 60., 20.]})
    >>> res = sp.dea(df, "x", "y")
    >>> isinstance(res, sp.DEAResult)
    True
    >>> res.peers().loc[res.peers()["unit"] == 5, "peer"].tolist()
    [0]
    """

    efficiency: pd.Series
    table: pd.DataFrame
    lambdas: pd.DataFrame
    slacks: Optional[pd.DataFrame]
    duals: Optional[pd.DataFrame]
    targets: pd.DataFrame
    rts: str
    orientation: str
    superefficiency: bool
    inputs: List[str]
    outputs: List[str]
    direction: Optional[pd.DataFrame] = None
    info: Dict[str, Any] = field(default_factory=dict)

    _citation_keys = ("charnes1978measuring", "banker1984some")

    def peers(self, min_weight: float = 1e-7) -> pd.DataFrame:
        """Long table of the peer weights above ``min_weight``."""
        L = self.lambdas.to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            i, j = np.nonzero(L > min_weight)
        return pd.DataFrame(
            {
                "unit": self.lambdas.index.to_numpy()[i],
                "peer": self.lambdas.columns.to_numpy()[j],
                "weight": L[i, j],
            }
        )

    def peer_counts(self, min_weight: float = 1e-7) -> pd.Series:
        """Number of units each reference unit is a peer for."""
        with np.errstate(invalid="ignore"):
            hit = self.lambdas.to_numpy(dtype=float) > min_weight
        out = pd.Series(hit.sum(axis=0), index=self.lambdas.columns, name="n_units")
        return out[out > 0].sort_values(ascending=False)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per unit."""
        out = self.table.copy()
        out.insert(0, "unit", out.index)
        return out.reset_index(drop=True)

    def summary(self) -> str:
        eff = self.efficiency.to_numpy(dtype=float)
        fin = eff[np.isfinite(eff)]
        title = "Data envelopment analysis"
        if self.superefficiency:
            title += " (super-efficiency)"
        lines = [
            title,
            "=" * 60,
            f"Technology   : {self.rts}",
            f"Orientation  : {self.orientation}"
            + (" (directional)" if self.direction is not None else ""),
            f"Inputs       : {', '.join(self.inputs)}",
            f"Outputs      : {', '.join(self.outputs)}",
            f"Units        : {len(eff)} against {self.lambdas.shape[1]}",
        ]
        if fin.size:
            best = 0.0 if self._additive else 1.0
            on = int(np.sum(np.abs(fin - best) < 1e-6))
            lines += [
                f"On frontier  : {on} (efficiency {best:g})",
                "",
                "Efficiency   : "
                f"min {fin.min():.4f}  mean {fin.mean():.4f}  "
                f"median {np.median(fin):.4f}  max {fin.max():.4f}",
            ]
        bad = int(np.sum(~np.isfinite(eff)))
        if bad:
            lines.append(f"Infeasible   : {bad}")
        if self.slacks is not None and not self._additive:
            lines.append(
                f"With slack   : {int((self.table['slack_sum'] > 1e-6).sum())}"
            )
        top = self.peer_counts().head(5)
        if len(top):
            lines.append(
                "Peers of most: " + ", ".join(f"{k} ({v})" for k, v in top.items())
            )
        return "\n".join(lines)

    @property
    def _additive(self) -> bool:
        return self.orientation == "additive" or self.direction is not None

    def __repr__(self) -> str:
        return self.summary()


# --------------------------------------------------------------- the engine


def _directions(
    direction: Any,
    orientation: str,
    X0: np.ndarray,
    Y0: np.ndarray,
    inputs: List[str],
    outputs: List[str],
    data: pd.DataFrame,
    fn: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Direction matrices ``(dx, dy)`` for every evaluated unit."""
    K, m, n = X0.shape[0], X0.shape[1], Y0.shape[1]
    names = (inputs if orientation in ("in", "in-out") else []) + (
        outputs if orientation in ("out", "in-out") else []
    )
    if isinstance(direction, dict):
        unknown = [k for k in direction if k not in names]
        if unknown:
            raise MethodIncompatibility(
                f"{fn}: direction names {unknown}, which orientation={orientation!r} "
                "does not move.",
                recovery_hint=f"Use keys from {names}.",
            )
        cols = []
        for nm in names:
            v = direction.get(nm, 0.0)
            cols.append(
                quantities(data, [v], "direction", fn)[:, 0]
                if isinstance(v, str)
                else np.full(K, float(v))
            )
        D = np.column_stack(cols)
    else:
        arr = np.asarray(direction, dtype=float)
        if arr.ndim == 0:
            D = np.full((K, len(names)), float(arr))
        elif arr.ndim == 1 and arr.size == len(names):
            D = np.tile(arr, (K, 1))
        elif arr.shape == (K, len(names)):
            D = arr
        else:
            raise MethodIncompatibility(
                f"{fn}: direction has shape {arr.shape}; expected a number, "
                f"{len(names)} numbers, or a {K} x {len(names)} array.",
                recovery_hint="Or a dict such as {'labour': 1.0}.",
            )
    if not np.all(np.isfinite(D)) or np.any(D < 0) or np.any(D.sum(axis=1) <= 0):
        raise MethodIncompatibility(
            f"{fn}: each direction needs nonnegative numbers, not all zero.",
            recovery_hint="The direction points to fewer inputs and more outputs.",
        )
    dx, dy = np.zeros((K, m)), np.zeros((K, n))
    if orientation == "in":
        dx = D
    elif orientation == "out":
        dy = D
    else:
        dx, dy = D[:, :m], D[:, m:]
    return dx, dy


def _potential(
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    rts: str,
    orientation: str,
    low: float,
    high: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Multi-directional analysis: the saving possible in each good alone."""
    m, n = x.size, y.size
    dx, dy = np.zeros(m), np.zeros(n)
    zero = np.zeros(X.shape[0])
    for side, size in (("in", m), ("out", n)):
        if orientation not in (side, "in-out"):
            continue
        for i in range(size):
            ux, uy = np.zeros(m), np.zeros(n)
            (ux if side == "in" else uy)[i] = 1.0
            if rts in ("fdh", "fdh+"):
                val, _, stat = enumerate_peers(X, Y, x, y, "dir", low, high, ux, uy)
            else:
                sol = solve(X, Y, x, y, rts, zero, a=ux, c=uy, e_cost=-1.0)
                val, stat = sol.value, sol.status
            if stat == "optimal":
                (dx if side == "in" else dy)[i] = max(val, 0.0)
    return dx, dy


def evaluate(
    X: np.ndarray,
    Y: np.ndarray,
    X0: np.ndarray,
    Y0: np.ndarray,
    rts: str,
    orientation: str,
    param: Tuple[float, float] = (1.0, 1.0),
    own: Optional[np.ndarray] = None,
    direction: Optional[Any] = None,
    slacks: bool = False,
) -> Dict[str, Any]:
    """Score ``(X0, Y0)`` against the technology of ``(X, Y)``.

    ``own[k]`` is the row of unit ``k`` in ``X`` to leave out (super-
    efficiency), or -1. ``direction`` is ``None``, ``"mea"`` or ``(dx, dy)``.
    """
    sx, sy = scales(X), scales(Y)
    Xs, Ys, X0s, Y0s = X / sx, Y / sy, X0 / sx, Y0 / sy
    K0, K, m, n = X0.shape[0], X.shape[0], X.shape[1], Y.shape[1]
    low, high = param if rts == "fdh+" else (1.0, 1.0)
    single = rts in ("fdh", "fdh+")
    eff = np.full(K0, np.nan)
    lam = np.zeros((K0, K))
    U = np.full((K0, m), np.nan)
    V = np.full((K0, n), np.nan)
    gam = np.full(K0, np.nan)
    SX, SY = np.zeros((K0, m)), np.zeros((K0, n))
    DX, DY = np.zeros((K0, m)), np.zeros((K0, n))
    status = np.empty(K0, dtype=object)
    for k in range(K0):
        use = np.ones(K, dtype=bool)
        if own is not None and own[k] >= 0:
            use[own[k]] = False
        A, B = Xs[use], Ys[use]
        x, y = X0s[k], Y0s[k]
        zero = np.zeros(A.shape[0])
        dx = dy = None
        if direction is not None:
            if isinstance(direction, str):
                dx, dy = _potential(A, B, x, y, rts, orientation, low, high)
                DX[k], DY[k] = dx * sx, dy * sy
                if dx.sum() + dy.sum() <= 1e-12:
                    # no good can be improved alone: the unit is on the frontier
                    # and any direction gives zero
                    dx = x if orientation != "out" else np.zeros(m)
                    dy = y if orientation != "in" else np.zeros(n)
            else:
                dx, dy = direction[0][k] / sx, direction[1][k] / sy
                DX[k], DY[k] = direction[0][k], direction[1][k]
        kind = "dir" if direction is not None else orientation
        if orientation == "additive":
            eff[k], stat, w = 0.0, "optimal", None
            px, py = x, y
        elif single:
            value, w, stat = enumerate_peers(A, B, x, y, kind, low, high, dx, dy)
            eff[k] = value
        else:
            if kind == "in":
                sol = solve(A, B, np.zeros(m), y, rts, zero, a=-x, e_cost=1.0)
            elif kind == "out":
                sol = solve(A, B, x, np.zeros(n), rts, zero, c=y, e_cost=-1.0)
            elif kind == "graph":
                sol = graph_efficiency(A, B, x, y, rts)
            else:
                sol = solve(A, B, x, y, rts, zero, a=dx, c=dy, e_cost=-1.0, e_free=True)
            eff[k], w, stat = sol.value, sol.lam, sol.status
            if stat == "optimal" and kind != "graph":
                U[k], V[k], gam[k] = sol.u / sx, sol.v / sy, sol.gamma
        status[k] = stat
        if stat != "optimal":
            lam[k] = np.nan
            SX[k] = SY[k] = np.nan
            eff[k] = {"in": np.inf, "graph": np.inf}.get(kind, -np.inf)
            if stat == "unbounded":
                eff[k] = np.inf
            continue
        if orientation != "additive":
            px, py = _project(x, y, eff[k], kind, dx, dy)
        if slacks or orientation == "additive":
            w, ex, ey = _phase_two(A, B, px, py, rts, sx, sy, w, low, high)
            SX[k], SY[k] = ex * sx, ey * sy
            if orientation == "additive":
                eff[k] = float(SX[k].sum() + SY[k].sum())
                if w is None:
                    status[k], eff[k] = "infeasible", np.nan
                    lam[k] = np.nan
                    continue
        lam[k, use] = w
    return {
        "eff": eff,
        "lam": lam,
        "u": U,
        "v": V,
        "gamma": gam,
        "sx": SX,
        "sy": SY,
        "dx": DX,
        "dy": DY,
        "status": status,
    }


def _project(
    x: np.ndarray,
    y: np.ndarray,
    e: float,
    kind: str,
    dx: Optional[np.ndarray],
    dy: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    if kind == "in":
        return e * x, y
    if kind == "out":
        return x, e * y
    if kind == "graph":
        return e * x, y / e
    assert dx is not None and dy is not None
    return x - e * dx, y + e * dy


def _phase_two(
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    rts: str,
    sx: np.ndarray,
    sy: np.ndarray,
    lam: Optional[np.ndarray],
    low: float,
    high: float,
) -> Tuple[Any, np.ndarray, np.ndarray]:
    """Largest sum of slacks (in the units of the data) at a projected point."""
    tol = 1e-9
    if rts in ("fdh", "fdh+"):
        best, choice = -np.inf, None
        for j in range(X.shape[0]):
            for s in _scale_range(X[j], Y[j], x, y, low, high, tol):
                val = float((x - s * X[j]) @ sx + (s * Y[j] - y) @ sy)
                if val > best + 1e-12:
                    best, choice = val, (j, s)
        if choice is None:
            if lam is None:
                return None, np.full(x.size, np.nan), np.full(y.size, np.nan)
        else:
            lam = np.zeros(X.shape[0])
            lam[choice[0]] = choice[1]
    else:
        # maximise the sum of x - X'l and Y'l - y
        obj = X @ sx - Y @ sy
        for slackness in (0.0, tol, 1e-7):
            sol = solve(
                X, Y, x + slackness * np.abs(x), y - slackness * np.abs(y), rts, obj
            )
            if sol.status == "optimal":
                break
        if sol.status == "optimal":
            lam = sol.lam
        elif lam is None:
            return None, np.full(x.size, np.nan), np.full(y.size, np.nan)
    ex = np.maximum(x - X.T @ lam, 0.0)
    ey = np.maximum(Y.T @ lam - y, 0.0)
    ex[ex < tol * np.maximum(1.0, x)] = 0.0
    ey[ey < tol * np.maximum(1.0, y)] = 0.0
    return lam, ex, ey


def _scale_range(
    xj: np.ndarray,
    yj: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    low: float,
    high: float,
    tol: float,
) -> List[float]:
    """End points of the scales at which peer ``j`` dominates ``(x, y)``."""
    lo, hi = low, high
    for q, need in zip(yj, y):
        if need > tol:
            lo = max(lo, need / q) if q > 0 else np.inf
    for q, room in zip(xj, x):
        if q > 0:
            hi = min(hi, room / q)
    if lo > hi + tol * max(1.0, abs(hi)):
        return []
    return [lo] if lo == hi else [lo, max(lo, hi)]


# ----------------------------------------------------------------- public API


@records_call("dea")
def dea(
    data: pd.DataFrame,
    inputs: Union[str, Sequence[str]],
    outputs: Union[str, Sequence[str]],
    *,
    rts: RTSKind = "vrs",
    orientation: Literal["in", "out", "graph", "in-out", "additive"] = "in",
    superefficiency: bool = False,
    direction: Any = None,
    slacks: bool = True,
    scale: bool = False,
    reference: Optional[Union[str, pd.Series, np.ndarray, pd.DataFrame]] = None,
    id: Optional[str] = None,
    peer_range: Union[float, Tuple[float, float]] = 0.15,
) -> DEAResult:
    """Data envelopment analysis: efficiency against the best observed practice.

    Each unit is compared with the units, or the mixtures of units, that use
    no more of any input and produce no less of any output. No functional
    form and no distribution is assumed; all distance from the frontier
    counts as inefficiency, so errors in the data of the best units move the
    frontier (``sp.frontier`` and ``sp.stoned`` separate noise).

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit, quantities in levels.
    inputs : str or list of str
        Columns with the quantities used (nonnegative).
    outputs : str or list of str
        Columns with the quantities produced (nonnegative).
    rts : {"vrs", "crs", "drs", "irs", "fdh", "fdh+", "add", "irs2"}, default "vrs"
        Technology. ``"vrs"``: variable returns to scale (BCC). ``"crs"``:
        constant returns (CCR). ``"drs"`` / ``"irs"``: decreasing /
        increasing returns, units can be scaled down / up. ``"fdh"``: free
        disposal hull, only observed units and no mixtures. ``"fdh+"``: as
        ``"fdh"`` but a peer can be rescaled within ``peer_range``.
        ``"add"``: sums of whole units (replication). ``"irs2"``: sums of
        units, each scaled up or not used.
    orientation : {"in", "out", "graph", "in-out", "additive"}, default "in"
        ``"in"``: Farrell input efficiency, the smallest share ``E <= 1`` of
        all inputs that still makes the outputs. ``"out"``: the largest
        expansion ``F >= 1`` of all outputs (many programs report ``1 /
        F``). ``"graph"``: hyperbolic, the smallest ``G`` with ``(G x, y /
        G)`` feasible. ``"in-out"``: needs ``direction``. ``"additive"``:
        the largest sum of input excesses and output shortfalls, which
        depends on the units of measurement.
    superefficiency : bool, default False
        Compare each unit with the others only (Andersen and Petersen).
        Units on the frontier then get a score above 1 (``"in"``) or below 1
        (``"out"``) that ranks them. With ``rts="vrs"`` some have no
        comparison at all: their score is infinite and a warning is given.
    direction : optional
        Directional efficiency: how many times the direction vector can be
        subtracted from the inputs and added to the outputs that
        ``orientation`` names. A number (the same for each good), one number
        per good, a K-row array, a dict of good to number or column, or
        ``"mea"``: the saving possible in each good alone
        (multi-directional analysis).
    slacks : bool, default True
        Second stage: the largest sum of the input excess and output
        shortfall left after the proportional change. The sum is in the
        units of the data.
    scale : bool, default False
        Add scale efficiency (the ``"crs"`` score over the ``"vrs"`` score)
        and the returns to scale at the unit (``"crs"``, ``"irs"``,
        ``"drs"``). Needs ``rts="vrs"`` and orientation ``"in"`` or
        ``"out"``.
    reference : optional
        Units that define the frontier: a boolean column, a boolean array,
        or another DataFrame with the same columns. Default: all rows.
    id : str, optional
        Column with the names of the units. Default: the index.
    peer_range : float or (float, float), default 0.15
        ``rts="fdh+"``: ``d`` for scales in ``[1 - d, 1 + d]``, or the two
        ends.

    Returns
    -------
    DEAResult
        ``efficiency``, ``table``, ``lambdas``, ``slacks``, ``duals``,
        ``targets``, and the methods ``peers()``, ``peer_counts()``,
        ``summary()``, ``tidy()``.

    Notes
    -----
    The weights, slacks and multipliers of a unit need not be unique when
    several solutions give the same score; only the score is. The scores
    are estimates from a sample and favour the units: ``sp.dea_boot`` gives
    the bias and confidence intervals.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"unit": list("ABCDEF"),
    ...                    "x": [20., 40., 40., 60., 70., 50.],
    ...                    "y": [20., 30., 50., 40., 60., 20.]})
    >>> res = sp.dea(df, "x", "y", rts="vrs", orientation="in", id="unit")
    >>> res.efficiency.round(4).tolist()
    [1.0, 0.6667, 1.0, 0.5556, 1.0, 0.4]
    >>> sp.dea(df, "x", "y", rts="crs", id="unit").efficiency.round(4).tolist()
    [0.8, 0.6, 1.0, 0.5333, 0.6857, 0.32]

    See Also
    --------
    dea_boot : bias correction and confidence intervals.
    dea_optimal : cost, revenue and profit efficiency with prices.
    malmquist : productivity change of a panel (``method="dea"``).
    frontier : stochastic frontier.

    References
    ----------
    [@charnes1978measuring], [@banker1984some], [@andersen1993procedure],
    [@farrell1957measurement], [@deprins1984measuring],
    [@chambers1998profit], [@bogetoft2011benchmarking].
    """
    fn = "sp.dea"
    rts_ = check_rts(rts, fn)
    orientation = str(orientation).lower()  # type: ignore[assignment]
    ori = _ALIASES.get(orientation, orientation)
    if ori not in _ORIENTATIONS:
        raise MethodIncompatibility(
            f"{fn}: orientation must be one of {_ORIENTATIONS}; got {orientation!r}.",
            recovery_hint="'in' shrinks inputs, 'out' expands outputs.",
        )
    if ori == "in-out" and direction is None:
        raise MethodIncompatibility(
            f"{fn}: orientation='in-out' needs a direction.",
            recovery_hint="Pass direction=, or orientation='graph' for one "
            "proportional change of inputs and outputs.",
        )
    if direction is not None and ori in ("graph", "additive"):
        raise MethodIncompatibility(
            f"{fn}: direction= does not combine with orientation={ori!r}.",
            recovery_hint="Use orientation='in', 'out' or 'in-out'.",
        )
    if rts_ in ("add", "irs2") and (ori == "graph" or superefficiency):
        raise MethodIncompatibility(
            f"{fn}: rts={rts_!r} supports neither orientation='graph' nor "
            "superefficiency=True.",
            recovery_hint="Use rts='vrs', 'crs', 'drs', 'irs', 'fdh' or 'fdh+'.",
        )
    if superefficiency and ori == "additive":
        raise MethodIncompatibility(
            f"{fn}: superefficiency=True does not combine with "
            "orientation='additive'.",
            recovery_hint="Use orientation='in' or 'out'.",
        )
    if scale and (rts_ != "vrs" or ori not in ("in", "out") or direction is not None):
        raise MethodIncompatibility(
            f"{fn}: scale=True needs rts='vrs' and a proportional orientation.",
            recovery_hint="Use rts='vrs' with orientation='in' or 'out'.",
        )
    xs = columns_of(inputs, "inputs", fn)
    ys = columns_of(outputs, "outputs", fn)
    if set(xs) & set(ys):
        raise MethodIncompatibility(
            f"{fn}: {sorted(set(xs) & set(ys))} are both input and output.",
            recovery_hint="A column is either used or produced.",
        )
    X0 = quantities(data, xs, "inputs", fn)
    Y0 = quantities(data, ys, "outputs", fn)
    labels = unit_labels(data, id, fn)
    if ori == "in" and direction is None and np.any(X0.sum(axis=1) <= 0):
        raise MethodIncompatibility(
            f"{fn}: a unit has no input at all.", recovery_hint="Drop it."
        )
    if ori in ("out", "graph") and direction is None and np.any(Y0.sum(axis=1) <= 0):
        raise MethodIncompatibility(
            f"{fn}: a unit has no output, so its expansion is not defined.",
            recovery_hint="Use orientation='in', or drop the unit.",
        )
    X, Y, ref_labels, own = _reference(
        reference, data, xs, ys, X0, Y0, labels, id, superefficiency, fn
    )
    if X.shape[0] - int(superefficiency) < 1:
        raise DataInsufficient(
            f"{fn}: no unit left to define the technology.",
            recovery_hint="Pass more units.",
        )
    lo_hi = _peer_range(peer_range, fn)
    direct: Any = None
    if direction is not None:
        if isinstance(direction, str):
            if direction.lower() != "mea":
                raise MethodIncompatibility(
                    f"{fn}: direction={direction!r} is not known.",
                    recovery_hint="Use numbers, a dict, or 'mea'.",
                )
            direct = "mea"
        else:
            direct = _directions(direction, ori, X0, Y0, xs, ys, data, fn)
    sol = evaluate(
        X,
        Y,
        X0,
        Y0,
        rts_,
        ori,
        param=lo_hi,
        own=own,
        direction=direct,
        slacks=slacks,
    )
    eff = pd.Series(sol["eff"], index=labels, name="efficiency")
    n_bad = int(np.sum(sol["status"] != "optimal"))
    if n_bad:
        warnings.warn(
            f"{fn}: {n_bad} unit(s) have no feasible comparison in this technology; "
            "their score is infinite (status 'infeasible').",
            AssumptionWarning,
            stacklevel=3,
        )
    lam = pd.DataFrame(sol["lam"], index=labels, columns=ref_labels)
    table = pd.DataFrame({"efficiency": eff, "status": sol["status"]}, index=labels)
    slack_frame = None
    if slacks or ori == "additive":
        S = np.hstack([sol["sx"], sol["sy"]])
        slack_frame = pd.DataFrame(S, index=labels, columns=[f"s_{c}" for c in xs + ys])
        table["slack_sum"] = S.sum(axis=1)
    with np.errstate(invalid="ignore"):
        table["n_peers"] = (sol["lam"] > 1e-7).sum(axis=1)
    if scale:
        _add_scale(table, X, Y, X0, Y0, ori, own)
    duals = None
    if rts_ in CONVEX and ori not in ("graph", "additive"):
        duals = pd.DataFrame(
            np.column_stack([sol["u"], sol["v"], sol["gamma"]]),
            index=labels,
            columns=[f"u_{c}" for c in xs] + [f"v_{c}" for c in ys] + ["gamma"],
        )
    d_frame = None
    if direction is not None:
        d_frame = pd.DataFrame(
            np.hstack([sol["dx"], sol["dy"]]), index=labels, columns=xs + ys
        )
    L = sol["lam"]
    targets = pd.DataFrame(np.hstack([L @ X, L @ Y]), index=labels, columns=xs + ys)
    return DEAResult(
        efficiency=eff,
        table=table,
        lambdas=lam,
        slacks=slack_frame,
        duals=duals,
        targets=targets,
        rts=rts_,
        orientation=ori,
        superefficiency=bool(superefficiency),
        inputs=xs,
        outputs=ys,
        direction=d_frame,
        info={"peer_range": lo_hi if rts_ == "fdh+" else None},
    )


def _reference(
    reference: Any,
    data: pd.DataFrame,
    xs: List[str],
    ys: List[str],
    X0: np.ndarray,
    Y0: np.ndarray,
    labels: pd.Index,
    id: Optional[str],
    superefficiency: bool,
    fn: str,
) -> Tuple[np.ndarray, np.ndarray, pd.Index, Optional[np.ndarray]]:
    K = X0.shape[0]
    if isinstance(reference, pd.DataFrame):
        own = np.full(K, -1) if superefficiency else None
        return (
            quantities(reference, xs, "reference inputs", fn),
            quantities(reference, ys, "reference outputs", fn),
            unit_labels(reference, id, fn),
            own,
        )
    if reference is None:
        mask = np.ones(K, dtype=bool)
    else:
        if isinstance(reference, str):
            if reference not in data.columns:
                raise ColumnNotFound.from_missing(
                    [reference], list(data.columns), context=fn
                )
            reference = data[reference]
        arr = np.asarray(reference)
        if arr.shape != (K,) or not np.isin(arr, (0, 1, False, True)).all():
            raise MethodIncompatibility(
                f"{fn}: reference must be boolean with one value per row, or a "
                "DataFrame.",
                recovery_hint="reference=data['year'] == 2000",
            )
        mask = arr.astype(bool)
        if not mask.any():
            raise DataInsufficient(
                f"{fn}: reference selects no unit.", recovery_hint="Check the mask."
            )
    own = None
    if superefficiency:
        own = np.where(mask, np.cumsum(mask) - 1, -1)
    return X0[mask], Y0[mask], labels[mask], own


def _add_scale(
    table: pd.DataFrame,
    X: np.ndarray,
    Y: np.ndarray,
    X0: np.ndarray,
    Y0: np.ndarray,
    ori: str,
    own: Optional[np.ndarray],
) -> None:
    crs = evaluate(X, Y, X0, Y0, "crs", ori, own=own)["eff"]
    drs = evaluate(X, Y, X0, Y0, "drs", ori, own=own)["eff"]
    vrs = table["efficiency"].to_numpy(dtype=float)
    table["crs_efficiency"] = crs
    with np.errstate(invalid="ignore", divide="ignore"):
        table["scale_efficiency"] = crs / vrs if ori == "in" else vrs / crs
        same = np.abs(crs - vrs) <= 1e-7 * np.abs(vrs)
        as_drs = np.abs(drs - vrs) <= 1e-7 * np.abs(vrs)
    table["returns"] = np.where(same, "crs", np.where(as_drs, "drs", "irs"))
