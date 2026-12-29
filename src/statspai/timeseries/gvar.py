"""Global vector autoregression: unit models with foreign variables, stacked
into one system."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._gvar_result import GVARResult

__all__ = ["gvar", "GVARResult"]

_WHO = "sp.gvar"


class UnitSpec(NamedTuple):
    """One unit's equations, in positions of the global vector."""

    unit: Any
    own: np.ndarray  # positions of its variables
    link: np.ndarray  # (n_star, n): foreign variables from the global vector
    star: List[str]
    p: int
    q: int


class Estimates(NamedTuple):
    """Least squares of all units and the stacked system."""

    coefs: List[np.ndarray]  # per unit (n_reg, k_i)
    bread: List[np.ndarray]
    resid: np.ndarray  # (T_e, n)
    G0: np.ndarray
    G: np.ndarray  # (L, n, n)
    const: np.ndarray
    slope: np.ndarray


def unit_design(X: np.ndarray, s: UnitSpec, L: int, trend: str) -> np.ndarray:
    """Regressors of one unit on rows ``L .. T - 1``: own lags, foreign
    variables at lags ``0 .. q``, then the deterministic terms."""
    T = X.shape[0]
    parts = [X[L - j : T - j][:, s.own] for j in range(1, s.p + 1)]
    if s.link.shape[0]:
        star = X @ s.link.T
        parts += [star[L - j : T - j] for j in range(s.q + 1)]
    if trend != "n":
        parts.append(np.ones((T - L, 1)))
    if trend == "ct":
        parts.append(np.arange(1.0, T - L + 1.0)[:, None])
    return np.hstack(parts)


def estimate(X: np.ndarray, specs: List[UnitSpec], L: int, trend: str) -> Estimates:
    n = X.shape[1]
    G0, G = np.eye(n), np.zeros((L, n, n))
    const, slope = np.zeros(n), np.zeros(n)
    resid = np.empty((X.shape[0] - L, n))
    coefs, bread = [], []
    for s in specs:
        D = unit_design(X, s, L, trend)
        Q, R = np.linalg.qr(D)
        Ri = np.linalg.inv(R)
        Y = X[L:][:, s.own]
        B = Ri @ (Q.T @ Y)
        resid[:, s.own] = Y - D @ B
        coefs.append(B)
        bread.append(Ri @ Ri.T)
        k, ks = s.own.size, s.link.shape[0]
        for j in range(s.p):
            G[j][np.ix_(s.own, s.own)] += B[j * k : (j + 1) * k].T
        at = s.p * k
        if ks:
            for j in range(s.q + 1):
                block = B[at : at + ks].T @ s.link
                if j == 0:
                    G0[s.own] -= block
                else:
                    G[j - 1][s.own] += block
                at += ks
        if trend != "n":
            const[s.own] = B[at]
        if trend == "ct":
            slope[s.own] = B[at + 1]
    return Estimates(coefs, bread, resid, G0, G, const, slope)


def _weights(weights: Any, units: List[Any]) -> np.ndarray:
    if not isinstance(weights, pd.DataFrame):
        raise MethodIncompatibility(
            f"{_WHO}: weights must be a DataFrame, got {type(weights).__name__}.",
            recovery_hint="Index and columns are the units; row i holds the "
            "weights that build the foreign variables of unit i.",
        )
    absent = [u for u in units if u not in weights.index or u not in weights.columns]
    if absent:
        raise MethodIncompatibility(
            f"{_WHO}: weights has no row or column for unit(s) {absent[:5]}.",
            recovery_hint="Use the unit labels of the data.",
        )
    W = weights.loc[units, units].to_numpy(dtype=float)
    if not np.isfinite(W).all() or (W < 0).any():
        raise MethodIncompatibility(
            f"{_WHO}: weights must be non-negative numbers.",
            recovery_hint="Use trade shares or similar.",
        )
    if np.abs(np.diag(W)).max() > 0:
        raise MethodIncompatibility(
            f"{_WHO}: a unit has a weight on itself.",
            recovery_hint="Set the diagonal of weights to zero.",
        )
    if (W.sum(axis=1) <= 0).any():
        raise MethodIncompatibility(
            f"{_WHO}: a row of weights sums to zero.",
            recovery_hint="Every unit needs a trading partner; use "
            "foreign={unit: []} for one modelled without foreign variables.",
        )
    return np.asarray(W / W.sum(axis=1, keepdims=True))


def _per_unit(value: Any, units: List[Any], name: str, low: int) -> Dict[Any, int]:
    if isinstance(value, Mapping):
        unknown = [u for u in value if u not in units]
        if unknown:
            raise MethodIncompatibility(
                f"{_WHO}: {name} names unknown unit(s) {unknown[:5]}.",
                recovery_hint=f"Units are {units[:5]} ...",
            )
        table = {u: value.get(u, 1) for u in units}
    else:
        table = {u: value for u in units}
    for u, v in table.items():
        if isinstance(v, bool) or int(v) != v or v < low:
            raise MethodIncompatibility(
                f"{_WHO}: {name} for {u!r} must be an integer of at least "
                f"{low}, got {v!r}.",
                recovery_hint=f"{name}=1.",
            )
    return {u: int(v) for u, v in table.items()}


def gvar(
    data: pd.DataFrame,
    variables: Sequence[str],
    weights: pd.DataFrame,
    *,
    id: str,
    time: str,
    lags: Any = 1,
    foreign_lags: Any = 1,
    foreign: Optional[Mapping[Any, Sequence[str]]] = None,
    trend: str = "c",
    alpha: float = 0.05,
) -> GVARResult:
    """Global VAR of Pesaran, Schuermann and Weiner: one small model per
    unit, linked by weighted averages of the other units.

    Each unit has a VARX* model, ``x_it = a_i + sum_l Phi_il x_{i,t-l} +
    sum_{l=0}^{q_i} Lambda_il x*_{i,t-l} + u_it`` with ``x*_it = sum_j w_ij
    x_jt``, estimated by least squares. The models are then solved together
    for the global vector, ``G_0 x_t = a + sum_l G_l x_{t-l} + u_t``, which
    gives impulse responses, variance decompositions and forecasts for all
    units at once.

    Parameters
    ----------
    data : DataFrame
        Long balanced panel, one row per unit and period.
    variables : sequence of str
        Endogenous variables. A variable missing in every period of a unit
        is left out of that unit's model, and the weights of the units that
        have it are rescaled to one.
    weights : DataFrame
        Unit by unit. Row ``i`` holds the weights ``w_ij`` of unit ``i``'s
        partners, with a zero diagonal; rows are scaled to sum to one.
    id, time : str
        Columns that identify the unit and the period.
    lags : int or dict, default 1
        Lags ``p_i`` of the own variables, one number or ``{unit: p}``
        (units not named get 1).
    foreign_lags : int or dict, default 1
        Lags ``q_i`` of the foreign variables, which also enter
        contemporaneously; 0 for the contemporaneous term alone.
    foreign : dict, optional
        ``{unit: variables}``: foreign variables of that unit's model;
        default all. ``{'US': []}`` makes a dominant unit, a closed VAR.
    trend : {'c', 'ct', 'n'}, default 'c'
        Deterministic terms of every unit model.
    alpha : float, default 0.05

    Returns
    -------
    GVARResult

    Notes
    -----
    Least squares is valid when the foreign variables are weakly exogenous,
    which is plausible when every unit is small relative to the rest; test
    it with ``result.weak_exogeneity()``. The system can be estimated with
    more variables than periods because each unit model is small.

    The unit models are in levels. Cointegrating restrictions within a unit
    (a VECMX* of reduced rank) are not imposed: with integrated series the
    levels model is consistent but leaves the rank unrestricted.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = np.zeros((150, 3))
    >>> for t in range(1, 150):
    ...     z[t] = 0.5 * z[t - 1] + 0.1 * z[t - 1].sum() + rng.normal(size=3)
    >>> long = pd.DataFrame({"c": np.tile(list("ABC"), 150),
    ...     "t": np.repeat(np.arange(150), 3), "y": z.ravel()})
    >>> w = pd.DataFrame(0.5 * (1 - np.eye(3)), list("ABC"), list("ABC"))
    >>> fit = sp.gvar(long, ["y"], w, id="c", time="t")
    >>> fit.F[0].shape, bool(fit.max_root < 1)
    ((3, 3), True)
    >>> fit.girf(("A", "y"), periods=4).shape
    (15, 4)

    References
    ----------
    [@pesaran2004modeling], [@dees2007exploring]
    """
    from .ardl import _check_alpha

    _check_alpha(alpha, _WHO)
    variables = [variables] if isinstance(variables, str) else list(variables)
    check_columns(
        data, {"variables": variables, "id": [id], "time": [time]}, function=_WHO
    )
    if trend not in ("c", "ct", "n"):
        raise MethodIncompatibility(
            f"{_WHO}: trend must be 'c', 'ct' or 'n', got {trend!r}.",
            recovery_hint="Use trend='c'.",
        )
    if data.duplicated([id, time]).any():
        raise MethodIncompatibility(
            f"{_WHO}: some unit has two rows for one period.",
            recovery_hint="Keep one row per unit and period.",
        )
    units = list(pd.unique(data[id]))
    if len(units) < 2:
        raise MethodIncompatibility(
            f"{_WHO}: one unit only.", recovery_hint="Use sp.var."
        )
    W = _weights(weights, units)
    p = _per_unit(lags, units, "lags", 1)
    q = _per_unit(foreign_lags, units, "foreign_lags", 0)
    wide = data.pivot(index=time, columns=id, values=variables).sort_index()
    columns = [(u, v) for u in units for v in variables if wide[(v, u)].notna().any()]
    X = np.column_stack([wide[(v, u)].to_numpy(dtype=float) for u, v in columns])
    if not np.isfinite(X).all():
        row, col = np.argwhere(~np.isfinite(X))[0]
        raise MethodIncompatibility(
            f"{_WHO}: {columns[col]} is missing at {time}={wide.index[row]}.",
            recovery_hint="Use a balanced panel without gaps; a variable a "
            "unit does not have must be missing in all its periods.",
        )
    foreign = dict(foreign or {})
    bad = [u for u in foreign if u not in units] + [
        v for vs in foreign.values() for v in vs if v not in variables
    ]
    if bad:
        raise MethodIncompatibility(
            f"{_WHO}: foreign names unknown unit(s) or variable(s) {bad[:5]}.",
            recovery_hint="foreign={unit: [variables]}.",
        )
    n = len(columns)
    specs: List[UnitSpec] = []
    for i, u in enumerate(units):
        own = np.array([c for c, (a, _) in enumerate(columns) if a == u])
        if own.size == 0:
            raise MethodIncompatibility(
                f"{_WHO}: unit {u!r} has no variable.", recovery_hint="Drop it."
            )
        link, star = [], []
        for v in foreign.get(u, variables):
            row = np.zeros(n)
            for j, partner in enumerate(units):
                if (partner, v) in columns and j != i:
                    row[columns.index((partner, v))] = W[i, j]
            if row.sum() > 0:
                link.append(row / row.sum())
                star.append(str(v))
        specs.append(
            UnitSpec(u, own, np.array(link).reshape(len(link), n), star, p[u], q[u])
        )
    L = max(max(s.p, s.q if s.star else 0) for s in specs)
    T = X.shape[0]
    for s in specs:
        D = unit_design(X, s, L, trend) if T > L else np.empty((0, 1))
        if T - L <= D.shape[1] + s.own.size:
            raise DataInsufficient(
                f"{_WHO}: {T - L} usable periods for {D.shape[1]} coefficients "
                f"per equation of unit {s.unit!r}.",
                recovery_hint="Lower lags or foreign_lags, or drop variables.",
            )
        scale = np.linalg.norm(D, axis=0)
        if scale.min() == 0 or _matrix_rank(D / scale) < D.shape[1]:
            raise MethodIncompatibility(
                f"{_WHO}: the regressors of unit {s.unit!r} are collinear.",
                recovery_hint="Two units with the same series, or a variable "
                "that is constant or repeats another: drop it, or leave the "
                "foreign variable out with foreign=.",
            )
    est = estimate(X, specs, L, trend)
    if np.linalg.cond(est.G0) > 1e12:
        raise MethodIncompatibility(
            f"{_WHO}: the contemporaneous matrix G0 is singular, so the unit "
            "models do not determine the global vector.",
            recovery_hint="Change the weights or leave out a foreign variable.",
        )
    return GVARResult(
        data=X,
        periods=wide.index,
        columns=columns,
        variables=[str(v) for v in variables],
        units=units,
        specs=specs,
        est=est,
        n_lags=L,
        trend=trend,
        alpha=float(alpha),
        weights=pd.DataFrame(W, index=units, columns=units),
    )
