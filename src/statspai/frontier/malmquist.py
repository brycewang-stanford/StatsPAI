"""
Malmquist productivity index for parametric stochastic frontiers.

Given panel data, fit a separate stochastic frontier ``F^s`` for each
period ``s`` and decompose productivity change between adjacent periods
``t -> t+1`` into efficiency change (EC) and technical change (TC),
``M = EC x TC`` (output orientation, the Fare-Grosskopf-Lindgren-Roos
geometric-mean Malmquist index; ``M > 1`` = productivity growth).

* **TC** (technical change) is the geometric mean of the frontier shift
  evaluated at the period-``t`` and period-``t+1`` input bundles::

      log TC = 0.5 * [ (x_{t+1} + x_t)' (beta_{t+1} - beta_t) ]

  (for a cost frontier the sign flips: a downward shift of the cost
  frontier is progress).  The observed output and the noise cancel.

* **EC** (efficiency change) depends on ``efficiency=``:

  - ``"bc"`` (default): ``TE_{t+1} / TE_t`` with the Battese-Coelli
    (1988) predictor ``TE = E[exp(-u) | eps]`` from each period's own
    frontier.  Under a stochastic frontier the cross-period distance
    ``D^t(x^{t+1}, y^{t+1})`` has no conditional-expectation predictor,
    so the SFA index is built from its components: EC from the predicted
    efficiencies, TC from the estimated frontiers (Fuentes, Grifell-Tatje
    & Perelman 2001).
  - ``"jlms"``: the same with ``TE = exp(-E[u | eps])``.
  - ``"residual"``: the deterministic-frontier treatment
    ``D^s(x, y) = exp(y - x' beta_s)``, i.e. the composed residual
    ``v - u``.  EC then contains the change in statistical noise, and
    ``M`` equals the observed-output TFP residual
    ``Delta y - 0.5 (beta_t + beta_{t+1})' Delta x``.  This was the only
    behaviour before StatsPAI 1.29.0.

``method="dea"`` replaces the fitted frontiers by the DEA technology of each
period, as in R ``Benchmarking::malmquist``: with ``E^s(t)`` the efficiency of a
unit's period-``t`` quantities against the period-``s`` technology, ``EC =
E^{t+1}(t+1) / E^t(t)`` and ``TC = sqrt(E^t(t+1) / E^{t+1}(t+1) * E^t(t) /
E^{t+1}(t))``.

References
----------
fare1992productivity, battese1988prediction.

Fuentes, H. J., Grifell-Tatje, E. & Perelman, S. (2001).  A parametric
    distance function approach for Malmquist productivity index
    estimation.  Journal of Productivity Analysis 15(2), 79-94.
    doi:10.1023/A:1007852020847 [@fuentes2001parametric]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Sequence, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._term_names import INTERCEPT
from ..exceptions import MethodIncompatibility
from .sfa import FrontierResult
from .sfa import frontier as _frontier


@dataclass
class MalmquistResult(ResultProtocolMixin):
    """Container for Malmquist productivity index decomposition.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1702)
    >>> rows = []
    >>> for t in (1, 2):
    ...     for i in range(30):
    ...         x1 = rng.normal(0, 1)
    ...         u = abs(rng.normal(0, 0.3))
    ...         v = rng.normal(0, 0.15)
    ...         y = (1.0 + 0.05 * t) + 0.5 * x1 + v - u
    ...         rows.append({"id": i, "t": t, "y": y, "x1": x1})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.malmquist(df, y="y", x=["x1"], id="id", time="t")
    >>> isinstance(res, sp.MalmquistResult)
    True
    >>> list(res.index_table.columns)
    ['id', 't_from', 't_to', 'm_index', 'ec', 'tc']
    """

    index_table: pd.DataFrame
    """Wide table: one row per (id, period pair) with columns
    ``['m_index', 'ec', 'tc']`` plus the original id / period columns."""

    period_frontiers: Dict[Any, FrontierResult]
    """Frontier fit per period."""

    summary_by_period: pd.DataFrame
    """Mean M / EC / TC per period transition."""

    data_info: Dict[str, Any]

    def summary(self) -> str:
        if self.data_info.get("method") == "dea":
            how = f"DEA, {self.data_info['rts']}, {self.data_info['orientation']}"
        else:
            how = f"SFA, EC from {self.data_info.get('efficiency', 'bc')!r}"
        lines = [
            "=" * 80,
            f"Malmquist Productivity Index ({how})",
            "=" * 80,
            f"Periods : {self.data_info['periods']}",
            f"N units : {self.data_info['n_units']}",
            f"Total transitions: {len(self.index_table)}",
            "",
            "Mean Malmquist components by period transition:",
            self.summary_by_period.round(4).to_string(),
            "",
            "Interpretation: M>1 = productivity growth, EC>1 = catch-up,",
            "TC>1 = frontier moved outward.",
        ]
        return "\n".join(lines)


def malmquist(
    data: pd.DataFrame,
    y: Union[str, Sequence[str]],
    x: List[str],
    id: str,
    time: str,
    *,
    dist: str = "half-normal",
    cost: bool = False,
    efficiency: str = "bc",
    overflow_threshold: float = 1e6,
    method: Literal["sfa", "dea"] = "sfa",
    rts: Literal["crs", "vrs", "drs", "irs", "fdh"] = "crs",
    orientation: Literal["out", "in"] = "out",
    **frontier_kwargs: Any,
) -> MalmquistResult:
    """Malmquist productivity index from stochastic or DEA frontiers.

    ``method="sfa"`` fits one stochastic frontier per period, ``"dea"``
    spans each period's technology by its observed units.

    .. versionchanged:: 1.29.0
       The default efficiency change is now the ratio of predicted
       technical efficiencies (``efficiency='bc'``); the previous
       composed-residual EC, which included the change in noise, is
       ``efficiency='residual'``.  TC is unchanged; EC and M change.

    Parameters
    ----------
    data : pandas.DataFrame
    y, x, id, time : str / list of str
    dist, cost : forwarded to :func:`frontier`
    efficiency : {'bc', 'jlms', 'residual'}, default 'bc'
        How the efficiency-change component is measured.  ``'bc'`` /
        ``'jlms'`` use the ratio of each period's predicted technical
        efficiencies (Battese-Coelli ``E[exp(-u)|eps]`` / JLMS
        ``exp(-E[u|eps])``), which filters out the noise ``v``.
        ``'residual'`` uses the composed residual ``exp(y - x'beta_s)`` as
        the distance, so EC and M include the change in noise (the
        deterministic-frontier convention; the pre-1.29.0 default).  TC is
        the same under all three.
    method : {'sfa', 'dea'}, default 'sfa'
        ``'sfa'``: variables in logs, one output, the options above.
        ``'dea'``: variables in **levels** (nonnegative), ``y`` can be a list
        of outputs, no functional form and no noise. ``dist``, ``cost``,
        ``efficiency`` and the frontier options do not apply.
    rts : {'crs', 'vrs', 'drs', 'irs', 'fdh'}, default 'crs'
        ``method='dea'``: technology, as in :func:`dea`. Under ``'crs'`` the
        index measures total factor productivity and every comparison across
        periods exists. Otherwise a unit can lie outside what the other
        period's technology covers; its index is then missing, with a
        warning.
    orientation : {'out', 'in'}, default 'out'
        ``method='dea'``: efficiency as output shortfall or input excess. The
        two agree under ``'crs'``. Both are scaled so that an index above 1
        is growth; ``Benchmarking::malmquist`` with ``ORIENTATION='out'``
        reports the reciprocal.
    overflow_threshold : float, default 1e6
        Any firm-level ``m_index`` / ``ec`` / ``tc`` whose absolute value
        exceeds this is replaced with NaN and a UserWarning is emitted.
        Protects summary statistics from contamination by degenerate
        per-period frontier fits.
    **frontier_kwargs : forwarded to per-period :func:`frontier`
        (e.g., ``usigma``, ``vsigma``, ``emean``).  The reserved names
        ``data``, ``y``, ``x``, ``id``, ``time``, ``dist``, ``cost`` are
        rejected up-front with a clear ``TypeError`` rather than leaking
        through to :func:`frontier` with a less helpful error.

    Returns
    -------
    :class:`MalmquistResult`

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1702)
    >>> rows = []
    >>> for t in (1, 2):
    ...     for i in range(30):
    ...         x1 = rng.normal(0, 1)
    ...         u = abs(rng.normal(0, 0.3))
    ...         v = rng.normal(0, 0.15)
    ...         y = (1.0 + 0.05 * t) + 0.5 * x1 + v - u
    ...         rows.append({"id": i, "t": t, "y": y, "x1": x1})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.malmquist(df, y="y", x=["x1"], id="id", time="t")
    >>> list(res.index_table.columns)
    ['id', 't_from', 't_to', 'm_index', 'ec', 'tc']
    >>> "Malmquist" in res.summary()
    True

    The same data in levels with DEA frontiers:

    >>> df["out"], df["inp"] = np.exp(df["y"]), np.exp(df["x1"])
    >>> dea = sp.malmquist(df, y="out", x=["inp"], id="id", time="t",
    ...                    method="dea")
    >>> bool(np.allclose(dea.index_table["m_index"],
    ...                  dea.index_table["ec"] * dea.index_table["tc"]))
    True

    Notes
    -----
    Assumes the dependent variable ``y`` is already in log form for a
    log-linear / Cobb-Douglas / translog frontier.  With
    ``efficiency='residual'`` the "distance" ``exp(y - x'beta_s)`` is the
    composed error ``exp(v - u)``: it exceeds 1 whenever ``v > u``, so it
    is not a technical-efficiency score under the fitted stochastic
    frontier.  The default ``'bc'`` uses the model's efficiency predictor.
    """
    if method == "dea":
        return _malmquist_dea(
            data,
            y,
            x,
            id,
            time,
            rts=rts,
            orientation=orientation,
            overflow_threshold=overflow_threshold,
            unused={
                **frontier_kwargs,
                **({"dist": dist} if dist != "half-normal" else {}),
                **({"cost": cost} if cost else {}),
                **({"efficiency": efficiency} if efficiency != "bc" else {}),
            },
        )
    if method != "sfa":
        raise MethodIncompatibility(
            f"malmquist: method must be 'sfa' or 'dea'; got {method!r}.",
            recovery_hint="'dea' takes inputs and outputs in levels.",
        )
    if (rts, orientation) != ("crs", "out"):
        raise MethodIncompatibility(
            "malmquist: rts= and orientation= apply to method='dea' only.",
            recovery_hint="Pass method='dea', or leave them out.",
        )
    if not isinstance(y, str):
        raise MethodIncompatibility(
            "malmquist: method='sfa' takes one output column.",
            recovery_hint="Use method='dea' for several outputs.",
        )
    _reserved = {"data", "y", "x", "id", "time", "dist", "cost"}
    _bad = _reserved & set(frontier_kwargs.keys())
    if _bad:
        raise TypeError(
            f"malmquist() received reserved argument(s) {sorted(_bad)} via "
            f"**frontier_kwargs; pass them as the top-level positional/keyword "
            f"arguments instead."
        )

    efficiency = str(efficiency).lower()
    if efficiency not in {"bc", "jlms", "residual"}:
        raise MethodIncompatibility(
            f"efficiency must be 'bc', 'jlms' or 'residual'; got {efficiency!r}."
        )

    required = [y] + list(x) + [id, time]
    # Columns referenced by forwarded frontier options must survive the
    # column subset below (otherwise frontier() cannot find them).
    for _opt in ("usigma", "vsigma", "emean"):
        _cols = frontier_kwargs.get(_opt)
        if _cols:
            _cols = [_cols] if isinstance(_cols, str) else list(_cols)
            required += [c for c in _cols if c not in required]
    _cl = frontier_kwargs.get("cluster")
    if isinstance(_cl, str) and _cl not in required:
        required.append(_cl)
    df = data[list(dict.fromkeys(required))].dropna().copy()
    df = df.sort_values([id, time]).reset_index(drop=True)

    periods = sorted(df[time].unique())
    if len(periods) < 2:
        raise ValueError("Malmquist index requires at least two periods.")

    # Fit a frontier per period.
    period_frontiers: Dict[Any, FrontierResult] = {}
    period_betas: Dict[Any, np.ndarray] = {}
    # Predicted technical efficiency of every row under its own period's
    # frontier, keyed by the row label of ``df`` (frontier() keeps it).
    te_by_row = pd.Series(np.nan, index=df.index, dtype=float)
    for t in periods:
        sub = df[df[time] == t].copy()
        if len(sub) < len(x) + 3:
            raise ValueError(
                f"Period {t!r} has only {len(sub)} observations; need at least "
                f"{len(x) + 3} to identify the frontier."
            )
        res = _frontier(sub, y=y, x=x, dist=dist, cost=cost, **frontier_kwargs)
        period_frontiers[t] = res
        period_betas[t] = res.params.loc[[INTERCEPT] + list(x)].to_numpy()
        if efficiency != "residual":
            te = res.efficiency(method=efficiency)
            te_by_row.loc[te.index] = te.to_numpy(dtype=float)

    def _log_distance(
        xmat: np.ndarray,
        y_vals: np.ndarray,
        beta: np.ndarray,
    ) -> np.ndarray:
        """log D^s(x, y) = log y - x' beta_s (for production; flip for cost)."""
        return np.asarray(y_vals - xmat @ beta, dtype=float)

    # Walk all firms through adjacent period pairs.
    rows = []
    for unit_id, grp in df.groupby(id, sort=False):
        grp = grp.sort_values(time)
        times_seen = grp[time].to_numpy()
        rows_seen = grp.index.to_numpy()
        X_seen = np.column_stack([np.ones(len(grp)), grp[x].to_numpy()])
        y_seen = grp[y].to_numpy()

        for t_idx in range(len(times_seen) - 1):
            t1 = times_seen[t_idx]
            t2 = times_seen[t_idx + 1]
            if t2 not in period_frontiers or t1 not in period_frontiers:
                continue
            # Require consecutive periods in the global list to avoid
            # mixing non-adjacent observations.
            if periods.index(t2) != periods.index(t1) + 1:
                continue
            x1 = X_seen[t_idx]
            x2 = X_seen[t_idx + 1]
            yv1 = y_seen[t_idx]
            yv2 = y_seen[t_idx + 1]
            beta1 = period_betas[t1]
            beta2 = period_betas[t2]

            log_D_t_xt_yt = _log_distance(x1.reshape(1, -1), np.array([yv1]), beta1)[0]
            log_D_tp_xtp_ytp = _log_distance(x2.reshape(1, -1), np.array([yv2]), beta2)[
                0
            ]
            log_D_t_xtp_ytp = _log_distance(x2.reshape(1, -1), np.array([yv2]), beta1)[
                0
            ]
            log_D_tp_xt_yt = _log_distance(x1.reshape(1, -1), np.array([yv1]), beta2)[0]

            # Output-oriented Malmquist index.
            if cost:
                # Cost orientation: reciprocal for distance-to-cost-frontier.
                (
                    log_D_t_xt_yt,
                    log_D_tp_xtp_ytp,
                    log_D_t_xtp_ytp,
                    log_D_tp_xt_yt,
                ) = (
                    -log_D_t_xt_yt,
                    -log_D_tp_xtp_ytp,
                    -log_D_t_xtp_ytp,
                    -log_D_tp_xt_yt,
                )

            log_M = 0.5 * (
                (log_D_t_xtp_ytp - log_D_t_xt_yt) + (log_D_tp_xtp_ytp - log_D_tp_xt_yt)
            )
            # TC: geometric mean of the frontier shift at x_t and x_{t+1}
            # (y and the noise cancel between the two distances).
            log_TC = log_M - (log_D_tp_xtp_ytp - log_D_t_xt_yt)
            if efficiency == "residual":
                log_EC = log_D_tp_xtp_ytp - log_D_t_xt_yt
            else:
                log_EC = float(
                    np.log(te_by_row.loc[rows_seen[t_idx + 1]])
                    - np.log(te_by_row.loc[rows_seen[t_idx]])
                )
            log_M = log_EC + log_TC

            rows.append(
                {
                    id: unit_id,
                    f"{time}_from": t1,
                    f"{time}_to": t2,
                    "m_index": float(np.exp(log_M)),
                    "ec": float(np.exp(log_EC)),
                    "tc": float(np.exp(log_TC)),
                }
            )

    index_table = pd.DataFrame(rows)
    if len(index_table) == 0:
        raise RuntimeError(
            "No consecutive-period observations found; Malmquist index is empty."
        )

    # Guard against overflow when a per-period frontier is degenerate and
    # produces a huge log-distance. Without clipping, a single +inf m_index
    # can propagate through `.mean()` to contaminate the whole period's
    # summary. We replace values above `overflow_threshold` with NaN so
    # that `.mean()` / `.std()` skip them cleanly.
    import warnings as _warnings

    overflow_mask = pd.DataFrame(
        False, index=index_table.index, columns=["m_index", "ec", "tc"]
    )
    for col in ("m_index", "ec", "tc"):
        mask = ~np.isfinite(index_table[col].to_numpy()) | (
            np.abs(index_table[col].to_numpy()) > overflow_threshold
        )
        overflow_mask[col] = mask
        if mask.any():
            index_table.loc[mask, col] = np.nan
    n_bad = int(overflow_mask.to_numpy().any(axis=1).sum())
    if n_bad > 0:
        _warnings.warn(
            f"Malmquist: {n_bad} firm-period entries exceeded "
            f"overflow_threshold={overflow_threshold:g} and were set to "
            f"NaN. Check per-period frontier fits for degeneracy.",
            UserWarning,
            stacklevel=2,
        )

    by_period = index_table.groupby(f"{time}_to")[["m_index", "ec", "tc"]].agg(
        ["mean", "std", "count"]
    )

    return MalmquistResult(
        index_table=index_table,
        period_frontiers=period_frontiers,
        summary_by_period=by_period,
        data_info={
            "periods": periods,
            "n_units": df[id].nunique(),
            "n_obs": len(df),
            "dep_var": y,
            "regressors": list(x),
            "id_col": id,
            "time_col": time,
            "orientation": "cost" if cost else "output",
            "efficiency": efficiency,
            "method": "sfa",
        },
    )


def _malmquist_dea(
    data: pd.DataFrame,
    y: Union[str, Sequence[str]],
    x: Union[str, Sequence[str]],
    id: str,
    time: str,
    *,
    rts: str,
    orientation: str,
    overflow_threshold: float,
    unused: Dict[str, Any],
) -> MalmquistResult:
    """Malmquist index between consecutive periods with DEA technologies."""
    import warnings

    from ..exceptions import AssumptionWarning, ColumnNotFound, DataInsufficient
    from ._dea_data import columns_of, quantities
    from ._dea_lp import check_rts
    from .dea import evaluate

    fn = "sp.malmquist(method='dea')"
    if unused:
        raise MethodIncompatibility(
            f"{fn}: {sorted(unused)} belong to the stochastic frontier.",
            recovery_hint="Leave them out, or use method='sfa'.",
        )
    rts = check_rts(rts, fn, ("crs", "vrs", "drs", "irs", "fdh"))
    if orientation not in ("in", "out"):
        raise MethodIncompatibility(
            f"{fn}: orientation must be 'in' or 'out'; got {orientation!r}.",
            recovery_hint="They agree under rts='crs'.",
        )
    xs, ys = columns_of(x, "x", fn), columns_of(y, "y", fn)
    missing = [c for c in (id, time) if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(missing, list(data.columns), context=fn)
    df = data[[id, time] + xs + ys].sort_values([id, time]).reset_index(drop=True)
    if df.duplicated([id, time]).any():
        raise MethodIncompatibility(
            f"{fn}: ({id}, {time}) pairs repeat.",
            recovery_hint="One row per unit and period.",
        )
    X, Y = quantities(df, xs, "x", fn), quantities(df, ys, "y", fn)
    periods = sorted(df[time].unique())
    if len(periods) < 2:
        raise DataInsufficient(
            f"{fn}: needs at least two periods.", recovery_hint="Check time=."
        )
    where = {t: np.nonzero((df[time] == t).to_numpy())[0] for t in periods}
    ids = df[id].to_numpy()

    def score(rows: np.ndarray, t: Any) -> np.ndarray:
        ref = where[t]
        e = evaluate(X[ref], Y[ref], X[rows], Y[rows], rts, orientation)["eff"]
        e = np.where(np.isfinite(e) & (e > 0), e, np.nan)
        return np.asarray(1.0 / e if orientation == "out" else e)

    parts = []
    for t0, t1 in zip(periods[:-1], periods[1:]):
        pos = {u: r for r, u in zip(where[t1], ids[where[t1]])}
        pairs = [(r, pos[u]) for r, u in zip(where[t0], ids[where[t0]]) if u in pos]
        if not pairs:
            continue
        a, b = (np.array(v) for v in zip(*pairs))
        e00, e01 = score(a, t0), score(a, t1)
        e10, e11 = score(b, t0), score(b, t1)
        ec = e11 / e00
        tc = np.sqrt(e10 / e11 * e00 / e01)
        parts.append(
            pd.DataFrame(
                {
                    id: ids[a],
                    f"{time}_from": t0,
                    f"{time}_to": t1,
                    "m_index": ec * tc,
                    "ec": ec,
                    "tc": tc,
                    "e00": e00,
                    "e01": e01,
                    "e10": e10,
                    "e11": e11,
                }
            )
        )
    if not parts:
        raise DataInsufficient(
            f"{fn}: no unit is observed in two consecutive periods.",
            recovery_hint="Check id= and time=.",
        )
    table = pd.concat(parts).sort_values([id, f"{time}_from"]).reset_index(drop=True)
    for col in ("m_index", "ec", "tc"):
        table.loc[table[col].abs() > overflow_threshold, col] = np.nan
    n_bad = int(table["m_index"].isna().sum())
    if n_bad:
        warnings.warn(
            f"{fn}: {n_bad} of {len(table)} indices are missing because a unit "
            f"lies outside the other period's technology under rts={rts!r}. "
            "With rts='crs' every comparison exists.",
            AssumptionWarning,
            stacklevel=3,
        )
    by_period = table.groupby(f"{time}_to")[["m_index", "ec", "tc"]].agg(
        ["mean", "std", "count"]
    )
    return MalmquistResult(
        index_table=table,
        period_frontiers={},
        summary_by_period=by_period,
        data_info={
            "periods": periods,
            "n_units": df[id].nunique(),
            "n_obs": len(df),
            "dep_var": ys[0] if len(ys) == 1 else ys,
            "regressors": xs,
            "id_col": id,
            "time_col": time,
            "orientation": "output" if orientation == "out" else "input",
            "method": "dea",
            "rts": rts,
        },
    )


# ---------------------------------------------------------------------------
# Translog design helper
# ---------------------------------------------------------------------------


def translog_design(
    data: pd.DataFrame,
    inputs: List[str],
    *,
    include_interactions: bool = True,
    include_squares: bool = True,
    interaction_prefix: str = "",
) -> pd.DataFrame:
    """Build a translog design matrix from Cobb-Douglas inputs.

    Translog is ``log y = alpha + sum_k beta_k * log x_k
                          + 0.5 sum_k sum_l gamma_{kl} * log x_k * log x_l``.

    This helper takes input columns (already in log form) and returns a
    DataFrame with the original columns plus squares ``x_k^2 / 2`` and
    cross-products ``x_k * x_l`` that can be fed straight to
    :func:`frontier` / :func:`xtfrontier` as additional regressors.

    Parameters
    ----------
    data : pandas.DataFrame
    inputs : list of str
        Columns containing ``log x_k`` terms (already log-transformed).
    include_interactions : bool, default True
        If True, adds ``x_k * x_l`` for k < l.
    include_squares : bool, default True
        If True, adds ``0.5 * x_k^2`` terms (translog convention).
    interaction_prefix : str, default ""
        Optional prefix for the generated columns (e.g., ``"tl_"``).

    Returns
    -------
    pandas.DataFrame
        Original data + appended translog terms.  Two lists are stored
        on ``df.attrs`` for convenience (neither is auto-consumed by
        :func:`frontier` or :func:`xtfrontier` — the user must pass one
        of them explicitly as ``x=``):

        - ``df.attrs['translog_terms']`` — *all* regressors for a
          translog frontier: original inputs + squares + interactions.
          Pass this directly to ``sp.frontier(..., x=terms)``.
        - ``df.attrs['translog_added_terms']`` — only the *new* columns
          appended by this helper (squares and interactions). Use this
          if you already have ``inputs`` in your ``x`` list and just
          want to extend it.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 60
    >>> df = pd.DataFrame({
    ...     "log_k": rng.normal(2.0, 0.5, n),
    ...     "log_l": rng.normal(1.5, 0.5, n),
    ... })
    >>> df["log_y"] = 0.3 * df["log_k"] + 0.6 * df["log_l"] + rng.normal(0, 0.2, n)
    >>> df_tl = sp.translog_design(df, inputs=["log_k", "log_l"])
    >>> sorted(df_tl.attrs["translog_added_terms"])
    ['log_k_sq', 'log_k_x_log_l', 'log_l_sq']
    >>> # Option A — one-liner, pass the full translog regressor list:
    >>> terms = df_tl.attrs["translog_terms"]
    >>> res = sp.frontier(df_tl, y="log_y", x=terms)
    >>> # Option B — extend an existing x list without double-counting:
    >>> base = ["log_k", "log_l"]
    >>> res2 = sp.frontier(df_tl, y="log_y",
    ...                    x=base + df_tl.attrs["translog_added_terms"])
    """
    if not inputs:
        raise ValueError("inputs must be non-empty.")
    df = data.copy()
    added: List[str] = []  # only the columns this helper creates

    if include_squares:
        for k in inputs:
            col = f"{interaction_prefix}{k}_sq"
            df[col] = 0.5 * df[k] ** 2
            added.append(col)

    if include_interactions:
        for i, k in enumerate(inputs):
            for other in inputs[i + 1 :]:
                col = f"{interaction_prefix}{k}_x_{other}"
                df[col] = df[k] * df[other]
                added.append(col)

    # The full translog regressor list = original inputs + newly added terms.
    df.attrs["translog_terms"] = list(inputs) + added
    df.attrs["translog_added_terms"] = added
    return df


__all__ = ["malmquist", "MalmquistResult", "translog_design"]
