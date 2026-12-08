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
from typing import Any, Dict, List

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
        lines = [
            "=" * 80,
            "Malmquist Productivity Index (SFA, EC from "
            f"{self.data_info.get('efficiency', 'bc')!r})",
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
    y: str,
    x: List[str],
    id: str,
    time: str,
    *,
    dist: str = "half-normal",
    cost: bool = False,
    efficiency: str = "bc",
    overflow_threshold: float = 1e6,
    **frontier_kwargs: Any,
) -> MalmquistResult:
    """Compute the Malmquist productivity index via period-by-period SFA.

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

    Notes
    -----
    Assumes the dependent variable ``y`` is already in log form for a
    log-linear / Cobb-Douglas / translog frontier.  With
    ``efficiency='residual'`` the "distance" ``exp(y - x'beta_s)`` is the
    composed error ``exp(v - u)``: it exceeds 1 whenever ``v > u``, so it
    is not a technical-efficiency score under the fitted stochastic
    frontier.  The default ``'bc'`` uses the model's efficiency predictor.
    """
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
    df = data[required].dropna().copy()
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
