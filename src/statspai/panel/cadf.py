"""Pesaran's CIPS panel unit-root test under cross-sectional dependence.

Every unit runs the cross-sectionally augmented Dickey-Fuller (CADF)
regression; CIPS is the average of the units' t statistics on the lagged
level (R ``plm::cipstest``, Stata ``pescadf``). The reference distribution
is non-standard and depends on N, T, the lag order and the deterministic
terms, so the p-value and critical values are simulated for the panel at
hand under the null of independent random walks.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Literal, Optional, Union

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from .cross_dep import panel_series
from .unit_root import PanelUnitRootResult

__all__ = ["cips"]


# a period-mean regressor is rounding noise, not data, when it stays below
# this share of the largest absolute value it averages: the residuals of a
# pooled CCE fit average to zero in every period, so their period means are
# cancellation error of order N * eps * max|x|
_BAR_ZERO_RTOL = 1e-11


def _bar_names(lags: int) -> list[str]:
    return ["mean(dx_t)", "mean(x_t-1)"] + [
        f"mean(dx_t-{k})" for k in range(1, lags + 1)
    ]


def _cadf_tstats(
    L: np.ndarray, lags: int, type: str
) -> tuple[np.ndarray, int, Dict[int, list[int]]]:
    """CADF t statistics of each unit for a periods-by-units level matrix.

    ``L`` holds NaN where a unit has no observation; a lag or difference
    across a missing period is missing. Returns the t statistics, the
    number of regressions rows used per unit (the maximum), and, by unit
    position, the period-mean columns omitted from its regression because
    they are numerically zero (or, with a constant, numerically constant
    and so collinear with it), as Stata's ``regress`` omits them.
    """
    T, N = L.shape
    dX = np.full_like(L, np.nan)
    dX[1:] = L[1:] - L[:-1]
    lev = np.full_like(L, np.nan)
    lev[1:] = L[:-1]
    cols = [dX, lev]
    for k in range(1, lags + 1):
        lagged = np.full_like(L, np.nan)
        lagged[k:] = dX[:-k]
        cols.append(lagged)
    stack = np.stack(cols, axis=2)  # T x N x (2 + lags)
    ok = ~np.isnan(stack).any(axis=2)  # T x N rows usable
    counts = ok.sum(axis=1).astype(float)
    sums = np.where(ok[:, :, None], stack, 0.0).sum(axis=1)
    # per-period means over the units with a usable row (none: never used)
    bars = sums / np.where(counts > 0, counts, 1.0)[:, None]
    # size of the values each period mean averages
    scale = np.max(np.where(ok[:, :, None], np.abs(stack), 0.0), axis=(0, 1))
    tol = _BAR_ZERO_RTOL * scale
    with_const = type in ("drift", "trend")
    tvals = np.full(N, np.nan)
    dropped: Dict[int, list[int]] = {}
    rows_max = 0
    for i in range(N):
        r = ok[:, i]
        n = int(r.sum())
        y = stack[r, i, 0]
        B = bars[r]
        if n:
            size = np.ptp(B, axis=0) if with_const else np.max(np.abs(B), axis=0)
            noise = size <= tol
            if noise.any():
                dropped[i] = np.flatnonzero(noise).tolist()
                B = B[:, ~noise]
        parts = [stack[r, i, 1:], B]
        if with_const:
            parts.append(np.ones((n, 1)))
        if type == "trend":
            parts.append(np.arange(1.0, n + 1.0)[:, None])
        X = np.column_stack(parts)
        k = X.shape[1]
        if n <= k:
            continue
        XtX = X.T @ X
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            continue
        b = XtX_inv @ (X.T @ y)
        e = y - X @ b
        s2 = float(e @ e) / (n - k)
        tvals[i] = b[0] / np.sqrt(s2 * XtX_inv[0, 0])
        rows_max = max(rows_max, n)
    return tvals, rows_max, dropped


def cips(
    data: pd.DataFrame,
    variable: Union[str, pd.Series, np.ndarray],
    *,
    id: str,
    time: str,
    lags: int = 2,
    type: Literal["none", "drift", "trend"] = "trend",  # noqa: A002
    reps: int = 1000,
    seed: Optional[int] = 0,
) -> PanelUnitRootResult:
    """Pesaran's CIPS test for a unit root in a cross-sectionally dependent panel.

    For each unit ``i`` the CADF regression of ``dx_it`` on ``x_i,t-1``,
    ``dx_i,t-1 ... dx_i,t-lags``, the period means (over units) of all of
    these and of ``dx_t``, and the deterministic terms; CIPS is the average
    of the t statistics on ``x_i,t-1``. Small values reject the unit root.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel with consecutive integer (or otherwise ordered) periods.
    variable : str, pd.Series or array
        A column of ``data``, a Series indexed like ``data`` (for example
        the residuals ``fit.model_info['resid']`` of ``sp.xtmg``), or an
        array as long as ``data``.
    id, time : str
        Unit and period columns. Lags and differences follow the sorted
        distinct periods; a gap makes the row missing.
    lags : int, default 2
        Lagged differences in each CADF regression (plm's default).
    type : {"none", "drift", "trend"}, default "trend"
        Deterministic terms: none, a constant, or a constant and a linear
        trend (plm's ``type``; Stata ``pescadf`` without / with ``trend``
        for ``"drift"`` / ``"trend"``; ``pescadf`` has no ``"none"``).
    reps : int, default 1000
        Monte Carlo replications of the null distribution (independent
        Gaussian random walks with this panel's units, periods and
        missing rows). ``0`` skips the simulation; the p-value is then
        ``NaN`` and stated as unavailable in ``details``.
    seed : int or None, default 0
        Seed of the simulation, fixed by default so the p-value repeats.

    Returns
    -------
    PanelUnitRootResult
        ``statistic`` is CIPS; ``individual_stats`` the unit CADF t
        statistics; ``details`` holds the simulated ``critical_values``
        (1%, 5%, 10%), ``reps``, ``type`` and ``seed``.

    Notes
    -----
    The statistic is plm's ``cipstest(x, lags, type, model = "cmg",
    truncated = FALSE)`` and Stata ``pescadf``'s t-bar (when no unit t
    statistic needs truncation). Both read p-values from Pesaran's tables
    of simulated critical values for a grid of N and T computed without
    lagged differences; here the same kind of simulation is run for the
    actual N, T, missing rows and lag order. With ``lags=0`` the simulated
    critical values reproduce the table (N = 50, T = 30, constant: -2.23,
    -2.11, -2.04 at 1%, 5%, 10%); with lagged differences they are less
    negative than the table, so the p-value is larger than ``pescadf``'s.

    A period-mean regressor that is rounding noise (at most ``1e-11`` times
    the largest absolute value it averages; with a constant, a period mean
    whose range is that small, so it is collinear with the constant) is
    omitted from the unit's regression with a ``UserWarning`` and listed in
    ``details['omitted_means']``, as Stata's ``regress`` omits it. This
    happens with residuals that average to zero in every period, such as
    those of a pooled CCE fit on a balanced panel; R's ``lm`` keeps such a
    column and its statistic is then set by the noise.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, t = 10, 30
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(n), t),
    ...                    "t": np.tile(np.arange(t), n)})
    >>> df["x"] = rng.normal(size=n * t)  # stationary
    >>> res = sp.cips(df, "x", id="id", time="t", type="drift", reps=200)
    >>> bool(res.p_value < 0.05)
    True
    """
    fn = "sp.cips"
    if type not in ("none", "drift", "trend"):
        raise MethodIncompatibility(
            f"{fn}: type must be 'none', 'drift' or 'trend', got {type!r}."
        )
    if isinstance(lags, bool) or int(lags) != lags or lags < 0:
        raise MethodIncompatibility(
            f"{fn}: lags must be a non-negative integer, got {lags!r}."
        )
    if isinstance(reps, bool) or int(reps) != reps or reps < 0:
        raise MethodIncompatibility(
            f"{fn}: reps must be a non-negative integer, got {reps!r}."
        )
    lags, reps = int(lags), int(reps)
    long = panel_series(data, variable, id, time, fn)
    wide = long.pivot(index="period", columns="unit", values="value").sort_index()
    L = wide.to_numpy(dtype=float)
    T, N = L.shape
    if N < 2:
        raise DataInsufficient(f"{fn}: needs at least two units, got {N}.")
    tvals, rows, dropped = _cadf_tstats(L, lags, type)
    omitted: Dict[str, list[str]] = {}
    if dropped:
        names = _bar_names(lags)
        omitted = {
            str(wide.columns[i]): [names[j] for j in js] for i, js in dropped.items()
        }
        hit = {j for js in dropped.values() for j in js}
        which = [nm for j, nm in enumerate(names) if j in hit]
        warnings.warn(
            f"{fn}: the period means {which} are numerically "
            + ("constant" if type in ("drift", "trend") else "zero")
            + f" (rounding noise, at most {_BAR_ZERO_RTOL:g} times the values "
            f"they average) in the CADF regressions of {len(dropped)} of {N} "
            "unit(s); they are omitted as collinear, as Stata's regress "
            "omits them. This happens with residuals that average to zero "
            "in every period (pooled CCE). R's cipstest keeps them, and its "
            "statistic then depends on the rounding noise.",
            UserWarning,
            stacklevel=2,
        )
    failed = [u for u, t in zip(wide.columns, tvals) if not np.isfinite(t)]
    if failed:
        raise DataInsufficient(
            f"{fn}: the CADF regression could not be run for {len(failed)} "
            f"unit(s) (too few periods for lags={lags} and type={type!r}, or "
            f"collinear regressors; first: {failed[:5]}).",
            recovery_hint="Lower lags or drop the short units.",
            diagnostics={"units": failed[:20]},
        )
    stat = float(np.mean(tvals))

    details: Dict[str, Any] = {"type": type, "reps": reps, "seed": seed, "rows": rows}
    if omitted:
        details["omitted_means"] = omitted
    p_value = float("nan")
    if reps > 0:
        rng = np.random.default_rng(seed)
        mask = np.isnan(L)
        sims = np.empty(reps)
        for r in range(reps):
            walk = np.cumsum(rng.standard_normal((T, N)), axis=0)
            walk[mask] = np.nan
            tv, _, _ = _cadf_tstats(walk, lags, type)
            sims[r] = np.nanmean(tv)
        p_value = float((1 + np.sum(sims <= stat)) / (reps + 1))
        details["critical_values"] = {
            "1%": float(np.quantile(sims, 0.01)),
            "5%": float(np.quantile(sims, 0.05)),
            "10%": float(np.quantile(sims, 0.10)),
        }
    else:
        details["p_value_note"] = "not simulated (reps=0)"
    return PanelUnitRootResult(
        test_type="Pesaran CIPS",
        statistic=stat,
        p_value=p_value,
        n_units=N,
        n_periods=T,
        individual_stats=pd.Series(tvals, index=wide.columns, name="cadf_t"),
        lags=lags,
        details=details,
    )
