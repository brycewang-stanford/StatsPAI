"""Exogenous variables of a VAR: which rows are estimated on, and the
future values a forecast needs.

An exogenous variable enters each equation contemporaneously only, so a row
in which it is missing cannot be *estimated on* but can still supply the
lags of the endogenous variables for the rows after it. Stata's ``var ...,
exog()`` uses the sample the same way.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = [
    "estimation_sample",
    "future_exog",
    "lagged_future",
    "sample_start",
    "with_exog_lags",
]


def estimation_sample(
    data: pd.DataFrame,
    variables: Sequence[str],
    exog_names: Sequence[str],
    lags: int,
    who: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Levels and exogenous values of the estimation sample.

    Returns ``(levels, exog)``: ``levels`` is the unbroken stretch of the
    endogenous variables whose first ``lags`` rows are the pre-sample lags,
    and ``exog`` holds the exogenous variables on the remaining rows (shape
    ``(len(levels) - lags, n_exog)``).

    The endogenous variables decide the stretch (leading and trailing
    incomplete rows are trimmed, a gap inside is refused). The exogenous
    variables then trim only the rows that would be estimated on: a row
    missing an exogenous value at the start still serves as a lag. A missing
    exogenous value strictly inside the estimation rows is refused (Stata
    skips that row and counts it in ``e(N_gaps)``; the fit here keeps its
    estimation rows consecutive).
    """
    from .var import _consecutive_rows

    variables = list(variables)
    exog_names = list(exog_names)
    endog = _consecutive_rows(data[variables], who)
    levels = endog.to_numpy(dtype=float)
    n = levels.shape[0]
    if not exog_names:
        return levels, np.empty((max(n - lags, 0), 0))
    # position of the endogenous stretch inside ``data``
    ok_endog = data[variables].notna().all(axis=1).to_numpy()
    first = int(np.flatnonzero(ok_endog)[0])
    x_all = data[exog_names].to_numpy(dtype=float)[first : first + n]
    if n <= lags:
        return levels, x_all[lags:]
    ok = ~np.isnan(x_all[lags:]).any(axis=1)
    if not ok.any():
        raise DataInsufficient(
            f"{who}: no row has every exogenous variable observed together "
            f"with {lags} lag(s) of the endogenous variables.",
            recovery_hint="Check the exog columns for missing values.",
        )
    kept = np.flatnonzero(ok)
    lo, hi = int(kept[0]), int(kept[-1])
    holes = np.flatnonzero(~ok[lo : hi + 1]) + lo
    if holes.size:
        position = first + lags + int(holes[0])
        raise MethodIncompatibility(
            f"{who}: {holes.size} row(s) inside the sample have a missing "
            f"exogenous value (first at position {position}, index label "
            f"{data.index[position]!r}). The endogenous lags around it are "
            "observed, but the fit, its forecasts and its bootstrap assume "
            "consecutive estimation rows, so a gap is not supported (Stata's "
            "`var` skips such a row and reports it in e(N_gaps)).",
            recovery_hint="Use a stretch of the sample without gaps, or "
            "fill the missing values before calling.",
            diagnostics={
                "n_missing_rows": int(holes.size),
                "positions": (holes[:20] + first + lags).tolist(),
            },
        )
    # rows lo .. hi are estimated on; the ``lags`` rows before lo are lags
    return levels[lo : hi + 1 + lags], x_all[lags + lo : lags + hi + 1]


def sample_start(
    data: pd.DataFrame,
    variables: Sequence[str],
    exog_names: Sequence[str],
    lags: int,
) -> int:
    """Position in ``data`` of the first row of :func:`estimation_sample`."""
    first = int(np.flatnonzero(data[list(variables)].notna().all(axis=1).to_numpy())[0])
    if exog_names:
        ok = data[list(exog_names)].notna().all(axis=1).to_numpy()[first + lags :]
        first += int(np.flatnonzero(ok)[0])
    return first


def with_exog_lags(
    data: pd.DataFrame, names: Sequence[str], lags: int, who: str
) -> Tuple[pd.DataFrame, List[str]]:
    """``data`` with the columns ``L1.x``, ..., ``L<lags>.x`` of every
    exogenous variable, and the names in the order ``x``, ``L1.x``, ..."""
    if isinstance(lags, bool) or int(lags) != lags or lags < 0:
        raise MethodIncompatibility(
            f"{who}: exog_lags must be a non-negative integer, got {lags!r}.",
            recovery_hint="exog_lags=1 adds the first lag.",
        )
    lags = int(lags)
    names = [str(v) for v in names]
    if lags == 0:
        return data, names
    if not names:
        raise MethodIncompatibility(
            f"{who}: exog_lags={lags} without exog=.",
            recovery_hint="Name the exogenous variables in exog=.",
        )
    from ._forecast_common import require_time_order

    require_time_order(data.index, fn=who)
    out = data.copy()
    labels = list(names)
    for j in range(1, lags + 1):
        for v in names:
            label = f"L{j}.{v}"
            if label in data.columns:
                raise MethodIncompatibility(
                    f"{who}: the data already have a column {label!r}.",
                    recovery_hint="Rename it, or drop exog_lags= and name the "
                    "lag columns in exog=.",
                )
            out[label] = data[v].shift(j)
            labels.append(label)
    return out, labels


def lagged_future(
    base: List[str], lags: int, last_row: np.ndarray, exog: Any, steps: int
) -> np.ndarray:
    """Future regressors ``x, L1.x, ..., L<lags>.x`` from the future values
    of ``x`` and the last row of the estimation sample."""
    k = len(base)
    new = future_exog(base, exog, steps)
    past = np.asarray(last_row, dtype=float).reshape(lags + 1, k)[::-1]
    path = np.vstack([past, new])
    return np.hstack(
        [path[lags + 1 - j : lags + 1 - j + steps] for j in range(lags + 1)]
    )


def future_exog(names: List[str], exog: Any, steps: int) -> np.ndarray:
    """``steps x len(names)`` future values of the exogenous variables of a
    VAR, from what the caller passed to ``forecast(exog=)``."""
    k_x = len(names)
    if not k_x:
        if exog is not None:
            raise MethodIncompatibility(
                "forecast: exog was given but the VAR has no exogenous variables.",
                recovery_hint="Drop exog=.",
            )
        return np.empty((steps, 0))
    if exog is None:
        raise MethodIncompatibility(
            "forecast: the VAR has exogenous variables "
            f"({', '.join(names)}); their future values are not known "
            "unless passed as exog=.",
            recovery_hint="Pass exog= with one row per forecast period and "
            f"one column per exogenous variable ({', '.join(names)}), as a "
            "DataFrame with those column names or an array in that order.",
            diagnostics={"exog_names": list(names)},
        )
    if isinstance(exog, pd.DataFrame):
        absent = [c for c in names if c not in exog.columns]
        if absent:
            raise MethodIncompatibility(
                f"forecast: exog lacks the column(s) {absent}.",
                recovery_hint="Name the columns as in the fit: " f"{', '.join(names)}.",
                diagnostics={"missing": absent},
            )
        values = exog[names].to_numpy(dtype=float)
    else:
        if isinstance(exog, pd.Series):
            exog = exog.to_numpy()
        try:
            values = np.asarray(exog, dtype=float)
        except (TypeError, ValueError) as err:
            raise MethodIncompatibility(
                f"forecast: exog is not numeric ({err}).",
                recovery_hint="Pass a numeric array or DataFrame.",
            ) from err
        if values.ndim == 1 and k_x == 1:
            values = values.reshape(-1, 1)
    if values.shape != (steps, k_x):
        raise MethodIncompatibility(
            f"forecast: exog has shape {values.shape}; ({steps}, {k_x}) is "
            "needed (one row per forecast period, one column per exogenous "
            "variable).",
            recovery_hint="Pass exactly `steps` rows of future values.",
            diagnostics={"shape": list(values.shape), "needed": [steps, k_x]},
        )
    if np.isnan(values).any():
        raise MethodIncompatibility(
            "VAR forecast: exog has missing values in the forecast rows.",
            recovery_hint="Every future period needs a value of every "
            "exogenous variable.",
        )
    return np.asarray(values, dtype=float)
