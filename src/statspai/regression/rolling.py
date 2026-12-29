"""Rolling and recursive least squares.

The same regression is fitted on a window that moves through the sample,
or on a sample that grows from a fixed start. The path of the
coefficients shows whether a relation is stable: a rolling market beta, or
the coefficients of a forecasting equation over time.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._call_record import records_call
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._projection import recentre
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["rolling"]

_VCE = ("nonrobust", "hc0", "hc1", "hc2", "hc3")


def _window_fit(X: np.ndarray, y: np.ndarray, vce: str) -> Optional[dict]:
    """OLS on one window; None when the design is rank deficient there."""
    n, k = X.shape
    X, shift = recentre(X)
    XtX = X.T @ X
    if _matrix_rank(XtX) < k:
        return None
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    rss = float(e @ e)
    df = n - k
    if vce == "nonrobust":
        V = XtX_inv * (rss / df) if df > 0 else np.full((k, k), np.nan)
    else:
        w = e**2
        if vce in ("hc2", "hc3"):
            h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
            w = w / (1.0 - h) ** (1 if vce == "hc2" else 2)
        V = XtX_inv @ ((X * w[:, None]).T @ X) @ XtX_inv
        if vce == "hc1":
            V = V * (n / df) if df > 0 else np.full((k, k), np.nan)
    if shift is not None:  # back to the columns as given
        beta, V = shift @ beta, shift @ V @ shift.T
    centred = y - y.mean()
    tss = float(centred @ centred)
    return {
        "beta": beta,
        "se": np.sqrt(np.diag(V)),
        "r2": 1.0 - rss / tss if tss > 0 else np.nan,
        "rmse": np.sqrt(rss / df) if df > 0 else np.nan,
    }


def _periods(data: pd.DataFrame, time: str, id: Optional[str]) -> pd.DataFrame:
    """The integer periods (and units) of the rows, checked for repeats."""
    missing = [c for c in (time, id) if c is not None and c not in data.columns]
    if missing:
        raise MethodIncompatibility(f"rolling: no column {missing[0]!r} in data.")
    raw = pd.to_numeric(data[time], errors="coerce").to_numpy(dtype=float)
    if (
        pd.api.types.is_datetime64_any_dtype(data[time])
        or not np.isfinite(raw).all()
        or (raw != np.floor(raw)).any()
    ):
        raise MethodIncompatibility(
            f"rolling: time={time!r} must be an integer period without missing "
            "values, so that a window has a length.",
            recovery_hint="Number the periods, e.g. year * 12 + month.",
        )
    unit = np.zeros(len(data)) if id is None else data[id].to_numpy()
    if id is not None and pd.isna(unit).any():
        raise MethodIncompatibility(f"rolling: id={id!r} has missing values.")
    clock = pd.DataFrame({"unit": unit, "t": raw.astype(np.int64)})
    if clock.duplicated().any():
        raise MethodIncompatibility(
            f"rolling: {time!r} repeats "
            + ("within a unit." if id is not None else "in the series."),
            recovery_hint="Pass id= for a panel, or drop the repeated rows.",
        )
    return clock


def _period_windows(
    clock: pd.DataFrame,
    rows: pd.Index,
    window: int,
    step: int,
    recursive: bool,
    id: Optional[str],
) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
    """Positions in the estimation sample of each window of periods."""
    t = clock["t"].to_numpy()
    unit = pd.Series(clock["unit"])
    used_t = t[rows]
    out: List[Tuple[np.ndarray, Dict[str, Any]]] = []
    for u, member in unit.groupby(unit, sort=True):
        span = t[member.index]
        first, last = int(span.min()), int(span.max())
        mine = np.flatnonzero((unit.to_numpy() == u)[rows])
        mine = mine[np.argsort(used_t[mine])]
        for end in range(first + window - 1, last + 1, step):
            start = first if recursive else end - window + 1
            inside = (used_t[mine] >= start) & (used_t[mine] <= end)
            label: Dict[str, Any] = {} if id is None else {id: u}
            label.update({"start": start, "end": end})
            out.append((mine[inside], label))
    return out


@records_call("rolling")
def rolling(
    formula: str,
    data: pd.DataFrame,
    window: int,
    *,
    step: int = 1,
    recursive: bool = False,
    vce: str = "nonrobust",
    time: Optional[str] = None,
    id: Optional[str] = None,
) -> pd.DataFrame:
    """Rolling or recursive least squares.

    Fits ``formula`` by OLS on each window of ``window`` consecutive
    observations, moving ``step`` observations at a time. With
    ``recursive=True`` the start stays at the first observation and the
    sample grows instead (recursive least squares, Stata ``rolling,
    recursive``).

    Parameters
    ----------
    formula : str
        Regression formula, as for :func:`statspai.regress`.
    data : pandas.DataFrame
        Observations in time order.
    window : int
        Complete observations (rows left after listwise deletion of
        missing values) in each window; with ``recursive=True``, in the
        first. Not a span of time: see Notes.
    step : int, default 1
        Observations between the ends of consecutive windows.
    recursive : bool, default False
        Keep the start fixed and let the sample grow.
    vce : {'nonrobust', 'hc0', 'hc1', 'hc2', 'hc3'}, default 'nonrobust'
        Covariance estimator of the standard errors in each window.
    time : str, optional
        An integer period column. Windows are then ``window`` consecutive
        *periods*, as Stata's ``rolling, window(#)`` after ``tsset``: a gap
        in the series, or a row with a missing value, leaves its window
        with fewer observations instead of stretching it. ``step`` counts
        periods as well. The rows need not be sorted.
    id : str, optional
        Panel unit. The windows run within each unit, from its first to its
        last period (Stata ``rolling`` after ``xtset``). Needs ``time=``.

    Returns
    -------
    pandas.DataFrame
        One row per window, indexed by the label of its last observation.
        Columns ``start`` and ``end`` (index labels of the first and last
        observation), ``nobs``, one column per coefficient under its name,
        one per standard error under ``se_<name>``, then ``r2`` and
        ``rmse``. ``attrs`` records ``window``, ``step``, ``recursive``,
        ``vce``, ``formula``, ``params`` (the coefficient names) and
        ``omitted``: regressors collinear in the full sample, which are
        left out of the output with a warning. With ``time=``, ``start``
        and ``end`` are periods and ``nobs`` the observations found between
        them; with ``id=`` a first column names the unit and the index is a
        plain counter.

    Notes
    -----
    Windows are counted over the rows the regression can use. A row with a
    missing value in any variable is dropped first, so with gaps inside
    the sample a window spans more calendar time than ``window`` rows; the
    ``start`` and ``end`` columns show what each window covers. Stata's
    ``rolling, window(#)`` counts periods of the ``tsset`` time variable
    instead; ``time=`` gives its windows. A window with fewer observations
    than coefficients is kept with missing coefficients, and one with
    exactly as many has no standard errors (Stata prints zeros there).

    .. versionchanged:: 1.62.0
       ``time=`` and ``id=`` were added.

    A window in which the regressors are collinear -- a dummy that is
    constant there, say -- has no unique fit. Its coefficients are returned
    as missing and a warning counts such windows.

    Each window is a separate regression on few observations, so the
    paths are noisy, and consecutive windows share all but ``step``
    observations, so their estimates move together. A drift in the path is
    not by itself evidence of instability; :func:`statspai.cusum_test` and
    :func:`statspai.structural_break` test it.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 120
    >>> market = rng.normal(size=n)
    >>> beta = np.where(np.arange(n) < 60, 0.8, 1.4)
    >>> df = pd.DataFrame({"market": market})
    >>> df["stock"] = beta * market + rng.normal(scale=0.3, size=n)
    >>> path = sp.rolling("stock ~ market", df, window=36)
    >>> path.shape[0]  # 120 - 36 + 1 windows
    85
    >>> bool(path["market"].iloc[0] < path["market"].iloc[-1])
    True
    """
    from .ols import regress

    if vce not in _VCE:
        raise MethodIncompatibility(
            f"rolling: vce must be one of {_VCE}, got {vce!r}.",
            recovery_hint="Use 'nonrobust' or 'hc1'.",
        )
    window, step = int(window), int(step)
    if step < 1:
        raise MethodIncompatibility("rolling: step must be at least 1.")

    if id is not None and time is None:
        raise MethodIncompatibility(
            "rolling: id= needs time=, the period column the windows run over.",
        )
    clock = None
    if time is not None:
        clock = _periods(data, time, id)
        data = data.reset_index(drop=True)

    # One full-sample fit builds the design: the formula's transformations
    # (lags, powers, categorical terms) are applied to the whole series, as
    # they must be, and then sliced.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = regress(formula, data)
    info = full.data_info
    omitted = list(full.model_info.get("omitted") or [])
    if omitted:
        # the full-sample fit left them out, and with them their columns
        # of the output: say so, the fit's own note was silenced above
        warnings.warn(
            "rolling: "
            + "; ".join(
                (
                    f"note: {o['variable']} omitted because of collinearity "
                    f"({o['reason']})"
                    if isinstance(o, dict)
                    else f"note: {o} omitted because of collinearity"
                )
                for o in omitted
            )
            + " in the full sample. The paths are those of the remaining "
            "regressors.",
            UserWarning,
            stacklevel=2,
        )
    X = np.asarray(info["X"], dtype=float)
    y = np.asarray(info["y"], dtype=float).ravel()
    names: List[str] = [str(c) for c in full.params.index]
    if X.shape[1] != len(names):
        raise MethodIncompatibility(
            "rolling: the regressors are collinear in the full sample.",
            recovery_hint="Drop the redundant term from the formula.",
            diagnostics={"omitted": full.model_info.get("omitted")},
        )
    n, k = X.shape
    if window <= k:
        raise DataInsufficient(
            f"rolling: a window of {window} observations cannot fit "
            f"{k} coefficients.",
            recovery_hint=f"Use window > {k}.",
        )
    if clock is None and window > n:
        raise DataInsufficient(
            f"rolling: window={window} exceeds the {n} usable observations.",
            recovery_hint="Use a shorter window.",
        )
    labels: Any = info.get("sample_index")
    if labels is None or len(labels) != n:
        labels = data.index if len(data.index) == n else pd.RangeIndex(n)
    labels = pd.Index(labels)

    rows = []
    n_singular = n_thin = 0
    if clock is None:
        windows = [
            (
                np.arange(0 if recursive else end - window, end),
                {
                    "start": labels[0 if recursive else end - window],
                    "end": labels[end - 1],
                },
            )
            for end in range(window, n + 1, step)
        ]
    else:
        windows = _period_windows(clock, labels, window, step, recursive, id)
        if not windows:
            raise DataInsufficient(
                f"rolling: window={window} periods is longer than the series.",
                recovery_hint="Use a shorter window.",
            )
    for take, row in windows:
        fit = _window_fit(X[take], y[take], vce) if len(take) >= k else None
        row["nobs"] = len(take)
        if len(take) < k:
            n_thin += 1
        elif fit is None:
            n_singular += 1
        if fit is None:
            beta = se = np.full(k, np.nan)
            r2 = rmse = np.nan
        else:
            beta, se, r2, rmse = fit["beta"], fit["se"], fit["r2"], fit["rmse"]
        row.update(dict(zip(names, beta)))
        row.update({f"se_{nm}": s for nm, s in zip(names, se)})
        row["r2"], row["rmse"] = r2, rmse
        rows.append(row)
    if n_singular:
        warnings.warn(
            f"rolling: the regressors are collinear in {n_singular} of "
            f"{len(rows)} windows; their coefficients are missing.",
            UserWarning,
            stacklevel=2,
        )
    if n_thin:
        warnings.warn(
            f"rolling: {n_thin} of {len(rows)} windows hold fewer than {k} "
            "observations; their coefficients are missing.",
            UserWarning,
            stacklevel=2,
        )
    if id is not None:
        out = pd.DataFrame(rows)
    else:
        index_name = labels.name if clock is None else time
        out = pd.DataFrame(
            rows, index=pd.Index([r["end"] for r in rows], name=index_name)
        )
    out.attrs.update(
        {
            "window": window,
            "step": step,
            "recursive": bool(recursive),
            "time": time,
            "id": id,
            "vce": vce,
            "formula": formula,
            "params": names,
            "omitted": omitted,
        }
    )
    return out
