"""Forecast origin and in-sample predictions shared by ``VARResult`` and
``VECResult`` (Stata ``fcast compute, dynamic()`` and ``predict``)."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["forecast_origin", "require_kind", "stdp", "var_predict", "vec_predict"]


def forecast_origin(
    index: Any, n: int, first: int, dynamic: Any, who: str
) -> Tuple[int, list]:
    """Position (in the levels) of the first period to forecast.

    ``dynamic`` is the label of that period in the index of the data, as
    Stata's ``dynamic()``; ``None`` is the period after the sample. The
    periods ``first .. n - 1`` are the ones estimated on.
    """
    if dynamic is None:
        return n, []
    if index is None:
        raise MethodIncompatibility(
            f"{who}: this result does not carry the index of its data.",
            recovery_hint="Re-fit the model.",
        )
    index = pd.Index(index)
    if isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex)) and isinstance(
        dynamic, str
    ):
        try:
            dynamic = (
                pd.Timestamp(dynamic)
                if isinstance(index, pd.DatetimeIndex)
                else pd.Period(dynamic, freq=index.freq)
            )
        except ValueError:
            pass  # the lookup below reports it
    where = np.flatnonzero(index == dynamic)
    if where.size != 1 or where[0] < first:
        raise MethodIncompatibility(
            f"{who}: dynamic={dynamic!r} is not a period of the estimation "
            f"sample ({index[first]!r} to {index[-1]!r}).",
            recovery_hint="Give the index label of the first period to "
            "forecast; periods before the sample lack lags. Set the time "
            "column as the index of the data to use dates.",
            diagnostics={"first": str(index[first]), "last": str(index[-1])},
        )
    pos = int(where[0])
    return pos, list(index[pos:])


def require_kind(kind: str, allowed: Tuple[str, ...], who: str) -> None:
    if kind not in allowed:
        raise MethodIncompatibility(
            f"{who}: kind must be one of {list(allowed)}, got {kind!r}.",
            recovery_hint="kind='xb' gives the fitted values.",
        )


def stdp(X: np.ndarray, blocks: Any) -> np.ndarray:
    """``sqrt(x_t' V_i x_t)`` for the covariance ``V_i`` of each equation."""
    return np.column_stack(
        [np.sqrt(np.clip(np.sum((X @ V) * X, axis=1), 0.0, None)) for V in blocks]
    )


def _blocks(vcov: np.ndarray, k: int) -> list:
    m = vcov.shape[0] // k
    return [vcov[i * m : (i + 1) * m, i * m : (i + 1) * m] for i in range(k)]


def var_predict(result: Any, kind: str) -> pd.DataFrame:
    """See ``VARResult.predict``."""
    who = "VARResult.predict"
    require_kind(kind, ("xb", "residuals", "stdp"), who)
    if result._X is None or result._B is None:
        raise MethodIncompatibility(
            f"{who}: this result does not carry its data.",
            recovery_hint="Re-fit with sp.var(...).",
        )
    X, k = result._X, len(result.var_names)
    if kind == "xb":
        out = X @ result._B
    elif kind == "residuals":
        out = result._Y - X @ result._B
    else:
        out = stdp(X, _blocks(result.vcov.to_numpy(dtype=float), k))
    index = None if result._index is None else result._index[-X.shape[0] :]
    return pd.DataFrame(out, index=index, columns=result.var_names)


def vec_predict(result: Any, kind: str) -> pd.DataFrame:
    """See ``VECResult.predict``."""
    who = "VECResult.predict"
    require_kind(kind, ("xb", "residuals", "stdp", "ce", "levels"), who)
    X, names = result._X, list(result.var_names)
    T = X.shape[0]
    index = None if result._index is None else result._index[-T:]
    if kind == "ce":
        # dated t, while the equations use the relation at t - 1
        beta = result.beta
        Y = result._levels[-T:]
        out = Y @ beta.loc[names].to_numpy()
        if "_cons" in beta.index:
            out = out + beta.loc["_cons"].to_numpy()
        if "_trend" in beta.index:
            out = out + np.outer(np.arange(1, T + 1), beta.loc["_trend"])
        return pd.DataFrame(out, index=index, columns=list(beta.columns))
    if kind == "stdp":
        V = result.vcov.to_numpy(dtype=float)
        out = stdp(X, _blocks(V, len(names)))
    else:
        out = X @ result._B
        if kind == "residuals":
            out = result._dY - out
        elif kind == "levels":
            out = out + result._levels[-T - 1 : -1]
    columns = names if kind == "levels" else [f"D_{v}" for v in names]
    return pd.DataFrame(out, index=index, columns=columns)
