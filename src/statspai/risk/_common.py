"""Input checks shared by the risk functions."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility

Tail = Literal["upper", "lower"]


def as_returns(x: Any, function: str) -> np.ndarray:
    """A finite 1-D float array; missing or infinite values raise."""
    if isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise MethodIncompatibility(
                f"{function}: pass one series, not a DataFrame with "
                f"{x.shape[1]} columns.",
                recovery_hint="Select the column, e.g. df['ret'].",
            )
        x = x.iloc[:, 0]
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = arr.reshape(-1) if arr.size == max(arr.shape, default=0) else arr
    if arr.ndim != 1:
        raise MethodIncompatibility(
            f"{function}: expected a one-dimensional series, got shape {arr.shape}.",
            recovery_hint="Pass a 1-D array or a pandas Series.",
        )
    if arr.size == 0:
        raise DataInsufficient(
            f"{function}: the series is empty.",
            recovery_hint="Pass a non-empty series.",
        )
    bad = ~np.isfinite(arr)
    if bad.any():
        raise DataInsufficient(
            f"{function}: {int(bad.sum())} missing or infinite value(s) in the series.",
            recovery_hint="Drop them first, e.g. series.dropna().",
            diagnostics={"n_bad": int(bad.sum())},
        )
    return arr


def check_alpha(alpha: Any, function: str, tail: bool = False) -> float:
    """``alpha`` in (0, 1); with ``tail=True`` also not 0.5."""
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        raise MethodIncompatibility(
            f"{function}: alpha must be a number in (0, 1), got {alpha!r}.",
            recovery_hint="Use e.g. alpha=0.05 (lower tail) or 0.99 (upper tail).",
        ) from None
    if not 0.0 < a < 1.0:
        raise MethodIncompatibility(
            f"{function}: alpha={a} is outside (0, 1).",
            recovery_hint="Use e.g. alpha=0.05 (lower tail) or 0.99 (upper tail).",
        )
    if tail and a == 0.5:
        raise MethodIncompatibility(
            f"{function}: alpha=0.5 names no tail.",
            recovery_hint="Use a small alpha (lower tail) or a large one (upper tail).",
        )
    return a


def portfolio_returns(x: Any, portfolio_weights: Any, function: str) -> Any:
    """``x`` itself, or the portfolio return ``X @ w`` of a multi-column ``x``.

    With ``portfolio_weights=None`` the input is returned unchanged (and
    later checked as one series). Otherwise ``x`` must hold one column per
    asset (a DataFrame or a 2-D array) and ``portfolio_weights`` one finite
    weight per column; rows with a missing return raise.
    """
    if portfolio_weights is None:
        return x
    w = np.asarray(portfolio_weights, dtype=float).reshape(-1)
    index = x.index if isinstance(x, (pd.DataFrame, pd.Series)) else None
    mat = np.asarray(x, dtype=float)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.ndim != 2 or mat.shape[1] != w.size:
        raise MethodIncompatibility(
            f"{function}: portfolio_weights has {w.size} weight(s) but the "
            f"returns have shape {mat.shape}; pass one column per asset.",
            recovery_hint="Pass a DataFrame with one column per asset and "
            "one weight per column.",
            diagnostics={"n_weights": int(w.size), "shape": list(mat.shape)},
        )
    if not np.all(np.isfinite(w)):
        raise MethodIncompatibility(
            f"{function}: portfolio_weights must be finite.",
            recovery_hint="Pass numeric portfolio weights.",
        )
    port = as_returns(mat.reshape(-1), function).reshape(mat.shape) @ w
    return pd.Series(port, index=index) if index is not None else port


def tail_series(x: Any, tail: str, function: str) -> np.ndarray:
    """The series whose upper tail is modelled: ``x`` or ``-x``."""
    if tail not in ("upper", "lower"):
        raise MethodIncompatibility(
            f"{function}: tail={tail!r} must be 'upper' or 'lower'.",
            recovery_hint="'upper' models large values (losses); 'lower' "
            "models small values (negative returns) through -x.",
        )
    data = as_returns(x, function)
    return -data if tail == "lower" else data
