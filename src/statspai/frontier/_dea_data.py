"""Reading quantities for the DEA and StoNED functions."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["columns_of", "quantities", "unit_labels", "scales"]


def columns_of(value: Union[str, Sequence[str]], name: str, fn: str) -> List[str]:
    out = [value] if isinstance(value, str) else [str(v) for v in value]
    if not out:
        raise MethodIncompatibility(
            f"{fn}: {name} is empty.",
            recovery_hint=f"Name at least one column in {name}.",
        )
    if len(set(out)) != len(out):
        raise MethodIncompatibility(
            f"{fn}: {name} repeats a column.", recovery_hint="List each column once."
        )
    return out


def quantities(
    data: pd.DataFrame, cols: List[str], name: str, fn: str, positive: bool = False
) -> np.ndarray:
    """Finite nonnegative columns as a float matrix."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a DataFrame, got {type(data).__name__}.",
            recovery_hint="Put the units in rows and the quantities in columns.",
        )
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(missing, list(data.columns), context=fn)
    A: np.ndarray = (
        data[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    )
    if A.shape[0] == 0:
        raise DataInsufficient(f"{fn}: data has no rows.", recovery_hint="Pass units.")
    if not np.all(np.isfinite(A)):
        bad = [c for c, ok in zip(cols, np.isfinite(A).all(axis=0)) if not ok]
        raise DataInsufficient(
            f"{fn}: {name} {bad} have missing or infinite values. A unit without "
            "its quantities cannot be placed in the technology.",
            recovery_hint=f"data.dropna(subset={bad}) before the call.",
        )
    if np.any(A < 0) or (positive and np.any(A <= 0)):
        raise MethodIncompatibility(
            f"{fn}: {name} must be {'positive' if positive else 'nonnegative'}.",
            recovery_hint="Use quantities in levels, not logs or changes.",
        )
    return A


def unit_labels(data: pd.DataFrame, id: Optional[str], fn: str) -> pd.Index:
    if id is None:
        return data.index
    if id not in data.columns:
        raise ColumnNotFound.from_missing([id], list(data.columns), context=fn)
    labels = pd.Index(data[id], name=id)
    if labels.has_duplicates:
        raise MethodIncompatibility(
            f"{fn}: id={id!r} has repeated values; each row is one unit.",
            recovery_hint="Select one period, or use sp.malmquist(method='dea') "
            "for a panel.",
        )
    return labels


def scales(A: np.ndarray) -> np.ndarray:
    s = np.abs(A).mean(axis=0)
    return np.where(s > 0, s, 1.0)


# ------------------------------------------------------------------- result


def _peer_range(value: Any, fn: str) -> Tuple[float, float]:
    arr = np.asarray(value, dtype=float).ravel()
    low, high = (1 - arr[0], 1 + arr[0]) if arr.size == 1 else (arr[0], arr[-1])
    if arr.size > 2 or not (0 < low <= 1 <= high):
        raise MethodIncompatibility(
            f"{fn}: peer_range must be a number in [0, 1) or an interval around 1; "
            f"got {value!r}.",
            recovery_hint="Use peer_range=0.15 or peer_range=(0.8, 1.2).",
        )
    return float(low), float(high)
