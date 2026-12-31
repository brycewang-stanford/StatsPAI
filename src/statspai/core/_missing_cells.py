"""Missing values of frame columns, read once per fit from the arrays.

``DataFrame.notna().all(axis=1)`` and ``Series.isna().all()`` build several
pandas objects each. On a regression of a hundred rows those objects cost
more than the regression, and a loop over groups pays for them every time.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


def has_missing(column: pd.Series) -> bool:
    """``column.hasnans``."""
    dtype = column.dtype
    if isinstance(dtype, np.dtype):
        if dtype.kind in "biu":
            return False
        if dtype.kind == "f":
            return bool(np.isnan(column.to_numpy()).any())
    return bool(column.hasnans)


def all_missing(column: pd.Series) -> bool:
    """``column.isna().all()``: true for an empty column as well."""
    dtype = column.dtype
    if isinstance(dtype, np.dtype) and len(column):
        if dtype.kind in "biu":
            return False
        if dtype.kind == "f":
            values = column.to_numpy()
            return bool(np.isnan(values[0]) and np.isnan(values).all())
    return bool(column.isna().all())


def complete_rows(data: pd.DataFrame, columns: Sequence[Any]) -> np.ndarray:
    """``data[columns].notna().all(axis=1)`` as an array."""
    keep = np.ones(len(data), dtype=bool)
    for name in columns:
        column = data[name]
        if isinstance(column, pd.DataFrame):  # duplicated column name
            keep &= column.notna().all(axis=1).to_numpy()
            continue
        dtype = column.dtype
        if isinstance(dtype, np.dtype) and dtype.kind in "biu":
            continue
        if isinstance(dtype, np.dtype) and dtype.kind == "f":
            keep &= ~np.isnan(column.to_numpy())
        else:
            keep &= column.notna().to_numpy()
    return keep
