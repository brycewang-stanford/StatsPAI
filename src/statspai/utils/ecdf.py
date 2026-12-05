"""Empirical cumulative distribution function (Stata ``cumul``, R ``ecdf``)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["ecdf"]


def ecdf(data: Any, x: Optional[str] = None) -> pd.DataFrame:
    """Empirical distribution function of one variable.

    ``F(v)`` is the share of non-missing observations at or below ``v``,
    R's ``ecdf(x)(v)`` and Stata's ``cumul x, generate(F) equal``.

    Parameters
    ----------
    data : pandas.DataFrame, Series or array-like
        The data; a DataFrame needs ``x``.
    x : str, optional
        Column of ``data`` when it is a DataFrame.

    Returns
    -------
    pandas.DataFrame
        One row per distinct value, in increasing order: ``value``,
        ``freq`` (observations at the value), ``cum_freq`` and ``ecdf``
        (``cum_freq / n``). ``attrs['n']`` is the number of non-missing
        observations and ``attrs['n_missing']`` the number dropped. To
        evaluate ``F`` at other points ``t`` use
        ``np.searchsorted(out["value"], t, side="right")`` to index
        ``out["ecdf"]`` (0 below the smallest value).

    Raises
    ------
    MethodIncompatibility
        A non-numeric variable, or a DataFrame without ``x``.
    DataInsufficient
        No non-missing observation.

    Examples
    --------
    >>> import statspai as sp
    >>> out = sp.ecdf([3, 1, 2, 2, 5])
    >>> out["ecdf"].tolist()
    [0.2, 0.6, 0.8, 1.0]
    """
    if isinstance(data, pd.DataFrame):
        if x is None:
            raise MethodIncompatibility(
                "ecdf: name the column with x= when data is a DataFrame.",
                recovery_hint="sp.ecdf(df, 'income')",
            )
        if x not in data.columns:
            raise ColumnNotFound.from_missing(
                {"x": x}, data.columns, message=f"ecdf: column {x!r} not in data."
            )
        series = data[x]
    else:
        if x is not None:
            raise MethodIncompatibility(
                "ecdf: x= names a column of a DataFrame.",
                recovery_hint="Pass the values alone, or a DataFrame and x=.",
            )
        series = pd.Series(np.asarray(data).ravel())
    if not pd.api.types.is_numeric_dtype(series):
        raise MethodIncompatibility(
            "ecdf: the variable is not numeric.",
            recovery_hint="Encode it as a number first.",
        )
    values = series.to_numpy(dtype=float)
    keep = ~np.isnan(values)
    if np.isinf(values[keep]).any():
        raise MethodIncompatibility(
            "ecdf: the variable holds infinite values.",
            recovery_hint="Set them to missing or drop them.",
        )
    v = values[keep]
    n = v.size
    if n == 0:
        raise DataInsufficient(
            "ecdf: no non-missing observations.", recovery_hint="Check the data."
        )
    uniq, counts = np.unique(v, return_counts=True)
    cum = np.cumsum(counts)
    out = pd.DataFrame(
        {"value": uniq, "freq": counts, "cum_freq": cum, "ecdf": cum / n}
    )
    out.attrs["n"] = int(n)
    out.attrs["n_missing"] = int((~keep).sum())
    return out
