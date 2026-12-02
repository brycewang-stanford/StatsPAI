"""Linear interpolation of one variable on another (Stata's ``ipolate``).

``sp.ipolate(df, "y", "x")`` is ``ipolate y x, generate(new)``: the missing
values of ``y`` are filled along the line through the two observed points
whose ``x`` bracket the row. The rules are those of ``[D] ipolate``, checked
against Stata 18 (``tests/test_book_chen_panel.py``):

- the points are the rows where both ``y`` and ``x`` are observed; rows that
  share an ``x`` enter as one point at their mean ``y``, and every row at
  that ``x`` gets the mean, the observed ones included;
- outside the range of the observed ``x`` the result is missing, unless
  ``epolate=True`` extends the first and the last segment;
- a row with a missing ``x`` gets missing; a group with a single point gets
  that point at its ``x`` and nothing else, with or without ``epolate``;
- with ``by`` all of this is done within groups.

This is the implementation the ``ipolate`` step of ``sp.stata`` uses.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..exceptions import MethodIncompatibility

__all__ = ["ipolate", "ipolate_values"]


def ipolate_values(y: np.ndarray, x: np.ndarray, epolate: bool = False) -> np.ndarray:
    """``ipolate`` on arrays: ``y`` interpolated on ``x`` (one group)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.full(len(y), np.nan)
    known = ~np.isnan(y) & ~np.isnan(x)
    if not known.any():
        return out
    # rows that share an x enter as one point at their mean y
    xs, inverse = np.unique(x[known], return_inverse=True)
    ys = np.bincount(inverse, weights=y[known]) / np.bincount(inverse)
    ok = ~np.isnan(x)
    inside = ok & (x >= xs[0]) & (x <= xs[-1])
    out[inside] = np.interp(x[inside], xs, ys)
    if epolate and len(xs) > 1:
        lo, hi = ok & (x < xs[0]), ok & (x > xs[-1])
        out[lo] = ys[0] + (x[lo] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
        out[hi] = ys[-1] + (x[hi] - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return out


def ipolate(
    data: pd.DataFrame,
    y: str,
    x: str,
    by: Union[str, Sequence[str], None] = None,
    epolate: bool = False,
    generate: Optional[str] = None,
) -> Union[pd.Series, pd.DataFrame]:
    """Fill the missing values of ``y`` by linear interpolation on ``x``.

    Stata's ``ipolate y x, generate(new) [epolate] [by(groups)]``.

    Parameters
    ----------
    data : pd.DataFrame
        The data. It is not modified.
    y : str
        The variable to interpolate (numeric).
    x : str
        The variable to interpolate on (numeric): a year, a dose, a
        distance. The rows need not be sorted.
    by : str or list of str, optional
        Interpolate within the groups these columns define (``by()``). Rows
        with a missing group value form a group, as in Stata.
    epolate : bool, default False
        Also extrapolate: rows whose ``x`` lies outside the range of the
        observed points continue the first or the last segment. Without it
        they are missing.
    generate : str, optional
        Name of the new column. Given, a copy of ``data`` with that column
        is returned (Stata's ``generate(new)``; the name must be new).
        Left out, the interpolated values are returned as a Series.

    Returns
    -------
    pd.Series or pd.DataFrame
        The interpolated variable, indexed like ``data`` and named ``y``;
        or, with ``generate=``, a copy of ``data`` with the new column.

    Raises
    ------
    ColumnNotFound
        ``y``, ``x`` or a ``by`` column is not in ``data``.
    MethodIncompatibility
        ``y`` or ``x`` is not numeric, or ``generate`` names an existing
        column.

    Notes
    -----
    The points are the rows where ``y`` and ``x`` are both observed. Rows
    that share an ``x`` (within a group) enter as one point at the mean of
    their ``y``, and all of them, the observed ones included, get that
    mean. Elsewhere an observed ``y`` is returned as it is. A row with a
    missing ``x`` gets a missing value. A group with one point only has no
    line to follow: its other rows stay missing, with ``epolate`` too.

    ``numpy.interp`` differs on each of these: it needs sorted, distinct
    ``x`` and holds the end values constant outside the range.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"year": [2000, 2001, 2002, 2003, 2004],
    ...                    "gdp": [10.0, np.nan, 14.0, np.nan, np.nan]})
    >>> sp.ipolate(df, "gdp", "year").tolist()
    [10.0, 12.0, 14.0, nan, nan]
    >>> sp.ipolate(df, "gdp", "year", epolate=True).tolist()
    [10.0, 12.0, 14.0, 16.0, 18.0]
    >>> sp.ipolate(df, "gdp", "year", generate="gdp_i").columns.tolist()
    ['year', 'gdp', 'gdp_i']
    """
    groups: List[str] = [] if by is None else [by] if isinstance(by, str) else list(by)
    named = {"y": y, "x": x, **{f"by[{i}]": g for i, g in enumerate(groups)}}
    check_columns(data, named, function="sp.ipolate")
    for label, name in (("y", y), ("x", x)):
        col = data[name]
        if pd.api.types.is_bool_dtype(col) or not pd.api.types.is_numeric_dtype(col):
            raise MethodIncompatibility(
                f"sp.ipolate: {label}={name!r} is not numeric " f"(dtype {col.dtype}).",
                recovery_hint="Interpolation needs numbers on both axes; "
                "convert a date to a number of periods (df[t].dt.year, or "
                "a Period's ordinal) first.",
                diagnostics={"column": name, "dtype": str(col.dtype)},
            )
    if generate is not None and generate in data.columns:
        raise MethodIncompatibility(
            f"sp.ipolate: generate={generate!r} is already a column of the " "data.",
            recovery_hint="Choose a new name; Stata's generate() does not "
            "overwrite either.",
            diagnostics={"generate": generate},
        )
    yv = data[y].to_numpy(dtype=float, na_value=np.nan)
    xv = data[x].to_numpy(dtype=float, na_value=np.nan)
    if not groups:
        out = ipolate_values(yv, xv, epolate)
    else:
        out = np.full(len(data), np.nan)
        keys = [data[g].to_numpy() for g in groups]
        # positions, not labels: the index of ``data`` may repeat
        grouped = pd.Series(np.arange(len(data))).groupby(
            [pd.Series(k) for k in keys], dropna=False, sort=False
        )
        for rows in grouped.indices.values():
            out[rows] = ipolate_values(yv[rows], xv[rows], epolate)
    result = pd.Series(out, index=data.index, name=y)
    if generate is None:
        return result
    frame = data.copy()
    frame[generate] = out
    return frame
