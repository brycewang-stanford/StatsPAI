"""Linear and restricted cubic spline bases (Stata ``mkspline``).

* Linear splines with given knots ``k_1 < ... < k_{m}``: ``m + 1`` columns.
  The default coding gives each column the slope of its own segment
  (``v_1 = min(x, k_1)``, ``v_j = max(min(x, k_j), k_{j-1}) - k_{j-1}``,
  ``v_{m+1} = max(x, k_m) - k_m``); ``marginal=True`` gives ``x`` and the
  hinges ``max(x - k_j, 0)``, whose coefficients are the changes in slope.
  Instead of knots, ``n`` equal-width groups over the range of ``x`` or,
  with ``pctile=True``, ``n`` groups at its percentiles.
* Restricted cubic splines (``cubic=True``): linear beyond the outer knots,
  in Stata's scaling (each nonlinear column divided by ``(k_n - k_1)^2``),
  with knots at Harrell's default percentiles for ``nknots`` = 3 ... 7.

Percentiles are Stata's ``centile`` (which ``mkspline`` uses): rank ``R =
(N + 1) p / 100`` interpolated between the neighbouring order statistics.
Default cubic knots are then held within the 5th smallest and 5th largest
values, as Stata does.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["mkspline"]

#: Harrell's default knot percentiles (Stata ``mkspline, cubic``)
_HARRELL = {
    3: (10.0, 50.0, 90.0),
    4: (5.0, 35.0, 65.0, 95.0),
    5: (5.0, 27.5, 50.0, 72.5, 95.0),
    6: (5.0, 23.0, 41.0, 59.0, 77.0, 95.0),
    7: (2.5, 18.33, 34.17, 50.0, 65.83, 81.67, 97.5),
}


def _centile(x: np.ndarray, p: float) -> float:
    """Stata's ``centile`` of the sorted finite values ``x``: rank
    ``R = (N + 1) p / 100``, interpolated between neighbouring order
    statistics and held at the extremes."""
    n = x.size
    R = (n + 1) * p / 100.0
    i = int(np.floor(R))
    if i < 1:
        return float(x[0])
    if i >= n:
        return float(x[-1])
    return float(x[i - 1] + (R - i) * (x[i] - x[i - 1]))


def _knots_from(x: np.ndarray, n: int, pctile: bool) -> List[float]:
    if pctile:
        return [_centile(x, 100.0 * j / n) for j in range(1, n)]
    lo, hi = float(x[0]), float(x[-1])
    return [lo + j * (hi - lo) / n for j in range(1, n)]


def _cubic_basis(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    k = t.size
    scale = (t[-1] - t[0]) ** 2
    cols = [x]

    def cube(v: np.ndarray) -> np.ndarray:
        return np.where(v > 0, v, 0.0) ** 3

    for i in range(k - 2):
        col = (
            cube(x - t[i])
            - cube(x - t[k - 2]) * (t[k - 1] - t[i]) / (t[k - 1] - t[k - 2])
            + cube(x - t[k - 1]) * (t[k - 2] - t[i]) / (t[k - 1] - t[k - 2])
        ) / scale
        cols.append(col)
    return np.column_stack(cols)


def mkspline(
    data: pd.DataFrame,
    variable: str,
    knots: Optional[Sequence[float]] = None,
    n: Optional[int] = None,
    pctile: bool = False,
    marginal: bool = False,
    cubic: bool = False,
    nknots: int = 5,
    prefix: Optional[str] = None,
) -> pd.DataFrame:
    """
    Spline basis columns of a variable (Stata ``mkspline``).

    Parameters
    ----------
    data : pd.DataFrame
        Data holding ``variable``.
    variable : str
        The numeric variable to expand.
    knots : sequence of float, optional
        Knots in increasing order. Linear splines: Stata ``mkspline v1 12
        v2 16 v3 = x``. Cubic: Stata ``knots(numlist)`` (at least three).
    n : int, optional
        Linear splines with ``n`` groups instead of ``knots`` (Stata
        ``mkspline stub n = x``): knots at equal widths over the range of
        the variable, or at its percentiles with ``pctile=True``.
    pctile : bool, default False
        Place the ``n`` groups at percentiles (Stata ``pctile``).
    marginal : bool, default False
        Linear splines coded as ``x`` and the hinges ``max(x - k, 0)``
        (Stata ``marginal``): coefficients are changes in slope.
    cubic : bool, default False
        Restricted cubic spline (Stata ``cubic``): ``x`` and ``nknots - 2``
        nonlinear columns, linear below the first and above the last knot.
    nknots : int, default 5
        Number of knots of the cubic spline when ``knots`` is not given
        (3 to 7, at Harrell's percentiles as Stata).
    prefix : str, optional
        Column-name stub; default ``variable + "_sp"``. Columns are
        ``<prefix>1``, ``<prefix>2``, ...

    Returns
    -------
    pd.DataFrame
        The basis columns, indexed like ``data`` (missing where the
        variable is missing). ``.attrs['knots']`` holds the knots.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"educ": [8.0, 10, 12, 14, 16, 18]})
    >>> sp.mkspline(df, "educ", knots=[12]).to_numpy().tolist()
    [[8.0, 0.0], [10.0, 0.0], [12.0, 0.0], [12.0, 2.0], [12.0, 4.0], [12.0, 6.0]]
    >>> sp.mkspline(df, "educ", knots=[12], marginal=True)["educ_sp2"].tolist()
    [0.0, 0.0, 0.0, 2.0, 4.0, 6.0]
    """
    if variable not in data.columns:
        raise ColumnNotFound.from_missing(
            {"variable": variable},
            list(data.columns),
            message=f"mkspline: {variable!r} is not a column of data.",
        )
    if not pd.api.types.is_numeric_dtype(data[variable]):
        raise MethodIncompatibility(f"mkspline: {variable!r} must be numeric.")
    x_all = data[variable].to_numpy(dtype=float)
    ok = np.isfinite(x_all)
    xs = np.sort(x_all[ok])
    if xs.size < 2:
        raise DataInsufficient(
            f"mkspline: {variable!r} has fewer than two non-missing values."
        )
    stub = prefix if prefix is not None else f"{variable}_sp"
    if cubic:
        if marginal or n is not None or pctile:
            raise MethodIncompatibility(
                "mkspline(cubic=True) takes knots= or nknots=, not n= / "
                "pctile= / marginal=.",
            )
        if knots is None:
            if nknots not in _HARRELL:
                raise MethodIncompatibility(
                    f"mkspline: nknots must be 3 to 7, got {nknots!r} "
                    "(Stata: give knots() for other numbers).",
                )
            t = np.array([_centile(xs, p) for p in _HARRELL[nknots]])
            m = xs.size
            t[0] = max(t[0], _centile(xs, 500.0 / (m + 1)))
            t[-1] = min(t[-1], _centile(xs, 100.0 * (m - 4) / (m + 1)))
        else:
            t = np.asarray(knots, dtype=float)
            if t.size < 3:
                raise MethodIncompatibility(
                    "mkspline(cubic=True): at least three knots are needed."
                )
        if np.any(np.diff(t) <= 0):
            raise MethodIncompatibility(
                f"mkspline: cubic knots must be strictly increasing; got "
                f"{t.tolist()} (too few distinct values for this many knots?).",
            )
        basis = np.full((x_all.size, t.size - 1), np.nan)
        basis[ok] = _cubic_basis(x_all[ok], t)
    else:
        if (knots is None) == (n is None):
            raise MethodIncompatibility(
                "mkspline: give either knots= or n= for a linear spline.",
            )
        if knots is not None:
            if pctile:
                raise MethodIncompatibility(
                    "mkspline: pctile= applies with n=, not with knots=."
                )
            t = np.asarray(knots, dtype=float).reshape(-1)
        else:
            if n is None or isinstance(n, bool) or not float(n).is_integer() or n < 2:
                raise MethodIncompatibility(
                    f"mkspline: n must be an integer of at least 2; got {n!r}."
                )
            t = np.array(_knots_from(xs, int(n), pctile), dtype=float)
        if t.size == 0 or np.any(np.diff(t) <= 0):
            raise MethodIncompatibility(
                f"mkspline: knots must be strictly increasing; got {t.tolist()}.",
            )
        x = x_all
        cols: List[Any] = []
        if marginal:
            cols.append(x)
            cols.extend(np.maximum(x - k, 0.0) for k in t)
        else:
            cols.append(np.minimum(x, t[0]))
            for j in range(1, t.size):
                cols.append(np.maximum(np.minimum(x, t[j]), t[j - 1]) - t[j - 1])
            cols.append(np.maximum(x, t[-1]) - t[-1])
        basis = np.column_stack(cols)
        basis[~ok] = np.nan
    names = [f"{stub}{j + 1}" for j in range(basis.shape[1])]
    out = pd.DataFrame(basis, index=data.index, columns=names)
    out.attrs["knots"] = [float(v) for v in t]
    out.attrs["kind"] = "cubic" if cubic else ("marginal" if marginal else "linear")
    return out
