"""Linear, restricted cubic and B-spline bases (Stata ``mkspline`` and
``makespline bspline``).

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
* B-splines (``bspline=True``) of order 1 to 3 as Stata ``makespline
  bspline``: the variable is rescaled to [0, 1] and the boundary knots are
  put at ``-bsepsilon`` and ``1 + bsepsilon``. Column ``j`` is the de Boor
  B-spline on the knots ``j, ..., j + order + 1`` ([@deboor1978practical]).

Percentiles are Stata's ``centile`` (which ``mkspline`` uses): rank ``R =
(N + 1) p / 100`` interpolated between the neighbouring order statistics.
Default cubic knots are then held within the 5th smallest and 5th largest
values, as Stata does. ``makespline`` places its knots by the other
definition, that of ``summarize, detail``.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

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


def _percentile(x: np.ndarray, p: float) -> float:
    """Percentile of Stata's ``summarize, detail`` / ``_pctile`` of the
    sorted finite values ``x``."""
    P = x.size * p / 100.0
    k = int(np.floor(P + 1e-9))
    if abs(P - k) <= 1e-9:
        return float((x[k - 1] + x[k]) / 2.0)
    return float(x[k])


def _bspline_knots(
    xs: np.ndarray,
    knots: Optional[Sequence[float]],
    n: Optional[int],
    pctile: bool,
    nknots: int,
    limits: Optional[Sequence[float]],
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Interior knots and range of a B-spline of the sorted values ``xs``."""
    if knots is not None and n is not None:
        raise MethodIncompatibility("mkspline: give either knots= or n=, not both.")
    span = (float(xs[0]), float(xs[-1]))
    if limits is not None:
        ends = np.asarray(limits, dtype=float).reshape(-1)
        if ends.size != 2 or not np.isfinite(ends).all() or not ends[0] < ends[1]:
            raise MethodIncompatibility(
                f"mkspline: limits must be two increasing numbers; got {limits!r}.",
                recovery_hint="Use the .attrs['limits'] of an earlier basis.",
            )
        span = (float(ends[0]), float(ends[1]))
    if not span[0] < span[1]:
        raise DataInsufficient(
            "mkspline(bspline=True): the variable does not vary.",
            recovery_hint="Pass limits= for a single value of new data.",
        )
    if knots is not None:
        t: np.ndarray = np.asarray(knots, dtype=float).reshape(-1)
    else:
        groups = int(nknots) + 1 if n is None else n
        if isinstance(groups, bool) or int(groups) != groups or groups < 2:
            raise MethodIncompatibility(
                "mkspline(bspline=True): at least one interior knot is needed.",
                recovery_hint="nknots=1 puts one at the median.",
            )
        if n is None or pctile:
            t = np.array(
                [_percentile(xs, 100.0 * j / groups) for j in range(1, int(groups))]
            )
        else:
            width = (span[1] - span[0]) / groups
            t = span[0] + width * np.arange(1, int(groups))
    if (
        t.size == 0
        or np.any(np.diff(t) <= 0)
        or not (t[0] > span[0] and t[-1] < span[1])
    ):
        raise MethodIncompatibility(
            f"mkspline(bspline=True): interior knots must increase strictly inside "
            f"{span}; got {t.tolist()}.",
            recovery_hint="Use fewer knots if the variable has few distinct values.",
        )
    return t, span


def _bspline_basis(
    x: np.ndarray,
    knots: np.ndarray,
    order: int,
    limits: Tuple[float, float],
    bsepsilon: float,
) -> np.ndarray:
    """``len(knots) + order + 1`` B-splines of ``x`` rescaled to [0, 1]."""
    from scipy.interpolate import BSpline

    lo, hi = limits
    u = (x - lo) / (hi - lo)
    if np.any(u < -bsepsilon) or np.any(u > 1.0 + bsepsilon):
        raise MethodIncompatibility(
            "mkspline(bspline=True): values of the variable lie beyond the "
            f"boundary knots of limits={limits}.",
            recovery_hint="Widen limits= or drop those rows; a B-spline basis "
            "does not extrapolate.",
        )
    inner = (knots - lo) / (hi - lo)
    ends = np.ones(order + 1)
    t = np.concatenate([-bsepsilon * ends, inner, (1.0 + bsepsilon) * ends])
    return np.asarray(BSpline.design_matrix(u, t, order).toarray())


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
    bspline: bool = False,
    order: int = 3,
    bsepsilon: float = 0.01,
    limits: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """
    Spline basis columns of a variable (Stata ``mkspline`` and
    ``makespline bspline``).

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
        (3 to 7, at Harrell's percentiles as Stata), or of interior knots
        of the B-spline when neither ``knots`` nor ``n`` is given (at equally
        spaced percentiles, Stata ``makespline bspline x, knots(#)``, whose
        own default is one).
    prefix : str, optional
        Column-name stub; default ``variable + "_sp"``. Columns are
        ``<prefix>1``, ``<prefix>2``, ...
    bspline : bool, default False
        B-spline basis of Stata ``makespline bspline``: ``order + 1`` more
        columns than interior knots. The columns add up to one, so a
        regression with a constant omits one of them.

        .. versionadded:: 1.53
    order : int, default 3
        Order of the B-spline: 1 (linear), 2 (quadratic) or 3 (cubic).
    bsepsilon : float, default 0.01
        Distance of the two boundary knots of a B-spline from the ends of
        the variable, as a share of its range (Stata ``bsepsilon()``).
    limits : (float, float), optional
        Range that a B-spline rescales to [0, 1]; default the minimum and
        maximum of the variable. Pass ``.attrs['limits']`` and ``knots`` of
        the estimation sample to evaluate the same basis on new data.

    Returns
    -------
    pd.DataFrame
        The basis columns, indexed like ``data`` (missing where the
        variable is missing). ``.attrs['knots']`` holds the knots and, for
        a B-spline, ``.attrs['limits']`` the range used.

    Notes
    -----
    The B-spline basis spans the same functions as a piecewise polynomial of
    that order with the same knots, so fitted values agree; its columns are
    nearly orthogonal where the truncated powers are nearly collinear.
    Because the boundary knots lie outside the data, the first and last
    column do not reach one at the ends of the sample. Interior knots by
    ``n`` (equal widths) are Stata's ``uniformknots``.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"educ": [8.0, 10, 12, 14, 16, 18]})
    >>> sp.mkspline(df, "educ", knots=[12]).to_numpy().tolist()
    [[8.0, 0.0], [10.0, 0.0], [12.0, 0.0], [12.0, 2.0], [12.0, 4.0], [12.0, 6.0]]
    >>> sp.mkspline(df, "educ", knots=[12], marginal=True)["educ_sp2"].tolist()
    [0.0, 0.0, 0.0, 2.0, 4.0, 6.0]
    >>> b = sp.mkspline(df, "educ", knots=[12], bspline=True)
    >>> b.shape, round(float(b.sum(axis=1).max()), 10)
    ((6, 5), 1.0)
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
    span: Optional[Tuple[float, float]] = None
    if bspline:
        if cubic or marginal:
            raise MethodIncompatibility(
                "mkspline: bspline=True does not combine with cubic= or marginal=.",
                recovery_hint="order=3 gives cubic B-splines.",
            )
        t, span = _bspline_knots(xs, knots, n, pctile, nknots, limits)
        if isinstance(order, bool) or order not in (1, 2, 3):
            raise MethodIncompatibility(
                f"mkspline: order must be 1, 2 or 3; got {order!r}.",
                recovery_hint="order=3 (cubic) is the default.",
            )
        if not (np.isfinite(bsepsilon) and bsepsilon >= 0):
            raise MethodIncompatibility(
                f"mkspline: bsepsilon must be nonnegative; got {bsepsilon!r}.",
                recovery_hint="Stata's default is 0.01.",
            )
        basis = np.full((x_all.size, t.size + order + 1), np.nan)
        basis[ok] = _bspline_basis(x_all[ok], t, int(order), span, float(bsepsilon))
    elif cubic:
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
    if span is not None:
        out.attrs["kind"], out.attrs["limits"] = "bspline", span
    return out
