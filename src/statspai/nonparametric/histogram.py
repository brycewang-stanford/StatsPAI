"""Histogram as numbers: bin edges, counts and density heights.

Three bin rules, each with the counting convention of the program it
comes from:

* ``bins='sturges'`` -- R ``hist(x)``: ``ceiling(log2(n) + 1)`` intended
  classes laid on "pretty" breaks (``pretty(range(x), n, min.n = 1)``),
  right-closed cells with the lowest one closed.
* ``bins='stata'`` -- Stata ``histogram x`` / ``twoway__histogram_gen``:
  ``floor(min(sqrt(N), 10 log10(N)))`` bins of equal width from the
  minimum to the maximum, left-closed with the last one closed.
* an integer or a sequence of edges -- ``numpy.histogram``: left-closed
  with the last bin closed.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["histogram", "HistogramResult"]

_EPS = float(np.finfo(float).eps)


class HistogramResult(ResultProtocolMixin):
    """Outcome of :func:`histogram`.

    Attributes
    ----------
    edges : numpy.ndarray
        The ``k + 1`` bin boundaries.
    counts : numpy.ndarray
        Observations in each of the ``k`` bins.
    density : numpy.ndarray
        ``counts / (n * width)``: heights of a histogram whose total area
        is one.
    width : numpy.ndarray
        Bin widths, ``diff(edges)``.
    mid : numpy.ndarray
        Bin midpoints.
    table : pandas.DataFrame
        One row per bin: ``left``, ``right``, ``mid``, ``count``,
        ``density``.
    n : int
        Observations counted.
    n_dropped : int
        Missing (NaN) values dropped.
    bins_rule : str
        ``'sturges'``, ``'stata'``, ``'count'`` (an integer ``bins``) or
        ``'edges'``.
    closed : {'left', 'right'}
        Which side of each bin is closed (the extreme bin is closed on
        both).
    variable : str
        Name of the variable.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> h = sp.histogram(np.arange(10.0), bins=5)
    >>> h.counts.tolist()
    [2, 2, 2, 2, 2]
    >>> round(float(np.sum(h.density * h.width)), 12)
    1.0
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        edges: np.ndarray,
        counts: np.ndarray,
        n: int,
        n_dropped: int,
        bins_rule: str,
        closed: str,
        variable: str,
    ) -> None:
        self.method = "Histogram"
        self.edges = edges
        self.counts = counts
        self.width = np.diff(edges)
        self.mid = (edges[:-1] + edges[1:]) / 2.0
        self.density = counts / (n * self.width)
        self.n = n
        self.n_dropped = n_dropped
        self.bins_rule = bins_rule
        self.closed = closed
        self.variable = variable

    @property
    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "left": self.edges[:-1],
                "right": self.edges[1:],
                "mid": self.mid,
                "count": self.counts,
                "density": self.density,
            }
        )

    def summary(self) -> str:
        head = (
            f"Histogram of {self.variable}: {len(self.counts)} bins "
            f"({self.bins_rule}, {self.closed}-closed), N = {self.n}"
        )
        if self.n_dropped:
            head += f" ({self.n_dropped} missing dropped)"
        return head + "\n" + str(self.table.to_string(index=False))

    def __repr__(self) -> str:
        return (
            f"HistogramResult(bins={len(self.counts)}, n={self.n}, "
            f"rule={self.bins_rule!r})"
        )

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Draw the density histogram (bars of height ``density``)."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(
            self.edges[:-1],
            self.density,
            width=self.width,
            align="edge",
            edgecolor=kwargs.pop("edgecolor", "white"),
            color=kwargs.pop("color", "steelblue"),
            **kwargs,
        )
        ax.set_xlabel(self.variable)
        ax.set_ylabel("Density")
        return ax


def _pretty(lo: float, up: float, n: int, min_n: int) -> np.ndarray:
    """Round breaks covering ``[lo, up]``, as R's ``pretty(c(lo, up), n,
    min.n)`` with its other defaults (``shrink.sml = 0.75``,
    ``high.u.bias = 1.5``, ``u5.bias = 2.75``).

    The unit is 1, 2, 5 or 10 times a power of ten near ``(up - lo) /
    n``; the larger units are taken while the bias rule favours them.
    """
    h, h5, shrink = 1.5, 0.5 + 1.5 * 1.5, 0.75
    dx = up - lo
    cell = max(abs(lo), abs(up))
    u_bias = 1 + (1 / (1 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1 + h5))
    small = cell == 0 or dx < cell * u_bias * max(1, n) * _EPS * 3
    if small:
        if cell == 0:
            cell = 1.0
        elif cell > 10:
            cell = 9 + cell / 10
        cell *= shrink
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx / n if n > 1 else dx
    base = 10.0 ** math.floor(math.log10(cell))
    unit = base
    if 2 * base - cell < h * (cell - unit):
        unit = 2 * base
        if 5 * base - cell < h5 * (cell - unit):
            unit = 5 * base
            if 10 * base - cell < h * (cell - unit):
                unit = 10 * base
    ns = math.floor(lo / unit + 1e-10)
    nu = math.ceil(up / unit - 1e-10)
    while ns * unit > lo + 1e-10 * unit:
        ns -= 1
    while nu * unit < up - 1e-10 * unit:
        nu += 1
    k = int(0.5 + nu - ns)
    if k < min_n:
        k = min_n - k
        if ns >= 0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
    return np.linspace(ns * unit, nu * unit, int(nu - ns) + 1)


def _count(x: np.ndarray, edges: np.ndarray, closed: str, fuzz: float) -> np.ndarray:
    """Counts per bin; the extreme bin is closed on both sides. ``fuzz``
    moves the inner boundaries towards the open side (R's tolerance for
    values that miss a break by rounding)."""
    e = edges.astype(float).copy()
    if closed == "right":
        e[1:-1] += fuzz
        idx = np.searchsorted(e, x, side="left") - 1
        idx[x == e[0]] = 0
    else:
        e[1:-1] -= fuzz
        idx = np.searchsorted(e, x, side="right") - 1
        idx[x == e[-1]] = len(e) - 2
    k = len(edges) - 1
    if np.any((idx < 0) | (idx >= k)):
        raise MethodIncompatibility(
            "histogram: some observations lie outside the bin edges.",
            recovery_hint="Give edges that cover the range of the data.",
            diagnostics={"outside": int(np.sum((idx < 0) | (idx >= k)))},
        )
    return np.bincount(idx, minlength=k).astype(int)


def histogram(
    data: Any,
    column: Optional[str] = None,
    *,
    bins: Union[str, int, Sequence[float]] = "sturges",
    closed: Optional[str] = None,
    missing: str = "drop",
) -> HistogramResult:
    """Histogram bin edges, counts and density heights.

    Parameters
    ----------
    data : array-like, pandas.Series or pandas.DataFrame
        The variable, or a frame holding it (then ``column`` names it).
    column : str, optional
        Column of ``data``; required when ``data`` is a DataFrame and not
        allowed otherwise.
    bins : {'sturges', 'stata'}, int or sequence of float, default 'sturges'
        * ``'sturges'`` -- R ``hist(x)``'s default: ``ceiling(log2(n) +
          1)`` intended classes, placed on round breaks by R's
          ``pretty(range(x), n, min.n = 1)`` (so the number of bins and
          the range can differ from the Sturges count and from the data
          range). Not ``numpy.histogram(bins='sturges')``, which keeps the
          data range and uses ``ceil(log2(n)) + 1`` equal bins.
        * ``'stata'`` -- Stata ``histogram``'s default: ``k =
          floor(min(sqrt(N), 10 ln(N) / ln(10)))`` bins of width ``(max -
          min) / k`` starting at the minimum (``twoway__histogram_gen``).
        * an integer ``k`` -- ``k`` equal bins over the data range, as
          ``numpy.histogram(x, k)``.
        * a sequence of increasing edges, which must cover the data.
    closed : {'left', 'right'}, optional
        Which side of a bin is closed; the extreme bin on the other side
        is closed at both ends. Default: the convention of the program the
        rule comes from -- ``'right'`` for ``'sturges'`` (R, with its
        tolerance of ``1e-7`` times the median bin width for values that
        miss a break by rounding), ``'left'`` otherwise (Stata, numpy).
    missing : {'drop', 'raise'}, default 'drop'
        Missing values (NaN): dropped and counted in ``n_dropped``, or
        refused.

    Returns
    -------
    HistogramResult
        ``edges``, ``counts``, ``density`` (``counts / (n * width)``, so
        ``sum(density * width) == 1``), ``width``, ``mid`` and ``table``.

    Raises
    ------
    DataInsufficient
        No observations, or a missing value under ``missing='raise'``.
    MethodIncompatibility
        An infinite value, a non-numeric variable, an unknown rule, edges
        that are not increasing or do not cover the data, or a constant
        variable with a rule that needs a range.

    Notes
    -----
    The density heights are those of R ``hist(x)$density``, Stata
    ``histogram x, density`` and ``numpy.histogram(x, bins,
    density=True)``; ``counts`` are R's ``$counts`` and numpy's counts.
    Zero-count bins are kept (Stata's ``twoway__histogram_gen`` leaves
    them out of the variables it generates).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [0, 1, 2, 2, 3, 5, 6, 6, 8, 9.5]})
    >>> h = sp.histogram(df, "x")
    >>> h.edges.tolist()
    [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    >>> h.counts.tolist()  # (0, 2], with 0 included, then (2, 4], ...
    [4, 1, 3, 1, 1]
    """
    if missing not in ("drop", "raise"):
        raise MethodIncompatibility(
            f"histogram: missing must be 'drop' or 'raise'; got {missing!r}.",
        )
    if closed not in (None, "left", "right"):
        raise MethodIncompatibility(
            f"histogram: closed must be 'left' or 'right'; got {closed!r}.",
        )
    if isinstance(data, pd.DataFrame):
        if column is None:
            raise MethodIncompatibility(
                "histogram: name the column when data is a DataFrame.",
                recovery_hint="sp.histogram(df, 'x')",
            )
        if column not in data.columns:
            raise ColumnNotFound.from_missing(
                [column],
                data.columns,
                message=f"histogram: column {column!r} is not in data.",
            )
        series, name = data[column], str(column)
    else:
        if column is not None:
            raise MethodIncompatibility(
                "histogram: column= applies only when data is a DataFrame.",
                recovery_hint="Pass the series alone: sp.histogram(x).",
            )
        if isinstance(data, pd.Series):
            series = data
            name = "x" if data.name is None else str(data.name)
        else:
            values = np.asarray(data)
            if values.ndim != 1:
                raise MethodIncompatibility(
                    "histogram: data must be one-dimensional (or a DataFrame "
                    f"with column=); got shape {values.shape}.",
                )
            series, name = pd.Series(values), "x"
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise MethodIncompatibility(f"histogram: {name!r} is not numeric.")
    x = series.to_numpy(dtype=float)
    nan = np.isnan(x)
    n_dropped = int(nan.sum())
    if n_dropped and missing == "raise":
        raise DataInsufficient(
            f"histogram: {name!r} has {n_dropped} missing values.",
            recovery_hint="Drop them, or pass missing='drop'.",
            diagnostics={"n_missing": n_dropped},
        )
    x = x[~nan]
    if not np.all(np.isfinite(x)):
        raise MethodIncompatibility(
            f"histogram: {name!r} has an infinite value.",
            recovery_hint="Drop or recode the infinite values.",
        )
    n = int(x.size)
    if n == 0:
        raise DataInsufficient(f"histogram: {name!r} has no observations.")
    lo, hi = float(x.min()), float(x.max())

    fuzz = 0.0
    if isinstance(bins, str):
        rule = bins.lower()
        if rule == "sturges":
            k = int(math.ceil(math.log2(n) + 1))
            edges = _pretty(lo, hi, k, 1)
            side = closed or "right"
            fuzz = 1e-7 * float(np.median(np.diff(edges)))
        elif rule == "stata":
            if hi == lo:
                raise MethodIncompatibility(
                    f"histogram: {name!r} is constant; bins='stata' needs a range.",
                    recovery_hint="Give the edges, e.g. bins=[c - 0.5, c + 0.5].",
                )
            k = int(math.floor(min(math.sqrt(n), 10 * math.log10(n))))
            k = max(k, 1)
            edges = lo + np.arange(k + 1) * ((hi - lo) / k)
            edges[-1] = hi
            side = closed or "left"
        else:
            raise MethodIncompatibility(
                f"histogram: unknown bins rule {bins!r}.",
                recovery_hint="Use 'sturges', 'stata', an integer or a list "
                "of edges.",
            )
    elif isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
        if bins < 1:
            raise MethodIncompatibility(
                f"histogram: bins must be a positive count; got {bins}."
            )
        if hi == lo:
            lo, hi = lo - 0.5, hi + 0.5  # numpy's convention
        edges = np.linspace(lo, hi, int(bins) + 1)
        rule, side = "count", closed or "left"
    else:
        edges = np.asarray(bins, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
            raise MethodIncompatibility(
                "histogram: edges must be an increasing sequence of at least "
                "two values.",
            )
        rule, side = "edges", closed or "left"
    counts = _count(x, edges, side, fuzz)
    return HistogramResult(
        edges=edges,
        counts=counts,
        n=n,
        n_dropped=n_dropped,
        bins_rule=rule,
        closed=side,
        variable=name,
    )
