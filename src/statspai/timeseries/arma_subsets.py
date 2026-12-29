"""Best-subset search for ARMA models with gaps in the lags:
``sp.arma_subsets``.

The two regressions of Hannan and Rissanen (1982): the residuals of a long
autoregression stand in for the innovations, and the series is regressed on
its own lags and the lags of those residuals. Here every subset of the lags
competes (R's ``TSA::armasubsets``), searched by branch and bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import read_series
from ._nlts_common import check_choice, check_int, lag_matrix
from ._subset_search import MAX_COLUMNS, best_subsets

__all__ = ["arma_subsets", "ARMASubsetsResult"]

Lags = Union[int, Sequence[int]]
_FN = "arma_subsets"
#: criterion -> True when the smallest value is best
_CRITERIA = {"bic": True, "aic": True, "cp": True, "adj_r2": False}


@dataclass
class ARMASubsetsResult(ResultProtocolMixin):
    """The best subsets of :func:`arma_subsets`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per subset, sorted by the criterion asked for: ``ar`` and
        ``ma`` (tuples of lags), ``size`` (number of lags), ``rss``, ``r2``,
        ``adj_r2``, ``cp`` (Mallows, against all candidate lags), ``aic`` and
        ``bic`` (``n log(rss / tss)`` plus the penalty on every coefficient,
        the constant included, as ``leaps`` prints them).
    coefficients : list of pandas.Series
        Least-squares coefficients of each row (``const``, ``ar.L1``, ...,
        ``ma.L1``, ...): first-stage estimates, to be refined by
        :meth:`fit`.
    criterion : str
    ar_order : int
        Order of the long autoregression.
    n : int
        Rows of the regressions.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(300)
    >>> for t in range(4, 300):
    ...     y[t] = 0.8 * y[t - 4] + rng.normal()
    >>> res = sp.arma_subsets(y, 5, 3)
    >>> res.best()
    ((4,), ())
    """

    table: pd.DataFrame
    coefficients: List[pd.Series] = field(repr=False, default_factory=list)
    criterion: str = "bic"
    ar_order: int = 0
    n: int = 0
    _y: Any = field(repr=False, default=None)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "hannan1982recursive",
        "cryer2008time",
        "furnival1974regressions",
    )

    def best(self, rank: int = 1) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """``(ar lags, ma lags)`` of the subset at this rank of the table."""
        rank = check_int(rank, "rank", f"{_FN}.best", 1)
        if rank > len(self.table):
            raise MethodIncompatibility(
                f"{_FN}.best: rank {rank} of {len(self.table)} subsets.",
                recovery_hint="Raise n_best or max_size to keep more subsets.",
            )
        row = self.table.iloc[rank - 1]
        return row["ar"], row["ma"]

    def fit(self, rank: int = 1, **kwargs: Any) -> Any:
        """Fit the subset at this rank by maximum likelihood:
        ``sp.arima(y, order=(ar lags, 0, ma lags), **kwargs)``."""
        from .arima import arima

        ar, ma = self.best(rank)
        order = (list(ar) if ar else 0, 0, list(ma) if ma else 0)
        return arima(self._y, order=order, **kwargs)  # type: ignore[arg-type]

    def summary(self, rows: int = 10) -> str:
        """Plain-text table of the best subsets."""
        head = (
            f"Best ARMA subsets by {self.criterion} (least squares on lags and "
            f"lagged residuals of an AR({self.ar_order}); n = {self.n})"
        )
        show = self.table.head(rows).copy()
        for k in ("ar", "ma"):
            show[k] = [",".join(map(str, v)) or "-" for v in show[k]]
        return f"{head}\n{show.to_string(float_format=lambda v: f'{v:.4f}')}"

    def plot(self, rows: int = 10, ax: Any = None) -> Any:
        """Which lags the best subsets use, best on top (TSA's picture)."""
        import matplotlib.pyplot as plt

        tab = self.table.head(rows)
        names = list(self._candidates)
        grid = np.full((len(tab), len(names)), np.nan)
        for i, (ar, ma) in enumerate(zip(tab["ar"], tab["ma"])):
            for j, (kind, lag) in enumerate(names):
                if lag in (ar if kind == "ar" else ma):
                    grid[i, j] = len(tab) - i
        if ax is None:
            _, ax = plt.subplots(figsize=(0.35 * len(names) + 1.5, 0.3 * len(tab) + 1))
        ax.imshow(grid, cmap="Greys", vmin=-0.5 * len(tab), aspect="auto")
        ax.set_xticks(range(len(names)), [f"{k}.L{lag}" for k, lag in names])
        ax.tick_params(axis="x", rotation=90)
        values = tab[self.criterion]
        ax.set_yticks(range(len(tab)), [f"{v:.4g}" for v in values])
        ax.set_ylabel(self.criterion)
        return ax

    _candidates: Tuple[Tuple[str, int], ...] = field(repr=False, default=())


def _lag_list(value: Any, name: str) -> List[int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return list(range(1, check_int(value, name, _FN) + 1))
    try:
        lags = sorted({check_int(v, name, _FN, 1) for v in value})
    except TypeError:
        raise MethodIncompatibility(
            f"{_FN}: {name} must be a number of lags or a list of lags, "
            f"got {value!r}.",
            recovery_hint=f"{name}=5, or {name}=[1, 2, 12].",
        ) from None
    return lags


def _long_autoregression(y: np.ndarray, order: int) -> np.ndarray:
    """Least-squares residuals of an AR(order) with a constant."""
    Z = np.column_stack([np.ones(y.size - order), lag_matrix(y, order, order)])
    return np.asarray(y[order:] - Z @ _lstsq(Z, y[order:], rcond=None)[0])


def arma_subsets(
    y: Any,
    ar_lags: Lags = 5,
    ma_lags: Lags = 5,
    *,
    data: Optional[pd.DataFrame] = None,
    max_size: int = 8,
    n_best: int = 1,
    criterion: str = "bic",
    ar_order: Optional[int] = None,
) -> ARMASubsetsResult:
    """Find ARMA models with gaps in the lags by best-subset regression.

    A long autoregression gives residuals ``e_t`` that approximate the
    innovations; ``y_t`` is then regressed on a constant and every subset of
    the candidate lags of ``y`` and ``e``, and the best subsets of each size
    are listed with their information criteria. A quick way to see
    which lags matter, seasonal ones included, before fitting by maximum
    likelihood.

    Parameters
    ----------
    y : array, pandas.Series or str
        The series (stationary: difference it first), in time order, or the
        name of a column of ``data``.
    ar_lags, ma_lags : int or sequence of int, default 5
        Candidate lags of the series and of the residuals: ``5`` is lags 1
        to 5, ``[1, 2, 12]`` those three.
    data : pandas.DataFrame, optional
    max_size : int, default 8
        Largest number of lags in a subset.
    n_best : int, default 1
        How many subsets of each size to keep.
    criterion : {"bic", "aic", "cp", "adj_r2"}, default "bic"
        Order of the table.
    ar_order : int, optional
        Order of the long autoregression. By default the order up to
        ``10 log10(n)`` that minimises the AIC, but at least the largest of
        ``ar_lags`` (otherwise the residual lags would be exact combinations
        of the lags of the series).

    Returns
    -------
    ARMASubsetsResult
        ``.table``, ``.best()``, ``.fit()`` (maximum likelihood on the chosen
        lags), ``.plot()``.

    Notes
    -----
    Equals ``armasubsets(y, nar, nma, ar.method="ols")`` of the R package TSA,
    which hands the regression to ``leaps::regsubsets``, whenever the order of
    the long autoregression is at least ``nar``. That order follows R's
    ``ar.ols``: order ``m`` is fitted on its own ``n - m`` observations and
    scored by ``n log(RSS / (n - m)) + 2 m``, which leans to long lags.

    The criteria compare least-squares regressions on generated residuals, so
    they screen candidates; compare the final models by the likelihood of
    ``.fit()``. A search over many subsets also makes the chosen coefficients
    look more significant than they are.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=400)
    >>> y = e.copy()
    >>> for t in range(12, 400):
    ...     y[t] = 0.7 * y[t - 12] + e[t] + 0.6 * e[t - 1]
    >>> res = sp.arma_subsets(y, 13, 3)
    >>> res.best()
    ((12,), (1,))
    >>> fit = res.fit()
    >>> sorted(k for k in fit.params.index if "L" in k)
    ['ar.L12', 'ma.L1']

    References
    ----------
    [@hannan1982recursive], [@cryer2008time], [@furnival1974regressions]
    """
    check_choice(criterion, "criterion", _FN, tuple(_CRITERIA))
    max_size = check_int(max_size, "max_size", _FN, 1)
    n_best = check_int(n_best, "n_best", _FN, 1)
    series, _, _ = read_series(y, data, fn=_FN)
    ar, ma = _lag_list(ar_lags, "ar_lags"), _lag_list(ma_lags, "ma_lags")
    p = len(ar) + len(ma)
    if not 1 <= p <= MAX_COLUMNS:
        raise MethodIncompatibility(
            f"{_FN}: {p} candidate lags; between 1 and {MAX_COLUMNS} can be "
            "searched.",
            recovery_hint="Pass lists of plausible lags, e.g. ar_lags=[1, 2, 12].",
        )
    n = series.size
    top_ar, top_ma = max(ar, default=0), max(ma, default=0)
    order = 0
    if ma:
        order = _choose_order(series, ar_order, top_ar)
    first = max(top_ar, order + top_ma)
    rows = n - first
    if rows < p + 2:
        raise DataInsufficient(
            f"{_FN}: {n} observations leave {rows} rows for {p} candidate lags "
            f"after a long autoregression of order {order}.",
            recovery_hint="Fewer candidate lags, or a shorter ar_order.",
            diagnostics={"rows": rows, "candidates": p, "ar_order": order},
        )
    scale = float(np.std(series))
    if not scale > 1e-10 * float(np.abs(series).max()):
        raise DataInsufficient(
            f"{_FN}: the series is constant.", recovery_hint="Check the column."
        )
    cols = [series[first - j : n - j] for j in ar]
    if ma:
        e = np.full(n, np.nan)
        e[order:] = _long_autoregression(series, order)
        cols += [e[first - j : n - j] for j in ma]
    X = np.column_stack(cols)
    target = series[first:]
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    if np.linalg.matrix_rank(Z, tol=1e-9 * np.sqrt(rows * p)) < p:
        raise DataInsufficient(
            f"{_FN}: the candidate lags are linearly dependent in this sample.",
            recovery_hint="Fewer candidate lags, or a longer ar_order.",
        )
    levels, tss, rss_all = best_subsets(X, target, max_size, n_best)
    names = [("ar", j) for j in ar] + [("ma", j) for j in ma]
    s2 = rss_all / (rows - p - 1)
    records, coefs = [], []
    for size, level in enumerate(levels):
        for rss, cols_ in level:
            if size == 0:
                continue
            fit = rows * np.log(rss / tss)
            records.append(
                {
                    "ar": tuple(names[c][1] for c in cols_ if names[c][0] == "ar"),
                    "ma": tuple(names[c][1] for c in cols_ if names[c][0] == "ma"),
                    "size": size,
                    "rss": rss,
                    "r2": 1.0 - rss / tss,
                    "adj_r2": 1.0 - rss / tss * (rows - 1) / (rows - size - 1),
                    "cp": rss / s2 - rows + 2.0 * (size + 1),
                    "aic": fit + 2.0 * (size + 1),
                    "bic": fit + np.log(rows) * (size + 1),
                }
            )
            W = np.column_stack([np.ones(rows), X[:, cols_]])
            coefs.append(
                pd.Series(
                    _lstsq(W, target, rcond=None)[0],
                    index=["const"] + [f"{names[c][0]}.L{names[c][1]}" for c in cols_],
                )
            )
    table = pd.DataFrame(records)
    key = table[criterion] if _CRITERIA[criterion] else -table[criterion]
    rank = np.argsort(key.to_numpy(), kind="stable")
    return ARMASubsetsResult(
        table=table.iloc[rank].set_axis(range(1, len(table) + 1)),
        coefficients=[coefs[i] for i in rank],
        criterion=criterion,
        ar_order=order,
        n=rows,
        _y=y if data is None else data[y],
        _candidates=tuple(names),
    )


def _choose_order(y: np.ndarray, ar_order: Optional[int], least: int) -> int:
    """Order of the long autoregression."""
    n = y.size
    if ar_order is not None:
        order = check_int(ar_order, "ar_order", _FN, 1)
        if order < least:
            raise MethodIncompatibility(
                f"{_FN}: ar_order={order} is below the largest candidate lag of the "
                f"series ({least}); the residual lags would be exact combinations "
                "of the lags of the series.",
                recovery_hint=f"ar_order={least} or more.",
            )
        return order
    top = min(n - 1, int(np.floor(10.0 * np.log10(n))))
    top = min(top, (n - 2) // 2)
    best, score = 1, np.inf
    for m in range(0, top + 1):
        e = _long_autoregression(y, m)
        value = n * np.log(float(e @ e) / (n - m)) + 2.0 * m
        if value < score:
            best, score = m, value
    return max(best, least, 1)
