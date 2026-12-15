"""Cronbach's alpha for the internal consistency of a summated scale.

:func:`cronbach_alpha` is Stata's ``alpha varlist, asis item`` (``std``
for the standardized version): the scale's alpha and, per item, the
item-test and item-rest correlations, the average interitem covariance of
the other items and the alpha of the scale without the item.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["cronbach_alpha", "CronbachAlphaResult"]


@dataclass
class CronbachAlphaResult(ResultProtocolMixin):
    """Result of :func:`cronbach_alpha`.

    Attributes
    ----------
    alpha : float
        Cronbach's alpha of the scale formed by all items.
    average_interitem : float
        Average interitem covariance (correlation when ``standardized``),
        Stata's ``r(cov)`` / ``r(rho)``.
    items : pandas.DataFrame
        One row per item: ``n``, ``item_test_corr``, ``item_rest_corr``,
        ``average_interitem`` (of the scale without the item) and
        ``alpha_if_deleted``.
    n_obs : int
        Complete observations used.
    n_items : int
    standardized : bool

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 2, 3, 5, 4],
    ...                    "c": [1, 3, 3, 4, 5]})
    >>> res = sp.cronbach_alpha(df, ["a", "b", "c"])
    >>> type(res).__name__, res.n_items
    ('CronbachAlphaResult', 3)
    """

    alpha: float
    average_interitem: float
    items: pd.DataFrame
    n_obs: int
    n_items: int
    standardized: bool
    method: str = "Cronbach's alpha"
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    def summary(self) -> str:
        scale = "standardized" if self.standardized else "unstandardized"
        what = "correlation" if self.standardized else "covariance"
        lines = [
            f"{self.method} (test scale = mean of {scale} items)",
            "",
            self.items.to_string(float_format=lambda v: f"{v:.4f}"),
            "",
            f"Average interitem {what}: {self.average_interitem:.6g}",
            f"Number of items in the scale: {self.n_items}",
            f"Scale reliability coefficient (alpha): {self.alpha:.4f}",
            f"Observations: {self.n_obs}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CronbachAlphaResult(alpha={self.alpha:.4f}, "
            f"n_items={self.n_items}, n_obs={self.n_obs})"
        )


def _alpha_from(
    matrix: np.ndarray, counts: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """Alpha and the mean off-diagonal entry of a covariance/correlation.

    ``counts`` holds the observations behind each entry (pairwise deletion):
    the averages are then weighted by them, as Stata's ``alpha`` does.
    """
    k = matrix.shape[0]
    if counts is None:
        off = (matrix.sum() - np.trace(matrix)) / (k * (k - 1))
        mean_var = float(np.trace(matrix)) / k
    else:
        upper = np.triu_indices(k, 1)
        off = float(np.average(matrix[upper], weights=counts[upper]))
        mean_var = float(np.average(np.diag(matrix), weights=np.diag(counts)))
    alpha = k * off / (mean_var + (k - 1) * off)
    return float(alpha), float(off)


def _pairwise_cov(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete covariances (each pair's own means) and counts."""
    k = arr.shape[1]
    cov, counts = np.empty((k, k)), np.empty((k, k))
    seen = ~np.isnan(arr)
    for i in range(k):
        for j in range(i, k):
            both = seen[:, i] & seen[:, j]
            m = int(both.sum())
            counts[i, j] = counts[j, i] = m
            if m < 2:
                cov[i, j] = cov[j, i] = np.nan
                continue
            a, b = arr[both, i], arr[both, j]
            c = float((a - a.mean()) @ (b - b.mean())) / (m - 1)
            cov[i, j] = cov[j, i] = c
    return cov, counts


def _pairwise_corr(arr: np.ndarray) -> np.ndarray:
    """Pairwise-complete correlations (each pair's own means and variances)."""
    k = arr.shape[1]
    out = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            out[i, j] = out[j, i] = _corr_complete(arr[:, i], arr[:, j])
    return out


def _row_mean(arr: np.ndarray) -> np.ndarray:
    """Mean of the observed items of each row, NaN where none is."""
    seen = ~np.isnan(arr)
    m = seen.sum(axis=1)
    total = np.where(seen, arr, 0.0).sum(axis=1)
    out: np.ndarray = np.where(m > 0, total / np.maximum(m, 1), np.nan)
    return out


def _corr_complete(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation over the rows where both are observed."""
    both = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[both], b[both])[0, 1])


def cronbach_alpha(
    data: pd.DataFrame,
    items: Sequence[str],
    standardized: bool = False,
    missing: str = "casewise",
    min_items: Optional[int] = None,
) -> CronbachAlphaResult:
    """Cronbach's alpha, with the item analysis of Stata's ``alpha, item``.

    ``alpha = k c / (v + (k - 1) c)``, with ``k`` items, ``c`` the average
    interitem covariance and ``v`` the average item variance; with
    ``standardized=True`` the items are standardized first, so ``c`` is the
    average interitem correlation and ``v = 1``. Equivalent to Stata's
    ``alpha items, asis item`` (``std`` for ``standardized=True``) and to
    R's ``psych::alpha`` raw (standardized) alpha.

    Parameters
    ----------
    data : pandas.DataFrame
    items : sequence of str
        Two or more numeric item columns, scored in the same direction (no
        item is reversed: Stata's ``asis``). Reverse-scored items must be
        recoded first.
    standardized : bool, default False
        Standardize the items (Stata's ``std``).
    missing : {'casewise', 'pairwise'}, default 'casewise'
        Rows with a missing item. ``'casewise'`` drops them (Stata's
        ``casewise`` option). ``'pairwise'`` is the default of Stata's
        ``alpha``: every variance and covariance uses the rows where its own
        items are observed, the averages weight them by those counts, and
        the scale of a row is the mean of the items observed in it.
    min_items : int, optional
        With ``missing='pairwise'``, drop rows with fewer than this many
        observed items (Stata's ``min(#)``).

    Returns
    -------
    CronbachAlphaResult
        ``alpha``, ``average_interitem`` and the per-item table ``items``
        (``item_test_corr``: correlation of the item with the scale;
        ``item_rest_corr``: with the scale formed by the other items;
        ``average_interitem`` and ``alpha_if_deleted``: of the scale without
        the item; the latter two need at least three items).

    Raises
    ------
    ColumnNotFound
        An item that is not a column.
    MethodIncompatibility
        Fewer than two items, a non-numeric item, or an item that does not
        vary.
    DataInsufficient
        Fewer than two complete observations (``'pairwise'``: a pair of
        items observed together on fewer than two rows).

    Notes
    -----
    Without missing values both ``missing=`` choices give the same numbers.
    With them the default here is Stata's ``alpha ..., casewise`` and
    ``missing='pairwise'`` is Stata's default. Under pairwise deletion
    ``n_obs`` counts the rows with at least one observed item and
    ``diagnostics['n_pairs']`` holds the count behind every covariance; the
    covariance matrix need not be positive semi-definite. Variances and
    covariances use the ``n - 1`` divisor; the scale is the mean of the items,
    so the correlations are those with the sum score as well.

    References
    ----------
    cronbach1951coefficient

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 2, 3, 5, 4],
    ...                    "c": [1, 3, 3, 4, 5]})
    >>> round(sp.cronbach_alpha(df, ["a", "b", "c"]).alpha, 4)
    0.9451
    """
    names: List[Any] = [items] if isinstance(items, str) else list(items)
    if len(names) < 2:
        raise MethodIncompatibility(
            "cronbach_alpha: a scale needs at least two items.",
            recovery_hint="Pass a list of two or more item columns.",
        )
    absent = [c for c in names if c not in data.columns]
    if absent:
        raise ColumnNotFound.from_missing(
            {"items": absent},
            data.columns,
            message=f"cronbach_alpha: item(s) {absent!r} not in data.",
        )
    for c in names:
        if not pd.api.types.is_numeric_dtype(data[c]):
            raise MethodIncompatibility(
                f"cronbach_alpha: item {c!r} is not numeric.",
                recovery_hint="Score the item as a number first.",
            )
    if missing not in ("casewise", "pairwise"):
        raise MethodIncompatibility(
            f"cronbach_alpha: missing must be 'casewise' or 'pairwise'; got "
            f"{missing!r}.",
            recovery_hint="missing='pairwise' is the default of Stata's alpha.",
        )
    pairwise = missing == "pairwise"
    if min_items is not None:
        if not pairwise:
            raise MethodIncompatibility(
                "cronbach_alpha: min_items= applies with missing='pairwise'.",
                recovery_hint="Pass missing='pairwise', min_items=<int>.",
            )
        if int(min_items) != min_items or not 1 <= min_items <= len(names):
            raise MethodIncompatibility(
                f"cronbach_alpha: min_items must be an integer from 1 to "
                f"{len(names)}; got {min_items!r}.",
                recovery_hint="min_items=1 keeps every row with an answer.",
            )
    x = data[names].astype(float)
    if pairwise:
        x = x.loc[(x.notna().sum(axis=1) >= (min_items or 1)).to_numpy()]
    else:
        x = x.dropna()
    n = len(x)
    if n < 2:
        raise DataInsufficient(
            (
                "cronbach_alpha: fewer than two observations to use."
                if pairwise
                else "cronbach_alpha: fewer than two observations with every "
                "item observed."
            ),
            recovery_hint="Check the items for missing values.",
        )
    arr = x.to_numpy()
    counts: Optional[np.ndarray] = None
    if pairwise:
        matrix, counts = _pairwise_cov(arr)
        if counts.min() < 2:
            i0, j0 = np.unravel_index(int(np.argmin(counts)), counts.shape)
            raise DataInsufficient(
                f"cronbach_alpha: items {names[i0]!r} and {names[j0]!r} are "
                f"observed together on {int(counts[i0, j0])} row(s).",
                recovery_hint="Drop one of the items from the scale.",
            )
    sd = np.nanstd(arr, axis=0, ddof=1)
    flat = [c for c, s in zip(names, sd) if not s > 0]
    if flat:
        raise MethodIncompatibility(
            f"cronbach_alpha: item(s) {flat!r} do not vary.",
            recovery_hint="Drop constant items from the scale.",
        )
    if standardized:
        arr = (arr - np.nanmean(arr, axis=0)) / sd
    if not pairwise:
        matrix = np.cov(arr, rowvar=False, ddof=1)
    elif standardized:
        matrix = _pairwise_corr(x.to_numpy())
    alpha, average = _alpha_from(matrix, counts)
    k = len(names)
    total = _row_mean(arr)
    rows = []
    for j, name in enumerate(names):
        rest_idx = [i for i in range(k) if i != j]
        rest = _row_mean(arr[:, rest_idx])
        if k >= 3:
            sub = np.ix_(rest_idx, rest_idx)
            a_j, c_j = _alpha_from(matrix[sub], None if counts is None else counts[sub])
        else:
            a_j = c_j = float("nan")
        rows.append(
            {
                "n": int(np.sum(~np.isnan(arr[:, j]))),
                "item_test_corr": _corr_complete(arr[:, j], total),
                "item_rest_corr": _corr_complete(arr[:, j], rest),
                "average_interitem": c_j,
                "alpha_if_deleted": a_j,
            }
        )
    table = pd.DataFrame(rows, index=pd.Index(names, name="item"))
    diagnostics: Dict[str, Any] = {"missing": missing}
    if counts is None:
        diagnostics["dropped_incomplete_rows"] = int(len(data) - n)
    else:
        diagnostics["dropped_rows"] = int(len(data) - n)
        diagnostics["n_pairs"] = pd.DataFrame(
            counts.astype(int), index=names, columns=names
        )
    return CronbachAlphaResult(
        alpha=alpha,
        average_interitem=average,
        items=table,
        n_obs=n,
        n_items=k,
        standardized=bool(standardized),
        diagnostics=diagnostics,
    )
