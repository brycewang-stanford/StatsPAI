"""Cronbach's alpha for the internal consistency of a summated scale.

:func:`cronbach_alpha` is Stata's ``alpha varlist, asis item`` (``std``
for the standardized version): the scale's alpha and, per item, the
item-test and item-rest correlations, the average interitem covariance of
the other items and the alpha of the scale without the item.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Sequence, Tuple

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


def _alpha_from(matrix: np.ndarray) -> Tuple[float, float]:
    """Alpha and the mean off-diagonal entry of a covariance/correlation."""
    k = matrix.shape[0]
    off = (matrix.sum() - np.trace(matrix)) / (k * (k - 1))
    mean_var = float(np.trace(matrix)) / k
    alpha = k * off / (mean_var + (k - 1) * off)
    return float(alpha), float(off)


def cronbach_alpha(
    data: pd.DataFrame,
    items: Sequence[str],
    standardized: bool = False,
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
        Fewer than two complete observations.

    Notes
    -----
    Rows with a missing value on any item are dropped (Stata's
    ``casewise``); without missing values Stata's default gives the same
    numbers. Variances and covariances use the ``n - 1`` divisor; the
    scale is the mean of the items, so the correlations are those with the
    sum score as well.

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
    0.9298
    """
    names: List[Any] = [items] if isinstance(items, str) else list(items)
    if len(names) < 2:
        raise MethodIncompatibility(
            "cronbach_alpha: a scale needs at least two items.",
            recovery_hint="Pass a list of two or more item columns.",
        )
    missing = [c for c in names if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            {"items": missing},
            data.columns,
            message=f"cronbach_alpha: item(s) {missing!r} not in data.",
        )
    for c in names:
        if not pd.api.types.is_numeric_dtype(data[c]):
            raise MethodIncompatibility(
                f"cronbach_alpha: item {c!r} is not numeric.",
                recovery_hint="Score the item as a number first.",
            )
    x = data[names].astype(float).dropna()
    n = len(x)
    if n < 2:
        raise DataInsufficient(
            "cronbach_alpha: fewer than two observations with every item " "observed.",
            recovery_hint="Check the items for missing values.",
        )
    arr = x.to_numpy()
    sd = arr.std(axis=0, ddof=1)
    flat = [c for c, s in zip(names, sd) if not s > 0]
    if flat:
        raise MethodIncompatibility(
            f"cronbach_alpha: item(s) {flat!r} do not vary.",
            recovery_hint="Drop constant items from the scale.",
        )
    if standardized:
        arr = (arr - arr.mean(axis=0)) / sd
    matrix = np.cov(arr, rowvar=False, ddof=1)
    alpha, average = _alpha_from(matrix)
    k = len(names)
    total = arr.mean(axis=1)
    rows = []
    for j, name in enumerate(names):
        rest_idx = [i for i in range(k) if i != j]
        rest = arr[:, rest_idx].mean(axis=1)
        if k >= 3:
            a_j, c_j = _alpha_from(matrix[np.ix_(rest_idx, rest_idx)])
        else:
            a_j = c_j = float("nan")
        rows.append(
            {
                "n": n,
                "item_test_corr": float(np.corrcoef(arr[:, j], total)[0, 1]),
                "item_rest_corr": float(np.corrcoef(arr[:, j], rest)[0, 1]),
                "average_interitem": c_j,
                "alpha_if_deleted": a_j,
            }
        )
    table = pd.DataFrame(rows, index=pd.Index(names, name="item"))
    return CronbachAlphaResult(
        alpha=alpha,
        average_interitem=average,
        items=table,
        n_obs=n,
        n_items=k,
        standardized=bool(standardized),
        diagnostics={"dropped_incomplete_rows": int(len(data) - n)},
    )
