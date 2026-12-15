"""Nonparametric tail-dependence coefficients."""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility


def tail_dependence(
    data: Any,
    tail: Literal["lower", "upper"] = "lower",
    *,
    method: Literal["empirical", "stable"] = "empirical",
    k: Optional[int] = None,
) -> pd.DataFrame:
    """Matrix of nonparametric pairwise tail-dependence coefficients.

    The lower coefficient of two variables is the limit of ``P(U2 <= u | U1
    <= u)`` as ``u`` falls to zero: how often the second is in its own worst
    tail when the first is.

    Parameters
    ----------
    data : DataFrame or array
        One column per variable, at least two.
    tail : {"lower", "upper"}, default "lower"
        Which tail.
    method : {"empirical", "stable"}, default "empirical"
        ``"empirical"``: the empirical tail copula, the number of rows with
        both ranks among the ``k`` most extreme, over ``k``
        [@schmidt2006nonparametric] (R ``FRAPO::tdc(method = "EmpTC")``).
        ``"stable"``: ``2`` minus the number of rows with at least one such
        rank over ``k``, the stable tail-dependence function
        (``method = "EVT"``). The two are equal without ties.
    k : int, optional
        Number of observations that form the tail; default
        ``floor(sqrt(T))``.

    Returns
    -------
    pandas.DataFrame
        Symmetric, with a unit diagonal.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.arange(100.0)
    >>> sp.tail_dependence(np.column_stack([x, x ** 2, -x])).to_numpy()
    array([[1., 1., 0.],
           [1., 1., 0.],
           [0., 0., 1.]])

    References
    ----------
    [@schmidt2006nonparametric]
    """
    from scipy.stats import rankdata

    from ..portfolio._inputs import return_matrix

    fn = "tail_dependence"
    if tail not in ("lower", "upper"):
        raise MethodIncompatibility(
            f"{fn}: tail={tail!r} must be 'lower' or 'upper'.",
            recovery_hint="'lower' is the tail of joint losses in returns.",
        )
    if method not in ("empirical", "stable"):
        raise MethodIncompatibility(
            f"{fn}: method={method!r} must be 'empirical' or 'stable'.",
            recovery_hint="The two agree when there are no ties.",
        )
    X, names, _ = return_matrix(data, fn)
    T, n = X.shape
    if n < 2:
        raise DataInsufficient(
            f"{fn}: at least two columns are needed.",
            recovery_hint="Pass one column per variable.",
        )
    m = int(np.floor(np.sqrt(T))) if k is None else int(k)
    if m < 1 or m > T or (k is not None and m != k):
        raise MethodIncompatibility(
            f"{fn}: k={k} must be an integer between 1 and {T}.",
            recovery_hint="The default is the square root of the sample size.",
        )
    R = rankdata(X if tail == "lower" else -X, axis=0)
    inside = (R <= m).astype(float)
    both = inside.T @ inside
    if method == "empirical":
        lam = both / m
    else:
        count = inside.sum(axis=0)
        lam = 2.0 - (count[:, None] + count[None, :] - both) / m
    np.fill_diagonal(lam, 1.0)
    return pd.DataFrame(lam, index=names, columns=names)


__all__ = ["tail_dependence"]
