"""Partial and semipartial correlations: Stata's ``pcorr``.

:func:`pcorr` correlates one variable with each of several others, holding
the rest of them constant. Both statistics come from the regression of
``y`` on all the ``x``: with ``t_j`` the t statistic of ``x_j``, ``df`` the
residual degrees of freedom and ``R^2`` the R-squared,

* partial correlation ``t_j / sqrt(t_j^2 + df)``: the correlation of the
  parts of ``y`` and ``x_j`` not explained by the other ``x``;
* semipartial correlation ``t_j * sqrt((1 - R^2) / df)``: the correlation
  of ``y`` with the part of ``x_j`` not explained by the other ``x``; its
  square is the drop in ``R^2`` when ``x_j`` is left out.

The p-value is that of ``t_j`` (the same for both), as in Stata.
"""

from __future__ import annotations

from typing import List, Sequence, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["pcorr"]


def pcorr(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
) -> pd.DataFrame:
    """Partial and semipartial correlations of ``y`` with each ``x``.

    Stata's ``pcorr y x1 x2 ...``. Rows with a missing value in any of the
    variables are dropped (one common sample, as in Stata).

    Parameters
    ----------
    data : pandas.DataFrame
        The data.
    y : str
        The variable whose correlations are reported.
    x : str or list of str
        The other variables. The correlation of ``y`` with each of them
        holds all the others constant.

    Returns
    -------
    pandas.DataFrame
        One row per ``x`` with columns ``partial_corr``,
        ``semipartial_corr``, ``partial_corr_sq``, ``semipartial_corr_sq``
        and ``pvalue`` (Stata's ``Partial corr.``, ``Semipartial corr.``,
        their squares and ``Significance Value``). ``.attrs`` holds
        ``nobs`` and ``df_resid``.

    Raises
    ------
    MethodIncompatibility
        When a column is not numeric, ``y`` is among ``x``, or a variable
        is constant or an exact linear combination of the others.
    DataInsufficient
        When there are no residual degrees of freedom.

    Notes
    -----
    With a single ``x`` both correlations are the ordinary correlation.
    The degrees of freedom are ``N - k - 1`` with ``k`` the number of
    ``x``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    >>> df["y"] = df["a"] + 0.5 * df["b"] + rng.normal(size=100)
    >>> out = sp.pcorr(df, "y", ["a", "b", "c"])
    >>> list(out.index), out.shape
    (['a', 'b', 'c'], (3, 5))
    >>> single = sp.pcorr(df, "y", "a")
    >>> bool(np.isclose(single.loc["a", "partial_corr"], df["y"].corr(df["a"])))
    True
    """
    xs: List[str] = [x] if isinstance(x, str) else [str(v) for v in x]
    if not xs:
        raise MethodIncompatibility(
            "sp.pcorr: x= names no variable.",
            recovery_hint="Pass at least one variable to correlate y with.",
        )
    if y in xs:
        raise MethodIncompatibility(
            f"sp.pcorr: {y!r} is both y and one of x.",
            recovery_hint="Leave y out of x.",
        )
    if len(set(xs)) != len(xs):
        raise MethodIncompatibility(
            f"sp.pcorr: x= repeats a variable: {xs}.",
            recovery_hint="Name each variable once.",
        )
    check_columns(data, {"y": y, "x": xs}, function="sp.pcorr")
    cols = [y] + xs
    not_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(data[c])]
    if not_numeric:
        raise MethodIncompatibility(
            f"sp.pcorr: {not_numeric} are not numeric.",
            recovery_hint="Encode the variables as numbers first.",
        )
    frame = data[cols].astype(float).dropna()
    n, k = len(frame), len(xs)
    df_resid = n - k - 1
    if df_resid < 1:
        raise DataInsufficient(
            f"sp.pcorr: {n} complete observations for {k} variables leave "
            "no residual degrees of freedom.",
            recovery_hint="Use fewer variables or more observations.",
        )
    yv = frame[y].to_numpy()
    X = np.column_stack([np.ones(n), frame[xs].to_numpy()])
    # centred and scaled columns: the rank check is relative to each one
    centred = X[:, 1:] - X[:, 1:].mean(axis=0)
    scale = np.sqrt(np.sum(centred**2, axis=0))
    constant = [xs[j] for j in range(k) if not scale[j] > 0]
    if constant or not np.ptp(yv) > 0:
        raise MethodIncompatibility(
            "sp.pcorr: "
            + (f"{constant} are" if constant else f"{y!r} is")
            + " constant in the sample.",
            recovery_hint="Drop the constant variable.",
        )
    singular = np.linalg.svd(centred / scale, compute_uv=False)
    if singular.min() <= 1e-10 * singular.max():
        raise MethodIncompatibility(
            "sp.pcorr: the x variables are collinear; a partial correlation "
            "holding the others constant is not defined.",
            recovery_hint="Drop one of the collinear variables.",
        )
    beta, *_ = _lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    rss = float(resid @ resid)
    tss = float(np.sum((yv - yv.mean()) ** 2))
    if not rss > 0:
        raise MethodIncompatibility(
            f"sp.pcorr: the x variables explain {y!r} exactly; the "
            "correlations are not defined.",
            recovery_hint="Check whether y is constructed from the x.",
        )
    sigma2 = rss / df_resid
    cov = sigma2 * np.linalg.inv(X.T @ X)
    t = beta[1:] / np.sqrt(np.diag(cov)[1:])
    r2 = 1.0 - rss / tss
    partial = t / np.sqrt(t**2 + df_resid)
    semipartial = t * np.sqrt((1.0 - r2) / df_resid)
    pvalue = 2.0 * stats.t.sf(np.abs(t), df_resid)
    out = pd.DataFrame(
        {
            "partial_corr": partial,
            "semipartial_corr": semipartial,
            "partial_corr_sq": partial**2,
            "semipartial_corr_sq": semipartial**2,
            "pvalue": pvalue,
        },
        index=pd.Index(xs, name="variable"),
    )
    out.attrs["nobs"] = int(n)
    out.attrs["df_resid"] = int(df_resid)
    out.attrs["y"] = y
    return out
