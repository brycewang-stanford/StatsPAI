"""Multivariate portmanteau test for the residuals of a VAR.

The test of R's ``vars::serial.test(type = 'PT.asymptotic' | 'PT.adjusted')``
(Luetkepohl 2005, section 4.4.3). Stata has no multivariate portmanteau
test (``wntestq`` is univariate); its residual-autocorrelation test after
``var`` is the LM test, :meth:`VARResult.lm_test`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["portmanteau"]


def portmanteau(result: Any, lags: int = 16, adjusted: bool = False) -> pd.DataFrame:
    """Portmanteau test that the VAR residuals are white noise up to
    ``lags``.

    With ``C_j = (1/T) sum_{t=j+1}^T u_t u_{t-j}'`` the residual
    autocovariances (the residuals are not demeaned, as in ``vars``),

    * ``adjusted=False``: ``Q_h = T sum_{j=1}^h tr(C_j' C_0^{-1} C_j C_0^{-1})``
      (``vars::serial.test(type='PT.asymptotic')``);
    * ``adjusted=True``: ``Q*_h = T^2 sum_{j=1}^h tr(...) / (T - j)``
      (``type='PT.adjusted'``, the small-sample modification).

    Both are referred to ``chi2(K^2 (h - p))``, an approximation that
    needs ``h`` well above the lag order ``p``.

    Parameters
    ----------
    result : VARResult
        A fit of :func:`statspai.var`.
    lags : int, default 16
        Highest autocovariance lag ``h`` (the default of ``vars``); must
        exceed the VAR's lag order and be below the number of observations.
    adjusted : bool, default False
        Use the small-sample modified statistic.

    Returns
    -------
    pandas.DataFrame
        One row with ``lags``, ``chi2``, ``df`` and ``p``;
        ``attrs['adjusted']`` records the variant.

    Notes
    -----
    The degrees of freedom ignore exogenous and deterministic regressors,
    as ``vars`` does. The chi-squared approximation is poor when ``h`` is
    close to ``p``; the LM test (:meth:`VARResult.lm_test`) is the usual
    alternative for low orders.
    """
    if getattr(result, "residuals", None) is None or not hasattr(result, "lags"):
        raise MethodIncompatibility(
            "portmanteau: needs a VAR fitted by sp.var.",
            recovery_hint="Fit the model with sp.var(...) and pass the result.",
        )
    if isinstance(lags, (bool, np.bool_)) or int(lags) != lags:
        raise MethodIncompatibility(
            f"portmanteau: lags must be an integer, got {lags!r}.",
            recovery_hint="Use lags=16.",
        )
    h = int(lags)
    p = int(result.lags)
    u = np.asarray(result.residuals, dtype=float)
    T, k = u.shape
    if h <= p:
        raise MethodIncompatibility(
            f"portmanteau: lags={h} must exceed the VAR's lag order {p}; the "
            f"statistic has K^2 (h - p) degrees of freedom.",
            recovery_hint=f"Use lags of at least {p + 1}, or the LM test "
            "(result.lm_test()) for low orders.",
        )
    if h >= T:
        raise DataInsufficient(
            f"portmanteau: lags={h} needs more than {T} observations.",
            recovery_hint="Lower lags.",
        )
    c0_inv = np.linalg.inv(u.T @ u / T)
    terms = np.empty(h)
    for j in range(1, h + 1):
        cj = u[j:].T @ u[:-j] / T
        terms[j - 1] = np.trace(cj.T @ c0_inv @ cj @ c0_inv)
    if adjusted:
        chi2 = float(T * T * np.sum(terms / (T - np.arange(1, h + 1))))
    else:
        chi2 = float(T * terms.sum())
    df = k * k * (h - p)
    table = pd.DataFrame(
        [{"lags": h, "chi2": chi2, "df": df, "p": float(stats.chi2.sf(chi2, df))}]
    )
    table.attrs["adjusted"] = bool(adjusted)
    return table
