"""Jarque-Bera test of normality for one variable (R ``tseries::
jarque.bera.test``, statsmodels ``jarque_bera``).

The statistic itself lives in :mod:`statspai.timeseries._garch_numerics`,
where ``GARCHResult.normality_test()`` applies it to standardised
residuals; this module is the general entry point for any series.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional, Tuple

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

__all__ = ["jarque_bera", "JarqueBeraResult"]


class JarqueBeraResult(ResultProtocolMixin):
    """Outcome of :func:`jarque_bera`.

    Attributes
    ----------
    statistic : float
        ``n / 6 * (S^2 + (K - 3)^2 / 4)``.
    df : int
        Degrees of freedom of the chi-squared reference distribution (2).
    pvalue : float
        Upper-tail chi-squared(2) probability of ``statistic``.
    skewness, kurtosis : float
        Moment coefficients ``m3 / m2^1.5`` and ``m4 / m2^2`` (central
        moments with divisor ``n``); the kurtosis of a normal is 3.
    n : int
        Observations used.
    n_dropped : int
        Missing (NaN) values dropped before the test.
    variable : str
        Name of the variable tested.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> res = sp.jarque_bera(rng.exponential(size=500))
    >>> res.df
    2
    >>> bool(res.pvalue < 0.001)
    True
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("jarque1987test",)

    def __init__(
        self,
        *,
        statistic: float,
        pvalue: float,
        skewness: float,
        kurtosis: float,
        n: int,
        n_dropped: int,
        variable: str,
    ) -> None:
        self.method = "Jarque-Bera test of normality"
        self.null = "skewness 0 and kurtosis 3 (normal)"
        self.statistic = statistic
        self.df = 2
        self.pvalue = pvalue
        self.skewness = skewness
        self.kurtosis = kurtosis
        self.n = n
        self.n_dropped = n_dropped
        self.variable = variable

    def summary(self) -> str:
        lines = [
            self.method,
            "=" * len(self.method),
            f"Variable: {self.variable}   N = {self.n}"
            + (f"   ({self.n_dropped} missing dropped)" if self.n_dropped else ""),
            f"Skewness = {self.skewness:.6f}   Kurtosis = {self.kurtosis:.6f}",
            f"JB = {self.statistic:.6f}   df = {self.df}   "
            f"Pr(chi2 > JB) = {self.pvalue:.6g}",
            "H0: " + self.null,
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"JarqueBeraResult(statistic={self.statistic:.6g}, df=2, "
            f"pvalue={self.pvalue:.6g}, n={self.n})"
        )


def jarque_bera(
    data: Any,
    column: Optional[str] = None,
    *,
    missing: str = "drop",
) -> JarqueBeraResult:
    """Jarque-Bera test that a variable is normally distributed.

    ``JB = n / 6 * (S^2 + (K - 3)^2 / 4)`` with the moment skewness ``S``
    and kurtosis ``K``, referred to chi-squared with 2 degrees of freedom.
    The same statistic and p-value as R ``tseries::jarque.bera.test`` and
    statsmodels ``statsmodels.stats.stattools.jarque_bera``, and as
    :meth:`GARCHResult.normality_test` (which shares the code).

    Parameters
    ----------
    data : array-like, pandas.Series or pandas.DataFrame
        The variable, or a frame holding it (then ``column`` names it).
    column : str, optional
        Column of ``data`` to test; required when ``data`` is a DataFrame
        and not allowed otherwise.
    missing : {'drop', 'raise'}, default 'drop'
        Missing values (NaN): ``'drop'`` removes them and records the count
        in ``n_dropped`` (as :func:`sktest` drops them); ``'raise'``
        refuses the data.

    Returns
    -------
    JarqueBeraResult
        ``statistic``, ``df`` (2), ``pvalue``, ``skewness``, ``kurtosis``,
        ``n`` and ``n_dropped``.

    Raises
    ------
    DataInsufficient
        Fewer than three observations, no variation, or a missing value
        under ``missing='raise'``.
    MethodIncompatibility
        An infinite value, a non-numeric variable, or ``column`` given (or
        missing) where it does not fit ``data``.

    Notes
    -----
    The test is asymptotic: in small samples the chi-squared reference is
    poor (it under-rejects), and :func:`sktest` or :func:`swilk` are the
    better choices there. In large samples it rejects for departures from
    normality too small to matter.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"z": rng.normal(size=400)})
    >>> res = sp.jarque_bera(df, "z")
    >>> res.n, res.df
    (400, 2)
    >>> bool(res.pvalue > 0.01)
    True

    References
    ----------
    [@jarque1987test]
    """
    from ..timeseries._garch_numerics import jarque_bera as _jb_statistic

    if missing not in ("drop", "raise"):
        raise MethodIncompatibility(
            f"jarque_bera: missing must be 'drop' or 'raise'; got {missing!r}.",
            diagnostics={"missing": repr(missing)},
        )
    if isinstance(data, pd.DataFrame):
        if column is None:
            raise MethodIncompatibility(
                "jarque_bera: name the column to test when data is a DataFrame.",
                recovery_hint="sp.jarque_bera(df, 'x')",
            )
        if column not in data.columns:
            raise ColumnNotFound.from_missing(
                [column],
                data.columns,
                message=f"jarque_bera: column {column!r} is not in data.",
            )
        series = data[column]
        name = str(column)
    else:
        if column is not None:
            raise MethodIncompatibility(
                "jarque_bera: column= applies only when data is a DataFrame.",
                recovery_hint="Pass the series alone: sp.jarque_bera(x).",
            )
        if isinstance(data, pd.Series):
            series = data
            name = "x" if data.name is None else str(data.name)
        else:
            values = np.asarray(data)
            if values.ndim != 1:
                raise MethodIncompatibility(
                    "jarque_bera: data must be one-dimensional (or a "
                    f"DataFrame with column=); got shape {values.shape}.",
                )
            series = pd.Series(values)
            name = "x"
    if not (
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    ):
        raise MethodIncompatibility(
            f"jarque_bera: {name!r} is not numeric.",
            recovery_hint="Encode it as a number first.",
        )
    x = series.to_numpy(dtype=float)
    nan = np.isnan(x)
    n_dropped = int(nan.sum())
    if n_dropped and missing == "raise":
        raise DataInsufficient(
            f"jarque_bera: {name!r} has {n_dropped} missing values.",
            recovery_hint="Drop them, or pass missing='drop'.",
            diagnostics={"n_missing": n_dropped},
        )
    x = x[~nan]
    if not np.all(np.isfinite(x)):
        raise MethodIncompatibility(
            f"jarque_bera: {name!r} has an infinite value.",
            recovery_hint="Drop or recode the infinite values.",
        )
    if x.size < 3 or np.ptp(x) == 0:
        raise DataInsufficient(
            f"jarque_bera: {name!r} needs at least 3 observations that are "
            "not all equal.",
            recovery_hint="Check the variable.",
            diagnostics={"n_obs": int(x.size)},
        )
    out = _jb_statistic(x)
    return JarqueBeraResult(
        statistic=out["statistic"],
        pvalue=out["pvalue"],
        skewness=out["skewness"],
        kurtosis=out["kurtosis"],
        n=out["n"],
        n_dropped=n_dropped,
        variable=name,
    )
