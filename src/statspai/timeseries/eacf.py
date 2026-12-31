"""Extended sample autocorrelation function (EACF) for identifying the
orders of an ARMA model, the iterated-regression table of R's
``TSA::eacf``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from .spectral import _series

__all__ = ["eacf", "EACFResult"]


@dataclass
class EACFResult(ResultProtocolMixin):
    """Extended autocorrelations returned by :func:`statspai.eacf`.

    Attributes
    ----------
    table : pandas.DataFrame
        Extended sample autocorrelations; rows are AR orders
        ``0 .. ar_max``, columns MA orders ``0 .. ma_max`` (TSA ``$eacf``).
    symbol : pandas.DataFrame
        ``'x'`` where ``|table|`` exceeds ``2 / sqrt(n - p - q - 1)``, else
        ``'o'`` (TSA ``$symbol``). An ARMA(p, q) model shows a triangle of
        ``'o'`` whose upper-left vertex is at row ``p``, column ``q``.
    n : int
        Observations used.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=500)
    >>> x = e.copy()
    >>> x[1:] += 0.8 * e[:-1]
    >>> res = sp.eacf(x, ar_max=3, ma_max=4)
    >>> res.symbol.shape
    (4, 5)
    """

    table: pd.DataFrame
    symbol: pd.DataFrame
    n: int

    def summary(self) -> str:
        """The symbol table, as ``TSA::eacf`` prints it."""
        head = "AR/MA " + " ".join(f"{c:>2}" for c in self.symbol.columns)
        rows = [
            f"{r:<5} " + " ".join(f"{s:>2}" for s in self.symbol.loc[r])
            for r in self.symbol.index
        ]
        return "\n".join([head] + rows)

    def __repr__(self) -> str:
        return self.summary()


def _acf_at(w: np.ndarray, lag: int, demean: bool = True) -> float:
    """Lag-``lag`` sample autocorrelation (divisor ``n``), about the mean of
    ``w`` or about zero."""
    wc = w - w.mean() if demean else w
    denom = float(wc @ wc)
    if not denom > 0.0:
        raise NumericalInstability(
            "sp.eacf: a filtered series has no variation.",
            recovery_hint="Lower ar_max; the series may be (nearly) an exact "
            "autoregression.",
        )
    return float(wc[lag:] @ wc[: wc.size - lag]) / denom


def _ols_ar(z: np.ndarray, order: int) -> np.ndarray:
    """OLS autoregression without intercept (R ``ar.ols(z, order.max=order,
    aic=FALSE, demean=FALSE, intercept=FALSE)$ar``)."""
    n = z.size
    design = np.column_stack([z[order - j : n - j] for j in range(1, order + 1)])
    return np.asarray(_lstsq(design, z[order:], rcond=None)[0])


def eacf(
    data: Union[pd.DataFrame, pd.Series, np.ndarray, Sequence[float], Any],
    y: Optional[str] = None,
    ar_max: int = 7,
    ma_max: int = 13,
    demean_filtered: bool = True,
) -> EACFResult:
    """Extended sample autocorrelation function (Tsay and Tiao).

    For each AR order ``p`` the series is filtered by iterated AR
    regressions that remove the autoregressive part, and the sample
    autocorrelations of the filtered series at lags ``q + 1`` fill row
    ``p``. For an ARMA(p, q) process the entries with ``p' >= p`` and
    ``q' >= q + (p' - p)`` are near zero, so the ``'o'`` entries of
    ``symbol`` form a triangle with its vertex at ``(p, q)``. The numbers
    are those of R ``TSA::eacf(z, ar.max, ma.max)``.

    Parameters
    ----------
    data : array-like, pandas.Series or pandas.DataFrame
        The series, in time order (a DataFrame with ``y`` naming the
        column).
    y : str, optional
        Column of ``data`` when it is a DataFrame.
    ar_max : int, default 7
        Highest AR order (last row).
    ma_max : int, default 13
        Highest MA order (last column).
    demean_filtered : bool, default True
        Take the mean out of each filtered series before its
        autocorrelation, as R TSA does. ``False`` takes the filtered series
        about zero, as the Stata command ``eacf`` (SSC) does. The series
        itself is always demeaned, so the two differ only by the small mean
        that the filter leaves.

        .. versionadded:: 1.70.0

    Returns
    -------
    EACFResult
        ``table`` (the extended autocorrelations), ``symbol`` (``'x'`` /
        ``'o'``) and ``summary()``.

    Notes
    -----
    The mean is removed first. The AR coefficients of row ``p`` come from
    OLS autoregressions without intercept, updated recursively as in TSA,
    and each autocorrelation of a filtered series is computed about its
    own mean (``demean_filtered=False``: about zero) with divisor equal to its
    length. The ``'x'`` threshold
    ``2 / sqrt(n - p - q - 1)`` is a rough two-standard-error band, not a
    formal test; read the table for the vertex of the triangle of ``'o'``,
    and confirm the candidate orders by fitting them with
    :func:`statspai.arima`.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> e = rng.normal(size=200)
    >>> x = np.zeros(200)
    >>> for t in range(1, 200):
    ...     x[t] = 0.6 * x[t - 1] + e[t] + 0.5 * e[t - 1]
    >>> res = sp.eacf(x, ar_max=3, ma_max=4)
    >>> res.symbol.loc[1].tolist()  # the vertex of the 'o' triangle: ARMA(1, 1)
    ['x', 'o', 'o', 'o', 'o']
    """
    for name, val in (("ar_max", ar_max), ("ma_max", ma_max)):
        if (
            isinstance(val, (bool, np.bool_))
            or not isinstance(val, (int, np.integer))
            or int(val) < 0
        ):
            raise MethodIncompatibility(
                f"sp.eacf: {name}={val!r} is not a non-negative integer.",
                recovery_hint="Use the defaults ar_max=7, ma_max=13.",
            )
    if not isinstance(demean_filtered, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"sp.eacf: demean_filtered={demean_filtered!r} is not True or False.",
            recovery_hint="True follows R TSA, False the Stata command eacf.",
        )
    nar = int(ar_max)
    if nar < 1:
        raise MethodIncompatibility(
            "sp.eacf: ar_max must be at least 1.",
            recovery_hint="Row 0 alone is the sample ACF: use sp.corrgram.",
        )
    nma = int(ma_max) + 1
    x = _series(data, y, "eacf")
    n = x.size
    ncov = nar + nma + 2
    if n <= 2 * (nar + nma) + 2:
        raise DataInsufficient(
            f"sp.eacf: {n} observations for ar_max={nar}, ma_max={nma - 1}.",
            recovery_hint="Lower ar_max / ma_max or use a longer series.",
        )
    z = x - x.mean()
    if not float(z @ z) > 0.0:
        raise DataInsufficient(
            "sp.eacf: the series is constant.",
            recovery_hint="Autocorrelations need variation.",
        )
    rho = np.array([_acf_at(z, k) for k in range(ncov + 1)])
    nrow = nar + nma + 1
    ncol = nrow - 1
    m1 = np.zeros((nrow, ncol))
    for i in range(1, ncol + 1):
        m1[:i, i - 1] = _ols_ar(z, i)
    table = np.zeros((nar + 1, nma))
    for count in range(1, nma + 1):
        # TSA reupm: one more MA order lowers each AR fit's order by one
        m2 = np.zeros((nrow, ncol - 1))
        for i in range(ncol - 1):
            if m1[i, i] == 0.0:
                raise NumericalInstability(
                    f"sp.eacf: the AR({i + 1}) fit has a zero last coefficient; "
                    "the iterated regressions are not defined.",
                    recovery_hint="Lower ar_max or ma_max.",
                )
            work = np.r_[-1.0, m1[:-1, i]]
            temp = m1[:, i + 1] - work * m1[i + 1, i + 1] / m1[i, i]
            temp[i + 1] = 0.0
            m2[:, i] = temp
        ncol -= 1
        col = np.zeros(nar + 1)
        col[0] = rho[count]
        for i in range(1, nar + 1):
            w = z[i:] - sum(
                m2[j - 1, i - 1] * z[i - j : n - j] for j in range(1, i + 1)
            )
            col[i] = _acf_at(np.asarray(w), count, bool(demean_filtered))
        table[:, count - 1] = col
        m1 = m2
    if not np.isfinite(table).all():
        raise NumericalInstability(
            "sp.eacf: the iterated regressions produced non-finite values.",
            recovery_hint="Lower ar_max or ma_max.",
        )
    p_idx = np.arange(nar + 1)[:, None]
    q_idx = np.arange(nma)[None, :]
    bound = 2.0 / np.sqrt(n - p_idx - q_idx - 1.0)
    symbol = np.where(np.abs(table) > bound, "x", "o")
    rows = pd.RangeIndex(nar + 1, name="AR")
    cols = pd.RangeIndex(nma, name="MA")
    return EACFResult(
        table=pd.DataFrame(table, index=rows, columns=cols),
        symbol=pd.DataFrame(symbol, index=rows, columns=cols),
        n=int(n),
    )
