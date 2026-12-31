"""Specification checks for multivariate volatility models
(:func:`statspai.mgarch_diag`) and the search for common volatility factors
(:func:`statspai.common_volatility`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability
from .mts_tests import _acf, _lags_arg, _matrix, _qk_terms

__all__ = ["mgarch_diag", "common_volatility", "CommonVolatilityResult"]


def _covariance_path(H: Any, T: int, k: int, who: str) -> np.ndarray:
    if hasattr(H, "covariances"):
        H = H.covariances
    if isinstance(H, pd.DataFrame):
        H = H.to_numpy()
    M = np.asarray(H, dtype=float)
    if M.shape == (k, k):
        M = np.broadcast_to(M, (T, k, k))
    elif M.shape == (T, k * k):
        M = M.reshape(T, k, k)
    if M.shape != (T, k, k):
        raise MethodIncompatibility(
            f"{who}: covariances must be {T} x {k} x {k} (one matrix per row of "
            f"resid), {T} x {k * k} (each matrix flattened) or one {k} x {k} "
            f"matrix; got {M.shape}.",
            recovery_hint="Pass result.residuals and result.covariances of sp.mgarch.",
        )
    return M


def whiten(e: np.ndarray, H: np.ndarray, who: str) -> np.ndarray:
    """``H_t^{-1/2} e_t`` with the symmetric root."""
    w, V = np.linalg.eigh(H)
    if not (np.all(np.isfinite(w)) and np.min(w) > 0.0):
        t = int(np.argmin(np.where(np.isfinite(w[:, 0]), w[:, 0], -np.inf)))
        raise NumericalInstability(
            f"{who}: the covariance matrix of row {t} is not positive definite.",
            recovery_hint="Check the covariance path; correlations of one or "
            "collinear series give singular matrices.",
        )
    u = np.einsum("tji,tj->ti", V, e) / np.sqrt(w)
    out: np.ndarray = np.einsum("tij,tj->ti", V, u)
    return out


def mgarch_diag(resid: Any, covariances: Any = None, lags: int = 10) -> pd.DataFrame:
    """Check a multivariate volatility model: four tests that its
    standardised residuals have no remaining conditional heteroskedasticity
    (Tsay's ``MTS::MCHdiag``).

    Parameters
    ----------
    resid : MGARCHResult, DataFrame or array, T x K
        Residuals ``a_t`` of the mean equation, or a fitted
        :func:`mgarch` result (then ``covariances`` is not needed).
    covariances : array (T, K, K) or (T, K * K), optional
        Fitted conditional covariance matrices ``H_t``, from any model;
        one K x K matrix means a constant covariance. With standardised
        residuals pass the conditional correlations.
    lags : int, default 10
        ``m``, the number of autocorrelations.

    Returns
    -------
    pandas.DataFrame
        Index ``Q(m)``, ``rank``, ``Q_k(m)`` and ``robust``; columns
        ``statistic``, ``df`` and ``p``.

        * ``Q(m)``: Ljung-Box statistic of ``e_t = a_t' H_t^{-1} a_t - K``,
          ``chi2(m)``;
        * ``rank``: the same on the ranks of ``e_t`` (robust to heavy
          tails), ``chi2(m)``;
        * ``Q_k(m)``: multivariate Ljung-Box statistic (:func:`mq`) of the
          squares of ``H_t^{-1/2} a_t`` (symmetric root), ``chi2(K^2 m)``;
        * ``robust``: ``Q_k(m)`` without the dates whose ``e_t`` exceeds its
          95th percentile, ``chi2(K^2 m)``.

    Notes
    -----
    :func:`march_test` is the same battery before a volatility model is
    fitted (with the constant sample covariance). The chi-squared laws
    ignore that the parameters were estimated.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=(400, 2))
    >>> t = sp.mgarch_diag(e, np.eye(2), lags=5)
    >>> list(t.index)
    ['Q(m)', 'rank', 'Q_k(m)', 'robust']
    >>> t["df"].tolist()
    [5, 5, 20, 20]

    References
    ----------
    [@tsay2014multivariate]
    """
    who = "mgarch_diag"
    if covariances is None:
        if not hasattr(resid, "covariances"):
            raise MethodIncompatibility(
                f"{who}: covariances is required with a residual matrix.",
                recovery_hint="Pass the fitted sp.mgarch result, or the "
                "covariance path as the second argument.",
            )
        covariances, resid = resid.covariances, resid.residuals
    X = _matrix(resid, who)
    T, k = X.shape
    h = _lags_arg(lags, T, who)
    H = _covariance_path(covariances, T, k, who)
    u = whiten(X, H, who)
    e = np.sum(u * u, axis=1) - k
    lag = np.arange(1, h + 1)
    q1 = float(T * (T + 2) * np.sum(_acf(e, h) ** 2 / (T - lag)))
    q2 = _rank_statistic(e, h)
    q3 = float(np.sum(_qk_terms(u**2, h)))
    kept = (u**2)[e <= np.quantile(e, 0.95)]
    if kept.shape[0] <= h + 2:
        raise DataInsufficient(
            f"{who}: too few observations remain for the robust test.",
            recovery_hint="Lower lags or use a longer series.",
        )
    q4 = float(np.sum(_qk_terms(kept, h)))
    stat = np.array([q1, q2, q3, q4])
    df = np.array([h, h, k * k * h, k * k * h])
    table = pd.DataFrame(
        {"statistic": stat, "df": df, "p": stats.chi2.sf(stat, df)},
        index=["Q(m)", "rank", "Q_k(m)", "robust"],
    )
    table.attrs["lags"] = h
    return table


def _rank_statistic(e: np.ndarray, h: int) -> float:
    """Dufour and Roy's rank portmanteau statistic with exact moments."""
    T = e.size
    lag = np.arange(1, h + 1)
    rr = _acf(stats.rankdata(e), h)
    mu = -(T - lag) / (T * (T - 1))
    v = (
        5 * T**4
        - (5 * lag + 9) * T**3
        + 9 * (lag - 2) * T**2
        + 2 * lag * (5 * lag + 8) * T
        + 16 * lag**2
    ) / (5 * (T - 1) ** 2 * T**2 * (T + 1))
    return float(np.sum((rr - mu) ** 2 / v))


@dataclass
class CommonVolatilityResult(ResultProtocolMixin):
    """Principal volatility components returned by
    :func:`common_volatility`.

    Attributes
    ----------
    eigenvalues, proportion : Series
        Eigenvalues of the cumulative generalised kurtosis matrix and their
        shares, in decreasing order. A value near zero means a linear
        combination of the series without conditional heteroskedasticity.
    transform : DataFrame, K x K
        Columns ``m_i`` (unit length): the component is ``x_t' m_i``.
    components : DataFrame, T x K
        The components of the (demeaned or VAR-filtered) series.
    arch_tests : DataFrame
        F tests for ARCH effects in each component.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> res = sp.common_volatility(rng.normal(size=(300, 2)), lags=3)
    >>> res.transform.shape
    (2, 2)
    """

    eigenvalues: pd.Series
    proportion: pd.Series
    transform: pd.DataFrame
    components: pd.DataFrame
    arch_tests: pd.DataFrame
    lags: int
    var_lags: int
    n_obs: int

    def summary(self) -> str:
        lines = [
            "Principal volatility components",
            f"  observations {self.n_obs}, lags {self.lags}, "
            f"VAR order removed {self.var_lags}",
            "",
            "  component  eigenvalue  proportion   ARCH F tests (p)",
        ]
        for c in self.eigenvalues.index:
            t = self.arch_tests.loc[c]
            ps = "  ".join(f"m={m}: {p:.4f}" for m, p in zip(t["lags"], t["p"]))
            lines.append(
                f"  {c:<9}  {self.eigenvalues[c]:10.4f}  "
                f"{self.proportion[c]:10.4f}   {ps}"
            )
        lines += ["", "  Transformation (columns are components)"]
        lines.append(self.transform.to_string(float_format=lambda v: f"{v:9.4f}"))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def common_volatility(
    data: Any,
    y: Optional[Sequence[str]] = None,
    *,
    lags: int = 10,
    var_lags: int = 0,
    test_lags: Sequence[int] = (10, 20, 30),
) -> CommonVolatilityResult:
    """Principal volatility components: linear combinations of K series
    ordered by their conditional heteroskedasticity (Hu and Tsay;
    ``MTS::comVol``).

    Parameters
    ----------
    data : DataFrame or array, T x K
        The series, in time order.
    y : list of str, optional
        Columns of ``data`` to use (default: every numeric column).
    lags : int, default 10
        Lags of the generalised kurtosis matrix.
    var_lags : int, default 0
        Order of a VAR (with constant) fitted first; its residuals are
        analysed. 0 only removes the means. ``MTS::comVol`` uses 1 unless
        ``p = 0`` is given.
    test_lags : sequence of int, default (10, 20, 30)
        Lag orders of the F tests for ARCH effects in each component.

    Returns
    -------
    CommonVolatilityResult
        ``eigenvalues``, ``proportion``, ``transform``, ``components`` and
        ``arch_tests``.

    Notes
    -----
    With ``x_t = S^{-1/2} e_t`` the standardised series, the matrix is
    ``G = sum_l sum_{i <= j} C_{l,ij}^2 / (K (K + 1) / 2)``, where
    ``C_{l,ij}`` is the matrix of covariances of ``x_t x_t'`` with
    ``x_{i,t-l} x_{j,t-l}`` (weighted by ``((T - l) / T)^2`` as in
    ``comVol``). A combination that is constant in conditional variance is
    an eigenvector of ``G`` with eigenvalue zero: a common volatility
    ("co-volatility") relation. The smallest eigenvalues and the F tests
    point to them; there is no formal test for their number here. The F
    tests regress the squared component on its own lags and a constant.

    Examples
    --------
    Two series that share one ARCH factor:

    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> T = 2000
    >>> f = np.zeros(T)
    >>> for t in range(1, T):
    ...     f[t] = np.sqrt(0.4 + 0.6 * f[t - 1] ** 2) * rng.normal()
    >>> x = np.column_stack([f + rng.normal(size=T), f + rng.normal(size=T)])
    >>> res = sp.common_volatility(x, lags=5)
    >>> bool(res.proportion.iloc[0] > 0.9)   # one volatile direction
    True
    >>> bool(res.arch_tests.loc["pvc2", "p"].min() > 0.01)
    True

    References
    ----------
    [@hu2014principal; @tsay2014multivariate]
    """
    who = "common_volatility"
    if y is not None:
        if not isinstance(data, pd.DataFrame):
            raise MethodIncompatibility(
                f"{who}: y= names columns of a DataFrame.",
                recovery_hint="Pass data=df, or drop y=.",
            )
        data = data[[y] if isinstance(y, str) else list(y)]
    if isinstance(data, pd.DataFrame):
        data = data.select_dtypes(include=[np.number])
        names: List[str] = [str(c) for c in data.columns]
    X = _matrix(data, who)
    if not isinstance(data, pd.DataFrame):
        names = [f"y{i + 1}" for i in range(X.shape[1])]
    k = X.shape[1]
    if k < 2:
        raise MethodIncompatibility(
            f"{who}: needs at least two series.",
            recovery_hint="Use sp.garch or an ARCH-LM test for one series.",
        )
    if isinstance(var_lags, bool) or int(var_lags) != var_lags or var_lags < 0:
        raise MethodIncompatibility(
            f"{who}: var_lags must be a non-negative integer, got {var_lags!r}.",
            recovery_hint="Use var_lags=0 to remove only the means.",
        )
    p = int(var_lags)
    if p == 0:
        e = X - X.mean(axis=0)
    else:
        Z = np.column_stack(
            [np.ones(X.shape[0] - p)] + [X[p - j : -j] for j in range(1, p + 1)]
        )
        e = X[p:] - Z @ _lstsq(Z, X[p:], rcond=None)[0]
    T = e.shape[0]
    h = _lags_arg(lags, T, who)
    w, V = np.linalg.eigh(np.cov(e, rowvar=False))
    if w[0] <= 1e-12 * w[-1]:
        raise NumericalInstability(
            f"{who}: the covariance matrix of the series is singular.",
            recovery_hint="Drop the series that is a combination of the others.",
        )
    root = (V / np.sqrt(w)) @ V.T
    x = e @ root
    ii, jj = np.triu_indices(k)
    pairs = x[:, ii] * x[:, jj]
    G = np.zeros((k, k))
    for lag in range(1, h + 1):
        a = pairs[lag:] - pairs[lag:].mean(axis=0)
        b = pairs[:-lag] - pairs[:-lag].mean(axis=0)
        C = a.T @ b / (T - lag - 1.0) * ((T - lag) / T) ** 2
        for col in range(ii.size):
            M = np.zeros((k, k))
            M[ii, jj] = C[:, col]
            M[jj, ii] = C[:, col]
            G += M @ M
    G /= k * (k + 1) / 2.0
    val, vec = np.linalg.eigh(G)
    val, vec = val[::-1], vec[:, ::-1]
    M = root @ vec
    M = M / np.sqrt(np.sum(M * M, axis=0))
    M = M * np.where(M[np.argmax(np.abs(M), axis=0), np.arange(k)] < 0, -1.0, 1.0)
    comp = e @ M
    labels = [f"pvc{i + 1}" for i in range(k)]
    rows = []
    for i in range(k):
        for m in test_lags:
            m = _lags_arg(m, T, who)
            f_stat, df2 = _arch_f(comp[:, i], m)
            rows.append(
                (labels[i], m, f_stat, m, df2, float(stats.f.sf(f_stat, m, df2)))
            )
    tests = pd.DataFrame(
        rows, columns=["component", "lags", "F", "df1", "df2", "p"]
    ).set_index("component")
    index = data.index[p:] if isinstance(data, pd.DataFrame) else None
    return CommonVolatilityResult(
        eigenvalues=pd.Series(val, index=labels, name="eigenvalue"),
        proportion=pd.Series(val / val.sum(), index=labels, name="proportion"),
        transform=pd.DataFrame(M, index=names, columns=labels),
        components=pd.DataFrame(comp, columns=labels, index=index),
        arch_tests=tests,
        lags=h,
        var_lags=p,
        n_obs=T,
    )


def _arch_f(x: np.ndarray, m: int) -> tuple:
    """F test that the ``m`` lags of ``x^2`` do not predict ``x^2``."""
    x2 = x * x
    n = x2.size - m
    df2 = n - m - 1
    if df2 < 1:
        raise DataInsufficient(
            f"common_volatility: an ARCH test with {m} lags needs more than "
            f"{2 * m + 1} observations.",
            recovery_hint="Lower test_lags.",
        )
    Y = x2[m:]
    Z = np.column_stack([np.ones(n)] + [x2[m - j : -j] for j in range(1, m + 1)])
    r = Y - Z @ _lstsq(Z, Y, rcond=None)[0]
    ssr = float(r @ r)
    sst = float(np.sum((Y - Y.mean()) ** 2))
    return ((sst - ssr) / m) / (ssr / df2), df2
