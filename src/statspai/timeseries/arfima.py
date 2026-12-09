"""ARFIMA(p, d, q): fractionally integrated ARMA models with regressors.

``method='mle'`` maximises the exact Gaussian likelihood (Stata ``arfima``,
R ``arfima::arfima``): the autocovariances of the ARFIMA process are those
of fractional noise filtered by the ARMA part, and the likelihood is
evaluated by the Durbin-Levinson recursion. The regression coefficients
and the innovation variance are profiled out (generalised least squares
given the dynamics); standard errors come from the observed information
of the full likelihood.

``method='whittle'`` maximises Whittle's frequency-domain approximation
over the Fourier frequencies of the demeaned series.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special, stats

from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ._arma_utils import _autocovariances

__all__ = ["arfima", "ARFIMAResult"]


# ------------------------------------------------------------ covariances
def _fn_acvf(d: float, m: int) -> np.ndarray:
    """Autocovariances 0 .. m of fractional noise ``(1 - B)^{-d} e_t`` with
    unit innovation variance."""
    g = np.empty(m + 1)
    g[0] = np.exp(special.gammaln(1.0 - 2.0 * d) - 2.0 * special.gammaln(1.0 - d))
    if m:
        h = np.arange(1, m + 1, dtype=float)
        g[1:] = g[0] * np.cumprod((h - 1.0 + d) / (h - d))
    return g


def _arma_lags_needed(phi: np.ndarray) -> int:
    """Lags after which the ARMA autocovariances are below 1e-16 of the
    variance (geometric decay at the largest inverse root modulus)."""
    if phi.size == 0:
        return 0
    roots = np.roots(np.r_[-phi[::-1], 1.0])
    rho = float(np.max(1.0 / np.abs(roots)))
    if rho < 1e-8:
        return 50
    return int(min(max(50, np.ceil(np.log(1e-17) / np.log(rho)) + 50), 20000))


def arfima_acvf(phi: np.ndarray, theta: np.ndarray, d: float, n: int) -> np.ndarray:
    """Autocovariances 0 .. n-1 of ARFIMA(p, d, q) with unit innovation
    variance: ``gamma(h) = sum_k c(k) gamma_d(h - k)``, ``c`` the ARMA
    autocovariances and ``gamma_d`` those of fractional noise."""
    q = theta.size
    K = max(_arma_lags_needed(phi), q)
    gd = _fn_acvf(d, n + K)
    if phi.size == 0 and q == 0:
        return gd[:n]
    c = _autocovariances(phi, theta, K)
    c_full = np.r_[c[:0:-1], c]  # lags -K .. K
    # gamma_d at |h - k| for h = 0 .. n-1, k = -K .. K
    gd_two = np.r_[gd[K:0:-1], gd[: n + K]]  # lags -K .. n+K-1
    if gd_two.size * c_full.size > 40_000_000:
        # FFT convolution: a strongly persistent AR part needs thousands
        # of lags, and the direct sum then costs O(n K)
        from scipy.signal import fftconvolve

        out = fftconvolve(gd_two, c_full[::-1], mode="valid")
    else:
        out = np.convolve(gd_two, c_full[::-1], mode="valid")
    return np.asarray(out[K : K + n] if out.size >= K + n else out[:n])


def _dl_errors(gamma: np.ndarray, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One-step prediction errors of each column of ``Z`` given its past, and
    their variances relative to the innovation variance.

    The innovations decomposition of the Toeplitz covariance ``G = L L'``:
    the errors are ``diag(L) L^{-1} z`` and their variances ``diag(L)^2``,
    computed by the Durbin-Levinson recursion in ``O(n^2)`` operations and
    ``O(n)`` memory (compiled, ``_arima_arfima_core``). Releases through
    1.49 factored the matrix for ``n <= 2500`` (``O(n^3)``) and ran the
    recursion as a NumPy loop above that, seconds per likelihood on a
    series of 10,000; the two agree to rounding error (about 1e-13).
    A non-positive variance (autocovariances that are not positive
    definite) is returned as -1 and rejected by the callers.
    """
    from ._arima_arfima_core import durbin_levinson_errors

    Z2 = Z.reshape(Z.shape[0], -1)
    E, r = durbin_levinson_errors(
        np.ascontiguousarray(gamma, dtype=float),
        np.ascontiguousarray(Z2, dtype=float),
    )
    return E.reshape(Z.shape), r


def _profile(
    y: np.ndarray, X: Optional[np.ndarray], gamma: np.ndarray
) -> Tuple[float, np.ndarray, float, np.ndarray, np.ndarray]:
    """Profile log-likelihood, GLS coefficients, innovation variance,
    standardised one-step errors and their relative variances."""
    n = y.size
    Z = y.reshape(-1, 1) if X is None else np.column_stack([y, X])
    E, r = _dl_errors(gamma, Z)
    if np.any(r <= 0.0) or not np.isfinite(r).all():
        return -np.inf, np.empty(0), np.nan, np.empty(0), r
    w = 1.0 / np.sqrt(r)
    ey = E[:, 0] * w
    if X is None:
        beta = np.empty(0)
        u = ey
    else:
        EX = E[:, 1:] * w[:, None]
        beta = np.linalg.lstsq(EX, ey, rcond=None)[0]
        u = ey - EX @ beta
    s2 = float(u @ u) / n
    ll = -0.5 * n * (np.log(2.0 * np.pi * s2) + 1.0) - 0.5 * float(np.sum(np.log(r)))
    return ll, beta, s2, u, r


def _full_loglik(
    theta_all: np.ndarray, y: np.ndarray, X: Optional[np.ndarray], p: int, q: int
) -> float:
    """Exact log-likelihood at ``[beta, ar, ma, d, sigma2]``."""
    k = 0 if X is None else X.shape[1]
    beta = theta_all[:k]
    phi = theta_all[k : k + p]
    th = theta_all[k + p : k + p + q]
    d = theta_all[k + p + q]
    s2 = theta_all[-1]
    if not (-0.5 < d < 0.5) or s2 <= 0.0:
        return -np.inf
    gamma = arfima_acvf(phi, th, d, y.size)
    u = y - X @ beta if X is not None else y
    E, r = _dl_errors(gamma, u.reshape(-1, 1))
    if np.any(r <= 0.0):
        return -np.inf
    e = E[:, 0]
    n = y.size
    return float(
        -0.5 * n * np.log(2.0 * np.pi * s2)
        - 0.5 * np.sum(np.log(r))
        - 0.5 * np.sum(e * e / r) / s2
    )


def _hessian(f: Any, x: np.ndarray, scale: Optional[np.ndarray] = None) -> np.ndarray:
    """Central-difference Hessian of a scalar function.

    The step of each parameter is ``1e-4 * max(|x_i|, scale_i)``, with
    ``scale`` the parameter's natural unit (default one). A fixed floor of
    one is wrong for parameters measured in the units of the data: the
    innovation variance of a series with variance 1e-4 was stepped by its
    own size, and its standard error came out six times too small.
    """
    k = x.size
    unit = np.ones(k) if scale is None else np.asarray(scale, dtype=float)
    h = 1e-4 * np.maximum(unit, np.abs(x))
    H = np.empty((k, k))
    f0 = f(x)
    for i in range(k):
        for j in range(i, k):
            if i == j:
                xp, xm = x.copy(), x.copy()
                xp[i] += h[i]
                xm[i] -= h[i]
                H[i, i] = (f(xp) - 2.0 * f0 + f(xm)) / h[i] ** 2
            else:
                vals = []
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    xx = x.copy()
                    xx[i] += si * h[i]
                    xx[j] += sj * h[j]
                    vals.append(f(xx))
                H[i, j] = H[j, i] = (vals[0] - vals[1] - vals[2] + vals[3]) / (
                    4.0 * h[i] * h[j]
                )
    return H


def _transform(u: np.ndarray, p: int, q: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Unconstrained search vector to stationary AR, invertible MA and
    ``-0.5 < d < 0.5``."""
    from statsmodels.tsa.statespace.tools import constrain_stationary_univariate

    phi = constrain_stationary_univariate(u[:p]) if p else np.empty(0)
    th = -constrain_stationary_univariate(u[p : p + q]) if q else np.empty(0)
    d = 0.5 * np.tanh(u[p + q])
    return np.asarray(phi), np.asarray(th), float(d)


def _untransform(phi: np.ndarray, th: np.ndarray, d: float) -> np.ndarray:
    from statsmodels.tsa.statespace.tools import unconstrain_stationary_univariate

    a = unconstrain_stationary_univariate(phi) if phi.size else np.empty(0)
    b = unconstrain_stationary_univariate(-th) if th.size else np.empty(0)
    return np.asarray(np.r_[a, b, np.arctanh(np.clip(2.0 * d, -0.999, 0.999))])


# ---------------------------------------------------------------- result
@dataclass
class ARFIMAResult(ResultProtocolMixin):
    """Fitted ARFIMA model returned by :func:`statspai.arfima`.

    Attributes
    ----------
    params : pandas.Series
        ``const`` (and regressors), ``ar.L1 ..``, ``ma.L1 ..``, ``d`` and
        ``sigma2`` (Stata's ``_cons``, ``L.ar``, ``L.ma``, ``d``,
        ``/sigma2``).
    se : pandas.Series
        Standard errors, also as ``std_errors`` (observed information;
        Whittle: inverse Hessian of the Whittle likelihood, no row for
        ``const`` or ``sigma2``).
    vcov : pandas.DataFrame
    log_likelihood : float
        Exact Gaussian log-likelihood (``method='mle'``); for Whittle the
        exact likelihood evaluated at the Whittle estimates.
    residuals : np.ndarray
        One-step prediction errors of the exact predictor given the past.
    fitted_values : np.ndarray
    n : int
    method : str
    order : (p, q)

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> res = sp.arfima(rng.normal(size=200))
    >>> list(res.params.index)
    ['const', 'd', 'sigma2']
    """

    params: pd.Series
    se: pd.Series
    vcov: pd.DataFrame
    log_likelihood: float
    residuals: np.ndarray
    fitted_values: np.ndarray
    n: int
    method: str
    order: Tuple[int, int]
    exog_names: Tuple[str, ...] = ()
    model_info: Dict[str, Any] = field(default_factory=dict)
    _y: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    _X: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def std_errors(self) -> pd.Series:
        """Alias of ``se``, the name the other estimators use."""
        return self.se

    @property
    def d(self) -> float:
        """The fractional-differencing parameter."""
        return float(self.params["d"])

    @property
    def aic(self) -> float:
        """``-2 ll + 2 k``, ``k`` the estimated parameters."""
        return -2.0 * self.log_likelihood + 2.0 * len(self.params)

    @property
    def bic(self) -> float:
        """``-2 ll + k log n``."""
        return float(-2.0 * self.log_likelihood + len(self.params) * np.log(self.n))

    @property
    def tvalues(self) -> pd.Series:
        """z statistics of the parameters that have a standard error."""
        common = self.se.index
        return self.params[common] / self.se

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided normal p-values."""
        return pd.Series(
            2.0 * stats.norm.sf(np.abs(self.tvalues.to_numpy())), index=self.se.index
        )

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """Normal confidence intervals.

        Parameters
        ----------
        alpha : float, default 0.05

        Returns
        -------
        pandas.DataFrame
            ``lower`` / ``upper`` by parameter.
        """
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        est = self.params[self.se.index]
        return pd.DataFrame({"lower": est - z * self.se, "upper": est + z * self.se})

    def _dynamics(self) -> Tuple[np.ndarray, np.ndarray, float]:
        p, q = self.order
        phi = np.array([self.params[f"ar.L{i}"] for i in range(1, p + 1)])
        th = np.array([self.params[f"ma.L{i}"] for i in range(1, q + 1)])
        return phi, th, self.d

    def forecast(
        self, horizon: int = 10, alpha: float = 0.05, exog: Optional[Any] = None
    ) -> pd.DataFrame:
        """Best linear predictions from the whole sample, with intervals.

        Parameters
        ----------
        horizon : int, default 10
        alpha : float, default 0.05
            One minus the coverage of the normal interval.
        exog : array-like, optional
            Future values of the regressors (one row per period), required
            when the model has regressors other than the constant.

        Returns
        -------
        pandas.DataFrame
            ``forecast``, ``se``, ``lower``, ``upper``.

        Notes
        -----
        The predictor of ``y_{n+h}`` is ``x_{n+h}' beta + g_h' G^{-1} u``,
        ``G`` the autocovariance matrix of the sample and ``g_h`` the
        covariances of ``u_{n+h}`` with it; its mean squared error is
        ``gamma(0) - g_h' G^{-1} g_h`` (parameters treated as known).
        """
        from scipy.linalg import solve_toeplitz

        h = int(horizon)
        if h < 1:
            raise MethodIncompatibility(
                f"ARFIMAResult.forecast: horizon must be at least 1, got {horizon!r}.",
                recovery_hint="Pass a positive number of periods.",
            )
        k_user = len(self.exog_names)
        Xf: Optional[np.ndarray] = None
        if k_user:
            if exog is None:
                raise MethodIncompatibility(
                    "ARFIMAResult.forecast: the model has regressors "
                    f"({', '.join(self.exog_names)}); pass their future values "
                    "in exog=.",
                    recovery_hint="One row per forecast period.",
                )
            Xf = np.asarray(exog, dtype=float).reshape(h, k_user)
        elif exog is not None:
            raise MethodIncompatibility(
                "ARFIMAResult.forecast: exog was given but the model has no "
                "regressors.",
                recovery_hint="Drop exog=.",
            )
        phi, th, d = self._dynamics()
        s2 = float(self.params["sigma2"])
        n = self.n
        gamma = arfima_acvf(phi, th, d, n + h) * s2
        reg_names = [
            nm for nm in self.params.index if nm in ("const",) + self.exog_names
        ]
        beta = self.params[reg_names].to_numpy(dtype=float)
        u = self._y - (self._X @ beta if self._X is not None else 0.0)
        col = gamma[:n]
        preds, ses = [], []
        for step in range(1, h + 1):
            g = gamma[step : step + n][::-1]  # cov(u_{n+step}, u_1 .. u_n)
            a = solve_toeplitz(col, g)
            preds.append(float(a @ u))
            ses.append(float(np.sqrt(max(gamma[0] - g @ a, 0.0))))
        mean_f = np.zeros(h)
        if "const" in self.params.index:
            mean_f += float(self.params["const"])
        if Xf is not None:
            mean_f += Xf @ self.params[list(self.exog_names)].to_numpy(dtype=float)
        pred = mean_f + np.asarray(preds)
        se = np.asarray(ses)
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        return pd.DataFrame(
            {
                "forecast": pred,
                "se": se,
                "lower": pred - z * se,
                "upper": pred + z * se,
            },
            index=pd.RangeIndex(n, n + h),
        )

    def summary(self) -> str:
        """Plain-text table."""
        p, q = self.order
        lines = [
            f"ARFIMA({p}, d, {q}) by "
            + ("exact maximum likelihood" if self.method == "mle" else "Whittle"),
            f"  observations   {self.n}",
            f"  log-likelihood {self.log_likelihood:.4f}",
            "",
            f"  {'':<10s} {'coef':>12s} {'std err':>12s}",
        ]
        for nm, val in self.params.items():
            s = self.se.get(nm, np.nan)
            lines.append(f"  {nm:<10s} {val:>12.6f} {s:>12.6f}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


# ----------------------------------------------------------------- fit
def _resolve_inputs(
    y: Any, exog: Any, data: Optional[pd.DataFrame]
) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[str, ...]]:
    from .spectral import _series

    names: Tuple[str, ...] = ()
    if data is not None:
        if not isinstance(y, str):
            raise MethodIncompatibility(
                "sp.arfima: with data=, y must name a column.",
                recovery_hint="sp.arfima('y', data=df).",
            )
        x = _series(data, y, "arfima")
        if exog is not None:
            cols = [exog] if isinstance(exog, str) else list(exog)
            missing = [c for c in cols if c not in data.columns]
            if missing:
                raise MethodIncompatibility(
                    f"sp.arfima: exog columns {missing} are not in data.",
                    recovery_hint="Check the column names.",
                )
            names = tuple(str(c) for c in cols)
            exog = data[cols].to_numpy(dtype=float)
    else:
        if isinstance(y, str):
            raise MethodIncompatibility(
                f"sp.arfima: y={y!r} names a column; pass data= as well.",
                recovery_hint=f"sp.arfima({y!r}, data=df).",
            )
        x = _series(y, None, "arfima")
        if exog is not None:
            if isinstance(exog, pd.DataFrame):
                names = tuple(str(c) for c in exog.columns)
            elif isinstance(exog, pd.Series):
                names = (str(exog.name or "x1"),)
            exog = np.asarray(exog, dtype=float)
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            if not names:
                names = tuple(f"x{i + 1}" for i in range(exog.shape[1]))
    X = None
    if exog is not None:
        X = np.asarray(exog, dtype=float)
        if X.shape[0] != x.size:
            raise MethodIncompatibility(
                f"sp.arfima: exog has {X.shape[0]} rows and the series {x.size}.",
                recovery_hint="Align the regressors with the series.",
            )
        if not np.isfinite(X).all():
            raise MethodIncompatibility(
                "sp.arfima: exog has missing values.",
                recovery_hint="Drop or fill those rows first.",
            )
    return x, X, names


def arfima(
    y: Any,
    ar: int = 0,
    ma: int = 0,
    exog: Optional[Any] = None,
    data: Optional[pd.DataFrame] = None,
    trend: str = "c",
    method: str = "mle",
) -> ARFIMAResult:
    """Fit an ARFIMA(p, d, q) model, with a mean and regressors.

    ``phi(B) (1 - B)^d (y_t - x_t' beta) = theta(B) e_t`` with
    ``-0.5 < d < 0.5``, ``phi(B) = 1 - phi_1 B - ...`` and
    ``theta(B) = 1 + theta_1 B + ...`` (Stata's sign convention).

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series (a column name with ``data=``), in time order.
    ar, ma : int, default 0
        Autoregressive and moving-average orders.
    exog : array-like, DataFrame or list of str, optional
        Regressors of the mean (column names with ``data=``).
    data : pandas.DataFrame, optional
    trend : {'c', 'n'}, default 'c'
        ``'c'`` estimates a constant (Stata's default); ``'n'`` none
        (Stata ``noconstant``).
    method : {'mle', 'whittle'}, default 'mle'
        ``'mle'``: exact Gaussian maximum likelihood, Stata ``arfima``.
        ``'whittle'``: Whittle's approximation, minimising
        ``sum_j [log f(lambda_j) + I(lambda_j) / f(lambda_j)]`` over the
        Fourier frequencies ``lambda_j = 2 pi j / n``,
        ``j = 1 .. floor((n - 1) / 2)``, of the demeaned series; regressors
        are not allowed and the constant is the sample mean (R
        ``longmemo::WhittleEst(x, model = "fARIMA")``).

    Returns
    -------
    ARFIMAResult
        ``params``, ``se``, ``vcov``, ``log_likelihood``, ``residuals``,
        ``d``, ``forecast()``, ``summary()``.

    Notes
    -----
    The autocovariances are ``gamma(h) = sum_k c(k) gamma_d(h - k)`` with
    ``c`` the autocovariances of the ARMA part and ``gamma_d`` those of
    fractional noise, ``gamma_d(0) = Gamma(1 - 2d) / Gamma(1 - d)^2``; the
    likelihood is evaluated in ``O(n^2)`` by the Durbin-Levinson
    recursion. Standard errors of ``'mle'`` are the inverse of the
    numerical Hessian of the full log-likelihood (Stata's default OIM),
    with each step in the units of its parameter, so they scale with the
    data as the estimates do. Releases through 1.49.0 stepped every
    parameter by at least 1e-4: on a series with variance near 1e-4 the
    standard error of ``sigma2`` came out several times too small, and a
    regressor with a small coefficient (a time trend) left the
    information matrix indefinite.
    Those of ``'whittle'`` are asymptotic: the inverse of
    ``(n / 2 pi) int_0^pi grad log f grad log f' d lambda`` at the estimates
    (``sqrt(6 / (pi^2 n))`` for ``d`` in ARFIMA(0, d, 0)); ``const`` (the
    sample mean) and ``sigma2`` have none. The Whittle criterion is
    normalised as in R ``longmemo::WhittleEst``: for an ARFIMA model
    ``log f`` integrates to ``log(sigma2 / 2 pi)``, so only
    ``sum_j I_j / f_j`` is minimised; ``sigma2`` is
    ``(2 pi / m) sum_j I_j / g_j`` over the ``m`` frequencies (longmemo's
    ``theta1`` divides the same sum by ``m + 1`` and by ``2 pi``).

    The ARFIMA(0, d, 0) likelihood is flat in the mean when ``d`` is close
    to 0.5: the constant is then poorly determined (its standard error
    grows without bound), as in Stata.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> e = rng.normal(size=2500)
    >>> j = np.arange(1, 2500)
    >>> psi = np.r_[1.0, np.cumprod((j - 1 + 0.3) / j)]
    >>> x = np.convolve(e, psi)[:2500][2000:]
    >>> res = sp.arfima(x)
    >>> 0.1 < res.d < 0.5
    True
    >>> res.forecast(3).shape
    (3, 4)
    """
    meth = str(method).lower()
    if meth not in ("mle", "whittle"):
        raise MethodIncompatibility(
            f"sp.arfima: method={method!r} is not 'mle' or 'whittle'.",
            recovery_hint="'mle' is Stata's arfima; 'whittle' the frequency-"
            "domain approximation.",
        )
    if trend not in ("c", "n"):
        raise MethodIncompatibility(
            f"sp.arfima: trend={trend!r} is not 'c' or 'n'.",
            recovery_hint="'c' estimates a constant, 'n' none.",
        )
    for nm, v in (("ar", ar), ("ma", ma)):
        if isinstance(v, bool) or int(v) != v or int(v) < 0:
            raise MethodIncompatibility(
                f"sp.arfima: {nm}={v!r} is not a non-negative integer.",
                recovery_hint="Pass the order, e.g. ar=1.",
            )
    p, q = int(ar), int(ma)
    x, Xu, names = _resolve_inputs(y, exog, data)
    n = x.size
    if meth == "whittle" and Xu is not None:
        raise MethodIncompatibility(
            "sp.arfima: method='whittle' does not take regressors.",
            recovery_hint="Use method='mle', or regress first and pass the residuals.",
        )
    cols: List[np.ndarray] = []
    reg_names: List[str] = []
    if trend == "c":
        cols.append(np.ones(n))
        reg_names.append("const")
    if Xu is not None:
        cols.extend(Xu.T)
        reg_names.extend(names)
    X = np.column_stack(cols) if cols else None
    k = len(reg_names)
    n_par = k + p + q + 2
    if n < max(20, 2 * n_par):
        raise DataInsufficient(
            f"sp.arfima: {n} observations for {n_par} parameters; long memory "
            "is not identified in so short a series.",
            recovery_hint="Use at least 20 observations and twice the parameters.",
            diagnostics={"n": int(n), "n_params": int(n_par)},
        )
    if X is not None and np.linalg.matrix_rank(X) < X.shape[1]:
        raise MethodIncompatibility(
            "sp.arfima: the regressors (with the constant) are collinear.",
            recovery_hint="Drop a regressor or use trend='n'.",
        )
    if np.ptp(x) == 0.0:
        raise DataInsufficient(
            "sp.arfima: the series is constant.",
            recovery_hint="Check the series.",
        )
    from scipy import optimize

    from ._spectral_longmemory import whittle_inputs, whittle_objective

    d0 = 0.1
    try:
        from ._spectral_longmemory import gph

        d0 = float(np.clip(gph(x).d, -0.4, 0.4))
    except (DataInsufficient, MethodIncompatibility):
        d0 = 0.1
    starts = [
        _untransform(np.zeros(p), np.zeros(q), d0),
        _untransform(np.zeros(p), np.zeros(q), 0.1),
    ]
    if p or q:
        starts.append(_untransform(np.full(p, 0.3), np.full(q, 0.2), 0.05))

    if meth == "mle":

        def objective(u: np.ndarray) -> float:
            phi, th, d = _transform(u, p, q)
            with np.errstate(all="ignore"):
                gamma = arfima_acvf(phi, th, d, n)
                ll = _profile(x, X, gamma)[0]
            return -ll if np.isfinite(ll) else 1e300

    else:
        lam, per = whittle_inputs(x)

        def objective(u: np.ndarray) -> float:
            phi, th, d = _transform(u, p, q)
            with np.errstate(all="ignore"):
                val = whittle_objective(lam, per, phi, th, d)[0]
            return val if np.isfinite(val) else 1e300

    best: Any = None
    for u0 in starts:
        if best is not None and objective(u0) > best.fun + 50.0:
            continue
        try:
            res = optimize.minimize(
                objective, u0, method="BFGS", options={"gtol": 1e-7, "maxiter": 500}
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None or not np.isfinite(best.fun) or best.fun >= 1e300:
        raise MethodIncompatibility(
            "sp.arfima: the likelihood could not be maximised from any "
            "starting value.",
            recovery_hint="Try lower orders.",
        )
    polish = optimize.minimize(
        objective,
        best.x,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 200 * (p + q + 1)},
    )
    if polish.fun < best.fun:
        best = polish
    phi, th, d = _transform(best.x, p, q)
    if abs(d) > 0.499:
        warnings.warn(
            f"sp.arfima: d = {d:.4f} is at the boundary of the stationary "
            "region (-0.5, 0.5); the series may need differencing first.",
            ConvergenceWarning,
            stacklevel=2,
        )
    arma_names = [f"ar.L{i}" for i in range(1, p + 1)] + [
        f"ma.L{i}" for i in range(1, q + 1)
    ]
    gamma = arfima_acvf(phi, th, d, n)
    ll, beta, s2, _, r = _profile(x, X, gamma)
    if meth == "whittle":
        beta = np.array([x.mean()]) if k else np.empty(0)
        lam, per = whittle_inputs(x)
        s2 = whittle_objective(lam, per, phi, th, d)[1]
        names_w = arma_names + ["d"]
        from ._spectral_longmemory import whittle_information

        H = whittle_information(phi, th, n)
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError as exc:
            raise MethodIncompatibility(
                "sp.arfima: the Whittle criterion has a singular Hessian; a "
                "parameter is not identified.",
                recovery_hint="Lower the ARMA orders.",
            ) from exc
        se_names = names_w
        theta_all = np.r_[beta, phi, th, d, s2]
        ll = _full_loglik(theta_all, x, X, p, q)
    else:
        theta_all = np.r_[beta, phi, th, d, s2]
        # steps in the units of each parameter: regression coefficients in
        # those of y per unit of their regressor, the innovation variance
        # in its own; the ARMA coefficients and d are unit-free. The
        # standard errors then scale with the data as the estimates do.
        sd_y = float(np.std(x)) or 1.0
        reg_unit = (
            sd_y / np.maximum(np.sqrt(np.mean(X * X, axis=0)), 1e-300)
            if X is not None
            else np.empty(0)
        )
        unit = np.r_[reg_unit, np.ones(p + q + 1), s2]
        H = _hessian(lambda v: _full_loglik(v, x, X, p, q), theta_all, unit)
        try:
            cov = np.linalg.inv(-H)
        except np.linalg.LinAlgError as exc:
            raise MethodIncompatibility(
                "sp.arfima: the information matrix is singular; a parameter "
                "is not identified.",
                recovery_hint="Lower the ARMA orders or drop a regressor.",
            ) from exc
        se_names = reg_names + arma_names + ["d", "sigma2"]
    all_names = reg_names + arma_names + ["d", "sigma2"]
    params = pd.Series(theta_all, index=all_names, dtype=float)
    diag = np.diag(cov)
    if np.any(diag <= 0.0):
        warnings.warn(
            "sp.arfima: the information matrix is not positive definite at "
            "the estimates; some standard errors are not available.",
            ConvergenceWarning,
            stacklevel=2,
        )
    se = pd.Series(np.sqrt(np.where(diag > 0.0, diag, np.nan)), index=se_names)
    u_res = x - (X @ beta if X is not None else 0.0)
    E, _ = _dl_errors(gamma, u_res.reshape(-1, 1))
    resid = E[:, 0]
    return ARFIMAResult(
        params=params,
        se=se,
        vcov=pd.DataFrame(cov, index=se_names, columns=se_names),
        log_likelihood=float(ll),
        residuals=resid,
        fitted_values=x - resid,
        n=int(n),
        method=meth,
        order=(p, q),
        exog_names=tuple(names),
        model_info={"converged": bool(getattr(best, "success", True))},
        _y=x,
        _X=X,
    )
