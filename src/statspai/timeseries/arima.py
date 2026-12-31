"""ARIMA(p,d,q) / SARIMAX wrapper with automatic order selection.

Wraps ``statsmodels.tsa.statespace.SARIMAX`` to provide a StatsPAI-style
interface: formula-like specification, ``.summary()``, ``.forecast()``,
``.plot()``, and automatic (p,d,q) selection via AICc grid search.

Examples
--------
>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(0)
>>> e = rng.normal(size=150)
>>> dy = np.zeros(150)
>>> for t in range(1, 150):
...     dy[t] = 0.3 + 0.5 * dy[t - 1] + e[t] + 0.3 * e[t - 1]
>>> df = pd.DataFrame({"gdp": 100 + np.cumsum(dy)})
>>> result = sp.arima(df["gdp"], order=(1, 1, 1))
>>> fc = result.forecast(horizon=12)
>>> fc.shape, list(fc.columns)
((12, 3), ['forecast', 'lower', 'upper'])
>>> ax = result.plot()
"""

from __future__ import annotations

import warnings as _warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, missing_named_columns
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._collinear import drop_collinear
from ..core._label_guard import refuses_label_columns
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from . import _arima_helpers as _lags
from ._arima_starts import RIDGE_INTERIOR, newton_polish, observed_covariance
from .ts_tools import _kpss_level as _kpss_stat  # noqa: F401  (re-exported)
from .ts_tools import _ndiffs as _kpss_ndiffs
from .ts_tools import _nsdiffs

_VCE_LABELS = {
    "opg": "OPG (outer product of the scores)",
    "oim": "OIM (observed information)",
    "robust": "robust (sandwich)",
}


@dataclass
class ARIMAResult(ResultProtocolMixin):
    """Fitted ARIMA(p,d,q) / SARIMAX model returned by :func:`statspai.arima`.

    Carries the estimated ``params`` / ``se`` (indexed by parameter name),
    information criteria (``aic`` / ``bic`` / ``aicc``), the log-likelihood,
    residuals and fitted values, plus inference accessors
    (:attr:`tvalues`, :attr:`pvalues`, :meth:`conf_int`) and a
    ``.summary()`` / ``.forecast()`` interface.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 120
    >>> y = np.zeros(n)
    >>> for t in range(1, n):
    ...     y[t] = 0.6 * y[t - 1] + rng.normal(0, 1)
    >>> res = sp.arima(y, order=(1, 0, 0))
    >>> type(res).__name__
    'ARIMAResult'
    >>> bool(np.isfinite(res.aic))
    True
    >>> list(res.params.index)
    ['const', 'ar.L1', 'sigma2']
    """

    order: Tuple[int, int, int]
    seasonal_order: Optional[Tuple[int, int, int, int]]
    params: pd.Series
    se: pd.Series  # asymptotic standard errors (param index)
    aic: float
    bic: float
    aicc: float
    log_likelihood: float
    residuals: np.ndarray
    fitted_values: np.ndarray
    #: length of the series as given (before differencing); forecasts are
    #: indexed from it. The estimation sample is ``n_used``.
    n: int
    _model: Any  # statsmodels result (opaque)
    exog_names: Tuple[str, ...] = ()
    candidates: Optional[pd.DataFrame] = None
    _index: Optional[pd.Index] = None
    #: deterministic regressor the fit carries in the level equation:
    #: ``"const"`` (a column of ones), ``"drift"`` (the time index) or None
    _det: Optional[str] = None
    #: Box-Cox parameter the series was modelled under, and whether point
    #: forecasts are bias-adjusted on the way back
    boxcox: Optional[float] = None
    biasadj: bool = False
    #: ``'omitted'``: the regressors left out of the fit as collinear
    #: (``[{variable, reason}, ...]``, empty when none was);
    #: ``'root_moduli'``: smallest root modulus per lag polynomial;
    #: ``'near_unit_root'`` (fixed orders): whether one is below 1.05
    model_info: Dict[str, Any] = field(default_factory=dict)
    #: covariance matrix of ``params`` (labelled by parameter name), of the
    #: kind ``vce`` names; its diagonal is ``se ** 2``. Read by
    #: ``sp.lincom`` / ``sp.nlcom`` / ``sp.test``.
    vcov: Optional[pd.DataFrame] = None
    #: observations in the likelihood: ``n - d - D s``, the series after
    #: differencing (Stata's ``e(N)``, R's ``nobs()``). BIC and AICc use
    #: this number.
    n_used: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe dict of the public fields.

        The private ones (the fitted backend object, the index of the
        series) are left out: the backend object would serialise as a
        string with a memory address.
        """
        from .._result_serialize import result_to_dict

        return {k: v for k, v in result_to_dict(self).items() if not k.startswith("_")}

    @property
    def period(self) -> int:
        """Seasonal period (1 for a non-seasonal model)."""
        return int(self.seasonal_order[3]) if self.seasonal_order else 1

    @property
    def n_arma_params(self) -> int:
        """Number of estimated ARMA coefficients, ``p + q + P + Q``: the
        degrees of freedom a portmanteau test of the residuals gives up."""
        k = _lags.n_lags(self.order[0]) + _lags.n_lags(self.order[2])
        if self.seasonal_order:
            k += int(self.seasonal_order[0]) + int(self.seasonal_order[2])
        return k

    @property
    def sigma2(self) -> float:
        """Maximum likelihood estimate of the innovation variance."""
        return float(self.params["sigma2"])

    # --- inference accessors -------------------------------------------------
    @property
    def std_errors(self) -> pd.Series:
        """Alias for :attr:`se` (regression-style naming)."""
        return self.se

    @property
    def tvalues(self) -> pd.Series:
        """z-statistics ``params / se`` (SARIMAX uses a normal reference)."""
        return self.params / self.se

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-values from the normal reference distribution."""
        from .._deferred import stats

        z = (self.params / self.se).to_numpy()
        return pd.Series(
            2.0 * stats.norm.sf(np.abs(z)),
            index=self.params.index,
        )

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """Confidence intervals for each parameter.

        Parameters
        ----------
        alpha : float, default 0.05
            ``1 - alpha`` is the coverage (0.05 → 95% CI).

        Returns
        -------
        pd.DataFrame
            Indexed by parameter name with ``lower`` / ``upper`` columns.
        """
        from .._deferred import stats

        z = stats.norm.ppf(1.0 - alpha / 2.0)
        lower = self.params - z * self.se
        upper = self.params + z * self.se
        return pd.DataFrame(
            {"lower": lower, "upper": upper},
            index=self.params.index,
        )

    def forecast(
        self,
        horizon: int = 10,
        alpha: float = 0.05,
        *,
        level: Optional[Any] = None,
        exog: Optional[Any] = None,
        dof_adjust: bool = False,
    ) -> pd.DataFrame:
        """Forecasts with prediction intervals.

        Parameters
        ----------
        horizon : int, default 10
            Number of periods ahead.
        alpha : float, default 0.05
            One minus the coverage of the interval, used when ``level``
            is not given; the columns are then ``forecast``, ``lower``,
            ``upper``.
        level : float or sequence of float, optional
            Coverage in percent, e.g. ``(80, 95)``; the columns are then
            ``forecast``, ``lower_80``, ``upper_80``, ``lower_95``,
            ``upper_95``, the layout of :func:`statspai.ets`.
        exog : array-like or pd.DataFrame, optional
            Values of the regressors over the forecast periods, one row
            per period, columns in the order of the fit (a DataFrame is
            matched by column name). Required when the model has
            regressors: the forecast is conditional on them.
        dof_adjust : bool, default False
            Scale the innovation variance by ``n / (n - k)``, ``n`` the
            number of observations after differencing and ``k`` the
            number of estimated coefficients, as R's ``forecast::Arima``
            and ``fable::ARIMA`` do. The default uses the maximum
            likelihood variance, as ``stats::arima`` and Stata do.

        Returns
        -------
        pd.DataFrame
            Indexed by the forecast periods when the series had a date
            or period index.

        Notes
        -----
        The intervals treat the coefficients, and the future regressors,
        as known.

        The standard errors are the exact finite-sample mean squared
        errors of the Kalman filter given the observed series (R's
        ``predict.Arima`` reports the same numbers). The textbook formula
        ``sigma * sqrt(1 + psi_1^2 + ... + psi_{h-1}^2)``
        (:func:`statspai.arma_to_ma`) assumes an infinite past; with a
        moving-average root near the unit circle the filter has not
        settled at the end of a short series and the exact value is
        slightly larger (0.14% at ``h = 1`` for a seasonal MA of -0.9 on
        80 quarters).
        """
        h = int(horizon)
        if h < 1:
            raise MethodIncompatibility(
                f"forecast: horizon must be at least 1, got {horizon!r}.",
                recovery_hint="Pass a positive number of periods.",
            )
        if level is None and not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(
                f"forecast: alpha must lie strictly between 0 and 1, got "
                f"{alpha!r}.",
                recovery_hint="alpha=0.05 gives a 95% interval; coverage in "
                "percent goes in level=.",
            )
        x_future = None
        k_exog = len(self.exog_names)
        # Regressors omitted as collinear at the fit: new values may come
        # in the layout the fit was called with, and the kept columns are
        # read from it.
        layout = getattr(self, "_exog_layout", None)
        if layout is not None and exog is not None:
            given, kept_pos = layout
            if isinstance(exog, pd.DataFrame):
                if any(c not in exog.columns for c in self.exog_names) and exog.shape[
                    1
                ] == len(given):
                    exog = exog.iloc[:, kept_pos]
                    exog.columns = list(self.exog_names)
            else:
                arr = np.asarray(exog, dtype=float)
                if arr.ndim == 1 and arr.size == h * len(given):
                    arr = arr.reshape(h, len(given))
                if arr.ndim == 2 and arr.shape[1] == len(given):
                    arr = arr[:, kept_pos]
                exog = arr
            if not k_exog:
                exog = None  # every regressor was omitted
        if k_exog:
            if exog is None:
                raise MethodIncompatibility(
                    "forecast: the model has regressors "
                    f"({', '.join(self.exog_names)}); their values over the "
                    "forecast periods are needed.",
                    recovery_hint=(
                        "Pass exog= with one row per forecast period, e.g. a "
                        "scenario or the regressors' own forecasts."
                    ),
                    diagnostics={"exog_names": list(self.exog_names)},
                )
            if isinstance(exog, pd.DataFrame):
                missing = [c for c in self.exog_names if c not in exog.columns]
                if missing and exog.shape[1] != k_exog:
                    raise MethodIncompatibility(
                        f"forecast: exog lacks the regressors {missing}.",
                        recovery_hint="Give the columns the fit used.",
                    )
                x_future = (
                    exog.to_numpy(dtype=float)
                    if missing
                    else exog[list(self.exog_names)].to_numpy(dtype=float)
                )
            else:
                x_future = np.asarray(exog, dtype=float)
                if x_future.ndim == 1:
                    x_future = x_future.reshape(-1, k_exog)
            if x_future.shape != (h, k_exog):
                raise MethodIncompatibility(
                    f"forecast: exog has shape {x_future.shape}; "
                    f"({h}, {k_exog}) is needed.",
                    recovery_hint="One row per forecast period, one column per "
                    "regressor.",
                )
            if not np.isfinite(x_future).all():
                raise MethodIncompatibility(
                    "forecast: exog has missing values.",
                    recovery_hint="Every future regressor value must be given.",
                )
        elif exog is not None:
            raise MethodIncompatibility(
                "forecast: exog was given but the model has no regressors.",
                recovery_hint="Drop exog=.",
            )
        if self._det is not None:
            det = (
                np.ones(h)
                if self._det == "const"
                else np.arange(self.n + 1, self.n + h + 1, dtype=float)
            )
            x_future = (
                det.reshape(-1, 1)
                if x_future is None
                else np.column_stack([det, x_future])
            )
        fc = self._model.get_forecast(steps=h, exog=x_future)
        pred = np.asarray(fc.predicted_mean, dtype=float).ravel()
        sd = np.asarray(fc.se_mean, dtype=float).ravel()
        if dof_adjust:
            n_star = self.n - int(self.order[1])
            if self.seasonal_order:
                n_star -= int(self.seasonal_order[1]) * int(self.seasonal_order[3])
            k = len(self.params) - 1
            if n_star - k > 0:
                sd = sd * np.sqrt(n_star / (n_star - k))
        from ._forecast_common import (
            back_transform_frame,
            forecast_frame,
            future_index,
            normalise_levels,
        )

        idx = future_index(self._index, self.n, h)
        if level is not None:
            out = forecast_frame(pred, normalise_levels(level), sd=sd, index=idx)
            if self.boxcox is not None:
                out = back_transform_frame(out, self.boxcox, self.biasadj)
            return out
        from .._deferred import stats

        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        out = pd.DataFrame(
            {"forecast": pred, "lower": pred - z * sd, "upper": pred + z * sd}
        )
        # the coverage the unlabelled ``lower`` / ``upper`` columns have,
        # for functions that read the table (sp.forecast_accuracy)
        out.attrs["level"] = 100.0 * (1.0 - alpha)
        if self.boxcox is not None:
            out = back_transform_frame(out, self.boxcox, self.biasadj)
            out.attrs["level"] = 100.0 * (1.0 - alpha)
        if not isinstance(idx, pd.RangeIndex):
            out.index = idx
        return out

    def predict(
        self,
        dynamic: Optional[Any] = None,
        t0: Optional[Any] = None,
        structural: bool = False,
    ) -> pd.DataFrame:
        """In-sample predictions, Stata's ``predict`` after ``arima``.

        Parameters
        ----------
        dynamic : label or int, optional
            First period of dynamic predictions (Stata ``predict,
            dynamic(t0)``): from there on the predictions use the data
            before that period only, earlier predicted values standing in
            for later observations. Before it they are one step ahead. A
            label of the series' index, or else a 0-based position.
        t0 : label or int, optional
            Restart the recursions at this period (Stata ``predict,
            t0()``): the filter of the differenced model starts there from
            its stationary distribution, as if the series began there.
            Earlier periods have no prediction (missing, as in Stata).
            Not available after ``method='css'`` / ``'condition'``.
        structural : bool, default False
            The regression part alone, mean or drift and regressors times
            their coefficients, without the ARMA terms (Stata ``predict,
            structural``); models without differencing.

        Returns
        -------
        pandas.DataFrame
            ``prediction`` (of the series in levels, Stata's ``y``; equal
            to its ``xb`` without differencing) and ``mse``, its mean
            squared error (Stata's ``mse``; none for ``structural``),
            indexed like the series. Without options the predictions are
            the one-step ``fitted_values``. With a Box-Cox transform the
            prediction is back-transformed and the column
            ``mse_transformed`` is on the transformed scale. For a
            differenced model ``mse`` is that of the level prediction;
            Stata's ``mse`` is that of the differenced series.

        Examples
        --------
        >>> import numpy as np
        >>> import statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> y = np.zeros(120)
        >>> for t in range(1, 120):
        ...     y[t] = 0.6 * y[t - 1] + rng.normal()
        >>> res = sp.arima(y, order=(1, 0, 0))
        >>> p = res.predict(dynamic=100)
        >>> bool(np.isclose(p["prediction"].iloc[99], res.fitted_values[99]))
        True
        >>> bool(p["mse"].iloc[101] > p["mse"].iloc[100])
        True
        """
        from ._arima_predict import predict_frame

        return predict_frame(self, dynamic=dynamic, t0=t0, structural=structural)

    def plot(
        self,
        horizon: int = 20,
        alpha: float = 0.05,
        ax: Optional[Any] = None,
    ) -> Any:
        """Observed series, fitted values and forecasts with an interval.

        The horizontal axis is the series' own time index: its dates (a
        period index at the start of each period) labelled with the
        frequency, e.g. ``date (monthly)``, or its integer values. A
        series given without an index is plotted against positions
        ``0 .. n-1`` (axis ``t``).
        """
        import matplotlib.pyplot as plt

        from ._forecast_common import future_index, time_axis

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 4))
        fc = None
        if not self.exog_names:
            fc = self.forecast(horizon, alpha)
        future = None if fc is None else future_index(self._index, self.n, horizon)
        x, x_fc, xlabel = time_axis(self._index, self.n, future)
        ax.plot(
            x,
            self.fitted_values,
            color="C0",
            linewidth=0.8,
            label="fitted",
        )
        # the data, back on the original scale under a Box-Cox transform
        # (taken from the model, not as fitted + residual: the first
        # d + s D of those are missing)
        observed = np.asarray(self._model.model.endog, dtype=float).ravel()
        if self.boxcox is not None:
            from ._forecast_common import boxcox_inverse

            observed = boxcox_inverse(observed, self.boxcox)
        ax.plot(
            x,
            observed,
            ".",
            color="grey",
            markersize=2,
            alpha=0.5,
            label="observed",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("y")
        if fc is None:
            ax.legend()
            return ax
        lo = fc["lower"].to_numpy(dtype=float)
        hi = fc["upper"].to_numpy(dtype=float)
        ax.plot(
            x_fc,
            fc["forecast"].to_numpy(dtype=float),
            "-",
            color="C3",
            label="forecast",
        )
        ax.fill_between(x_fc, lo, hi, color="C3", alpha=0.2)
        ax.legend()
        return ax

    def summary(self) -> str:
        lines = [
            f"ARIMA{self.order}"
            + (f" x {self.seasonal_order}" if self.seasonal_order else "")
            + (" with regressors" if self.exog_names else ""),
            "-" * 40,
            f"n          : {self.n}"
            + (
                f" ({self.n_used} after differencing)"
                if self.n_used is not None and self.n_used != self.n
                else ""
            ),
            f"AIC        : {self.aic:.2f}",
            f"BIC        : {self.bic:.2f}",
            f"AICc       : {self.aicc:.2f}",
            f"Log-Lik    : {self.log_likelihood:.2f}",
            f"Std. errors: {_VCE_LABELS[str(self.model_info.get('vce', 'opg'))]}",
            "",
            (
                f"  {'':<15s}  {'coef':>10s}  {'std err':>10s}"
                f"  {'z':>8s}  {'P>|z|':>8s}"
            ),
        ]
        pvals = self.pvalues
        for nm, val in self.params.items():
            s = float(self.se.get(nm, np.nan))
            z = val / s if s and np.isfinite(s) else np.nan
            p = float(pvals.get(nm, np.nan))
            lines.append(
                f"  {nm:<15s}  {val:>10.4f}  {s:>10.4f}" f"  {z:>8.3f}  {p:>8.3f}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _invert_ma(theta: np.ndarray) -> np.ndarray:
    """Coefficients of the invertible moving-average polynomial with the
    same autocovariances: roots inside the unit circle are reflected."""
    q = theta.shape[0]
    if q == 0:
        return theta
    roots = np.roots(np.r_[theta[::-1], 1.0])
    if not roots.size or np.all(np.abs(roots) > 1.0):
        return theta
    inside = np.abs(roots) < 1.0
    roots = np.where(inside, 1.0 / np.conj(roots), roots)
    poly = np.array([1.0 + 0.0j])
    for r in roots:
        poly = np.convolve(poly, np.array([1.0, -1.0 / r]))
    return np.real(poly[1:])


def _css_start(
    w: np.ndarray,
    Xd: Optional[np.ndarray],
    p: int,
    q: int,
    P: int,
    Q: int,
    s: int,
    free: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Conditional-sum-of-squares estimates of a (seasonal) ARMA model
    with regressors for the differenced series ``w``: a second starting
    point for the likelihood search, as in R's ``arima(method="CSS-ML")``.

    ``p`` and ``q`` are the degrees of the lag polynomials; for a subset
    model ``free`` holds the positions of the estimated coefficients in
    ``[ar 1..p, ma 1..q]`` (the others are zero).

    Returns the vector ``[beta, ar, ma, seasonal ar, seasonal ma]`` (only
    the free AR / MA coefficients for a subset model), or ``None`` when
    the estimates are not a stationary model.
    """
    from scipy import optimize
    from scipy.signal import lfilter, lfiltic

    n = w.shape[0]
    k_x = 0 if Xd is None else Xd.shape[1]
    n_cond = p + P * s
    k_ns = p + q if free is None else int(free.shape[0])
    if k_ns + P + Q == 0 or n - n_cond < k_ns + P + Q + k_x + 2:
        return None
    beta0 = _lstsq(Xd, w, rcond=None)[0] if Xd is not None else np.empty(0)

    def full(v: np.ndarray) -> np.ndarray:
        if free is None:
            return v
        out = np.zeros(p + q + P + Q)
        out[free] = v[:k_ns]
        out[p + q :] = v[k_ns:]
        return out

    def polys(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v = full(v)
        ar = np.r_[1.0, -v[:p]]
        ma = np.r_[1.0, v[p : p + q]]
        if P:
            sar = np.zeros(P * s + 1)
            sar[0] = 1.0
            sar[s::s] = -v[p + q : p + q + P]
            ar = np.convolve(ar, sar)
        if Q:
            sma = np.zeros(Q * s + 1)
            sma[0] = 1.0
            sma[s::s] = v[p + q + P :]
            ma = np.convolve(ma, sma)
        return ar, ma

    def objective(z: np.ndarray) -> float:
        u = w - Xd @ z[:k_x] if Xd is not None else w
        ar, ma = polys(z[k_x:])
        with np.errstate(all="ignore"):
            if n_cond:
                zi = lfiltic(ar, ma, y=np.zeros(len(ma) - 1), x=u[n_cond - 1 :: -1])
                e = lfilter(ar, ma, u[n_cond:], zi=zi)[0]
            else:
                e = lfilter(ar, ma, u)
            sse = float(e @ e)
        if not np.isfinite(sse) or sse <= 0.0:
            return 1.0e10
        return 0.5 * float(np.log(sse / (n - n_cond)))

    z0 = np.r_[beta0, np.zeros(k_ns + P + Q)]
    try:
        res = optimize.minimize(objective, z0, method="BFGS", options={"maxiter": 300})
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    z = np.asarray(res.x, dtype=float)
    if not np.isfinite(z).all() or objective(z) >= 1.0e10:
        return None
    v = full(z[k_x:])
    phi, theta = v[:p], v[p : p + q]
    Phi, Theta = v[p + q : p + q + P], v[p + q + P :]
    for coefs in (phi, Phi):
        if coefs.size:
            roots = np.roots(np.r_[-coefs[::-1], 1.0])
            if roots.size and np.min(np.abs(roots)) <= 1.0 + 1e-6:
                return None
    if free is not None:
        # reflecting the roots of a subset polynomial fills in the other
        # lags; a non-invertible subset estimate is not a starting point
        for coefs in (theta, Theta):
            if coefs.size and np.any(coefs != 0.0):
                roots = np.roots(np.r_[coefs[::-1], 1.0])
                if roots.size and np.min(np.abs(roots)) <= 1.0 + 1e-6:
                    return None
        return np.asarray(np.r_[z[:k_x], z[k_x:]], dtype=float)
    theta, Theta = _invert_ma(theta), _invert_ma(Theta)
    for coefs in (theta, Theta):
        if coefs.size:
            roots = np.roots(np.r_[coefs[::-1], 1.0])
            if roots.size and np.min(np.abs(roots)) <= 1.0 + 1e-6:
                return None
    return np.asarray(np.r_[z[:k_x], phi, theta, Phi, Theta], dtype=float)


def _exact_diffuse(model: Any) -> int:
    """Start the integration states from an exact diffuse prior.

    statsmodels starts them from a normal prior of variance 1e6, the
    "approximate diffuse" initialisation. That prior is diffuse only
    against an innovation variance far below 1e6: on a series measured
    in the thousands it is informative, and the filtered states, the
    fitted values and the forecasts then depend on the unit of
    measurement. The exact initialisation of Durbin and Koopman has no
    such constant. The ``d + s D`` observations that identify the
    integration states are left out of the likelihood, which is then the
    likelihood of the differenced series (R ``stats::arima``, Stata
    ``arima``).
    """
    k_diff = int(model._k_states_diff)
    if k_diff > 0:
        from statsmodels.tsa.statespace.initialization import Initialization

        init = Initialization(model.k_states)
        init.set((0, k_diff), "diffuse")
        if model.k_states > k_diff:
            init.set((k_diff, model.k_states), "stationary")
        model.ssm.initialize(init)
        model._manual_initialization = True
        model.ssm.loglikelihood_burn = k_diff
    return k_diff


def _near_unit_root(res: Any, tol: float = 1.01) -> bool:
    """Whether a fitted model has an autoregressive or moving-average root
    of modulus below ``tol``: nearly non-stationary or nearly
    non-invertible, which the automatic search does not return.

    Hyndman and Khandakar (2008) state the bound as 1.001; R's
    ``auto.arima`` (forecast 9.0.2) rejects a model whose smallest root has
    modulus 1.0058, consistent with a bound of 1.01, which is used here."""
    for attr in ("arroots", "maroots"):
        roots = getattr(res, attr, None)
        if roots is None:
            continue
        roots = np.asarray(roots)
        if roots.size and float(np.min(np.abs(roots))) < tol:
            return True
    return False


#: Root modulus below which a fixed-order fit is flagged as near a unit
#: root (an AR polynomial) or as nearly non-invertible (an MA one). The
#: same bound decides above when a fit is searched again from other
#: starting values; for an AR(1) it is a coefficient of 0.952.
_NEAR_UNIT_ROOT_WARN = 1.05


def _information_cov(
    loglik: Callable[[np.ndarray], float], model: Any, theta: np.ndarray, vce: str
) -> Optional[np.ndarray]:
    """Covariance of the estimates ``theta`` from the observed information of
    ``loglik`` (``'oim'``), or the sandwich around the outer product of the
    scores of ``model`` (``'robust'``); see :func:`observed_covariance`.

    ``None``: keep statsmodels' complex-step Hessian (a likelihood without an
    interior maximum, or an autoregressive root too close to the unit circle
    for a difference step).
    """
    cov = observed_covariance(loglik, theta)
    if cov is None or vce == "oim":
        return cov
    meat = np.asarray(
        model.opg_information_matrix(theta, transformed=True, includes_fixed=True),
        dtype=float,
    ) * float(model.nobs - model.ssm.loglikelihood_burn)
    return np.asarray(cov @ meat @ cov)


def _stationary_loglik(model: Any) -> Callable[[np.ndarray], float]:
    """Log-likelihood of a statsmodels ARMA model, NaN outside the stationary
    region (where the filter would return a number that means nothing)."""
    lags = []
    for stem in ("ar.L", "ar.S.L"):
        where = [i for i, nm in enumerate(model.param_names) if nm.startswith(stem)]
        lags.append((where, [int(model.param_names[i][len(stem) :]) for i in where]))

    def loglik(v: np.ndarray) -> float:
        for where, at in lags:
            if where:
                poly = np.zeros(max(at) + 1)
                poly[0], poly[at] = 1.0, -v[where]
                if np.any(np.abs(np.roots(poly)) >= 1.0):  # inverse roots
                    return float("nan")
        return float(model.loglike(v))

    return loglik


def _lag_root_moduli(params: pd.Series, period: int) -> Dict[str, float]:
    """Smallest root modulus of each estimated lag polynomial.

    Each polynomial is taken in its own lag unit: the seasonal ones in
    ``B^s``, so a seasonal AR coefficient of 0.6 has a root of modulus
    1.67 and not the ``0.6^(-1/s)`` of the product polynomial that
    ``_near_unit_root`` measures (1.04 for monthly data), and a subset
    model with lag 12 alone in ``B^12`` for the same reason. Keys are
    ``'ar'``, ``'ma'``, ``'seasonal_ar'`` and ``'seasonal_ma'``, for the
    polynomials the model has.
    """
    out: Dict[str, float] = {}
    for kind, sign in (("ar", -1.0), ("ma", 1.0)):
        for seasonal in (False, True):
            prefix = f"{kind}.S.L" if seasonal else f"{kind}.L"
            step = max(int(period), 1) if seasonal else 1
            coefs: Dict[int, float] = {}
            for name, value in params.items():
                tail = str(name)[len(prefix) :]
                if str(name).startswith(prefix) and tail.isdigit():
                    coefs[int(tail) // step] = float(value)
            if not coefs:
                continue
            unit = int(np.gcd.reduce(list(coefs)))
            poly = np.zeros(max(coefs) // unit + 1)
            poly[0] = 1.0
            for lag, c in coefs.items():
                poly[lag // unit] += sign * c
            roots = np.roots(poly[::-1])  # highest power first
            key = f"seasonal_{kind}" if seasonal else kind
            out[key] = float(np.min(np.abs(roots))) if roots.size else np.inf
    return out


def _unit_root_violation(
    moduli: Dict[str, float], order: Tuple[int, int, int], vce: str = "opg"
) -> Optional[Dict[str, Any]]:
    """The violation record (and warning text) for a fixed-order fit with
    a lag polynomial root inside ``_NEAR_UNIT_ROOT_WARN``, or None.

    A moving-average root on the unit circle also makes the model nearly
    unidentified: the information matrix is close to singular and the
    standard errors are not a guide. The outer-product estimate (``vce``
    ``'opg'``, the default) suffers most: an ARMA(3,3) fitted to white
    noise has OPG standard errors 25 times the observed-information ones,
    the innovation variance included."""
    close = {k: v for k, v in moduli.items() if v < _NEAR_UNIT_ROOT_WARN}
    if not close:
        return None
    worst = min(close, key=lambda k: close[k])
    words = {
        "ar": "autoregressive",
        "ma": "moving-average",
        "seasonal_ar": "seasonal autoregressive",
        "seasonal_ma": "seasonal moving-average",
    }
    parts = ", ".join(f"{words[k]} {v:.4f}" for k, v in close.items())
    if worst.endswith("ar"):
        meaning = (
            "The series may need another difference: near a unit root the "
            "coefficient and its standard error do not have their usual "
            "normal distribution, and forecast intervals are too narrow if "
            "the root is in fact one."
        )
    else:
        meaning = (
            "A moving-average root on the unit circle is the mark of a "
            "series differenced once too often, or of more AR and MA terms "
            "than the data identify. The information matrix is then nearly "
            "singular and the standard errors are not a guide"
            + (
                "; the outer-product (OPG) ones, the default, can be "
                "inflated many times over, the innovation variance's "
                "included (compare vce='oim')."
                if vce == "opg"
                else "."
            )
        )
    return {
        "kind": "assumption",
        "severity": "warning",
        "test": "near_unit_root",
        "value": round(float(close[worst]), 6),
        "threshold": _NEAR_UNIT_ROOT_WARN,
        "message": (
            f"ARIMA{_lags.order_label(order)}: the smallest root modulus "
            f"of the lag polynomial(s) is close to 1 ({parts}; bound "
            f"{_NEAR_UNIT_ROOT_WARN}). {meaning}"
        ),
        "recovery_hint": (
            "sp.ndiffs(y) (and sp.nsdiffs(y, period) for a seasonal series) "
            "tests how many differences the series needs; sp.unitroot(y) "
            "gives the ADF / KPSS tests; sp.arima(y, auto=True) chooses the "
            "order and leaves out near-unit-root models."
        ),
        "alternatives": ["sp.ndiffs", "sp.nsdiffs", "sp.unitroot"],
    }


@records_call("arima")
@refuses_label_columns("exog")
def arima(
    y: Any,
    order: Tuple[int, int, int] = (1, 0, 0),
    seasonal_order: Optional[Tuple[int, int, int, int]] = None,
    exog: Optional[Any] = None,
    auto: bool = False,
    max_p: int = 5,
    max_q: int = 5,
    max_d: int = 2,
    method: str = "statespace",
    trend: Optional[str] = None,
    *,
    period: Optional[int] = None,
    stepwise: bool = True,
    max_P: int = 2,
    max_Q: int = 2,
    max_D: int = 1,
    boxcox: Any = None,
    biasadj: bool = False,
    data: Optional[pd.DataFrame] = None,
    vce: str = "opg",
    ic: str = "aicc",
    n_starts: int = 0,
    boundary: str = "interior",
) -> ARIMAResult:
    """Fit ARIMA(p,d,q) or SARIMAX.

    Parameters
    ----------
    y : array-like, pd.Series or str
        The series; a column name when ``data`` is given.
    order : (p, d, q)
        ``p`` and ``q`` are the AR and MA orders, or lists of lags for a
        subset model: ``order=([1, 3], 0, [1, 3, 9])`` is Stata's
        ``arima y, ar(1 3) ma(1 3 9)``, the coefficients of the lags left
        out fixed at zero. A list holding every lag up to its maximum is
        the full model. Subset models need ``method='statespace'`` and a
        fixed order (not ``auto=True``).
    seasonal_order : (P, D, Q, s), optional
    exog : array-like, pd.DataFrame or list of str, optional
        Regressors: the model is a regression with ARIMA errors
        (dynamic regression). Column names when ``data`` is given.
        Forecasting then needs their future values,
        ``result.forecast(h, exog=...)``. A regressor that is a linear
        combination of the others and of the constant (or drift) is
        omitted with a note and listed in ``result.model_info['omitted']``;
        ``forecast`` still accepts ``exog`` in the layout given here.
    data : pandas.DataFrame, optional
        Frame holding ``y`` (and ``exog``), in time order. Rows before the
        first and after the last non-missing ``y`` are dropped, so a
        differenced column can be passed as it is.
    auto : bool, default False
        If True, select the model and ignore ``order``, by the algorithm
        of Hyndman and Khandakar (2008):

        1. With ``period=``, the number of seasonal differences ``D``
           (at most ``max_D``) is one when the strength of seasonality
           of an STL decomposition exceeds 0.64
           (:func:`statspai.nsdiffs`).
        2. ``d`` is the number of differences after which a KPSS test no
           longer rejects level stationarity at 5%, at most ``max_d``
           (:func:`statspai.ndiffs`), applied to the seasonally
           differenced series.
        3. ``(p, q)``, with ``period=`` also ``(P, Q)``, and whether to
           include a constant (a mean when ``d + D = 0``, a drift when
           ``d + D = 1``) minimise the information criterion ``ic``
           (AICc by default).

        With regressors, the differencing rules are applied to the
        residuals of the regression of ``y`` on them.
    period : int, optional
        Seasonal period for ``auto=True`` (4 quarterly, 12 monthly): the
        seasonal orders are then chosen too. Not needed when
        ``seasonal_order`` is given, which keeps the seasonal part fixed
        and searches ``(p, q)`` only.
    stepwise : bool, default True
        Search the neighbours of the best model so far, starting from
        four standard models, until none is better. ``False`` fits every
        model with ``p + q + P + Q <= 5``: slower, and not trapped by
        the path of the stepwise search.
    max_p, max_q, max_d, max_P, max_Q, max_D : int
        Bounds of the search.
    boxcox : float or "auto", optional
        Model a Box-Cox transform of the series (0 is the logarithm;
        ``"auto"`` uses :func:`statspai.boxcox_lambda`). Coefficients,
        residuals and the likelihood are on the transformed scale;
        ``fitted_values`` and forecasts are back-transformed.
    biasadj : bool, default False
        The back-transformed point forecast is the median of the forecast
        distribution; ``True`` returns its mean instead.
    method : {'statespace', 'css_ml', 'innovations_mle', 'css', 'condition'}
        Default ``'statespace'``. ``'css'`` and ``'condition'`` estimate
        by conditional sum of squares instead of exact likelihood (fixed
        orders only; seasonal terms, subset lags and regressors are
        allowed). ``'css'`` is R's
        ``arima(method="CSS")``: the first ``p + P s`` observations of the
        differenced series are conditioned on, ``sigma2`` is the residual
        sum of squares over the remaining ones and the log-likelihood is
        R's; with ``vce='oim'`` the standard errors are R's ``var.coef``.
        Their residuals are missing (R reports 0). ``'condition'``
        (alias ``'conditional'``) is Stata's ``arima, condition``: the
        presample disturbances and innovations are zero, every
        observation has a residual, ``sigma2`` is the mean squared
        residual; ``vce`` as in Stata. Forecasts of both continue the
        conditional recursion (the one-step standard error is
        ``sqrt(sigma2)``), as R and Stata do.

        How the exact Gaussian likelihood is maximised by the other
        methods. Both conventions
        maximise the same likelihood, of every observation, with the ARMA
        part started from its stationary distribution; they agree with
        Stata's ``arima``, R's ``stats::arima(method="ML")`` and
        statsmodels' ``ARIMA`` up to optimiser tolerance. ``'statespace'``
        runs a quasi-Newton search on the Kalman-filter likelihood and
        handles seasonal terms and regressors. ``'innovations_mle'``
        (alias ``'css_ml'``) uses the innovations algorithm, which is
        tighter for pure ARMA models and is what the cross-language parity
        rows run.

        Releases through 1.38.0 started ``'statespace'`` from a diffuse prior
        and left the first ``max(p, q + 1)`` observations out of the
        likelihood. The estimates were not the exact MLE, and ``auto=True``
        compared models scored on different numbers of observations.

        With differencing, the likelihood is that of the differenced
        series: the ``d + s D`` observations that pin down the integration
        states are left out, and those states start from an exact diffuse
        prior when the fitted values and forecasts are computed. Releases
        through 1.38.0 used statsmodels' default, a normal prior of
        variance 1e6. On a series whose innovation variance is not far
        below 1e6 that prior is informative: the estimates of a
        differenced model with AR or MA terms changed with the unit of
        measurement, and the reported log-likelihood was too low. ``AIC``,
        ``BIC`` and ``AICc`` count the estimated parameters only and use
        the number of observations after differencing, as R and Stata do.

    vce : {'opg', 'oim', 'robust'}, default 'opg'
        Covariance of the estimates. ``'opg'``: outer product of the
        scores, the default of Stata's ``arima``. ``'oim'``: inverse of
        the observed information (the numerical Hessian of the
        log-likelihood, with difference steps of a hundredth of a standard
        error since 1.64.0), what R's ``stats::arima`` /
        ``forecast::Arima`` report and Stata's ``arima, vce(oim)``.
        ``'robust'``: the sandwich of the two times ``N / (N - 1)``, ``N``
        the observations after differencing (Stata's ``vce(robust)``; the
        factor was missing through 1.61.0). The two estimates of the
        information agree in large samples under a correct model; in a
        short series they can differ by a third (a moving-average
        coefficient near the invertibility boundary is the usual case),
        so name the one you report. ``result.model_info['vce']`` records
        the choice.
    ic : {'aicc', 'aic', 'bic'}, default 'aicc'
        Information criterion that ``auto=True`` minimises, as the ``ic``
        argument of R's ``forecast::auto.arima``: the stepwise moves, the
        refit of the leading candidates and the ``candidates`` table (a
        column named after it) all use it. Only meaningful with
        ``auto=True``; another value with a fixed order is refused.
    n_starts : int, default 0
        Extra random starting values for the ARMA coefficients of a fixed
        order (``method='statespace'``, full lag lists). Each draws the
        partial autocorrelations of every lag polynomial uniformly on
        (-0.97, 0.97), so the start is stationary and invertible, and is
        searched to the end like the common-factor starts (see Notes): a
        higher maximum is adopted when its moving-average roots stay off
        the unit circle, and recorded in
        ``model_info['boundary_maximum']`` when they do not. The draws are
        fixed (seed 0), so the result is reproducible. ``0``, the default,
        runs the deterministic starts only. Worth a try when the
        likelihood has several maxima (short series, mixed models with
        near-cancelling roots); ``model_info['multistart']`` reports how
        many starts ran and whether one of them gave the answer. Stata's
        ``arima`` has no such search: the answer there depends on
        ``from()``.
    boundary : {'interior', 'adopt'}, default 'interior'
        What to do when the likelihood of a mixed model is higher at a point
        with a moving-average root on the unit circle than at the best
        invertible maximum (see Notes). ``'interior'`` returns the invertible
        maximum, as R's ``arima(method="ML")`` does, and records the other.
        ``'adopt'`` returns the boundary maximum, where Stata's ``arima``
        sometimes stops, and records the invertible one in
        ``model_info['interior_maximum']``. Fixed orders with both AR and MA
        terms, full lag lists and ``method='statespace'`` only.
    trend : {None, 'c', 'n'}, optional
        Deterministic term. ``'c'`` estimates a constant: the mean of the
        series when it is not differenced (``const``), the mean of the
        differenced series -- a drift in the level -- when ``d + D = 1``
        (``drift``). ``'n'`` estimates neither. The default follows R's
        ``stats::arima`` and statsmodels' ``ARIMA``: a constant without
        differencing, none with it; with ``auto=True`` the default lets
        AICc decide. Stata's ``arima`` always includes the constant; pass
        ``trend='c'`` to reproduce it on a differenced series. A constant
        with ``d + D > 1`` is a polynomial trend and is refused.

    Returns
    -------
    ARIMAResult
        Exposes ``params`` and the matching standard errors ``se`` (alias
        ``std_errors``; of the kind ``vce`` names), plus ``tvalues``, ``pvalues``, and
        ``conf_int(alpha)`` for inference, alongside ``aic`` / ``bic`` /
        ``aicc`` / ``log_likelihood`` and ``forecast`` / ``plot``.
        ``candidates`` lists the models an automatic search compared.
        ``model_info['root_moduli']`` holds the smallest root modulus of
        each lag polynomial (seasonal ones in units of the season).
        ``n`` is the length of the series as given and ``n_used`` the
        number of observations in the likelihood, ``n - d - D s`` (Stata's
        ``e(N)``, R's ``nobs()``); ``bic`` and ``aicc`` use ``n_used``.

    Notes
    -----
    A fixed order whose autoregressive or moving-average polynomial has
    a root of modulus below 1.05 (an AR(1) coefficient above 0.952)
    is fitted as asked, with an ``AssumptionWarning`` that points to
    ``sp.ndiffs``; ``model_info['near_unit_root']`` records the flag and
    ``result.violations()`` lists it. A random walk fitted as an AR(1)
    is the typical case: the coefficient comes out just below one and
    its standard error is not a guide to the distance from one.

    ``residuals`` and ``fitted_values`` are the one-step innovations and
    predictions. With differencing, the first ``d + s D`` observations
    have neither (they pin down the integration states and are not in
    the likelihood) and are reported as missing, as Stata's ``predict,
    resid`` does; ``model_info['n_diffuse']`` is their number. R fills
    them with the near-zero residuals of its approximate diffuse prior.
    Through 1.43.1 these entries held filter artefacts: a fitted value
    of zero and the level of the series as the residual.

    The series is read in row order. A date or period index out of
    order, with repeated dates, or skipping a period of a monthly,
    quarterly, annual or weekly series is refused (an implicit missing
    value would otherwise be fitted as if the dates were adjacent).

    ``aicc`` uses the number of observations left after differencing,
    ``n - d - D s``, as R's ``forecast::Arima`` does. Releases through
    1.38.0 subtracted ``d`` only, which made the AICc of a seasonally
    differenced model slightly too small.

    Estimates, likelihood and standard errors do not depend on the units
    of the series or of the regressors: a badly scaled series is searched
    on a standardised copy, and a regressor whose spread is far from one
    (a time trend running to the thousands) is standardised for the
    search, then mapped back. Releases through 1.47.0 rescaled the series
    only, and stopped short of the maximum on such a regressor (the
    trend coefficient in the third digit).

    The likelihood of a mixed model has several local maxima. A final
    fit starts from statsmodels' values, conditional least squares,
    zero ARMA coefficients and the estimates of the models with one AR
    term, one MA term, or one of each fewer. A fixed order
    with both AR and MA terms is also started on the ridge where the two
    polynomials nearly share a factor ``(1 - r B)``, for six values of
    ``r`` between -0.97 and 0.97: a higher maximum with a near-cancelling
    pair of roots often lies there, and the other starts miss it (weekly
    stock-index returns fitted as ARIMA(1,1,1): releases through 1.47.0
    stopped up to 0.9 log-likelihood points lower). With two or more AR
    and MA terms it is started, too, next to a shared pair of complex
    roots (five frequencies, from the ARMA(p-2, q-2) estimates) and from
    the maxima of ARMA(p-1, q) and ARMA(p, q-1): a cycle that nearly
    cancels gives the highest maximum of many such models, and releases
    through 1.63.0 missed it by up to 18 log-likelihood points. These fits
    take about three times as long as before. A maximum these
    starts reach with a moving-average root on the unit circle is not
    adopted: R's ``arima`` does not report one, and over-parameterised
    fits of ordinary series have one about a quarter of the time. It is
    recorded in ``model_info['boundary_maximum']`` (log-likelihood, root
    modulus, ARMA coefficients), with an ``AssumptionWarning`` when it is
    higher by more than 1.92 (a likelihood-ratio difference significant at
    5%); Stata's ``arima`` sometimes stops there, and ``boundary='adopt'``
    returns it. With ``'adopt'`` a model is not below the models it
    contains; the best invertible maximum can be, because the likelihood of
    the larger model may rise all the way to the unit circle. Where the best maximum
    puts a root on the unit circle, the root-modulus warning says so. The
    automatic search does not use these starts (it drops such models).

    The automatic search fits every candidate by exact maximum
    likelihood. R's ``auto.arima`` approximates the likelihood during
    the search on long or seasonal series unless called with
    ``approximation=FALSE``, and can therefore settle on another model
    there.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 120
    >>> e = rng.normal(size=n)
    >>> y = np.zeros(n)
    >>> for t in range(2, n):
    ...     y[t] = 0.5 * y[t - 1] - 0.2 * y[t - 2] + e[t]
    >>> gdp = pd.Series(y, name="gdp")
    >>> res = sp.arima(gdp, order=(2, 0, 0))
    >>> bool((res.se > 0).all())  # standard errors indexed by parameter name
    True
    >>> res.conf_int().shape  # 95% CIs: const, two AR terms, sigma2
    (4, 2)

    A regression with ARIMA errors, forecast under a scenario for the
    regressor:

    >>> x = rng.normal(size=n)
    >>> df = pd.DataFrame({"y": 1.0 + 0.8 * x + y, "x": x})
    >>> dyn = sp.arima("y", order=(2, 0, 0), exog=["x"], data=df)
    >>> "x" in dyn.params.index
    True
    >>> dyn.forecast(4, level=(80, 95), exog=np.zeros((4, 1))).shape
    (4, 5)

    References
    ----------
    hyndman2008automatic, hyndman2026fpppy
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA as SMARIMA
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError as e:
        raise ImportError(
            "statsmodels is required for arima(). "
            "Install with `pip install statsmodels`."
        ) from e

    index: Optional[pd.Index] = None
    exog_names: Tuple[str, ...] = ()
    if data is not None:
        if not isinstance(y, str):
            raise MethodIncompatibility(
                "arima: with data=, y must be the name of one of its columns.",
                recovery_hint="Check the column name.",
            )
        check_columns(
            data,
            {"y": y},
            message="arima: with data=, y must be the name of one of its columns.",
        )
        col = data[y].to_numpy(dtype=float)
        keep = np.flatnonzero(~np.isnan(col))
        if keep.size == 0:
            raise MethodIncompatibility(
                f"arima: column {y!r} has no non-missing values.",
                recovery_hint="Check the column.",
            )
        rows = slice(keep[0], keep[-1] + 1)
        if exog is not None:
            names = [exog] if isinstance(exog, str) else list(exog)
            absent = [c for c in names if c not in data.columns]
            if absent:
                raise ColumnNotFound.from_missing(
                    missing_named_columns({"exog": exog}, data.columns),
                    list(data.columns),
                    message=f"arima: exog columns {absent} are not in data.",
                )
            exog_names = tuple(str(c) for c in names)
            exog = data[names].to_numpy(dtype=float)[rows]
        index = data.index[rows]
        y = col[rows]
    elif isinstance(y, str):
        raise MethodIncompatibility(
            f"arima: y={y!r} names a column; pass data= as well.",
            recovery_hint=f"sp.arima({y!r}, data=df) or sp.arima(df[{y!r}]).",
        )
    elif isinstance(y, pd.Series):
        index = y.index
    from ._forecast_common import require_time_order

    require_time_order(index, fn="arima")
    if exog is not None and not exog_names:
        if isinstance(exog, pd.DataFrame):
            exog_names = tuple(str(c) for c in exog.columns)
            exog = exog.to_numpy(dtype=float)
        elif isinstance(exog, pd.Series):
            exog_names = (str(exog.name) if exog.name is not None else "x1",)
            exog = exog.to_numpy(dtype=float).reshape(-1, 1)
        else:
            exog = np.asarray(exog, dtype=float)
            if exog.ndim == 1:
                exog = exog.reshape(-1, 1)
            exog_names = tuple(f"x{i + 1}" for i in range(exog.shape[1]))
    y = np.asarray(y, dtype=float)
    if y.ndim > 1 and not (y.ndim == 2 and y.shape[1] == 1):
        raise MethodIncompatibility(
            f"arima: y has shape {y.shape}; one series is needed.",
            recovery_hint="Pass a single column (regressors go in exog=; "
            "several series are a job for sp.var).",
            diagnostics={"shape": list(y.shape)},
        )
    y = y.ravel()
    n = len(y)
    _holes = np.flatnonzero(~np.isfinite(y))
    if _holes.size:
        raise MethodIncompatibility(
            f"arima: the series has {_holes.size} missing or non-finite "
            f"value(s) (first at position {int(_holes[0])}). The likelihood "
            "is that of consecutive observations.",
            recovery_hint="Fit a stretch without missing values, or fill "
            "them first; with data=, leading and trailing missing values of "
            "the column are trimmed for you.",
            diagnostics={
                "n_missing": int(_holes.size),
                "positions": _holes[:20].tolist(),
            },
        )
    from ._forecast_common import boxcox_forward, boxcox_inverse, resolve_boxcox

    _lam = resolve_boxcox(
        y,
        boxcox,
        int(period or (seasonal_order[3] if seasonal_order else 1)),
        fn="arima",
    )
    if _lam is not None:
        y = boxcox_forward(y, _lam)
    if isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1:
        index = None
    if exog is not None:
        exog = np.asarray(exog, dtype=float)
        if exog.shape[0] != n:
            raise MethodIncompatibility(
                f"arima: exog has {exog.shape[0]} rows, the series {n}.",
                recovery_hint="Align the regressors with the series.",
            )
        if not np.isfinite(exog).all():
            raise MethodIncompatibility(
                "arima: exog has missing values.",
                recovery_hint=(
                    "Drop the rows where a regressor is missing (lagged "
                    "regressors lose their first rows)."
                ),
            )
    method_norm = method.lower().replace("-", "_")
    if method_norm in {"kalman", "exact", "mle"}:
        method_norm = "statespace"
    elif method_norm == "css_ml":
        method_norm = "innovations_mle"
    elif method_norm in {"conditional", "conditional_mle"}:
        method_norm = "condition"
    if method_norm not in {"statespace", "innovations_mle", "css", "condition"}:
        raise ValueError(
            "method must be 'statespace', 'css_ml', 'innovations_mle', 'css' "
            "or 'condition'"
        )
    if method_norm in {"css", "condition"} and auto:
        raise MethodIncompatibility(
            f"arima: method={method!r} (conditional sum of squares) is for a "
            "fixed order; the automatic search compares exact likelihoods.",
            recovery_hint="Pass order=(p, d, q), or drop method= with auto=True.",
            diagnostics={"method": method},
        )
    vce_norm = str(vce).lower()
    # statsmodels names, used when _information_cov (more accurate second
    # derivatives) has no answer: 'approx' is the numerical Hessian of the
    # log-likelihood (its 'oim' is Harvey's recursion for the expected
    # information, which is not what R or Stata report)
    _cov_types = {"opg": "opg", "oim": "approx", "robust": "robust_approx"}
    if vce_norm not in _cov_types:
        raise MethodIncompatibility(
            f"arima: vce must be 'opg', 'oim' or 'robust', got {vce!r}.",
            recovery_hint="vce='opg' is Stata's default, vce='oim' is what R "
            "reports.",
            diagnostics={"vce": vce},
        )
    _cov_type = _cov_types[vce_norm]
    ic_norm = str(ic).lower()
    if ic_norm not in ("aicc", "aic", "bic"):
        raise MethodIncompatibility(
            f"arima: ic must be 'aicc', 'aic' or 'bic', got {ic!r}.",
            recovery_hint="ic= is the criterion of the auto=True search, as "
            "in forecast::auto.arima.",
            diagnostics={"ic": ic},
        )
    if ic_norm != "aicc" and not auto:
        raise MethodIncompatibility(
            f"arima: ic={ic!r} chooses among models and needs auto=True; "
            "a fixed order reports aic, bic and aicc anyway.",
            recovery_hint="Pass auto=True, or drop ic=.",
            diagnostics={"ic": ic},
        )
    if not auto:
        bounds = {
            "max_p": (max_p, 5),
            "max_q": (max_q, 5),
            "max_d": (max_d, 2),
            "max_P": (max_P, 2),
            "max_Q": (max_Q, 2),
            "max_D": (max_D, 1),
        }
        idle = [k for k, (v, default) in bounds.items() if v != default]
        if idle:
            raise MethodIncompatibility(
                f"arima: {idle} bound the search over orders and need auto=True; "
                f"without it the model is order={order!r}.",
                recovery_hint="Pass auto=True, or give the order itself.",
            )

    if trend is not None and trend not in ("c", "n"):
        raise MethodIncompatibility(
            f"arima: trend must be None, 'c' or 'n', got {trend!r}.",
            recovery_hint="'c' estimates a constant (a drift once differenced).",
        )
    if period is not None:
        if int(period) != period or int(period) < 1:
            raise MethodIncompatibility(
                f"arima: period must be a positive integer, got {period!r}.",
                recovery_hint="4 for quarterly data, 12 for monthly.",
            )
        period = int(period)
        if seasonal_order is not None and int(seasonal_order[3]) != period:
            raise MethodIncompatibility(
                f"arima: period={period} contradicts seasonal_order="
                f"{tuple(seasonal_order)}.",
                recovery_hint="Give one of the two.",
            )
        if not auto and seasonal_order is None and period > 1:
            raise MethodIncompatibility(
                "arima: period= selects seasonal orders and needs auto=True.",
                recovery_hint=(
                    "Pass auto=True, or seasonal_order=(P, D, Q, period) for a "
                    "fixed model."
                ),
            )

    if isinstance(n_starts, bool) or int(n_starts) != n_starts or n_starts < 0:
        raise MethodIncompatibility(
            f"arima: n_starts must be a non-negative integer, got {n_starts!r}.",
            recovery_hint="n_starts=20 adds twenty random starting values.",
            diagnostics={"n_starts": n_starts},
        )
    n_starts = int(n_starts)
    if n_starts and (auto or method_norm != "statespace"):
        raise MethodIncompatibility(
            "arima: n_starts= adds starting values to a fixed-order fit by "
            "method='statespace'"
            + (" (the automatic search fits many models)." if auto else "."),
            recovery_hint="Drop n_starts=, or fit the chosen order with "
            "auto=False and the default method.",
            diagnostics={"n_starts": n_starts, "method": method, "auto": auto},
        )

    if boundary not in ("interior", "adopt"):
        raise MethodIncompatibility(
            f"arima: boundary must be 'interior' or 'adopt', got {boundary!r}.",
            recovery_hint="'interior' is R's answer; 'adopt' returns a higher "
            "maximum on the unit circle, where Stata's arima can stop.",
            diagnostics={"boundary": boundary},
        )
    if boundary == "adopt" and (auto or method_norm != "statespace"):
        raise MethodIncompatibility(
            "arima: boundary='adopt' applies to a fixed order fitted by "
            "method='statespace'.",
            recovery_hint="Pass order=(p, d, q) and the default method.",
            diagnostics={"method": method, "auto": auto},
        )

    if not auto:
        order = _lags.normalise_order(order)
        if n_starts and (_lags.is_subset(order[0]) or _lags.is_subset(order[2])):
            raise MethodIncompatibility(
                "arima: n_starts= needs full lag polynomials; lag lists "
                "are searched without the stationarity map the random "
                "starts are drawn in.",
                recovery_hint="Drop n_starts=, or list every lag up to the highest.",
                diagnostics={"order": _lags.order_label(order)},
            )
        if _lags.is_subset(order[0]) or _lags.is_subset(order[2]):
            if method_norm == "innovations_mle":
                raise MethodIncompatibility(
                    f"arima: lag lists (order={_lags.order_label(order)}) "
                    "are fitted by method='statespace' only.",
                    recovery_hint="Drop method=, or give every lag up to "
                    "the highest.",
                )
    if seasonal_order is not None:
        seasonal_order = _lags.normalise_seasonal(seasonal_order)

    def _trend_for(
        order_: Tuple[int, int, int],
        seas_: Optional[Tuple[int, int, int, int]],
        constant: Optional[bool] = None,
    ) -> Tuple[str, Optional[str]]:
        """statsmodels' trend code and the name of the parameter it adds."""
        n_diff = int(order_[1]) + (int(seas_[1]) if seas_ else 0)
        if constant is None:
            want = trend if trend is not None else ("c" if n_diff == 0 else "n")
        else:
            want = "c" if constant else "n"
        if want == "n":
            return "n", None
        if n_diff == 0:
            return "c", "const"
        if n_diff == 1:
            # a constant in the differenced series is a linear trend in the
            # level, which is how statsmodels parameterises it
            return "t", "drift"
        raise MethodIncompatibility(
            "arima: a constant with d + D > 1 is a polynomial trend in the "
            "level; it is not estimated.",
            recovery_hint="Use trend='n', or difference the series once less.",
        )

    omitted_exog: list = []
    exog_layout: Any = None

    def _screen(
        order_: Tuple[int, int, int],
        seas_: Optional[Tuple[int, int, int, int]],
        det: Optional[str],
        k_arma: Optional[int],
    ) -> None:
        """Refuse a series the model cannot be estimated on, and omit
        regressors that are not identified.

        Everything is judged on the differenced series, the one whose
        likelihood is maximised: a series without variation there, fewer
        observations than parameters (``k_arma`` ARMA coefficients, the
        deterministic term, the regressors and the innovation variance;
        not counted when ``k_arma`` is None), and regressors that are
        linear combinations of the others and of the constant or drift.
        """
        nonlocal exog, exog_names, exog_layout
        d_, s_ = int(order_[1]), (int(seas_[3]) if seas_ else 0)
        D_ = int(seas_[1]) if seas_ else 0

        def diff(a: np.ndarray) -> np.ndarray:
            for _ in range(d_):
                a = np.diff(a, axis=0)
            for _ in range(D_):
                a = a[s_:] - a[:-s_]
            return a

        w = diff(y)
        k_x = 0 if exog is None else exog.shape[1]
        if k_arma is not None:
            k_all = k_arma + (det is not None) + k_x + 1
            if len(w) < k_all:
                raise DataInsufficient(
                    f"arima: {len(w)} observation(s)"
                    + (" after differencing" if d_ + D_ else "")
                    + f" for {k_all} parameters (the innovation variance "
                    "included).",
                    recovery_hint="Use a longer series or a lower order.",
                    diagnostics={"n_obs": int(len(w)), "n_params": int(k_all)},
                )
        if len(w) < 2:
            raise DataInsufficient(
                f"arima: {len(w)} observation(s)"
                + (" after differencing." if d_ + D_ else "."),
                recovery_hint="Use a longer series or fewer differences.",
            )
        # no variation: differences are exact up to the rounding of the
        # series itself (about 1e-16 of its size), so a spread below 1e-12
        # of that size is rounding error and every coefficient arbitrary
        if not float(np.std(w)) > 1e-12 * float(np.sqrt(np.mean(y * y))):
            raise DataInsufficient(
                "arima: the series is constant"
                + (" after differencing" if d_ + D_ else "")
                + "; there are no dynamics and no variance to estimate.",
                recovery_hint="Check the series"
                + (
                    "; it may be an exact trend, or over-differenced."
                    if d_ + D_
                    else "."
                ),
            )
        if exog is None:
            return
        cols = [np.ones(len(w))] if det is not None else []
        dx = diff(exog)
        # A regressor that is an exact polynomial trend differences to
        # rounding noise (about 1e-16 of its own size), not to exact zeros.
        # Set such a column to zero so that it is omitted like one: its
        # coefficient is otherwise the ratio of two rounding errors.
        scale = np.sqrt(np.mean(np.asarray(exog, dtype=float) ** 2, axis=0))
        dx = np.where(np.max(np.abs(dx), axis=0) <= 1e-12 * scale, 0.0, dx)
        design = np.column_stack(cols + [dx])
        labels = ([det] if det is not None else []) + list(exog_names)
        if det is None and design.shape[1] == 1:
            if np.any(design != 0.0):
                return
            keep: list = []
            dropped = [{"variable": labels[0], "reason": "zero column"}]
            _warnings.warn(
                f"arima: note: {labels[0]} omitted because of collinearity "
                "(zero column after differencing).",
                UserWarning,
                stacklevel=3,
            )
        else:
            _, _, dropped, keep = drop_collinear(design, labels, "arima", stacklevel=4)
        if not dropped:
            return
        shift = 1 if det is not None else 0
        kept_pos = [j - shift for j in keep if j >= shift]
        omitted_exog.extend(dropped)
        if exog_layout is None:
            exog_layout = (tuple(exog_names), kept_pos)
        else:
            exog_layout = (exog_layout[0], [exog_layout[1][j] for j in kept_pos])
        exog_names = tuple(exog_names[j] for j in kept_pos)
        exog = exog[:, kept_pos] if kept_pos else None

    class _Fit:
        """One fitted model: the estimates and what is derived from them."""

        def __init__(
            self,
            res: Any,
            llf: float,
            k: int,
            n_eff: int,
            det: Optional[str],
            converged: bool,
            bse: Optional[np.ndarray] = None,
            probe: Any = None,
            cov: Optional[np.ndarray] = None,
        ) -> None:
            self.res = res  # statsmodels results in levels (forecasts)
            self.bse = bse  # standard errors, when not those of ``res``
            self.cov = cov  # their covariance matrix, likewise
            # object carrying ``arroots`` / ``maroots`` of the estimates
            self.probe = probe if probe is not None else res
            self.llf = float(llf)
            self.k = int(k)  # coefficients and the innovation variance
            self.n_eff = int(n_eff)
            self.det = det
            self.converged = converged
            # the same for a starting point of a larger model
            self.probe_edge: Any = None
            # a higher maximum on the invertibility boundary, not adopted
            self.edge: Optional[Dict[str, Any]] = None
            # the invertible maximum, when the boundary one was adopted
            self.interior: Optional[Dict[str, Any]] = None
            # what the random starts of ``n_starts=`` did
            self.multistart: Optional[Dict[str, Any]] = None

        @property
        def aic(self) -> float:
            return -2.0 * self.llf + 2.0 * self.k

        @property
        def bic(self) -> float:
            return -2.0 * self.llf + self.k * float(np.log(self.n_eff))

        @property
        def aicc(self) -> float:
            return self.aic + 2.0 * self.k * (self.k + 1) / max(
                self.n_eff - self.k - 1, 1
            )

    # maxima of the smaller models a fixed order is started from, by (p, q)
    _smaller: Dict[Tuple[Any, Any], List[Dict[str, float]]] = {}

    def _fit(
        order_: Tuple[int, int, int],
        seas_: Optional[Tuple[int, int, int, int]],
        constant: Optional[bool] = None,
        effort: int = 2,
        nested: bool = True,
        level: bool = True,
        ridge: bool = False,
        n_random: int = 0,
        deep: bool = True,
    ) -> "_Fit":
        """``effort`` 2: every optimiser path (a fit the user asked for, and
        the leading candidates of a search); 1: the simplex check from the
        quasi-Newton answer; 0: that check only when the quasi-Newton
        answer looks suspect (not converged, or a root near the unit
        circle), which is what the candidates of a search get. ``level``
        False stops after the search (no level model, no standard
        errors): a starting point for a larger model. ``ridge`` adds the
        common-factor starts of a mixed model (a fixed order the user
        asked for), with ``deep`` those from the full search of the models
        with one term fewer; ``n_random`` that many random starts
        (``n_starts=``)."""
        sm_trend, det = _trend_for(order_, seas_, constant)
        seas_sm = tuple(seas_) if seas_ else (0, 0, 0, 0)
        n_diff_obs = int(order_[1]) + int(seas_sm[1]) * int(seas_sm[3])
        n_eff = n - n_diff_obs
        # AR / MA orders: an integer, or a tuple of lags (a subset model)
        ar_spec, ma_spec = order_[0], order_[2]
        subset = _lags.is_subset(ar_spec) or _lags.is_subset(ma_spec)
        sm_order = (
            _lags.lag_list(ar_spec) if _lags.is_subset(ar_spec) else int(ar_spec),
            int(order_[1]),
            _lags.lag_list(ma_spec) if _lags.is_subset(ma_spec) else int(ma_spec),
        )
        if method_norm != "statespace":

            def _build_innov(series: np.ndarray) -> Any:
                model = SMARIMA(
                    series,
                    order=order_,
                    seasonal_order=seas_sm,
                    exog=exog,
                    trend=sm_trend,
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                )
                _exact_diffuse(model)
                return model

            # The likelihood does not depend on the unit of measurement,
            # but the search does: on a series in the thousands it stops
            # short of the maximum in the third digit of the coefficients,
            # and a mean far from zero is found slowly. A badly scaled
            # series is therefore searched on a standardised copy; the
            # estimates are mapped back and the reported fit is evaluated
            # on the series as given.
            x_ = y
            for _ in range(int(order_[1])):
                x_ = np.diff(x_)
            for _ in range(int(seas_sm[1])):
                x_ = x_[int(seas_sm[3]) :] - x_[: -int(seas_sm[3])]
            sd_i = float(np.std(x_)) if len(x_) > 1 else 1.0
            if not np.isfinite(sd_i) or sd_i <= 0:
                sd_i = 1.0
            scale_i = 1.0 if 0.1 <= sd_i <= 10.0 else sd_i
            mean_i = float(np.mean(y))
            loc_i = mean_i if sm_trend == "c" and abs(mean_i) > 10.0 * sd_i else 0.0
            with _warnings.catch_warnings():
                # the burn is deliberate, see _exact_diffuse
                _warnings.filterwarnings(
                    "ignore", message="Care should be used when applying"
                )
                if scale_i == 1.0 and loc_i == 0.0:
                    r0 = _build_innov(y).fit(method="innovations_mle")
                else:
                    work = _build_innov((y - loc_i) / scale_i)
                    par_i = np.array(
                        work.fit(method="innovations_mle").params, dtype=float
                    )
                    # constant or drift first, then the regressors
                    k_reg_i = int(work.k_exog) + int(getattr(work, "k_trend", 0))
                    par_i[:k_reg_i] *= scale_i
                    if sm_trend == "c":
                        par_i[0] += loc_i
                    par_i[-1] *= scale_i * scale_i  # innovation variance
                    r0 = _build_innov(y).smooth(par_i, cov_type="opg")
            par0 = np.asarray(r0.params, dtype=float)
            finer = None
            ma_mod = np.abs(np.asarray(r0.maroots))
            if not ma_mod.size or float(ma_mod.min()) >= RIDGE_INTERIOR:
                finer = newton_polish(lambda v: float(r0.model.loglike(v)), par0)
            if finer is not None or _cov_type != "opg":
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore")
                    at = np.asarray(par0 if finer is None else finer, dtype=float)
                    cov_i = (
                        None
                        if _cov_type == "opg" or n_diff_obs
                        else _information_cov(
                            _stationary_loglik(r0.model), r0.model, at, vce_norm
                        )
                    )
                    r0 = r0.model.smooth(
                        at, cov_type=_cov_type if cov_i is None else "none"
                    )
                    if cov_i is not None:
                        return _Fit(
                            r0,
                            r0.llf,
                            len(np.asarray(r0.params)),
                            n_eff,
                            None,
                            True,
                            np.sqrt(np.diag(cov_i)),
                            None,
                            cov_i,
                        )
            return _Fit(r0, r0.llf, len(np.asarray(r0.params)), n_eff, None, True)
        # The deterministic term is a regressor of the level equation: a
        # column of ones (the mean), or the time index, whose difference is
        # a constant (the drift).
        cols: list[Any] = []
        if det == "const":
            cols.append(np.ones(n))
        elif det == "drift":
            cols.append(np.arange(1, n + 1, dtype=float))
        if exog is not None:
            cols.append(exog)
        X = np.column_stack(cols) if cols else None
        # Estimation is on the differenced series: its exact Gaussian
        # likelihood, with the ARMA part started from its stationary
        # distribution, is the likelihood R's arima and Stata's arima
        # maximise for a differenced model. (Carrying the differences as
        # states with an approximately diffuse start gives nearly the same
        # estimates at several times the cost.)
        # The likelihood does not depend on the unit of measurement, but
        # the search does: on a series in the thousands the regression
        # coefficients (mean, drift, regressors) are found slowly and the
        # search can stop short. A badly scaled series is searched on a
        # rescaled copy and the estimates are mapped back.
        w_ = y
        for _ in range(int(order_[1])):
            w_ = np.diff(w_)
        for _ in range(int(seas_sm[1])):
            w_ = w_[int(seas_sm[3]) :] - w_[: -int(seas_sm[3])]
        sd_ = float(np.std(w_)) if len(w_) > 1 else 1.0
        if not np.isfinite(sd_) or sd_ <= 0:
            sd_ = 1.0
        unit = 1.0 if 0.1 <= sd_ <= 10.0 else sd_

        # The regressors likewise: a badly scaled one (a time trend running
        # to the thousands) is searched in rescaled units, X_s = X @ A,
        # and its coefficient mapped back as A @ beta_s.
        def _level_diff(a: np.ndarray) -> np.ndarray:
            for _ in range(int(order_[1])):
                a = np.diff(a, axis=0)
            for _ in range(int(seas_sm[1])):
                a = a[int(seas_sm[3]) :] - a[: -int(seas_sm[3])]
            return a

        X_s, A_reg = _lags.regressor_transform(X, _level_diff, det == "const")
        # Subset lags: statsmodels' map to stationary coefficients treats
        # the free coefficients as a full polynomial of that length, which
        # is not the stationary region of the subset model. The search is
        # then on the coefficients themselves, with the region checked by
        # the roots (``evaluate``).
        est = SARIMAX(
            y / unit,
            exog=X_s,
            order=sm_order,
            seasonal_order=seas_sm,
            simple_differencing=True,
            concentrate_scale=True,
            enforce_stationarity=not subset,
            enforce_invertibility=not subset,
        )
        with _warnings.catch_warnings():
            # statsmodels warns when its own starting values are not
            # stationary or invertible and falls back to zeros; that is
            # noise here (several other starts follow)
            _warnings.simplefilter("ignore")
            start0 = np.asarray(est.start_params, dtype=float)

        # The likelihood of the differenced series is evaluated by the
        # innovations algorithm (``_arma_core``): the same number the
        # Kalman filter of ``est`` returns, about fifteen times faster.
        # ``est`` supplies the starting values and the map between the
        # unconstrained search space and stationary, invertible
        # coefficients.
        from types import SimpleNamespace

        from scipy import optimize as _opt

        from . import _arma_core as _ac

        w_d = np.ascontiguousarray(np.asarray(est.endog)[:, 0], dtype=float)
        X_d = None if X is None else np.asarray(est.exog, dtype=float)
        k_x = 0 if X_d is None else X_d.shape[1]
        orders = (
            _lags.max_lag(ar_spec),
            _lags.max_lag(ma_spec),
            int(seas_sm[0]),
            int(seas_sm[2]),
            int(seas_sm[3]),
        )
        n_w = w_d.shape[0]
        # subset lags: where the free coefficients sit in the full vector
        scatter = _lags.scatter_positions(ar_spec, ma_spec)
        n_full = orders[0] + orders[1]
        k_ns = _lags.n_lags(ar_spec) + _lags.n_lags(ma_spec)

        def arma_full(par: np.ndarray) -> np.ndarray:
            v = np.asarray(par[k_x:], dtype=float)
            if scatter is not None:
                full_v = np.zeros(n_full + v.shape[0] - k_ns)
                full_v[scatter] = v[:k_ns]
                full_v[n_full:] = v[k_ns:]
                v = full_v
            return np.ascontiguousarray(v)

        def evaluate(par: np.ndarray) -> Tuple[float, float]:
            u = w_d if X_d is None else np.ascontiguousarray(w_d - X_d @ par[:k_x])
            phi, th = _ac.expand(arma_full(par), *orders)
            if subset and (
                _lags.min_root_modulus(phi, -1.0) <= 1.0
                or _lags.min_root_modulus(th, 1.0) <= 1.0
            ):
                # outside the stationary / invertible region
                return float("-inf"), float("nan")
            try:
                ll, sig = _ac.arma_loglike(u, phi, th)
            except np.linalg.LinAlgError:
                return float("-inf"), float("nan")
            return float(ll), float(sig)

        def negative(u: np.ndarray) -> float:
            try:
                par = np.asarray(est.transform_params(u), dtype=float)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                return 1.0e10
            if not np.isfinite(par).all():
                return 1.0e10
            ll = evaluate(par)[0]
            return -ll / n_w if np.isfinite(ll) else 1.0e10

        def summarise(par: np.ndarray, converged_: bool) -> Any:
            ll, sig = evaluate(par)
            phi, th = _ac.expand(arma_full(par), *orders)
            ar_r = np.roots(np.r_[-phi[::-1], 1.0]) if phi.size else np.empty(0)
            ma_r = np.roots(np.r_[th[::-1], 1.0]) if th.size else np.empty(0)
            return SimpleNamespace(
                params=par,
                names=[nm for nm in est.param_names if nm != "sigma2"],
                llf=ll,
                scale=sig,
                arroots=ar_r,
                maroots=ma_r,
                mle_retvals={"converged": bool(converged_)},
            )

        def run(opt: str, maxiter: int, start: Any = None) -> Any:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                start_c = start0 if start is None else start
                u0 = np.asarray(
                    est.untransform_params(np.asarray(start_c, dtype=float)),
                    dtype=float,
                )
                if not np.isfinite(u0).all():
                    raise FloatingPointError("starting values on the boundary")
                if opt == "lbfgs":
                    out = _opt.minimize(
                        negative,
                        u0,
                        method="L-BFGS-B",
                        options={
                            "maxiter": maxiter,
                            "maxcor": 12,
                            "gtol": 1e-8,
                            "ftol": 1e2 * np.finfo(float).eps,
                            "eps": 1e-8,
                        },
                    )
                else:
                    out = _opt.minimize(
                        negative,
                        u0,
                        method="Nelder-Mead",
                        options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-4},
                    )
                par = np.asarray(est.transform_params(out.x), dtype=float)
                ok = bool(out.success)
                if not ok and opt == "lbfgs":
                    # a failed line search at the maximum itself is not a
                    # failure to converge: look at the gradient
                    ok = _lags.near_stationary_point(negative, out.x)
            fit_ = summarise(par, ok)
            if not np.isfinite(fit_.llf):
                raise FloatingPointError("the likelihood is not finite at the optimum")
            return fit_

        def describe(fit_: Any) -> Dict[str, Any]:
            """The maximum that is recorded rather than returned."""
            return {
                "log_likelihood": float(fit_.llf) - n_eff * float(np.log(unit)),
                "ma_root_modulus": float(np.abs(fit_.maroots).min()),
                "arma": {
                    nm: float(v)
                    for nm, v in zip(fit_.names, fit_.params)
                    if nm.startswith(("ar.", "ma."))
                },
            }

        n_par = k_ns + int(seas_sm[0]) + int(seas_sm[2])
        ridge_edge: Any = None
        ridge_starts: list = []
        pair_starts: list = []

        def _maxima(order_c: Tuple[int, int, int]) -> List[Dict[str, float]]:
            """Estimates of a smaller model by name: its invertible maximum
            and, where higher, the one on the unit circle."""
            from ..exceptions import NumericalInstability as _Unstable

            if (order_c[0], order_c[2]) not in _smaller:
                found: List[Dict[str, float]] = []
                try:
                    sub = _fit(
                        order_c, seas_, constant, level=False, ridge=True, deep=False
                    )
                except (
                    ValueError,
                    FloatingPointError,
                    np.linalg.LinAlgError,
                    _Unstable,
                ):
                    # a smaller model without a usable fit gives no start
                    sub = None
                for inner in (sub.probe, sub.probe_edge) if sub is not None else ():
                    if inner is not None:
                        found.append(dict(zip(inner.names, map(float, inner.params))))
                _smaller[order_c[0], order_c[2]] = found
            return _smaller[order_c[0], order_c[2]]

        def _pair_starts(p_: int, q_: int, names: List[str]) -> List[np.ndarray]:
            """Starts for a model with two or more AR and MA terms.

            The ARMA(p-2, q-2) maxima with a near-cancelling pair of complex
            roots added: each gets a short search and the best few are
            returned. For the model asked for (``deep``), also the maxima of
            ARMA(p-1, q) and ARMA(p, q-1), so that it does not end below them.
            """
            from . import _arima_starts as _st

            d_ = order_[1]
            if p_ + q_ == 4:
                known = {nm: float(v) for nm, v in zip(names, start0)}
                bases = [
                    {
                        nm: v
                        for nm, v in known.items()
                        if not nm.startswith(("ar.L", "ma.L"))
                    }
                ]
            else:
                bases = _maxima((p_ - 2, d_, q_ - 2))
            short = []
            for known in bases:
                for guess in _st.common_pair_starts(names, known, p_, q_):
                    try:
                        short.append(run("lbfgs", _st.PAIR_SCREEN_ITER, guess))
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        continue
            short.sort(key=lambda f: -f.llf)
            out = [np.asarray(f.params) for f in short[: _st.PAIR_REFINED]]
            if deep:
                for child in ((p_ - 1, d_, q_), (p_, d_, q_ - 1)):
                    for known in _maxima(child):
                        out.append(np.array([known.get(nm, 0.0) for nm in names]))
            return out

        if subset and est.k_params and not np.isfinite(evaluate(start0)[0]):
            # statsmodels' starting values outside the region: zeros
            start0 = start0.copy()
            start0[k_x : k_x + n_par] = 0.0
        if est.k_params == 0:
            # a random walk without drift: nothing to optimise
            best = summarise(np.empty(0), True)
        else:
            try:
                best = run("lbfgs", 500 if effort >= 2 else 200)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                from ..exceptions import NumericalInstability

                raise NumericalInstability(
                    f"arima: the likelihood of ARIMA{tuple(order_)}"
                    + (f"x{tuple(seas_sm)}" if seas_ else "")
                    + f" could not be maximised ({exc}).",
                    recovery_hint=(
                        "Check the series for constant stretches or extreme "
                        "values, or fit a lower order."
                    ),
                ) from exc
            # a second start, from the conditional-sum-of-squares estimates
            css = _css_start(w_d, X_d, *orders, free=scatter)
            if css is not None and css.shape[0] == est.k_params:
                try:
                    alt = run("lbfgs", 500 if effort >= 2 else 200, css)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    alt = None
                if alt is not None and np.isfinite(alt.llf):
                    if alt.llf > best.llf + 1e-7:
                        best = alt
            # a third start for a final fit: every ARMA coefficient at zero
            # (where R's arima(method="ML") begins). Over-parameterised
            # mixed models have maxima the other two starts do not reach.
            if effort >= 2 and n_par > 1:
                flat = start0.copy()
                arma = [
                    i
                    for i, nm in enumerate(est.param_names)
                    if nm.startswith(("ar.", "ma."))
                ]
                if arma and np.any(flat[arma] != 0.0):
                    flat[arma] = 0.0
                    try:
                        alt = run("lbfgs", 500, flat)
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        alt = None
                    if alt is not None and np.isfinite(alt.llf):
                        if alt.llf > best.llf + 1e-7:
                            best = alt
            # Further starts for a final fit: the estimates of the models
            # with one AR term, one MA term, or one of each fewer, the
            # dropped coefficients at zero. A model then never fits worse
            # than the ones it nests, which the other starts do not
            # guarantee (a moving-average root on the unit circle traps
            # them). The ARMA(p-1, q-1) start matters for over-
            # parameterised models: its maximum embeds in ARMA(p, q) as a
            # common factor of the two polynomials, which neither of the
            # other two children reaches when it is itself searched once.
            p_, q_ = _lags.n_lags(ar_spec), _lags.n_lags(ma_spec)
            names = list(est.param_names)
            known_mixed: Optional[Dict[str, float]] = None
            if effort >= 2 and nested and p_ + q_ >= 2:
                from ..exceptions import NumericalInstability as _Unstable

                ar_less = _lags.drop_last_lag(ar_spec)
                ma_less = _lags.drop_last_lag(ma_spec)
                children = [
                    (ar_less, order_[1], ma_spec),
                    (ar_spec, order_[1], ma_less),
                ]
                if p_ + q_ >= 3:
                    children.append((ar_less, order_[1], ma_less))
                for i_child, child in enumerate(children):
                    if child[0] is None or child[2] is None:
                        continue
                    try:
                        # the ARMA(p-1, q-1) child gets every optimiser
                        # path: its maximum is the one most often missed
                        sub = _fit(
                            child,  # type: ignore[arg-type]
                            seas_,
                            constant,
                            effort=2 if i_child == 2 else 1,
                            nested=False,
                            level=False,
                        )
                        inner = sub.probe
                        known = dict(zip(inner.names, inner.params))
                        known["sigma2"] = float(inner.scale)
                        guess = np.array([known.get(nm, 0.0) for nm in names], float)
                        alt = run("lbfgs", 500, guess)
                    except (
                        AttributeError,
                        ValueError,
                        FloatingPointError,
                        np.linalg.LinAlgError,
                        _Unstable,
                    ):
                        # a starting point that could not be built or used;
                        # the other starts stand
                        continue
                    if i_child == 2:
                        known_mixed = known
                    if np.isfinite(alt.llf) and alt.llf > best.llf + 1e-7:
                        best = alt
            # Starts on the common-factor ridge of a mixed model (searched
            # below, once the other starts are done).
            if ridge and nested and p_ >= 1 and q_ >= 1 and not subset:
                from ._arima_starts import common_factor_starts

                if p_ + q_ == 2:
                    known_mixed = {nm: float(v) for nm, v in zip(names, start0)}
                    known_mixed.pop("ar.L1", None)
                    known_mixed.pop("ma.L1", None)
                if known_mixed is not None:
                    ridge_starts = common_factor_starts(names, known_mixed, p_, q_)
                if p_ >= 2 and q_ >= 2:
                    pair_starts = _pair_starts(p_, q_, names)
        # The quasi-Newton search alone stops at an inferior local maximum
        # on a sizeable share of mixed and seasonal models (near-cancelling
        # roots, a moving-average root on the unit circle). A simplex
        # search from its answer, and for a final fit a second one from the
        # default starting values, each followed by a quasi-Newton polish,
        # recover the maximum that R's and Stata's optimisers report.
        k_all = len(np.asarray(best.params))
        thorough = effort >= 2
        check = n_par > 0
        if check and effort == 0:
            flagged = (getattr(best, "mle_retvals", None) or {}).get(
                "converged"
            ) is False
            check = flagged or _near_unit_root(best, 1.05)
        if check:
            plans = [(best.params, (200 if thorough else 60) * k_all)]
            if thorough:
                plans.append((None, 200 * k_all))
            for st, budget in plans:
                try:
                    cand = run("nm", budget, st)
                    if cand.llf > best.llf + 1e-7 or st is None:
                        polished = run("lbfgs", 200, cand.params)
                        cand = polished if polished.llf >= cand.llf else cand
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    # an optimiser path failing is not fatal: the
                    # quasi-Newton answer stands
                    continue
                if np.isfinite(cand.llf) and cand.llf > best.llf + 1e-7:
                    best = cand
        # Starts on the common-factor ridge of a mixed model: the
        # ARMA(p-1, q-1) estimates with a near-cancelling pair of roots added
        # (``_arima_starts``). The maximum often lies there, with a root
        # close to the unit circle, out of reach of the other starts. Each
        # is searched to the end (quasi-Newton, simplex, quasi-Newton) and
        # judged there: one that ends with a moving-average root on the
        # unit circle is not adopted (R's arima does not report such a
        # maximum, and on over-parameterised fits of ordinary series it is
        # common), but recorded and reported. Without an interior
        # improvement the answer is exactly that of the other starts.
        ridge_starts = list(ridge_starts) + pair_starts
        n_ridge = len(ridge_starts)
        if n_random and est.k_params and n_par:
            from ._arima_starts import random_starts

            ridge_starts = list(ridge_starts) + random_starts(
                list(est.param_names), np.asarray(best.params, float), n_random
            )
        from_random = False
        if ridge_starts:

            for i_guess, guess in enumerate(ridge_starts):
                try:
                    alt = run("lbfgs", 500, guess)
                    nm_ = run("nm", 200 * k_all, alt.params)
                    if nm_.llf > alt.llf:
                        alt = nm_
                        polished = run("lbfgs", 200, alt.params)
                        alt = polished if polished.llf >= alt.llf else alt
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    continue
                if not np.isfinite(alt.llf):
                    continue
                ma_r = np.abs(np.asarray(alt.maroots))
                if ma_r.size and float(ma_r.min()) < RIDGE_INTERIOR:
                    if ridge_edge is None or alt.llf > ridge_edge.llf:
                        ridge_edge = alt
                elif alt.llf > best.llf + 1e-7:
                    best = alt
                    from_random = i_guess >= n_ridge
        interior: Any = None
        if (
            boundary == "adopt"
            and ridge_edge is not None
            and ridge_edge.llf > best.llf + 1e-4
        ):
            interior, best, ridge_edge = best, ridge_edge, None
        converged = (getattr(best, "mle_retvals", None) or {}).get(
            "converged"
        ) is not False
        if effort < 2 or not level:
            # a candidate of a search, or a starting point for a larger
            # model: its criterion and roots are enough
            llf_c = float(best.llf) - n_eff * float(np.log(unit))
            out = _Fit(None, llf_c, k_all + 1, n_eff, det, converged, None, best)
            if ridge_edge is not None and ridge_edge.llf > best.llf + 1e-4:
                out.probe_edge = ridge_edge
            return out
        if est.k_params:
            ma_mod = np.abs(np.asarray(best.maroots))
            if not ma_mod.size or float(ma_mod.min()) >= RIDGE_INTERIOR:
                finer = newton_polish(
                    lambda v: evaluate(v)[0], np.asarray(best.params, dtype=float)
                )
                if finer is not None:
                    best = summarise(finer, converged)
        # the same parameters in the level model, for fitted values,
        # standard errors and forecasts
        full = SARIMAX(
            y,
            exog=X,
            order=sm_order,
            seasonal_order=seas_sm,
            # (only the stationary initialisation matters here: the
            # parameters are evaluated, not searched; without it statsmodels
            # starts the ARMA states from a diffuse prior)
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        _exact_diffuse(full)
        coefs = np.asarray(best.params, dtype=float).copy()
        k_reg = 0 if X is None else X.shape[1]
        theta_s = np.append(coefs, float(best.scale))
        # back to the units of y and of the regressors: theta = M @ theta_s.
        # Mean, drift and regressors scale with the unit of y (and map
        # through A when the regressors were rescaled), the innovation
        # variance with its square.
        M = np.eye(theta_s.shape[0])
        if k_reg:
            M[:k_reg, :k_reg] = unit * (A_reg if A_reg is not None else np.eye(k_reg))
        M[-1, -1] = unit * unit
        theta = M @ theta_s
        llf = float(best.llf) - n_eff * float(np.log(unit))
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            bse = None
            cov = None
            full_s = full
            if unit != 1.0 or A_reg is not None:
                # the covariance is computed by numerical differentiation,
                # which is only reliable on the rescaled series and
                # regressors; it is mapped back
                full_s = SARIMAX(
                    y / unit,
                    exog=X_s,
                    order=sm_order,
                    seasonal_order=seas_sm,
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                )
                _exact_diffuse(full_s)

            def level_free(v: np.ndarray) -> float:
                """Log-likelihood of the differenced series at the
                coefficients and the innovation variance: no diffuse states,
                whose rounding would show in second differences."""
                phi = _ac.expand(arma_full(v[:-1]), *orders)[0]
                if v[-1] <= 0.0 or (
                    phi.size and _lags.min_root_modulus(phi, -1.0) <= 1.0
                ):
                    return float("nan")
                ll, sig = evaluate(v[:-1])  # at the best variance, ``sig``
                r = sig / v[-1]
                return ll + 0.5 * n_w * float(np.log(r) + 1.0 - r)

            if _cov_type != "opg":
                cov = _information_cov(level_free, full_s, theta_s, vce_norm)
            if cov is None and full_s is not full:
                res_s = full_s.smooth(theta_s, cov_type=_cov_type)
                cov = np.asarray(res_s.cov_params(), dtype=float)
            if cov is None:
                res_full = full.smooth(theta, cov_type=_cov_type)
            else:
                cov = M @ cov @ M.T
                with np.errstate(invalid="ignore"):
                    bse = np.sqrt(np.diag(cov))
                res_full = full.smooth(theta, cov_type="none")
        out = _Fit(res_full, llf, len(theta), n_eff, det, converged, bse, best, cov)
        if n_random:
            out.multistart = {"n_starts": int(n_random), "improved": from_random}
        if (
            (ridge or n_random)
            and ridge_edge is not None
            and ridge_edge.llf > best.llf + 1e-4
        ):
            # a higher maximum with a moving-average root on the unit circle
            out.edge = describe(ridge_edge)
        if interior is not None:
            out.interior = describe(interior)
        return out

    constant: Optional[bool] = None
    candidates: Optional[pd.DataFrame] = None
    final_res: Any = None
    if auto:
        from ._auto_arima import search as _search

        # Differencing is settled first, by tests on the (regression
        # residuals of the) series: likelihoods of differently differenced
        # series describe different data and cannot be ranked by AICc.
        base = y
        if exog is not None:
            X1 = np.column_stack([np.ones(n), exog])
            base = y - X1 @ _lstsq(X1, y, rcond=None)[0]
        search_seasonal = seasonal_order is None and period is not None and period > 1
        if search_seasonal:
            assert period is not None
            s_len = period
            D = _nsdiffs(base, s_len, 0.64, int(max_D)) if n >= 2 * s_len + 1 else 0
            if D:
                base = base[s_len:] - base[:-s_len]
        elif seasonal_order is not None:
            s_len = int(seasonal_order[3])
            D = int(seasonal_order[1])
            for _ in range(D):
                base = base[s_len:] - base[:-s_len]
        else:
            s_len, D = 0, 0
        d = _kpss_ndiffs(base, max_d)
        allow_const = trend is None and (d + D) <= 1
        fixed_const: Optional[bool] = None if trend is None else trend == "c"
        # the search may include the constant (or drift): regressors that
        # repeat it are omitted before any candidate is fitted
        _screen(
            (0, d, 0),
            (0, D, 0, s_len) if s_len else None,
            (
                ("const" if d + D == 0 else "drift")
                if (allow_const or fixed_const) and d + D <= 1
                else None
            ),
            None,
        )
        if fixed_const and d + D > 1:
            _trend_for((0, d, 0), (0, D, 0, s_len) if s_len else None, True)
        n_failed = 0
        search_effort = 0
        fixed_seasonal: Optional[Tuple[int, int, int, int]] = None
        if seasonal_order:
            so_ = [int(v) for v in seasonal_order]
            fixed_seasonal = (so_[0], so_[1], so_[2], so_[3])

        def _score(p: int, q: int, P: int, Q: int, c: bool) -> float:
            nonlocal n_failed
            seas_c: Optional[Tuple[int, int, int, int]]
            if search_seasonal:
                seas_c = (P, D, Q, s_len)
            else:
                seas_c = fixed_seasonal
            want = c if fixed_const is None else fixed_const
            try:
                res_c = _fit((p, d, q), seas_c, want, effort=search_effort)
            except Exception:
                n_failed += 1
                return float(np.inf)
            if _near_unit_root(res_c.probe):
                return float(np.inf)
            val = float(getattr(res_c, ic_norm))
            return val if np.isfinite(val) else float(np.inf)

        best, tried = _search(
            _score,
            seasonal=search_seasonal,
            allow_constant=allow_const,
            max_p=int(max_p),
            max_q=int(max_q),
            max_P=int(max_P),
            max_Q=int(max_Q),
            stepwise=bool(stepwise),
        )
        if best is None:
            raise MethodIncompatibility(
                "arima(auto=True): no candidate order could be fitted.",
                recovery_hint="Check the series for constants or missing values.",
                diagnostics={"n_failed": n_failed},
            )
        # The search fits each candidate once; the leaders are refitted
        # thoroughly and ranked again before one is returned.
        leaders = [k for k, v in tried if np.isfinite(v)][:3]
        best_val = np.inf
        for key in leaders:
            kp, kq, kP, kQ, kc = key
            seas_k: Optional[Tuple[int, int, int, int]]
            if search_seasonal:
                seas_k = (kP, D, kQ, s_len)
            else:
                seas_k = fixed_seasonal
            want_k = kc if fixed_const is None else fixed_const
            try:
                res_k = _fit((kp, d, kq), seas_k, want_k)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if _near_unit_root(res_k.probe):
                continue
            val_k = float(getattr(res_k, ic_norm))
            if val_k < best_val:
                best, best_val, final_res = key, val_k, res_k
        p_, q_, P_, Q_, c_ = best
        order = (p_, d, q_)
        if search_seasonal:
            seasonal_order = (P_, D, Q_, s_len)
        constant = c_ if fixed_const is None else fixed_const
        rows_c = []
        for (pp, qq, PP, QQ, cc), val in tried:
            lab = f"ARIMA({pp},{d},{qq})"
            if search_seasonal:
                lab += f"({PP},{D},{QQ})[{s_len}]"
            elif seasonal_order:
                so = seasonal_order
                lab += f"({so[0]},{so[1]},{so[2]})[{so[3]}]"
            if cc:
                lab += " with drift" if d + D == 1 else " with mean"
            rows_c.append({"model": lab, ic_norm: val})
        candidates = pd.DataFrame(rows_c)

    seas_final = tuple(seasonal_order) if seasonal_order else None
    if auto and final_res is not None:
        fit_ = final_res
    else:
        _so = seas_final
        _screen(
            order,  # type: ignore[arg-type]
            _so,  # type: ignore[arg-type]
            _trend_for(order, _so, constant)[1],  # type: ignore[arg-type]
            _lags.n_lags(order[0])
            + _lags.n_lags(order[2])
            + (int(_so[0]) + int(_so[2]) if _so else 0),
        )
        if method_norm in {"css", "condition"}:
            from ._arima_css import build_result as _css_result

            _css_fit: ARIMAResult = _css_result(
                y=y,
                exog=exog,
                exog_names=exog_names,
                order=order,  # type: ignore[arg-type]
                seasonal_order=_so,  # type: ignore[arg-type]
                det=_trend_for(order, _so, constant)[1],  # type: ignore[arg-type]
                convention=method_norm,
                vce=vce_norm,
                n=n,
                index=index,
                boxcox=_lam,
                biasadj=bool(biasadj),
                omitted=list(omitted_exog),
                exog_layout=exog_layout,
            )
            return _css_fit
        fit_ = _fit(
            order,  # type: ignore[arg-type]
            seas_final,
            constant,
            ridge=True,
            n_random=n_starts,
        )
    res = fit_.res
    if not fit_.converged:
        from ..exceptions import ConvergenceWarning

        _warnings.warn(
            "arima: the optimiser did not report convergence for ARIMA"
            + _lags.order_label(order)
            + (f"x{seas_final}" if seas_final else "")
            + "; the estimates may not be the maximum likelihood ones. A "
            "simpler model, or fewer differences, usually fits cleanly.",
            ConvergenceWarning,
            stacklevel=2,
        )

    _param_index = list(res.param_names) if hasattr(res, "param_names") else None
    _, _trend_name = _trend_for(order, seas_final, constant)  # type: ignore[arg-type]
    if _param_index is not None and method_norm == "statespace":
        # the regressors lead the parameter vector as x1, x2, ...: the
        # deterministic term first, then the user's regressors
        lead = ([_trend_name] if _trend_name is not None else []) + list(exog_names)
        if len(lead) == 1 and _param_index and not _param_index[0].startswith("x"):
            _param_index[0] = lead[0]
        else:
            for i, nm in enumerate(lead):
                _param_index[i] = nm
    elif _param_index is not None:
        if _trend_name is not None:
            # statsmodels puts the deterministic term first ("const" / "x1")
            _param_index[0] = _trend_name
        offset = 1 if _trend_name is not None else 0
        for i, nm in enumerate(exog_names):
            if offset + i < len(_param_index):
                _param_index[offset + i] = nm
    _params = pd.Series(np.asarray(res.params, dtype=float), index=_param_index)
    # statsmodels computes the asymptotic SEs (sqrt of the diagonal of the
    # covariance of the MLE) but we never surfaced them before; expose them.
    _bse = fit_.bse if fit_.bse is not None else getattr(res, "bse", None)
    if _bse is not None:
        _se = pd.Series(np.asarray(_bse, dtype=float), index=_param_index)
    else:  # pragma: no cover - defensive; SARIMAX always populates bse
        _se = pd.Series(np.full(len(_params), np.nan), index=_param_index)

    # The covariance behind those standard errors (sp.lincom / sp.nlcom /
    # sp.test read ``result.vcov``); kept only when its diagonal is theirs.
    _vcov: Optional[pd.DataFrame] = None
    try:
        _cov = fit_.cov if fit_.bse is not None else res.cov_params()
        if _cov is not None:
            _cov = np.asarray(_cov, dtype=float)
            if _cov.shape == (len(_params), len(_params)) and np.allclose(
                np.sqrt(np.clip(np.diag(_cov), 0.0, None)),
                _se.to_numpy(float),
                rtol=1e-8,
                atol=0.0,
            ):
                _vcov = pd.DataFrame(_cov, index=_param_index, columns=_param_index)
    except (AttributeError, ValueError, np.linalg.LinAlgError):
        _vcov = None
    if vce_norm == "robust" and fit_.n_eff > 1:
        # N/(N - 1) as in Stata's vce(robust) and every other likelihood
        # estimator here; statsmodels' sandwich carries no factor
        _factor = float(fit_.n_eff) / (float(fit_.n_eff) - 1.0)
        _se = _se * np.sqrt(_factor)
        _vcov = None if _vcov is None else _vcov * _factor

    # Lag polynomials near the unit circle. The automatic search never
    # returns such a model; a fixed order is fitted as asked and flagged.
    _season = int(seas_final[3]) if seas_final else 1
    _moduli = _lag_root_moduli(_params, _season)
    _model_info: Dict[str, Any] = {
        "vce": vce_norm,
        "method": method_norm,
        "omitted": list(omitted_exog),
        "root_moduli": {k: round(v, 10) for k, v in _moduli.items()},
    }
    _flag = None if auto else _unit_root_violation(_moduli, order, vce_norm)
    if _flag is not None:
        from ..exceptions import AssumptionWarning

        _model_info["near_unit_root"] = True
        _model_info["design_violations"] = [_flag]
        _warnings.warn(
            AssumptionWarning(
                "arima: " + _flag["message"],
                recovery_hint=_flag["recovery_hint"],
                diagnostics={"root_moduli": _model_info["root_moduli"]},
                alternative_functions=list(_flag["alternatives"]),
            ),
            stacklevel=2,
        )
    elif not auto:
        _model_info["near_unit_root"] = False
    if getattr(fit_, "multistart", None) is not None:
        _model_info["multistart"] = fit_.multistart
    if getattr(fit_, "interior", None) is not None:
        _model_info["interior_maximum"] = fit_.interior
    _edge = getattr(fit_, "edge", None)
    if _edge is not None:
        _model_info["boundary_maximum"] = _edge
    # warned about when the gap is one a likelihood-ratio test would call
    # significant at 5% (half the chi2(1) critical value); smaller gaps are
    # common on over-parameterised fits and only recorded
    if _edge is not None and _edge["log_likelihood"] - float(fit_.llf) > 1.9207:
        from ..exceptions import AssumptionWarning

        _warnings.warn(
            AssumptionWarning(
                f"arima: ARIMA{_lags.order_label(order)}"
                + (f"x{seas_final}" if seas_final else "")
                + ": the likelihood is higher, "
                f"{_edge['log_likelihood']:.4f} against "
                f"{float(fit_.llf):.4f}, at a point with a moving-average "
                "root on the unit circle (a non-invertible, over-"
                "parameterised fit; Stata's arima can stop there). The "
                "estimates returned are the best invertible maximum, the "
                "one R's arima reports; model_info['boundary_maximum'] "
                "holds the other and boundary='adopt' returns it.",
                recovery_hint="Fewer AR and MA terms, or another difference "
                "of the series, usually removes the boundary maximum; "
                "sp.arima(y, auto=True) chooses the order.",
                diagnostics={"boundary_maximum": _edge},
                alternative_functions=["sp.ndiffs"],
            ),
            stacklevel=2,
        )

    # The d + s D observations that pin down the integration states carry
    # no innovation: the exact diffuse filter "predicts" them from nothing
    # (fitted value 0, or the seasonal lag alone) and the "residual" is the
    # level of the series. They are not part of the likelihood either, so
    # they are reported as missing, as Stata's ``predict, resid`` does.
    _resid = np.array(res.resid, dtype=float)
    _fitted = np.array(res.fittedvalues, dtype=float)
    _n_diffuse = int(order[1]) + (
        int(seas_final[1]) * int(seas_final[3]) if seas_final else 0
    )
    if 0 < _n_diffuse < _resid.shape[0] and _resid.shape[0] == n:
        _resid[:_n_diffuse] = np.nan
        _fitted[:_n_diffuse] = np.nan
    _model_info["n_diffuse"] = _n_diffuse if _resid.shape[0] == n else 0
    _model_info["n_used"] = int(fit_.n_eff)

    _result = ARIMAResult(
        order=(  # type: ignore[arg-type]
            _lags.normalise_lags(order[0], "AR"),
            int(order[1]),
            _lags.normalise_lags(order[2], "MA"),
        ),
        seasonal_order=(
            (
                int(seas_final[0]),
                int(seas_final[1]),
                int(seas_final[2]),
                int(seas_final[3]),
            )
            if seas_final
            else None
        ),
        params=_params,
        se=_se,
        aic=float(fit_.aic),
        bic=float(fit_.bic),
        aicc=float(fit_.aicc),
        log_likelihood=float(fit_.llf),
        residuals=_resid,
        fitted_values=(_fitted if _lam is None else boxcox_inverse(_fitted, _lam)),
        n=n,
        _model=res,
        exog_names=exog_names,
        candidates=candidates,
        _index=index,
        _det=fit_.det,
        boxcox=_lam,
        biasadj=bool(biasadj),
        model_info=_model_info,
        n_used=int(fit_.n_eff),
    )
    _result.vcov = _vcov
    # the regressors of the fit, for in-sample predictions (predict)
    setattr(_result, "_exog_fit", exog)
    if omitted_exog:
        # the layout exog= came in, for forecasts on new regressor values
        setattr(_result, "_exog_layout", exog_layout)
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.timeseries.arima",
            params={
                "order": list(order),
                "seasonal_order": (list(seasonal_order) if seasonal_order else None),
                "auto": auto,
                "max_p": max_p,
                "max_q": max_q,
                "max_d": max_d,
                "method": method,
                "trend": trend,
                "period": period,
                "stepwise": stepwise,
                "ic": ic_norm,
                "n_starts": n_starts,
            },
            data=None,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
