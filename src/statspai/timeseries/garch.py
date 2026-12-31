"""GARCH(p,q) volatility models (Bollerslev, 1986).

Maximum-likelihood estimation of conditional variance models:

    r_t = μ + ε_t,   ε_t = σ_t z_t,   z_t ~ N(0,1)
    σ²_t = ω + Σ α_i ε²_{t-i} + Σ β_j σ²_{t-j}

The most common specification is GARCH(1,1) where
    σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}

and α + β < 1 for stationarity.

The mean may carry autoregressive disturbances (``ar=``), the
standardised innovations may be Student t (``dist='t'``), and the variance
may respond asymmetrically to good and bad news (``model='gjr'`` or
``'egarch'``).

This module provides:
- :func:`garch` — fit GARCH(p,q) by MLE (Gaussian or Student t)
- Result with volatility path, standardised residuals, forecast
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import minimize
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _garch_numerics as _gn
from . import _garch_pocket as _gp
from . import _smooth_derivs as _sd
from ._forecast_common import require_time_order


@dataclass
class GARCHResult(ResultProtocolMixin):
    """Fitted GARCH(p,q) model returned by :func:`garch`.

    Holds the conditional-variance parameters, the volatility path, and
    standardised residuals, plus :meth:`forecast` for multi-step variance.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> T = 400
    >>> eps = np.zeros(T)
    >>> s2 = np.ones(T)
    >>> omega, a1, b1 = 0.05, 0.1, 0.85
    >>> for t in range(1, T):
    ...     s2[t] = omega + a1 * eps[t - 1] ** 2 + b1 * s2[t - 1]
    ...     eps[t] = np.sqrt(s2[t]) * rng.standard_normal()
    >>> res = sp.garch(eps, p=1, q=1)
    >>> bool(res.persistence < 1.0)   # alpha + beta < 1 => stationary
    True
    >>> res.forecast(horizon=3).shape
    (3,)
    """

    omega: float
    alpha: np.ndarray  # (q,)
    beta: np.ndarray  # (p,)
    mu: float
    sigma2: np.ndarray  # conditional variance path (T,)
    residuals: np.ndarray  # ε_t = r_t - μ
    std_residuals: np.ndarray  # z_t = ε_t / σ_t
    log_likelihood: float
    aic: float
    bic: float
    n: int
    p: int
    q: int
    coef: Optional[np.ndarray] = None  # parameter vector (param_names order)
    se_vec: Optional[np.ndarray] = None  # asymptotic SEs (same order)
    param_names: Optional[List[str]] = None
    ar: Optional[np.ndarray] = None  # AR coefficients of the disturbance
    disturbances: Optional[np.ndarray] = None  # u_t = y_t - mu
    nu: Optional[float] = None  # degrees of freedom when dist == 't'
    dist: str = "normal"
    model: str = "garch"  # 'garch', 'gjr' or 'egarch'
    gamma: Optional[np.ndarray] = None  # asymmetry terms (gjr, egarch)
    theta: Optional[np.ndarray] = None  # egarch: effect of the signed shock
    # coefficient of the variance in the mean (an array, in the order of
    # ``in_mean_lags``, when there is more than one term)
    archm: Any = None
    in_mean: Optional[str] = None  # 'variance', 'sd' or 'log'
    in_mean_lags: tuple = ()
    # Set by ``sp.garch`` after the fit.
    vce: Optional[str] = None
    presample: Optional[str] = None
    gradient_norm: Optional[float] = None
    #: covariance matrix of ``params`` (labelled by parameter name), of the
    #: kind ``vce`` names; its diagonal is ``std_errors ** 2``. This is what
    #: ``sp.lincom`` / ``sp.nlcom`` / ``sp.test`` read. None when the
    #: information matrix was singular (the standard errors are NaN then).
    vcov: Optional[pd.DataFrame] = None
    #: set when the estimate is on the stationarity boundary
    #: (``'stationarity_boundary'``, ``'persistence'``, ``'se_basis'`` and,
    #: for a boundary fit, the Lagrange ``'multiplier'``); None otherwise.
    diagnostics: Optional[dict] = None
    #: moving-average coefficients of the mean (``ma=``), in the order of
    #: ``ma_lags``
    ma: Optional[np.ndarray] = None
    ma_lags: tuple = ()
    #: power of ``'aparch'`` (1 for ``'tgarch'``); None for other models
    delta: Optional[float] = None
    #: skewness parameter ``xi`` of ``dist='skewt'``
    skew: Optional[float] = None
    #: parameters held at given values (``fixed=``)
    fixed: Optional[dict] = None
    #: small-sample correction applied to the covariance (``ssc=``)
    ssc: Optional[str] = None
    #: names of the regressors of the mean (``exog=``), in ``params`` order
    exog_names: tuple = ()
    #: restrictions imposed on the variance coefficients (``constraints=``)
    constraints: str = "stationary"
    #: regressors of the variance (``variance_exog=``), their coefficients
    #: and how they enter
    variance_exog_names: tuple = ()
    variance_coef: Optional[np.ndarray] = None
    variance_form: Optional[str] = None
    #: the ``linear_constraints=`` imposed
    linear_constraints: tuple = ()

    def _dist_extra(self) -> tuple:
        """Parameters of the innovation distribution, as
        :mod:`statspai.timeseries._garch_dists` takes them."""
        if self.dist in ("t", "t_scale") and self.nu is not None:
            return (float(self.nu),)
        if self.dist == "skewt" and self.nu is not None and self.skew is not None:
            return (float(self.nu), float(self.skew))
        return ()

    # ------------------------------------------------------------------
    # Agent-native accessors (params / std_errors / t / p), so GARCH
    # supports inference like every other estimator. Standard errors come
    # from the inverse observed-information (numerical Hessian) at the MLE.
    # ------------------------------------------------------------------
    @property
    def params(self) -> pd.Series:
        if self.coef is None or self.param_names is None:
            return pd.Series(dtype=float)
        return pd.Series(
            np.asarray(self.coef, float),
            index=list(self.param_names),
        )

    @property
    def std_errors(self) -> pd.Series:
        if self.se_vec is None or self.param_names is None:
            return pd.Series(dtype=float)
        return pd.Series(
            np.asarray(self.se_vec, float),
            index=list(self.param_names),
        )

    @property
    def tvalues(self) -> pd.Series:
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        from .._deferred import stats

        z = (self.params / self.std_errors).to_numpy(float)
        return pd.Series(2.0 * stats.norm.sf(np.abs(z)), index=self.params.index)

    @property
    def persistence(self) -> float:
        """Sum of the coefficients that carry the variance forward:
        ``sum(alpha) + sum(beta)``, plus half the threshold terms for
        ``'gjr'`` (a symmetric innovation is negative half the time);
        ``sum(beta)`` for ``'egarch'``; ``sum alpha_i E(|z| - gamma_i
        z)^delta + sum(beta)`` for ``'aparch'`` / ``'tgarch'`` (the
        coefficient that carries ``sigma^delta`` forward) and ``sum
        alpha_i (1 + theta_i^2) + sum(beta)`` for ``'ngarch'``."""
        if self.model == "egarch":
            return float(self.beta.sum())
        if self.model in ("aparch", "tgarch", "ngarch"):
            from ._garch_ext import persistence_of

            second = self.theta if self.model == "ngarch" else self.gamma
            return persistence_of(
                self.model, self.alpha, second, self.beta,
                float(self.delta or 2.0), self.dist, self._dist_extra(),
            )  # fmt: skip
        if self.dist == "t_scale":
            from ._garch_ext import scale_persistence

            return scale_persistence(
                self.alpha, self.gamma, self.beta, float(self.nu or 0.0)
            )
        half = 0.0 if self.gamma is None else 0.5 * float(np.sum(self.gamma))
        return float(self.alpha.sum() + self.beta.sum() + half)

    def forecast(self, horizon: int = 1, variance_exog: Any = None) -> np.ndarray:
        """Multi-step ahead variance forecast (analytic recursion).

        E[eps^2_{T+h}] = sigma^2_{T+h|T} for h >= 1, so future squared shocks
        are replaced by their forecasts; every ARCH and GARCH lag is used.

        ``variance_exog`` (``horizon`` x k, columns in the order of
        :attr:`variance_exog_names`) holds the future regressors of the
        variance; required when the model was fitted with
        ``variance_exog=``. With ``dist='t_scale'`` the forecast is the
        squared scale; beyond one step it needs ``nu > 2``.
        """
        out = self._forecast_variance(horizon, variance_exog)
        if not np.all(out > 0):
            # possible only without the sign restrictions
            # (constraints='positive_variance')
            raise MethodIncompatibility(
                "forecast: a forecast variance is not positive; the "
                "estimates (fitted with constraints="
                f"{self.constraints!r}) do not keep the variance positive "
                "beyond the sample.",
                recovery_hint="Refit with constraints='stationary'.",
                diagnostics={"forecast": [float(v) for v in out]},
            )
        return out

    def _forecast_variance(self, horizon: int, variance_exog: Any = None) -> np.ndarray:
        om: Any = None
        if self.variance_exog_names or variance_exog is not None:
            from ._garch_restrict import future_omega

            om = future_omega(self, horizon, variance_exog)
        if self.model == "egarch":
            return self._forecast_egarch(horizon, om)
        if self.model in ("aparch", "tgarch", "ngarch"):
            from ._garch_ext import forecast_ext

            return forecast_ext(self, horizon, om)
        factor = 1.0  # E[eps^2] / sigma2
        if self.dist == "t_scale":
            nu = float(self.nu or 0.0)
            if horizon > 1 and nu <= 2.0:
                raise MethodIncompatibility(
                    f"forecast: with nu = {nu:.3f} <= 2 the squared shock has no "
                    "expectation, so only one step ahead is defined.",
                    recovery_hint="Use horizon=1, or simulate the model.",
                )
            factor = nu / (nu - 2.0) if nu > 2.0 else 1.0
        eps = np.asarray(self.residuals, float)
        eps2 = list(eps**2)
        # squared negative shocks; a future one is half the variance for a
        # symmetric innovation
        neg2 = list(np.where(eps < 0, eps**2, 0.0))
        # one threshold term per ARCH lag up to ``threshold`` (<= q); the
        # lags beyond it have none
        gam = np.zeros(self.q)
        if self.gamma is not None:
            g_fit = np.asarray(self.gamma, float)
            gam[: g_fit.size] = g_fit
        s2 = list(np.asarray(self.sigma2, float))
        out = np.empty(horizon)
        for h in range(horizon):
            v = self.omega if om is None else om[h]
            for i in range(self.q):
                v += self.alpha[i] * eps2[-1 - i] + gam[i] * neg2[-1 - i]
            for j in range(self.p):
                v += self.beta[j] * s2[-1 - j]
            out[h] = v
            eps2.append(factor * v)
            neg2.append(0.5 * factor * v)
            s2.append(v)
        return out

    def _forecast_egarch(self, horizon: int, om: Any = None) -> np.ndarray:
        """``exp`` of the forecast of the log variance. Exact one step
        ahead; further out it is the exponential of the expected log
        variance, which is below the expected variance.

        A future shock enters with its expectation: ``E z = 0`` and
        ``gamma_i (E|z| - sqrt(2 / pi))``. The second is zero for normal
        innovations. For Student t innovations scaled to unit variance
        ``E|z| = sqrt((nu - 2) / pi) Gamma((nu - 1) / 2) / Gamma(nu / 2)``
        (the mean absolute value of a t variate times ``sqrt((nu - 2) /
        nu)``), while the recursion still centres ``|z|`` at ``sqrt(2 /
        pi)`` as the likelihood does, so the term stays.
        """
        z = list(np.asarray(self.std_residuals, float))
        ls = list(np.log(np.asarray(self.sigma2, float)))
        th = np.zeros(self.q) if self.theta is None else np.asarray(self.theta)
        ga = np.zeros(self.q) if self.gamma is None else np.asarray(self.gamma)
        kappa = float(np.sqrt(2.0 / np.pi))
        future = 0.0  # E|z| - kappa for a shock not yet observed
        if self.dist == "skewt":
            from ._garch_dists import abs_moment

            future = abs_moment(1.0, "skewt", self._dist_extra()) - kappa
        elif self.dist == "t" and self.nu is not None:
            from scipy.special import gammaln

            nu = float(self.nu)
            future = (
                float(
                    np.sqrt((nu - 2.0) / np.pi)
                    * np.exp(gammaln((nu - 1.0) / 2.0) - gammaln(nu / 2.0))
                )
                - kappa
            )
        n = len(z)
        out = np.empty(horizon)
        for h in range(horizon):
            v = self.omega if om is None else om[h]
            for i in range(self.q):
                idx = n + h - 1 - i
                if idx < n:  # an observed shock
                    v += th[i] * z[idx] + ga[i] * (abs(z[idx]) - kappa)
                elif future != 0.0:  # a future one, at its expectation
                    v += ga[i] * future
            for j in range(self.p):
                v += self.beta[j] * ls[-1 - j]
            ls.append(v)
            out[h] = np.exp(v)
        return out

    def forecast_mean(
        self, horizon: int = 1, exog: Any = None, variance_exog: Any = None
    ) -> np.ndarray:
        """Multi-step forecast of the series: the constant mean plus the
        ARMA forecast of the disturbance (``ar=``, ``ma=``; future
        innovations at zero).

        Parameters
        ----------
        horizon : int, default 1
            Number of periods ahead.
        exog : array-like, optional
            Values of the regressors of the mean over the ``horizon``
            future periods (``horizon`` x k, columns in the order of
            :attr:`exog_names`). Required when the model was fitted with
            ``exog=``, refused otherwise.
        variance_exog : array-like, optional
            Future regressors of the variance, as in :meth:`forecast`; read
            only when the variance enters the mean (``in_mean=``).

        Returns
        -------
        numpy.ndarray
            The ``horizon`` forecasts.
        """
        x_part = np.zeros(horizon)
        if self.exog_names:
            if exog is None:
                raise MethodIncompatibility(
                    "forecast_mean: the mean has regressors "
                    f"{list(self.exog_names)}; their future values are "
                    "needed.",
                    recovery_hint="forecast_mean(h, exog=X_future) with X_future "
                    "of shape (h, k). value_at_risk / expected_shortfall "
                    "do not take them; combine forecast_mean and forecast.",
                )
            X_f = np.asarray(exog, dtype=float)
            if X_f.ndim == 1:
                X_f = X_f.reshape(horizon, -1)
            if X_f.shape != (horizon, len(self.exog_names)) or not np.all(
                np.isfinite(X_f)
            ):
                raise MethodIncompatibility(
                    f"forecast_mean: exog must be a finite ({horizon}, "
                    f"{len(self.exog_names)}) array; got shape {X_f.shape}."
                )
            x_part = X_f @ self.params[list(self.exog_names)].to_numpy(float)
        elif exog is not None:
            raise MethodIncompatibility(
                "forecast_mean: the model has no regressors (exog=)."
            )
        rho = np.zeros(0) if self.ar is None else np.asarray(self.ar, float)
        source = self.residuals if self.disturbances is None else self.disturbances
        u = list(np.asarray(source, float))
        theta_ma = self._ma_polynomial()
        innov = list(np.asarray(self.residuals, float))
        out = np.empty(horizon)
        premium = np.zeros(horizon)
        if self.archm is not None:
            # g(sigma2) at the dates the mean needs: observed variances,
            # then their forecasts (exact one step ahead; further out g of
            # the forecast variance stands in for the forecast of g)
            psi = np.atleast_1d(np.asarray(self.archm, float))
            path = np.concatenate(
                [np.asarray(self.sigma2, float), self.forecast(horizon, variance_exog)]
            )
            g = {"sd": np.sqrt, "log": np.log}.get(self.in_mean or "", lambda v: v)
            n = len(self.sigma2)
            for h in range(horizon):
                for coef, lag in zip(psi, self.in_mean_lags or (0,)):
                    premium[h] += coef * float(g(path[n + h - lag]))
        for h in range(horizon):
            nxt = float(sum(rho[k] * u[-1 - k] for k in range(rho.size)))
            nxt += float(sum(theta_ma[k] * innov[-1 - k] for k in range(theta_ma.size)))
            u.append(nxt)
            innov.append(0.0)
            out[h] = self.mu + x_part[h] + premium[h] + nxt
        return out

    def _ma_polynomial(self) -> np.ndarray:
        """Moving-average coefficients by lag (zeros at the lags not in
        the model); empty without ``ma=``."""
        if self.ma is None or not self.ma_lags:
            return np.zeros(0)
        out = np.zeros(max(self.ma_lags))
        for lag, coef in zip(self.ma_lags, np.asarray(self.ma, float)):
            out[lag - 1] = coef
        return out

    def _horizon_moments(
        self, alpha: float, horizon: int, who: str, variance_exog: Any = None
    ) -> tuple:
        """Mean and standard deviation of the sum of the next ``horizon``
        observations, after checking the arguments."""
        if not 0.0 < alpha < 1.0:
            raise MethodIncompatibility(f"{who}: alpha must be in (0, 1).")
        if (
            isinstance(horizon, bool)
            or not isinstance(horizon, (int, np.integer))
            or horizon < 1
        ):
            raise MethodIncompatibility(
                f"{who}: horizon={horizon!r} must be a positive integer.",
                recovery_hint="horizon=1 is the next observation; horizon=h "
                "the sum of the next h (an h-period return).",
            )
        h = int(horizon)
        means = self.forecast_mean(h, variance_exog=variance_exog)
        variances = self.forecast(h, variance_exog)
        if h == 1:
            return float(means[0]), float(np.sqrt(variances[0]))
        rho = np.zeros(0) if self.ar is None else np.asarray(self.ar, float)
        var_sum = _gn.sum_forecast_variance(
            rho, np.asarray(variances, float), self._ma_polynomial()
        )
        return float(np.sum(means)), float(np.sqrt(var_sum))

    def value_at_risk(
        self, alpha: float = 0.01, horizon: int = 1, variance_exog: Any = None
    ) -> float:
        """Value at risk: the ``alpha`` quantile of the forecast
        distribution of the next observation, or of the sum of the next
        ``horizon`` observations.

        Parameters
        ----------
        alpha : float, default 0.01
            Probability of the quantile, in (0, 1). For returns use a small
            ``alpha`` (the lower tail); for a loss series a large one
            (``0.99``), as in Tsay's ``RMeasure``.
        horizon : int, default 1
            Number of periods summed (an ``horizon``-period log return).
        variance_exog : array-like, optional
            Future regressors of the variance, as in :meth:`forecast`.

        Returns
        -------
        float
            ``m + s * q_alpha`` with ``q_alpha`` the quantile of the
            standardised innovation (standard normal, or Student t scaled
            to unit variance), ``m`` the forecast mean and ``s`` the
            forecast standard deviation. A value below it (for ``alpha <
            0.5``) has probability ``alpha`` under the fitted model.

        Notes
        -----
        For ``horizon > 1``, ``m`` is the sum of the mean forecasts and
        ``s**2`` the forecast variance of the sum: ``sum_j (sum_{k=0}^{h-j}
        psi_k)^2 sigma2_{T+j}`` with ``psi`` the moving-average weights of
        the AR disturbance (the sum of the variance forecasts when there
        is no ``ar=``). The sum is taken to have the innovation's
        distribution, the usual approximation (the sum of GARCH shocks is
        not exactly normal or t).
        """
        m, s = self._horizon_moments(alpha, horizon, "value_at_risk", variance_exog)
        if self.dist in ("skewt", "t_scale"):
            from ._garch_dists import quantile

            return float(m + s * quantile(alpha, self.dist, self._dist_extra()))
        nu = float(self.nu) if self.dist == "t" and self.nu is not None else None
        return _gn.tail_measures(m, s, alpha, nu)[0]

    def expected_shortfall(
        self, alpha: float = 0.01, horizon: int = 1, variance_exog: Any = None
    ) -> float:
        """Expected shortfall: the mean of the forecast distribution beyond
        :meth:`value_at_risk` at the same ``alpha`` and ``horizon``.

        Parameters
        ----------
        alpha : float, default 0.01
            Probability of the quantile, in (0, 1) and not 0.5. Below 0.5
            the shortfall is the mean of the lower tail ``E[X | X <=
            VaR]`` (returns); above 0.5 of the upper tail ``E[X | X >=
            VaR]`` (a loss series, Tsay's ``RMeasure``).
        horizon : int, default 1
            Number of periods summed.
        variance_exog : array-like, optional
            Future regressors of the variance, as in :meth:`forecast`.

        Returns
        -------
        float
            ``m - s * phi(z) / alpha`` for normal innovations; for Student
            t scaled to unit variance ``m - s * c * f(t) / alpha * (nu +
            t^2) / (nu - 1)`` with ``t`` the t quantile, ``f`` its density
            and ``c = sqrt((nu - 2) / nu)`` (signs flipped for the upper
            tail). ``m`` and ``s`` as in :meth:`value_at_risk`.
        """
        if alpha == 0.5:
            raise MethodIncompatibility(
                "expected_shortfall: alpha=0.5 names no tail.",
                recovery_hint="Use a small alpha (lower tail) or a large one "
                "(upper tail).",
            )
        m, s = self._horizon_moments(
            alpha, horizon, "expected_shortfall", variance_exog
        )
        if self.dist in ("skewt", "t_scale"):
            from ._garch_dists import tail_mean

            return float(m + s * tail_mean(alpha, self.dist, self._dist_extra()))
        nu = float(self.nu) if self.dist == "t" and self.nu is not None else None
        return _gn.tail_measures(m, s, alpha, nu)[1]

    def normality_test(self) -> dict:
        """Jarque-Bera test that the standardised residuals are normal.

        Returns
        -------
        dict
            ``statistic`` (``n / 6 * (S^2 + (K - 3)^2 / 4)`` with the
            moment skewness ``S`` and kurtosis ``K`` of
            :attr:`std_residuals`), ``pvalue`` (chi-squared, 2 degrees of
            freedom), ``df``, ``skewness``, ``kurtosis`` and ``n``. The
            same statistic as R's ``tseries::jarque.bera.test``.

        Notes
        -----
        With ``dist='normal'`` a rejection says the normal likelihood is
        misspecified (the estimates remain quasi-maximum likelihood; use
        ``vce='robust'``) or that ``dist='t'`` may fit better. With
        ``dist='t'`` the residuals are not expected to be normal, and the
        test measures their departure from it rather than checking the
        model.
        """
        z = np.asarray(self.std_residuals, float)
        z = z[np.isfinite(z)]
        if z.size < 3:
            raise DataInsufficient(
                "normality_test: fewer than three finite standardised residuals."
            )
        return _gn.jarque_bera(z)

    def summary(self) -> str:
        label = {
            "garch": "GARCH",
            "gjr": "GJR-GARCH",
            "egarch": "EGARCH",
            "igarch": "IGARCH",
            "aparch": "APARCH",
            "tgarch": "TGARCH (Zakoian)",
            "ngarch": "NGARCH",
        }
        head = f"{label.get(self.model, 'GARCH')}({self.p},{self.q})"
        n_ar = 0 if self.ar is None else int(np.size(self.ar))
        n_ma = len(self.ma_lags)
        if n_ar and n_ma:
            head = f"ARMA({n_ar},{n_ma})-" + head
        elif n_ar:
            head = f"AR({n_ar})-" + head
        elif n_ma:
            head = f"MA({n_ma})-" + head
        if self.archm is not None:
            head += " in mean"
        if self.dist == "t":
            head += ", Student t innovations"
        elif self.dist == "skewt":
            head += ", skewed Student t innovations"
        elif self.dist == "t_scale":
            head += ", unscaled Student t innovations"
        lines = [
            head,
            "-" * 40,
            f"n              : {self.n}",
            f"Log-Lik        : {self.log_likelihood:.4f}",
            f"AIC            : {self.aic:.4f}",
            f"BIC            : {self.bic:.4f}",
            f"Persistence    : {self.persistence:.4f}",
        ]
        if self.variance_exog_names or self.linear_constraints:
            from ._garch_restrict import describe

            lines += [f"{k} : {v}" for k, v in describe(self).items()]
        lines += [
            "",
            "Parameters:",
        ]
        if self.param_names is not None and self.se_vec is not None:
            pr, se = self.params, self.std_errors
            tv, pv = self.tvalues, self.pvalues
            lines.append(
                f"  {'':<10s}{'coef':>11s}{'std err':>11s}" f"{'z':>9s}{'P>|z|':>9s}"
            )
            for nm in self.param_names:
                lines.append(
                    f"  {nm:<10s}{pr[nm]:11.6f}{se[nm]:11.6f}"
                    f"{tv[nm]:9.3f}{pv[nm]:9.4f}"
                )
        else:
            lines.append(f"  mu    = {self.mu: .6f}")
            lines.append(f"  omega = {self.omega: .6f}")
            for i, a in enumerate(self.alpha):
                lines.append(f"  alpha[{i + 1}] = {a: .6f}")
            for j, b in enumerate(self.beta):
                lines.append(f"  beta[{j + 1}] = {b: .6f}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _garch_filter(
    theta: np.ndarray,
    y: np.ndarray,
    p: int,
    q: int,
    mean: bool,
    presample: str,
    want_grad: bool = False,
) -> Any:
    """Conditional variances, log-likelihood contributions and scores.

    theta = (mu?, omega, alpha_1..alpha_q, beta_1..beta_p). Pre-sample
    values ``m = mean(eps**2)`` (evaluated at the current mu):

    * ``'stata'``: eps**2 and sigma**2 at t < 0 equal ``m``; the recursion
      runs from the first observation (Stata ``arch``, default ``arch0(xb)``).
    * ``'rugarch'``: sigma**2_t = m for t < max(p, q); the recursion starts
      at t = max(p, q) (``rugarch::ugarchfit`` sGARCH, default recursion
      init over the whole sample).

    Returns (sigma2, eps, ll_t, scores) with ``scores`` the T x K matrix of
    per-observation log-likelihood derivatives (None unless want_grad).
    """
    j0 = int(mean)
    alpha = np.ascontiguousarray(theta[j0 + 1 : j0 + 1 + q], dtype=float)
    beta = np.ascontiguousarray(theta[j0 + 1 + q : j0 + 1 + q + p], dtype=float)
    r0 = max(p, q) if presample == "rugarch" else 0
    eps = np.ascontiguousarray(y - (float(theta[0]) if mean else 0.0), dtype=float)
    e2 = eps * eps
    m = float(e2.mean())
    dm0 = -2.0 * float(eps.mean()) if mean else 0.0
    s2, ds2 = _filter_kernel()(
        eps, m, dm0, float(theta[j0]), alpha, beta, bool(mean), int(r0),
        bool(want_grad),
    )  # fmt: skip
    # an explosive trial point overflows; the caller rejects it
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ll_t = -0.5 * (np.log(2 * np.pi) + np.log(s2) + e2 / s2)
        scores = None
        if want_grad:
            scores = (-0.5 * (1.0 / s2 - e2 / s2**2))[:, None] * ds2
            if mean:
                scores[:, 0] += eps / s2
    return s2, eps, ll_t, scores


def _filter_loop(
    eps: np.ndarray,
    m: float,
    dm0: float,
    omega: float,
    alpha: np.ndarray,
    beta: np.ndarray,
    mean: bool,
    r0: int,
    want_grad: bool,
) -> tuple:
    """The GARCH(p,q) recursion of :func:`_garch_filter` (``eps = y -
    mu``, pre-sample value ``m`` with derivative ``dm0`` in ``mu``) and,
    when ``want_grad``, the derivatives of every variance with respect to
    ``(mu?, omega, alpha, beta)`` (a T x K matrix; 0 x K otherwise)."""
    T = eps.shape[0]
    q = alpha.shape[0]
    p = beta.shape[0]
    j0 = 1 if mean else 0
    K = j0 + 1 + q + p
    dm = np.zeros(K)
    if mean:
        dm[0] = dm0
    s2 = np.empty(T)
    ds2 = np.zeros((T if want_grad else 0, K))
    g = np.zeros(K)
    for t in range(T):
        if t < r0:
            s2[t] = m
            if want_grad:
                ds2[t, :] = dm
            continue
        v = omega
        if want_grad:
            g[:] = 0.0
            g[j0] = 1.0
        for i in range(q):
            s = t - 1 - i
            if s >= 0:
                val = eps[s] * eps[s]
                v += alpha[i] * val
                if want_grad:
                    g[j0 + 1 + i] += val
                    if mean:
                        g[0] += alpha[i] * (-2.0 * eps[s])
            else:
                v += alpha[i] * m
                if want_grad:
                    g[j0 + 1 + i] += m
                    for k in range(K):
                        g[k] += alpha[i] * dm[k]
        for j in range(p):
            s = t - 1 - j
            if s >= 0:
                v += beta[j] * s2[s]
                if want_grad:
                    g[j0 + 1 + q + j] += s2[s]
                    for k in range(K):
                        g[k] += beta[j] * ds2[s, k]
            else:
                v += beta[j] * m
                if want_grad:
                    g[j0 + 1 + q + j] += m
                    for k in range(K):
                        g[k] += beta[j] * dm[k]
        s2[t] = v
        if want_grad:
            ds2[t, :] = g
    return s2, ds2


def _variance_path(
    omega: float,
    alpha: np.ndarray,
    beta: np.ndarray,
    e2: np.ndarray,
    presample: str,
    gamma: Optional[np.ndarray] = None,
    neg2: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Conditional variances by linear filtering; the same recursion and
    pre-sample rules as :func:`_garch_filter`, without the Python loop.

    ``gamma`` and ``neg2`` add ``sum gamma_i neg2_{t-i}`` (threshold terms
    on the squared negative shocks, zero before the sample)."""
    from scipy.signal import lfilter, lfiltic

    T = e2.shape[0]
    q, p = alpha.shape[0], beta.shape[0]
    m = float(e2.mean())
    c = np.full(T, omega)
    if q:
        ext = np.concatenate([np.full(q, m), e2])
        kernel = np.concatenate([[0.0], alpha])
        c = c + np.convolve(ext, kernel)[q : q + T]
        if gamma is not None and neg2 is not None:
            ext_n = np.concatenate([np.zeros(q), neg2])
            kernel_n = np.concatenate([[0.0], gamma])
            c = c + np.convolve(ext_n, kernel_n)[q : q + T]
    r0 = max(p, q) if presample == "rugarch" else 0
    if p == 0:
        s2 = c.copy()
        s2[:r0] = m
        return s2
    a = np.concatenate([[1.0], -beta])
    zi = lfiltic([1.0], a, y=np.full(p, m))
    s2 = np.empty(T)
    s2[:r0] = m
    s2[r0:] = lfilter([1.0], a, c[r0:], zi=zi)[0]
    return s2


def _egarch_loop(
    eps: np.ndarray,
    omega: float,
    th: np.ndarray,
    ga: np.ndarray,
    beta: np.ndarray,
    log_m: float,
    kappa: float,
    signs: np.ndarray,
) -> np.ndarray:
    """Log variances of an EGARCH model. Pre-sample log variances equal
    ``log_m`` and pre-sample shocks contribute nothing. ``signs``: the signs
    of the shocks held fixed, or an empty array to take them from ``eps``."""
    n = eps.shape[0]
    q = th.shape[0]
    p = beta.shape[0]
    ls = np.empty(n)
    z = np.empty(n)
    for t in range(n):
        v = omega
        for i in range(q):
            k = t - 1 - i
            if k >= 0:
                size = abs(z[k]) if signs.shape[0] == 0 else signs[k] * z[k]
                v += th[i] * z[k] + ga[i] * (size - kappa)
        for j in range(p):
            k = t - 1 - j
            v += beta[j] * (ls[k] if k >= 0 else log_m)
        if v > 700.0:
            v = 700.0
        elif v < -700.0:
            v = -700.0
        ls[t] = v
        z[t] = eps[t] / np.exp(0.5 * v)
    return ls


def _inmean_loop(
    w: np.ndarray,
    rho: np.ndarray,
    psi: np.ndarray,
    psi_lags: np.ndarray,
    transform: int,
    omega: float,
    alpha: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    m: float,
    code: int,
    kappa: float,
    signs: np.ndarray,
) -> tuple:
    """Variances and innovations when the variance enters the mean.

    ``w = y - mu``; the disturbance is ``u_t = w_t - sum_k psi_k
    g(sigma2_{t - lag_k})`` (``transform`` 0: ``g`` the identity, 1: the
    square root, 2: the logarithm; a variance before the sample is ``m``)
    and the innovation ``eps_t = u_t - sum rho_k u_{t-k}``, so the variance
    at ``t`` must be known before the innovation at ``t``: a sequential
    recursion. ``code`` 0: GARCH, 1: threshold terms ``gamma`` on squared
    negative shocks, 2: EGARCH (``alpha`` on the signed standardised
    shock, ``gamma`` on its magnitude). Pre-sample squared shocks and
    variances equal ``m``; pre-sample threshold and EGARCH shock terms are
    zero, pre-sample disturbances are zero. ``signs`` as in
    :func:`_egarch_loop`.
    """
    n = w.shape[0]
    q = alpha.shape[0]
    g = gamma.shape[0]
    p = beta.shape[0]
    k_ar = rho.shape[0]
    s2 = np.empty(n)
    eps = np.empty(n)
    u = np.empty(n)
    log_m = np.log(m)
    for t in range(n):
        v = omega
        if code == 2:
            for i in range(q):
                k = t - 1 - i
                if k >= 0:
                    z = eps[k] / np.sqrt(s2[k])
                    size = abs(z) if signs.shape[0] == 0 else signs[k] * z
                    v += alpha[i] * z + gamma[i] * (size - kappa)
            for j in range(p):
                k = t - 1 - j
                v += beta[j] * (np.log(s2[k]) if k >= 0 else log_m)
            if v > 700.0:
                v = 700.0
            elif v < -700.0:
                v = -700.0
            v = np.exp(v)
        else:
            for i in range(q):
                k = t - 1 - i
                v += alpha[i] * (eps[k] * eps[k] if k >= 0 else m)
            for i in range(g):
                k = t - 1 - i
                if k >= 0:
                    side = eps[k] if signs.shape[0] == 0 else signs[k]
                    if side < 0.0:
                        v += gamma[i] * eps[k] * eps[k]
            for j in range(p):
                k = t - 1 - j
                v += beta[j] * (s2[k] if k >= 0 else m)
        s2[t] = v
        prem = 0.0
        for k in range(psi.shape[0]):
            idx = t - psi_lags[k]
            val = s2[idx] if idx >= 0 else m
            if transform == 1:
                val = np.sqrt(val)
            elif transform == 2:
                val = np.log(val)
            prem += psi[k] * val
        u[t] = w[t] - prem
        e = u[t]
        for k in range(k_ar):
            if t - 1 - k >= 0:
                e -= rho[k] * u[t - 1 - k]
        eps[t] = e
    return s2, eps, u


_COMPILED: dict = {}


def _egarch_kernel() -> Any:
    """:func:`_egarch_loop`, compiled by numba on first use when numba is
    installed (it is imported here so that ``import statspai`` stays
    light)."""
    if "egarch" not in _COMPILED:
        try:
            from numba import njit  # type: ignore[import-untyped]

            _COMPILED["egarch"] = njit(cache=True)(_egarch_loop)
        except ImportError:  # pragma: no cover - numba is a core dependency
            _COMPILED["egarch"] = _egarch_loop
    return _COMPILED["egarch"]


def _filter_kernel() -> Any:
    """:func:`_filter_loop`, compiled by numba on first use."""
    if "garch" not in _COMPILED:
        try:
            from numba import njit  # type: ignore[import-untyped]

            _COMPILED["garch"] = njit(cache=True)(_filter_loop)
        except ImportError:  # pragma: no cover - numba is a core dependency
            _COMPILED["garch"] = _filter_loop
    return _COMPILED["garch"]


def _inmean_kernel() -> Any:
    """:func:`_inmean_loop`, compiled by numba on first use."""
    if "inmean" not in _COMPILED:
        try:
            from numba import njit  # type: ignore[import-untyped]

            _COMPILED["inmean"] = njit(cache=True)(_inmean_loop)
        except ImportError:  # pragma: no cover - numba is a core dependency
            _COMPILED["inmean"] = _inmean_loop
    return _COMPILED["inmean"]


def _general_filter(
    theta: np.ndarray,
    y: np.ndarray,
    p: int,
    q: int,
    mean: bool,
    n_ar: int,
    dist: str,
    presample: str,
    model: str = "garch",
    n_g: Optional[int] = None,
    in_mean: Any = False,
    m_fixed: Optional[float] = None,
    signs: Optional[np.ndarray] = None,
) -> Any:
    """Variances, innovations, disturbances and log-likelihood terms of the
    model with AR(``n_ar``) disturbances and normal or Student t errors.

    theta = (mu?, psi_1..psi_m?, rho_1..rho_k, omega, alpha_1..alpha_q,
    [gamma_1..gamma_g], beta_1..beta_p, nu?); for ``'egarch'`` the
    ``alpha`` block holds the coefficients of the signed shock. The
    disturbance ``u_t = y_t - mu - sum_k psi_k g(sigma2_{t - lag_k})``
    follows ``u_t = sum rho_k u_{t-k} + eps_t`` with pre-sample ``u`` equal
    to 0. ``signs`` holds the sign of each shock where the variance has a
    kink or a jump of its slope at zero (``'gjr'``, ``'egarch'``).
    """
    from scipy.signal import lfilter
    from scipy.special import gammaln

    fixed_signs = np.zeros(0) if signs is None else np.asarray(signs, dtype=float)
    j = int(mean)
    mu = float(theta[0]) if mean else 0.0
    # in_mean: False, or (transform code, lags of the variance in the mean)
    if in_mean is True:  # the current variance, untransformed
        in_mean = (0, (0,))
    transform, mean_lags = in_mean if in_mean else (0, ())
    n_psi = len(mean_lags)
    psi = np.ascontiguousarray(theta[j : j + n_psi], dtype=float)
    j += n_psi
    rho = theta[j : j + n_ar]
    j += n_ar
    omega = float(theta[j])
    alpha = theta[j + 1 : j + 1 + q]
    g = (q if model != "garch" else 0) if n_g is None else n_g
    gamma = theta[j + 1 + q : j + 1 + q + g]
    beta = theta[j + 1 + q + g : j + 1 + q + g + p]
    if in_mean:
        # The pre-sample value is the mean squared innovation of the model
        # itself, which depends on the variances it starts: a fixed point,
        # reached by iteration (the map is a contraction for the small
        # psi of practice; it stops after 200 rounds regardless).
        w = np.ascontiguousarray(y - mu, dtype=float)
        code = {"garch": 0, "gjr": 1, "egarch": 2}[model]
        args = (
            np.ascontiguousarray(rho, dtype=float),
            psi,
            np.asarray(mean_lags, dtype=np.int64),
            int(transform),
            omega,
            np.ascontiguousarray(alpha, dtype=float),
            np.ascontiguousarray(gamma, dtype=float),
            np.ascontiguousarray(beta, dtype=float),
        )
        kernel = _inmean_kernel()
        kappa = float(np.sqrt(2.0 / np.pi))
        m = float(np.mean(w * w)) if m_fixed is None else float(m_fixed)
        s2 = eps = u = w
        for _ in range(200 if m_fixed is None else 1):
            if not (np.isfinite(m) and m > 0):
                break
            s2, eps, u = kernel(w, *args, m, code, kappa, fixed_signs)
            with np.errstate(over="ignore", invalid="ignore"):
                # an explosive trial point; the caller rejects it
                m_new = float(np.mean(eps * eps))
            done = abs(m_new - m) <= 1e-13 * abs(m)
            if m_fixed is None:
                m = m_new
            if done:
                break
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            e2 = eps * eps
            if dist == "t":
                nu = float(theta[-1])
                ll_t = (
                    gammaln((nu + 1.0) / 2.0)
                    - gammaln(nu / 2.0)
                    - 0.5 * np.log(np.pi * (nu - 2.0))
                    - 0.5 * np.log(s2)
                    - 0.5 * (nu + 1.0) * np.log1p(e2 / ((nu - 2.0) * s2))
                )
            else:
                ll_t = -0.5 * (np.log(2 * np.pi) + np.log(s2) + e2 / s2)
        return s2, eps, u, ll_t
    u = y - mu
    eps = lfilter(np.concatenate([[1.0], -rho]), [1.0], u) if n_ar else u
    with np.errstate(over="ignore"):
        e2 = eps * eps
    if model == "egarch":
        log_m = float(np.log(e2.mean()))
        ls = _egarch_kernel()(
            np.ascontiguousarray(eps, dtype=float),
            omega,
            np.ascontiguousarray(alpha, dtype=float),
            np.ascontiguousarray(gamma, dtype=float),
            np.ascontiguousarray(beta, dtype=float),
            log_m,
            float(np.sqrt(2.0 / np.pi)),
            fixed_signs,
        )
        s2 = np.exp(ls)
    elif model == "gjr":
        # the threshold term is one more "news" series; before the sample
        # it is zero (Stata's tarch, written on positive shocks, starts
        # from the full pre-sample value, which is the same thing)
        neg2 = np.where((eps if signs is None else fixed_signs) < 0, e2, 0.0)
        s2 = _variance_path(omega, alpha, beta, e2, presample, gamma, neg2)
    else:
        s2 = _variance_path(omega, alpha, beta, e2, presample)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if dist == "t":
            nu = float(theta[-1])
            ll_t = (
                gammaln((nu + 1.0) / 2.0)
                - gammaln(nu / 2.0)
                - 0.5 * np.log(np.pi * (nu - 2.0))
                - 0.5 * np.log(s2)
                - 0.5 * (nu + 1.0) * np.log1p(e2 / ((nu - 2.0) * s2))
            )
        else:
            ll_t = -0.5 * (np.log(2 * np.pi) + np.log(s2) + e2 / s2)
    return s2, eps, u, ll_t


def _series_argument(y: object, data: Optional[pd.DataFrame], who: str) -> np.ndarray:
    """``y`` as a float vector; a column of ``data`` when one is given, with
    the missing values at either end trimmed."""
    if data is None:
        if isinstance(y, str):
            raise MethodIncompatibility(
                f"{who}: y={y!r} names a column; pass data= as well.",
                recovery_hint=f"sp.{who}({y!r}, data=df) or sp.{who}(df[{y!r}]).",
            )
        if isinstance(y, (pd.Series, pd.DataFrame)):
            require_time_order(y.index, fn=who)
        arr = np.asarray(y, dtype=float)
        if arr.ndim > 1 and not (arr.ndim == 2 and arr.shape[1] == 1):
            raise MethodIncompatibility(
                f"{who}: y has shape {arr.shape}; one series is needed.",
                recovery_hint="Pass a single column.",
                diagnostics={"shape": list(arr.shape)},
            )
        return arr.ravel()
    if not isinstance(y, str) or y not in data.columns:
        raise MethodIncompatibility(
            f"{who}: with data=, y must be the name of one of its columns.",
            recovery_hint="Check the column name.",
            diagnostics={"columns": [str(c) for c in data.columns][:20]},
        )
    require_time_order(data.index, fn=who)
    values = data[y].to_numpy(dtype=float)
    keep = np.flatnonzero(~np.isnan(values))
    if keep.size == 0:
        raise MethodIncompatibility(
            f"{who}: column {y!r} has no non-missing values.",
            recovery_hint="Check the column.",
        )
    return np.asarray(values[keep[0] : keep[-1] + 1], dtype=float)


_MEAN_SPELLINGS = {
    "constant": True,
    "const": True,
    "zero": False,
    "none": False,
    "noconstant": False,
}


def _mean_flag(mean: object, who: str) -> bool:
    """``mean=`` as a bool: True / False (or 1 / 0), or one of the
    spellings ``'constant'`` / ``'zero'`` (``'const'``, ``'none'``,
    ``'noconstant'``)."""
    if isinstance(mean, (bool, np.bool_)):
        return bool(mean)
    if isinstance(mean, (int, np.integer)) and int(mean) in (0, 1):
        return bool(mean)
    if isinstance(mean, str) and mean.strip().lower() in _MEAN_SPELLINGS:
        return _MEAN_SPELLINGS[mean.strip().lower()]
    raise MethodIncompatibility(
        f"{who}: mean={mean!r} is not one of True, False, 'constant' or " "'zero'.",
        recovery_hint="mean=True (or 'constant') estimates a constant mean, "
        "mean=False (or 'zero') fixes it at zero; autoregressive terms go "
        "in ar=.",
        diagnostics={"allowed": [True, False] + sorted(_MEAN_SPELLINGS)},
    )


@records_call("garch")
def garch(
    y: object,
    p: int = 1,
    q: int = 1,
    mean: bool = True,
    presample: str = "stata",
    vce: str = "oim",
    *,
    ar: int = 0,
    dist: str = "normal",
    model: str = "garch",
    threshold: Optional[int] = None,
    in_mean: Any = False,
    in_mean_lags: Any = 0,
    data: Optional[pd.DataFrame] = None,
    ma: Any = 0,
    fixed: Optional[dict] = None,
    ssc: Optional[str] = None,
    exog: Any = None,
    constraints: Literal["stationary", "positive_variance"] = "stationary",
    variance_exog: Any = None,
    variance_form: Literal["multiplicative", "additive"] = "multiplicative",
    linear_constraints: Any = None,
    hessian: Literal["auto", "exact", "numeric"] = "auto",
) -> GARCHResult:
    """Fit GARCH(p,q) by conditional maximum likelihood.

    Parameters
    ----------
    y : array-like or str
        Return series (or log-return, etc.); a column name when ``data`` is
        given.
    data : pandas.DataFrame, optional
        Frame holding the column ``y``, in time order. Leading and trailing
        missing values (the first row of a differenced series) are dropped.
    p : int, default 1
        Number of GARCH (lagged σ²) terms (Stata ``garch(p)``).
    q : int, default 1
        Number of ARCH (lagged ε²) terms (Stata ``arch(q)``).
    mean : bool or {'constant', 'zero'}, default True
        Estimate a constant mean μ (``True`` or ``'constant'``); if
        ``False`` (or ``'zero'``), μ = 0. ``'const'``, ``'none'`` and
        ``'noconstant'`` are accepted too. Autoregressive terms go in
        ``ar=``.
    presample : {'stata', 'rugarch', 'conditional'}, default 'stata'
        How the recursion is started; both use ``m = mean(ε²)`` at the
        current μ. ``'stata'``: pre-sample ε² and σ² equal ``m`` and every
        observation's σ² follows the recursion (Stata ``arch``, default
        ``arch0(xb)``). ``'rugarch'``: σ²_t = ``m`` for the first
        ``max(p, q)`` observations (``rugarch::ugarchfit``, sGARCH; for
        ``'aparch'`` / ``'tgarch'`` ``sigma^delta = mean(|eps|^delta)``
        there, as rugarch's apARCH / fGARCH). Not defined for ``'gjr'`` and
        ``'egarch'``. The log-likelihood sums over all observations in
        both cases. ``'conditional'``: the recursion starts as with
        ``'stata'`` and the first ``max(p, q)`` observations are left out
        of the likelihood (Stata's ``condobs()``), so that an ARCH(q)
        likelihood conditions on observed shocks only; ``n`` counts the
        rest.
    vce : {'oim', 'opg', 'robust'}, default 'oim'
        Covariance of the estimates: inverse observed information (Hessian
        of the log-likelihood, by central differences of the analytic
        score), outer product of the scores (``'opg'``; what Stata's
        ``arch`` reports unless ``vce(oim)`` is given, so pass
        ``vce='opg'`` to compare with its default output), or
        the Bollerslev-Wooldridge sandwich ``H^{-1} (S'S) H^{-1}`` (Stata
        multiplies it by ``N / (N - 1)``, see ``ssc``). rugarch's printed
        robust standard errors replace ``S'S`` by a Newey-West sum with
        ``floor(1.2 T^(1/3))`` lags, so they differ from these by several
        percent; the sandwich of its scores and Hessian agrees.
    ar : int, default 0
        Autoregressive terms of the mean equation, written as AR
        disturbances: ``y_t = mu + u_t``, ``u_t = sum_k rho_k u_{t-k} +
        eps_t`` (Stata ``arch y, ar(1/k)``; ``rugarch`` ``armaOrder =
        c(k, 0)``). Pre-sample disturbances are zero, so every observation
        enters the likelihood.
    dist : {'normal', 't', 'skewt', 't_scale'}, default 'normal'
        Distribution of the standardised innovation ``z_t``. ``'t'`` is
        Student t scaled to unit variance, with the degrees of freedom
        ``nu > 2`` estimated (Stata ``distribution(t)``, ``rugarch``
        ``'std'``). Stata reports ``ln(nu - 2)``; ``nu`` itself is the
        parameter here. ``'skewt'`` is the Fernandez-Steel skewed t
        rescaled to mean zero and unit variance, with ``nu`` and the
        skewness ``skew`` (``xi > 0``; 1 is symmetric, above 1 skews to
        the right) estimated: fGarch and rugarch ``'sstd'``. Stata has no
        skewed t. ``'t_scale'`` (``'garch'`` and ``'gjr'`` only) leaves the
        t unstandardised, ``eps_t = sqrt(h_t) t_nu``: ``h_t`` is the
        squared scale, not the variance, and any ``nu > 0`` is allowed,
        ``nu <= 2`` (infinite variance) included. ``sigma2`` and
        :meth:`GARCHResult.forecast` are then squared scales, and the
        persistence of the variance is infinite for ``nu <= 2``.
    model : {'garch', 'gjr', 'egarch', 'igarch', 'aparch', 'tgarch', \
'ngarch'}, default 'garch'
        The variance equation.

        ``'gjr'`` (threshold GARCH of Glosten, Jagannathan and Runkle):
        ``sigma2_t = omega + sum_i (alpha_i + gamma_i 1[eps_{t-i} < 0])
        eps2_{t-i} + sum_j beta_j sigma2_{t-j}``. ``gamma > 0`` is the
        leverage effect: bad news raises the variance more than good news.
        Stata's ``arch, arch() tarch() garch()`` writes the threshold term
        on positive shocks, so ``gamma = -tarch`` and ``alpha = arch +
        tarch``; the likelihood is the same.

        ``'egarch'`` (Nelson's exponential GARCH): ``ln sigma2_t = omega +
        sum_i [theta_i z_{t-i} + gamma_i (|z_{t-i}| - sqrt(2 / pi))] +
        sum_j beta_j ln sigma2_{t-j}`` with ``z = eps / sigma``.
        ``theta < 0`` is the leverage effect. Stata's ``earch()`` is
        ``theta`` and its ``earch_a`` is ``gamma``; ``q`` counts the shock
        lags and ``p`` the lagged log variances.

        ``'igarch'`` (integrated GARCH): ``'garch'`` with ``sum(alpha) +
        sum(beta) = 1`` imposed; the last ``beta`` is solved from the
        others and its standard error follows from theirs (rugarch
        ``iGARCH``; Stata ``arch`` with ``constraint`` ``[ARCH]L.arch +
        [ARCH]L.garch = 1``). RiskMetrics is ``model='igarch',
        mean=False, fixed={'omega': 0}`` (Tsay's ``RMfit``).

        ``'aparch'`` (asymmetric power ARCH of Ding, Granger and Engle):
        ``sigma_t^delta = omega + sum_i alpha_i (|eps_{t-i}| - gamma_i
        eps_{t-i})^delta + sum_j beta_j sigma_{t-j}^delta`` with ``|gamma|
        < 1`` and the power ``delta > 0`` estimated (rugarch ``apARCH``,
        fGarch ``aparch``). Stata's ``aparch()`` writes ``|eps| + gamma
        eps``, so its ``aparch_e`` is ``-gamma``.

        ``'tgarch'`` (Zakoian's threshold GARCH, in the conditional
        standard deviation): ``'aparch'`` with ``delta = 1``,
        ``sigma_t = omega + sum_i alpha_i (|eps_{t-i}| - gamma_i
        eps_{t-i}) + sum_j beta_j sigma_{t-j}`` (rugarch ``fGARCH``
        submodel ``'TGARCH'``, whose ``eta1`` is ``gamma``). Not the
        same model as ``'gjr'``, which Stata calls ``tarch``.

        ``'ngarch'`` (the nonlinear asymmetric GARCH of Engle and Ng):
        ``sigma2_t = omega + sum_i alpha_i (eps_{t-i} - theta_i
        sigma_{t-i})^2 + sum_j beta_j sigma2_{t-j}``; ``theta > 0`` is
        the leverage effect (rugarch ``fGARCH`` submodel ``'NAGARCH'``,
        whose ``eta2`` is ``theta``; Tsay's ``Ngarch``).
    threshold : int, optional
        ``model='gjr'``: number of threshold terms, ``1 <= threshold <=
        q`` (default ``q``, one per ARCH lag; Stata ``tarch(1/k)``).
    in_mean : bool or {'variance', 'sd', 'log'}, default False
        Let the conditional variance enter the mean: ``y_t = mu + archm
        g(sigma2_t) + u_t`` (ARCH in mean; Stata's ``archm``). ``True`` or
        ``'variance'``: ``g`` is the identity; ``'sd'``: the conditional
        standard deviation (Stata ``archmexp(sqrt(X))``); ``'log'``: the
        log variance (``archmexp(ln(X))``). A positive ``archm`` is a risk
        premium. Works with every ``model``, with ``ar=`` / ``ma=`` and
        with ``dist='t'``. With ``presample='rugarch'`` (models
        ``'garch'``, ``'igarch'``, ``'aparch'``, ``'tgarch'``,
        ``'ngarch'``; the current variance only, no ``ar=`` / ``ma=``)
        the recursion starts from ``sigma^delta = mean(|y - mu|^delta)``,
        as rugarch's ``archm`` does.
    in_mean_lags : int or sequence of int, default 0
        Which variances enter the mean: ``0`` the current one, ``[0, 1]``
        the current one and its first lag (Stata ``archm archmlags(1)``),
        ``[1]`` the first lag alone (``archmlags(1)`` without ``archm``).
        The coefficients are named ``archm`` and ``archm[L1]``, ...
    ma : int or sequence of int, default 0
        Moving-average terms of the disturbance: ``u_t = sum_k rho_k
        u_{t-k} + eps_t + sum_j ma_j eps_{t-j}`` (Stata ``arch y, ar(1)
        ma(1)``; ``ma=2`` is lags 1 and 2, ``ma=[1, 4]`` lags 1 and 4,
        like Stata ``ma(1 4)``). Pre-sample disturbances and innovations
        are zero. The coefficients are named ``ma[1]``, ``ma[4]``, ...
    fixed : dict, optional
        Parameters held at given values during the estimation, by name
        (``{'omega': 0.0}``, ``{'delta': 2.0}``), as rugarch's
        ``fixed.pars`` or a Stata ``constraint`` ``[ARCH]_cons = 0``. A
        fixed parameter has no standard error (NaN) and a zero row in
        ``vcov``; information criteria count the free parameters only.
    ssc : {None, 'stata'}, optional
        Small-sample correction of the covariance. ``None`` (default):
        none, as rugarch. ``'stata'``: Stata ``arch``'s convention, which
        multiplies the ``vce='robust'`` sandwich by ``N / (N - 1)`` (``N``
        the observations in the likelihood) and leaves ``'oim'`` /
        ``'opg'`` as they are. In Stata 18, ``e(V)`` of ``arch ...,
        vce(robust)`` is ``N / (N - 1)`` times ``V_oim V_opg^{-1}
        V_oim`` (to 5e-13); ``ssc='stata'`` reproduces that factor.
        Evaluated at Stata's estimates, the robust standard errors of a
        regression with ARCH errors (Hamilton's federal funds ARCH(2))
        agree with Stata's to 4e-7.

        .. versionadded:: 1.48
    exog : array-like, str or list of str, optional
        Regressors of the mean: ``y_t = mu + x_t' b + u_t`` (Stata ``arch
        y x1 x2, ...``), with ``u_t`` the disturbance that ``ar=`` /
        ``ma=`` / ``in_mean=`` act on. A T x k array, Series or DataFrame
        (coefficients named after the columns, ``x1``, ``x2``, ... for a
        plain array), or with ``data=`` a column name or list of names; the
        rows missing at either end (the first row of a lag such as
        ``L.y``) are dropped from ``y`` and the regressors together, a gap
        inside the sample is an error. ``mean=False`` drops the constant
        (Stata ``noconstant``). Fitted on the extended path.
        :meth:`GARCHResult.forecast_mean` then needs the future regressors.

        .. versionadded:: 1.48
    constraints : {'stationary', 'positive_variance'}, default 'stationary'
        Restrictions on the variance equation. ``'stationary'``: omega >
        0, the ARCH and GARCH coefficients >= 0 and their persistence below
        one (the restrictions listed under Notes). ``'positive_variance'``:
        none of these; only the conditional variances must be positive and
        finite at every date of the sample, as in Stata's ``arch``, which
        imposes nothing. Use it to reproduce Stata where its estimate has a
        negative ARCH coefficient or a persistence above one. The structural
        bounds of ``'aparch'`` / ``'tgarch'`` (``|gamma| < 1``, ``delta >
        0``) and of the innovation distribution stay. A persistence of one
        or more warns (the long-run variance does not exist) but keeps the
        standard errors, and :meth:`GARCHResult.forecast` raises when a
        forecast variance is not positive. Where a comparison with Stata's
        unconstrained ``arch`` differs by more than rounding, this option is
        the one to set.

        .. versionadded:: 1.48
    variance_exog : array-like, str or list of str, optional
        Regressors ``z_t`` of the variance equation, given as ``exog=`` is;
        their coefficients are named ``het:<column>``. ``forecast`` then
        needs their future values. How they enter is ``variance_form``.

        .. versionadded:: 1.53
    variance_form : {'multiplicative', 'additive'}, default 'multiplicative'
        ``'multiplicative'``: the constant of the variance equation becomes
        ``exp(ln_omega + z_t' g)``, positive whatever the sign of ``g``
        (Stata ``arch ..., het(z)``, whose ``HET:_cons`` is ``ln_omega``).
        ``'additive'``: it becomes ``omega + z_t' g`` (rugarch
        ``variance.model = list(external.regressors = )``); ``omega`` and
        ``g`` may be negative here as long as every conditional variance is
        positive, where rugarch bounds both at zero. For ``'egarch'`` the
        log variance is modelled and the term is ``omega + z_t' g`` in it
        under both.

        .. versionadded:: 1.53
    linear_constraints : str or list of str, optional
        Linear restrictions on the parameters, by name: ``['alpha[2] = 2/3
        * alpha[1]', 'alpha[3] = 1/3 * alpha[1]']``, ``'alpha[1] + beta[1]
        = 0.95'``. Stata's spellings ``[ARCH]L2.arch``, ``[ARCH]L.garch``
        and ``[ARCH]_cons`` are read too (``constraint`` / ``arch ...,
        constraints()``). As many parameters as there are independent
        restrictions are solved from the others; their standard errors
        follow from the constrained covariance ``A V A'``, as in Stata.

        .. versionadded:: 1.53
    hessian : {'auto', 'exact', 'numeric'}, default 'auto'
        ``model='egarch'`` and ``'tgarch'`` only: how the information
        matrix of ``vce='oim'`` / ``'robust'`` treats ``|eps_t|``. Its slope
        jumps at zero, and a central difference that moves a shock across
        zero adds an error of the order of one over the step.
        ``'numeric'`` (as Stata's ``vce(oim)``) warns when that happens.
        ``'exact'`` holds the sign of each shock at the estimate, which is
        the one-sided second derivative: smooth, the same for every step,
        and consistent, since the jump terms have expectation zero.
        ``'auto'`` is ``'exact'`` and counts the shocks close enough to zero
        to spoil the numerical matrix in ``diagnostics['shocks_at_kink']``. In
        300 simulated EGARCH(1,1) samples of 1,000 observations the two
        differed by more than 5% in one sample out of ten, the numerical
        standard error of ``mu`` ranging from zero to four times the exact
        one; intervals from ``'exact'`` covered ``mu`` in 96% of the
        samples, from ``'numeric'`` in 90%.

        .. versionchanged:: 1.53
           Earlier releases always used ``'numeric'``, without a warning.

        .. versionadded:: 1.53

    Notes
    -----
    The likelihood surface of a model with more than one lag has ridges
    and boundary solutions, so the search runs a bounded quasi-Newton from
    several starting values (different splits of the persistence between
    the ARCH and GARCH terms and across the lags) besides the simplex of
    earlier releases, and keeps the best. The Gaussian constant-mean model
    is then polished by Newton steps on the analytic score, the other
    models by Newton steps on the numerical score. ω > 0, α, β >= 0 and
    Σα + Σβ < 1 are enforced by an infinite objective outside the region
    (unless ``constraints='positive_variance'``).
    An estimate that ends on the boundary (a coefficient at zero) raises a
    ``RuntimeWarning``: its standard error is not meaningful and the
    lower-order model fits as well.

    With ``constraints='positive_variance'`` the region where every
    variance stays positive is not convex, and the best maximum can lie
    beyond the unit circle of the lagged-variance polynomial, where the
    recursion is explosive along one root and the variances stay positive
    only for a narrow set of the other coefficients. Quasi-Newton steps
    cannot cross into it; the search therefore also starts from negative
    first lags of the variance and, from each local maximum with a root
    near the unit circle, moves that root just outside and solves for the
    intercept and ARCH terms (for fixed lagged-variance coefficients the
    variances are linear in them and the feasible set is convex). An
    estimate with such a root raises a ``RuntimeWarning`` and records
    ``diagnostics['explosive_root']``: it is a knife-edge fit whose
    standard errors are not reliable (Stata's numerical ones change by a
    quarter between two points 1e-4 apart in Cryer and Chan's GARCH(2,2)
    overfit, Exhibit 12.23). ``constraints='stationary'`` rules it out.

    Where the likelihood keeps rising beyond the stationarity boundary
    (Stata's unconstrained ``arch`` then reports Σα + Σβ > 1), the estimate
    is the maximum on the boundary Σα + Σβ = 1 (for ``'gjr'`` Σα + Σγ/2 +
    Σβ = 1), an integrated GARCH, and a ``RuntimeWarning`` says so. Its
    standard errors are those of the model with the constraint imposed,
    the same as Stata's ``arch ..., constraints()`` with ``[ARCH]L.arch +
    [ARCH]L.garch = 1``; ``diagnostics`` records the boundary and the
    Lagrange multiplier. Releases through 1.47 stopped wherever the search
    first touched the boundary, with standard errors near 1e-12.

    With ``ar > 0``, ``dist='t'`` or an asymmetric ``model`` the scores
    and the Hessian are numerical (central differences; the Hessian of the
    covariance is Richardson-extrapolated from two step sizes, which
    removes the leading truncation error of about 5e-5 that releases
    through 1.48 carried), so standard errors agree with Stata to about
    six significant digits where Stata's own numerical derivatives are
    accurate. They are not everywhere: with ``ar=2, ma=1`` and three EGARCH
    lags (Becketti's inflation model), Stata's OPG standard errors move by
    1e-4 when its estimates move by 1e-7 and differ by 3e-3 between its
    converged run and ``from(b) iterate(0)`` at the same point, while the
    scores here are unchanged to 1e-7 for difference steps from 1e-5 to
    1e-8. Every difference step is relative to the parameter's
    natural scale (the standard deviation of ``y`` for ``mu``, its variance
    for ``omega``), so the standard errors follow a rescaling of ``y``.
    Releases through 1.47 used a fixed floor, which for daily returns
    (``omega`` near 1e-6) made the step as large as ``omega`` and the
    standard errors wrong.

    Asymmetric models start the recursion as Stata does: pre-sample squared
    shocks and variances at the mean squared residual, no pre-sample
    threshold or EGARCH shock term. EGARCH centres ``|z|`` at
    ``sqrt(2 / pi)``, its mean under normality, under Student t innovations
    too (as Stata does); the difference is absorbed by ``omega``.
    With ``in_mean=True`` the estimator is Stata's: the pre-sample
    variance equals the mean squared innovation at the estimates, and is a
    constant while the likelihood is climbed. (Letting it move with the
    parameters during the climb gives another point, within a hundredth
    of a standard error in the cases examined; the mean and ``archm`` are
    nearly collinear, so the likelihood is flat between the two.)

    A variance dated before the sample is that pre-sample value, and a
    transformed term uses its transform, ``g(m)``. Stata uses the
    untransformed ``m`` there, so with ``in_mean='sd'`` or ``'log'``
    *and* lags the first ``max(in_mean_lags)`` observations enter
    differently and the two likelihoods differ in the second decimal;
    without lags, or without a transform, they agree.

    ``'gjr'`` requires ``alpha >= 0``, ``alpha + gamma >= 0`` and
    ``sum(alpha) + sum(gamma) / 2 + sum(beta) < 1``; ``'egarch'`` only
    ``|sum(beta)| < 1``. The multi-step :meth:`GARCHResult.forecast` of an
    EGARCH model is the exponential of the forecast log variance, which is
    below the expected variance beyond one step. Stata does not impose the
    sign restrictions of ``'gjr'``; where its estimate has ``arch + tarch <
    0`` (the variance falling after a positive shock), ``sp.garch`` stops
    at ``alpha = 0`` and warns; ``constraints='positive_variance'`` gives
    Stata's estimate.

    Stata's ``arch`` can stop at a local maximum of these surfaces. On the
    fed funds rate (Hamilton's ``arch y L.y, arch(1/2)`` and ``arch y,
    ar(1) arch(1/2)``) its default run converges to log likelihoods of
    -192.26 and -206.51, while ``constraints='positive_variance'`` finds
    -188.12 and -202.42; started there (``from()``), Stata confirms those
    maxima with the same standard errors.

    The options added in 1.48 (``ma=``, ``fixed=``, ``dist='skewt'`` and
    the models ``'igarch'``, ``'aparch'``, ``'tgarch'``, ``'ngarch'``) are
    fitted on a separate path: a multi-start bounded quasi-Newton search
    over the free parameters, a simplex, then Newton steps on numerical
    derivatives; ``diagnostics['estimation_path']`` is ``'extended'``.
    That path does not search the stationarity boundary of ``'garch'`` /
    ``'gjr'``: an estimate whose persistence reaches one raises a
    ``RuntimeWarning`` (``'igarch'`` imposes it). ``'aparch'``,
    ``'tgarch'`` and ``'ngarch'`` impose positivity only, as Stata and
    fGarch do, and warn when the persistence is one or more.

    For ``'aparch'`` / ``'tgarch'`` with ``presample='stata'`` the
    recursion starts from ``sigma^delta = m^(delta / 2)`` with the
    pre-sample news term at its expectation ``E(|z| - gamma z)^delta
    m^(delta / 2)``, which reproduces the conditional variances of
    Stata's ``predict, variance``. Stata's own likelihood for its power
    models starts differently (its reported log likelihood does not
    equal the sum over its predicted variances), so a Stata ``aparch``
    estimate is not a reference here. With ``presample='rugarch'`` the
    first ``max(p, q)`` values of ``sigma^delta`` are ``mean(|eps|^delta)``
    and the result is rugarch's ``apARCH`` / ``fGARCH``.

    Releases through 1.38.0 used a single simplex search. For GARCH(p,q)
    with ``p >= 2`` it could stop with a lagged-variance coefficient at
    zero and a log-likelihood below that of the nested GARCH(1,q).

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> T = 400
    >>> eps = np.zeros(T)
    >>> s2 = np.ones(T)
    >>> omega, a1, b1 = 0.05, 0.1, 0.85
    >>> for t in range(1, T):
    ...     s2[t] = omega + a1 * eps[t - 1] ** 2 + b1 * s2[t - 1]
    ...     eps[t] = np.sqrt(s2[t]) * rng.standard_normal()
    >>> res = sp.garch(eps, p=1, q=1)
    >>> isinstance(res, sp.GARCHResult)
    True
    >>> bool(res.persistence < 1.0)   # alpha + beta < 1 => stationary
    True
    >>> res.sigma2.shape
    (400,)
    >>> res.forecast(horizon=3).shape
    (3,)
    >>> bool(np.isfinite(res.aic))
    True

    An AR(1) mean with Student t innovations, and the 1% value at risk of
    the next observation:

    >>> t_fit = sp.garch(eps, ar=1, dist="t")
    >>> list(t_fit.params.index)
    ['mu', 'ar[1]', 'omega', 'alpha[1]', 'beta[1]', 'nu']
    >>> bool(t_fit.value_at_risk(0.01) < 0)
    True

    A threshold model, in which a negative shock may move the variance by
    more than a positive one:

    >>> gjr = sp.garch(eps, model="gjr")
    >>> list(gjr.params.index)
    ['mu', 'omega', 'alpha[1]', 'gamma[1]', 'beta[1]']

    An ARMA(1,1) mean (Stata ``arch y, ar(1) ma(1) arch(1) garch(1)``),
    and an integrated GARCH:

    >>> arma = sp.garch(eps, ar=1, ma=1)
    >>> list(arma.params.index)
    ['mu', 'ar[1]', 'ma[1]', 'omega', 'alpha[1]', 'beta[1]']
    >>> ig = sp.garch(eps, model="igarch")
    >>> round(ig.persistence, 12)
    1.0

    A regressor in the mean (Stata ``arch y x, arch(1) garch(1)``), and
    the sign and stationarity restrictions dropped:

    >>> x = rng.standard_normal(T)
    >>> reg = sp.garch(eps + 0.5 * x, exog=x)
    >>> list(reg.params.index)
    ['mu', 'x1', 'omega', 'alpha[1]', 'beta[1]']
    >>> free = sp.garch(eps, constraints="positive_variance")
    >>> free.constraints
    'positive_variance'

    A regressor in the variance (Stata ``arch y, het(x) arch(1)
    garch(1)``), and an ARCH(3) with declining weights estimated
    conditionally on the first three observations:

    >>> het = sp.garch(eps, variance_exog=x)
    >>> list(het.params.index)
    ['mu', 'ln_omega', 'alpha[1]', 'beta[1]', 'het:x1']
    >>> het.forecast(2, variance_exog=[0.0, 1.0]).shape
    (2,)
    >>> tri = sp.garch(
    ...     eps, p=0, q=3, presample="conditional",
    ...     linear_constraints=["alpha[2] = 2/3 * alpha[1]",
    ...                         "alpha[3] = 1/3 * alpha[1]"])
    >>> round(float(tri.params["alpha[3]"] / tri.params["alpha[1]"]), 6)
    0.333333
    >>> tri.n
    397

    >>> print(res.summary())  # doctest: +SKIP

    References
    ----------
    [@engle1982autoregressive],
    [@bollerslev1986generalized],
    [@bollerslev1987conditionally],
    [@glosten1993relation],
    [@nelson1991conditional],
    [@ding1993long],
    [@zakoian1994threshold],
    [@engle1993measuring],
    [@fernandez1998bayesian]
    """
    given = dict(locals())  # the call as made, see hessian="auto" below
    from . import _garch_exog as _gxo

    mean = _mean_flag(mean, "garch")
    constraints = _gxo.check_constraints(constraints)  # type: ignore[assignment]
    free_variance = constraints == "positive_variance"
    X_mean: Optional[np.ndarray] = None
    x_names: List[str] = []
    Z_var: Optional[np.ndarray] = None
    z_names: List[str] = []
    if variance_exog is not None:
        from . import _garch_restrict as _gr

        _gr.check_form(variance_form)
        y, X_mean, x_names, Z_var, z_names = _gr.read_all(y, exog, variance_exog, data)
        if X_mean is not None:
            _gxo.check_design(X_mean, mean)
    elif exog is None:
        y = _series_argument(y, data, "garch")
    else:
        y, X_mean, x_names = _gxo.series_and_regressors(y, exog, data)
        _gxo.check_design(X_mean, mean)
    T = len(y)
    if p < 0 or q < 0 or (p == 0 and q == 0):
        raise MethodIncompatibility(
            "garch: p and q are non-negative lag counts, not both zero.",
            recovery_hint="GARCH(1,1) is p=1, q=1; ARCH(1) is p=0, q=1.",
        )
    if q == 0:
        raise MethodIncompatibility(
            "garch: with no ARCH term (q=0) the lagged-variance coefficients "
            "are not identified: the variance never responds to the data, so "
            "every beta gives the same constant variance.",
            recovery_hint="Use q >= 1; ARCH(1) is p=0, q=1 (note that p "
            "counts the lagged variances, q the lagged squared errors).",
        )
    if T < max(p, q) + 10:
        raise ValueError("Time series too short for GARCH estimation.")
    if presample not in ("stata", "rugarch", "conditional"):
        raise MethodIncompatibility(
            "garch: presample must be 'stata', 'rugarch' or 'conditional'; got "
            f"{presample!r}."
        )
    if vce not in ("oim", "opg", "robust"):
        raise MethodIncompatibility("vce must be 'oim', 'opg' or 'robust'")
    if ssc not in (None, "stata"):
        raise MethodIncompatibility(
            f"garch: ssc must be None or 'stata'; got {ssc!r}.",
            recovery_hint="ssc='stata' applies Stata's N/(N-1) to vce='robust'.",
        )
    if not np.all(np.isfinite(y)):
        raise MethodIncompatibility(
            "garch: y contains NaN or inf",
            recovery_hint="Drop or impute non-finite values of y.",
        )
    # a spread below 1e-12 of the size of the series is rounding error
    if not float(np.std(y)) > 1e-12 * float(np.sqrt(np.mean(y * y))):
        raise DataInsufficient(
            "garch: the series is constant; there is no variance to model.",
            recovery_hint="Check the series (returns, not a price level "
            "that never moves).",
        )
    if dist not in ("normal", "t", "skewt", "t_scale"):
        raise MethodIncompatibility(
            f"garch: dist={dist!r} is not 'normal', 't', 'skewt' or 't_scale'.",
            recovery_hint="dist='t' fits Student t innovations, dist='skewt' "
            "the skewed t of fGarch / rugarch ('sstd'), dist='t_scale' a t "
            "with its own scale and any nu > 0.",
        )
    if dist == "t_scale" and model not in ("garch", "gjr"):
        raise MethodIncompatibility(
            f"garch: dist='t_scale' is not defined for model={model!r}.",
            recovery_hint="Use model='garch' or 'gjr', or dist='t'.",
        )
    if hessian not in ("auto", "numeric", "exact"):
        raise MethodIncompatibility(
            f"garch: hessian={hessian!r} is not 'auto', 'exact' or 'numeric'.",
            recovery_hint="'exact' removes the kink of |eps| from the "
            "information matrix of an EGARCH or TGARCH model.",
        )
    if hessian == "exact" and model not in ("egarch", "tgarch"):
        raise MethodIncompatibility(
            "garch: hessian='exact' is for model='egarch' and 'tgarch', whose "
            "|eps| term has a kink; the other likelihoods have none that "
            "matters.",
            recovery_hint="Drop hessian=.",
        )
    n_ar = int(ar)
    if n_ar < 0 or n_ar != ar:
        raise MethodIncompatibility("garch: ar is a non-negative lag count.")
    from . import _garch_ext as _gx

    if model not in _gx.MODEL_CODES:
        raise MethodIncompatibility(
            f"garch: model={model!r} is not one of " f"{sorted(_gx.MODEL_CODES)}.",
            recovery_hint="'gjr' is the threshold model (Stata tarch), "
            "'egarch' Nelson's exponential model, 'igarch' the integrated "
            "model, 'aparch' the asymmetric power model, 'tgarch' Zakoian's "
            "threshold model in the standard deviation, 'ngarch' Engle and "
            "Ng's nonlinear asymmetric model.",
        )
    if model not in _gx.RUGARCH_MODELS and presample == "rugarch":
        raise MethodIncompatibility(
            f"garch: presample={presample!r} is not defined for " f"model={model!r}.",
            recovery_hint="Leave presample at its default for 'gjr' and 'egarch'.",
        )
    ma_lags = _ma_lags(ma)
    if fixed is not None and not isinstance(fixed, dict):
        raise MethodIncompatibility(
            "garch: fixed= is a dict of parameter name to value.",
            recovery_hint="fixed={'omega': 0.0}",
        )
    kinds = {True: "variance", "variance": "variance", "sd": "sd", "log": "log"}
    if in_mean is not False and in_mean is not None and in_mean not in kinds:
        raise MethodIncompatibility(
            f"garch: in_mean={in_mean!r} is not True, 'variance', 'sd' or 'log'.",
            recovery_hint="'sd' puts the conditional standard deviation in "
            "the mean, 'log' the log variance.",
        )
    mean_kind = kinds[in_mean] if in_mean else None
    lag_list = (
        [int(in_mean_lags)]
        if isinstance(in_mean_lags, (int, np.integer))
        else [int(v) for v in in_mean_lags]
    )
    if mean_kind is None:
        lag_list = []
    elif (
        not lag_list
        or min(lag_list) < 0
        or len(set(lag_list)) != len(lag_list)
        or sorted(lag_list) != lag_list
    ):
        raise MethodIncompatibility(
            f"garch: in_mean_lags={in_mean_lags!r} must be distinct "
            "non-negative lags in increasing order.",
            recovery_hint="0 is the current variance; [0, 1] adds its first lag.",
        )
    code = {"variance": 0, "sd": 1, "log": 2}.get(mean_kind or "", 0)
    # what the filter needs: False, or (transform code, lags)
    in_mean = (code, tuple(lag_list)) if mean_kind else False
    n_psi = len(lag_list)
    if in_mean and presample == "conditional":
        raise MethodIncompatibility(
            "garch: in_mean= needs every date; presample='conditional' drops "
            "the first ones.",
            recovery_hint="Use presample='stata' or 'rugarch'.",
        )
    if in_mean and presample != "stata" and model not in _gx.RUGARCH_MODELS:
        raise MethodIncompatibility(
            f"garch: in_mean= with presample={presample!r} is not defined "
            f"for model={model!r}."
        )
    n_g = q if model not in ("garch", "igarch") else 0  # asymmetry terms
    if threshold is not None:
        if model != "gjr":
            raise MethodIncompatibility(
                "garch: threshold= sets the number of threshold terms of "
                "model='gjr'.",
                recovery_hint="Pass model='gjr', or drop threshold=.",
            )
        if int(threshold) != threshold or not 1 <= threshold <= q:
            raise MethodIncompatibility(
                f"garch: threshold={threshold!r} must be between 1 and q={q}.",
                recovery_hint="A threshold term needs the ARCH term of the "
                "same lag.",
            )
        n_g = int(threshold)
    extended = ma_lags or fixed or dist == "skewt" or model in _gx.NEW_MODELS
    extended = (
        extended
        or Z_var is not None
        or linear_constraints is not None
        or presample == "conditional"
        or dist == "t_scale"
        or hessian == "exact"
    )
    if extended or X_mean is not None or (in_mean and presample == "rugarch"):
        if T < max(p, q) + len(ma_lags) + n_ar + len(x_names) + len(z_names) + 10:
            raise DataInsufficient(
                "garch: the series is too short for the requested model."
            )
        return _apply_ssc(_result_extended(
            y,
            _gx.fit_extended(
                y, p=p, q=q, mean=mean, presample=presample, vce=vce,
                n_ar=n_ar, ma_lags=ma_lags, dist=dist, model=model, n_g=n_g,
                in_mean=in_mean, lag_list=lag_list, fixed=fixed, X=X_mean,
                x_names=x_names, constraints=constraints, Z=Z_var,
                z_names=z_names, z_form=variance_form,
                linear_constraints=linear_constraints, hessian=hessian,
            ),
            variance_form=variance_form,
            p=p, q=q, vce=vce, presample=presample, model=model, dist=dist,
            mean_kind=mean_kind, lag_list=lag_list, constraints=constraints,
        ), ssc)  # fmt: skip
    y_mean = float(y.mean()) if mean else 0.0
    j0 = int(mean) + n_psi  # position of the first AR coefficient
    jv = j0 + n_ar  # position of omega
    n_var = 1 + q + n_g + p
    K = jv + n_var + int(dist == "t")

    # in_mean: the pre-sample value held fixed during a round of the
    # optimisation (None: recomputed as the model's own fixed point)
    held: dict = {"m": None, "signs": None}

    def _filter(theta: np.ndarray) -> Any:
        return _general_filter(
            theta, y, p, q, mean, n_ar, dist, presample, model, n_g, in_mean,
            held["m"], held["signs"],
        )  # fmt: skip

    def _terms(theta: np.ndarray) -> np.ndarray:
        return np.asarray(_filter(theta)[3])

    def _feasible(theta: np.ndarray, closed: bool = False) -> bool:
        # closed=True admits the stationarity boundary itself
        top = 1.0 + 1e-12 if closed else 1.0
        omega = theta[jv]
        a = theta[jv + 1 : jv + 1 + q]
        g = theta[jv + 1 + q : jv + 1 + q + n_g]
        b = theta[jv + 1 + q + n_g : jv + n_var]
        if dist == "t" and not theta[-1] > 2.0:
            return False
        if free_variance:
            # only the conditional variances must be positive, which the
            # likelihood checks (log of a non-positive variance is NaN)
            return True
        if model == "egarch":
            # the log variance needs no sign restriction, only stationarity
            return bool(abs(b.sum()) < 1.0)
        if model == "gjr":
            # variance after a positive shock (alpha) and after a negative
            # one (alpha + gamma) both non-negative
            ok = np.all(a >= 0) and np.all(a[:n_g] + g >= 0) and np.all(b >= 0)
            return bool(omega > 0 and ok and a.sum() + 0.5 * g.sum() + b.sum() < top)
        return bool(
            omega > 0 and np.all(a >= 0) and np.all(b >= 0) and a.sum() + b.sum() < top
        )

    def _fast_neg_ll(theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        if not _feasible(theta):
            return 1e15
        if free_variance:
            s2_f, _, _, ll_t = _filter(theta)
            if not np.min(s2_f) >= floor["s2"]:
                return 1e15
        else:
            ll_t = _terms(theta)
        if not np.all(np.isfinite(ll_t)):
            return 1e15
        return float(-ll_t.sum())

    # -- search: quasi-Newton inside the bounds from several starts. A
    # single simplex from the equal-split start stops on the boundary of
    # higher-order models (a lagged-variance coefficient at zero) with a
    # likelihood below that of the nested lower-order model.
    eps0 = y - y_mean
    var0 = float(np.mean(eps0**2))
    # constraints='positive_variance': the likelihood is unbounded where a
    # conditional variance reaches zero, so a variance below this floor is
    # infeasible
    floor = {"s2": _gxo.VARIANCE_FLOOR * var0 if free_variance else 0.0}
    rho0 = np.zeros(n_ar)
    if n_ar:
        lagged = np.column_stack(
            [np.concatenate([np.zeros(k), eps0[:-k]]) for k in range(1, n_ar + 1)]
        )
        rho0 = _lstsq(lagged, eps0, rcond=None)[0]

    def _spread(total: float, n: int, shape: str) -> List[float]:
        if n == 0:
            return []
        w: np.ndarray
        if shape == "equal" or (shape.startswith("neg") and n < 2):
            w = np.ones(n)
        elif shape.startswith("neg"):
            # constraints='positive_variance': a negative first lag
            w = _gp.neg_lag_weights(n, float(shape[3:]))
        elif shape == "first":
            w = np.array([1.0] + [0.05] * (n - 1))
        else:  # geometric decay
            w = 0.5 ** np.arange(n)
        return list(total * w / w.sum())

    def _start(a_tot: float, b_tot: float, shape: str) -> np.ndarray:
        a = _spread(a_tot, q, "equal" if shape.startswith("neg") else shape)
        b = _spread(b_tot, p, shape)
        omega = var0 * max(1.0 - sum(a) - sum(b), 0.005)
        head = ([y_mean] if mean else []) + [0.0] * n_psi + list(rho0)
        tail = [8.0] if dist == "t" else []
        if model == "egarch":
            # no sign effect, a magnitude effect of twice the ARCH share,
            # and the unconditional log variance
            omega = float(np.log(var0)) * (1.0 - sum(b))
            mid = [0.0] * q + [2.0 * v for v in a]
        elif model == "gjr":
            # the same persistence, all of the news effect on bad news
            mid = [0.2 * v for v in a] + [1.6 * v for v in a[:n_g]]
        else:
            mid = a
        return np.asarray(head + [omega] + mid + b + tail, float)

    wide: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]
    var_bounds: List[Tuple[Optional[float], Optional[float]]]
    omega_bound: Tuple[Optional[float], Optional[float]] = (
        1e-12 * max(var0, 1e-300),
        None,
    )
    if free_variance:
        var_bounds = wide * n_var
    elif model == "egarch":
        var_bounds = wide * (1 + 2 * q) + [(-0.9999, 0.9999)] * p
    elif model == "gjr":
        var_bounds = (
            [omega_bound]
            + [(0.0, 0.9999)] * q
            + [(-0.9999, 1.9999)] * n_g
            + [(0.0, 0.9999)] * p
        )
    else:
        var_bounds = [omega_bound] + [(0.0, 0.9999)] * (q + p)
    bounds = wide * jv + var_bounds + ([(2.01, 1e4)] if dist == "t" else [])
    # the last two lie in the basin of the high-persistence, small-ARCH
    # maximum of daily returns, which the others can miss
    grid = [(0.1, 0.8), (0.05, 0.9), (0.2, 0.6), (0.3, 0.3), (0.03, 0.96)]
    grid += [(0.01, 0.985)]
    shapes = ["equal"] if max(p, q) <= 1 else ["equal", "first", "decay"]
    if free_variance and p >= 2:
        # without the sign restrictions a negative first lag of the
        # variance can carry the maximum
        shapes += ["neg0.05", "neg0.1"]
    general = bool(n_ar or dist == "t" or model != "garch" or n_psi)

    def _value_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        # the Gaussian constant-mean model: analytic score, one pass of
        # the compiled recursion per trial point
        theta = np.asarray(theta, dtype=float)
        if not _feasible(theta):
            return 1e15, np.zeros_like(theta)
        s2_, _, ll_, sc_ = _garch_filter(theta, y, p, q, mean, presample, True)
        if not np.min(s2_) > floor["s2"] or not np.all(np.isfinite(ll_)):
            return 1e15, np.zeros_like(theta)
        return float(-ll_.sum()), np.asarray(-sc_.sum(axis=0))

    def _climb(x0: np.ndarray) -> Tuple[float, np.ndarray]:
        res = minimize(
            _fast_neg_ll if general else _value_and_grad,
            x0,
            jac=None if general else True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-8},
        )
        return float(res.fun), np.asarray(res.x, float)

    best_theta = _start(0.1, 0.8, "equal")
    best_fun = _fast_neg_ll(best_theta)
    optima: List[np.ndarray] = []
    optima_f: List[float] = []
    for a_tot, b_tot in grid:
        for shape in shapes:
            fun_k, x_k = _climb(_start(a_tot, b_tot, shape))
            optima.append(x_k)
            optima_f.append(fun_k)
            if np.isfinite(fun_k) and fun_k < best_fun - 1e-9:
                best_fun, best_theta = fun_k, x_k
    # natural scale of each parameter: the steps of the numerical
    # derivatives are relative to it, so they follow a rescaling of y
    sd0 = float(np.sqrt(var0))
    scale = np.ones(K)
    if mean:
        scale[0] = sd0
    if n_psi:
        scale[int(mean) : int(mean) + n_psi] = {0: 1.0 / sd0, 1: 1.0, 2: sd0}[code]
    if model != "egarch":
        scale[jv] = var0

    if free_variance and p and model in ("garch", "gjr") and not n_psi:
        # a better maximum across the unit circle of the lagged-variance
        # polynomial, which the quasi-Newton steps cannot reach
        lin_idx = list(range(jv, jv + 1 + q + n_g))

        def _s2_of(th: np.ndarray) -> np.ndarray:
            if general:
                return np.asarray(_filter(th)[0])
            return np.asarray(_garch_filter(th, y, p, q, mean, presample)[0])

        def _value(th: np.ndarray) -> float:
            if general:
                return _fast_neg_ll(th)
            s2_v, _, ll_v, _ = _garch_filter(th, y, p, q, mean, presample)
            if not np.min(s2_v) > floor["s2"] or not np.all(np.isfinite(ll_v)):
                return 1e15
            return float(-ll_v.sum())

        def _statistic(th: np.ndarray) -> float:
            if general:
                sc_s = _gn.numeric_scores(_terms, th, scale)
            else:
                sc_s = _garch_filter(th, y, p, q, mean, presample, True)[3]
            return _gxo.score_statistic(sc_s, scale)

        pocket = _gp.pocket_search(
            optima, optima_f, list(range(jv + 1 + q + n_g, jv + n_var)),
            lin_idx, _s2_of, _value, _climb, var0, floor["s2"], _statistic,
        )  # fmt: skip
        if pocket is not None and pocket[0] < best_fun - 1e-9:
            best_fun, best_theta = pocket

    def _raw_neg_ll(theta: np.ndarray) -> float:
        # no feasibility penalty: a difference may step across the
        # boundary, where the likelihood is still defined
        ll_t = _terms(np.asarray(theta, float))
        return float(-ll_t.sum()) if np.all(np.isfinite(ll_t)) else np.nan

    scores: np.ndarray
    if not general:

        def neg_ll(theta: np.ndarray) -> float:
            theta = np.asarray(theta, dtype=float)
            if not _feasible(theta):
                return 1e15
            s2, _, ll_t, _ = _garch_filter(theta, y, p, q, mean, presample)
            if not np.min(s2) > floor["s2"] or not np.all(np.isfinite(ll_t)):
                return 1e15
            return float(-ll_t.sum())

        def raw_grad(theta: np.ndarray) -> np.ndarray:
            _, _, _, sc = _garch_filter(theta, y, p, q, mean, presample, True)
            return np.asarray(-sc.sum(axis=0))

        def neg_grad(theta: np.ndarray) -> np.ndarray:
            theta = np.asarray(theta, dtype=float)
            if not _feasible(theta):
                return np.zeros_like(theta)
            return raw_grad(theta)

        x0 = _start(0.1, 0.8, "equal")
        opt = minimize(
            _fast_neg_ll,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-12},
        )
        theta = np.asarray(opt.x, dtype=float)
        opt2 = minimize(
            neg_ll, theta, jac=neg_grad, method="BFGS", options={"gtol": 1e-9}
        )
        if np.isfinite(opt2.fun) and opt2.fun <= opt.fun:
            theta = np.asarray(opt2.x, dtype=float)
        # the multi-start optimum replaces it only when it is better
        if best_fun < neg_ll(theta) - 1e-7:
            theta = best_theta

        def _hess(th: np.ndarray) -> np.ndarray:
            # Hessian of the NEGATIVE log-likelihood by central differences
            # of the analytic score, steps relative to the natural scale.
            # The step is 1e-7: next to an explosive root the derivatives
            # grow along the sample, and 1e-5 put the standard errors of a
            # GARCH(2,2) 2% above the exact Hessian's. The score is analytic,
            # so the rounding error of the difference stays near 1e-9.
            k = th.size
            hs = _gn.steps(th, scale, 1e-7)
            H = np.empty((k, k))
            for i in range(k):
                e = np.zeros(k)
                e[i] = hs[i]
                H[:, i] = (raw_grad(th + e) - raw_grad(th - e)) / (2 * hs[i])
            return (H + H.T) / 2.0

        # Newton polish: drives the analytic gradient to ~machine precision
        for _ in range(20):
            g = neg_grad(theta)
            if np.max(np.abs(g)) < 1e-10:
                break
            try:
                step = np.linalg.solve(_hess(theta), g)
            except np.linalg.LinAlgError:
                break
            cand = theta - step
            if not _feasible(cand) or neg_ll(cand) > neg_ll(theta) + 1e-12:
                break
            theta = cand
    else:
        theta = best_theta

        def _grad_norm(th: np.ndarray) -> float:
            sc = _gn.numeric_scores(_terms, th, scale)
            return float(np.max(np.abs(sc.sum(axis=0))))

        def _polish(th: np.ndarray) -> np.ndarray:
            for _ in range(3):
                # unconstrained polish, kept only when it improves the fit
                pol = minimize(_fast_neg_ll, th, method="BFGS", options={"gtol": 1e-7})
                if np.isfinite(pol.fun) and pol.fun <= _fast_neg_ll(th):
                    th = np.asarray(pol.x, float)
                if _grad_norm(th) < 1e-4:
                    break
                simplex = minimize(
                    _fast_neg_ll,
                    th,
                    method="Nelder-Mead",
                    options={"maxiter": 1000 * K, "xatol": 1e-9, "fatol": 1e-11},
                )
                if float(simplex.fun) < _fast_neg_ll(th):
                    th = np.asarray(simplex.x, float)
            # quasi-Newton and simplex stop short of the optimum (gradient
            # about 1e-4 with Student t errors); Newton steps finish it
            th = _gn.newton_polish(_fast_neg_ll, _raw_neg_ll, _terms, th, scale)
            if model == "egarch":  # kinks: no smooth step to take
                return th
            return _sd.polish(_fast_neg_ll, _raw_neg_ll, _terms, th, scale)

        theta = _polish(theta)
        if n_psi:
            # Stata's estimator: the pre-sample value is the mean squared
            # innovation at the estimates, but it is a constant while the
            # likelihood is climbed. Alternate until the two agree.
            for _ in range(50):
                held["m"] = None
                m_now = float(np.mean(_filter(theta)[1] ** 2))
                held["m"] = m_now
                theta = _polish(theta)
                m_next = float(np.mean(_filter(theta)[1] ** 2))
                if abs(m_next - m_now) <= 1e-11 * abs(m_now):
                    break

    # -- the stationarity boundary. The search treats sum(alpha) + sum(beta)
    # >= 1 as infeasible; where the likelihood keeps rising beyond it the
    # search stalls wherever it first touches the wall. Maximise on the
    # wall itself and keep that point when it is the better one and the
    # likelihood rises across it.
    J_bound: Optional[np.ndarray] = None
    bound_info: Optional[dict] = None
    kinked = 0  # shocks within a difference step of zero (EGARCH)
    pers_coef = np.zeros(K)
    if model != "egarch":
        pers_coef[jv + 1 : jv + 1 + q] = 1.0
        pers_coef[jv + 1 + q : jv + 1 + q + n_g] = 0.5
        pers_coef[jv + 1 + q + n_g : jv + n_var] = 1.0
    near_wall = model != "egarch" and float(pers_coef @ theta) > 1.0 - 1e-3
    if near_wall and not n_psi and not free_variance:
        drop = jv + n_var - 1 if p else jv + q
        theta_b, lam = _gn.search_boundary(
            theta,
            _raw_neg_ll,
            _fast_neg_ll,
            lambda th: _feasible(th, closed=True),
            bounds,
            drop,
            pers_coef,
            scale,
            _terms,
            _spread,
            (jv, q, n_g, p),
        )
        if theta_b is not None:
            if lam > 0.0:
                theta = theta_b
                J_bound = _gn.boundary_jacobian(K, drop, pers_coef)
                bound_info = {
                    "stationarity_boundary": True,
                    "multiplier": float(lam),
                    "se_basis": "constrained: persistence = 1 imposed "
                    "(Stata arch with constraints())",
                }
            elif _fast_neg_ll(theta_b) < _fast_neg_ll(theta):
                theta = theta_b
    if general or J_bound is not None:
        s2, eps, u, ll_t = _filter(theta)
        scores = _gn.numeric_scores(_terms, theta, scale)
        if model == "egarch" and vce != "opg":
            kinked = _gn.shocks_at_kink(
                lambda th: np.asarray(_filter(th)[1]), theta, scale
            )
            if kinked and hessian == "auto":
                exact = garch(**dict(given, hessian="exact"))
                exact.diagnostics = dict(
                    exact.diagnostics or {}, shocks_at_kink=kinked
                )  # fmt: skip
                return exact
            _gn.warn_kinked(kinked, stacklevel=2)
        if model == "egarch" and hessian == "numeric":
            H = _gn.numeric_hessian(_raw_neg_ll, theta, scale, richardson=True)
        else:
            if model != "garch":
                held["signs"] = np.where(eps < 0.0, -1.0, 1.0)
            H = _sd.information(_raw_neg_ll, theta, scale)
            held["signs"] = None
    else:
        s2, eps, ll_t, scores = _garch_filter(theta, y, p, q, mean, presample, True)
        u = eps
        H = _hess(theta)
    if J_bound is not None:
        # the information of the free parameters on the boundary
        scores = scores @ J_bound
        H = J_bound.T @ H @ J_bound

    if free_variance:
        _gxo.warn_if_degenerate(s2, floor["s2"])
    mu = float(theta[0]) if mean else 0.0
    psi_all = np.asarray(theta[int(mean) : int(mean) + n_psi], float)
    psi_hat: Any = None
    if n_psi == 1:
        psi_hat = float(psi_all[0])
    elif n_psi > 1:
        psi_hat = psi_all
    psi_names = ["archm" if lag == 0 else f"archm[L{lag}]" for lag in lag_list]
    rho = np.asarray(theta[j0:jv], float)
    omega = float(theta[jv])
    first = np.asarray(theta[jv + 1 : jv + 1 + q], float)
    gamma_hat = np.asarray(theta[jv + 1 + q : jv + 1 + q + n_g], float)
    beta = theta[jv + 1 + q + n_g : jv + n_var]
    nu = float(theta[-1]) if dist == "t" else None
    # 'egarch' has no alpha: its first block multiplies the signed shock
    alpha = np.zeros(0) if model == "egarch" else first
    first_name = "theta" if model == "egarch" else "alpha"

    param_names = (
        (["mu"] if mean else [])
        + psi_names
        + [f"ar[{k + 1}]" for k in range(n_ar)]
        + ["omega"]
        + [f"{first_name}[{i + 1}]" for i in range(q)]
        + [f"gamma[{i + 1}]" for i in range(n_g)]
        + [f"beta[{j + 1}]" for j in range(p)]
        + (["nu"] if dist == "t" else [])
    )
    on_boundary = [
        nm
        for nm, val in zip(param_names[jv + 1 : jv + n_var], theta[jv + 1 :])
        if model != "egarch"
        and not free_variance
        and not nm.startswith("gamma")
        and val <= 1e-8
    ]
    if on_boundary:
        import warnings

        warnings.warn(
            "garch: the estimate of "
            + ", ".join(on_boundary)
            + " is on the boundary of the parameter space (zero); the "
            "standard errors and tests are not valid there. A lower-order "
            "model fits the data as well.",
            RuntimeWarning,
            stacklevel=2,
        )
    persistence_hat = float(pers_coef @ theta)
    if J_bound is not None:
        import warnings

        warnings.warn(
            "garch: the likelihood keeps rising beyond the stationarity "
            "boundary; the estimate is its maximum subject to "
            + ("alpha + gamma/2 + beta" if model == "gjr" else "alpha + beta")
            + " = 1 (an integrated GARCH). The standard errors are those of "
            "the model with that constraint imposed (as Stata's arch with "
            "constraints()); none covers the direction across the boundary. "
            "Stata's unconstrained arch goes beyond it.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif free_variance and model != "egarch" and persistence_hat >= 1.0:
        import warnings

        warnings.warn(
            f"garch: the persistence is {persistence_hat:.6f} >= 1 "
            "(constraints='positive_variance' does not impose stationarity): "
            "the variance process is not covariance stationary and the "
            "long-run variance does not exist. The standard errors are those "
            "of the unconstrained maximum, as Stata's arch reports them.",
            RuntimeWarning,
            stacklevel=2,
        )
        bound_info = {"stationary": False}
    elif model != "egarch" and persistence_hat > 1.0 - 1e-6:
        import warnings

        warnings.warn(
            f"garch: the persistence is {persistence_hat:.8f}, at the "
            "stationarity boundary; the standard errors of the variance "
            "coefficients are set to NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        bound_info = {
            "stationarity_boundary": True,
            "se_basis": "variance-coefficient standard errors not defined "
            "at the boundary",
        }
    if free_variance and p and model != "egarch":
        root = _gp.warn_if_explosive(np.asarray(beta, float))
        if root is not None:
            bound_info = dict(bound_info or {}, explosive_root=root)
    V_hat: Optional[np.ndarray] = None
    se_vec = np.full(len(theta), np.nan)
    singular = not (np.all(np.isfinite(H)) and np.all(np.isfinite(scores)))
    if not singular:
        try:
            H_inv = np.linalg.inv(H)
            if vce == "oim":
                V = H_inv
            elif vce == "opg":
                V = np.linalg.inv(scores.T @ scores)
            else:
                V = H_inv @ (scores.T @ scores) @ H_inv
            if J_bound is not None:
                V = J_bound @ V @ J_bound.T
            se_vec = np.sqrt(np.clip(np.diag(V), 0.0, None))
            V_hat = (V + V.T) / 2.0
        except np.linalg.LinAlgError:
            singular = True
    if singular:
        import warnings

        warnings.warn(
            "garch: the information matrix at the optimum is singular or "
            "could not be evaluated; standard errors set to NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif bound_info is not None and J_bound is None and not free_variance:
        se_vec[pers_coef != 0] = np.nan
        V_hat = None
    if free_variance and not _gxo.interior_maximum(scores, scale):
        se_vec[:] = np.nan
        V_hat = None
        bound_info = dict(bound_info or {}, interior=False)

    ll = float(ll_t.sum())
    k_params = len(theta)
    aic = -2 * ll + 2 * k_params
    bic = -2 * ll + k_params * np.log(T)
    std_resid = eps / np.sqrt(s2)

    _result = GARCHResult(
        omega=omega,
        alpha=alpha,
        beta=beta,
        mu=mu,
        sigma2=s2,
        residuals=eps,
        std_residuals=std_resid,
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        n=T,
        p=p,
        q=q,
        coef=np.asarray(theta, float),
        se_vec=se_vec,
        param_names=param_names,
        ar=rho,
        nu=nu,
        dist=dist,
        model=model,
        gamma=gamma_hat if n_g else None,
        theta=first if model == "egarch" else None,
        archm=psi_hat,
        in_mean=mean_kind,
        in_mean_lags=tuple(lag_list),
    )
    _result.vce = vce
    _result.presample = presample
    if V_hat is not None and np.all(np.isfinite(V_hat)):
        _result.vcov = pd.DataFrame(V_hat, index=param_names, columns=param_names)
    _result.disturbances = np.asarray(u, float)
    _result.gradient_norm = float(np.max(np.abs(scores.sum(axis=0))))
    if free_variance:
        bound_info = dict(bound_info or {}, constraints="positive_variance")
    _result.constraints = constraints
    if bound_info is not None:
        bound_info["persistence"] = persistence_hat
        _result.diagnostics = bound_info
    if kinked:
        _result.diagnostics = dict(
            _result.diagnostics or {}, shocks_at_kink=kinked
        )  # fmt: skip
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.timeseries.garch",
            params={
                "p": p,
                "q": q,
                "mean": mean,
                "presample": presample,
                "vce": vce,
                "ar": n_ar,
                "dist": dist,
                "model": model,
                "threshold": threshold,
                "in_mean": mean_kind,
                "in_mean_lags": lag_list,
                "constraints": constraints,
            },
            data=None,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _apply_ssc(_result, ssc)


def _apply_ssc(res: GARCHResult, ssc: Optional[str]) -> GARCHResult:
    """Stata's small-sample factor ``N / (N - 1)`` on a robust covariance
    (``ssc='stata'``); the OIM and OPG covariances carry none."""
    res.ssc = ssc
    if ssc != "stata" or res.vce != "robust":
        return res
    factor = res.n / (res.n - 1.0)
    if res.se_vec is not None:
        res.se_vec = np.asarray(res.se_vec, float) * np.sqrt(factor)
    if res.vcov is not None:
        res.vcov = res.vcov * factor
    return res


def _ma_lags(ma: Any) -> Tuple[int, ...]:
    """``ma=`` as a tuple of distinct positive lags in increasing order."""
    if isinstance(ma, (bool, np.bool_)):
        raise MethodIncompatibility("garch: ma= is a lag count or a list of lags.")
    if isinstance(ma, (int, np.integer)):
        if ma < 0:
            raise MethodIncompatibility(
                f"garch: ma={ma!r} must be a non-negative lag count."
            )
        return tuple(range(1, int(ma) + 1))
    try:
        lags = [int(v) for v in ma]
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"garch: ma={ma!r} is not a lag count or a list of lags.",
            recovery_hint="ma=1, or ma=[1, 4] for Stata's ma(1 4).",
        ) from exc
    if any(v < 1 for v in lags) or len(set(lags)) != len(lags):
        raise MethodIncompatibility(
            f"garch: ma={ma!r} must list distinct positive lags.",
            recovery_hint="ma=[1, 4] for Stata's ma(1 4).",
        )
    return tuple(sorted(lags))


def _result_extended(
    y: np.ndarray,
    fit: dict,
    *,
    p: int,
    q: int,
    vce: str,
    presample: str,
    model: str,
    dist: str,
    mean_kind: Optional[str],
    lag_list: List[int],
    constraints: str = "stationary",
    variance_form: str = "multiplicative",
) -> GARCHResult:
    """A :class:`GARCHResult` from the output of the extended path."""
    lay = fit["layout"]
    theta = np.asarray(fit["theta"], float)
    names = fit["names"]
    s2, eps = fit["s2"], fit["eps"]
    ll = float(np.sum(fit["ll_t"]))
    T = int(fit["T"])
    k_free = int(fit["n_free"])
    psi_all = theta[lay.j_psi : lay.j_ar]
    psi_hat: Any = None
    if psi_all.size == 1:
        psi_hat = float(psi_all[0])
    elif psi_all.size > 1:
        psi_hat = np.asarray(psi_all, float)
    first = np.asarray(theta[lay.a_sl], float)
    second = np.asarray(theta[lay.g_sl], float)
    extra = lay.dist_params(theta)
    res = GARCHResult(
        omega=float(np.exp(theta[lay.jv]) if lay.z_exponential else theta[lay.jv]),
        alpha=np.zeros(0) if model == "egarch" else first,
        beta=np.asarray(theta[lay.b_sl], float),
        mu=float(theta[0]) if lay.mean else 0.0,
        sigma2=s2,
        residuals=eps,
        std_residuals=eps / np.sqrt(s2),
        log_likelihood=ll,
        aic=-2 * ll + 2 * k_free,
        bic=-2 * ll + k_free * np.log(T),
        n=T,
        p=p,
        q=q,
        coef=theta,
        se_vec=np.asarray(fit["se"], float),
        param_names=list(names),
        ar=np.asarray(theta[lay.j_ar : lay.j_ma], float),
        nu=float(extra[0]) if extra else None,
        dist=dist,
        model=model,
        gamma=second if (second.size and model != "ngarch") else None,
        theta=first if model == "egarch" else (second if model == "ngarch" else None),
        archm=psi_hat,
        in_mean=mean_kind,
        in_mean_lags=tuple(lag_list),
    )
    res.vce = vce
    res.presample = presample
    if fit["vcov"] is not None and np.all(np.isfinite(fit["vcov"])):
        res.vcov = pd.DataFrame(fit["vcov"], index=names, columns=names)
    res.disturbances = np.asarray(fit["u"], float)
    res.gradient_norm = float(np.max(np.abs(np.sum(fit["scores"], axis=0))))
    res.diagnostics = fit["diagnostics"]
    res.ma = np.asarray(theta[lay.j_ma : lay.jv], float)
    res.ma_lags = lay.ma_lags
    res.delta = lay.delta_of(theta) if model in ("aparch", "tgarch") else None
    res.skew = float(extra[1]) if dist == "skewt" else None
    res.fixed = fit["fixed"] or None
    res.exog_names = lay.x_names
    res.constraints = constraints
    if lay.z_names:
        res.variance_exog_names = lay.z_names
        res.variance_coef = np.asarray(theta[lay.z_sl], float)
        res.variance_form = variance_form
    res.linear_constraints = tuple(fit["linear_constraints"])
    return res


def garch_loglik(
    y: object,
    params: object,
    p: int = 1,
    q: int = 1,
    mean: bool = True,
    presample: str = "stata",
) -> float:
    """Gaussian GARCH(p,q) log-likelihood at given parameters.

    ``params`` is ordered as :attr:`GARCHResult.param_names`. Used to check
    that a reference optimum and ours sit on the same objective.
    """
    mean = _mean_flag(mean, "garch_loglik")
    y = np.asarray(y, dtype=float).ravel()
    th = np.asarray(params, dtype=float)
    _, _, ll_t, _ = _garch_filter(th, y, p, q, mean, presample)
    return float(ll_t.sum())
