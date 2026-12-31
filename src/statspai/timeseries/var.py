"""
Vector Autoregression (VAR) and Granger causality.

Provides VAR estimation, impulse response functions (IRF),
forecast error variance decomposition (FEVD), and Granger causality tests.

Equivalent to Stata's ``var`` / ``vargranger`` and R's ``vars::VAR()``.

References
----------
Lutkepohl, H. (2005).
"New Introduction to Multiple Time Series Analysis."
*Springer*.

Granger, C.W.J. (1969).
"Investigating Causal Relations by Econometric Models and Cross-spectral
Methods."
*Econometrica*, 37(3), 424-438. [@granger1969investigating]
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import require_choice
from .._result_serialize import ResultProtocolMixin
from ..core._collinear import independent_columns
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import require_time_order


class VARResult(ResultProtocolMixin):
    """Results from VAR estimation.

    Returned by :func:`var`; carries coefficient tables, the residual
    covariance, information criteria, and helper methods ``.irf()``,
    ``.granger_test()`` and ``.plot_irf()``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(3)
    >>> T = 200
    >>> x = np.zeros(T); y = np.zeros(T)
    >>> for t in range(1, T):
    ...     x[t] = 0.5 * x[t - 1] + rng.normal()
    ...     y[t] = 0.3 * y[t - 1] + 0.4 * x[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> vr = sp.var(df, variables=["y", "x"], lags=2)
    >>> type(vr).__name__
    'VARResult'
    >>> vr.var_names
    ['y', 'x']
    >>> vr.lags
    2
    >>> print(vr.summary().splitlines()[0])
    Vector Autoregression (VAR)

    References
    ----------
    lutkepohl2005new
    """

    def __init__(
        self,
        coefs: Dict[str, pd.DataFrame],
        se: Dict[str, np.ndarray],
        residuals: pd.DataFrame,
        sigma_u: pd.DataFrame,
        var_names: List[str],
        lags: int,
        n_obs: int,
        aic: float,
        bic: float,
        hqic: float,
        det_sigma: float,
        log_likelihood: float,
        se_df: str = "stata",
    ) -> None:
        self.coefs = coefs  # dict: var_name -> DataFrame of coefficients
        self.se = se
        self.residuals = residuals
        self.sigma_u = sigma_u  # residual covariance matrix
        self.var_names = var_names
        self.lags = lags
        self.n_obs = n_obs
        self.aic = aic
        self.bic = bic
        self.hqic = hqic
        self.det_sigma = det_sigma
        self.log_likelihood = log_likelihood
        self.se_df = se_df
        self._companion: Optional[np.ndarray] = None
        self._B: Optional[np.ndarray] = None
        self._k = len(var_names)
        self._lags = lags
        self._trend: Optional[str] = None
        self._exog: List[str] = []
        self._XtX_inv: Optional[np.ndarray] = None
        self._coef_sigma_u: Optional[np.ndarray] = None
        self._X: Optional[np.ndarray] = None
        self._Y: Optional[np.ndarray] = None
        self._levels: Optional[np.ndarray] = None
        #: labels of the rows of ``_levels`` in the index of the data
        self._index: Optional[pd.Index] = None
        #: the exogenous variables without their lags, and the lag count
        self._exog_base: List[str] = []
        self._exog_lags: int = 0
        #: constraints of ``sp.var(..., constraints=)`` as given, and the
        #: constrained coefficient covariance
        self._constraints: Optional[List[str]] = None
        self._isure: Optional[bool] = None
        self._vcov_full: Optional[np.ndarray] = None
        #: significance level of :meth:`conf_int`
        self.alpha: float = 0.05
        #: final prediction error, |Sigma_ml| ((T + m) / (T - m))^K
        self.fpe: float = float("nan")

    # --- inference -------------------------------------------------------
    @property
    def _small(self) -> bool:
        """Whether the fit uses the small-sample convention (``se_df='r'``):
        residual variance over ``T - m`` and t / F reference distributions.
        The default (``'stata'``) is the large-sample one of Stata's
        ``var``: divisor ``T`` and a normal reference."""
        return str(self.se_df).lower() in {"r", "unbiased"}

    def _stacked(self, column: str) -> pd.Series:
        parts = {
            f"{eq}:{term}": float(value)
            for eq in self.var_names
            for term, value in self.coefs[eq][column].items()
        }
        return pd.Series(parts, dtype=float)

    @property
    def params(self) -> pd.Series:
        """Every coefficient of the system, indexed ``'<equation>:<term>'``."""
        return self._stacked("coef")

    @property
    def std_errors(self) -> pd.Series:
        """Standard errors matching :attr:`params`."""
        return self._stacked("se")

    @property
    def vcov(self) -> Optional[pd.DataFrame]:
        """Covariance matrix of :attr:`params`, ``Sigma_u (x) (X'X)^{-1}``
        with the same divisor as the standard errors (``se_df``), so its
        diagonal is ``std_errors ** 2``. Read by ``sp.lincom`` /
        ``sp.nlcom`` / ``sp.test``, including restrictions across equations.
        """
        names = list(self.params.index)
        if self._vcov_full is not None:
            return pd.DataFrame(self._vcov_full, index=names, columns=names)
        if self._XtX_inv is None or self._coef_sigma_u is None:
            return None
        V = np.kron(
            np.asarray(self._coef_sigma_u, dtype=float),
            np.asarray(self._XtX_inv, dtype=float),
        )
        if V.shape != (len(names), len(names)):
            return None
        return pd.DataFrame(V, index=names, columns=names)

    @property
    def tvalues(self) -> pd.Series:
        """Coefficient over standard error (z ratios unless ``se_df='r'``)."""
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-values: standard normal with ``se_df='stata'``
        (Stata ``var``), ``t(T - m)`` with ``se_df='r'`` (R ``vars``,
        Stata ``var, small``), ``m`` the regressors per equation."""
        ratio = self.tvalues.abs().to_numpy(dtype=float)
        if self._small:
            m = int(self.coefs[self.var_names[0]].shape[0])
            p = 2.0 * stats.t.sf(ratio, self.n_obs - m)
        else:
            p = 2.0 * stats.norm.sf(ratio)
        return pd.Series(p, index=self.params.index)

    def conf_int(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """Confidence limits of :attr:`params`, columns ``lower`` / ``upper``.

        The critical value is the one of :attr:`pvalues`: standard normal
        with ``se_df='stata'`` (Stata ``var``), ``t(T - m)`` with
        ``se_df='r'`` (Stata ``var, dfk small``). ``alpha`` defaults to the
        level given to :func:`var`.
        """
        level = self.alpha if alpha is None else float(alpha)
        if self._small:
            m = int(self.coefs[self.var_names[0]].shape[0])
            crit = float(stats.t.ppf(1.0 - level / 2.0, self.n_obs - m))
        else:
            crit = float(stats.norm.ppf(1.0 - level / 2.0))
        half = crit * self.std_errors
        return pd.DataFrame({"lower": self.params - half, "upper": self.params + half})

    def summary(self) -> str:
        k = len(self.var_names)
        small = self._small
        ref = "t" if small else "z"
        lines = [
            "Vector Autoregression (VAR)",
            "=" * 60,
            f"Lags: {self.lags:<10d} Variables: {k}",
            f"N obs: {self.n_obs:<10d} Log-lik: {self.log_likelihood:.2f}",
            (f"AIC: {self.aic:.4f}   BIC: {self.bic:.4f}   " f"HQIC: {self.hqic:.4f}"),
            (
                "Std. errors: residual variance over T - m; t(T - m) reference"
                if small
                else "Std. errors: residual variance over T; normal reference"
            ),
            "=" * 60,
        ]
        pvalues = self.pvalues
        for var_name in self.var_names:
            lines.append(f"\nEquation: {var_name}")
            lines.append("-" * 60)
            coef_df = self.coefs[var_name]
            lines.append(
                f"{'Variable':<20s} {'Coef':>10s} {'SE':>10s}"
                f" {ref:>8s} {'P>|' + ref + '|':>8s}"
            )
            lines.append("-" * 60)
            for idx, row in coef_df.iterrows():
                t_val = row["coef"] / row["se"] if row["se"] > 0 else np.nan
                p_val = float(pvalues[f"{var_name}:{idx}"])
                lines.append(
                    f"{idx:<20s} {row['coef']:>10.4f} "
                    f"{row['se']:>10.4f} {t_val:>8.3f} {p_val:>8.4f}"
                )
        return "\n".join(lines)

    def irf(
        self,
        periods: int = 20,
        impulse: Optional[str] = None,
        response: Optional[str] = None,
        orthogonal: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Compute impulse response functions (see :func:`irf`)."""
        return irf(
            self,
            periods=periods,
            impulse=impulse,
            response=response,
            orthogonal=orthogonal,
            **kwargs,
        )

    def fevd(
        self,
        periods: int = 20,
        *,
        ci: Optional[str] = None,
        alpha: float = 0.05,
        reps: int = 1000,
        seed: Optional[int] = None,
        boot: str = "kilian",
    ) -> pd.DataFrame:
        """Forecast-error variance decomposition under the Cholesky
        ordering of the variables.

        One row per shock, response and period: the share of the
        ``period``-step forecast-error variance of ``response`` due to the
        orthogonalised innovation of ``shock`` (zero at ``period = 0``, as
        in Stata's ``irf table fevd``). The orthogonalisation uses the same
        residual covariance as :meth:`irf`.

        Parameters
        ----------
        periods : int, default 20
        ci : {None, 'asymptotic', 'bootstrap'}, optional
            Add ``se``, ``lower`` and ``upper``. ``'asymptotic'`` is the
            delta method (Stata's ``irf table fevd, stderr``), with the
            band ``fevd -/+ z se``, which can leave the unit interval.
            ``'bootstrap'`` is the residual bootstrap of :func:`irf` with
            percentile bands, which cannot.
        alpha : float, default 0.05
        reps : int, default 1000
        seed : int, optional
        boot : {'kilian', 'efron'}, default 'kilian'
            The bias-corrected bootstrap, or the plain percentile one (see
            :func:`irf`).

        Notes
        -----
        A share of exactly zero or one (the first-ordered variable one
        step ahead) is on the boundary: its asymptotic standard error is
        zero and no normal band applies to it.
        """
        from .svar import fevd_shares

        names = self.var_names
        k = len(names)
        paths = self.irf(periods=periods, orthogonal=True)["irf"]
        theta = np.zeros((periods + 1, k, k))
        for j, shock in enumerate(names):
            for i, response in enumerate(names):
                theta[:, i, j] = paths[f"{shock} -> {response}"]
        shares = fevd_shares(theta)
        extra: Dict[str, np.ndarray] = {}
        if ci is not None:
            from .._deferred import stats
            from . import irf_bands
            from ._var_constrained import refuse_constrained

            refuse_constrained(self, "fevd(ci=...)")

            if not 0.0 < alpha < 1.0:
                raise MethodIncompatibility("fevd: alpha must be in (0, 1).")
            unbiased = str(self.se_df).lower() in {"r", "unbiased"}
            if self._B is None or self._XtX_inv is None or self._X is None:
                raise MethodIncompatibility(
                    "fevd: this VARResult does not carry its data; re-fit "
                    "with sp.var(...)."
                )
            m = self._B.shape[0]
            sigma = np.asarray(self.sigma_u, dtype=float)
            if unbiased:
                sigma = sigma * self.n_obs / (self.n_obs - m)
            kind = str(ci).lower()
            if kind == "asymptotic":
                se = irf_bands.fevd_se(
                    np.asarray(self._B, float),
                    sigma,
                    np.asarray(self._XtX_inv, float),
                    int(self.n_obs),
                    k,
                    int(self._lags),
                    periods,
                )
                z = float(stats.norm.ppf(1.0 - alpha / 2.0))
                extra = {"se": se, "lower": shares - z * se, "upper": shares + z * se}
            elif kind == "bootstrap":
                if reps < 20:
                    raise MethodIncompatibility(
                        f"fevd: reps={reps} is too few for percentile bands."
                    )
                if boot not in ("efron", "kilian"):
                    raise MethodIncompatibility(
                        "fevd: boot must be 'efron' or 'kilian'."
                    )
                draws = np.stack(
                    [
                        fevd_shares(
                            irf_bands.response_array(
                                Bb, sb, k, int(self._lags), periods, True, False
                            )
                        )
                        for Bb, sb in irf_bands.bootstrap_fits(
                            self, unbiased, reps, seed, boot
                        )
                    ]
                )
                extra = {
                    "se": draws.std(axis=0, ddof=1),
                    "lower": np.quantile(draws, alpha / 2.0, axis=0),
                    "upper": np.quantile(draws, 1.0 - alpha / 2.0, axis=0),
                }
            else:
                raise MethodIncompatibility(
                    f"fevd: ci={ci!r} is not None, 'asymptotic' or 'bootstrap'."
                )
        rows = []
        for j, shock in enumerate(names):
            for i, response in enumerate(names):
                for s in range(periods + 1):
                    row = {
                        "shock": shock,
                        "response": response,
                        "period": s,
                        "fevd": float(shares[s, i, j]),
                    }
                    row.update({key: float(v[s, i, j]) for key, v in extra.items()})
                    rows.append(row)
        return pd.DataFrame(rows)

    def granger_test(self, caused: str, causing: str) -> Dict[str, Any]:
        """Test Granger causality."""
        return granger_causality(self, caused=caused, causing=causing)

    def granger_table(self) -> pd.DataFrame:
        """Granger-causality Wald tests for every equation (Stata
        ``vargranger``)."""
        from ._var_constrained import refuse_constrained
        from .var_diagnostics import granger_table

        refuse_constrained(self, "granger_table()")
        return granger_table(self)

    def lag_exclusion(self) -> pd.DataFrame:
        """Wald tests that a whole lag can be dropped (Stata ``varwle``)."""
        from ._var_constrained import refuse_constrained
        from .var_diagnostics import lag_exclusion

        refuse_constrained(self, "lag_exclusion()")
        return lag_exclusion(self)

    def lm_test(self, lags: int = 2) -> pd.DataFrame:
        """LM test for residual autocorrelation at each lag order up to
        ``lags`` (Stata ``varlmar``)."""
        from ._var_constrained import refuse_constrained
        from .var_diagnostics import lm_autocorrelation

        refuse_constrained(self, "lm_test()")
        return lm_autocorrelation(self, lags=lags)

    def portmanteau(self, lags: int = 16, adjusted: bool = False) -> pd.DataFrame:
        """Multivariate portmanteau test of the residuals up to ``lags``
        (R ``vars::serial.test``, ``type='PT.asymptotic'``, or
        ``'PT.adjusted'`` with ``adjusted=True``); chi-squared with
        ``K^2 (lags - p)`` degrees of freedom. See
        :func:`statspai.timeseries._var_portmanteau.portmanteau`."""
        from ._var_portmanteau import portmanteau

        return portmanteau(self, lags=lags, adjusted=adjusted)

    def normality_test(self, center: bool = True) -> pd.DataFrame:
        """Jarque-Bera, skewness and kurtosis tests of the residuals, by
        equation and for the system (Stata ``varnorm``; the multivariate
        rows of ``vars::normality.test``). ``center=False`` skips removing
        the residual means, which reproduces Stata's ``varnorm`` for a VAR
        without a constant (``trend='n'``); with a constant both agree."""
        from .var_diagnostics import normality_test

        return normality_test(self, center=center)

    def arch_test(self, lags: int = 5) -> pd.DataFrame:
        """Multivariate ARCH-LM test of the residuals (R
        ``vars::arch.test(multivariate.only=TRUE)``, ``lags.multi``).

        The residuals are standardised series by series; ``vech(z_t z_t')``
        is regressed on a constant and ``lags`` of its own lags, and
        ``chi2 = T K (K + 1) R2_m / 2`` with ``R2_m = 1 - 2/(K(K+1))
        tr(Omega_1 Omega_0^{-1})`` is referred to ``chi2(lags K^2 (K+1)^2
        / 4)``; ``T`` counts the rows of the auxiliary regression. Returns
        one row with ``lags``, ``chi2``, ``df`` and ``p``."""
        from ._var_tests import arch_lm

        return arch_lm(np.asarray(self.residuals, float), lags, "VARResult.arch_test")

    def instant_causality(self, cause: Any) -> Dict[str, Any]:
        """Wald test of no instantaneous causality between ``cause`` (a
        variable or a list of them) and the other variables: the
        covariances of their innovations are zero (R
        ``vars::causality(x, cause)$Instant``). ``chi2 = T c' [2 C D+
        (Sigma (x) Sigma) D+' C']^{-1} c`` with ``c`` those covariances,
        ``D+`` the inverse of the duplication matrix; chi-squared with one
        degree of freedom per covariance. Returns a dict with
        ``statistic``, ``df``, ``pvalue``, ``cause`` and ``effect``."""
        from ._var_tests import instant_causality

        return instant_causality(self, cause)

    def fluctuation_test(
        self,
        method: str = "recursive-estimates",
        *,
        bandwidth: float = 0.15,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Fluctuation test of parameter constancy, equation by equation (R
        ``vars::stability``, i.e. ``strucchange::efp`` and ``sctest``).

        Parameters
        ----------
        method : str, default 'recursive-estimates'
            ``'recursive-estimates'`` (``type='RE'`` or ``'fluctuation'``)
            compares the coefficients estimated on the first ``i``
            observations with the full-sample ones, ``i / sqrt(T) (X_i'X_i /
            i)^{1/2} (b_i - b) / sigma``; ``'moving-estimates'`` (``'ME'``)
            uses a rolling window. ``'ols-cusum'``, ``'ols-mosum'``,
            ``'recursive-cusum'`` and ``'recursive-mosum'`` cumulate, or sum
            over a window, the least-squares or the recursive residuals.
            ``'score-cusum'`` and ``'score-mosum'`` do so with the scores of
            the coefficients and of the variance.
        bandwidth : float, default 0.15
            Window of the moving methods as a share of the sample.
        alpha : float, default 0.05
            Level of the column ``reject``.

        Returns
        -------
        pandas.DataFrame
            ``statistic`` (the largest absolute component of the process,
            weighted by the boundary for ``'recursive-cusum'``) and
            ``pvalue`` per equation, from independent Brownian bridges or
            motions, one per coordinate; ``reject`` for the methods other
            than the default. ``attrs['process']`` holds the processes. The
            laws of the windowed methods are simulated (20,000 paths).
            ``strucchange`` interpolates a table of upper quantiles instead,
            so its p-values of these methods above about 0.1 are too small,
            and it scales the recursive MOSUM by ``sum (w - mean w)^2 /
            (m - k)`` where the recursive CUSUM, and this method, use the
            variance of the ``m`` recursive residuals.
        """
        if method == "recursive-estimates":
            from ._var_tests import fluctuation

            return fluctuation(self)
        from ._var_stability import equation_stability

        if self._X is None or self._Y is None:
            raise MethodIncompatibility(
                "fluctuation_test: this VARResult does not carry its data.",
                recovery_hint="Re-fit with sp.var(...).",
            )
        return equation_stability(
            np.asarray(self._X, dtype=float),
            np.asarray(self._Y, dtype=float),
            [str(v) for v in self.var_names],
            [str(v) for v in self.coefs[self.var_names[0]].index],
            method,
            bandwidth,
            alpha,
        )

    def autocov(
        self, lags: int = 12, sigma_df: Optional[str] = None
    ) -> Dict[int, pd.DataFrame]:
        """Theoretical autocovariances ``Gamma_l = E[z_t z_{t-l}']``,
        ``l = 0 .. lags``, of the fitted VAR (``MTS::VARMAcov`` at the
        estimates), from the lag coefficients and the residual covariance
        with divisor ``T`` (``sigma_df='ml'``) or ``T - m``
        (``'unbiased'``); default: the fit's ``se_df``. See
        :func:`statspai.var_autocov`."""
        from ._var_tests import var_autocov

        if self._B is None:
            raise MethodIncompatibility(
                "autocov: this VARResult does not carry its coefficients; "
                "re-fit with sp.var(...)."
            )
        k, p = self._k, self._lags
        B = np.asarray(self._B, dtype=float)
        phi = [B[j * k : (j + 1) * k, :].T for j in range(p)]
        sigma = np.asarray(self.sigma_u, dtype=float)
        key = (
            sigma_df if sigma_df is not None else ("unbiased" if self._small else "ml")
        )
        if key == "unbiased":
            sigma = sigma * self.n_obs / (self.n_obs - B.shape[0])
        elif key != "ml":
            raise MethodIncompatibility(
                f"autocov: sigma_df must be 'ml' or 'unbiased', got {sigma_df!r}."
            )
        return var_autocov(phi, sigma, lags, names=self.var_names)

    def stability(self) -> pd.DataFrame:
        """Eigenvalues of the companion matrix (Stata ``varstable``);
        ``attrs['stable']`` is True when all lie inside the unit circle."""
        from .var_diagnostics import stability

        return stability(self)

    def equation_table(self) -> pd.DataFrame:
        """Root MSE, R-squared and Wald chi-squared of each equation."""
        from .var_diagnostics import equation_table

        return equation_table(self)

    def forecast(
        self,
        steps: int = 1,
        alpha: float = 0.05,
        *,
        sigma_df: Optional[str] = None,
        param_uncertainty: bool = False,
        exog: Any = None,
        dynamic: Any = None,
    ) -> pd.DataFrame:
        """Dynamic forecasts ``steps`` periods past the sample, or from a
        period inside it (``dynamic=``).

        The standard errors take the coefficients as known unless
        ``param_uncertainty=True``, which adds the asymptotic variance of
        the estimated coefficients (Stata ``fcast compute``). The residual
        covariance has divisor ``T`` or ``T - m`` as the fit's ``se_df``
        says (``sigma_df=`` overrides it); ``se_df='r'`` reproduces
        ``vars::predict``.

        Parameters
        ----------
        steps : int, default 1
        alpha : float, default 0.05
        sigma_df : {'ml', 'unbiased'}, optional
        param_uncertainty : bool, default False
        exog : DataFrame or array-like, optional
            Future values of the exogenous variables, ``steps`` rows by one
            column per variable of ``sp.var(exog=)``: a DataFrame with those
            column names, or an array in that order (R ``vars::predict(
            dumvar=)``; Stata reads them from the rows after the sample).
            Required when the model has exogenous variables, refused when
            it has none. The values are treated as known: they add nothing
            to the forecast standard errors. With ``exog_lags=`` give the
            variables themselves; their lags are filled in.
        dynamic : index label, optional
            First period to forecast, a label of the index of the data
            inside the estimation sample (Stata ``fcast compute,
            dynamic()``): observed values are used before it and forecasts
            from it on. ``exog`` then covers only the periods after the
            sample. ``attrs['periods']`` lists the labels of the in-sample
            horizons.
        """
        from .var_diagnostics import forecast

        return forecast(
            self,
            steps=steps,
            alpha=alpha,
            sigma_df=sigma_df,
            param_uncertainty=param_uncertainty,
            exog=exog,
            dynamic=dynamic,
        )

    def predict(self, kind: str = "xb") -> pd.DataFrame:
        """One-step predictions on the estimation sample (Stata ``predict``
        after ``var``), one column per equation.

        Parameters
        ----------
        kind : {'xb', 'residuals', 'stdp'}, default 'xb'
            Fitted values, residuals, or the standard error of the linear
            prediction ``sqrt(x_t' V_i x_t)`` with ``V_i`` the covariance of
            the coefficients of equation ``i``. It does not include the
            innovation variance, so it is not a forecast standard error
            (see :meth:`forecast`).
        """
        from ._var_predict import var_predict

        return var_predict(self, kind)

    def plot_irf(
        self,
        periods: int = 20,
        orthogonal: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Plot impulse response functions."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        k = len(self.var_names)
        irf_result = self.irf(periods=periods, orthogonal=orthogonal)
        irfs = irf_result["irf"]

        fig, axes = plt.subplots(k, k, figsize=(4 * k, 3 * k), squeeze=False)
        for i, resp in enumerate(self.var_names):
            for j, imp in enumerate(self.var_names):
                ax = axes[i][j]
                key = f"{imp} -> {resp}"
                if key in irfs:
                    ax.plot(range(periods + 1), irfs[key], "b-", lw=1.5)
                    ax.axhline(0, color="gray", ls="--", lw=0.5)
                ax.set_title(key, fontsize=9)
                if i == k - 1:
                    ax.set_xlabel("Period")
        plt.tight_layout()
        return fig


def _consecutive_rows(frame: pd.DataFrame, who: str) -> pd.DataFrame:
    """The complete rows of ``frame``, which must be one unbroken stretch.

    Rows with a missing value at the start or the end are trimmed. One
    strictly inside the sample is refused: lags and differences are taken
    between adjacent rows, so dropping it would pair the observations on
    either side of the gap as if they were consecutive.

    A date or period index is checked first (``require_time_order``): out
    of order, repeated dates and a skipped period of a regular series are
    refused, for the same reason.
    """
    require_time_order(frame.index, fn=who)
    ok = frame.notna().all(axis=1).to_numpy()
    if not ok.any():
        raise DataInsufficient(
            f"{who}: no row has every variable observed.",
            recovery_hint="Check the columns for missing values.",
        )
    kept = np.flatnonzero(ok)
    first, last = int(kept[0]), int(kept[-1])
    holes = np.flatnonzero(~ok[first : last + 1]) + first
    if holes.size:
        raise MethodIncompatibility(
            f"{who}: {holes.size} row(s) inside the sample have a missing "
            f"value (first at position {int(holes[0])}, index label "
            f"{frame.index[int(holes[0])]!r}; the complete rows run from "
            f"position {first} to {last}). Lags and differences are taken "
            "between adjacent rows, so dropping a row would pair the "
            "observations on either side of the gap.",
            recovery_hint="Use a stretch of the sample without gaps, or "
            "fill the missing values before calling.",
            diagnostics={
                "n_missing_rows": int(holes.size),
                "positions": holes[:20].tolist(),
            },
        )
    # what is left has no gap, so this is the trimmed stretch (and the same
    # memory layout the estimators have always been handed)
    return frame.dropna()


def _refuse_repeated_dates(col: pd.Series, time: str, who: str) -> None:
    """Refuse a ``time=`` column in which a value occurs more than once:
    one series has one observation per date, and a sort cannot order the
    rows that share one. Dates (or periods) that skip a period of a
    monthly, quarterly, annual or weekly series are refused as well
    (``require_time_order``)."""
    repeated = col.duplicated(keep=False)
    if repeated.any():
        first = col[repeated].iloc[0]
        raise MethodIncompatibility(
            f"{who}: the time column {time!r} has repeated values "
            f"({int(repeated.sum())} rows share a date with another row; "
            f"first: {first!r}).",
            recovery_hint="Pass one row per period; for a panel, fit each "
            "unit separately.",
            diagnostics={"n_repeated_rows": int(repeated.sum())},
        )
    # the rows are about to be sorted on this column: its dates must not
    # skip a period of a regular series either
    require_time_order(pd.Index(col.dropna()).sort_values(), fn=who)


def _require_independent_series(
    values: np.ndarray,
    names: Any,
    who: str,
    *,
    constant: bool = True,
) -> None:
    """Refuse a system whose series are linearly dependent.

    Two cases, both of which make the moment matrices of a VAR-type model
    singular: a series that is constant or a linear combination of the
    others (a duplicated column), and one that is a deterministic function
    of its own past (a ``year`` column picked up with ``variables=None``
    equals its lag plus one, so its equation fits exactly and the residual
    covariance has no inverse).
    """
    values = np.asarray(values, dtype=float)
    T, K = values.shape
    labels = [str(v) for v in names]
    if T <= K + 1:
        return  # too short to tell; the caller's sample-size check speaks
    _, dependent = independent_columns(
        np.column_stack([np.ones(T), values]), ["_cons"] + labels
    )
    if not dependent and T - 1 > 2 * K + 1:
        stack = [np.ones((T - 1, 1))] if constant else []
        _, dependent = independent_columns(
            np.column_stack(stack + [values[:-1], values[1:]]),
            (["_cons"] if constant else []) + [f"L1.{v}" for v in labels] + labels,
        )
    if dependent:
        raise MethodIncompatibility(
            f"{who}: the series are linearly dependent ("
            + "; ".join(f"{o['variable']}: {o['reason']}" for o in dependent[:6])
            + "), so the moment matrices are singular.",
            recovery_hint="Drop the redundant series (with variables=None "
            "every numeric column is used, a year or counter column "
            "included); the model is defined for linearly independent "
            "variables.",
            diagnostics={"omitted": dependent},
        )


def _lag_matrix(data: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Create lagged matrix for VAR estimation."""
    n, k = data.shape
    Y = data[lags:]  # dependent (T-p) x k
    X_parts = []
    for lag in range(1, lags + 1):
        X_parts.append(data[lags - lag : n - lag])
    X = np.hstack(X_parts)
    # Add constant
    X = np.column_stack([X, np.ones(X.shape[0])])
    return Y, X


def var(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    lags: int = 1,
    trend: str = "c",
    alpha: float = 0.05,
    se_df: str = "stata",
    exog: Optional[List[str]] = None,
    constraints: Optional[Any] = None,
    isure: bool = True,
    exog_lags: int = 0,
) -> VARResult:
    """
    Estimate a Vector Autoregression (VAR) model.

    Equivalent to Stata's ``var y1 y2, lags(1/p)`` and R's ``vars::VAR()``.

    Parameters
    ----------
    data : pd.DataFrame
        Time series data.
    variables : list of str, optional
        Variable names. If None, uses all numeric columns.
    lags : int, default 1
        Number of lags.
    trend : str, default 'c'
        Trend: 'c' (constant), 'ct' (constant + trend), 'n' (none).
        The trend of ``'ct'`` counts the estimation sample: it is 1 at the
        first observation that is estimated on (row ``lags + 1`` of the
        data), 2 at the next, and so on. See Notes.
    alpha : float, default 0.05
        Significance level.
    se_df : {'stata', 'ml', 'r', 'unbiased'}, default 'stata'
        Residual-variance denominator for coefficient standard errors.
        ``'stata'``/``'ml'`` uses ``T`` and matches Stata ``var`` default
        conditional-MLE standard errors. ``'r'``/``'unbiased'`` uses
        ``T - k_params`` and matches the equation-by-equation ``lm()``
        standard errors returned inside R ``vars::VAR()``.

    exog : list of str, optional
        Exogenous variables that enter every equation contemporaneously
        (Stata's ``var ..., exog()``): a quadratic trend, seasonal dummies,
        a policy indicator. Their coefficients are listed after the lags.
        Impulse responses are unaffected by them; ``forecast`` needs
        their future values (``result.forecast(steps, exog=...)``). A row in
        which only an exogenous variable is missing is not estimated on but
        still supplies lags to the rows after it, as in Stata.
    constraints : str, list of str or dict, optional
        Linear equality constraints on the coefficients (Stata's ``var ...,
        constraints()``, and ``svar ..., varconstraints()`` when the result
        is passed to :func:`statspai.svar`). Each is a string such as
        ``"[fedfunds]L.inflation = 0.375"`` (Stata syntax) or
        ``"fedfunds:L1.inflation = 0.375"`` (the index of ``params``), or a
        linear combination ``"[y]L.x - [y]L2.x = 0"``; a dict maps
        coefficient names to values. The system is then estimated by
        seemingly unrelated regression and ``vcov`` is the constrained
        covariance. Granger and lag-exclusion tables, ``lm_test`` and
        confidence bands of ``irf`` / ``fevd`` assume the unconstrained OLS
        fit and refuse.
    isure : bool, default True
        With ``constraints``: iterate the SUR estimator to convergence (the
        constrained maximum-likelihood estimate, Stata's default) or stop
        after the two-step feasible GLS (``False``, Stata's ``noisure``).
    exog_lags : int, default 0
        Also include this many lags of every ``exog`` variable, labelled
        ``L1.<x>``, ... : the VARX(p, s) model of R ``MTS::VARX``.
        :func:`statspai.varsoc` with ``exog_lags=`` chooses both orders.

    Returns
    -------
    VARResult
        VAR estimation results with .irf(), .granger_test(), .plot_irf().

    Notes
    -----
    Origin of the time trend. With ``trend='ct'`` the trend regressor is
    ``1, 2, ..., T`` over the ``T`` rows that are estimated on. R's
    ``vars::VAR(type='both')`` numbers the same rows ``lags + 1, ..., lags +
    T`` (it counts from the first row of the data). The two designs span the
    same space, so the lag coefficients, the trend coefficient, the
    residuals, the standard errors of everything but the constant and all
    forecasts are identical; only the constant differs:
    ``_cons(statspai) = _cons(vars) + lags * _trend``. To reproduce the
    constant of ``vars`` (or of Stata's ``var ..., exog(t)`` with a trend
    variable ``t`` of your own), fit with ``trend='c'`` and pass that trend
    column through ``exog=``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(3)
    >>> T = 200
    >>> x = np.zeros(T); y = np.zeros(T)
    >>> for t in range(1, T):
    ...     x[t] = 0.5 * x[t - 1] + rng.normal()
    ...     y[t] = 0.3 * y[t - 1] + 0.4 * x[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> result = sp.var(df, variables=["y", "x"], lags=2)
    >>> result.var_names
    ['y', 'x']
    >>> result.lags
    2
    >>> fig = result.plot_irf()  # doctest: +SKIP
    """
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    se_df_key = str(se_df).lower()
    if se_df_key not in {"stata", "ml", "r", "unbiased"}:
        raise ValueError("se_df must be one of {'stata', 'ml', 'r', 'unbiased'}")

    exog_names = [str(v) for v in (exog or [])]
    missing = [v for v in exog_names if v not in data.columns]
    if missing or set(exog_names) & set(variables):
        raise MethodIncompatibility(
            f"sp.var: exog={exog_names} must name columns of the data that "
            "are not among the endogenous variables.",
            recovery_hint="Check the names passed to exog=.",
        )
    exog_base = list(exog_names)
    if exog_lags:
        from ._var_exog import with_exog_lags

        data, exog_names = with_exog_lags(data, exog_base, exog_lags, "sp.var")
    if trend not in ("c", "ct", "n"):
        raise MethodIncompatibility(
            f"sp.var: trend must be 'c' (constant), 'ct' (constant and "
            f"linear trend) or 'n' (neither), got {trend!r}.",
            recovery_hint="Other deterministic terms go in exog=.",
        )
    if isinstance(lags, bool) or int(lags) != lags or lags < 1:
        raise MethodIncompatibility(
            f"sp.var: lags must be a positive integer, got {lags!r}.",
            recovery_hint="A VAR needs at least one lag; choose the order "
            "with sp.varsoc.",
        )
    lags = int(lags)
    from ._var_exog import estimation_sample, sample_start

    var_data, exog_data = estimation_sample(
        data, list(variables), exog_names, lags, "sp.var"
    )
    var_names = list(variables)
    n, k = var_data.shape
    if n <= lags:
        raise DataInsufficient(
            f"sp.var: {n} complete observation(s) for {lags} lag(s).",
            recovery_hint="Use a longer series or fewer lags.",
        )

    Y, X = _lag_matrix(var_data, lags)
    T = Y.shape[0]

    if trend == "ct":
        X = np.column_stack([X, np.arange(1, T + 1)])
    elif trend == "n":
        X = X[:, :-1]  # remove constant
    if exog_names:
        X = np.column_stack([X, exog_data])

    # Each equation needs residual degrees of freedom and a design of full
    # column rank: with T <= m the fit is exact, and with dependent columns
    # (a variable that is a multiple of another, an exog column that repeats
    # the constant) the coefficients are not identified.
    reg_names = [f"L{lag}.{v}" for lag in range(1, lags + 1) for v in var_names]
    reg_names += {"c": ["_cons"], "ct": ["_cons", "_trend"], "n": []}[trend]
    reg_names += exog_names
    if T <= X.shape[1]:
        raise DataInsufficient(
            f"sp.var: {T} usable observation(s) for {X.shape[1]} "
            "coefficient(s) per equation; the system is saturated.",
            recovery_hint="Use fewer lags or variables, or a longer series.",
            diagnostics={"n_obs": int(T), "n_regressors": int(X.shape[1])},
        )
    _, dependent = independent_columns(X, reg_names)
    if dependent:
        raise MethodIncompatibility(
            "sp.var: the regressors are perfectly collinear ("
            + "; ".join(f"{o['variable']}: {o['reason']}" for o in dependent[:6])
            + "), so the coefficients are not identified.",
            recovery_hint="Drop the redundant variable (a series that is a "
            "linear combination of the others, or an exog column that "
            "repeats the constant).",
            diagnostics={"omitted": dependent},
        )
    _require_independent_series(var_data, var_names, "sp.var", constant=trend != "n")

    # OLS for each equation, by QR. The normal equations square the
    # condition number: on series in levels with a constant (values near
    # 1000) inverting X'X left the coefficients right to eight digits only,
    # an error that dynamic forecasts of a persistent system amplify.
    Q_x, R_x = np.linalg.qr(X)
    R_inv = np.linalg.solve(R_x, np.eye(R_x.shape[0]))
    XtX_inv = R_inv @ R_inv.T
    B = R_inv @ (Q_x.T @ Y)  # (kp+1) x k

    residuals = Y - X @ B
    rss = residuals.T @ residuals
    sigma_u = rss / T

    # Build coefficient tables
    coefs = {}
    se_dict = {}
    n_params = X.shape[1]
    if se_df_key in {"r", "unbiased"}:
        if T <= n_params:
            raise ValueError(
                "Cannot use se_df='r'/'unbiased' when T <= number of " "VAR regressors"
            )
        coef_sigma_u = rss / (T - n_params)
    else:
        coef_sigma_u = sigma_u

    for eq_idx, var_name in enumerate(var_names):
        eq_resid_var = coef_sigma_u[eq_idx, eq_idx]
        eq_se = np.sqrt(eq_resid_var * np.diag(XtX_inv))

        # Build index names
        idx_names = []
        for lag in range(1, lags + 1):
            for v in var_names:
                idx_names.append(f"L{lag}.{v}")
        if trend in ["c", "ct"]:
            idx_names.append("_cons")
        if trend == "ct":
            idx_names.append("_trend")
        idx_names.extend(exog_names)

        coef_df = pd.DataFrame(
            {
                "coef": B[:, eq_idx],
                "se": eq_se,
            },
            index=idx_names,
        )
        coefs[var_name] = coef_df
        se_dict[var_name] = eq_se

    n_cns = 0
    constraint_text: Optional[List[str]] = None
    vcov_full: Optional[np.ndarray] = None
    if constraints is not None:
        from ._var_constrained import fit_constrained, parse_constraints

        if se_df_key in {"r", "unbiased"}:
            raise MethodIncompatibility(
                "sp.var: se_df='r' has no counterpart under constraints=; the "
                "constrained fit is maximum likelihood (divisor T).",
                recovery_hint="Leave se_df at 'stata' with constraints=.",
            )

        param_names = [
            f"{eq}:{t}" for eq in var_names for t in coefs[var_names[0]].index
        ]
        C, q, constraint_text = parse_constraints(constraints, param_names)
        cfit = fit_constrained(X, Y, C, q, isure=bool(isure))
        B = cfit["B"]
        residuals = Y - X @ B
        sigma_u = cfit["sigma"]
        vcov_full = cfit["vcov"]
        n_cns = int(cfit["rank"])
        coef_sigma_u = sigma_u
        se_all = np.sqrt(np.clip(np.diag(vcov_full), 0.0, None))
        for eq_idx, var_name in enumerate(var_names):
            eq_se = se_all[eq_idx * n_params : (eq_idx + 1) * n_params]
            coefs[var_name] = pd.DataFrame(
                {"coef": B[:, eq_idx], "se": eq_se}, index=coefs[var_name].index
            )
            se_dict[var_name] = eq_se

    # Information criteria
    det_sigma = np.linalg.det(sigma_u)
    log_lik = -(T * k / 2) * (1 + np.log(2 * np.pi)) - (T / 2) * np.log(det_sigma)
    n_total_params = k * n_params
    aic = -2 * log_lik / T + 2 * n_total_params / T
    bic = -2 * log_lik / T + np.log(T) * n_total_params / T
    hqic = -2 * log_lik / T + 2 * np.log(np.log(T)) * n_total_params / T

    result = VARResult(
        coefs=coefs,
        se=se_dict,
        residuals=pd.DataFrame(residuals, columns=var_names),
        sigma_u=pd.DataFrame(sigma_u, index=var_names, columns=var_names),
        var_names=var_names,
        lags=lags,
        n_obs=T,
        aic=aic,
        bic=bic,
        hqic=hqic,
        det_sigma=det_sigma,
        log_likelihood=log_lik,
        se_df=se_df_key,
    )

    # Store for IRF computation
    result._B = B
    result._k = k
    result._lags = lags
    result._trend = trend
    result.alpha = float(alpha)
    result._exog = exog_names
    result._exog_base, result._exog_lags = exog_base, int(exog_lags)
    start = sample_start(data, variables, exog_names, lags)
    result._index = data.index[start : start + len(var_data)]
    # Store (X'X)^{-1} so granger_causality can form the proper coefficient
    # covariance σ²·(X'X)^{-1} for its Wald test (not just the SE diagonal).
    result._XtX_inv = XtX_inv
    result._coef_sigma_u = coef_sigma_u
    result._X, result._Y, result._levels = X, Y, var_data
    # Stata's FPE uses the average number of free parameters per equation
    m_bar = n_params - n_cns / k
    result.fpe = float(det_sigma * ((T + m_bar) / (T - m_bar)) ** k)
    if constraint_text is not None:
        result._XtX_inv = None
        result._constraints = constraint_text
        result._isure = bool(isure)
        result._vcov_full = vcov_full

    return result


def granger_causality(
    var_result: Optional[VARResult] = None,
    data: Optional[pd.DataFrame] = None,
    caused: Optional[str] = None,
    causing: Optional[str] = None,
    lags: Optional[int] = None,
    id: Optional[str] = None,
    time: Optional[str] = None,
    se_df: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Granger causality test.

    Tests whether ``causing`` variable Granger-causes ``caused`` variable.

    Parameters
    ----------
    var_result : VARResult, optional
        Pre-estimated VAR model.
    data : pd.DataFrame, optional
        Data (if var_result not provided).
    caused : str
        Variable being tested for causation.
    causing : str or list of str
        Variable(s) hypothesised to cause; a list tests all their lags
        jointly (Stata ``vargranger``'s ``ALL`` row when it lists every
        other variable).
    lags : int, optional
        Number of lags (if fitting new VAR).
    id, time : str, optional
        Unit and period columns of a panel in ``data``: the
        Dumitrescu-Hurlin test (``plm::pgrangertest``, Stata ``xtgcause``),
        one regression per unit with its own coefficients, averaging the
        unit Wald statistics. Returns ``W_bar``, ``Z_bar``, ``Z_tilde`` (the
        fixed-``T`` version, whose two-sided p-value is ``p_value``) with
        their p-values and the per-unit statistics in ``individual``.
        ``lags`` defaults to 1.
    se_df : {'stata', 'ml', 'r', 'unbiased'}, optional
        Residual-variance divisor of the VAR fitted from ``data=``, passed
        to :func:`var`: ``'stata'`` / ``'ml'`` (divisor ``T``, the default,
        Stata ``var``) or ``'r'`` / ``'unbiased'`` (divisor ``T - m``,
        Stata ``var, small dfk``). With ``se_df='r'`` the ``F_stat`` is the
        classical F of statsmodels ``grangercausalitytests`` (its
        ``ssr_ftest``). With ``var_result=`` the fitted model's ``se_df``
        is used; a different value here is refused.

    Returns
    -------
    dict
        Keys: 'F_stat', 'p_value', 'df1', 'df2', 'chi2', 'chi2_p_value',
        'caused', 'causing', 'reject'. ``chi2`` is the Wald statistic ``W``
        with its ``chi2(df1)`` p-value (Stata ``vargranger`` after ``var``);
        ``F_stat = W / df1`` is referred to ``F(df1, T - m)`` (Stata
        ``vargranger`` after ``var, small``). The residual variance in ``W``
        follows the fitted model's ``se_df``: ``'stata'`` (divisor ``T``) or
        ``'r'`` (divisor ``T - m``, Stata ``var, small dfk``). ``reject``
        uses the F p-value at 5%.

    Examples
    --------
    ``x`` Granger-causes ``y`` by construction, but not vice versa:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(5)
    >>> T = 200
    >>> x = np.zeros(T)
    >>> y = np.zeros(T)
    >>> for t in range(1, T):
    ...     x[t] = 0.5 * x[t - 1] + rng.normal()
    ...     y[t] = 0.3 * y[t - 1] + 0.4 * x[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> vr = sp.var(df, variables=["y", "x"], lags=2)
    >>> gc = sp.granger_causality(vr, caused="y", causing="x")
    >>> print(gc["p_value"] < 0.05)  # x helps predict y
    True

    Or fit the VAR implicitly from data:

    >>> gc2 = sp.granger_causality(data=df, caused="x", causing="y", lags=2)
    >>> print(gc2["reject"])  # y does not Granger-cause x
    False

    References
    ----------
    [@granger1969investigating],
    [@dumitrescu2012testing]
    """
    if caused is None or causing is None:
        raise MethodIncompatibility(
            "granger_causality requires both caused=... and causing=....",
            diagnostics={"caused": caused, "causing": causing},
        )

    if id is not None or time is not None:
        if var_result is not None or data is None or id is None or time is None:
            raise MethodIncompatibility(
                "granger_causality: the panel (Dumitrescu-Hurlin) test needs "
                "data=, id= and time=, and no var_result.",
                recovery_hint="Pass the long panel as data= with its unit "
                "column as id= and period column as time=.",
            )
        if se_df is not None:
            raise MethodIncompatibility(
                "granger_causality: se_df= applies to the VAR test, not to the "
                "panel (Dumitrescu-Hurlin) test.",
                recovery_hint="Drop se_df=.",
            )
        from ._dh_granger import dumitrescu_hurlin

        return dumitrescu_hurlin(
            data, caused=caused, causing=causing, lags=lags, id=id, time=time
        )

    if var_result is None:
        if data is None:
            raise MethodIncompatibility("Provide var_result or data")
        if lags is None:
            lags = 1
        causing_vars = [causing] if isinstance(causing, str) else list(causing)
        var_result = var(
            data,
            variables=[caused] + causing_vars,
            lags=lags,
            se_df="stata" if se_df is None else se_df,
        )
    elif se_df is not None:
        convention = {"stata": "ml", "ml": "ml", "r": "r", "unbiased": "r"}
        if convention.get(str(se_df).lower()) != convention.get(
            str(var_result.se_df).lower()
        ):
            raise MethodIncompatibility(
                f"granger_causality: se_df={se_df!r} differs from the fitted "
                f"VAR's se_df={var_result.se_df!r}.",
                recovery_hint="Refit with sp.var(..., se_df=...) or drop se_df=.",
            )

    k = var_result._k
    p = var_result._lags
    T = var_result.n_obs
    var_names = var_result.var_names

    causing_list = [causing] if isinstance(causing, str) else list(causing)
    if caused in causing_list:
        raise MethodIncompatibility(
            "granger_causality: 'causing' must not contain the caused variable."
        )
    causing_idx = [var_names.index(c) for c in causing_list]

    # Lags of every causing variable in the caused equation
    restrict_indices = []
    for lag in range(p):
        for ci in causing_idx:
            restrict_indices.append(lag * k + ci)

    coef_df = var_result.coefs[caused]
    coefs_all = coef_df["coef"].values
    R = np.zeros((len(restrict_indices), len(coefs_all)))
    for i, ri in enumerate(restrict_indices):
        R[i, ri] = 1

    r = R @ coefs_all
    coef_sigma_u = getattr(var_result, "_coef_sigma_u", var_result.sigma_u)
    if isinstance(coef_sigma_u, pd.DataFrame):
        sigma2 = coef_sigma_u.loc[caused, caused]
    else:
        sigma2 = coef_sigma_u[var_names.index(caused), var_names.index(caused)]

    # Coefficient covariance for the `caused` equation is σ²_caused·(X'X)^{-1},
    # where X is the stacked lagged-regressor design matrix. The full matrix
    # (not just its diagonal) is required because the restricted coefficients
    # — the p lags of `causing` — are mutually correlated.
    from ._var_constrained import refuse_constrained

    refuse_constrained(var_result, "granger_causality")
    XtX_inv = getattr(var_result, "_XtX_inv", None)
    if XtX_inv is None:
        raise MethodIncompatibility(
            "This VARResult predates the Granger covariance fix and does not "
            "carry (X'X)^{-1}. Re-fit the model with sp.var(...) and retry."
        )
    V = sigma2 * np.asarray(XtX_inv)

    # Wald statistic W = (Rβ)'(R V R')^{-1}(Rβ).
    #   chi2 = W ~ chi2(q)            (Stata ``vargranger`` after ``var``)
    #   F    = W / q ~ F(q, T - m)    (Stata ``vargranger`` after ``var, small``)
    mid = R @ V @ R.T
    try:
        W = float(r @ np.linalg.solve(mid, r))
    except np.linalg.LinAlgError:
        W = np.nan
    df1 = len(restrict_indices)
    F_stat = W / df1
    df2 = T - len(coefs_all)
    p_value = stats.f.sf(F_stat, df1, df2) if np.isfinite(F_stat) else np.nan
    chi2_p = stats.chi2.sf(W, df1) if np.isfinite(W) else np.nan

    return {
        "F_stat": F_stat,
        "p_value": p_value,
        "df1": df1,
        "df2": df2,
        "chi2": W,
        "chi2_p_value": chi2_p,
        "caused": caused,
        "causing": causing,
        "reject": p_value < 0.05 if np.isfinite(p_value) else None,
    }


def irf(
    var_result: VARResult,
    periods: int = 20,
    impulse: Optional[str] = None,
    response: Optional[str] = None,
    orthogonal: bool = True,
    cumulative: bool = False,
    sigma_df: Optional[str] = None,
    *,
    ci: Optional[str] = None,
    alpha: float = 0.05,
    reps: int = 1000,
    seed: Optional[int] = None,
    boot: str = "kilian",
) -> Dict[str, Any]:
    """
    Compute impulse response functions from VAR.

    Simple responses are the MA coefficients ``Phi_s`` of the VAR;
    orthogonalised responses are ``Phi_s P`` with ``P`` the lower Cholesky
    factor of the residual covariance (variable order = Cholesky order).

    Parameters
    ----------
    var_result : VARResult
        Estimated VAR model.
    periods : int, default 20
        Number of periods for IRF.
    impulse : str, optional
        Impulse variable (if None, all).
    response : str, optional
        Response variable (if None, all).
    orthogonal : bool, default True
        Orthogonalized (Cholesky) IRF.
    cumulative : bool, default False
        Return cumulative responses ``sum_{j<=s}`` (Stata ``cirf`` /
        ``coirf``; ``vars::irf(cumulative = TRUE)``).
    sigma_df : {'ml', 'unbiased'}, optional
        Divisor of the residual covariance that the orthogonalisation uses:
        ``'ml'`` = ``T`` (Stata ``irf create`` after ``var``), ``'unbiased'``
        = ``T - m`` with ``m`` regressors per equation (``vars::Psi``, and
        Stata after ``var, dfk``). Default follows the fitted model's
        ``se_df`` (``'stata'``/``'ml'`` -> ``'ml'``, ``'r'``/``'unbiased'`` ->
        ``'unbiased'``). Irrelevant when ``orthogonal=False``.
    ci : {None, 'asymptotic', 'bootstrap'}, optional
        Add standard errors and a band. ``'asymptotic'``: delta method on
        the joint normal limit of the coefficients and the residual
        covariance (Stata's ``irf create`` standard errors). ``'bootstrap'``:
        residual bootstrap, the series regenerated recursively from its
        first ``lags`` observations and the VAR re-estimated (``irf create,
        bs``; ``vars::irf(boot = TRUE)``).
    alpha : float, default 0.05
        The band has nominal pointwise coverage ``1 - alpha``.
    reps : int, default 1000
        Bootstrap replications.
    seed : int, optional
        Seed of the bootstrap draws.
    boot : {'kilian', 'efron', 'hall'}, default 'kilian'
        Bootstrap band. ``'kilian'`` is the bias-corrected bootstrap: it
        first estimates the small-sample bias of the lag coefficients from
        ``reps`` samples, then draws ``reps`` more from the bias-corrected
        VAR and corrects each of their estimates, with percentile bands.
        ``'efron'`` is the plain percentile interval (the quantiles of the
        replicates, which is what Stata's ``irf create, bs`` and ``vars``
        report). ``'hall'`` reflects those quantiles about the estimate.
        The default costs twice the fits and departs from the two
        reference programs because their band undercovers: in a bivariate
        VAR(1) with
        a root of 0.92 and 60 observations, 90% bands for the own response
        at horizons 4 to 8 covered 38% (``'efron'``), 56% (``'hall'``), 62%
        (``ci='asymptotic'``) and 86% (``'kilian'``) of the time over 300
        samples. With a largest root of 0.6 and 60 observations the
        figures were 77%, 70%, 78% and 89%; with a root of 0.2 the
        percentile and the bias-corrected band both covered 93%. The
        uncorrected two warn when the largest estimated root exceeds 0.9.

    Returns
    -------
    dict
        Keys: 'irf' (dict of arrays), 'periods'; with ``ci`` also 'se',
        'lower', 'upper' (dicts with the same keys as 'irf') and 'ci' (the
        settings used). The bootstrap 'se' is the standard deviation of
        the replicates.

    Notes
    -----
    Both bands are pointwise and condition on the lag order. The
    asymptotic standard error of an orthogonalised response at horizon 0
    comes from the residual covariance alone and is zero for the
    responses the Cholesky ordering sets to zero. Near a unit root the
    normal approximation is poor and the bootstrap replicates are biased
    towards zero persistence. ``boot='kilian'`` is built for that case; it
    removes the first-order bias and keeps every replicate stationary, and
    it is not a unit-root method either.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(3)
    >>> T = 200
    >>> x = np.zeros(T); y = np.zeros(T)
    >>> for t in range(1, T):
    ...     x[t] = 0.5 * x[t - 1] + rng.normal()
    ...     y[t] = 0.3 * y[t - 1] + 0.4 * x[t - 1] + rng.normal()
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> vr = sp.var(df, variables=["y", "x"], lags=2)
    >>> out = sp.irf(vr, periods=10, impulse="x", response="y")
    >>> sorted(out.keys())
    ['irf', 'periods']
    >>> len(out["irf"]["x -> y"])  # s = 0, 1, ..., 10
    11
    >>> out["periods"][0]
    0
    >>> bool(np.isfinite(out["irf"]["x -> y"]).all())
    True

    References
    ----------
    [@lutkepohl2005new],
    [@runkle1987vector],
    [@kilian1998small],
    [@kilian2017structural]
    """
    require_choice(boot, ("kilian", "efron", "hall"), argument="boot", function="irf")
    k = var_result._k
    p = var_result._lags
    B = var_result._B
    if isinstance(periods, bool) or int(periods) != periods or periods < 0:
        raise MethodIncompatibility(
            f"irf: periods must be a non-negative integer, got {periods!r}.",
            recovery_hint="periods=0 is the impact response alone.",
        )
    periods = int(periods)
    for role, name in (("impulse", impulse), ("response", response)):
        if name and name not in var_result.var_names:
            raise MethodIncompatibility(
                f"irf: {role}={name!r} is not a variable of the VAR "
                f"({var_result.var_names}).",
                recovery_hint=f"Pass one of the fitted variables as {role}=.",
            )
    if B is None:
        raise MethodIncompatibility(
            "VARResult does not contain coefficient matrices for IRF. "
            "Re-fit the model with sp.var(...) and retry."
        )
    var_names = var_result.var_names

    # Build companion matrix
    # Extract autoregressive coefficients (exclude constant/trend)
    A_list = []
    for lag in range(p):
        A_lag = B[lag * k : (lag + 1) * k, :].T  # k x k
        A_list.append(A_lag)

    # Compute MA representation: Φ_s = Σ Φ_{s-j} A_j
    Phi = [np.eye(k)]  # Φ_0 = I
    for s in range(1, periods + 1):
        Phi_s = np.zeros((k, k))
        for j in range(min(s, p)):
            Phi_s += Phi[s - j - 1] @ A_list[j]
        Phi.append(Phi_s)

    # Orthogonalize via Cholesky
    sigma_u = np.asarray(
        (
            var_result.sigma_u.values
            if isinstance(var_result.sigma_u, pd.DataFrame)
            else var_result.sigma_u
        ),
        dtype=float,
    )
    if sigma_df is None:
        sigma_df = (
            "unbiased"
            if str(getattr(var_result, "se_df", "stata")).lower() in {"r", "unbiased"}
            else "ml"
        )
    if sigma_df not in ("ml", "unbiased"):
        raise MethodIncompatibility("sigma_df must be 'ml' or 'unbiased'")
    if sigma_df == "unbiased":
        m = B.shape[0]  # regressors per equation
        sigma_u = sigma_u * var_result.n_obs / (var_result.n_obs - m)
    if orthogonal:
        P = np.linalg.cholesky(sigma_u)
    else:
        P = np.eye(k)

    # Build IRF dict
    irfs = {}
    imp_vars = [impulse] if impulse else var_names
    resp_vars = [response] if response else var_names

    for imp in imp_vars:
        imp_idx = var_names.index(imp)
        for resp in resp_vars:
            resp_idx = var_names.index(resp)
            key = f"{imp} -> {resp}"
            irf_values = np.array([Phi[s] @ P[:, imp_idx] for s in range(periods + 1)])
            path = irf_values[:, resp_idx]
            irfs[key] = np.cumsum(path) if cumulative else path

    out: Dict[str, Any] = {"irf": irfs, "periods": list(range(periods + 1))}
    if ci is None:
        return out

    from ._var_constrained import refuse_constrained
    from .irf_bands import bands, response_array

    refuse_constrained(var_result, "irf(ci=...)")
    theta = response_array(B, sigma_u, k, p, periods, orthogonal, cumulative)
    se, lo, hi, info = bands(
        var_result,
        theta,
        sigma_u,
        periods,
        orthogonal,
        cumulative,
        sigma_df == "unbiased",
        str(ci).lower(),
        alpha,
        reps,
        seed,
        boot,
    )
    for name, arr in (("se", se), ("lower", lo), ("upper", hi)):
        out[name] = {
            f"{imp} -> {resp}": arr[:, var_names.index(resp), var_names.index(imp)]
            for imp in imp_vars
            for resp in resp_vars
        }
    out["ci"] = info
    return out
