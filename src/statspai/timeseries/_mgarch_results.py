"""Result class of :func:`statspai.mgarch`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility
from ._mgarch_forecast import check_horizon, require_positive
from ._mgarch_models import tri_index

_TITLES = {
    "ewma": "Exponentially weighted moving average covariance",
    "ccc": "Constant conditional correlation GARCH",
    "dcc": "Dynamic conditional correlation GARCH (Engle)",
    "vcc": "Varying conditional correlation GARCH (Tse-Tsui)",
    "dvech": "Diagonal VECH GARCH",
    "bekk": "BEKK GARCH",
    "cholesky": "Cholesky volatility",
    "gogarch": "GO-GARCH",
    "copula": "Copula GARCH",
}


@dataclass
class MGARCHResult(ResultProtocolMixin):
    """Fitted multivariate GARCH model returned by :func:`mgarch`.

    Attributes
    ----------
    model : str
        The ``model=`` that was fitted.
    params, std_errors : Series
        Estimates and standard errors, named ``<series>:<parameter>`` for
        the parameters of one equation.
    vcov : DataFrame or None
        Covariance matrix of ``params`` (kind ``vce``).
    log_likelihood, aic, bic, n_params, n_obs
        Fit measures; ``n_params`` counts the estimated correlation target
        or rotation too.
    covariances, correlations : array (T, K, K)
        Conditional covariance matrices ``H_t`` and their correlations.
    residuals, std_residuals : DataFrame
        ``e_t``, and ``H_t^{-1/2} e_t`` with the symmetric root.
    extra : dict
        What the model has besides ``params``: the correlation
        ``target``, the matrices ``const``, ``A`` and ``B`` of a BEKK or
        VECH model, the loadings and rotation of GO-GARCH, the triangular
        matrices of the Cholesky model.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=(300, 2)) @ np.array([[1.0, 0.5], [0.0, 0.8]])
    >>> res = sp.mgarch(e, model="ewma", lam=0.94)
    >>> res.forecast(horizon=2).shape
    (2, 2, 2)
    >>> vol = res.portfolio_volatility([0.5, 0.5])
    >>> len(vol) == res.n_obs
    True
    """

    model: str
    series: List[str]
    params: pd.Series
    std_errors: pd.Series
    log_likelihood: float
    aic: float
    bic: float
    n_params: int
    n_obs: int
    covariances: np.ndarray
    residuals: pd.DataFrame
    vcov: Optional[pd.DataFrame] = None
    vce: Optional[str] = None
    dist: str = "normal"
    nu: Optional[float] = None
    p: int = 1
    q: int = 1
    estimation: str = "ml"
    presample: str = "stata"
    converged: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    _forecaster: Any = field(default=None, repr=False)
    _mean: Any = field(default=None, repr=False)
    _reader: Any = field(default=None, repr=False)
    _draw: Any = field(default=None, repr=False)

    # -- inference ----------------------------------------------------------
    @property
    def tvalues(self) -> pd.Series:
        return self.params / self.std_errors

    @property
    def pvalues(self) -> pd.Series:
        return pd.Series(
            2.0 * stats.norm.sf(np.abs(self.tvalues)), index=self.params.index
        )

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        """Normal confidence intervals of the parameters."""
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        return pd.DataFrame(
            {
                "lower": self.params - z * self.std_errors,
                "upper": self.params + z * self.std_errors,
            }
        )

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per parameter, with ``conf_level`` (default 0.95)
        confidence limits."""
        ci = self.conf_int(0.05 if conf_level is None else 1.0 - conf_level)
        return pd.DataFrame(
            {
                "term": self.params.index,
                "estimate": self.params.to_numpy(),
                "std_error": self.std_errors.to_numpy(),
                "statistic": self.tvalues.to_numpy(),
                "p_value": self.pvalues.to_numpy(),
                "conf_low": ci["lower"].to_numpy(),
                "conf_high": ci["upper"].to_numpy(),
            }
        )

    # -- paths --------------------------------------------------------------
    @property
    def k(self) -> int:
        return len(self.series)

    @property
    def index(self) -> pd.Index:
        return self.residuals.index

    @property
    def correlations(self) -> np.ndarray:
        return _to_corr(self.covariances)

    @property
    def variances(self) -> pd.DataFrame:
        """Conditional variances, one column per series."""
        return pd.DataFrame(
            np.einsum("tii->ti", self.covariances),
            index=self.index,
            columns=self.series,
        )

    @property
    def std_residuals(self) -> pd.DataFrame:
        from ._mgarch_tools import whiten

        u = whiten(self.residuals.to_numpy(), self.covariances, "std_residuals")
        return pd.DataFrame(u, index=self.index, columns=self.series)

    def _position(self, s: Union[str, int]) -> int:
        if isinstance(s, (int, np.integer)) and 0 <= int(s) < self.k:
            return int(s)
        if str(s) in self.series:
            return self.series.index(str(s))
        raise MethodIncompatibility(
            f"mgarch: no series {s!r}; the model has {self.series}.",
            recovery_hint="Name a series of the model or give its position.",
        )

    def correlation_path(self, i: Union[str, int], j: Union[str, int]) -> pd.Series:
        """Conditional correlation of two series over the sample."""
        a, b = self._position(i), self._position(j)
        return pd.Series(
            self.correlations[:, a, b],
            index=self.index,
            name=f"corr[{self.series[a]},{self.series[b]}]",
        )

    def covariance_path(self, i: Union[str, int], j: Union[str, int]) -> pd.Series:
        """Conditional covariance of two series over the sample."""
        a, b = self._position(i), self._position(j)
        return pd.Series(
            self.covariances[:, a, b],
            index=self.index,
            name=f"cov[{self.series[a]},{self.series[b]}]",
        )

    # -- forecasts ----------------------------------------------------------
    def forecast(self, horizon: int = 1, variance_exog: Any = None) -> np.ndarray:
        """Forecast covariance matrices of dates T + 1 .. T + ``horizon``.

        Parameters
        ----------
        horizon : int, default 1
        variance_exog : array, Series, DataFrame or dict, optional
            Future values of the variance regressors (``horizon`` rows;
            required when the model was fitted with ``variance_exog=``).

        Returns
        -------
        ndarray, shape (horizon, K, K)
            Exact conditional expectations for ``'ewma'``, ``'dvech'``,
            ``'bekk'`` and ``'gogarch'``. With correlations that move
            (``'dcc'``, ``'vcc'``, ``'copula'``), or are constant while the
            variances move, two or more steps ahead use the product of the
            separate forecasts of variances and correlations (Engle and
            Sheppard; rmgarch).
        """
        h = check_horizon(horizon, "forecast")
        if self._reader is not None:
            omega = self._reader(variance_exog, h)
            H = self._forecaster.covariance(h, omega=omega)
        elif variance_exog is not None:
            raise MethodIncompatibility(
                "MGARCHResult.forecast: the model has no variance " "regressors.",
                recovery_hint="Drop variance_exog=.",
            )
        else:
            H = self._forecaster.covariance(h)
        return require_positive(H, "forecast")

    def forecast_correlation(self, horizon: int = 1, **kw: Any) -> np.ndarray:
        """Correlations of :meth:`forecast`."""
        return _to_corr(self.forecast(horizon, **kw))

    def forecast_mean(self, horizon: int = 1, exog: Any = None) -> np.ndarray:
        """Forecast means of dates T + 1 .. T + ``horizon`` (horizon x K);
        ``exog`` holds the future regressors of the mean equations."""
        h = check_horizon(horizon, "forecast_mean")
        out: np.ndarray = self._mean(exog, h)
        return out

    @property
    def unconditional_covariance(self) -> Optional[np.ndarray]:
        """Long-run covariance implied by the parameters (``'dvech'``,
        ``'bekk'``, ``'gogarch'``), or None when the model has none."""
        fn = getattr(self._forecaster, "unconditional", None)
        return None if fn is None else fn()

    # -- portfolio ----------------------------------------------------------
    def _weights(self, weights: Any) -> np.ndarray:
        if isinstance(weights, pd.Series) and set(map(str, weights.index)) == set(
            self.series
        ):
            weights = weights.rename(index=str).reindex(self.series)
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != self.k or not np.all(np.isfinite(w)):
            raise MethodIncompatibility(
                f"mgarch: weights needs {self.k} finite numbers, one per series "
                f"in the order {self.series}.",
                recovery_hint="Pass a list in that order or a Series indexed by "
                "series name.",
            )
        return w

    def portfolio_volatility(self, weights: Any) -> pd.Series:
        """Conditional standard deviation ``sqrt(w' H_t w)`` over the
        sample."""
        w = self._weights(weights)
        v = np.einsum("i,tij,j->t", w, self.covariances, w)
        return pd.Series(np.sqrt(v), index=self.index, name="volatility")

    def _portfolio_moments(
        self, weights: Any, alpha: float, horizon: int, who: str, kw: Dict[str, Any]
    ) -> Tuple[float, float, Optional[float]]:
        if not (isinstance(alpha, (int, float)) and 0.0 < alpha < 1.0):
            raise MethodIncompatibility(
                f"{who}: alpha must be in (0, 1), got {alpha!r}.",
                recovery_hint="Use alpha=0.01 for the 1% quantile of returns.",
            )
        if self.model == "copula":
            raise MethodIncompatibility(
                f"{who}: a weighted sum of series with a copula has no closed-"
                "form distribution.",
                recovery_hint="Use simulate_next(n, seed=...) and take the "
                "quantile of draws @ weights.",
                alternative_functions=["sp.value_at_risk"],
            )
        w = self._weights(weights)
        h = check_horizon(horizon, who)
        mean_kw = {"exog": kw.pop("exog")} if "exog" in kw else {}
        m = float(np.sum(self.forecast_mean(h, **mean_kw) @ w))
        v = float(np.einsum("i,tij,j->", w, self.forecast(h, **kw), w))
        return m, float(np.sqrt(v)), self.nu if self.dist == "t" else None

    def value_at_risk(
        self, weights: Any, alpha: float = 0.01, horizon: int = 1, **kw: Any
    ) -> float:
        """The ``alpha`` quantile of the portfolio return ``w' y`` of the
        next date, or of its sum over ``horizon`` dates.

        The sign convention is that of :meth:`GARCHResult.value_at_risk`:
        a small ``alpha`` gives the lower tail of a return (a negative
        number). The portfolio of a normal or multivariate t vector is
        normal or t; over several dates the sum is taken to have that
        distribution too. ``exog=`` and ``variance_exog=`` pass future
        regressors.
        """
        from ._garch_numerics import tail_measures

        m, s, nu = self._portfolio_moments(weights, alpha, horizon, "value_at_risk", kw)
        return float(tail_measures(m, s, alpha, nu)[0])

    def expected_shortfall(
        self, weights: Any, alpha: float = 0.01, horizon: int = 1, **kw: Any
    ) -> float:
        """Mean of the portfolio return beyond :meth:`value_at_risk`."""
        from ._garch_numerics import tail_measures

        m, s, nu = self._portfolio_moments(
            weights, alpha, horizon, "expected_shortfall", kw
        )
        return float(tail_measures(m, s, alpha, nu)[1])

    def simulate_next(
        self, n: int = 10000, seed: Optional[int] = None, **kw: Any
    ) -> pd.DataFrame:
        """Draws of the next observation from its forecast distribution."""
        rng = np.random.default_rng(seed)
        H = self.forecast(1, **kw)[0]
        if self._draw is not None:
            z = self._draw(rng, int(n)) * np.sqrt(np.diag(H))
        else:
            z = rng.standard_normal((int(n), self.k)) @ np.linalg.cholesky(H).T
            if self.dist == "t" and self.nu is not None:
                g = rng.chisquare(self.nu, int(n)) / (self.nu - 2.0)
                z = z / np.sqrt(g)[:, None]
        return pd.DataFrame(z + self.forecast_mean(1)[0], columns=self.series)

    # -- impulse responses --------------------------------------------------
    def volatility_irf(
        self,
        shock: Any = None,
        *,
        date: Any = None,
        horizon: int = 20,
        baseline: Any = None,
    ) -> pd.DataFrame:
        """Volatility impulse response function of Hafner and Herwartz.

        The response of the conditional covariance matrix ``h`` dates after
        a shock ``xi`` (independent across series, unit variance) that hits
        when the covariance matrix is ``H_0``: ``E[H_h | xi] - E[H_h]``,
        with ``e_0 = H_0^{1/2} xi`` and the symmetric root.

        Parameters
        ----------
        shock : array of length K, optional
            ``xi``. Give ``shock`` or ``date``.
        date : label or int, optional
            A date of the sample (label of the index, or a position): the
            shock is the standardised residual of that date and ``H_0`` its
            fitted covariance matrix.
        horizon : int, default 20
        baseline : K x K array, optional
            ``H_0``; default the long-run covariance of the model with
            ``shock=``, the fitted matrix with ``date=``.

        Returns
        -------
        DataFrame
            Rows ``h = 1 .. horizon``, columns ``var[i]`` and ``cov[i,j]``.

        Notes
        -----
        Exact for the models whose covariance is linear in past cross
        products: ``'bekk'``, ``'dvech'``, ``'ewma'`` and ``'gogarch'``.
        For ``'bekk'`` with one lag it is ``V_1 = A' (H_0^{1/2} xi xi'
        H_0^{1/2} - H_0) A`` and ``V_h = A' V_{h-1} A + B' V_{h-1} B``. For
        the conditional-correlation models no closed form exists.

        References
        ----------
        [@hafner2006volatility]
        """
        fn = getattr(self._forecaster, "impulse", None)
        if fn is None or self.model == "cholesky":
            raise MethodIncompatibility(
                f"volatility_irf: model={self.model!r} is not linear in the past "
                "cross products, so the response has no closed form.",
                recovery_hint="Fit model='bekk', 'dvech' or 'gogarch'.",
            )
        h = check_horizon(horizon, "volatility_irf")
        if (shock is None) == (date is None):
            raise MethodIncompatibility(
                "volatility_irf: give either shock= or date=.",
                recovery_hint="shock=[1, 0] is a one-standard-deviation shock to "
                "the first series; date= uses a date of the sample.",
            )
        if date is not None:
            if date in self.index:
                pos = int(self.index.get_loc(date))  # type: ignore[arg-type]
            elif isinstance(date, (int, np.integer)) and -self.n_obs <= date < (
                self.n_obs
            ):
                pos = int(date)
            else:
                raise MethodIncompatibility(
                    f"volatility_irf: date {date!r} is not in the sample.",
                    recovery_hint="Use a label of result.index or a position.",
                )
            xi = self.std_residuals.to_numpy()[pos]
            base = self.covariances[pos] if baseline is None else baseline
        else:
            xi = self._weights(shock)
            base = self.unconditional_covariance if baseline is None else baseline
            if base is None:
                raise MethodIncompatibility(
                    "volatility_irf: the model has no long-run covariance.",
                    recovery_hint="Pass baseline=, e.g. the sample covariance.",
                )
        from ._mgarch_factor import sym_roots

        base = np.asarray(base, float)
        eps = sym_roots(base)[0] @ xi
        V = fn(eps, base, h)
        ii, jj = tri_index(self.k)
        cols = [
            (
                f"var[{self.series[i]}]"
                if i == j
                else f"cov[{self.series[i]},{self.series[j]}]"
            )
            for i, j in zip(ii, jj)
        ]
        return pd.DataFrame(
            V[:, ii, jj], index=pd.RangeIndex(1, h + 1, name="h"), columns=cols
        )

    # -- checks and display -------------------------------------------------
    def diagnostic_tests(self, lags: int = 10) -> pd.DataFrame:
        """:func:`mgarch_diag` on this fit."""
        from ._mgarch_tools import mgarch_diag

        return mgarch_diag(self, lags=lags)

    def plot(self, kind: str = "correlation", ax: Any = None) -> Any:
        """Paths of the conditional correlations (``kind='correlation'``) or
        standard deviations (``'volatility'``)."""
        if kind not in ("correlation", "volatility"):
            raise MethodIncompatibility(
                f"plot: kind must be 'correlation' or 'volatility', got {kind!r}.",
                recovery_hint="Use kind='correlation'.",
            )
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))
        if kind == "volatility":
            for s in self.series:
                ax.plot(self.index, np.sqrt(self.variances[s]), lw=1, label=s)
            ax.set_ylabel("Conditional standard deviation")
        else:
            R = self.correlations
            for j in range(self.k):
                for i in range(j + 1, self.k):
                    lab = f"{self.series[i]}, {self.series[j]}"
                    ax.plot(self.index, R[:, i, j], lw=1, label=lab)
            ax.set_ylabel("Conditional correlation")
        ax.legend(frameon=False, fontsize="small")
        return ax

    def summary(self) -> str:
        head = _TITLES[self.model]
        if self.model not in ("ewma",):
            head += f" ({self.p},{self.q})"
        if self.dist != "normal" and self.model != "copula":
            head += ", multivariate t"
        lines = [
            head,
            "=" * 72,
            f"Series          : {', '.join(self.series)}",
            f"Estimation      : {self.diagnostics.get('method', self.estimation)}",
            f"Observations    : {self.n_obs}",
            f"Log likelihood  : {self.log_likelihood:.4f}",
            f"AIC, BIC        : {self.aic:.4f}, {self.bic:.4f}"
            f"  ({self.n_params} parameters)",
            f"Standard errors : {self.vce or 'none'}",
            "-" * 72,
        ]
        if len(self.params):
            wid = max(12, max(len(s) for s in self.params.index))
            lines.append(
                f"{'':<{wid}s}{'coef':>12s}{'std err':>12s}{'z':>9s}{'P>|z|':>9s}"
            )
            for nm, b, s, z, p in zip(
                self.params.index,
                self.params,
                self.std_errors,
                self.tvalues,
                self.pvalues,
            ):
                lines.append(f"{nm:<{wid}s}{b:12.6f}{s:12.6f}{z:9.3f}{p:9.4f}")
        target = self.extra.get("target")
        if target is not None:
            lines += ["-" * 72, "Correlation target"]
            lines.append(
                pd.DataFrame(target, index=self.series, columns=self.series).to_string(
                    float_format=lambda v: f"{v:9.4f}"
                )
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _to_corr(H: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.einsum("tii->ti", H))
    R: np.ndarray = H / (sd[:, :, None] * sd[:, None, :])
    i = np.arange(H.shape[1])
    R[:, i, i] = 1.0
    return R
