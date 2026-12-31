"""
Causal Impact: structural time-series intervention analysis.

Given a time series that experienced an intervention, estimates the causal
effect by predicting a counterfactual from covariates (control series) with
a model fit on the pre-intervention period.

``method="bsts"`` (default since 1.62.0) is the model of R ``CausalImpact``
1.4.1 (Brodersen et al., 2015): a Bayesian local level plus a spike-and-slab
regression on the control series, fitted by MCMC on data standardised with
the pre-period moments, with ``CausalImpact``'s priors, burn-in rule and
posterior summaries (``_bsts.py``). It is checked by seed-replication
equivalence (T3) against R ``bsts`` with the model ``CausalImpact`` builds
and against Stata ``causalimpact``
(``tests/reference_parity/test_causal_impact_bsts.py``).

``method="plugin"`` (the default up to 1.61) is a frequentist regression with
an AR(1) latent state and plug-in parameters:

    y_t = x_t' beta + s_t + eps_t,   eps_t ~ N(0, sigma_obs^2)
    s_t = rho * s_{t-1} + eta_t,     eta_t ~ N(0, sigma_state^2)

``beta`` is OLS on the pre-period, ``rho`` the lag-1 autocorrelation of the
OLS residuals, ``sigma_obs`` their standard deviation and
``sigma_state = sigma_obs * sqrt(1 - rho^2)``; the Kalman filter then
forecasts the post period. The filter step is pinned to ``KFAS::KFS`` in
``tests/reference_parity/test_did_synth_misc_parity.py``. The standard
errors add parameter uncertainty (``_uncertainty.py``). Its estimand is the
same average post-period gap, but the counterfactual and the uncertainty
come from another model, so its numbers do not match ``CausalImpact``.
"""

import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import CausalResult
from ..exceptions import MethodIncompatibility
from ._plot import impactplot  # noqa: F401  (re-exported, sp.impactplot)


def causal_impact(
    data: pd.DataFrame,
    y: str,
    time: str,
    intervention_time: Any,
    covariates: Optional[List[str]] = None,
    alpha: float = 0.05,
    n_seasons: Optional[int] = None,
    weights: Optional[str] = None,
    n_boot: int = 199,
    seed: int = 0,
    method: Literal["bsts", "plugin"] = "bsts",
    niter: int = 1000,
    burnin: Optional[int] = None,
    prior_level_sd: float = 0.01,
    season_duration: int = 1,
) -> CausalResult:
    """
    Estimate the causal impact of an intervention on a time series.

    By default this is the Bayesian structural time-series model of R
    ``CausalImpact`` 1.4.1 (``method="bsts"``); ``method="plugin"`` is the
    frequentist regression + AR(1) model that was the default up to 1.61.

    Parameters
    ----------
    data : pd.DataFrame
        Time-series data (one row per time period).
    y : str
        Outcome variable (the series that was intervened upon).
    time : str
        Time column (used for ordering; can be int, date, etc.).
    intervention_time : any
        First period of the intervention (inclusive).
    covariates : list of str, optional
        Control time series (not affected by the intervention).
        If None, the model is a local level without regression.
    alpha : float, default 0.05
        Level of the intervals: posterior (``bsts``) or frequentist
        prediction intervals (``plugin``).
    n_seasons : int, optional
        ``bsts`` only: number of seasons in a cycle, 7 for a weekly pattern in
        daily data (``CausalImpact`` ``nseasons``). Default none. The
        seasonal pattern sums to zero over a cycle and may drift; its
        posterior mean is ``detail['season']``. ``plugin`` has no seasonal
        component and warns.
    weights : None
        Not supported, and refused with ``MethodIncompatibility`` rather
        than ignored: the data are one series, one row per period, so
        there is no sample of units for sampling weights to describe, and
        the forecast-error variance has no weighted form. To weight the
        units that make up an aggregate series, build the series as a
        weighted mean first.
    n_boot : int, default 199
        ``plugin`` only. Parametric-bootstrap draws per pass for the
        critical value of the average / cumulative effect (bias-corrected
        bootstrap-t, see Notes); ``0`` uses the t quantile alone.
    seed : int, default 0
        Seed of the MCMC run and of the posterior-predictive noise
        (``bsts``), or of the bootstrap draws (``plugin``). Results are
        reproducible; across seeds the ``bsts`` numbers differ by Monte
        Carlo error. (R ``CausalImpact`` always passes seed 1 to ``bsts``;
        the stream is not R's, so the same seed does not give R's digits.)
    method : {"bsts", "plugin"}, default "bsts"
        ``"bsts"``: local level + spike-and-slab regression by MCMC, as R
        ``CausalImpact``. ``"plugin"``: the regression + AR(1) state with
        plug-in parameters (the default up to 1.61; its numbers are
        unchanged).
    niter : int, default 1000
        ``bsts`` only. MCMC iterations, burn-in included (``CausalImpact``
        ``niter``); at least 10, below 1000 warns, as in R.
    burnin : int, optional
        ``bsts`` only. Iterations discarded. ``None`` applies
        ``bsts::SuggestBurn(0.1, .)``: the first iteration whose
        log-likelihood reaches the 0.9 quantile of the last tenth of the
        run (``model_info['burnin']``). Stata ``causalimpact`` uses
        ``0.1 * niter``.
    prior_level_sd : float, default 0.01
        ``bsts`` only. Prior guess of the standard deviation of the
        local-level innovations, in units of the pre-period standard
        deviation of ``y`` (``CausalImpact`` ``prior.level.sd``); 0.1
        lets the counterfactual drift more.
    season_duration : int, default 1
        ``bsts`` only: number of periods each season lasts, e.g. 24 with
        ``n_seasons=7`` for a day-of-week pattern in hourly data
        (``CausalImpact`` ``season.duration``). The first row starts a
        season.

    Returns
    -------
    CausalResult
        ``estimate`` is the average post-period effect. With ``bsts``:
        ``se`` its posterior standard deviation, ``ci`` the equal-tailed
        posterior interval and ``pvalue`` ``CausalImpact``'s posterior
        tail-area probability (one-sided: the smaller tail of the
        posterior predictive of the post-period sum around the observed
        sum, counting the observed sum itself); ``model_info['summary']``
        is ``CausalImpact``'s summary table (rows Average and Cumulative)
        and ``model_info['method']`` names the method that ran.

    Notes
    -----
    ``method="bsts"`` follows ``CausalImpact``'s ``ConstructModel`` with a
    static regression: every column is standardised with its pre-period
    mean and sample sd; the local-level innovation sd has the prior
    ``SdPrior(prior_level_sd * sdy, sample.size = 32, upper.limit = sdy)``
    and the first level ``N(y_1, sdy^2)``; the regression on the
    controls and an intercept has the ``BoomSpikeSlab`` prior with expected
    model size 3 (inclusion probability ``min(1, 3 / p)`` for each of the
    ``p`` columns), expected R-squared 0.8, 50 prior degrees of freedom,
    prior information weight 0.01 and diagonal shrinkage 0.5, and the
    residual sd is bounded by ``1.2 sdy``. The counterfactual is the
    posterior predictive of the post-period series given the pre-period
    data; ``detail['predicted']`` is the posterior mean of the state (as
    ``point.pred``), the bands are quantiles of the predictive draws. The
    sampler is a Gibbs sweep with the inclusion indicators drawn with the
    coefficients and residual variance integrated out (``_bsts.py``).
    Posterior equivalence with R ``bsts`` and Stata ``causalimpact`` is
    checked by 20 seeds per side (T3), not digit by digit.

    ``n_seasons`` adds the seasonal state of ``bsts::AddSeasonal`` with the
    default priors of the object R builds. Its sd ``sigma_season`` mixes
    slowly: raise ``niter`` when it is itself of interest.
    ``CausalImpact``'s ``dynamic.regression`` (time-varying coefficients) is
    not implemented.

    For ``method="plugin"``: ``estimate`` is the average post-period effect
    and ``se`` the standard
    deviation of the error of the forecast actually made,
    ``u_post - L u_pre``, which accounts for estimating the regression
    coefficients exactly; the error covariance is an AR(1)-plus-noise model
    fitted by REML on the pre-period, and intervals and p-values use a t
    distribution with ``n_pre - p - 3`` degrees of freedom
    (``model_info['df']``). The uncertainty of that covariance is carried
    by the critical value of the average / cumulative effect: a two-pass
    parametric bootstrap-t (``n_boot`` draws each) that first corrects the
    small-sample bias of the REML AR(1) coefficient and noise share, then
    simulates the studentised forecast error with the covariance re-fitted
    on every draw. ``model_info['crit']`` is the larger of that quantile
    and the t quantile, and the p-value the larger of the bootstrap share
    and the t p-value, so the interval is never shorter than the
    t one. The t quantile alone covered 89.5% for a nominal 95% at
    n_pre = 40, rho = 0.9 (see ``tests/reference_parity/
    test_causal_impact_uncertainty.py`` for the calibrated figures); the
    pointwise bands in ``detail`` keep the t quantile. Until 2026-10-19 the SE took all
    parameters as known and covered 57.5%-90.5% in the same designs; that
    number is kept as ``model_info['se_avg_conditional']``. The
    ``detail`` column ``effect_se`` carries the pointwise version
    (``predicted_se`` stays the filter's conditional one-step value).

    .. versionchanged:: 1.62.0
        ``n_seasons`` adds the seasonal component of ``CausalImpact`` (it was
        ignored with a warning), with ``season_duration``.

    .. versionchanged:: 1.62.0
        ``method="bsts"``, the model of R ``CausalImpact``, is the default
        (a correctness fix: the function is named and documented after
        ``CausalImpact`` but fitted another model). ``method="plugin"``
        gives the previous numbers.

    .. versionchanged:: 1.62.0
        ``plugin``: the thresholds below which a residual counts as rounding
        error are
        relative to the series. They were fixed at 1e-10, so a series of small
        shares (residual standard deviation below 1e-5) was fitted without its
        autocorrelation and its effects changed with the unit.

    Examples
    --------
    Effect of an intervention introduced at week 40, recovered against a
    counterfactual built from an ad-spend control series:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 60
    >>> week = np.arange(n)
    >>> ad_spend = rng.normal(100, 5, size=n)
    >>> sales = 2.0 * ad_spend + rng.normal(0, 3, size=n)
    >>> sales[40:] += 15.0          # intervention lifts sales from week 40
    >>> df = pd.DataFrame({'week': week, 'sales': sales,
    ...                    'ad_spend': ad_spend})
    >>> result = sp.causal_impact(df, y='sales', time='week',
    ...                           intervention_time=40,
    ...                           covariates=['ad_spend'])
    >>> result.n_obs
    60
    >>> bool(result.estimate > 0)        # positive average impact recovered
    True
    >>> result.model_info['method']
    'bsts'
    >>> list(result.model_info['summary'].index)
    ['Average', 'Cumulative']

    The model that was the default up to 1.61:

    >>> old = sp.causal_impact(df, y='sales', time='week', intervention_time=40,
    ...                        covariates=['ad_spend'], method='plugin')
    >>> old.model_info['method']
    'plugin'

    References
    ----------
    brodersen2015inferring
    """
    if weights is not None:
        raise MethodIncompatibility(
            "causal_impact: weights= is not supported -- the data are a single "
            "time series (one row per period), so sampling weights have "
            "nothing to weight and the forecast-error variance has no "
            "weighted form.",
            recovery_hint="Aggregate the units into the outcome series with "
            "their weights first (a weighted mean per period), then call "
            "causal_impact on that series.",
            diagnostics={"weights": weights},
        )
    estimator = CausalImpactEstimator(
        data=data,
        y=y,
        time=time,
        intervention_time=intervention_time,
        covariates=covariates,
        alpha=alpha,
        n_seasons=n_seasons,
        n_boot=n_boot,
        seed=seed,
        method=method,
        niter=niter,
        burnin=burnin,
        prior_level_sd=prior_level_sd,
        season_duration=season_duration,
    )
    _result = estimator.fit()
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.causal_impact",
            params={
                "y": y,
                "time": time,
                "intervention_time": intervention_time,
                "covariates": list(covariates) if covariates else None,
                "alpha": alpha,
                "n_seasons": n_seasons,
                "n_boot": n_boot,
                "seed": seed,
                "method": method,
                "niter": niter,
                "burnin": burnin,
                "prior_level_sd": prior_level_sd,
                "season_duration": season_duration,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


class CausalImpactEstimator:
    """
    Causal Impact estimator using a structural time-series model.

    Fits the model of :func:`causal_impact` (``method="bsts"``, the
    Bayesian local level + spike-and-slab regression of R
    ``CausalImpact``, or ``method="plugin"``, a regression + AR(1)
    state) on the pre-intervention period, then predicts the
    counterfactual into the post-intervention period. The high-level
    :func:`causal_impact` wrapper is the usual entry point; instantiate
    this class directly only when you want to drive ``.fit()`` yourself.

    Parameters
    ----------
    data : pandas.DataFrame
        Time-series data, one row per period.
    y : str
        Outcome (intervened) series.
    time : str
        Time column used for ordering.
    intervention_time : Any
        First post-intervention period (inclusive).
    covariates : list of str, optional
        Control series unaffected by the intervention.
    alpha : float, default 0.05
        Level of the intervals.
    n_seasons : int, optional
        ``bsts`` only: seasons per cycle (see :func:`causal_impact`).
    n_boot : int, default 199
        ``plugin`` only: bootstrap draws per pass for the critical value;
        0 for the t quantile (see :func:`causal_impact`).
    seed : int, default 0
        Seed of the MCMC run (``bsts``) or of the bootstrap draws.
    method : {"bsts", "plugin"}, default "bsts"
        Model (see :func:`causal_impact`).
    niter : int, default 1000
        ``bsts`` only: MCMC iterations, burn-in included.
    burnin : int, optional
        ``bsts`` only: iterations discarded; ``None`` for
        ``SuggestBurn(0.1, .)``.
    prior_level_sd : float, default 0.01
        ``bsts`` only: prior guess of the local-level innovation sd, in
        pre-period sds of ``y``.
    season_duration : int, default 1
        ``bsts`` only: periods per season.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 60
    >>> week = np.arange(n)
    >>> ad_spend = rng.normal(100, 5, size=n)
    >>> sales = 2.0 * ad_spend + rng.normal(0, 3, size=n)
    >>> sales[40:] += 15.0
    >>> df = pd.DataFrame({'week': week, 'sales': sales,
    ...                    'ad_spend': ad_spend})
    >>> est = sp.CausalImpactEstimator(df, y='sales', time='week',
    ...                                intervention_time=40,
    ...                                covariates=['ad_spend'])
    >>> result = est.fit()
    >>> (est.n_pre, est.n_post)
    (40, 20)
    >>> bool(result.estimate > 0)
    True
    """

    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        time: str,
        intervention_time: Any,
        covariates: Optional[List[str]] = None,
        alpha: float = 0.05,
        n_seasons: Optional[int] = None,
        n_boot: int = 199,
        seed: int = 0,
        method: Literal["bsts", "plugin"] = "bsts",
        niter: int = 1000,
        burnin: Optional[int] = None,
        prior_level_sd: float = 0.01,
        season_duration: int = 1,
    ) -> None:
        if method not in ("bsts", "plugin"):
            raise MethodIncompatibility(
                f"causal_impact: method must be 'bsts' or 'plugin', got {method!r}.",
                recovery_hint="Use method='bsts' (R CausalImpact's model, the "
                "default) or method='plugin' (regression + AR(1) state).",
            )
        self.method = method
        if method == "bsts":
            self._check_mcmc(niter, burnin, prior_level_sd)
        self.niter = int(niter)
        self.burnin = None if burnin is None else int(burnin)
        self.prior_level_sd = float(prior_level_sd)
        if (
            isinstance(n_boot, bool)
            or not isinstance(n_boot, (int, np.integer))
            or n_boot < 0
            or 0 < n_boot < 19
        ):
            raise MethodIncompatibility(
                f"causal_impact: n_boot must be 0 or an integer >= 19, got {n_boot!r}.",
                recovery_hint="Use the default 199, or 0 for the t quantile alone.",
            )
        self.n_boot = int(n_boot)
        self.seed = seed
        self.data = data.sort_values(time).copy()
        self.y = y
        self.time = time
        self.intervention_time = intervention_time
        self.covariates = covariates or []
        self.alpha = alpha
        for name, value in (
            ("n_seasons", 1 if n_seasons is None else n_seasons),
            ("season_duration", season_duration),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise MethodIncompatibility(
                    f"causal_impact: {name} must be a positive integer, got "
                    f"{value!r}.",
                    recovery_hint="n_seasons=7 for a weekly pattern in daily data; "
                    "season_duration=1 unless a season lasts several rows.",
                )
        self.n_seasons = 1 if n_seasons is None else int(n_seasons)
        self.season_duration = int(season_duration)
        if self.season_duration > 1 and self.n_seasons == 1:
            raise MethodIncompatibility(
                f"causal_impact: season_duration={season_duration} needs n_seasons=.",
                recovery_hint="Give the number of seasons, e.g. n_seasons=7.",
            )
        if method == "plugin" and self.n_seasons > 1:
            # Fail loudly: the argument used to be accepted and silently
            # ignored.
            warnings.warn(
                f"causal_impact: n_seasons={n_seasons} is ignored -- the plugin "
                "model has no seasonal component. Use method='bsts', "
                "deseasonalise the series or include seasonal dummies as "
                "covariates.",
                UserWarning,
                stacklevel=3,
            )

        self._validate()
        self._prepare()

    @staticmethod
    def _check_mcmc(niter: Any, burnin: Any, prior_level_sd: Any) -> None:
        def _int(v: Any) -> bool:
            return isinstance(v, (int, np.integer)) and not isinstance(v, bool)

        if not _int(niter) or niter < 10:
            raise MethodIncompatibility(
                f"causal_impact: niter must be an integer >= 10, got {niter!r}.",
                recovery_hint="Use the default 1000 (R CausalImpact's) or more.",
            )
        if niter < 1000:
            warnings.warn(
                f"causal_impact: niter={niter} -- results potentially "
                "inaccurate; consider at least 1000 MCMC iterations.",
                UserWarning,
                stacklevel=4,
            )
        if burnin is not None and (not _int(burnin) or not 0 <= burnin < niter):
            raise MethodIncompatibility(
                f"causal_impact: burnin must be None or an integer in "
                f"[0, niter), got {burnin!r}.",
                recovery_hint="Leave burnin=None for bsts::SuggestBurn(0.1, .).",
            )
        if not np.isfinite(prior_level_sd) or prior_level_sd <= 0:
            raise MethodIncompatibility(
                "causal_impact: prior_level_sd must be a positive number, got "
                f"{prior_level_sd!r}.",
                recovery_hint="Use the default 0.01, or 0.1 for a volatile series.",
            )

    def _validate(self) -> None:
        check_columns(
            self.data,
            {"y": self.y, "time": self.time, "covariates": list(self.covariates)},
            function="sp.causal_impact",
        )

        times = self.data[self.time].values
        if self.data[self.time].isna().any() or self.data[self.time].duplicated().any():
            raise MethodIncompatibility(
                "sp.causal_impact: the time column must be unique and complete "
                "(one row per period).",
                recovery_hint="Aggregate to one row per period first.",
            )
        cols = [self.y] + list(self.covariates)
        bad = [c for c in cols if not pd.api.types.is_numeric_dtype(self.data[c])]
        if bad:
            raise MethodIncompatibility(
                f"sp.causal_impact: {bad} must be numeric.",
                recovery_hint="Convert or drop those columns.",
            )
        miss = [c for c in cols if self.data[c].isna().any()]
        if miss:
            # NaN in the outcome made the effect NaN without a word; in a
            # covariate it surfaced as LinAlgError (2026-10-20 probe).
            raise MethodIncompatibility(
                f"sp.causal_impact: missing values in {miss}.",
                recovery_hint="Interpolate or drop the periods before calling; "
                "the state-space fit here needs a complete series.",
            )
        try:
            inside = times.min() < self.intervention_time <= times.max()
        except TypeError as exc:
            raise MethodIncompatibility(
                f"sp.causal_impact: intervention_time={self.intervention_time!r} "
                f"cannot be compared with the time column ({times.dtype}).",
                recovery_hint="Pass a value of the time column's type.",
            ) from exc
        if self.intervention_time not in times:
            # Check if intervention_time is between min and max
            if not inside:
                raise ValueError(
                    f"intervention_time={self.intervention_time} outside data range "
                    f"[{times.min()}, {times.max()}]"
                )

    def _prepare(self) -> None:
        """Split data into pre and post periods."""
        self.times = self.data[self.time].values
        self.Y = self.data[self.y].values.astype(float)

        self.pre_mask = self.times < self.intervention_time
        self.post_mask = self.times >= self.intervention_time

        self.n_pre = int(self.pre_mask.sum())
        self.n_post = int(self.post_mask.sum())

        if self.n_pre < 3:
            raise ValueError(
                f"Need at least 3 pre-intervention periods, got {self.n_pre}"
            )
        if self.n_post < 1:
            raise ValueError("Need at least 1 post-intervention period")

        cycle = self.n_seasons * self.season_duration
        if self.method == "bsts" and self.n_seasons > 1 and self.n_pre < cycle:
            raise MethodIncompatibility(
                f"causal_impact: {self.n_pre} pre-intervention periods do not "
                f"cover one cycle of {cycle} (n_seasons * season_duration), so "
                "some seasons are never observed before the intervention.",
                recovery_hint="Use a shorter cycle or a longer pre-period.",
            )
        if self.method == "bsts" and not np.std(self.Y[self.pre_mask]) > 0:
            raise MethodIncompatibility(
                "sp.causal_impact: the outcome is constant over the pre-period, "
                "so it cannot be standardised (R CausalImpact aborts too).",
                recovery_hint="Check the outcome column; a constant series has "
                "no pre-period variation to model.",
            )
        if self.covariates:
            self.X = self.data[self.covariates].values.astype(float)
            Xa = np.column_stack([np.ones(self.n_pre), self.X[self.pre_mask]])
            # the spike-and-slab prior is proper: collinear controls are
            # allowed there, as in R
            if self.method == "plugin" and _matrix_rank(Xa) < Xa.shape[1]:
                raise MethodIncompatibility(
                    "sp.causal_impact: the covariates are collinear (with each "
                    "other or the constant) over the pre-period.",
                    recovery_hint="Drop the redundant covariate(s).",
                )
        else:
            self.X = None

    def fit(self) -> CausalResult:
        """Fit the structural time-series model and estimate causal impact."""
        if self.method == "bsts":
            from ._bsts_result import fit_bsts

            return fit_bsts(self)
        return self._fit_plugin()

    def _fit_plugin(self) -> CausalResult:
        """The regression + AR(1)-state model with plug-in parameters."""
        Y_pre = self.Y[self.pre_mask]
        X_pre = self.X[self.pre_mask] if self.X is not None else None

        # Fit model on pre-intervention period
        model = self._fit_structural_model(Y_pre, X_pre)

        # Generate counterfactual predictions for full period
        Y_pred, Y_pred_se = self._predict(model, self.X)

        # Point estimates
        Y_actual = self.Y
        pointwise_effect = Y_actual - Y_pred

        # Cumulative effect (post-period only)
        post_effect = pointwise_effect[self.post_mask]
        cumulative_effect = np.cumsum(post_effect)

        # Summary statistics
        avg_effect = float(np.mean(post_effect))
        total_effect = float(np.sum(post_effect))

        # Standard error of the average / cumulative effect. The post-period
        # forecast errors share the latent state, so they are correlated:
        # for post periods t < u, Cov(e_t, e_u) = rho^(u - t) * P_t, with
        # P_t the forecast variance of the state at t; the diagonal adds
        # the observation noise. (Up to StatsPAI 1.28.0 the errors were
        # treated as independent, which understates the SE when rho > 0.)
        cov_post_cond = self._post_forecast_cov(model)
        se_total_cond = float(np.sqrt(max(cov_post_cond.sum(), 0.0)))

        # Parameter uncertainty (2026-10-19): the conditional covariance
        # above treats beta and the plug-in variances as known, and its 95%
        # intervals covered 57%-90% of null effects. The error of the
        # forecast actually made is u_post - L u_pre (beta cancels); its
        # variance under a REML-fitted AR(1)+noise error covariance is what
        # the interval now uses. See _uncertainty.py.
        cov_post, error_model, se_method = self._post_error_cov(model, Y_pre, X_pre)
        se_total = float(np.sqrt(max(cov_post.sum(), 0.0)))
        se_avg = se_total / self.n_post
        n_beta = 1 + (self.X.shape[1] if self.X is not None else 0)
        df_t = max(self.n_pre - n_beta - 3, 1)
        crit = float(stats.t.ppf(1 - self.alpha / 2, df_t))
        cal = None
        if se_method == "reml_error_model" and self.n_boot > 0:
            from ._uncertainty import calibrated_critical_value

            L_map, Xo = self._error_inputs
            cal = calibrated_critical_value(
                Y_pre,
                Xo,
                L_map,
                self.pre_mask,
                error_model,
                self.alpha,
                n_boot=self.n_boot,
                seed=self.seed,
            )
        # never shorter than the t interval: on draws where the bootstrap
        # quantile is below it, the t quantile already covered as often
        crit_total = max(cal["crit"], crit) if cal is not None else crit

        point_se = Y_pred_se.copy()
        point_se[self.post_mask] = np.sqrt(np.clip(np.diag(cov_post), 0.0, None))
        pointwise_lower = pointwise_effect - crit * point_se
        pointwise_upper = pointwise_effect + crit * point_se

        # Relative effect
        post_pred_mean = float(np.mean(Y_pred[self.post_mask]))
        relative_effect = (
            avg_effect / post_pred_mean
            if abs(post_pred_mean) > 1e-10 * float(np.abs(Y_actual).max())
            else np.nan
        )

        # P-value (two-sided, against zero effect)
        t_stat = avg_effect / se_avg if se_avg > 0 else 0.0
        if cal is not None:
            exceed = int(np.sum(cal["abs_t"] >= abs(t_stat)))
            p_boot = (1.0 + exceed) / (1.0 + len(cal["abs_t"]))
            # consistent with the interval: the larger of the two p-values
            pvalue = max(p_boot, float(2 * stats.t.sf(abs(t_stat), df_t)))
        else:
            pvalue = float(2 * stats.t.sf(abs(t_stat), df_t))
        ci = (avg_effect - crit_total * se_avg, avg_effect + crit_total * se_avg)

        # Build detail table (time series)
        detail = pd.DataFrame(
            {
                "time": self.times,
                "actual": Y_actual,
                "predicted": Y_pred,
                "predicted_se": Y_pred_se,
                "effect": pointwise_effect,
                "effect_se": point_se,
                "effect_lower": pointwise_lower,
                "effect_upper": pointwise_upper,
                "post_intervention": self.post_mask,
            }
        )

        model_info: Dict[str, Any] = {
            "method": "plugin",
            "intervention_time": self.intervention_time,
            "n_pre": self.n_pre,
            "n_post": self.n_post,
            "avg_effect": avg_effect,
            "total_effect": total_effect,
            "se_avg": se_avg,
            "se_total": se_total,
            "se_avg_conditional": se_total_cond / self.n_post,
            "se_total_conditional": se_total_cond,
            "se_method": se_method,
            "error_model": error_model,
            "df": df_t,
            "crit": crit_total,
            "crit_method": (
                "bias-corrected parametric bootstrap-t" if cal is not None else "t"
            ),
            "error_model_corrected": cal["corrected"] if cal is not None else None,
            "n_boot": cal["n_boot"] if cal is not None else 0,
            "relative_effect": relative_effect,
            "relative_effect_pct": (
                relative_effect * 100 if not np.isnan(relative_effect) else np.nan
            ),
            "n_covariates": len(self.covariates),
            "model_params": model,
            "Y_pred": Y_pred,
            "Y_actual": Y_actual,
            "times": self.times,
            "pre_mask": self.pre_mask,
            "post_mask": self.post_mask,
            "cumulative_effect": cumulative_effect,
        }

        return CausalResult(
            method="Causal Impact (Structural Time Series)",
            estimand="Average Causal Effect",
            estimate=avg_effect,
            se=se_avg,
            pvalue=pvalue,
            ci=ci,
            alpha=self.alpha,
            n_obs=len(self.Y),
            detail=detail,
            model_info=model_info,
            _citation_key="causal_impact",
        )

    # ------------------------------------------------------------------
    # Structural time-series model
    # ------------------------------------------------------------------

    def _fit_structural_model(
        self,
        Y_pre: np.ndarray,
        X_pre: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """
        Fit the regression + AR(1)-state model on pre-intervention data.

        Model: Y_t = beta' * X_t + s_t + eps_t
               s_t = rho * s_{t-1} + eta_t

        Returns dict with fitted parameters.
        """
        n = len(Y_pre)

        if X_pre is not None and X_pre.shape[1] > 0:
            # Add intercept
            X_aug = np.column_stack([np.ones(n), X_pre])
            # OLS for regression coefficients
            try:
                beta = _lstsq(X_aug, Y_pre, rcond=None)[0]
            except np.linalg.LinAlgError:
                beta = np.zeros(X_aug.shape[1])
            residuals = Y_pre - X_aug @ beta
        else:
            X_aug = np.ones((n, 1))
            beta = np.array([np.mean(Y_pre)])
            residuals = Y_pre - beta[0]

        # A residual of this size is rounding error of the series: the fit is
        # exact. Relative, so that a series of small shares is not taken for
        # one without noise.
        rounding = 8.0 * float(np.finfo(float).eps) * float(np.abs(Y_pre).max())
        rounding = max(float(rounding), 1e-150)

        # Estimate AR(1) on residuals for local level dynamics
        if n > 2:
            r_lag = residuals[:-1]
            r_lead = residuals[1:]
            if np.std(r_lag) > rounding:
                rho = float(np.corrcoef(r_lag, r_lead)[0, 1])
                rho = float(np.clip(rho, -0.99, 0.99))
            else:
                rho = 0.0
        else:
            rho = 0.0

        # Variance decomposition
        sigma_obs = float(np.std(residuals, ddof=1)) if n > 1 else 1.0
        sigma_state = (
            sigma_obs * np.sqrt(1 - rho**2) if abs(rho) < 1 else sigma_obs * 0.1
        )

        return {
            "beta": beta,
            "rho": rho,
            "sigma_obs": max(sigma_obs, rounding),
            "sigma_state": max(sigma_state, rounding),
            "last_residual": residuals[-1] if len(residuals) > 0 else 0.0,
            "n_covariates": X_pre.shape[1] if X_pre is not None else 0,
        }

    #: above this many periods the dense n x n error covariance is skipped
    _DENSE_MAX = 5000

    def _post_error_cov(
        self,
        model: Dict[str, Any],
        Y_pre: np.ndarray,
        X_pre: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[Dict[str, float]], str]:
        """Post-period forecast-error covariance with parameter uncertainty."""
        from ._uncertainty import (
            error_covariance,
            forecast_error_cov,
            predictor_map,
            reml_ar1_noise,
        )

        n = len(self.Y)
        if n > self._DENSE_MAX:
            from ..exceptions import AssumptionWarning

            warnings.warn(
                AssumptionWarning(
                    f"causal_impact: {n} periods exceed the {self._DENSE_MAX} "
                    "for which the forecast-error covariance with parameter "
                    "uncertainty is formed; the interval is conditional on "
                    "the fitted parameters and will be too narrow.",
                    recovery_hint="Aggregate to a coarser frequency.",
                    diagnostics={"n_periods": n},
                ),
                stacklevel=4,
            )
            return self._post_forecast_cov(model), None, "conditional"
        Xo = (
            np.column_stack([np.ones(len(Y_pre)), X_pre])
            if X_pre is not None and X_pre.shape[1] > 0
            else np.ones((len(Y_pre), 1))
        )
        X_aug = (
            np.column_stack([np.ones(n), self.X])
            if self.X is not None and self.X.shape[1] > 0
            else np.ones((n, 1))
        )
        err = reml_ar1_noise(Y_pre, Xo)
        L = predictor_map(X_aug, self.pre_mask, model)
        self._error_inputs = (L, Xo)

        V = forecast_error_cov(L, error_covariance(n, err), self.pre_mask)
        return V, err, "reml_error_model"

    def _post_forecast_cov(self, model: Dict[str, Any]) -> np.ndarray:
        """Joint covariance of the post-period forecast errors.

        Under the fitted state space (state ``s_{t+1} = rho s_t + eta``,
        observation ``y_t = x_t'beta + s_t + eps``) with no updates after
        the intervention, ``s_u - a_u = rho^(u-t) (s_t - a_t) + noise`` for
        ``u > t``, so ``Cov(e_t, e_u) = rho^(u-t) P_t`` and
        ``Var(e_t) = P_t + sigma_obs^2``. Parameter uncertainty (beta, rho,
        the variances) is not propagated; this conditional variance is kept
        for reference (``se_total_conditional``).
        """
        P = np.asarray(model["_post_state_var"], dtype=float)
        rho = float(model["rho"])
        sigma_obs = float(model["sigma_obs"])
        m = len(P)
        idx = np.arange(m)
        lag = np.abs(idx[:, None] - idx[None, :])
        first = np.minimum(idx[:, None], idx[None, :])
        cov = (rho**lag) * P[first]
        cov[idx, idx] += sigma_obs**2
        _ret: np.ndarray = cov
        return _ret

    def _predict(
        self,
        model: Dict[str, Any],
        X_full: Optional[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate counterfactual predictions for all time periods.

        Returns (Y_pred, Y_pred_se) arrays.
        """
        n = len(self.Y)
        beta = np.asarray(model["beta"], dtype=float)
        rho = float(model["rho"])
        sigma_obs = float(model["sigma_obs"])
        sigma_state = float(model["sigma_state"])

        if X_full is not None and X_full.shape[1] > 0:
            X_aug = np.column_stack([np.ones(n), X_full])
        else:
            X_aug = np.ones((n, 1))

        # Regression component
        Y_reg = X_aug @ beta

        # Local level (state) component: AR(1) on residuals
        Y_pred = np.zeros(n)
        Y_pred_se = np.zeros(n)

        state = 0.0
        state_var = sigma_state**2
        post_state_var = []

        for t in range(n):
            Y_pred[t] = Y_reg[t] + state
            Y_pred_se[t] = np.sqrt(sigma_obs**2 + state_var)
            if not self.pre_mask[t]:
                post_state_var.append(state_var)

            if self.pre_mask[t]:
                # Update state with observed data (Kalman-like)
                innovation = self.Y[t] - Y_pred[t]
                K = state_var / (state_var + sigma_obs**2)  # Kalman gain
                state = rho * (state + K * innovation)
                state_var = rho**2 * (1 - K) * state_var + sigma_state**2
            else:
                # Post-period: propagate uncertainty (no update)
                state = rho * state
                state_var = rho**2 * state_var + sigma_state**2

        model["_post_state_var"] = np.asarray(post_state_var, dtype=float)
        return Y_pred, Y_pred_se


# Citation
CausalResult._CITATIONS["causal_impact"] = (
    "@article{brodersen2015inferring,\n"
    "  title={Inferring Causal Impact Using Bayesian Structural "
    "Time-Series Models},\n"
    "  author={Brodersen, Kay H and Gallusser, Fabian and "
    "Koehler, Jim and Remy, Nicolas and Scott, Steven L},\n"
    "  journal={The Annals of Applied Statistics},\n"
    "  volume={9},\n"
    "  number={1},\n"
    "  pages={247--274},\n"
    "  year={2015},\n"
    "  publisher={Institute of Mathematical Statistics}\n"
    "}"
)
