"""
Generalized Propensity Score (GPS) for continuous treatment effects.

Estimates the dose-response function E[Y(t)] and the average
dose-response derivative (marginal effect) for continuous treatments.

Approach:
1. Estimate GPS: f(T | X) using a normal density model.
   GPS_i = phi((T_i - m(X_i)) / sigma)
   where m(X) = E[T|X] is estimated by regression.

2. Estimate conditional outcome: E[Y | T, GPS] via flexible regression
   (GBM or kernel smoothing).

3. Average over GPS at each dose level to get E[Y(t)]:
   E[Y(t)] = E_X[ E[Y | T=t, GPS(t, X)] ]

References
----------
Hirano, K. & Imbens, G. W. (2004).
"The Propensity Score with Continuous Treatments." [@hirano2004propensity]

Kennedy, E. H., Ma, Z., McHugh, M. D., & Small, D. S. (2017).
"Non-parametric methods for doubly robust estimation of continuous
treatment effects." JRSS-B, 79(4), 1229-1245. [@kennedy2017parametric]
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats as sp_stats

# sklearn is imported lazily inside the methods that need it so that
# ``import statspai`` doesn't pull ~245 sklearn submodules through this
# file when the user never touches dose_response. ``BaseEstimator`` only
# appears in type annotations here and is gated behind ``TYPE_CHECKING``.
if TYPE_CHECKING:
    from sklearn.base import BaseEstimator

from .._input_validation import missing_named_columns
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import ColumnNotFound, MethodIncompatibility

#: ``model_info['headline_doses']``: what ``dose_25`` / ``dose_75`` are.
_HEADLINE_DOSES = "25th and 75th percentiles of the observed treatment"

# ======================================================================
# Public API
# ======================================================================


@accepts_aliases(seed="random_state")
@_expands_categorical("covariates")
def dose_response(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    n_dose_points: int = 20,
    dose_range: Optional[Tuple[float, float]] = None,
    treatment_model: "Optional[BaseEstimator]" = None,
    outcome_model: "Optional[BaseEstimator]" = None,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    random_state: int = 42,
    method: str = "gps",
    bandwidth: Optional[float] = None,
    n_folds: int = 5,
    *,
    density_floor: Optional[float] = None,
    trim: Optional[float] = None,
    doses: Optional[Sequence[float]] = None,
    transform: str = "identity",
    treat_degree: int = 2,
    gps_degree: int = 2,
    interaction: bool = True,
    outcome_type: str = "linear",
    delta: Optional[float] = None,
    density_sd: str = "ml",
) -> CausalResult:
    """
    Estimate the dose-response function for a continuous treatment.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Outcome variable.
    treat : str
        Continuous treatment variable.
    covariates : list of str
        Covariate names.
    n_dose_points : int, default 20
        Number of dose levels to evaluate.
    dose_range : tuple of (float, float), optional
        (min, max) dose range. If None, uses 5th-95th percentile.
    treatment_model : sklearn estimator, optional
        Model for E[T|X]. Default: GBM.
    outcome_model : sklearn estimator, optional
        Model for E[Y|T, GPS]. Default: GBM. The outcome model sees the two
        columns ``[T, GPS]``, so
        ``make_pipeline(PolynomialFeatures(2), LinearRegression())`` with
        ``treatment_model=LinearRegression()`` is the quadratic
        specification of Hirano and Imbens (2004).

        Neither choice is reliable in general. On a linear confounded
        design (``T = 1 + 0.8x + 0.3x2 + e``, ``Y = 0.8T + x + 0.5x2 + u``,
        n = 1000, 30 draws) the default GBM pair is nearly unbiased for the
        headline dose contrast (see Returns; bias -0.13 against a truth of about
        1.9) but noisy (SD 0.43) and its curve was never monotone, while the
        Hirano-Imbens quadratic is precise (SD 0.07) and badly biased
        (+1.27, close to the unadjusted slope), because ``E[Y | T, GPS]`` is
        not quadratic there. The default is therefore kept, and a call
        with both default models warns. For an average slope with valid
        inference use ``sp.dml(model='plr')``.
    n_bootstrap : int, default 200
        Bootstrap iterations for confidence bands. With
        ``method='hirano_imbens'``, 0 gives the analytic standard error of the
        stacked estimating equations instead.
    alpha : float, default 0.05
        Significance level.
    random_state : int, default 42
    method : {'gps', 'dr', 'hirano_imbens'}, default 'gps'
        ``'gps'``: the generalized-propensity-score regression of Hirano
        and Imbens (2004) with machine-learning models for both steps and
        bootstrap bands (the default, unchanged).
        ``'hirano_imbens'``: the parametric form of that paper as Stata
        ``doseresponse`` computes it: a normal model of the (transformed)
        treatment by maximum likelihood, a polynomial regression of the
        outcome on the treatment and its score, and the average over all
        rows at each dose. :func:`sp.gpscore` reports that treatment model
        and tests the balance. ``treatment_model`` / ``outcome_model`` are
        not used.
        ``'dr'``: the doubly robust curve of Kennedy, Ma, McHugh and Small
        (2017): a local linear regression of the pseudo-outcome
        ``(Y - mu(X, T)) / pi(T | X) * mean_j pi(T | X_j) + mean_j
        mu(X_j, T)`` on ``T``, consistent if either the outcome regression
        ``mu`` (``outcome_model``, on ``[X, T]``; default gradient
        boosting) or the normal treatment density ``pi``
        (``treatment_model`` for its mean, default linear, and a linear
        regression of squared residuals for its variance) is right.
        Nuisances are cross-fitted (``n_folds``); the bandwidth minimises
        the smoother's leave-one-out risk unless ``bandwidth`` is given;
        bands are the robust local-linear sandwich on the pseudo-outcomes
        (no bootstrap), for the smoothed curve. R ``npcausal::ctseff``
        computes the same estimator with other nuisance and smoothing
        choices; the curves agree in shape, not to parity.
    bandwidth : float, optional
        ``method='dr'``: kernel bandwidth in units of the treatment.
    n_folds : int, default 5
        ``method='dr'``: cross-fitting folds (1 = no cross-fitting).
    density_floor : float, optional
        ``method='dr'``: lower bound for the estimated conditional density of
        the treatment, stated for the standardized dose ``T / sd(T)`` (a
        normal density peaks at 0.4), say 0.01. Without it a row whose dose
        has a density of numerically zero stops the estimation.
        ``model_info['n_floored']`` counts the rows concerned.
    trim : float, optional
        ``method='dr'``: rows whose standardized density is below this value
        are left out of the smoother (``model_info['n_trimmed']``); they still
        count in the averages over the covariates, so the target population is
        the whole sample. Where either bound binds, the curve rests on the
        outcome model.
    doses : sequence of float, optional
        Doses at which to evaluate the curve, instead of ``n_dose_points``
        equally spaced ones (Stata ``tpoints()``). Any method.
    transform : {'identity', 'log', 'lnskew0', 'bcskew0', 'boxcox'}
        ``method='hirano_imbens'``: function of the treatment modelled as
        normal, see :func:`sp.gpscore`. The outcome regression always uses
        the treatment on its own scale.
    treat_degree, gps_degree : {1, 2, 3}, default 2
        ``method='hirano_imbens'``: powers of the treatment and of its score
        in the outcome regression. The default is the quadratic of the paper;
        Stata's defaults are linear.
    interaction : bool, default True
        ``method='hirano_imbens'``: include treatment times score.
    outcome_type : {'linear', 'logit', 'poisson'}, default 'linear'
        ``method='hirano_imbens'``: outcome regression.
    delta : float, optional
        ``method='hirano_imbens'``: also report the effect of raising the
        dose by ``delta`` (columns ``delta_effect``, ``delta_se``).
    density_sd : {'ml', 'unbiased'}, default 'ml'
        ``method='hirano_imbens'``: residual standard deviation of the normal
        treatment model. ``'ml'`` divides the residual sum of squares by
        ``n`` (Stata ``doseresponse``), ``'unbiased'`` by ``n`` minus the
        number of coefficients (R ``causaldrf::hi_est``).

        .. versionadded:: 1.62.0

    Returns
    -------
    CausalResult
        detail contains the dose-response curve:
        columns 'dose', 'response', 'se', 'ci_lower', 'ci_upper'.
        model_info contains 'avg_marginal_effect' (derivative).

        ``estimate`` (``model_info['effect_25_to_75']``) is the curve at
        the 75th percentile of the observed treatment minus the curve at
        its 25th percentile: the effect of moving the dose across its
        interquartile range. The two doses are in ``model_info['dose_25']``
        and ``model_info['dose_75']`` and are printed by ``summary()``.
        They are empirical quantiles of the treatment column (rows with a
        missing value dropped), so they do not depend on
        ``n_dose_points`` or ``dose_range``; the curve is evaluated at
        them in addition to the grid.

        .. versionchanged:: 1.44
           The two doses were grid points ``int(0.25 k)`` and
           ``int(0.75 k)`` of the ``k = n_dose_points`` equally spaced
           doses, which sit 26% and 79% of the way along the default 5th
           to 95th percentile range for ``k = 20`` and moved with ``k``.
           The curve in ``detail`` is unchanged.

    Notes
    -----
    .. versionchanged:: 1.62.0
        The default tree ensembles are grown on covariates (and outcomes) of
        order one; scikit-learn's absolute tie rule used to ignore differences
        below 1e-7 in a covariate.

    Examples
    --------
    >>> import statspai as sp, numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> age = rng.normal(40, 10, n)
    >>> weight = rng.normal(70, 12, n)
    >>> dosage = 0.5 * age + rng.normal(0, 5, n)      # confounded dose
    >>> outcome = 0.2 * dosage + 0.1 * weight + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"outcome": outcome, "dosage": dosage,
    ...                    "age": age, "weight": weight})
    >>> result = sp.dose_response(df, y="outcome", treat="dosage",
    ...                           covariates=["age", "weight"],
    ...                           n_dose_points=10, n_bootstrap=20)
    >>> curve = result.detail            # dose-response curve
    >>> curve.shape
    (10, 6)
    >>> list(curve.columns)
    ['dose', 'response', 'se', 'ci_lower', 'ci_upper', 'marginal_effect']

    The parametric curve of Hirano and Imbens (Stata ``doseresponse``), with
    analytic standard errors:

    >>> hi = sp.dose_response(df, y="outcome", treat="dosage",
    ...                       covariates=["age", "weight"],
    ...                       method="hirano_imbens", doses=[15, 20, 25],
    ...                       n_bootstrap=0)
    >>> hi.detail["dose"].tolist()
    [15.0, 20.0, 25.0]

    References
    ----------
    [@hirano2004propensity], [@kennedy2017parametric], [@bia2008stata]
    """
    if method not in ("gps", "dr", "hirano_imbens"):
        raise MethodIncompatibility(
            "dose_response: method must be 'gps', 'dr' or 'hirano_imbens'; got "
            f"{method!r}.",
            recovery_hint="Use method='dr' for the doubly robust curve.",
        )
    _refuse_foreign_options(
        method,
        dr={"density_floor": density_floor, "trim": trim},
        hirano_imbens={
            "transform": None if transform == "identity" else transform,
            "treat_degree": None if treat_degree == 2 else treat_degree,
            "gps_degree": None if gps_degree == 2 else gps_degree,
            "interaction": None if interaction else False,
            "outcome_type": None if outcome_type == "linear" else outcome_type,
            "delta": delta,
            "density_sd": None if density_sd == "ml" else density_sd,
        },
    )
    if method == "hirano_imbens" and (
        treatment_model is not None or outcome_model is not None
    ):
        raise MethodIncompatibility(
            "dose_response(method='hirano_imbens') fits a normal treatment model "
            "and a polynomial outcome regression; treatment_model= and "
            "outcome_model= belong to method='gps' and method='dr'.",
            recovery_hint="Use transform=, treat_degree=, gps_degree=, "
            "outcome_type=, or method='gps'.",
        )
    if method == "gps" and treatment_model is None and outcome_model is None:
        import warnings

        from ..exceptions import StatsPAIWarning

        warnings.warn(
            StatsPAIWarning(
                "sp.dose_response with its default gradient-boosting models "
                "gives a noisy, often non-monotone curve (on a linear "
                "confounded design with n = 1000 the 25th-75th percentile "
                "effect had SD 0.43 against a truth of 1.9); treat the curve "
                "shape with caution.",
                recovery_hint=(
                    "Pass treatment_model= / outcome_model= suited to the "
                    "design, check result.model_info['curve_monotone'], or "
                    "use sp.dml(model='plr') for an average slope."
                ),
                alternative_functions=["sp.dml", "sp.continuous_did"],
            ),
            stacklevel=2,
        )
    est = DoseResponse(
        data=data,
        y=y,
        treat=treat,
        covariates=covariates,
        n_dose_points=n_dose_points,
        dose_range=dose_range,
        treatment_model=treatment_model,
        outcome_model=outcome_model,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        random_state=random_state,
    )
    est.method = method
    est.bandwidth = bandwidth
    est.n_folds = int(n_folds)
    est.density_floor = density_floor
    est.trim = trim
    est.doses = None if doses is None else np.unique(np.asarray(doses, dtype=float))
    est.hi_options = {
        "transform": transform,
        "treat_degree": treat_degree,
        "gps_degree": gps_degree,
        "interaction": bool(interaction),
        "outcome_type": outcome_type,
        "density_sd": density_sd,
    }
    est.delta = delta
    return est.fit()


def _refuse_foreign_options(method: str, **groups: Dict[str, Any]) -> None:
    """An option of another method would be ignored; say so instead."""
    for owner, options in groups.items():
        given = [name for name, value in options.items() if value is not None]
        if given and owner != method:
            raise MethodIncompatibility(
                f"dose_response: {', '.join(given)} belong(s) to "
                f"method={owner!r}; got method={method!r}.",
                recovery_hint=f"Add method={owner!r} or drop the option.",
            )


# ======================================================================
# DoseResponse class
# ======================================================================


class DoseResponse:
    """
    Generalized Propensity Score dose-response estimator.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    treat : str
    covariates : list of str
    n_dose_points : int
    dose_range : tuple, optional
    treatment_model : sklearn estimator, optional
    outcome_model : sklearn estimator, optional
    n_bootstrap : int
    alpha : float
    random_state : int

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 150
    >>> age = rng.normal(50, 10, n)
    >>> weight = rng.normal(70, 12, n)
    >>> dosage = 0.5 * age + 0.3 * weight + rng.normal(0, 5, n)
    >>> outcome = 0.8 * dosage + 0.2 * age + rng.normal(0, 3, n)
    >>> df = pd.DataFrame({"outcome": outcome, "dosage": dosage,
    ...                    "age": age, "weight": weight})
    >>> est = sp.DoseResponse(df, y="outcome", treat="dosage",
    ...                       covariates=["age", "weight"],
    ...                       n_dose_points=6, n_bootstrap=8, random_state=0)
    >>> res = est.fit()
    >>> isinstance(res, sp.CausalResult)
    True
    >>> list(res.detail.columns)
    ['dose', 'response', 'se', 'ci_lower', 'ci_upper', 'marginal_effect']

    References
    ----------
    [@hirano2004propensity], [@kennedy2017parametric]
    """

    # Set by :func:`dose_response` before ``fit`` (declared for the checker).
    method: str
    bandwidth: Optional[float]
    n_folds: int
    density_floor: Optional[float] = None
    trim: Optional[float] = None
    doses: Optional[np.ndarray] = None
    hi_options: Optional[Dict[str, Any]] = None
    delta: Optional[float] = None

    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        treat: str,
        covariates: List[str],
        n_dose_points: int = 20,
        dose_range: Optional[Tuple[float, float]] = None,
        treatment_model: "Optional[BaseEstimator]" = None,
        outcome_model: "Optional[BaseEstimator]" = None,
        n_bootstrap: int = 200,
        alpha: float = 0.05,
        random_state: int = 42,
    ) -> None:
        from sklearn.ensemble import GradientBoostingRegressor

        from ..core._unit_learners import tree_units

        self.data = data
        self.y = y
        self.treat = treat
        self.covariates = covariates
        self.n_dose_points = n_dose_points
        self.dose_range = dose_range
        # method='dr' has its own defaults (linear treatment mean, boosted
        # outcome); it must see what the user passed, not the GPS defaults.
        self._user_models = (treatment_model, outcome_model)
        self.treatment_model = (
            treatment_model
            if treatment_model is not None
            else tree_units(
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    random_state=random_state,
                )
            )
        )
        self.outcome_model = (
            outcome_model
            if outcome_model is not None
            else tree_units(
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    random_state=random_state,
                )
            )
        )
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha
        self.random_state = random_state

    def fit(self) -> CausalResult:
        """Estimate the dose-response function."""
        cols = [self.y, self.treat] + self.covariates
        missing = [c for c in cols if c not in self.data.columns]
        if missing:
            raise ColumnNotFound.from_missing(
                missing_named_columns(
                    {"y": self.y, "treat": self.treat, "covariates": self.covariates},
                    self.data.columns,
                ),
                self.data.columns,
                message=f"Columns not found in data: {missing}",
            )

        clean = self.data[cols].dropna()
        Y = clean[self.y].values.astype(np.float64)
        T = clean[self.treat].values.astype(np.float64)
        X = clean[self.covariates].values.astype(np.float64)
        n = len(Y)

        # Dose grid
        if self.dose_range is None:
            t_lo, t_hi = np.percentile(T, [5, 95])
        else:
            t_lo, t_hi = self.dose_range
        dose_grid = np.linspace(t_lo, t_hi, self.n_dose_points)
        if self.doses is not None:
            dose_grid = self.doses
            t_lo, t_hi = float(dose_grid[0]), float(dose_grid[-1])
        # Headline contrast: the curve at the 75th minus the 25th
        # percentile of the observed dose. Both paths evaluate the curve
        # pointwise, so the two extra doses leave the grid values as they
        # were.
        q25, q75 = (float(q) for q in np.percentile(T, [25, 75]))
        eval_grid = np.concatenate([dose_grid, [q25, q75]])
        k = len(dose_grid)

        if getattr(self, "method", "gps") == "dr":
            return self._fit_dr(Y, T, X, dose_grid, t_lo, t_hi, q25, q75)
        if getattr(self, "method", "gps") == "hirano_imbens":
            from .hirano_imbens import hirano_imbens_curve

            return hirano_imbens_curve(
                Y,
                T,
                X,
                dose_grid,
                (q25, q75),
                delta=self.delta,
                n_bootstrap=self.n_bootstrap,
                alpha=self.alpha,
                random_state=self.random_state,
                opts=dict(self.hi_options or {}),
                covariate_names=self.covariates,
            )

        # Estimate dose-response curve
        full_curve = self._estimate_curve(Y, T, X, eval_grid, n)
        dr_curve = full_curve[:k]

        # Bootstrap for confidence bands
        rng = np.random.RandomState(self.random_state)
        boot_full = np.zeros((self.n_bootstrap, k + 2))

        for b in range(self.n_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            boot_full[b] = self._estimate_curve(Y[idx], T[idx], X[idx], eval_grid, n)
        boot_curves = boot_full[:, :k]

        dr_se = np.std(boot_curves, axis=0, ddof=1)
        z_crit = sp_stats.norm.ppf(1 - self.alpha / 2)
        ci_lower = dr_curve - z_crit * dr_se
        ci_upper = dr_curve + z_crit * dr_se

        # Average marginal effect (numerical derivative)
        if len(dose_grid) >= 2:
            spacing = dose_grid[1] - dose_grid[0] if self.doses is None else dose_grid
            marginal_effects = np.gradient(dr_curve, spacing)
            avg_marginal_effect = float(np.mean(marginal_effects))
        else:
            avg_marginal_effect = 0.0
            marginal_effects = np.zeros_like(dr_curve)

        # Headline: effect of going from the 25th to the 75th percentile
        # of the observed dose.
        effect_iqr = float(full_curve[k + 1] - full_curve[k])

        # SE of the IQR effect
        boot_iqr = boot_full[:, k + 1] - boot_full[:, k]
        se_iqr = float(np.std(boot_iqr, ddof=1))

        if se_iqr > 0:
            z_stat = effect_iqr / se_iqr
            pvalue = float(2 * sp_stats.norm.sf(abs(z_stat)))
        else:
            pvalue = 0.0
        ci = (effect_iqr - z_crit * se_iqr, effect_iqr + z_crit * se_iqr)

        detail = pd.DataFrame(
            {
                "dose": dose_grid,
                "response": dr_curve,
                "se": dr_se,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "marginal_effect": marginal_effects,
            }
        )

        model_info = {
            "dose_range": (float(t_lo), float(t_hi)),
            "n_dose_points": k,
            "avg_marginal_effect": avg_marginal_effect,
            "effect_25_to_75": effect_iqr,
            "dose_25": q25,
            "dose_75": q75,
            "headline_doses": _HEADLINE_DOSES,
            "curve_monotone": bool(
                np.all(np.diff(dr_curve) > 0) or np.all(np.diff(dr_curve) < 0)
            ),
        }

        return CausalResult(
            method="Dose-Response (GPS, Hirano & Imbens 2004)",
            estimand="E[Y(t75)] - E[Y(t25)]",
            estimate=effect_iqr,
            se=se_iqr,
            pvalue=pvalue,
            ci=ci,
            alpha=self.alpha,
            n_obs=n,
            detail=detail,
            model_info=model_info,
            _citation_key="dose_response",
        )

    def _fit_dr(
        self,
        Y: np.ndarray,
        T: np.ndarray,
        X: np.ndarray,
        dose_grid: np.ndarray,
        t_lo: float,
        t_hi: float,
        q25: float,
        q75: float,
    ) -> CausalResult:
        from .dr import dr_curve

        k = len(dose_grid)
        out = dr_curve(
            Y,
            T,
            X,
            np.concatenate([dose_grid, [q25, q75]]),
            treatment_model=self._user_models[0],
            outcome_model=self._user_models[1],
            bandwidth=self.bandwidth,
            n_folds=self.n_folds,
            random_state=self.random_state,
            alpha=self.alpha,
            density_floor=self.density_floor,
            trim=self.trim,
        )
        # The last two evaluation points are the quartiles of the dose.
        effect = float(out["est"][k + 1] - out["est"][k])
        se_eff = float(
            np.sqrt(np.sum((out["influence"][k + 1] - out["influence"][k]) ** 2))
        )
        est = out["est"][:k]
        z = sp_stats.norm.ppf(1 - self.alpha / 2)
        marg = np.gradient(est, dose_grid) if k >= 2 else np.zeros_like(est)
        detail = pd.DataFrame(
            {
                "dose": dose_grid,
                "response": est,
                "se": out["se"][:k],
                "ci_lower": out["ci_lower"][:k],
                "ci_upper": out["ci_upper"][:k],
                "marginal_effect": marg,
            }
        )
        info = {
            "method": "dr",
            "dose_range": (float(t_lo), float(t_hi)),
            "n_dose_points": k,
            "bandwidth": out["bandwidth"],
            "bandwidth_risk": out["bw_risk"],
            "avg_marginal_effect": float(np.mean(marg)),
            "effect_25_to_75": effect,
            "dose_25": q25,
            "dose_75": q75,
            "headline_doses": _HEADLINE_DOSES,
            "curve_monotone": bool(
                np.all(np.diff(est) > 0) or np.all(np.diff(est) < 0)
            ),
            "pseudo_outcomes": out["pseudo_outcomes"],
        }
        info.update(out["info"])
        return CausalResult(
            method="Dose-Response (doubly robust, Kennedy et al. 2017)",
            estimand="E[Y(t75)] - E[Y(t25)]",
            estimate=effect,
            se=se_eff,
            pvalue=(
                float(2 * sp_stats.norm.sf(abs(effect / se_eff)))
                if se_eff > 0
                else float("nan")
            ),
            ci=(effect - z * se_eff, effect + z * se_eff),
            alpha=self.alpha,
            n_obs=len(Y),
            detail=detail,
            model_info=info,
            _citation_key="dose_response",
        )

    def _estimate_curve(
        self,
        Y: np.ndarray,
        T: np.ndarray,
        X: np.ndarray,
        dose_grid: np.ndarray,
        n: int,
    ) -> np.ndarray:
        """Estimate E[Y(t)] at each dose level."""
        from sklearn.base import clone

        # Step 1: Treatment model E[T|X]
        t_model = clone(self.treatment_model)
        t_model.fit(X, T)
        T_hat = t_model.predict(X)
        residuals = T - T_hat
        sigma = max(np.std(residuals), 1e-8)

        # Step 2: GPS for observed treatments
        gps = sp_stats.norm.pdf(T, loc=T_hat, scale=sigma)

        # Step 3: Outcome model E[Y | T, GPS]
        TX = np.column_stack([T, gps])
        y_model = clone(self.outcome_model)
        y_model.fit(TX, Y)

        # Step 4: For each dose t, compute E_X[E[Y | T=t, GPS(t,X)]]
        curve = np.zeros(len(dose_grid))
        for k, t in enumerate(dose_grid):
            gps_t = sp_stats.norm.pdf(t, loc=T_hat, scale=sigma)
            tx_t = np.column_stack([np.full(n, t), gps_t])
            curve[k] = np.mean(y_model.predict(tx_t))

        return curve


# ======================================================================
# Citation
# ======================================================================

CausalResult._CITATIONS["dose_response"] = (
    "@incollection{hirano2004propensity,\n"
    "  title={The Propensity Score with Continuous Treatments},\n"
    "  author={Hirano, Keisuke and Imbens, Guido W},\n"
    "  booktitle={Applied Bayesian Modeling and Causal Inference from "
    "Incomplete-Data Perspectives},\n"
    "  pages={73--84},\n"
    "  year={2004},\n"
    "  publisher={Wiley}\n"
    "}"
)
