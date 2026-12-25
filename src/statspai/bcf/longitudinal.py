"""
BCFLong — hierarchical Bayesian Causal Forest for longitudinal data.

Prevot, Häring, Nichols, Holmes & Ganjgahi (arXiv:2508.08418, 2025)
extend BCF to longitudinal/panel data with a two-level hierarchy:

* Level 1 (observation): ``Y_{it} = mu_t(X_{it}) + tau_t(X_{it}) D_{it} + u_i + e_{it}``
* Level 2 (subject)    : ``u_i ~ Normal(0, sigma_u^2)`` (random intercept)

Both ``mu_t`` and ``tau_t`` can evolve across time, which is critical
when the treatment effect itself is dynamic (e.g. learning curves,
washout, compliance drift). The paper ran it on multiple-sclerosis
clinical-trial data. **This module is an approximation, not the paper's
model**: ordinary ensembles stand in for the soft-tree (SoftBART) priors,
the random intercept is estimated by alternating passes, and a unit-level
bootstrap stands in for the posterior. Its numbers are not BCFLong's
posterior summaries.

References
----------
Prevot, E., Häring, D. A., Nichols, T. E., Holmes, C. C., & Ganjgahi, H.
(2025). "A hierarchical modelling approach for Bayesian Causal Forests
on longitudinal data: A Case Study in Multiple Sclerosis Clinical
Trials." arXiv:2508.08418.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._critical import level_label
from ..exceptions import AssumptionWarning, IdentificationFailure, MethodIncompatibility

# sklearn is imported lazily inside the helpers that need it so that
# ``import statspai`` doesn't pull ~245 sklearn submodules through this
# file when the user never touches bcf_longitudinal.

__all__ = ["bcf_longitudinal", "BCFLongResult"]


@dataclass
class BCFLongResult(ResultProtocolMixin):
    """Longitudinal BCF output container.

    Holds per-time and average treatment effects plus per-(unit, time)
    CATE estimates produced by :func:`bcf_longitudinal`.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(53)
    >>> rows = []
    >>> for u in range(40):
    ...     x1, x2, u_eff = rng.normal(), rng.normal(), rng.normal(0, 0.3)
    ...     for t in range(4):
    ...         d = int(rng.uniform() < 0.5)
    ...         y = (0.5 * x1 + 0.3 * x2 + 1.5 * d + u_eff
    ...              + 0.2 * t + rng.normal(0, 0.3))
    ...         rows.append({"unit": u, "time": t, "y": y, "d": d,
    ...                      "x1": x1, "x2": x2})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.bcf_longitudinal(  # doctest: +SKIP
    ...     df, outcome="y", treatment="d", unit="unit", time="time",
    ...     covariates=["x1", "x2"], n_trees_mu=80, n_trees_tau=30,
    ...     n_bootstrap=30, random_state=53,
    ... )
    >>> res.average_ate  # ATE averaged over time  # doctest: +SKIP
    >>> res.per_time_ate  # per-time ATE table  # doctest: +SKIP
    """

    _citation_keys = ("prevot2025hierarchical",)

    per_time_ate: pd.DataFrame  # columns: time, ate, se, ci_low, ci_high
    average_ate: float
    average_se: float
    average_ci: tuple
    individual_cate: pd.DataFrame  # per-(unit, time) CATE
    model_info: Dict = field(default_factory=dict)
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def to_dict(self) -> dict:
        """JSON-safe dict of every field (agent-native serialization)."""
        from .._result_serialize import result_to_dict

        return result_to_dict(self)

    def summary(self) -> str:
        lo, hi = self.average_ci
        lines = [
            "Longitudinal BCF approximation (ensembles + unit bootstrap)",
            "=" * 64,
            "  Not the BCFLong posterior of Prevot et al. (2025): no SoftBART",
            "  prior, no MCMC; intervals are bootstrap percentiles.",
            f"  Average ATE (over time) : {self.average_ate:.6f}",
            f"  SE                      : {self.average_se:.6f}",
            f"  {level_label(self.alpha)} CI                  : [{lo:.6f}, {hi:.6f}]",
            "",
            "Per-time ATE:",
            self.per_time_ate.to_string(index=False, float_format="%.4f"),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"<BCFLongResult: {len(self.per_time_ate)} time points, "
            f"avg ATE = {self.average_ate:.4f}>"
        )


def _estimate_propensity(
    X: np.ndarray,
    D: np.ndarray,
    random_state: int,
) -> np.ndarray:
    """Out-of-fold propensity scores.

    The score of a row must not be fitted on that row's own treatment:
    an in-sample boosted classifier pushes treated rows above and control
    rows below the truth, and anything built from ``e`` then differs by
    arm for a reason that has nothing to do with the outcome.
    """
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from ..core._unit_learners import tree_units

    clf = tree_units(
        GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            random_state=random_state,
        )
    )
    n_folds = int(min(5, np.bincount(D.astype(int)).min()))
    if n_folds < 2:
        return np.full(len(D), float(np.clip(D.mean(), 0.01, 0.99)))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    p = cross_val_predict(clf, X, D, cv=cv, method="predict_proba")[:, 1]
    return np.clip(np.asarray(p, dtype=float), 0.01, 0.99)


def _fit_mu_tau_at_time(
    X: np.ndarray,
    Y: np.ndarray,
    D: np.ndarray,
    e: np.ndarray,
    unit_effect: np.ndarray,
    n_trees_mu: int = 200,
    n_trees_tau: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit BCF prognostic/treatment forests at a single time point.

    Uses a T-learner variant for ``tau`` to avoid the "mu absorbs tau"
    failure mode when D is a free forest feature:

    * mu_0(X, e) = E[Y - u_i | X, e, D=0] fit on controls.
    * mu_1(X, e) = E[Y - u_i | X, e, D=1] fit on treated.
    * mu(X, e)  = (1-e)*mu_0 + e*mu_1  — BCF-style propensity weighting.
    * tau(X)    = shrunk forest on mu_1(X,e) - mu_0(X,e).
    """
    from sklearn.ensemble import RandomForestRegressor

    from ..core._unit_learners import tree_units

    X_full = np.column_stack([X, e])
    Y_resid = Y - unit_effect
    treated = D == 1
    control = ~treated
    rs = int(random_state) % (2**31)

    def _fit(mask: np.ndarray) -> Any:
        if mask.sum() < 5:
            return None
        rf = tree_units(
            RandomForestRegressor(
                n_estimators=n_trees_mu,
                max_depth=None,
                min_samples_leaf=5,
                random_state=rs,
            )
        )
        rf.fit(X_full[mask], Y_resid[mask])
        return rf

    rf_0 = _fit(control)
    rf_1 = _fit(treated)
    if rf_0 is None or rf_1 is None:
        # Too few per arm — degenerate.
        mu_hat = np.zeros_like(Y)
        tau_hat = np.zeros_like(Y)
        return mu_hat, tau_hat
    mu0 = rf_0.predict(X_full)
    mu1 = rf_1.predict(X_full)
    # Propensity-weighted mu (BCF trick).
    mu_hat = (1.0 - e) * mu0 + e * mu1
    # Shrinkage forest for tau on the per-unit CATE.
    diff = mu1 - mu0
    rf_tau = tree_units(
        RandomForestRegressor(
            n_estimators=n_trees_tau,
            max_depth=None,
            min_samples_leaf=5,
            random_state=rs,
        )
    )
    rf_tau.fit(X, diff)
    tau_hat = rf_tau.predict(X)
    return mu_hat, tau_hat


@accepts_aliases(id="unit", treat="treatment", y="outcome", seed="random_state")
@_expands_categorical("covariates")
def bcf_longitudinal(
    data: pd.DataFrame,
    *,
    outcome: str,
    treatment: str,
    unit: str,
    time: str,
    covariates: Sequence[str],
    n_trees_mu: int = 200,
    n_trees_tau: int = 50,
    n_bootstrap: int = 100,
    alpha: float = 0.05,
    random_state: int = 42,
) -> BCFLongResult:
    """Time-varying treatment effects on panel data (ensemble BCFLong approximation).

    **Not the BCFLong posterior.** The model of Prevot et al. (2025) is
    ``Y_ij = mu(K_ij, pi_i) + tau(W_i, t_ij) Z_i + T_ij alpha_i + e_ij`` with
    soft-tree (SoftBART) priors on ``mu`` and ``tau``, a subject-level
    treatment, subject random intercepts and time slopes under Gaussian,
    inverse-Wishart or horseshoe priors, and a Gibbs sampler. This function
    fits per-period random forests for ``mu_t`` and ``tau_t`` with a
    unit random intercept and reports a unit-level cluster bootstrap; the
    intervals are bootstrap percentiles, not credible intervals. The
    authors' R scripts (github.com/emmaprevot/BCFLong, on CRAN SoftBart)
    run the paper's model; StatsPAI has no soft-tree sampler, so it is not
    reproduced here.

    Parameters
    ----------
    data : DataFrame
        Long-format panel. ``(unit, time)`` should be unique per row.
    outcome, treatment, unit, time : str
    covariates : sequence of str
    n_trees_mu, n_trees_tau : int
        BCF regularisation: ``n_trees_tau < n_trees_mu`` shrinks toward
        homogeneous effects.
    n_bootstrap : int, default 100
        Bootstrap draws for the standard errors; at least 20.
    alpha : float, default 0.05
    random_state : int, default 42

    Returns
    -------
    BCFLongResult

    Notes
    -----
    The hierarchy is handled by iteratively:

    1. Estimate unit random intercepts ``u_i`` as the unit-demeaned
       average of current residuals.
    2. Fit the mu/tau forests at each time slice on ``Y - u_i``.
    3. Update residuals and iterate (2 passes suffice in practice).

    Point estimates come from the final pass; uncertainty comes from
    nonparametric unit-level cluster-bootstrap — the correct resampling
    unit for panel data.

    References
    ----------
    Prevot, Häring, Nichols, Holmes & Ganjgahi
    (arXiv:2508.08418, 2025). [@prevot2025hierarchical]
    Hahn, Murray, Carvalho (2020), Bayesian Analysis.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(53)
    >>> rows = []
    >>> for u in range(40):
    ...     x1, x2, u_eff = rng.normal(), rng.normal(), rng.normal(0, 0.3)
    ...     for t in range(4):
    ...         d = int(rng.uniform() < 0.5)
    ...         y = (0.5 * x1 + 0.3 * x2 + 1.5 * d + u_eff
    ...              + 0.2 * t + rng.normal(0, 0.3))
    ...         rows.append({"unit": u, "time": t, "y": y, "d": d,
    ...                      "x1": x1, "x2": x2})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.bcf_longitudinal(  # doctest: +SKIP
    ...     df, outcome="y", treatment="d", unit="unit", time="time",
    ...     covariates=["x1", "x2"], n_trees_mu=80, n_trees_tau=30,
    ...     n_bootstrap=30, random_state=53,
    ... )
    >>> res.per_time_ate  # doctest: +SKIP
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "sp.bcf_longitudinal: "
            f"`data` must be a pandas DataFrame; got {type(data).__name__}."
        )
    check_columns(
        data,
        {
            "outcome": outcome,
            "treatment": treatment,
            "unit": unit,
            "time": time,
            "covariates": list(covariates),
        },
        function="sp.bcf_longitudinal",
    )
    if int(data[outcome].notna().sum()) < 2:
        raise ValueError(
            f"outcome '{outcome}' has fewer than 2 non-missing values; "
            "cannot fit the longitudinal BCF."
        )
    df = data.copy()
    if df[[unit, time]].duplicated().any():
        raise ValueError(f"({unit}, {time}) must be unique per row — found duplicates.")

    time_vals = sorted(df[time].unique())
    if len(time_vals) < 2:
        raise ValueError(
            "`bcf_longitudinal` requires >= 2 distinct time points. "
            "For a single time point use sp.bcf()."
        )

    def _single_pass(df_in: pd.DataFrame, seed: int) -> tuple:
        """Run two-pass BCFLong on one bootstrap draw (or original data)."""
        units = df_in[unit].unique()
        u_effect = {u: 0.0 for u in units}
        tau_panel: Dict = {}
        mu_panel: Dict = {}
        e_panel: Dict = {}
        for pass_i in range(2):
            mu_panel, tau_panel = {}, {}
            for t in time_vals:
                slice_t = df_in.loc[df_in[time] == t]
                if slice_t.empty:
                    continue
                X_t = slice_t[list(covariates)].to_numpy(dtype=float)
                Y_t = slice_t[outcome].to_numpy(dtype=float)
                D_t = slice_t[treatment].to_numpy(dtype=int)
                ue_t = np.array([u_effect[u] for u in slice_t[unit]])
                if np.unique(D_t).size < 2:
                    # No treatment variation at this time: the effect is
                    # not identified. The period keeps its level (so the
                    # unit effects are not loaded with it) and reports
                    # NaN, which the averages skip.
                    mu_panel[t] = np.full_like(Y_t, float(np.mean(Y_t - ue_t)))
                    tau_panel[t] = np.full_like(Y_t, np.nan)
                    continue
                if t not in e_panel:  # does not depend on the pass
                    e_panel[t] = _estimate_propensity(
                        X_t, D_t, seed + time_vals.index(t)
                    )
                e_t = e_panel[t]
                mu_hat, tau_hat = _fit_mu_tau_at_time(
                    X_t,
                    Y_t,
                    D_t,
                    e_t,
                    ue_t,
                    n_trees_mu=n_trees_mu,
                    n_trees_tau=n_trees_tau,
                    random_state=seed,
                )
                mu_panel[t] = mu_hat
                tau_panel[t] = tau_hat
            # Update unit random effect via unit-level mean of residual.
            resid_rows = []
            for t in time_vals:
                slice_t = df_in.loc[df_in[time] == t]
                if slice_t.empty:
                    continue
                idx = slice_t.index
                Y_t = slice_t[outcome].to_numpy(dtype=float)
                D_t = slice_t[treatment].to_numpy(dtype=float)
                mu_hat = mu_panel[t]
                tau_hat = tau_panel[t]
                # mu_hat is the propensity-weighted mean (1-e)*mu0 + e*mu1,
                # so the fitted value of a row is mu_hat + tau*(D - e).
                # Subtracting tau*D instead leaves -e*tau in the residual,
                # which loads the unit effect with the unit's treatment
                # share and biases the second pass away from zero.
                if t in e_panel:
                    r = Y_t - mu_hat - tau_hat * (D_t - e_panel[t])
                else:
                    r = Y_t - mu_hat
                resid_rows.append(
                    pd.DataFrame(
                        {
                            "unit": slice_t[unit].to_numpy(),
                            "r": r,
                        },
                        index=idx,
                    )
                )
            rd = pd.concat(resid_rows, axis=0)
            u_effect = rd.groupby("unit")["r"].mean().to_dict()
        return tau_panel, mu_panel, u_effect

    # --- Point estimates ---------------------------------------------------
    tau_panel, mu_panel, u_effect = _single_pass(df, random_state)
    per_time_ate_rows = []
    individual_rows = []
    for t in time_vals:
        slice_t = df.loc[df[time] == t]
        if slice_t.empty or t not in tau_panel:
            continue
        tau_hat = tau_panel[t]
        per_time_ate_rows.append(
            {
                "time": t,
                "ate_point": float(tau_hat.mean()),
                "n": int(len(slice_t)),
            }
        )
        individual_rows.append(
            pd.DataFrame(
                {
                    unit: slice_t[unit].to_numpy(),
                    time: t,
                    "cate": tau_hat,
                }
            )
        )
    per_time_ate = pd.DataFrame(per_time_ate_rows)
    unidentified = per_time_ate.loc[per_time_ate["ate_point"].isna(), "time"].tolist()
    if unidentified:
        warnings.warn(
            f"No treatment variation at time(s) {unidentified}; the effect "
            "there is not identified. Those periods report NaN and are "
            "left out of the average.",
            AssumptionWarning,
            stacklevel=2,
        )
    if len(unidentified) == len(per_time_ate):
        raise IdentificationFailure(
            "No time point has both treated and control observations; "
            "the treatment effect is not identified."
        )
    individual_cate = pd.concat(individual_rows, axis=0, ignore_index=True)

    # --- Cluster bootstrap for SEs ----------------------------------------
    rng = np.random.default_rng(random_state)
    all_units = df[unit].unique()
    boot_point = []
    boot_per_time: Dict[Any, List[float]] = {t: [] for t in time_vals}
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 20
    ):
        # the standard errors need at least 20 successful draws; a smaller
        # value used to run every draw and then fail with "5/5 succeeded"
        raise MethodIncompatibility(
            f"sp.bcf_longitudinal: n_bootstrap={n_bootstrap!r}; the standard "
            "errors need at least 20 bootstrap draws.",
            recovery_hint="Pass n_bootstrap=20 or more (default 100).",
            diagnostics={"n_bootstrap": n_bootstrap},
        )
    for b in range(n_bootstrap):
        draw = rng.choice(all_units, size=len(all_units), replace=True)
        boot_parts = []
        for i, u in enumerate(draw):
            sub = df.loc[df[unit] == u].copy()
            sub[unit] = f"{u}__b{i}"  # unique id to keep random-effect logic intact
            boot_parts.append(sub)
        boot_df = pd.concat(boot_parts, axis=0, ignore_index=True)
        try:
            tau_b, _, _ = _single_pass(boot_df, random_state + b + 1)
        except Exception:
            continue
        t_vals_b = []
        for t in time_vals:
            sb = boot_df.loc[boot_df[time] == t]
            if sb.empty or t not in tau_b:
                continue
            mean_t = float(tau_b[t].mean())
            if not np.isfinite(mean_t):
                continue
            boot_per_time[t].append(mean_t)
            t_vals_b.append(mean_t)
        if t_vals_b:
            boot_point.append(float(np.mean(t_vals_b)))

    if len(boot_point) < n_bootstrap:
        from ..core._fallback import warn_fallback

        warn_fallback(
            f"{n_bootstrap - len(boot_point)} of {n_bootstrap} "
            "bcf_longitudinal bootstrap draws",
            None,
            "the standard errors use the survivors only",
        )
    if len(boot_point) < max(20, n_bootstrap // 4):
        raise RuntimeError(
            f"Only {len(boot_point)}/{n_bootstrap} bootstrap draws succeeded. "
            "Check data balance and treatment overlap."
        )

    # Per-time SE/CI
    se_col, low_col, high_col = [], [], []
    for t in per_time_ate["time"]:
        draws = np.array(boot_per_time[t])
        if draws.size < 20:
            se_col.append(np.nan)
            low_col.append(np.nan)
            high_col.append(np.nan)
            continue
        se_col.append(float(draws.std(ddof=1)))
        low_col.append(float(np.quantile(draws, alpha / 2)))
        high_col.append(float(np.quantile(draws, 1 - alpha / 2)))
    per_time_ate["se"] = se_col
    per_time_ate["ci_low"] = low_col
    per_time_ate["ci_high"] = high_col

    # Centre the point estimate on the bootstrap mean so the headline
    # number and the reported CI are on the same scale.  Using
    # per_time_ate["ate_point"].mean() for the point and boot_point
    # quantiles for the CI creates a subtle mismatch when bootstrap
    # resamples have different time-period composition.
    boot_mean = float(np.mean(boot_point)) if len(boot_point) else np.nan
    se = float(np.std(boot_point, ddof=1)) if len(boot_point) >= 2 else np.nan
    ci = (
        float(np.quantile(boot_point, alpha / 2)),
        float(np.quantile(boot_point, 1 - alpha / 2)),
    )
    # Use the bootstrap mean as the headline average (not the
    # per-time-point mean) so that average_ate and average_ci are
    # centred on the same sampling distribution.
    headline_avg = (
        boot_mean
        if np.isfinite(boot_mean)
        else float(np.nanmean(per_time_ate["ate_point"]))
    )

    return BCFLongResult(
        per_time_ate=per_time_ate,
        average_ate=headline_avg,
        average_se=se,
        average_ci=ci,
        individual_cate=individual_cate,
        model_info={
            "n_time_points": len(time_vals),
            "n_units": int(df[unit].nunique()),
            "n_obs": int(len(df)),
            "n_trees_mu": n_trees_mu,
            "n_trees_tau": n_trees_tau,
            "n_bootstrap_effective": len(boot_point),
            "reference": (
                "Prevot, Häring, Nichols, Holmes & Ganjgahi " "(arXiv:2508.08418, 2025)"
            ),
        },
        alpha=float(alpha),
    )
