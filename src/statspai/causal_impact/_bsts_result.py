"""``CausalResult`` of ``sp.causal_impact(method="bsts")``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

import numpy as np
import pandas as pd

from ..core.results import CausalResult
from . import _bsts

if TYPE_CHECKING:  # pragma: no cover
    from .impact import CausalImpactEstimator

METHOD_LABEL = "Causal Impact (Bayesian structural time series, as R CausalImpact)"


def fit_bsts(est: "CausalImpactEstimator") -> CausalResult:
    """Run the chain on the estimator's data and assemble the result."""
    Y = est.Y
    fit = _bsts.fit(
        Y,
        est.X,
        est.n_pre,
        est.alpha,
        est.niter,
        est.burnin,
        est.prior_level_sd,
        est.seed,
        est.n_seasons,
        est.season_duration,
    )
    summary: pd.DataFrame = fit["summary"]
    avg = summary.loc["Average"]
    post = est.post_mask
    point = fit["point_pred"]
    effect = Y - point
    burn = fit["burnin"]
    names = ["(Intercept)"] + list(est.covariates) if est.covariates else []

    detail = pd.DataFrame(
        {
            "time": est.times,
            "actual": Y,
            "predicted": point,
            "predicted_lower": fit["pred_lower"],
            "predicted_upper": fit["pred_upper"],
            "predicted_se": fit["pred_sd"],
            "effect": effect,
            "effect_se": fit["pred_sd"],
            "effect_lower": Y - fit["pred_upper"],
            "effect_upper": Y - fit["pred_lower"],
            "cum_effect": np.where(post, fit["cum_effect"], np.nan),
            "cum_effect_lower": np.where(post, fit["cum_effect_lower"], np.nan),
            "cum_effect_upper": np.where(post, fit["cum_effect_upper"], np.nan),
            "post_intervention": post,
        }
    )

    if fit["season"] is not None:
        detail.insert(6, "season", fit["season"])

    beta = fit["beta"][burn:]
    coef = pd.DataFrame(
        {
            "inclusion_prob": (beta != 0).mean(axis=0),
            "mean": beta.mean(axis=0),
            "sd": beta.std(axis=0, ddof=1),
        },
        index=names,
    )
    rel = float(avg["RelEffect"])
    model_info: Dict[str, Any] = {
        "method": "bsts",
        "intervention_time": est.intervention_time,
        "n_pre": est.n_pre,
        "n_post": est.n_post,
        "summary": summary,
        "avg_effect": float(avg["AbsEffect"]),
        "total_effect": float(summary.loc["Cumulative", "AbsEffect"]),
        "se_avg": float(avg["AbsEffect.sd"]),
        "se_total": float(summary.loc["Cumulative", "AbsEffect.sd"]),
        "se_method": "posterior sd",
        "pvalue_method": "posterior tail-area probability (one-sided, CausalImpact)",
        "relative_effect": rel,
        "relative_effect_pct": rel * 100,
        "n_covariates": len(est.covariates),
        # standardised scale: bsts reports coefficients and sds as fitted
        "coefficients": coef,
        "sigma_obs": float(fit["sigma_obs"][burn:].mean()),
        "sigma_level": float(fit["sigma_level"][burn:].mean()),
        "niter": est.niter,
        "burnin": burn,
        "burnin_rule": "SuggestBurn(0.1)" if est.burnin is None else "fixed",
        "n_draws": fit["n_kept"],
        "prior_level_sd": est.prior_level_sd,
        "priors": fit["priors"],
        "standardisation": {
            "y": fit["y_scale"],
            "covariates": dict(zip(est.covariates, fit["x_scale"])),
        },
        "draws": {
            "sigma_obs": fit["sigma_obs"],
            "sigma_level": fit["sigma_level"],
            "beta": fit["beta"],
            "beta_names": names,
            "loglik": fit["loglik"],
        },
        "posterior_samples_post": fit["y_samples_post"],
        "seed": est.seed,
        "Y_pred": point,
        "Y_actual": Y,
        "times": est.times,
        "pre_mask": est.pre_mask,
        "post_mask": post,
        "cumulative_effect": fit["cum_effect"][post],
    }
    if fit["season"] is not None:
        model_info["n_seasons"] = est.n_seasons
        model_info["season_duration"] = est.season_duration
        model_info["sigma_season"] = float(fit["sigma_season"][burn:].mean())
        model_info["draws"]["sigma_season"] = fit["sigma_season"]
    return CausalResult(
        method=METHOD_LABEL,
        estimand="Average Causal Effect",
        estimate=float(avg["AbsEffect"]),
        se=float(avg["AbsEffect.sd"]),
        pvalue=float(avg["p"]),
        ci=(float(avg["AbsEffect.lower"]), float(avg["AbsEffect.upper"])),
        alpha=est.alpha,
        n_obs=len(Y),
        detail=detail,
        model_info=model_info,
        _citation_key="causal_impact",
    )
