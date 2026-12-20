"""Bias-corrected synthetic control for ``sp.synth(bias_correct=)``.

A synthetic control that does not reproduce the treated unit's predictors
``X1`` leaves a bias. [@abadie2021penalized] remove an estimate of it: with
``mu_t(x)`` the regression of the untreated outcome of period ``t`` on the
predictors over the donors,

``gap_bc_t = (Y_1t - mu_t(X1)) - sum_j w_j (Y_jt - mu_t(X_j))``.

The regression is linear in the outcomes, so every bias-corrected gap is a
fixed linear combination of the period's outcomes, ``gap_bc_t = a'Y_t``. The
module works with that vector ``a``: one entry per unit, 1 for the unit
treated (or pretend-treated), minus the corrected donor weights for the rest.
The effect of the real treated unit on a placebo's gap, which the confidence
interval needs, is then read off its entry.

Stata's ``allsynth`` (run as a black box) uses, for every placebo, the
regression fitted on the donors of the real treated unit. The placebo unit is
then inside the regression sample and the treated unit is not, so placebo
gaps are in-sample residuals and the treated gap is a prediction error.
``placebo_fit='refit'`` (the default) refits the regression on the units other
than the placebo, exactly as for the treated unit, so under no effect the
gaps are exchangeable; ``'donors'`` reproduces Stata. In simulations without
an effect (17 donors, 5 predictors, 1,500 samples) the spread of the placebo
effects was 1.02 times the true standard deviation of the estimate with the
refit and 0.86 times with Stata's version; the rank test on the ratio of
post- to pre-treatment errors had the right size with both.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["BIAS_METHODS", "PLACEBO_FITS", "bias_contrasts", "apply_bias_correction"]

BIAS_METHODS = ("ols", "ridge")
PLACEBO_FITS = ("refit", "donors")


def _scaled(X: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Predictors (units x K) centred and scaled by the fit sample, with a
    constant in front."""
    mean, sd = X[fit].mean(axis=0), X[fit].std(axis=0)
    keep = sd > 1e-12 * np.maximum(1.0, np.abs(mean))
    return np.column_stack([np.ones(len(X)), (X[:, keep] - mean[keep]) / sd[keep]])


def _contrast(
    X: np.ndarray, unit: int, weights: np.ndarray, fit: np.ndarray, penalty: float
) -> np.ndarray:
    """``a`` with ``gap_bc_t = a'Y_t``. ``weights`` has one entry per unit
    (zero for ``unit`` itself); ``fit`` indexes the regression sample."""
    base = -np.asarray(weights, dtype=float)
    base[unit] += 1.0
    Z = _scaled(X, fit)
    Zf = Z[fit]
    ridge = np.full(Z.shape[1], len(fit) * penalty)
    ridge[0] = 0.0
    gap_z = base @ Z
    base[fit] -= np.linalg.solve(Zf.T @ Zf + np.diag(ridge), gap_z) @ Zf.T
    return base


def _loo_penalty(X: np.ndarray, Y: np.ndarray) -> float:
    """Ridge penalty with the smallest leave-one-donor-out error, summed over
    the periods (one penalty for all periods)."""
    Z = _scaled(X, np.arange(len(X)))
    centred = Y - Y.mean(axis=0)
    best, choice = np.inf, 1.0
    for lam in np.logspace(-4, 4, 81):
        ridge = np.full(Z.shape[1], len(Z) * lam)
        ridge[0] = 0.0
        H = Z @ np.linalg.solve(Z.T @ Z + np.diag(ridge), Z.T)
        h = np.diag(H)
        if (h > 1.0 - 1e-8).any():
            continue
        loss = float((((centred - H @ centred) / (1.0 - h)[:, None]) ** 2).sum())
        if loss < best:
            best, choice = loss, float(lam)
    return choice


def _check_rank(X: np.ndarray, fit: np.ndarray, method: str) -> None:
    Z = _scaled(X, fit)
    if len(fit) <= Z.shape[1] or np.linalg.matrix_rank(Z[fit], tol=1e-8) < Z.shape[1]:
        raise DataInsufficient(
            f"synth(bias_correct={method!r}): the regression of the outcome on "
            f"{Z.shape[1] - 1} predictors has only {len(fit)} donors, or the "
            "predictors are collinear over them.",
            recovery_hint="Pass bias_correct='ridge', or use fewer predictors "
            "(covariates= / special_predictors=).",
            diagnostics={"n_donors": int(len(fit)), "n_predictors": Z.shape[1] - 1},
        )


def bias_contrasts(
    X: np.ndarray,
    Y: np.ndarray,
    weights: np.ndarray,
    placebo_weights: Optional[np.ndarray],
    method: str,
    penalty: Optional[float],
    placebo_fit: str,
) -> Dict[str, Any]:
    """Contrast vectors of the treated unit (row 0) and of the placebos.

    ``X`` is units x predictors and ``Y`` units x periods, the treated unit
    first. ``placebo_weights`` has one row per placebo, the same columns, and
    NaN in the placebo's own place.
    """
    n = len(X)
    donors = np.arange(1, n)
    lam = 0.0
    if method == "ridge":
        lam = _loo_penalty(X[1:], Y[1:]) if penalty is None else float(penalty)

    if method != "ridge":
        _check_rank(X, donors, method)
    w0 = np.concatenate([[0.0], np.asarray(weights, dtype=float)])
    rows = [_contrast(X, 0, w0, donors, lam)]
    if placebo_weights is not None:
        for row in np.asarray(placebo_weights, dtype=float):
            unit = int(np.flatnonzero(np.isnan(row))[0])
            w = np.nan_to_num(row)
            fit = donors
            if placebo_fit == "refit":
                fit = np.delete(np.arange(n), unit)
            rows.append(_contrast(X, unit, w, fit, lam))
    return {"contrasts": np.array(rows), "penalty": lam if method == "ridge" else None}


def validate_options(method: Any, penalty: Any, placebo_fit: Any) -> None:
    """Refuse unknown values of the three options."""
    if method not in BIAS_METHODS:
        raise MethodIncompatibility(
            f"synth: bias_correct must be one of {BIAS_METHODS}; got {method!r}.",
            recovery_hint="Use 'ols', or 'ridge' with many predictors.",
        )
    if placebo_fit not in PLACEBO_FITS:
        raise MethodIncompatibility(
            f"synth: bias_placebo must be one of {PLACEBO_FITS}; got "
            f"{placebo_fit!r}."
        )
    if penalty is not None:
        if method != "ridge":
            raise MethodIncompatibility(
                "synth: bias_penalty applies to bias_correct='ridge' only."
            )
        if not np.isfinite(penalty) or penalty <= 0:
            raise MethodIncompatibility("synth: bias_penalty must be positive.")


def apply_bias_correction(
    result: Any,
    scm: Any,
    method: str,
    penalty: Optional[float],
    placebo_fit: str,
) -> None:
    """Replace the estimate, gaps, placebo distribution, p-value and interval
    of a fitted classic synthetic control by their bias-corrected versions;
    the uncorrected ones go to ``model_info['uncorrected']``."""
    from scipy import stats

    from ._core import (
        perfect_fit_floor,
        placebo_inversion_ci,
        placebo_rank_pvalue,
        report_rmspe,
    )

    info = result.model_info
    units = [scm.treated_unit] + list(scm.donor_units)
    weights = (
        info["weights"].set_index("unit")["weight"].reindex(units[1:]).fillna(0.0)
    ).to_numpy()
    X = np.column_stack([scm.X_treated, scm.X_donors]).T
    Y = np.column_stack([scm.Y_treated, scm.Y_donors]).T
    placebo_w = info.get("placebo_weights")
    out = bias_contrasts(
        X,
        Y,
        weights,
        None if placebo_w is None else placebo_w.to_numpy(),
        method,
        penalty,
        placebo_fit,
    )
    A = out["contrasts"]
    gaps = (A @ Y).T  # periods x (1 + placebos)
    pre, post = scm.pre_mask, scm.post_mask
    gap = gaps[:, 0]
    att = float(gap[post].mean())
    pre_mspe = float((gap[pre] ** 2).mean())
    fit_floor = perfect_fit_floor(Y[:, pre])

    info["uncorrected"] = {
        "estimate": result.estimate,
        "se": result.se,
        "pvalue": result.pvalue,
        "ci": result.ci,
        "gap_table": info["gap_table"],
        "pre_treatment_rmse": info["pre_treatment_rmse"],
    }
    table = info["gap_table"].copy()
    table["gap_uncorrected"] = table["gap"]
    table["gap"] = gap
    table["synthetic"] = scm.Y_treated - gap
    table["bias"] = table["gap_uncorrected"] - gap
    info["gap_table"] = table
    info["Y_synth"] = scm.Y_treated - gap
    info["pre_treatment_mspe"] = report_rmspe(pre_mspe, fit_floor, root=False)
    info["pre_treatment_rmse"] = report_rmspe(pre_mspe, fit_floor, root=True)
    info["bias_correct"] = method
    info["bias_penalty"] = out["penalty"]
    info["bias_placebo"] = placebo_fit if placebo_w is not None else None
    info["bias_corrected_weights"] = pd.Series(-A[0, 1:], index=units[1:])

    result.estimate = att
    z = float(stats.norm.ppf(1 - result.alpha / 2))
    if placebo_w is None:
        result.se = float(np.std(gap[post]) / max(np.sqrt(post.sum()), 1))
        result.ci = (att - z * result.se, att + z * result.se)
        return
    placebo = gaps[:, 1:]
    pre_j = (placebo[pre] ** 2).mean(axis=0)
    post_j = (placebo[post] ** 2).mean(axis=0)
    ratios = np.sqrt(post_j / np.where(pre_j > fit_floor, pre_j, np.inf))
    ratio = (
        float(np.sqrt((gap[post] ** 2).mean() / pre_mspe))
        if pre_mspe > fit_floor
        else np.inf
    )
    result.pvalue = placebo_rank_pvalue(ratio, ratios.tolist())
    result.se = float(np.std(placebo[post].mean(axis=0)))
    normal = (att - z * result.se, att + z * result.se)
    exact = placebo_inversion_ci(
        gap, placebo, -A[1:, 0], pre, post, alpha=result.alpha, floor=fit_floor
    )
    usable = not np.isnan(exact).any()
    result.ci = (float(exact[0]), float(exact[1])) if usable else normal
    info.update(
        {
            "placebo_atts": placebo[post].mean(axis=0).tolist(),
            "placebo_pre_mspes": pre_j.tolist(),
            "placebo_ratios": ratios.tolist(),
            "placebo_gaps": placebo,
            "treated_ratio": ratio,
            "ci_normal": normal,
            "ci_permutation": exact,
            "ci_permutation_lower": exact[0],
            "ci_permutation_upper": exact[1],
            "ci_method": "placebo_inversion" if usable else "placebo_sd",
        }
    )
