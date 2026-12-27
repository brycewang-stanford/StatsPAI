"""Bayesian fuzzy regression discontinuity via PyMC.

Models the intent-to-treat effect on Y and the first-stage effect on
D at the cutoff jointly, then forms the LATE as the ratio
``itt_Y / itt_D`` (Wald estimator). Using a deterministic ratio at
the posterior level means the resulting posterior on ``late``
automatically inherits both noise channels and becomes heavy-tailed
under weak compliance (``itt_D ≈ 0``).

The errors of the two equations are modelled as jointly normal. They are
correlated by construction: the outcome's reduced-form error contains
``LATE * eps_D``, plus whatever makes take-up endogenous. Before 1.39 they
were treated as independent, which left the posterior mean of the ratio
unchanged but misstated its spread (too wide by 10 to 25 percent in typical
designs, too narrow when the effect and the selection have opposite
signs).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..exceptions import MethodIncompatibility
from ._base import (
    BayesianCausalResult,
    _require_pymc,
    _sample_model,
    _summarise_posterior,
)

#: The default of ``prior_late``; anything else is a prior the caller asked for.
_DEFAULT_PRIOR_LATE = (0.0, 10.0)


def _local_poly_design(
    x: np.ndarray,
    cutoff: float,
    treated: np.ndarray,
    poly: int,
) -> np.ndarray:
    """Design matrix for one-side-dependent polynomial in (x - cutoff)."""
    x_c = x - cutoff
    cols = []
    for k in range(1, poly + 1):
        cols.append(x_c**k)
    for k in range(1, poly + 1):
        cols.append(treated * (x_c**k))
    if not cols:
        return np.zeros((len(x), 0))
    return np.column_stack(cols)


@accepts_aliases(seed="random_state")
def bayes_fuzzy_rd(
    data: pd.DataFrame,
    y: str,
    treat: str,
    running: str,
    cutoff: float = 0.0,
    bandwidth: Optional[float] = None,
    poly: int = 1,
    *,
    prior_late: Tuple[float, float] = (0.0, 10.0),
    regularize_late: bool = False,
    prior_slope_sigma: float = 10.0,
    prior_noise: float = 5.0,
    rope: Optional[Tuple[float, float]] = None,
    hdi_prob: float = 0.95,
    inference: str = "nuts",
    advi_iterations: int = 20000,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    random_state: int = 42,
    progressbar: bool = False,
) -> BayesianCausalResult:
    """Bayesian fuzzy RD — LATE at the cutoff via joint ITT-Y / ITT-D posterior.

    Models within-bandwidth observations:

    .. code-block:: text

        Y_i = a_Y + itt_Y * I(x_i >= c) + poly_Y(x_i - c) + eps_Y
        D_i = a_D + itt_D * I(x_i >= c) + poly_D(x_i - c) + eps_D
        (eps_Y, eps_D) jointly normal: eps_Y = lambda * eps_D + e
        LATE := itt_Y / itt_D   (deterministic posterior)

    Each polynomial gets independent slopes on each side (standard
    local-linear RD practice). The intercepts, the two ITT jumps, the
    polynomial coefficients and ``lambda`` have Normal(0,
    ``prior_slope_sigma``) priors, the standard deviations of ``eps_D``
    and ``e`` HalfNormal(``prior_noise``) priors. The LATE has no prior
    of its own unless ``regularize_late=True``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome column.
    treat : str
        Realised treatment uptake (0/1). May disagree with
        ``running >= cutoff`` when compliance is partial.
    running : str
        Running variable.
    cutoff : float, default 0.0
    bandwidth : float, optional
        Default: ``0.5 * std(running)``.
    poly : int, default 1
    prior_late : (float, float)
        Mean / SD of a *regularising* Normal prior on the LATE. It
        enters the model with ``regularize_late=True`` only; a value
        other than the default is refused without it.
    regularize_late : bool, default ``False``
        If ``True``, add an explicit Normal(``mu_late``, ``sigma_late``)
        soft-prior on the deterministic ratio ``itt_Y / itt_D``. OFF
        by default — the default posterior is driven purely by the
        data and the priors on ``itt_Y`` / ``itt_D``. Turn on if you
        observe ratio explosions under weak compliance; note that the
        resulting posterior will be biased toward ``mu_late`` when
        the data is only weakly informative (stacks on top of the
        implicit prior through the constituents).

        .. versionchanged:: 1.61.0
            Same posterior, sampled in the coordinates (LATE, first
            stage). With a narrow ``prior_late`` a chain could stay at a
            first stage of the wrong sign for the whole run.
    prior_slope_sigma, prior_noise : float
    rope, hdi_prob, draws, tune, chains, target_accept, random_state,
    progressbar : see :func:`bayes_did`.

    Returns
    -------
    BayesianCausalResult
        Posterior over the LATE.

    Examples
    --------
    >>> import statspai as sp
    >>> import pandas as pd
    >>> # Fuzzy RD LATE = ITT_Y / ITT_D at the cutoff via NUTS
    >>> # (requires the `bayes` extra: pip install 'statspai[bayes]').
    >>> res = sp.bayes_fuzzy_rd(df, y='y', treat='d', running='x',
    ...                         cutoff=0.0, poly=1, draws=500,
    ...                         tune=500, chains=2)  # doctest: +SKIP
    >>> print(res.summary())  # doctest: +SKIP
    >>> # First-stage strength diagnostics live in model_info:
    >>> res.model_info['first_stage_mean']  # doctest: +SKIP
    """
    check_columns(
        data,
        {"y": y, "treat": treat, "running": running},
        function="sp.bayes_fuzzy_rd",
    )
    if not regularize_late and tuple(prior_late) != _DEFAULT_PRIOR_LATE:
        raise MethodIncompatibility(
            f"prior_late={prior_late!r} would not enter the model: the LATE is "
            "the ratio of two jumps and has no prior of its own unless "
            "regularize_late=True.",
            recovery_hint=(
                "Pass regularize_late=True to put this prior on the LATE, or "
                "leave prior_late at its default."
            ),
            diagnostics={"prior_late": tuple(prior_late), "regularize_late": False},
        )
    pm, _ = _require_pymc()

    if poly < 1:
        raise ValueError(f"poly must be >= 1, got {poly}")

    clean = data[[y, treat, running]].dropna().reset_index(drop=True)
    if len(clean) < 20:
        raise ValueError(
            f"Need at least 20 observations after dropping NA, " f"got {len(clean)}."
        )

    x_full = clean[running].to_numpy(dtype=float)
    bw = float(bandwidth) if bandwidth is not None else 0.5 * float(x_full.std())
    if not np.isfinite(bw) or bw <= 0:
        raise ValueError(f"Invalid bandwidth {bw}")

    mask = (x_full >= cutoff - bw) & (x_full <= cutoff + bw)
    if mask.sum() < 20:
        raise ValueError(
            f"Only {int(mask.sum())} observations inside "
            f"[{cutoff - bw}, {cutoff + bw}]; widen the bandwidth."
        )

    sub = clean.loc[mask].reset_index(drop=True)
    Y = sub[y].to_numpy(dtype=float)
    D = sub[treat].to_numpy(dtype=float)
    uniq_D = np.unique(D)
    if not set(uniq_D).issubset({0.0, 1.0}):
        raise ValueError(
            f"Treatment uptake '{treat}' must be binary 0/1; "
            f"got unique values {uniq_D}."
        )
    x = sub[running].to_numpy(dtype=float)
    treated_side = (x >= cutoff).astype(float)

    poly_design = _local_poly_design(x, cutoff, treated_side, poly)

    mu_late, sigma_late = prior_late

    with pm.Model() as model:
        # Outcome equation
        a_Y = pm.Normal("a_Y", mu=0.0, sigma=prior_slope_sigma)
        if not regularize_late:
            itt_Y = pm.Normal("itt_Y", mu=0.0, sigma=prior_slope_sigma)
        # First-stage equation
        a_D = pm.Normal("a_D", mu=0.0, sigma=prior_slope_sigma)
        itt_D = pm.Normal("itt_D", mu=0.0, sigma=prior_slope_sigma)
        if regularize_late:
            # The density N(itt_Y; 0, s) N(itt_D; 0, s) N(itt_Y / itt_D;
            # prior_late) in the coordinates (late, itt_D), Jacobian
            # |itt_D|. In the coordinates (itt_Y, itt_D) the prior on the
            # ratio is a wall at itt_D = 0: a chain that starts on the
            # wrong side of it stays there.
            late = pm.Normal("late", mu=mu_late, sigma=sigma_late)
            itt_Y = pm.Deterministic("itt_Y", late * itt_D)
            pm.Potential(
                "itt_Y_prior",
                pm.logp(pm.Normal.dist(mu=0.0, sigma=prior_slope_sigma), itt_Y)
                + pm.math.log(pm.math.abs(itt_D)),
            )

        if poly_design.shape[1] > 0:
            beta_poly_Y = pm.Normal(
                "beta_poly_Y",
                mu=0.0,
                sigma=prior_slope_sigma,
                shape=poly_design.shape[1],
            )
            beta_poly_D = pm.Normal(
                "beta_poly_D",
                mu=0.0,
                sigma=prior_slope_sigma,
                shape=poly_design.shape[1],
            )
            poly_Y = pm.math.dot(poly_design, beta_poly_Y)
            poly_D = pm.math.dot(poly_design, beta_poly_D)
        else:
            poly_Y = 0.0
            poly_D = 0.0

        mu_Y = a_Y + itt_Y * treated_side + poly_Y
        mu_D = a_D + itt_D * treated_side + poly_D

        # Joint normal errors, factorised as eps_D and eps_Y | eps_D:
        # eps_Y = lambda_YD * eps_D + e, with sigma_Y the sd of e. The
        # two reduced-form errors are correlated whenever the effect is
        # not zero (eps_Y contains LATE * eps_D), and that correlation
        # enters the variance of the ratio itt_Y / itt_D.
        lambda_YD = pm.Normal("lambda_YD", mu=0.0, sigma=prior_slope_sigma)
        sigma_Y = pm.HalfNormal("sigma_Y", sigma=prior_noise)
        sigma_D = pm.HalfNormal("sigma_D", sigma=prior_noise)

        pm.Normal("d_obs", mu=mu_D, sigma=sigma_D, observed=D)
        pm.Normal("y_obs", mu=mu_Y + lambda_YD * (D - mu_D), sigma=sigma_Y, observed=Y)

        if not regularize_late:
            # Deterministic LATE = itt_Y / itt_D, with the denominator held
            # away from zero by a tiny sign-preserving floor.
            eps_floor = 1e-6
            safe_denom = pm.math.where(
                pm.math.abs(itt_D) < eps_floor,
                pm.math.where(itt_D >= 0, eps_floor, -eps_floor),
                itt_D,
            )
            pm.Deterministic("late", itt_Y / safe_denom)

    trace = _sample_model(
        model,
        inference=inference,
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        random_state=random_state,
        progressbar=progressbar,
        advi_iterations=advi_iterations,
    )

    summary = _summarise_posterior(
        trace,
        "late",
        hdi_prob=hdi_prob,
        rope=rope,
    )

    # Also summarise the first-stage strength for diagnostics
    itt_D_post = trace.posterior["itt_D"].values.ravel()
    first_stage_mean = float(np.mean(itt_D_post))
    first_stage_sd = float(np.std(itt_D_post, ddof=1))
    first_stage_prob_nonzero = float(
        np.mean(np.abs(itt_D_post) > 0.05)  # heuristic threshold
    )

    model_info = {
        "inference": inference,
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "target_accept": target_accept,
        "cutoff": cutoff,
        "bandwidth": bw,
        "poly": poly,
        "n_inside": int(mask.sum()),
        "n_treated_local": int(D.sum()),
        "first_stage_mean": first_stage_mean,
        "first_stage_sd": first_stage_sd,
        "first_stage_prob_nonzero": first_stage_prob_nonzero,
        "prior_late": prior_late,
        "regularize_late": regularize_late,
        "prior_slope_sigma": prior_slope_sigma,
        "prior_noise": prior_noise,
    }

    return BayesianCausalResult(
        method=f"Bayesian fuzzy RD (poly={poly})",
        estimand="LATE",
        posterior_mean=summary["posterior_mean"],
        posterior_median=summary["posterior_median"],
        posterior_sd=summary["posterior_sd"],
        hdi_lower=summary["hdi_lower"],
        hdi_upper=summary["hdi_upper"],
        prob_positive=summary["prob_positive"],
        prob_rope=summary.get("prob_rope"),
        rhat=summary["rhat"],
        ess=summary["ess"],
        n_obs=int(mask.sum()),
        hdi_prob=hdi_prob,
        trace=trace,
        model_info=model_info,
    )
