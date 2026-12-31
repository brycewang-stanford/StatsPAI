"""
Synthetic Difference-in-Differences (SDID).

Python implementation of synthetic DID / SC / DID interfaces inspired
by Arkhangelsky, Athey, Hirshberg, Imbens & Wager (2021). Exact R
``synthdid`` numbers are available through ``backend="synthdid"``; the
native implementation is validation-tiered separately.

Three estimators share one optimisation framework:

* **SDID** – unit weights *and* time weights
* **SC**  – unit weights only (classic synthetic control)
* **DID** – uniform unit weights, uniform time weights

All three support *placebo*, *bootstrap*, and *jackknife* standard errors
and return :class:`~statspai.core.results.CausalResult`.

References
----------
Arkhangelsky, D., Athey, S., Hirshberg, D.A., Imbens, G.W.
and Wager, S. (2021).
"Synthetic Difference-in-Differences."
*American Economic Review*, 111(12), 4088-4118. [@arkhangelsky2021synthetic]
"""

import json
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._default_change import external_stacklevel
from .._deferred import stats
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility

# ======================================================================
# Public API
# ======================================================================


@accepts_aliases(_strict=True, id="unit")
def sdid(
    data: pd.DataFrame,
    outcome: Optional[str] = None,
    unit: Optional[str] = None,
    time: Optional[str] = None,
    treated_unit: Any = None,
    treatment_time: Any = None,
    *,
    y: Optional[str] = None,
    treat_unit: Any = None,
    treat_time: Any = None,
    method: Literal["sdid", "sc", "did"] = "sdid",
    covariates: Optional[List[str]] = None,
    se_method: Literal["placebo", "bootstrap", "jackknife", "noinference"] = "placebo",
    n_reps: int = 200,
    seed: Optional[int] = None,
    alpha: float = 0.05,
    backend: Literal["native", "synthdid", "r"] = "native",
    treat: Optional[str] = None,
    covariate_method: Optional[str] = None,
    ci_method: Literal["normal", "placebo"] = "normal",
) -> CausalResult:
    """
    Synthetic Difference-in-Differences estimator (and SC / DID variants).

    Replicates the R ``synthdid`` package interface.

    Parameters
    ----------
    data : pd.DataFrame
        Balanced panel data in long format.
    outcome : str
        Outcome variable column. Alias ``y=`` accepted for R-style calls.
    unit : str
        Unit identifier column.
    time : str
        Time period column.
    treated_unit : scalar or list
        Treated unit(s). Alias ``treat_unit=`` accepted.
    treatment_time : scalar
        First treatment period (inclusive). Alias ``treat_time=`` accepted.
    method : {'sdid', 'sc', 'did'}, default 'sdid'
        * ``'sdid'`` — Synthetic DID (unit + time weights)
        * ``'sc'``   — Synthetic Control (unit weights only)
        * ``'did'``  — DID (uniform weights)
    covariates : list of str, optional
        Covariates; need ``covariate_method=``. With ``treated_unit=`` /
        ``treatment_time=`` the block design is run through the ``treat=``
        path (a 0/1 column switching on at ``treatment_time`` for the
        treated units), which agrees with it to machine precision without
        covariates. Through 1.28.0 the argument was accepted and ignored;
        until 1.39 it raised with ``treated_unit=``.
    se_method : {'placebo', 'bootstrap', 'jackknife', 'noinference'}, default 'placebo'
        Standard-error method (see Notes). ``'noinference'`` returns the
        point estimate with NaN SE, as Stata's ``vce(noinference)``.
    n_reps : int, default 200
        Replications for placebo / bootstrap SE.
    seed : int, optional
        Random seed for reproducibility.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    backend : {'native', 'synthdid', 'r'}, default 'native'
        ``'native'`` uses StatsPAI's Python implementation.
        ``'synthdid'``/``'r'`` delegates to the R ``synthdid`` package
        through ``Rscript`` and returns the reference package's point
        estimate and ``synthdid_se`` standard error. The R backend is
        mainly for exact cross-language parity claims; the dependency-
        light native implementation remains the default.
    treat : str, optional
        A 0/1 column that switches on when a unit is treated and stays on,
        as in Stata's ``sdid Y unit time W``; replaces ``treated_unit`` /
        ``treatment_time``. Units may adopt at different periods: each
        adoption cohort is fitted against the never-treated units and the
        cohort effects are averaged with weights proportional to treated
        units x post periods ([@clarke2024synthetic], eq. 7). This path follows
        Stata ``sdid`` 2.0.2, including its checks and inference rules;
        cohort detail is in ``model_info['tau_by_cohort']``.
    covariate_method : {'projected', 'optimized', 'optimized_standardized'}, optional
        With ``treat=`` and ``covariates=``: ``'projected'`` removes
        ``X beta``, ``beta`` from a unit and period fixed-effects regression
        on the never-treated units, before estimation (Stata's
        ``covariates(..., projected)``).
        ``'optimized'`` puts the covariates into the weight problem, as R
        ``synthdid_estimate(X=)`` does (single adoption date, point estimate
        only: pass ``se_method='noinference'``). It reproduces R to 1e-12.
        The iteration stops at its cap of 10,000 steps, not at an optimum,
        so the result depends on the scale of the covariates.
        ``'optimized_standardized'`` is the same iteration on z-scored
        covariates, which is Stata ``sdid``'s default (``'optimized'`` is
        its ``unstandardized`` option); ``covariate_beta`` is reported per
        unit of the original covariate. Required whenever covariates are
        given.

        .. versionchanged:: 1.62
           ``'optimized_standardized'`` added.
    ci_method : {'normal', 'placebo'}, default 'normal'
        How the p-value and the interval are formed. ``'normal'`` is the
        estimate plus or minus 1.96 standard errors, as in Arkhangelsky et
        al. (2021), R ``synthdid`` and Stata ``sdid``. ``'placebo'`` reads
        both off the placebo estimates themselves and needs
        ``se_method='placebo'``: see *Few controls and one treated unit*
        below. The estimate and the standard error do not depend on it.

        .. versionadded:: 1.68

    Returns
    -------
    CausalResult
        With ``model_info`` containing unit_weights, time_weights,
        Y_obs, Y_synth, control_units, pre_times, post_times, etc.

    Notes
    -----
    **SE methods** (matching R ``synthdid::vcov``):

    * *placebo* — ``n_reps`` random permutations of the controls, the last
      ``N1`` of which play the treated units (needs more controls than
      treated units; otherwise NaN with a warning -- synthdid stops).
    * *bootstrap* — ``n_reps`` resamples of all units with replacement
      (draws without a treated or without a control unit are redrawn).
    * *jackknife* — leave one unit out, treated or control, with the unit
      and time weights held fixed; undefined (NaN, with a warning) when
      there is a single treated unit, as in ``synthdid``. With
      ``method='sc'`` it is not a valid standard error: holding the
      synthetic-control weights fixed leaves out the noise of the weights,
      and without the intercept and time weights of SDID the leave-one-out
      estimates spread far more than the estimator does. In the
      2026-11-13 calibration screen it was 4.2 times the sampling standard
      deviation, and R ``synthdid`` gives the same number for the same
      data. The call still returns it, with an ``AssumptionWarning`` and an
      entry in ``model_info['diagnostics']['sc_jackknife_se']``; use
      ``se_method='placebo'`` or ``'bootstrap'`` for ``method='sc'``.

    Placebo and bootstrap replications re-solve the weights starting from
    the full-sample weights with the full-sample regularisation constants,
    exactly as ``synthdid::vcov`` does, and report the standard deviation of
    the replications with divisor ``n_reps``. They are Monte-Carlo draws
    from ``seed``; R's random stream cannot be reproduced, so the SE agrees
    with R's only within simulation error, while each replication agrees
    with R's replication for the same draw to machine precision.

    **Few controls and one treated unit.** With one treated unit there are
    only as many distinct placebo estimates as controls, so the placebo
    standard error is itself an estimate from ``N0`` numbers, taken with
    divisor ``N0``, and 1.96 of them is too few. In 10,000 simulated panels
    with 20 controls the default interval covered 0.922 at ``n_reps=100``
    and 0.926 in the limit; R ``synthdid`` gives the same intervals and
    covers as often. Raising ``n_reps`` does not help: it only redraws the
    same ``N0`` numbers. ``ci_method='placebo'`` covered 0.941 there, with
    intervals 10% longer; with 40 controls the two covered 0.949 and 0.936.
    With three treated units and 20 controls the option did not help (0.925
    either way): the placebo groups then overlap, and their spread is no
    better known (``tests/reliability/sdid_placebo_interval.py``).

    ``ci_method='placebo'`` uses the placebo estimates as the reference
    distribution, the approach of Conley and Taber
    [@conley2011inference] for few treated groups, which Arkhangelsky et
    al. (2021, Section 5) name as the source of their placebo variance.
    Imbens and Viviano (Appendix A) [@imbens2023identification] propose
    placebo inference for SDID with one treated unit in another design: a
    few controls are set aside as placebo units, and none of them is a donor
    for another. Here every control is a placebo once and the remaining
    controls are its donors, as in the placebo standard error, so their
    theorem does not cover this procedure. The p-value is
    ``(1 + #{|placebo| >= |estimate|}) / (n + 1)`` and the interval is the
    set of effects that test does not reject at ``alpha``: the estimate plus
    or minus the ``floor(alpha (n + 1))``-th largest ``|placebo|``. With one
    treated unit every control is used exactly once and nothing is random;
    with more, the ``n = n_reps`` random draws of the standard error are
    used. It needs at least ``1 / alpha - 1`` placebos (19 at 95%) for a
    bounded interval. Like the placebo standard error it assumes that the
    treated units are as noisy as the controls.

    Through 1.28.0 all three differed from ``synthdid``: the placebo SE
    re-estimated every control in turn from scratch (recomputing the noise
    level, one placebo unit regardless of ``N1``, ``ddof = 1``, ignoring
    ``n_reps`` and ``seed``); the bootstrap resampled controls only; the
    jackknife dropped controls only and re-estimated the weights.

    The SDID estimator is:

    .. math::
        \\hat{\\tau}_{sdid} = \\left(
            \\bar{Y}_{\\text{tr,post}}^{\\lambda}
          - \\hat{\\omega}' Y_{\\text{co,post}}^{\\lambda}
        \\right)
        - \\left(
            \\bar{Y}_{\\text{tr,pre}}^{\\lambda}
          - \\hat{\\omega}' Y_{\\text{co,pre}}^{\\lambda}
        \\right)

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.california_prop99()
    >>> result = sp.sdid(df, y='packspercapita', unit='state',
    ...                  time='year', treat_unit='California',
    ...                  treat_time=1989)
    >>> bool(result.estimate < 0)  # Prop. 99 reduced cigarette sales
    True
    >>> fig, ax = sp.synthdid_plot(result)  # synthdid-style trajectory plot
    >>> type(ax).__name__
    'Axes'

    Compare all three methods (``method='sc'`` and ``'did'``):

    >>> for m in ['sdid', 'sc', 'did']:  # doctest: +SKIP
    ...     r = sp.sdid(df, y='packspercapita', unit='state',  # doctest: +SKIP
    ...                 time='year', treat_unit='California',  # doctest: +SKIP
    ...                 treat_time=1989, method=m)  # doctest: +SKIP
    ...     print(f"{m:4s}: ATT = {r.estimate:.3f} (SE = {r.se:.3f})")  # doctest: +SKIP

    References
    ----------
    Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W. and Wager, S.
    (2021). Synthetic difference-in-differences. *American Economic Review*.
    [@arkhangelsky2021synthetic]; staggered adoption, covariates and the
    ``treat=`` interface: [@clarke2024synthetic]; the placebo distribution
    as reference: [@conley2011inference], [@imbens2023identification].
    """
    # --- Resolve canonical/legacy parameter names ---------------------
    if outcome is None:
        outcome = y
    if treated_unit is None:
        treated_unit = treat_unit
    if treatment_time is None:
        treatment_time = treat_time

    if outcome is None:
        raise TypeError("sdid: provide `outcome` (or legacy alias `y`)")
    if unit is None or time is None:
        raise TypeError("sdid: `unit` and `time` are required")
    _check_ci_method(ci_method, se_method, backend)
    sc_jackknife = method == "sc" and se_method == "jackknife"
    if treat is not None:
        if treated_unit is not None or treatment_time is not None:
            raise MethodIncompatibility(
                "sdid: pass either treat= (a 0/1 column) or "
                "treated_unit= with treatment_time=, not both.",
                recovery_hint="Drop treated_unit / treatment_time when using treat=.",
            )
        if backend.lower() != "native":
            raise MethodIncompatibility(
                "sdid: treat= runs the native estimator only.",
                recovery_hint="Use backend='native'.",
            )
        from ._sdid_staggered import sdid_from_treatment

        return _flag_sc_jackknife(
            sdid_from_treatment(
                data,
                y=outcome,
                unit=unit,
                time=time,
                treatment=treat,
                method=method,
                covariates=covariates,
                covariate_method=covariate_method,
                se_method=se_method,
                n_reps=n_reps,
                seed=seed,
                alpha=alpha,
                ci_method=ci_method,
            ),
            sc_jackknife,
        )
    if treated_unit is None:
        raise TypeError("sdid: provide `treated_unit` (or legacy alias `treat_unit`)")
    if treatment_time is None:
        raise TypeError("sdid: provide `treatment_time` (or legacy alias `treat_time`)")

    if covariates or covariate_method is not None or se_method == "noinference":
        # Covariates and vce(noinference) live on the treat= path. A block
        # design written as treated_unit= / treatment_time= is the same
        # design as a 0/1 column switching on at treatment_time for those
        # units, and the two interfaces agree to machine precision without
        # covariates, so build that column and hand over.
        if backend.lower() != "native":
            raise MethodIncompatibility(
                "sdid: covariates and se_method='noinference' run the native "
                "estimator only.",
                recovery_hint="Use backend='native'.",
            )
        return _flag_sc_jackknife(
            _sdid_block_via_treat(
                data,
                outcome=outcome,
                unit=unit,
                time=time,
                treated_unit=treated_unit,
                treatment_time=treatment_time,
                method=method,
                covariates=covariates,
                covariate_method=covariate_method,
                se_method=se_method,
                n_reps=n_reps,
                seed=seed,
                alpha=alpha,
                ci_method=ci_method,
            ),
            sc_jackknife,
        )

    # Internal variable names kept short for the math below.
    y = outcome
    treat_unit = treated_unit
    treat_time = treatment_time

    backend_norm = backend.lower().replace("-", "_")
    if backend_norm in ("synthdid", "r", "synthdid_r"):
        return _flag_sc_jackknife(
            _sdid_r_backend(
                data=data,
                outcome=y,
                unit=unit,
                time=time,
                treated_unit=treat_unit,
                treatment_time=treat_time,
                method=method,
                se_method=se_method,
                seed=seed,
                alpha=alpha,
            ),
            sc_jackknife,
        )
    if backend_norm != "native":
        raise ValueError("Unknown backend. Use 'native', 'synthdid', or 'r'.")

    rng = np.random.default_rng(seed)

    # --- Parse treated units ------------------------------------------
    if not isinstance(treat_unit, (list, tuple, np.ndarray)):
        treat_unit = [treat_unit]

    # --- Panel completeness: inf, or a missing outcome cell for any unit,
    # used to give a NaN estimate with no warning (synthdid needs a
    # balanced panel and refuses NA) ------------------------------------
    from ._panel_checks import outcome_panel_gaps, refuse_donor_gaps

    refuse_donor_gaps(
        outcome_panel_gaps(
            data,
            outcome=y,
            unit=unit,
            time=time,
            treated_units=treat_unit,
            function="sp.sdid",
        ),
        function="sp.sdid",
    )

    # --- Build panel matrix -------------------------------------------
    panel = data.pivot_table(
        index=unit,
        columns=time,
        values=y,
        aggfunc="first",
    )
    all_times = sorted(panel.columns.tolist())
    treated_mask = panel.index.isin(treat_unit)
    control_mask = ~treated_mask

    pre_times = [t for t in all_times if t < treat_time]
    post_times = [t for t in all_times if t >= treat_time]

    if len(pre_times) < 2:
        raise DataInsufficient("Need at least 2 pre-treatment periods.")
    if len(post_times) < 1:
        raise DataInsufficient("Need at least 1 post-treatment period.")

    n_tr = int(treated_mask.sum())
    n_co = int(control_mask.sum())
    T_pre = len(pre_times)
    T_post = len(post_times)

    Y_co_pre = panel.loc[control_mask, pre_times].values  # (N_co, T_pre)
    Y_co_post = panel.loc[control_mask, post_times].values  # (N_co, T_post)
    Y_tr_pre = panel.loc[treated_mask, pre_times].values  # (N_tr, T_pre)
    Y_tr_post = panel.loc[treated_mask, post_times].values  # (N_tr, T_post)

    # --- Solve weights ------------------------------------------------
    omega, lam = _compute_weights(
        Y_co_pre,
        Y_co_post,
        Y_tr_pre,
        method,
        n_co,
        T_pre,
        n_tr=n_tr,
    )

    # --- Point estimate -----------------------------------------------
    tau = _estimate_tau(
        Y_co_pre,
        Y_co_post,
        Y_tr_pre,
        Y_tr_post,
        omega,
        lam,
    )

    # --- Standard errors ----------------------------------------------
    # synthdid::vcov.synthdid_estimate semantics: every replication re-solves
    # the weights from the ORIGINAL fit's weights (renormalised to the
    # resampled controls) with the ORIGINAL regularisation constants, and the
    # jackknife holds the weights fixed. See _synthdid_se.
    Y_full = np.vstack(
        [
            np.hstack([Y_co_pre, Y_co_post]),
            np.hstack([Y_tr_pre, Y_tr_post]),
        ]
    )
    fit_opts = _synthdid_opts(Y_full, n_co, T_pre, method)
    se, tau_reps = _synthdid_se(
        Y_full,
        n_co,
        T_pre,
        omega,
        lam,
        fit_opts,
        se_method=se_method,
        n_reps=n_reps,
        rng=rng,
    )
    if not np.isfinite(se):
        warnings.warn(
            f"sdid: the {se_method} standard error is undefined for this design "
            "(synthdid returns NA or stops): the placebo SE needs more "
            "controls than treated units, the bootstrap and the jackknife "
            "more than one treated unit, and the jackknife more than one "
            "control with non-zero weight. SE, p-value and CI are NaN.",
            UserWarning,
            stacklevel=2,
        )

    z_crit = stats.norm.ppf(1 - alpha / 2)
    if np.isfinite(se) and se > 0:
        pvalue = float(2 * stats.norm.sf(abs(tau / se)))
        ci = (tau - z_crit * se, tau + z_crit * se)
    else:
        pvalue = float("nan")
        ci = (float("nan"), float("nan"))

    placebo_info = None
    if ci_method == "placebo" and np.isfinite(se):
        if n_tr == 1:
            # The random draws above repeat the same n_co refits; take each
            # control exactly once.
            order = np.arange(n_co)
            tau_reps = np.array(
                [
                    _synthdid_placebo_theta(
                        Y_full,
                        n_co,
                        T_pre,
                        omega,
                        lam,
                        fit_opts,
                        np.append(np.delete(order, k), k),
                    )
                    for k in order
                ]
            )
        placebo_info, pvalue, ci = _placebo_inference(
            tau,
            tau_reps,
            alpha,
            panel.index[control_mask].tolist() if n_tr == 1 else None,
        )

    # --- Build synthetic trajectory for plotting ----------------------
    control_names = panel.index[control_mask].tolist()
    treated_names = panel.index[treated_mask].tolist()

    # Observed treated trajectory (average over treated units)
    Y_tr_all = panel.loc[treated_mask, all_times].values.mean(axis=0)  # (T,)
    # Synthetic trajectory
    Y_synth_pre = omega @ Y_co_pre  # (T_pre,)
    Y_synth_post = omega @ Y_co_post  # (T_post,)
    # Adjust intercept for SDID / DID
    if method in ("sdid", "did"):
        intercept = float(Y_tr_pre.mean(axis=0) @ lam) - float(omega @ (Y_co_pre @ lam))
        Y_synth_pre = Y_synth_pre + intercept
        Y_synth_post = Y_synth_post + intercept
    Y_synth_all = np.concatenate([Y_synth_pre, Y_synth_post])

    # Weight tables
    weight_df = (
        pd.DataFrame(
            {
                "unit": control_names,
                "weight": omega,
            }
        )
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )

    time_weight_series = pd.Series(lam, index=pre_times, name="time_weight")

    method_labels = {
        "sdid": "Synthetic Difference-in-Differences",
        "sc": "Synthetic Control",
        "did": "Difference-in-Differences",
    }

    model_info = {
        "estimator": method,
        "estimator_label": method_labels[method],
        "backend": "native",
        "validation_tier": "T2_native_reference_parity",
        "reference_backend": "synthdid",
        "validation_note": (
            "StatsPAI native SDID mirrors synthdid's no-covariate "
            "collapsed-form Frank-Wolfe weight solver and zeta scaling. "
            "The Prop. 99 Track A row is native Python reference parity; "
            "backend='synthdid' remains available for users who want to "
            "delegate directly to the R package."
        ),
        "n_treated": n_tr,
        "n_control": n_co,
        "T_pre": T_pre,
        "T_post": T_post,
        "treat_time": treat_time,
        "treated_units": treated_names,
        "control_units": control_names,
        "unit_weights": weight_df,
        "time_weights": time_weight_series,
        "se_method": se_method,
        "n_reps": n_reps if se_method in ("placebo", "bootstrap") else None,
        "Y_obs": pd.Series(Y_tr_all, index=all_times, name="treated"),
        "Y_synth": pd.Series(Y_synth_all, index=all_times, name="synthetic"),
        "pre_times": pre_times,
        "post_times": post_times,
        "all_times": all_times,
    }
    # The evidence sp.audit asks a synthetic-control fit for, under the
    # names it reads. Both restate what is computed above: the pre-period
    # gap between the two stored paths, and the resampling that produced
    # the standard error. The gap is taken after the intercept shift, so
    # it measures how well the pre-period *path* is tracked; it is not the
    # level fit that ``pre_treatment_rmse`` reports for the other
    # synthetic-control estimators (SDID reports none, and the comparison
    # table of sp.synth_compare keeps that cell empty).
    pre_gap = Y_tr_all[:T_pre] - Y_synth_pre
    pre_rmse = float(np.sqrt(np.mean(pre_gap**2)))
    pre_sd = float(np.std(Y_tr_all[:T_pre], ddof=1))
    model_info["pre_treatment_rmse_adjusted"] = pre_rmse
    if pre_sd > 0:
        model_info["pretreatment_rmse_ratio"] = pre_rmse / pre_sd
    if np.isfinite(se) and se > 0:
        key = "placebo_inference" if se_method == "placebo" else "resampling_inference"
        model_info[key] = {
            "se_method": se_method,
            "n_reps": model_info["n_reps"],
            "se": float(se),
        }
    if placebo_info is not None:
        model_info.update(placebo_info)

    return _flag_sc_jackknife(
        CausalResult(
            method=f"{method_labels[method]} (Arkhangelsky et al. 2021)",
            estimand="ATT",
            estimate=float(tau),
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=alpha,
            n_obs=len(data),
            model_info=model_info,
            _citation_key="sdid",
        ),
        sc_jackknife,
    )


def _check_ci_method(ci_method: str, se_method: str, backend: str) -> None:
    """Refuse ``ci_method='placebo'`` where there is no placebo distribution."""
    if ci_method not in ("normal", "placebo"):
        raise MethodIncompatibility(
            f"sdid: ci_method must be 'normal' or 'placebo', got {ci_method!r}.",
            recovery_hint="Use ci_method='normal' (the default) or 'placebo'.",
            diagnostics={"ci_method": ci_method},
        )
    if ci_method == "normal":
        return
    if se_method != "placebo":
        raise MethodIncompatibility(
            "sdid: ci_method='placebo' reads the interval off the placebo "
            f"estimates and needs se_method='placebo'; got {se_method!r}.",
            recovery_hint="Pass se_method='placebo', or ci_method='normal'.",
            diagnostics={"ci_method": ci_method, "se_method": se_method},
        )
    if backend.lower() != "native":
        raise MethodIncompatibility(
            "sdid: ci_method='placebo' runs the native estimator only; R "
            "synthdid returns the standard error, not the placebo estimates.",
            recovery_hint="Use backend='native', which reproduces synthdid.",
            diagnostics={"ci_method": ci_method, "backend": backend},
        )


def _placebo_inference(
    estimate: float, draws: np.ndarray, alpha: float, units: Optional[list]
) -> Tuple[dict, float, Tuple[float, float]]:
    """``ci_method='placebo'``: ``model_info`` entries, p-value and interval.

    ``placebo_distribution`` is the vector of placebo estimates, the shape
    the other synthetic-control results use and ``sp.synthplot`` reads.
    ``units`` names the control behind each placebo when each control was
    used once (one treated unit); ``None`` means random draws.
    """
    from ..core._placebo_inversion import invert_placebo_test

    out = invert_placebo_test(estimate, draws, alpha, tie_tol=1e-12)
    pvalue, ci = out.pop("pvalue"), out.pop("ci")
    if not np.isfinite(out["half_width"]):
        warnings.warn(
            f"sdid(ci_method='placebo'): {out['n_draws']} placebo estimates "
            f"cannot support a {100 * (1 - alpha):g}% interval (the smallest "
            f"attainable p-value is 1/{out['n_draws'] + 1}); the interval is "
            "unbounded. Use a larger alpha or more control units.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
    out["each_control_once"] = units is not None
    out["bounded"] = bool(np.isfinite(out["half_width"]))
    info = {
        "ci_method": "placebo",
        "reference_distribution": f"placebo estimates (n = {out['n_draws']})",
        "placebo_distribution": pd.Series(
            np.asarray(draws, dtype=float), index=units, name="placebo_estimate"
        ),
        "placebo_test": out,
    }
    return info, pvalue, ci


def _flag_sc_jackknife(result: CausalResult, flagged: bool) -> CausalResult:
    """Warn that the jackknife SE is not valid for the SC weights.

    ``sdid(method='sc', se_method='jackknife')`` returns what R
    ``synthdid`` returns: the leave-one-unit-out jackknife with the
    weights held fixed. Arkhangelsky et al. (2021) propose it for SDID;
    for the synthetic-control estimator it is far too large (4.2 times
    the sampling SD in the 2026-11-13 calibration screen, the same in R).
    The numbers are returned unchanged.
    """
    if not flagged:
        return result
    from ..exceptions import AssumptionWarning

    se = result.se
    detail = {
        "valid": False,
        "reason": (
            "fixed-weight jackknife is not a valid SE for method='sc'; "
            "about 4.2 times the sampling SD in simulation, as in R synthdid"
        ),
        "se": None if se is None or not np.isfinite(se) else float(se),
        "use_instead": ["placebo", "bootstrap"],
    }
    result.model_info.setdefault("diagnostics", {})["sc_jackknife_se"] = detail
    warnings.warn(
        AssumptionWarning(
            "sdid(method='sc', se_method='jackknife'): the jackknife "
            "standard error is not valid for the synthetic-control weights. "
            "It holds the weights fixed, and without SDID's intercept and "
            "time weights the leave-one-out estimates spread much more than "
            "the estimator does (4.2 times the sampling standard deviation "
            "in simulation; R synthdid returns the same number). The SE, "
            "p-value and interval are reported as computed.",
            recovery_hint=(
                "Use se_method='placebo' (needs more controls than treated "
                "units) or se_method='bootstrap' (needs more than one "
                "treated unit) with method='sc', or method='sdid' if the "
                "jackknife is wanted."
            ),
            diagnostics={"method": "sc", "se_method": "jackknife", **detail},
            alternative_functions=["sp.sdid", "sp.synth"],
        ),
        stacklevel=external_stacklevel(),
    )
    return result


def _sdid_block_via_treat(
    data: pd.DataFrame,
    *,
    outcome: str,
    unit: str,
    time: str,
    treated_unit: Any,
    treatment_time: Any,
    **kwargs: Any,
) -> CausalResult:
    """Run a ``treated_unit=`` block design through the ``treat=`` path."""
    from ._sdid_staggered import sdid_from_treatment

    treated = (
        list(treated_unit)
        if isinstance(treated_unit, (list, tuple, set, np.ndarray, pd.Index))
        else [treated_unit]
    )
    missing = [u for u in treated if u not in set(data[unit])]
    if missing:
        raise MethodIncompatibility(
            f"sdid: treated unit(s) {missing!r} not found in {unit!r}",
            recovery_hint="Check treated_unit against the unit column.",
        )
    col = "__statspai_sdid_treat__"
    while col in data.columns:
        col += "_"
    d = data.copy()
    d[col] = (d[unit].isin(treated) & (d[time] >= treatment_time)).astype(int)
    res = sdid_from_treatment(
        d, y=outcome, unit=unit, time=time, treatment=col, **kwargs
    )
    info = res.model_info
    info["treated_units"] = treated
    info["treatment_time"] = treatment_time
    # One cohort: report the weights in the block interface's own shape (the
    # treat= path has one column per adoption cohort), so that the choice of
    # se_method or covariates does not change what the caller reads.
    info["unit_weights"] = (
        info["unit_weights"]
        .iloc[:, 0]
        .rename("weight")
        .rename_axis("unit")
        .reset_index()
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )
    info["time_weights"] = info["time_weights"].iloc[:, 0].rename("time_weight")
    return res


def _find_rscript() -> str:
    """Return a usable Rscript executable, including common macOS paths."""
    candidates = [
        shutil.which("Rscript"),
        "/Library/Frameworks/R.framework/Resources/bin/Rscript",
        "/usr/local/bin/Rscript",
        "/opt/homebrew/bin/Rscript",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise RuntimeError(
        "The synthdid backend requires Rscript plus the R packages "
        "'synthdid' and 'jsonlite'. Install R or use backend='native'."
    )


def _sdid_r_backend(
    *,
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    treated_unit: Any,
    treatment_time: Any,
    method: str,
    se_method: str,
    seed: Optional[int],
    alpha: float,
) -> CausalResult:
    """Delegate SDID/SC/DID estimation to R ``synthdid`` for parity."""
    method_norm = method.lower()
    if method_norm not in {"sdid", "sc", "did"}:
        raise ValueError("method must be one of 'sdid', 'sc', or 'did'")
    if se_method not in {"placebo", "bootstrap", "jackknife"}:
        raise ValueError(
            "se_method must be one of 'placebo', 'bootstrap', or 'jackknife'"
        )

    treated_units = (
        list(treated_unit)
        if isinstance(treated_unit, (list, tuple, np.ndarray, pd.Index))
        else [treated_unit]
    )
    unit_col = "statspai_unit"
    time_col = "statspai_time"
    outcome_col = "statspai_outcome"
    treatment_col = "statspai_treated"
    panel_df = pd.DataFrame(
        {
            unit_col: data[unit],
            time_col: data[time],
            outcome_col: data[outcome],
        }
    )
    panel_df[treatment_col] = (
        data[unit].isin(treated_units) & (data[time] >= treatment_time)
    ).astype(int)
    panel_df = panel_df.sort_values([unit_col, time_col]).reset_index(drop=True)

    r_script = r"""
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 9) {
  stop("expected 9 arguments: input output outcome unit time treatment method se_method alpha_seed")
}
input_path <- args[[1]]
output_path <- args[[2]]
outcome_col <- args[[3]]
unit_col <- args[[4]]
time_col <- args[[5]]
treatment_col <- args[[6]]
method <- args[[7]]
se_method <- args[[8]]
alpha_seed <- strsplit(args[[9]], ":", fixed = TRUE)[[1]]
alpha <- as.numeric(alpha_seed[[1]])
seed <- suppressWarnings(as.integer(alpha_seed[[2]]))

suppressPackageStartupMessages({
  library(synthdid)
  library(jsonlite)
})

if (!is.na(seed)) {
  set.seed(seed)
}

df <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
panel <- do.call(
  synthdid::panel.matrices,
  list(
    panel = df,
    unit = unit_col,
    time = time_col,
    outcome = outcome_col,
    treatment = treatment_col
  )
)

estimate <- switch(
  method,
  sdid = synthdid::synthdid_estimate(Y = panel$Y, N0 = panel$N0, T0 = panel$T0),
  sc = synthdid::sc_estimate(Y = panel$Y, N0 = panel$N0, T0 = panel$T0),
  did = synthdid::did_estimate(Y = panel$Y, N0 = panel$N0, T0 = panel$T0),
  stop(paste("unknown method:", method))
)

se <- as.numeric(synthdid::synthdid_se(estimate, method = se_method))
tau <- as.numeric(estimate)
z <- qnorm(1 - alpha / 2)

payload <- list(
  estimate = tau,
  se = se,
  ci_lower = tau - z * se,
  ci_upper = tau + z * se,
  n_obs = nrow(df),
  n_units = nrow(panel$Y),
  n_times = ncol(panel$Y),
  N0 = panel$N0,
  T0 = panel$T0
)
jsonlite::write_json(
  payload,
  output_path,
  auto_unbox = TRUE,
  null = "null",
  na = "null",
  digits = 16
)
"""

    rscript = _find_rscript()
    with tempfile.TemporaryDirectory(prefix="statspai_sdid_") as tmp:
        tmp_path = Path(tmp)
        data_path = tmp_path / "panel.csv"
        script_path = tmp_path / "sdid_backend.R"
        out_path = tmp_path / "result.json"
        panel_df.to_csv(data_path, index=False)
        script_path.write_text(r_script, encoding="utf-8")

        seed_arg = "NA" if seed is None else str(int(seed))
        proc = subprocess.run(
            [
                rscript,
                str(script_path),
                str(data_path),
                str(out_path),
                outcome_col,
                unit_col,
                time_col,
                treatment_col,
                method_norm,
                se_method,
                f"{float(alpha)}:{seed_arg}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "R synthdid backend failed. stderr:\n" f"{proc.stderr.strip()}"
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    tau = float(payload["estimate"])
    se = float(payload["se"])
    pvalue = float(2 * stats.norm.sf(abs(tau / se))) if se > 0 else np.nan
    ci = (float(payload["ci_lower"]), float(payload["ci_upper"]))

    method_labels = {
        "sdid": "Synthetic Difference-in-Differences",
        "sc": "Synthetic Control",
        "did": "Difference-in-Differences",
    }
    n_control = int(payload["N0"])
    n_units = int(payload["n_units"])
    t_pre = int(payload["T0"])
    t_total = int(payload["n_times"])
    model_info = {
        "estimator": method_norm,
        "estimator_label": method_labels[method_norm],
        "backend": "synthdid",
        "r_package": "synthdid",
        "validation_tier": "reference_backend_bridge",
        "reference_backend": "synthdid",
        "validation_note": (
            "This result delegates to synthdid::synthdid_estimate/"
            "sc_estimate/did_estimate and synthdid::synthdid_se. It is useful "
            "for exact reference-package numbers, but it is not counted as "
            "native Python parity evidence because the reference backend is "
            "the estimator itself."
        ),
        "n_treated": n_units - n_control,
        "n_control": n_control,
        "T_pre": t_pre,
        "T_post": t_total - t_pre,
        "treat_time": treatment_time,
        "treated_units": treated_units,
        "se_method": se_method,
        "n_reps": None,
    }

    return CausalResult(
        method=f"{method_labels[method_norm]} (R synthdid reference backend)",
        estimand="ATT",
        estimate=tau,
        se=se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=int(payload["n_obs"]),
        model_info=model_info,
        _citation_key="sdid",
    )


# ======================================================================
# Convenience wrappers (mirror R package names)
# ======================================================================


@accepts_aliases(id="unit")
def synthdid_estimate(
    data: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treat_unit: Any,
    treat_time: Any,
    **kw: Any,
) -> CausalResult:
    """R-style alias: ``synthdid::synthdid_estimate``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> res = sp.synthdid_estimate(
    ...     df, y="y", unit="unit", time="time",
    ...     treat_unit=0, treat_time=7, seed=42,
    ... )
    >>> round(res.estimate, 2)  # true effect = 3.0
    3.09
    """
    return sdid(data, y, unit, time, treat_unit, treat_time, method="sdid", **kw)


@accepts_aliases(id="unit")
def sc_estimate(
    data: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treat_unit: Any,
    treat_time: Any,
    **kw: Any,
) -> CausalResult:
    """R-style alias: ``synthdid::sc_estimate``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> res = sp.sc_estimate(
    ...     df, y="y", unit="unit", time="time",
    ...     treat_unit=0, treat_time=7, seed=42,
    ... )
    >>> round(res.estimate, 1)  # synthetic-control variant
    2.5
    """
    return sdid(data, y, unit, time, treat_unit, treat_time, method="sc", **kw)


@accepts_aliases(id="unit")
def did_estimate(
    data: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treat_unit: Any,
    treat_time: Any,
    **kw: Any,
) -> CausalResult:
    """R-style alias: ``synthdid::did_estimate``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> res = sp.did_estimate(
    ...     df, y="y", unit="unit", time="time",
    ...     treat_unit=0, treat_time=7, seed=42,
    ... )
    >>> round(res.estimate, 2)  # true effect = 3.0
    3.01
    """
    return sdid(data, y, unit, time, treat_unit, treat_time, method="did", **kw)


# ======================================================================
# Placebo analysis
# ======================================================================


@accepts_aliases(id="unit")
def synthdid_placebo(
    data: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treat_unit: Any,
    treat_time: Any,
    method: Literal["sdid", "sc", "did"] = "sdid",
    kind: Literal["unit", "time"] = "unit",
    **kw: Any,
) -> pd.DataFrame:
    """
    Placebo estimates for a synthetic difference-in-differences fit.

    ``kind='unit'`` (default) is the in-space placebo table: the treated
    units are set aside and :func:`sdid` is refitted once per control unit
    as if that unit had been treated at ``treat_time``.

    ``kind='time'`` is R's ``synthdid::synthdid_placebo``: the estimator
    is run on the pre-treatment periods only, with the treatment date
    moved earlier so that the placebo post-period is the same fraction of
    the panel as the real one, and with the regularisation constants of
    the original fit. On the real Proposition 99 panel it returns
    -1.6674164, equal to ``synthdid`` 0.0.9 to 1e-8. The time weights
    are those of ``method``: estimated for ``'sdid'``, uniform for
    ``'did'`` and zero for ``'sc'`` (a synthetic control subtracts no
    pre-period mean).

    Accepts the same arguments as :func:`sdid`, plus any extra keyword
    arguments (used by ``kind='unit'`` only).

    Returns
    -------
    pd.DataFrame
        Columns ``unit``, ``estimate``, ``se``, ``pvalue``. One row per
        control unit for ``kind='unit'``. One row for ``kind='time'``,
        with ``unit`` set to ``'in-time placebo'``, no standard error, and
        the placebo treatment date in ``attrs['placebo_treat_time']``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> pl = sp.synthdid_placebo(
    ...     df, y="y", unit="unit", time="time",
    ...     treat_unit=0, treat_time=7, seed=42,
    ... )
    >>> list(pl.columns)
    ['unit', 'estimate', 'se', 'pvalue']
    >>> len(pl)  # one row per control unit
    11
    """
    if not isinstance(treat_unit, (list, tuple, np.ndarray)):
        treat_unit = [treat_unit]
    if kind not in ("unit", "time"):
        raise MethodIncompatibility(
            f"synthdid_placebo: kind must be 'unit' or 'time', got {kind!r}."
        )

    panel = data.pivot_table(index=unit, columns=time, values=y, aggfunc="first")
    control_units = [u for u in panel.index if u not in treat_unit]

    if kind == "time":
        return _synthdid_time_placebo(
            panel, control_units, treat_unit, treat_time, method
        )

    # Subset data to exclude the real treated units
    control_data = data[~data[unit].isin(treat_unit)]

    # Merge defaults with caller overrides
    placebo_kw: dict[str, Any] = {"n_reps": 50}
    placebo_kw.update(kw)

    rows: list[dict[str, Any]] = []
    for cu in control_units:
        try:
            r = sdid(
                control_data,
                y=y,
                unit=unit,
                time=time,
                treat_unit=cu,
                treat_time=treat_time,
                method=method,
                **placebo_kw,
            )
            rows.append(
                {
                    "unit": cu,
                    "estimate": r.estimate,
                    "se": r.se,
                    "pvalue": r.pvalue,
                }
            )
        except Exception as exc:
            from ..core._fallback import warn_fallback

            warn_fallback(
                f"sdid placebo fit for control unit {cu!r}",
                exc,
                "it is left out of the placebo table",
            )
            continue

    return pd.DataFrame(rows)


def _synthdid_time_placebo(
    panel: pd.DataFrame,
    control_units: list,
    treat_units: Any,
    treat_time: Any,
    method: str,
) -> pd.DataFrame:
    """``synthdid::synthdid_placebo(estimate)`` on a unit-by-time panel.

    Keeps the pre-treatment columns, sets the placebo ``T0`` to
    ``floor(T0 * T0 / T)`` (the default ``treated.fraction``), and reruns
    the estimator from uniform weights with the constants of the original
    fit -- ``attr(estimate, 'opts')`` in R -- not ones recomputed on the
    shorter panel.
    """
    times = sorted(panel.columns)
    treated = [u for u in panel.index if u in set(treat_units)]
    Y = panel.loc[list(control_units) + treated, times].to_numpy(dtype=float)
    if not np.isfinite(Y).all():
        raise DataInsufficient(
            "synthdid_placebo(kind='time') needs a balanced panel without "
            "missing outcomes."
        )
    N0 = len(control_units)
    T0 = int(sum(t < treat_time for t in times))
    if N0 == 0 or not treated or T0 == 0 or T0 == len(times):
        raise DataInsufficient(
            "synthdid_placebo(kind='time') needs control units, treated "
            "units, and periods on both sides of treat_time."
        )
    placebo_T0 = int(np.floor(T0 * (T0 / len(times))))
    if placebo_T0 < 1:
        raise DataInsufficient(
            f"synthdid_placebo(kind='time'): {T0} pre-treatment periods out "
            f"of {len(times)} leave no placebo pre-period."
        )
    opts = _synthdid_opts(Y, N0, T0, method)
    # Fixed time weights are those of the estimator: zero for the synthetic
    # control (no pre-period differencing), uniform for DID. For SDID the
    # uniform vector only starts Frank-Wolfe.
    lam0 = (
        np.zeros(placebo_T0)
        if method == "sc"
        else np.full(placebo_T0, 1.0 / placebo_T0)
    )
    theta = _synthdid_refit(
        Y[:, :T0],
        N0,
        placebo_T0,
        np.full(N0, 1.0 / N0),
        lam0,
        opts,
    )
    out = pd.DataFrame(
        [
            {
                "unit": "in-time placebo",
                "estimate": theta,
                "se": np.nan,
                "pvalue": np.nan,
            }
        ]
    )
    out.attrs["placebo_treat_time"] = times[placebo_T0]
    out.attrs["placebo_pre_periods"] = placebo_T0
    return out


# ======================================================================
# Plotting
# ======================================================================


def synthdid_plot(
    result: CausalResult,
    ax: Any = None,
    figsize: Tuple[float, float] = (10, 6),
    treated_color: str = "#2C3E50",
    synth_color: str = "#E74C3C",
    ci_alpha: float = 0.15,
    title: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Plot observed vs synthetic trajectory.

    Replicates ``synthdid::plot.synthdid_estimate``.

    Parameters
    ----------
    result : CausalResult
        Output of :func:`sdid`.
    ax : matplotlib Axes, optional
    figsize : tuple
    treated_color, synth_color : str
    ci_alpha : float
    title : str, optional

    Returns
    -------
    (fig, ax)

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> res = sp.synthdid_estimate(
    ...     df, y="y", unit="unit", time="time",
    ...     treat_unit=0, treat_time=7, seed=42,
    ... )
    >>> fig, ax = sp.synthdid_plot(res)
    >>> type(ax).__name__
    'Axes'
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required. Install: pip install matplotlib")

    mi = result.model_info
    times = mi["all_times"]
    Y_obs = mi["Y_obs"].values
    Y_syn = mi["Y_synth"].values
    treat_time = mi["treat_time"]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.plot(times, Y_obs, color=treated_color, linewidth=2, label="Treated")
    ax.plot(
        times, Y_syn, color=synth_color, linewidth=2, linestyle="--", label="Synthetic"
    )

    # Shade post-treatment gap
    post_mask = np.array([t >= treat_time for t in times])
    ax.fill_between(
        np.array(times)[post_mask],
        Y_obs[post_mask],
        Y_syn[post_mask],
        alpha=ci_alpha,
        color=synth_color,
        label="Treatment effect",
    )

    ax.axvline(
        x=treat_time,
        color="gray",
        linestyle=":",
        linewidth=1,
        alpha=0.7,
        label="Treatment onset",
    )

    # Time weight shading (pre-period emphasis)
    if mi.get("estimator") in ("sdid",):
        tw = mi["time_weights"]
        pre_t = mi["pre_times"]
        max_w = tw.max() if tw.max() > 0 else 1
        for t_val, w_val in zip(pre_t, tw.values):
            ax.axvspan(
                t_val - 0.4, t_val + 0.4, alpha=0.08 * (w_val / max_w), color="blue"
            )

    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Outcome", fontsize=11)
    label = mi.get("estimator_label", result.method)
    ax.set_title(title or f"{label}: ATT = {result.estimate:.3f}", fontsize=13)
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


def synthdid_units_plot(
    result: CausalResult,
    top_n: int = 10,
    ax: Any = None,
    figsize: Tuple[float, float] = (8, 5),
) -> Tuple[Any, Any]:
    """
    Horizontal bar chart of unit weight contributions.

    Replicates ``synthdid::synthdid_units_plot``.

    Parameters
    ----------
    result : CausalResult
    top_n : int
        Show the top-N donors by weight.
    ax : matplotlib Axes, optional
    figsize : tuple

    Returns
    -------
    (fig, ax)

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> res = sp.synthdid_estimate(
    ...     df, y="y", unit="unit", time="time",
    ...     treat_unit=0, treat_time=7, seed=42,
    ... )
    >>> fig, ax = sp.synthdid_units_plot(res)
    >>> type(ax).__name__
    'Axes'
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required.")

    w = result.model_info["unit_weights"].head(top_n).copy()
    w = w[w["weight"] > 1e-6].sort_values("weight", ascending=True)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.barh(w["unit"].astype(str), w["weight"], color="#3498DB")
    ax.set_xlabel("Weight", fontsize=11)
    ax.set_title("Donor Unit Weights", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


def synthdid_rmse_plot(
    result: CausalResult,
    ax: Any = None,
    figsize: Tuple[float, float] = (8, 5),
) -> Tuple[Any, Any]:
    """
    Pre-treatment RMSE of treated vs synthetic trajectory.

    Returns
    -------
    (fig, ax)

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> units, periods = 12, 10
    >>> unit = np.repeat(np.arange(units), periods)
    >>> time = np.tile(np.arange(1, periods + 1), units)
    >>> d = (unit == 0) & (time >= 7)
    >>> y = (unit * 0.4 + time * 0.2 + 3.0 * d
    ...      + rng.normal(0, 0.3, unit.size))
    >>> df = pd.DataFrame({"y": y, "unit": unit, "time": time})
    >>> res = sp.synthdid_estimate(
    ...     df, y="y", unit="unit", time="time",
    ...     treat_unit=0, treat_time=7, seed=42,
    ... )
    >>> fig, ax = sp.synthdid_rmse_plot(res)
    >>> type(ax).__name__
    'Axes'
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required.")

    mi = result.model_info
    pre_t = mi["pre_times"]
    Y_obs_pre = mi["Y_obs"][pre_t].values
    Y_syn_pre = mi["Y_synth"][pre_t].values
    gap = Y_obs_pre - Y_syn_pre

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    ax.bar(range(len(pre_t)), gap**2, color="#95A5A6", alpha=0.7)
    ax.set_xticks(range(len(pre_t)))
    ax.set_xticklabels([str(t) for t in pre_t], rotation=45, fontsize=8)
    ax.set_ylabel("Squared Gap", fontsize=11)
    rmse = np.sqrt(np.mean(gap**2))
    ax.set_title(f"Pre-treatment Fit (RMSE = {rmse:.4f})", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, ax


# ======================================================================
# Example dataset
# ======================================================================


def california_prop99() -> pd.DataFrame:
    """
    Simulated panel with the shape of the California Proposition 99 data.

    A balanced panel of per-capita cigarette sales for 39 US states,
    1970-2000, with California treated from 1989. **The numbers are
    simulated** (fixed seed), laid out like the ``synthdid`` example
    dataset with the same states, years and column meaning. They are not
    the Abadie, Diamond and Hainmueller data: estimates on this panel do
    not reproduce published ones (``sp.sdid`` gives -17.9 here, and -15.60
    on the real panel, where it agrees with R ``synthdid`` to 1e-9).

    For the real panel use ``sp.datasets.california_prop99()``, whose
    outcome column is ``cigsale``.

    Returns
    -------
    pd.DataFrame
        Columns: ``state``, ``year``, ``packspercapita``, ``treated``.
        ``df.attrs['simulated']`` is ``True``.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.california_prop99()
    >>> list(df.columns)
    ['state', 'year', 'packspercapita', 'treated']
    >>> result = sp.sdid(df, y='packspercapita', unit='state',
    ...                  time='year', treat_unit='California',
    ...                  treat_time=1989)
    >>> bool(result.estimand == 'ATT')
    True
    """
    # Simulated data matching the structure of the R dataset.
    # 39 states × 31 years (1970-2000). California treated in 1989.
    rng = np.random.default_rng(99)

    states = [
        "Alabama",
        "Arkansas",
        "Colorado",
        "Connecticut",
        "Delaware",
        "Georgia",
        "Idaho",
        "Illinois",
        "Indiana",
        "Iowa",
        "Kansas",
        "Kentucky",
        "Louisiana",
        "Maine",
        "Minnesota",
        "Mississippi",
        "Missouri",
        "Montana",
        "Nebraska",
        "Nevada",
        "New Hampshire",
        "New Mexico",
        "North Carolina",
        "North Dakota",
        "Ohio",
        "Oklahoma",
        "Pennsylvania",
        "Rhode Island",
        "South Carolina",
        "South Dakota",
        "Tennessee",
        "Texas",
        "Utah",
        "Vermont",
        "Virginia",
        "West Virginia",
        "Wisconsin",
        "Wyoming",
        "California",
    ]

    years = list(range(1970, 2001))
    treat_year = 1989
    n_states = len(states)

    # Generate plausible smoking data
    base_levels = rng.uniform(60, 140, n_states)
    time_trend = -1.2  # national decline
    state_trends = rng.normal(0, 0.3, n_states)

    rows = []
    for i, st in enumerate(states):
        for yr in years:
            t = yr - 1970
            val = (
                base_levels[i] + time_trend * t + state_trends[i] * t + rng.normal(0, 3)
            )
            # California treatment effect (≈ -25 packs decline post-1989)
            if st == "California" and yr >= treat_year:
                val -= 25 * (1 - np.exp(-0.3 * (yr - treat_year + 1)))
            rows.append(
                {
                    "state": st,
                    "year": yr,
                    "packspercapita": max(val, 5),  # floor at 5
                    "treated": 1 if st == "California" and yr >= treat_year else 0,
                }
            )

    out = pd.DataFrame(rows)
    out.attrs["simulated"] = True
    out.attrs["data_source"] = "simulated"
    out.attrs["notes"] = (
        "Simulated replica with the layout of the Prop 99 panel; the real "
        "ADH panel is sp.datasets.california_prop99()."
    )
    return out


# ======================================================================
# Internal: Weight solvers
# ======================================================================


def _sdid_noise_level(Y_co_pre: np.ndarray) -> float:
    r"""Noise scale used by \pkg{synthdid}'s regularisation: the standard
    deviation of the control units' pre-treatment first differences
    (Arkhangelsky et al. 2021, eq. for $\hat\sigma$)."""
    if Y_co_pre.shape[1] < 2:
        return 1.0
    diffs = np.diff(Y_co_pre, axis=1).ravel()
    sd = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 1.0
    return sd if sd > 0 else 1.0


def _compute_weights(
    Y_co_pre: np.ndarray,
    Y_co_post: np.ndarray,
    Y_tr_pre: np.ndarray,
    method: str,
    n_co: int,
    T_pre: int,
    n_tr: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unit weights (omega) and time weights (lambda).

    The SDID/SC regularisation and optimisation mirrors ``synthdid``:
    collapse the panel to control rows plus the treated-average row, then
    solve the two simplex problems with the Frank-Wolfe routine used by
    ``synthdid:::sc.weight.fw``. This is intentionally not a generic SLSQP
    least-squares fit; the R routine's scaling, intercept handling, and
    sparsification materially affect the Prop. 99 benchmark.
    """
    T_post = int(Y_co_post.shape[1])

    sigma = _sdid_noise_level(Y_co_pre)
    zeta_omega = ((max(n_tr, 1) * max(T_post, 1)) ** 0.25) * sigma
    zeta_lambda = 1e-6 * sigma
    min_decrease = 1e-5 * sigma

    collapsed = _collapsed_form(Y_co_pre, Y_co_post, Y_tr_pre)

    if method == "did":
        omega = np.ones(n_co) / n_co
        lam = np.ones(T_pre) / T_pre
    elif method == "sc":
        # R synthdid::sc_estimate fixes pre-period lambda at zero and uses
        # an almost-unregularised no-intercept SC unit-weight problem.
        omega = _solve_unit_weights(
            collapsed[:, :T_pre].T,
            zeta=zeta_lambda,
            intercept=False,
            min_decrease=min_decrease,
        )
        lam = np.zeros(T_pre)
    else:  # sdid
        lam = _solve_time_weights(
            collapsed[:n_co, :],
            zeta=zeta_lambda,
            intercept=True,
            min_decrease=min_decrease,
        )
        omega = _solve_unit_weights(
            collapsed[:, :T_pre].T,
            zeta=zeta_omega,
            intercept=True,
            min_decrease=min_decrease,
        )

    return omega, lam


def _collapsed_form(
    Y_co_pre: np.ndarray,
    Y_co_post: np.ndarray,
    Y_tr_pre: np.ndarray,
) -> np.ndarray:
    """Mirror ``synthdid:::collapsed.form`` for the no-covariate case."""
    control_block = np.column_stack([Y_co_pre, Y_co_post.mean(axis=1)])
    # The final treated-post cell is not used by either weight problem.
    treated_row = np.r_[Y_tr_pre.mean(axis=0), np.nan]
    return np.vstack([control_block, treated_row])


def _estimate_tau(
    Y_co_pre: np.ndarray,
    Y_co_post: np.ndarray,
    Y_tr_pre: np.ndarray,
    Y_tr_post: np.ndarray,
    omega: np.ndarray,
    lam: np.ndarray,
) -> float:
    """
    Weighted DID estimator:
      τ̂ = (ȳ_tr_post - ω'Y_co_post_mean) - (ȳ_tr_pre_λ - ω'(Y_co_pre @ λ))
    """
    # Post-treatment: simple average over all post periods
    y_tr_post_mean = Y_tr_post.mean()
    y_co_post_omega = float(omega @ Y_co_post.mean(axis=1))

    # Pre-treatment: λ-weighted
    y_tr_pre_lam = float(Y_tr_pre.mean(axis=0) @ lam)
    y_co_pre_omega_lam = float(omega @ (Y_co_pre @ lam))

    return float(
        (y_tr_post_mean - y_co_post_omega) - (y_tr_pre_lam - y_co_pre_omega_lam)
    )


def _solve_unit_weights(
    collapsed_pre_transpose: np.ndarray,
    zeta: float,
    intercept: bool,
    min_decrease: float,
) -> np.ndarray:
    return _solve_synthdid_simplex(
        collapsed_pre_transpose,
        zeta=zeta,
        intercept=intercept,
        min_decrease=min_decrease,
    )


def _solve_time_weights(
    collapsed_controls: np.ndarray,
    zeta: float,
    intercept: bool,
    min_decrease: float,
) -> np.ndarray:
    return _solve_synthdid_simplex(
        collapsed_controls,
        zeta=zeta,
        intercept=intercept,
        min_decrease=min_decrease,
    )


def _solve_synthdid_simplex(
    Y: np.ndarray,
    *,
    zeta: float,
    intercept: bool,
    min_decrease: float,
    max_iter_pre_sparsify: int = 100,
    max_iter: int = 10000,
) -> np.ndarray:
    """Replicate ``synthdid:::sc.weight.fw`` plus default sparsification."""
    first = _sc_weight_fw(
        Y,
        zeta=zeta,
        intercept=intercept,
        min_decrease=min_decrease,
        max_iter=max_iter_pre_sparsify,
    )
    return _sc_weight_fw(
        Y,
        zeta=zeta,
        intercept=intercept,
        weights=_sparsify_function(first),
        min_decrease=min_decrease,
        max_iter=max_iter,
    )


def _sc_weight_fw(
    Y: np.ndarray,
    *,
    zeta: float,
    intercept: bool,
    weights: Optional[np.ndarray] = None,
    min_decrease: float,
    max_iter: int,
) -> np.ndarray:
    """Frank-Wolfe simplex solver matching ``synthdid:::sc.weight.fw``."""
    Y_work = np.asarray(Y, dtype=float).copy()
    n_rows, n_cols = Y_work.shape
    n_weights = n_cols - 1
    if weights is None:
        weights = np.ones(n_weights) / n_weights
    else:
        weights = np.asarray(weights, dtype=float).copy()

    if intercept:
        Y_work = Y_work - Y_work.mean(axis=0, keepdims=True)

    A = np.ascontiguousarray(Y_work[:, :n_weights])
    At = np.ascontiguousarray(A.T)
    b = np.ascontiguousarray(Y_work[:, n_weights])
    eta = n_rows * float(zeta) ** 2
    zeta2 = float(zeta) ** 2
    min_dec2 = float(min_decrease) ** 2
    ax = A @ weights
    try:
        from ._sdid_kernels import fw_loop  # numba: imported on first use
    except ImportError:  # numba missing or broken: the interpreted loop
        return _sc_weight_fw_loop(
            A, At, b, weights, ax, eta, zeta2, min_dec2, int(max_iter)
        )
    return np.asarray(
        fw_loop(A, At, b, weights, ax, eta, zeta2, min_dec2, int(max_iter))
    )


def _sc_weight_fw_loop(
    A: np.ndarray,
    At: np.ndarray,
    b: np.ndarray,
    weights: np.ndarray,
    ax: np.ndarray,
    eta: float,
    zeta2: float,
    min_dec2: float,
    max_iter: int,
) -> np.ndarray:
    """The Frank-Wolfe iteration of ``_sc_weight_fw``, interpreted.

    ``_sdid_kernels.fw_loop`` is this loop compiled, operation for
    operation; this one runs when numba cannot be imported and is the
    reference the kernel is tested against.
    """
    # synthdid:::fw.step + sc.weight.fw, with A x carried incrementally: a
    # step moves x -> (1 - s) x + s e_i, so A x -> (1 - s) A x + s A[:, i],
    # and every quantity below is the one fw.step forms, without re-forming
    # the direction vector or the full residual each iteration.
    n_rows = A.shape[0]
    prev = None
    for _ in range(max_iter):
        resid = ax - b
        half_grad = At @ resid + eta * weights
        vertex = int(np.argmin(half_grad))
        w_i = float(weights[vertex])
        ww = float(weights @ weights)
        dir_sq = ww - 2.0 * w_i + 1.0  # ||e_i - w||^2
        if dir_sq == 0.0:  # all(d.x == 0): fw.step returns x unchanged
            val = zeta2 * ww + float(resid @ resid) / n_rows
        else:
            err_dir = A[:, vertex] - ax
            denom = float(err_dir @ err_dir) + eta * dir_sq
            num = float(half_grad[vertex]) - float(half_grad @ weights)
            step = 0.0 if denom <= 0 else -num / denom
            step = min(1.0, max(0.0, step))
            weights = weights * (1.0 - step)
            weights[vertex] += step
            ax = ax + step * err_dir
            resid = ax - b
            val = zeta2 * float(weights @ weights) + float(resid @ resid) / n_rows
        if prev is not None and prev - val <= min_dec2:
            break
        prev = val

    return weights


def _fw_step(A: np.ndarray, x: np.ndarray, b: np.ndarray, eta: float) -> np.ndarray:
    """One Frank-Wolfe step on ``||A x - b||^2 + eta ||x||^2`` over the simplex."""
    ax = A @ x
    half_grad = (ax - b) @ A + eta * x
    vertex = int(np.argmin(half_grad))
    direction = -x.copy()
    direction[vertex] += 1.0
    if not direction.any():
        return x
    err_dir = A[:, vertex] - ax
    denom = float(err_dir @ err_dir) + eta * float(direction @ direction)
    step = 0.0 if denom <= 0 else -float(half_grad @ direction) / denom
    return np.asarray(x + min(1.0, max(0.0, step)) * direction)


def _sdid_optimized_covariates(
    Y: np.ndarray, X: np.ndarray, N0: int, T0: int, max_iter: int = 10000
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, int]:
    """SDID with covariates entering the weight problem (``optimized``).

    The procedure of ``synthdid_estimate(Y, N0, T0, X=)``, written by the
    method's authors [@arkhangelsky2021synthetic]: starting from uniform
    weights and ``beta = 0``, each iteration takes a gradient step of size
    ``1/t`` on ``beta`` and one Frank-Wolfe step on each of ``lambda`` and
    ``omega`` for the adjusted outcome ``Y - X beta``, on the collapsed
    panel. It stops when the objective changes by less than
    ``(1e-5 sigma)^2`` or after ``max_iter`` iterations, and in practice it
    is the cap that binds: the result is the state of the iteration at that
    point, not a converged optimum, and it depends on the scale of ``X``.

    ``Y`` is ``(N, T)`` and ``X`` is ``(N, T, K)`` with the ``N0`` controls
    first and the ``T0`` pre-treatment periods first. Returns
    ``(tau, beta, lambda, omega, iterations)``.
    """
    N, T = Y.shape
    N1, T1 = N - N0, T - T0

    def collapse(M: np.ndarray) -> np.ndarray:
        top = np.column_stack([M[:N0, :T0], M[:N0, T0:].mean(axis=1)])
        bottom = np.r_[M[N0:, :T0].mean(axis=0), M[N0:, T0:].mean()]
        return np.vstack([top, bottom])

    noise = _sdid_noise_level(Y[:N0, :T0])
    zeta_omega = (N1 * T1) ** 0.25 * noise
    zeta_lambda = 1e-6 * noise
    min_dec2 = (1e-5 * noise) ** 2
    Yc = collapse(Y)
    K = X.shape[-1]
    Xc = np.stack([collapse(X[..., k]) for k in range(K)], axis=-1)
    lam = np.full(T0, 1.0 / T0)
    omega = np.full(N0, 1.0 / N0)
    beta = np.zeros(K)

    def update(
        Yb: np.ndarray, lam: np.ndarray, omega: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Yl = Yb[:N0, :] - Yb[:N0, :].mean(axis=0, keepdims=True)
        lam = _fw_step(Yl[:, :T0], lam, Yl[:, T0], N0 * zeta_lambda**2)
        err_l = Yl @ np.r_[lam, -1.0]
        Yo = Yb[:, :T0].T
        Yo = Yo - Yo.mean(axis=0, keepdims=True)
        omega = _fw_step(Yo[:, :N0], omega, Yo[:, N0], T0 * zeta_omega**2)
        err_o = Yo @ np.r_[omega, -1.0]
        val = (
            zeta_omega**2 * float(omega @ omega)
            + zeta_lambda**2 * float(lam @ lam)
            + float(err_o @ err_o) / T0
            + float(err_l @ err_l) / N0
        )
        return val, lam, omega, err_l, err_o

    _, lam, omega, err_l, err_o = update(Yc - Xc @ beta, lam, omega)
    vals: List[float] = []
    t = 0
    while t < max_iter and (t < 2 or abs(vals[t - 2] - vals[t - 1]) > min_dec2):
        t += 1
        lam1, om1 = np.r_[lam, -1.0], np.r_[omega, -1.0]
        grad = -np.array(
            [
                err_l @ Xc[:N0, :, k] @ lam1 / N0 + err_o @ Xc[:, :T0, k].T @ om1 / T0
                for k in range(K)
            ]
        )
        beta = beta - grad / t
        val, lam, omega, err_l, err_o = update(Yc - Xc @ beta, lam, omega)
        vals.append(val)
    adjusted = Y - X @ beta
    tau = float(
        np.r_[-omega, np.full(N1, 1.0 / N1)]
        @ adjusted
        @ np.r_[-lam, np.full(T1, 1.0 / T1)]
    )
    return tau, beta, lam, omega, t


def _sparsify_function(weights: np.ndarray) -> np.ndarray:
    """Mirror ``synthdid:::sparsify_function``."""
    sparse = np.asarray(weights, dtype=float).copy()
    cutoff = float(np.max(sparse)) / 4
    sparse[sparse <= cutoff] = 0.0
    total = float(np.sum(sparse))
    if total <= 0:
        return np.ones_like(sparse) / len(sparse)
    return sparse / total


# ======================================================================
# Internal: Standard error methods
# ======================================================================


def _synthdid_opts(Y: np.ndarray, N0: int, T0: int, method: str) -> dict:
    """The regularisation constants and update flags of the original fit.

    Mirrors the defaults of ``synthdid::synthdid_estimate`` and the
    overrides of ``sc_estimate`` (``eta.omega = 1e-6``, lambda fixed at 0,
    no omega intercept) and ``did_estimate`` (both weight vectors fixed at
    uniform). ``vcov`` re-uses exactly these constants in every replication
    -- they are stored in ``attr(estimate, 'opts')`` and passed back in --
    rather than recomputing the noise level on the resampled panel.
    """
    N1 = Y.shape[0] - N0
    T1 = Y.shape[1] - T0
    noise = _sdid_noise_level(Y[:N0, :T0])
    eta_omega = 1e-6 if method == "sc" else float((N1 * T1) ** 0.25)
    return {
        "zeta_omega": eta_omega * noise,
        "zeta_lambda": 1e-6 * noise,
        "min_decrease": 1e-5 * noise,
        "omega_intercept": method != "sc",
        "lambda_intercept": True,
        "update_omega": method != "did",
        "update_lambda": method == "sdid",
    }


def _synthdid_refit(
    Y: np.ndarray,
    N0: int,
    T0: int,
    omega: np.ndarray,
    lam: np.ndarray,
    opts: dict,
) -> float:
    """``synthdid_estimate(Y, N0, T0, weights = list(omega, lambda), opts)``.

    The given weights initialise Frank-Wolfe when the corresponding update
    flag is set (then sparsify and re-solve, exactly as the original fit)
    and are used as-is otherwise. Returns the estimate
    ``c(-omega, 1/N1) ' Y c(-lambda, 1/T1)``.
    """
    N1 = Y.shape[0] - N0
    T1 = Y.shape[1] - T0
    collapsed = np.vstack(
        [
            np.column_stack([Y[:N0, :T0], Y[:N0, T0:].mean(axis=1)]),
            np.r_[Y[N0:, :T0].mean(axis=0), Y[N0:, T0:].mean()],
        ]
    )
    if opts["update_lambda"]:
        first = _sc_weight_fw(
            collapsed[:N0, :],
            zeta=opts["zeta_lambda"],
            intercept=opts["lambda_intercept"],
            weights=lam,
            min_decrease=opts["min_decrease"],
            max_iter=100,
        )
        lam = _sc_weight_fw(
            collapsed[:N0, :],
            zeta=opts["zeta_lambda"],
            intercept=opts["lambda_intercept"],
            weights=_sparsify_function(first),
            min_decrease=opts["min_decrease"],
            max_iter=10000,
        )
    if opts["update_omega"]:
        first = _sc_weight_fw(
            collapsed[:, :T0].T,
            zeta=opts["zeta_omega"],
            intercept=opts["omega_intercept"],
            weights=omega,
            min_decrease=opts["min_decrease"],
            max_iter=100,
        )
        omega = _sc_weight_fw(
            collapsed[:, :T0].T,
            zeta=opts["zeta_omega"],
            intercept=opts["omega_intercept"],
            weights=_sparsify_function(first),
            min_decrease=opts["min_decrease"],
            max_iter=10000,
        )
    row = np.r_[-np.asarray(omega, dtype=float), np.full(N1, 1.0 / N1)]
    col = np.r_[-np.asarray(lam, dtype=float), np.full(T1, 1.0 / T1)]
    return float(row @ Y @ col)


def _sum_normalize(x: np.ndarray) -> np.ndarray:
    """``synthdid:::sum_normalize``: rescale to sum 1, uniform if all zero."""
    x = np.asarray(x, dtype=float)
    total = x.sum()
    return x / total if total != 0 else np.full(x.size, 1.0 / x.size)


def _synthdid_placebo_theta(
    Y: np.ndarray, N0: int, T0: int, omega, lam, opts: dict, ind: np.ndarray
) -> float:
    """One ``placebo_se`` replication for a permutation ``ind`` of the controls.

    ``ind`` is 0-based. The last ``N1`` permuted controls play the treated
    units; omega is restricted to the first ``N0 - N1`` and renormalised.
    """
    N1 = Y.shape[0] - N0
    n0 = len(ind) - N1
    return _synthdid_refit(
        Y[ind, :], n0, T0, _sum_normalize(omega[ind[:n0]]), lam, opts
    )


def _synthdid_bootstrap_theta(
    Y: np.ndarray, N0: int, T0: int, omega, lam, opts: dict, ind: np.ndarray
) -> float:
    """One ``bootstrap_sample`` replication for a 0-based resample ``ind``.

    Returns ``nan`` for a draw with no control or no treated unit, which
    synthdid rejects and redraws.
    """
    ind = np.sort(np.asarray(ind))
    n0 = int(np.sum(ind < N0))
    if n0 == 0 or n0 == ind.size:
        return float("nan")
    return _synthdid_refit(
        Y[ind, :], n0, T0, _sum_normalize(omega[ind[:n0]]), lam, opts
    )


def _synthdid_se(
    Y: np.ndarray,
    N0: int,
    T0: int,
    omega: np.ndarray,
    lam: np.ndarray,
    opts: dict,
    *,
    se_method: str,
    n_reps: int,
    rng: np.random.Generator,
) -> Tuple[float, np.ndarray]:
    """``synthdid::synthdid_se`` (``sqrt(vcov(estimate, method))``).

    * ``placebo`` -- ``placebo_se``: ``n_reps`` random permutations of the
      controls, the last ``N1`` acting as treated; requires ``N0 > N1``.
    * ``bootstrap`` -- ``bootstrap_se``: ``n_reps`` accepted resamples of all
      units with replacement (draws without a treated or without a control
      unit are redrawn).
    * ``jackknife`` -- ``jackknife_se``: leave one unit (control OR treated)
      out with the weights held FIXED (omega renormalised, lambda unchanged);
      undefined (``nan``) with a single treated unit or a single control
      with non-zero weight, as in synthdid.

    Placebo and bootstrap use ``sqrt((r - 1) / r) * sd(draws)``, i.e. the
    standard deviation with divisor ``r``; the jackknife uses
    ``sqrt((n - 1)^2 / n * var(u))``. Replications are Monte-Carlo draws from
    ``rng``: they follow synthdid's algorithm exactly but cannot reproduce
    R's random stream, so end-to-end SEs agree with R only within simulation
    error. The per-draw map from an index vector to an estimate is exact
    (``tests/reference_parity/test_did_synth_R_parity.py`` replays R's
    draws).
    """
    omega = np.asarray(omega, dtype=float)
    lam = np.asarray(lam, dtype=float)
    N = Y.shape[0]
    N1 = N - N0
    if se_method == "placebo":
        if N0 <= N1:
            # synthdid::placebo_se stops here; we keep the point estimate and
            # report the SE as undefined (the caller warns).
            return float("nan"), np.array([])
        draws = np.array(
            [
                _synthdid_placebo_theta(
                    Y, N0, T0, omega, lam, opts, rng.permutation(N0)
                )
                for _ in range(int(n_reps))
            ]
        )
    elif se_method == "bootstrap":
        if N0 == N - 1:
            return float("nan"), np.array([])
        out: list = []
        while len(out) < int(n_reps):
            th = _synthdid_bootstrap_theta(
                Y, N0, T0, omega, lam, opts, rng.integers(0, N, size=N)
            )
            if np.isfinite(th):
                out.append(th)
        draws = np.asarray(out, dtype=float)
    elif se_method == "jackknife":
        if N0 == N - 1 or int(np.sum(omega != 0)) == 1:
            return float("nan"), np.array([])
        fixed = dict(opts, update_omega=False, update_lambda=False)
        u = np.empty(N)
        for i in range(N):
            ind = np.delete(np.arange(N), i)
            n0 = int(np.sum(ind < N0))
            u[i] = _synthdid_refit(
                Y[ind, :], n0, T0, _sum_normalize(omega[ind[:n0]]), lam, fixed
            )
        se = float(np.sqrt(((N - 1) / N) * (N - 1) * np.var(u, ddof=1)))
        return se, u
    else:
        raise ValueError(f"Unknown se_method: {se_method!r}")
    r = draws.size
    se = float(np.sqrt((r - 1) / r) * np.std(draws, ddof=1)) if r > 1 else float("nan")
    return se, draws


# ======================================================================
# Citation
# ======================================================================

CausalResult._CITATIONS["sdid"] = (
    "@article{arkhangelsky2021synthetic,\n"
    "  title={Synthetic Difference-in-Differences},\n"
    "  author={Arkhangelsky, Dmitry and Athey, Susan and "
    "Hirshberg, David A. and Imbens, Guido W. and Wager, Stefan},\n"
    "  journal={American Economic Review},\n"
    "  volume={111},\n"
    "  number={12},\n"
    "  pages={4088--4118},\n"
    "  year={2021},\n"
    "  publisher={American Economic Association}\n"
    "}"
)


def _sdid_on_cohort_column(
    data: pd.DataFrame, *, y: str, unit: str, time: str, cohort: str, **kwargs: Any
) -> CausalResult:
    """``sp.sdid`` from a cohort column, the encoding ``sp.did`` /
    ``sp.did_analysis`` use: each unit's first treated period, 0 or less for
    never treated.

    One adoption period is the block design and goes through
    ``treated_unit=`` / ``treatment_time=`` exactly as before. Several go
    through ``treat=`` (cohort-by-cohort fits, [@clarke2024synthetic] eq. 7);
    through 1.31 they were collapsed onto the earliest period, which counted
    later cohorts' untreated periods as treated.
    """
    treated = data[cohort] > 0
    periods = sorted(pd.unique(data.loc[treated, cohort]))
    if len(periods) <= 1:
        units = data.loc[treated, unit].unique().tolist()
        return sdid(
            data,
            y=y,
            unit=unit,
            time=time,
            treat_unit=units,
            treat_time=_plain(periods[0]) if periods else None,
            **kwargs,
        )
    indicator = "__sdid_treated__"
    while indicator in data.columns:
        indicator += "_"
    frame = data.assign(
        **{indicator: (treated & (data[time] >= data[cohort])).astype(int)}
    )
    return sdid(frame, y=y, unit=unit, time=time, treat=indicator, **kwargs)


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value
