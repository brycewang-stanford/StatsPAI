"""
Classic 2x2 Difference-in-Differences estimator.

Estimates ATT using the standard two-period, two-group DID design
via OLS:  Y = β₀ + β₁·D + β₂·T + β₃·D×T + X'γ + ε

The coefficient β₃ on the interaction term is the ATT.

References
----------
Angrist, J.D. and Pischke, J.-S. (2009).
*Mostly Harmless Econometrics: An Empiricist's Companion*.
Princeton University Press. [@angrist2009mostly]
"""

import warnings
from typing import Any, List, Literal, Optional, cast

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import weight_rule
from ..core._call_record import records_call
from ..core._vcov_spec import cluster_from_vce
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, MethodIncompatibility
from . import _crit
from ._core import drop_unusable_rows as _drop_unusable_rows
from ._core import full_rank_design as _full_rank_design
from ._core import require_bool
from ._core import scaled_pinv as _scaled_pinv


def _did2x2_bayes_engine(
    data: pd.DataFrame,
    *,
    y: str,
    treat: str,
    time: str,
    covariates: Optional[List[str]],
    cluster: Optional[str],
    weights: Optional[str],
    alpha: float,
    **kwargs: Any,
) -> CausalResult:
    """Route ``did_2x2(..., engine='bayes')`` to the Bayesian 2×2 DiD.

    The 2×2 parameterisation maps exactly: ``treat`` is the treated-group
    indicator and ``time`` is the pre/post indicator, which are precisely
    ``bayes_did``'s ``treat`` and ``post`` arguments. Cluster-robust SEs and
    analytic weights have no Bayesian analogue here, so they fail loud. Extra
    keyword arguments (priors, ``draws``/``tune``/``chains`` etc.) are forwarded
    to :func:`sp.bayes_did`.
    """
    unsupported = []
    if cluster is not None:
        unsupported.append("cluster")
    if weights is not None:
        unsupported.append("weights")
    if unsupported:
        raise ValueError(
            "engine='bayes' does not support these did_2x2 options: "
            + ", ".join(unsupported)
            + ". Drop them, or use engine='ols' / call sp.bayes_did directly."
        )
    from ..bayes import bayes_did

    return cast(
        CausalResult,
        bayes_did(
            data,
            y=y,
            treat=treat,
            post=time,
            covariates=list(covariates) if covariates else None,
            hdi_prob=1.0 - float(alpha),
            **kwargs,
        ),
    )


@records_call("did_2x2")
@accepts_aliases(_strict=True, controls="covariates")
@weight_rule("did_2x2", bad="refuse")
def did_2x2(
    data: pd.DataFrame,
    y: str,
    treat: Optional[str] = None,
    time: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    cluster: Optional[str] = None,
    robust: bool = True,
    alpha: float = 0.05,
    weights: Optional[str] = None,
    engine: str = "ols",
    vce: Optional[str] = None,
    wild_reps: int = 999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    d: Optional[str] = None,
    design: Optional[Any] = None,
    parity: Optional[Literal["r", "stata"]] = None,
    crit_dist: Optional[Literal["t", "residual"]] = None,
    **kwargs: Any,
) -> CausalResult:
    """
    Classic 2×2 Difference-in-Differences estimator.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    treat : str
        Binary treatment group indicator (0/1).
    time : str
        Binary time period indicator (0 = pre, 1 = post).
    covariates : list of str, optional
        Additional control variables.
    cluster : str, optional
        Cluster variable for cluster-robust standard errors.
    vce : str, optional
        ``"wild"`` (with ``cluster=``) replaces the ATT p-value and CI with
        the WCR wild cluster bootstrap (Cameron-Gelbach-Miller 2008) on the
        DID interaction regression — the canonical few-clusters DID
        inference (validated against Stata ``boottest`` after
        ``reg y d t dt, vce(cluster ...)``). Point estimate and cluster SE
        stand.
    wild_reps : int, default 999
        Bootstrap replications for ``vce="wild"``.
    wild_weight_type : str, default "rademacher"
        Wild weight distribution.
    seed : int, optional
        RNG seed for ``vce="wild"``.
    robust : bool, default True
        Use HC1 heteroskedasticity-robust standard errors.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    weights : str, optional
        Column name for analytical weights (e.g. population weights).
        Observations are weighted proportionally — equivalent to Stata's
        ``[aweight=...]`` or R's ``weights=`` in ``lm()``.
    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on
        ``data`` (same rows). The DID regression is fitted with the design
        weights and its covariance is the survey linearisation sandwich
        over strata, PSUs and the finite population correction (R
        ``svyglm`` on ``y ~ treat * time``, Stata ``svy: regress``), with t
        inference on the design degrees of freedom. With panel rows, the
        unit (or a coarser unit containing it) must be the design's PSU so
        that a unit's two periods fall in one PSU. Not with ``weights=``,
        ``cluster=``, ``vce=`` or ``engine='bayes'``.
        A replicate-weight design (:func:`sp.svrepdesign`) is accepted
        too: the estimator is refitted with every replicate's weights
        and the replicate variance replaces the linearisation (R
        ``svrepdesign`` / Stata ``svy brr`` / ``svy jackknife``).
    parity : {'stata', 'r'}, optional
        Critical-value convention for the p-values and confidence
        intervals; coefficients and SEs do not change. ``None`` (default)
        follows ``crit_dist``, whose default gives the same critical
        values as both programs (since 1.41). ``'stata'``
        (``regress ..., vce(cluster c)``) and ``'r'``
        (``fixest::feols(y ~ treat * time, cluster = ~c)``) use t with
        ``G - 1`` degrees of freedom when ``cluster`` is given, and the
        same ``N - K`` as the default otherwise. With ``design=`` the
        design degrees of freedom are used under every setting (Stata
        ``svy``, R ``survey``). The convention used is in
        ``model_info['conventions']``.
    crit_dist : {'t', 'residual'}, optional
        The same choice named by convention rather than by program.
        ``'t'``: t with ``G - 1`` degrees of freedom when ``cluster`` is
        given and ``N - K`` otherwise (the critical values of
        ``parity='stata'`` / ``'r'``). ``'residual'``: t with the residual
        degrees of freedom ``N - K`` in every case, also under clustering,
        which is what this function reported before 1.41 (R ``lm`` with
        ``lmtest::coeftest(vcov = vcovCL)`` does the same; the two values
        agree without ``cluster``). ``None`` (default) is ``'t'``, as
        Stata ``regress, vce(cluster)`` and fixest (since 1.41; it
        differs from ``'residual'`` only when ``cluster`` is given). The
        p-values of the full coefficient table in ``detail`` follow the
        same rule. ``design=`` uses the design degrees of freedom under
        every setting. ``'residual'`` together with ``parity=`` raises;
        any explicit value with ``engine='bayes'`` raises. See
        MIGRATION.md.
    engine : {'ols', 'bayes'}, default 'ols'
        Inference backend for the same 2×2 design. ``'ols'`` (default) is the
        frequentist OLS estimator above. ``'bayes'`` routes to
        :func:`statspai.bayes.bayes_did` (``treat`` → group, ``time`` → post),
        returning a :class:`~statspai.bayes.BayesianDIDResult` with the full
        posterior + HDI (requires the ``bayes`` extra). ``cluster`` / ``weights``
        are OLS-only and raise under ``engine='bayes'``; for full prior / sampler
        control call ``sp.bayes_did`` directly.

    Returns
    -------
    CausalResult
        Results with ATT estimate, standard errors, and diagnostics.

    References
    ----------
    Card, D. and Krueger, A. B. (1994). Minimum Wages and Employment: A
    Case Study of the Fast-Food Industry in New Jersey and Pennsylvania.
    *American Economic Review*, 84(4), 772-793.
    [@cardkrueger1994minimum]

    Angrist, J. D. and Pischke, J.-S. (2009). *Mostly Harmless
    Econometrics: An Empiricist's Companion*. Princeton University Press.
    [@angrist2009mostly]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> n = 400
    >>> d = rng.integers(0, 2, n)
    >>> t = rng.integers(0, 2, n)
    >>> y_val = 1 + 2*d + 3*t + 5*d*t + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({'y': y_val, 'd': d, 't': t})
    >>> result = sp.did_2x2(df, y='y', treat='d', time='t')
    >>> bool(abs(result.estimate - 5.0) < 1.0)
    True
    """
    if design is not None and getattr(design, "is_replicate_design", False):
        _args = dict(locals())
        from ..survey._replicate_refit import replicate_refit

        return replicate_refit(did_2x2, _args, design, function="sp.did_2x2")
    vce, cluster = cluster_from_vce(vce, cluster, function="did_2x2", native=None)
    parity = _crit.check_parity(parity, "did_2x2")
    crit_arg = _crit.check_crit_dist(
        crit_dist, parity, function="did_2x2", legacy="residual"
    )
    from ..core._param_aliases import resolve_alias

    treat = resolve_alias("treat", treat, "d", d)
    if treat is None:
        raise TypeError("did_2x2() missing required argument: 'treat' (alias 'd')")
    if time is None:
        raise TypeError("did_2x2() missing required argument: 'time'")
    robust = require_bool(robust, argument="robust")
    svy: Any = None
    if design is not None:
        from ..survey.linearization import check_design

        svy = check_design(
            design, data, function="did_2x2", weights=weights, cluster=cluster
        )
        if vce is not None or engine != "ols":
            raise MethodIncompatibility(
                "did_2x2: design= gives the survey linearisation variance; "
                "it cannot be combined with vce= or engine='bayes'.",
                recovery_hint="Drop vce= / engine=.",
            )
        data = data.assign(__svy_weight__=svy.weights, __svy_row__=np.arange(len(data)))
        weights = "__svy_weight__"
    if engine not in ("ols", "bayes"):
        raise ValueError(f"engine must be 'ols' or 'bayes'; got {engine!r}.")
    if engine == "bayes":
        if parity is not None or crit_arg is not None:
            raise MethodIncompatibility(
                "did_2x2: parity= / crit_dist= set frequentist critical "
                "values and do not apply to engine='bayes'.",
                recovery_hint="Drop parity= / crit_dist= or use engine='ols'.",
            )
        return _did2x2_bayes_engine(
            data,
            y=y,
            treat=treat,
            time=time,
            covariates=covariates,
            cluster=cluster,
            weights=weights,
            alpha=alpha,
            **kwargs,
        )
    if kwargs:
        raise TypeError(
            "did_2x2() got unexpected keyword argument(s): "
            f"{sorted(kwargs)}. Sampler/prior kwargs are only valid with "
            "engine='bayes'."
        )

    df = data.copy()

    # Drop rows the estimator cannot use before the binary-value checks below,
    # so a wiped outcome surfaces as an error instead of an ATT of exactly 0.0.
    df = _drop_unusable_rows(
        df,
        # a row with no cluster leaves the sample, as in Stata and fixest
        columns=[y, treat, time, *(covariates or []), *([cluster] if cluster else [])],
        function="did_2x2",
    )

    # Validate binary variables
    treat_vals = sorted(df[treat].dropna().unique())
    time_vals = sorted(df[time].dropna().unique())
    if len(treat_vals) != 2:
        raise MethodIncompatibility(
            f"Treatment variable '{treat}' must have exactly 2 values, "
            f"got {len(treat_vals)}: {treat_vals}",
            recovery_hint=(
                "For staggered adoption (multi-period treat), use "
                "sp.callaway_santanna or sp.sun_abraham. "
                "For multi-valued treatment, use sp.multi_treatment."
            ),
            diagnostics={"treat": treat, "n_unique_values": len(treat_vals)},
            alternative_functions=[
                "sp.callaway_santanna",
                "sp.sun_abraham",
                "sp.did_multiplegt",
            ],
        )
    if len(time_vals) != 2:
        raise MethodIncompatibility(
            f"Time variable '{time}' must have exactly 2 values, "
            f"got {len(time_vals)}: {time_vals}",
            recovery_hint=(
                "For multi-period panels, use sp.did(method='cs') "
                "(Callaway-Sant'Anna) or sp.event_study."
            ),
            diagnostics={"time": time, "n_unique_values": len(time_vals)},
            alternative_functions=[
                "sp.callaway_santanna",
                "sp.event_study",
                "sp.sun_abraham",
            ],
        )

    # Ensure 0/1 coding
    d = (df[treat] == treat_vals[1]).astype(float).values
    t = (df[time] == time_vals[1]).astype(float).values
    dt = d * t  # interaction = DID coefficient
    y_arr = df[y].values.astype(float)

    # Drop rows with NaN in outcome (and weights if provided)
    valid = np.isfinite(y_arr)
    if covariates:
        for cov in covariates:
            valid &= np.isfinite(df[cov].values.astype(float))
    if weights is not None:
        valid &= np.isfinite(df[weights].values.astype(float))
        valid &= df[weights].values.astype(float) > 0
    d, t, dt, y_arr = d[valid], t[valid], dt[valid], y_arr[valid]

    # Build design matrix: [1, D, T, D×T, covariates...]
    X_parts = [np.ones(len(y_arr)), d, t, dt]
    X_names = ["const", treat, time, f"{treat}x{time}"]

    if covariates:
        # Entering X additively is Baker et al. (2026) eq. (10). Under
        # conditional parallel trends its coefficient on D x T is NOT the
        # ATT: Caetano and Callaway (2024) show it equals a possibly
        # NON-CONVEX weighted average of covariate-specific effects
        # ATT_X, plus bias terms for functional-form misspecification.
        # It coincides with the ATT only if treatment effects are
        # constant across covariate strata — which the specification
        # implicitly assumes rather than tests, and which can flip the
        # sign when violated (§4.3).
        warnings.warn(
            "did_2x2 is entering covariates additively in a TWFE "
            "specification. Under conditional parallel trends this "
            "coefficient is a possibly non-convex weighted average of "
            "covariate-specific effects plus misspecification bias, not "
            "the ATT; it equals the ATT only if treatment effects are "
            "constant across covariate strata (Caetano and Callaway "
            "2024). For an estimator that targets the ATT under "
            "conditional parallel trends, use sp.drdid(..., "
            "covariates=[...]) (doubly robust) — the estimator Baker "
            "et al. (2026, §4.4) recommend.",
            AssumptionWarning,
            stacklevel=3,
        )
    if covariates:
        for cov in covariates:
            X_parts.append(
                df.loc[valid, cov].values.astype(float)
                if isinstance(valid, np.ndarray)
                else df[cov].values.astype(float)
            )
            X_names.append(cov)

    X = np.column_stack(X_parts)
    # A redundant covariate must not use up a residual degree of freedom.
    X, X_names, omitted = _full_rank_design(
        X, X_names, f"{treat}x{time}", function="did_2x2"
    )
    n, k = X.shape

    # --- Analytical weights (WLS) ---
    if weights is not None:
        w_raw = (
            df.loc[valid, weights].values.astype(float)
            if isinstance(valid, np.ndarray)
            else df[weights].values.astype(float)
        )
        if np.any(w_raw < 0):
            raise ValueError(f"Weights column '{weights}' contains negative values.")
        # Normalize so weights sum to n (aweight convention)
        w = w_raw * (n / w_raw.sum())
        sqrt_w = np.sqrt(w)
        # WLS: transform X and y by sqrt(w)
        Xw = X * sqrt_w[:, np.newaxis]
        yw = y_arr * sqrt_w
    else:
        w = None
        Xw = X
        yw = y_arr

    # OLS on (possibly weighted) data: β = (Xw'Xw)⁻¹ Xw'yw
    try:
        XtX_inv = np.linalg.inv(Xw.T @ Xw)
    except np.linalg.LinAlgError:
        XtX_inv = _scaled_pinv(Xw, Xw)

    beta = XtX_inv @ Xw.T @ yw
    resid = y_arr - X @ beta  # residuals in original scale

    # Variance-covariance matrix
    if cluster is not None:
        cl = (
            df.loc[valid, cluster].values
            if isinstance(valid, np.ndarray)
            else df[cluster].values
        )
        unique_cl = np.unique(cl)
        n_cl = len(unique_cl)
        meat = np.zeros((k, k))
        for c_val in unique_cl:
            idx = cl == c_val
            if w is not None:
                score = (Xw[idx] * (sqrt_w[idx] * resid[idx])[:, np.newaxis]).sum(
                    axis=0
                )
            else:
                score = (X[idx] * resid[idx, np.newaxis]).sum(axis=0)
            meat += np.outer(score, score)
        correction = (n_cl / (n_cl - 1)) * ((n - 1) / (n - k))
        vcov = correction * XtX_inv @ meat @ XtX_inv
    elif robust:
        if w is not None:
            # ⚠️ correctness fix (2026-07): the WLS score is w_i x_i e_i, so
            # the HC1 meat is Σ w_i² e_i² x_i x_i' (Stata aweight-robust /
            # R sandwich convention).  The historical w (unsquared) meat
            # produced SEs that diverged from Stata `regress ..., [aw=]
            # robust` by ~9% on dispersed weights, while the cluster branch
            # in this same function squared the score correctly.
            hc1_weights = (n / (n - k)) * (w**2 * resid**2)
        else:
            hc1_weights = (n / (n - k)) * resid**2
        meat = (X * (hc1_weights)[:, None]).T @ X
        vcov = XtX_inv @ meat @ XtX_inv
    else:
        if w is not None:
            sigma2 = np.sum(w * resid**2) / (n - k)
        else:
            sigma2 = np.sum(resid**2) / (n - k)
        vcov = sigma2 * XtX_inv

    svy_df: Optional[float] = None
    if svy is not None:
        from ..survey.linearization import design_df, design_vcov

        assert w is not None
        svy_rows = df.loc[valid, "__svy_row__"].to_numpy()
        scores = (w * resid)[:, None] * X
        vcov = XtX_inv @ design_vcov(scores, svy, svy_rows) @ XtX_inv
        svy_df = design_df(svy, svy_rows)

    se = np.sqrt(np.diag(vcov))

    # DID coefficient is the interaction term
    did_idx = X_names.index(f"{treat}x{time}")
    att = float(beta[did_idx])
    att_se = float(se[did_idx])
    t_stat = att / att_se if att_se > 0 else np.nan
    df_resid = n - k if svy_df is None else svy_df
    if (
        cluster is not None
        and svy_df is None
        and (parity is not None or _crit.resolve_crit_dist(crit_arg) == "t")
    ):
        # Stata ``regress, vce(cluster)`` and fixest both refer the
        # cluster-robust t statistic to t(G - 1), not t(N - K); the
        # default since 1.41 (crit_dist='residual' keeps t(N - K)).
        df_resid = n_cl - 1
    pvalue = float(2 * stats.t.sf(abs(t_stat), df_resid))
    t_crit = stats.t.ppf(1 - alpha / 2, df_resid)
    ci = (att - t_crit * att_se, att + t_crit * att_se)

    # --- WCR wild cluster bootstrap for the ATT (vce="wild") ----------------
    # Runs the SAME verified engine as sp.regress(vce="wild") on the DID
    # interaction design; the point estimate and cluster SE stand, while the
    # p-value / CI come from the bootstrap. This is the canonical
    # few-clusters DID inference (MacKinnon-Webb 2017), validated against
    # Stata `boottest` after `reg y d t dt, vce(cluster ...)`.
    _vce = vce.lower() if isinstance(vce, str) else None
    wild_note: Optional[str] = None
    if _vce in ("wild", "wildbootstrap", "wild_cluster", "wcr", "boottest"):
        if cluster is None:
            raise MethodIncompatibility(
                "did_2x2(vce='wild') requires cluster=... — the wild "
                "*cluster* bootstrap resamples residuals within clusters.",
                recovery_hint="Pass cluster='unit_id' (or another id).",
            )
        if weights is not None:
            raise MethodIncompatibility(
                "did_2x2(vce='wild') does not support weights=.",
                recovery_hint="Drop weights= or use cluster-robust SEs.",
            )
        from types import SimpleNamespace

        from ..inference.jackknife import wild_cluster_boot

        shim = SimpleNamespace(
            data_info={"X": X, "y": y_arr, "var_names": X_names},
            model_info={},
        )
        out = wild_cluster_boot(
            shim,
            pd.DataFrame({cluster: cl}),
            cluster=cluster,
            variable=f"{treat}x{time}",
            n_boot=wild_reps,
            weight_type=wild_weight_type,
            seed=seed,
            alpha=alpha,
        )
        pvalue = float(out["p_boot"])
        ci = (float(out["ci_boot"][0]), float(out["ci_boot"][1]))
        wild_note = (
            f"wild cluster bootstrap (Cameron-Gelbach-Miller 2008, "
            f"{wild_reps} reps, {wild_weight_type})"
        )
    elif _vce is not None:
        raise MethodIncompatibility(
            f"did_2x2 vce={vce!r} not recognised; use vce='wild' (or the "
            "cluster=/robust= parameters for analytic SEs).",
        )

    # Full coefficient table for detail
    t_stats_all = beta / se
    pvals_all = 2 * stats.t.sf(np.abs(t_stats_all), df_resid)
    detail = pd.DataFrame(
        {
            "variable": X_names,
            "coefficient": beta,
            "se": se,
            "tstat": t_stats_all,
            "pvalue": pvals_all,
        }
    )

    # R-squared (weighted if applicable)
    if w is not None:
        y_wmean: float = float(np.sum(w * y_arr) / np.sum(w))
        tss: float = float(np.sum(w * (y_arr - y_wmean) ** 2))
        rss: float = float(np.sum(w * resid**2))
    else:
        tss = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        rss = float(np.sum(resid**2))
    r_squared = 1 - rss / tss if tss > 0 else 0.0

    model_info = {
        "r_squared": float(r_squared),
        "n_treated": int(d.sum()),
        "n_control": int((1 - d).sum()),
        "n_pre": int((1 - t).sum()),
        "n_post": int(t.sum()),
        "robust_se": robust,
        "cluster": cluster,
        "weights": weights,
        "omitted": omitted,
    }
    if svy is not None:
        from ..survey.linearization import design_info

        assert svy_df is not None
        model_info["weights"] = None
        model_info["robust_se"] = None
        model_info["se_method"] = "survey_linearization"
        model_info["survey_design"] = design_info(svy, svy_df)
    if wild_note is not None:
        model_info["inference"] = wild_note
        model_info["n_boot"] = wild_reps
    model_info["conventions"] = _crit.conventions(
        parity,
        # The ATT p-value and CI come from the bootstrap under vce='wild'.
        "bootstrap" if wild_note is not None else "t",
        None if wild_note is not None else df_resid,
    )

    _result = CausalResult(
        method="Difference-in-Differences (2x2)",
        estimand="ATT",
        estimate=att,
        se=att_se,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="did_2x2",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.did.did_2x2",
            params={
                "y": y,
                "treat": treat,
                "time": time,
                "covariates": covariates,
                "cluster": cluster,
                "robust": robust,
                "alpha": alpha,
                "weights": weights,
                **({"parity": parity} if parity is not None else {}),
                **({"crit_dist": crit_arg} if crit_arg is not None else {}),
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
