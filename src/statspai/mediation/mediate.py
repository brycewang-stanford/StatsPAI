"""
Causal Mediation Analysis (Imai, Keele, Tingley 2010).

Decomposes total effect into:
- ACME (Average Causal Mediation Effect) — indirect via mediator
- ADE (Average Direct Effect) — not through mediator
- Total effect = ACME + ADE
- Proportion mediated = ACME / Total

Uses simulation-based inference (quasi-Bayesian) with bootstrap
confidence intervals.

Causal diagram:
    T → M → Y   (indirect / mediation path)
    T ------→ Y  (direct path)

Also provides :func:`mediate_interventional` for *interventional
(in)direct effects* (VanderWeele et al. 2014) — identified under weaker
assumptions than natural effects because they stochastically draw M
from its post-treatment marginal rather than fixing counterfactual
mediator values. Recommended when there are mediator-outcome
confounders affected by treatment.
"""

import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .._input_validation import check_columns
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility
from ._interactions import BoolOrList, split_terms


def _attach_mediate_provenance(
    result: CausalResult, data: pd.DataFrame, params: dict
) -> None:
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            result, function="sp.mediate", params=params, data=data, overwrite=False
        )
    except Exception:  # pragma: no cover - provenance is best effort
        pass


def _mediate_robust(
    data: pd.DataFrame,
    *,
    y: str,
    treat: str,
    mediator: str,
    covariates: Optional[List[str]],
    interaction: bool,
    mediator_model: str,
    alpha: float,
    outcome_model: str = "linear",
    treat_values: Optional[Tuple[float, float]] = None,
    weights: Optional[str] = None,
    design: Any = None,
    treat_by: Sequence[str] = (),
    mediator_by: Sequence[str] = (),
) -> CausalResult:
    """Potential-outcome mediation packaged as a ``CausalResult``."""
    fit = _po_fit(
        data,
        y=y,
        treat=treat,
        mediator=mediator,
        covariates=covariates,
        interaction=interaction,
        mediator_model=mediator_model,
        alpha=alpha,
        outcome_model=outcome_model,
        treat_values=treat_values,
        weights=weights,
        design=design,
        treat_by=treat_by,
        mediator_by=mediator_by,
    )
    res = _po_result(fit, interaction=interaction, alpha=alpha)
    if design is not None:
        from ..survey.linearization import design_info

        res.model_info["inference"] = "design"
        res.model_info["survey_design"] = design_info(design, fit["design_df"])
    return res


def _po_fit(
    data: pd.DataFrame,
    *,
    y: str,
    treat: str,
    mediator: str,
    covariates: Optional[List[str]],
    interaction: bool,
    mediator_model: str,
    alpha: float,
    outcome_model: str = "linear",
    treat_values: Optional[Tuple[float, float]] = None,
    weights: Optional[str] = None,
    design: Any = None,
    treat_by: Sequence[str] = (),
    mediator_by: Sequence[str] = (),
) -> dict:
    """Potential-outcome means, effects and their sandwich variance."""
    from ._po_means import potential_outcome_mediation
    from ._po_means_nonlinear import potential_outcome_mediation_nonlinear

    if (
        str(outcome_model).lower() == "linear"
        and treat_values is None
        and weights is None
        and design is None
        and not treat_by
        and not mediator_by
    ):
        return potential_outcome_mediation(
            data,
            y,
            treat,
            mediator,
            covariates,
            interaction=interaction,
            mediator_model=mediator_model,
            alpha=alpha,
        )
    return potential_outcome_mediation_nonlinear(
        data,
        y,
        treat,
        mediator,
        covariates,
        interaction=interaction,
        mediator_model=mediator_model,
        outcome_model=outcome_model,
        treat_values=treat_values,
        alpha=alpha,
        weights=weights,
        design=design,
        treat_by=treat_by,
        mediator_by=mediator_by,
    )


def _po_result(fit: dict, *, interaction: bool, alpha: float) -> CausalResult:
    effects = fit["effects"]
    detail = pd.concat([effects, fit["prop_mediated"]], ignore_index=True)
    nie = effects.set_index("effect").loc["NIE"]
    by_name = effects.set_index("effect")
    model_info = {
        "inference": "robust",
        "reference": "Stata mediate",
        "interaction": interaction,
        "mediator_model": fit["mediator_model"],
        "outcome_model": fit.get("outcome_model", "linear"),
        "treat_values": fit.get("treat_values", (0.0, 1.0)),
        "mediator_variance": fit.get("mediator_variance"),
        "acme": float(by_name.loc["NIE", "estimate"]),
        "ade": float(by_name.loc["NDE", "estimate"]),
        "total_effect": float(by_name.loc["TE", "estimate"]),
        "prop_mediated": float(fit["prop_mediated"]["estimate"].iloc[0]),
        "se_acme": float(by_name.loc["NIE", "se"]),
        "se_ade": float(by_name.loc["NDE", "se"]),
        "se_total": float(by_name.loc["TE", "se"]),
        "se_prop_mediated": float(fit["prop_mediated"]["se"].iloc[0]),
        "po_means": fit["po_means"],
        "vcov_po": fit["vcov_po"],
        "outcome_coef": fit["outcome_coef"],
        "outcome_se": fit["outcome_se"],
        "mediator_coef": fit["mediator_coef"],
        "mediator_se": fit["mediator_se"],
        "pvalue_method": "wald",
    }
    return CausalResult(
        method="Causal Mediation Analysis",
        estimand="NIE",
        estimate=float(nie["estimate"]),
        se=float(nie["se"]),
        pvalue=float(nie["pvalue"]),
        ci=(float(nie["ci_lower"]), float(nie["ci_upper"])),
        alpha=alpha,
        n_obs=int(fit["n_obs"]),
        detail=detail,
        model_info=model_info,
        _citation_key="mediation",
    )


def _mediate_po_bootstrap(
    data: pd.DataFrame,
    *,
    y: str,
    treat: str,
    mediator: str,
    covariates: Optional[List[str]],
    interaction: bool,
    mediator_model: str,
    outcome_model: str,
    treat_values: Optional[Tuple[float, float]],
    alpha: float,
    n_boot: int,
    seed: int,
    pvalue_method: str,
    weights: Optional[str] = None,
    treat_by: Sequence[str] = (),
    mediator_by: Sequence[str] = (),
) -> CausalResult:
    """``inference='bootstrap'`` for the potential-outcome estimator.

    Point estimates are the ``'robust'`` ones; standard errors are the
    bootstrap standard deviations, intervals are percentile intervals and
    p-values follow ``pvalue_method`` (as R ``mediation`` with
    ``boot = TRUE``).
    """
    from ._po_bootstrap import bootstrap_po_effects

    kw: Dict[str, Any] = dict(
        y=y,
        treat=treat,
        mediator=mediator,
        covariates=covariates,
        interaction=interaction,
        mediator_model=mediator_model,
        alpha=alpha,
        outcome_model=outcome_model,
        treat_values=treat_values,
        weights=weights,
        treat_by=treat_by,
        mediator_by=mediator_by,
    )
    cols = (
        [y, treat, mediator] + list(covariates or []) + ([weights] if weights else [])
    )
    boot = bootstrap_po_effects(
        data, cols, lambda d: _po_fit(d, **kw), n_boot=n_boot, seed=seed
    )
    res = _po_result(boot["full"], interaction=interaction, alpha=alpha)
    draws, names = boot["draws"], boot["names"]
    ok = np.isfinite(draws).all(axis=1)
    n_ok = int(ok.sum())
    if n_ok < max(20, n_boot // 2):
        raise ConvergenceFailure(
            f"mediate: only {n_ok} of {n_boot} bootstrap replications could "
            "be fitted.",
            recovery_hint="Use inference='robust' (sandwich standard errors), "
            "or check for a mediator / outcome that is nearly constant.",
            diagnostics={"n_boot": n_boot, "n_failed": boot["n_failed"]},
        )
    if boot["n_failed"] > 0.05 * n_boot:
        from ..exceptions import AssumptionWarning

        warnings.warn(
            AssumptionWarning(
                f"mediate: {boot['n_failed']} of {n_boot} bootstrap "
                "replications could not be fitted and were dropped; the "
                "bootstrap distribution is conditional on fitting.",
                recovery_hint="Compare with inference='robust'.",
                diagnostics={"n_failed": boot["n_failed"]},
            ),
            stacklevel=3,
        )
    d = draws[ok]
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    rows = []
    for j, name in enumerate(names):
        row = res.detail.loc[res.detail["effect"] == name].iloc[0]
        est = float(row["estimate"])
        se = float(np.std(d[:, j], ddof=1))
        if pvalue_method == "wald":
            pv = MediationAnalysis._wald_pvalue(est, se)
        else:
            pv = MediationAnalysis._boot_pvalue(d[:, j])
        lo, hi = np.percentile(d[:, j], [lo_q, hi_q])
        rows.append(
            {
                "effect": name,
                "estimate": est,
                "se": se,
                "z": est / se if se > 0 else np.nan,
                "pvalue": pv,
                "ci_lower": float(lo),
                "ci_upper": float(hi),
            }
        )
    detail = pd.DataFrame(rows)
    by = detail.set_index("effect")
    mi = dict(res.model_info)
    mi.update(
        {
            "inference": "bootstrap",
            "reference": "R mediation (boot = TRUE); point estimates as Stata mediate",
            "n_boot": n_boot,
            "n_boot_failed": int(boot["n_failed"]),
            "seed": seed,
            "pvalue_method": pvalue_method,
            "se_acme": float(by.loc["NIE", "se"]),
            "se_ade": float(by.loc["NDE", "se"]),
            "se_total": float(by.loc["TE", "se"]),
            "se_prop_mediated": float(by.loc["Prop. Mediated", "se"]),
            "boot_draws": pd.DataFrame(d, columns=names),
        }
    )
    nie = by.loc["NIE"]
    return CausalResult(
        method="Causal Mediation Analysis",
        estimand="NIE",
        estimate=float(nie["estimate"]),
        se=float(nie["se"]),
        pvalue=float(nie["pvalue"]),
        ci=(float(nie["ci_lower"]), float(nie["ci_upper"])),
        alpha=alpha,
        n_obs=res.n_obs,
        detail=detail,
        model_info=mi,
        _citation_key="mediation",
    )


def mediate(
    data: pd.DataFrame,
    y: str,
    treat: str,
    mediator: str,
    covariates: Optional[List[str]] = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    inference: str = "bootstrap",
    pvalue_method: str = "bootstrap_sign",
    seed: int = 42,
    interaction: bool = False,
    mediator_model: str = "linear",
    outcome_model: str = "linear",
    treat_values: Optional[Tuple[float, float]] = None,
    weights: Optional[str] = None,
    design: Any = None,
    treat_by_covariates: BoolOrList = False,
    mediator_by_covariates: BoolOrList = False,
) -> CausalResult:
    """
    Causal mediation analysis.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Outcome variable.
    treat : str
        Treatment variable (binary 0/1 or continuous).
    mediator : str
        Mediator variable.
    covariates : list of str, optional
        Pre-treatment covariates to control for. A text or ``category``
        column is expanded into ``name[T.level]`` indicators.
    n_boot : int, default 1000
        Number of bootstrap replications for inference.
    alpha : float, default 0.05
        Significance level.
    inference : {'bootstrap', 'delta', 'robust'}, default 'bootstrap'
        Standard-error convention. ``'bootstrap'`` keeps the simulation
        path used by R ``mediation::mediate(..., boot=TRUE)``.
        ``'delta'`` uses the closed-form Sobel/delta method for the
        linear no-interaction model and matches Stata ``paramed``.
        ``'robust'`` is the estimator of Stata 18 ``mediate``: the
        potential-outcome means ``Y(d, M(d'))`` are averaged over the sample
        and every effect is a contrast of them, with standard errors from
        the sandwich of the stacked estimating equations (outcome model,
        mediator model and the four means), so they are robust to
        heteroskedasticity and account for the covariate distribution being
        estimated. It needs a 0/1 treatment (or ``treat_values``).
        ``interaction=True``, a non-linear model and ``treat_values`` use
        this potential-outcome estimator under ``'robust'`` and under
        ``'bootstrap'``; with ``'bootstrap'`` its point estimates are
        re-computed on ``n_boot`` case resamples (standard errors are the
        bootstrap standard deviations, intervals are percentile intervals,
        as R ``mediation::mediate(boot = TRUE)``). ``'delta'`` refuses them.
        Point estimates agree with Stata to 1e-9 and the covariance of the
        model coefficients to 1e-9; the effects' standard errors agree to
        about 1e-4, which is the size of the numerical-derivative noise in
        Stata's own variance (its standard errors move by that much when a
        covariate is merely centred, ours do not).
    interaction : bool, default False
        Include the treatment-by-mediator interaction in the outcome model
        (``inference='robust'`` or ``'bootstrap'``). The natural indirect and direct
        effects then depend on the treatment level they are evaluated at,
        and ``detail`` reports all of ``NIE``, ``NDE``, ``PNIE`` (pure
        natural indirect), ``TNDE`` (total natural direct) and ``TE``.
        Stata's ``mediate`` includes the interaction by default; pass
        ``interaction=True`` to reproduce it.
    mediator_model : {'linear', 'logit', 'probit'}, default 'linear'
        Model of the mediator given treatment and covariates
        (``inference='robust'`` or ``'bootstrap'``). ``'logit'`` / ``'probit'`` need a
        0/1 mediator.
    outcome_model : {'linear', 'logit', 'probit', 'poisson'}, default 'linear'
        Model of the outcome given treatment, mediator and covariates
        (``inference='robust'`` or ``'bootstrap'``). With a non-linear model the effects
        are on the scale of the outcome's mean (a difference in
        probabilities, or in expected counts), and the mediator is
        integrated out of the potential-outcome means: a binary mediator by
        its two-point distribution, a continuous one by a normal
        distribution around its regression line with the regression's
        maximum-likelihood residual variance. The natural indirect and
        direct effects then depend on the treatment level even without the
        interaction, so all five effects are reported. Estimates and
        standard errors equal Stata 18's ``mediate`` for the pairs it
        allows; a logit outcome with a linear mediator, which Stata
        refuses, is computed by Gauss-Hermite quadrature.
    treat_values : (float, float), optional
        The two treatment levels to contrast, ``(control, treated)``, for a
        treatment that is not coded 0/1 (``inference='robust'`` or
        ``'bootstrap'``; Stata's ``continuous(numlist)``). The treatment
        enters the two models linearly.
    design : SurveyDesign, optional
        A survey design from ``sp.svydesign`` on the rows of ``data``
        (``inference='robust'`` only): the weights are the design's and the
        standard errors are the design-based linearisation of the stacked
        estimating equations (strata, PSUs, FPC), with ``t`` intervals on
        the design degrees of freedom. With PSUs and no strata the standard
        errors are Stata 18 ``mediate [pw=w], vce(cluster psu)``'s times
        ``sqrt(G / (G - 1))`` (the survey small-sample factor, which Stata's
        ``mediate`` omits;
        ``tests/reference_parity/test_mediate_design_Stata_parity.py``).
    weights : str, optional
        Column of sampling (probability) weights, Stata ``mediate [pw=]``.
        Both models are fitted by weighted (quasi-)likelihood and the
        potential-outcome means are weighted averages, so the
        potential-outcome estimator is used (as for ``interaction=True``);
        ``inference='robust'`` gives the weighted sandwich (squared
        weights in the meat), ``'bootstrap'`` resamples units with their
        weights, ``'delta'`` refuses. Estimates equal Stata 18
        ``mediate [pw=w]`` to 1e-9 on four model pairs
        (``tests/reference_parity/test_mediate_weights_Stata_parity.py``).
    pvalue_method : {'bootstrap_sign', 'wald'}, default 'bootstrap_sign'
        How each effect's p-value is computed:

        - ``'bootstrap_sign'`` (default, preserves v0.9.x behaviour):
          twice the fraction of bootstrap replications that fall on
          the side of zero opposite to the **bootstrap mean**. For
          well-behaved (symmetric) bootstrap distributions the mean
          and the point estimate coincide, but under skew this is the
          self-consistent "is the bootstrap distribution straddling
          zero?" test and is robust to skew.
        - ``'wald'``: conventional 2·(1−Φ(|θ̂/ŝe|)), using the
          reported SE. Consistent with the Wald convention used
          across the rest of the causal-inference surface
          (:func:`sp.aipw`, :func:`sp.dml`, etc.).

        ``inference='delta'`` has no bootstrap distribution, so p-values
        are reported with the Wald convention.

        ``inference='robust'`` reports Wald p-values as well.

        The matching kwarg is also accepted by
        :func:`sp.mediate_interventional`; pass the same value to
        keep reporting conventions aligned across a mediation study.
    seed : int, default 42
        Random seed for reproducibility.
    treat_by_covariates : bool or list of str, default False
        Treatment x covariate products in the outcome and the mediator model
        (``cxd`` of Stata ``cmed``): ``True`` for every covariate, or the
        names of some. Writing ``'d:x'`` in ``covariates`` is the same. The
        potential-outcome estimator is used, so the effects average over the
        covariates.
    mediator_by_covariates : bool or list of str, default False
        Mediator x covariate products in the outcome model (``cxm``), or
        ``'m:x'`` in ``covariates``.

    Returns
    -------
    CausalResult
        Contains ACME, ADE, total effect, and proportion mediated. With
        ``inference='robust'`` the headline is the natural indirect effect
        (``estimand='NIE'``), ``detail`` lists the effects and the proportion
        mediated with its delta-method standard error, and ``model_info``
        carries ``po_means`` (the four potential-outcome means),
        ``vcov_po``, ``outcome_coef`` and ``mediator_coef``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> treat = rng.binomial(1, 0.5, n)
    >>> x = rng.normal(0, 1, n)
    >>> m = 0.4 * treat + 0.3 * x + rng.normal(0, 1, n)
    >>> y = 0.5 * treat + 0.6 * m + 0.2 * x + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"treat": treat, "x": x, "m": m, "y": y})
    >>> result = sp.mediate(df, y="y", treat="treat", mediator="m",
    ...                     covariates=["x"], n_boot=100, seed=0)
    >>> result.estimand
    'ACME'
    >>> result.method
    'Causal Mediation Analysis'

    Stata 18 ``mediate (y x) (m x) (treat)``: potential-outcome means,
    treatment-mediator interaction, robust standard errors.

    >>> df["d"] = (df["treat"] > 0).astype(int)
    >>> po = sp.mediate(df, y="y", treat="d", mediator="m", covariates=["x"],
    ...                 inference="robust", interaction=True)
    >>> list(po.detail["effect"])
    ['NIE', 'NDE', 'PNIE', 'TNDE', 'TE', 'Prop. Mediated']

    References
    ----------
    imai2010general, vanderweele2014unification
    """
    by_d: List[str] = []
    by_m: List[str] = []
    if isinstance(data, pd.DataFrame):
        covariates, by_d, by_m = split_terms(
            covariates,
            treat,
            [mediator],
            treat_by_covariates,
            mediator_by_covariates,
            data.columns,
            "mediate",
        )
    if isinstance(data, pd.DataFrame) and covariates:
        # a plain text / category covariate becomes g[T.level] indicators
        # (core/_covariates.py); it used to be cast to float. ``C(g)``
        # entries keep the potential-outcome path's own coding.
        from ..core._covariates import expand_categorical_covariates
        from ..core.utils import label_columns

        plain = [c for c in covariates if isinstance(c, str) and c in data.columns]
        labels = label_columns(data, plain)
        if labels:
            data, _, info = expand_categorical_covariates(
                data, labels, function="mediate"
            )
            cols = info["columns"] if info else {}
            covariates = [n for c in covariates for n in (cols.get(c) or [c])]
            by_d = [n for c in by_d for n in (cols.get(c) or [c])]
            by_m = [n for c in by_m for n in (cols.get(c) or [c])]
    if inference not in ("bootstrap", "delta", "robust"):
        raise ValueError(
            "inference must be 'bootstrap', 'delta' or 'robust'; " f"got {inference!r}"
        )
    po_only = bool(
        interaction
        or mediator_model != "linear"
        or outcome_model != "linear"
        or treat_values is not None
        or weights is not None
        or by_d
        or by_m
    )
    if design is not None:
        from ..survey.linearization import check_design

        design = check_design(design, data, function="sp.mediate", weights=weights)
        if inference != "robust":
            raise MethodIncompatibility(
                "mediate(design=...) gives the design-based variance of the "
                "potential-outcome estimator, which needs inference='robust'.",
                recovery_hint="Pass inference='robust' with design=.",
            )
        po_only = True
    if weights is not None:
        check_columns(data, {"weights": weights}, function="sp.mediate")
    if isinstance(data, pd.DataFrame) and treat in data.columns:
        from ..core._validate import treatment_as_float

        # every path reads the treatment as numbers; say so by name here
        treatment_as_float(data[treat], function="sp.mediate")
    if inference == "bootstrap" and po_only:
        if pvalue_method not in ("bootstrap_sign", "wald"):
            raise ValueError(
                f"pvalue_method must be 'bootstrap_sign' or 'wald'; "
                f"got {pvalue_method!r}"
            )
        _result = _mediate_po_bootstrap(
            data,
            y=y,
            treat=treat,
            mediator=mediator,
            covariates=covariates,
            interaction=bool(interaction),
            mediator_model=mediator_model,
            outcome_model=outcome_model,
            treat_values=treat_values,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed,
            pvalue_method=pvalue_method,
            weights=weights,
            treat_by=by_d,
            mediator_by=by_m,
        )
        _attach_mediate_provenance(
            _result,
            data,
            {
                "y": y,
                "treat": treat,
                "mediator": mediator,
                "covariates": list(covariates) if covariates else None,
                "alpha": alpha,
                "inference": inference,
                "n_boot": n_boot,
                "seed": seed,
                "pvalue_method": pvalue_method,
                "interaction": bool(interaction),
                "mediator_model": mediator_model,
                "outcome_model": outcome_model,
                "treat_values": treat_values,
                "weights": weights,
                "treat_by_covariates": by_d,
                "mediator_by_covariates": by_m,
            },
        )
        return _result
    if inference == "delta" and po_only:
        raise MethodIncompatibility(
            "mediate: interaction=True, covariate interactions, a non-linear "
            "mediator_model or outcome_model, treat_values= and weights= are "
            "estimated from "
            "potential-outcome means, which have no closed-form delta "
            "(Sobel) variance here.",
            recovery_hint="Pass inference='robust' (sandwich) or "
            "inference='bootstrap' (the default).",
            diagnostics={
                "inference": inference,
                "interaction": interaction,
                "mediator_model": mediator_model,
                "outcome_model": outcome_model,
                "treat_values": treat_values,
                "weights": weights,
            },
        )
    if inference == "robust":
        _result = _mediate_robust(
            data,
            y=y,
            treat=treat,
            mediator=mediator,
            covariates=covariates,
            interaction=bool(interaction),
            mediator_model=mediator_model,
            outcome_model=outcome_model,
            treat_values=treat_values,
            alpha=alpha,
            weights=weights,
            design=design,
            treat_by=by_d,
            mediator_by=by_m,
        )
        _attach_mediate_provenance(
            _result,
            data,
            {
                "y": y,
                "treat": treat,
                "mediator": mediator,
                "covariates": list(covariates) if covariates else None,
                "alpha": alpha,
                "inference": inference,
                "interaction": bool(interaction),
                "mediator_model": mediator_model,
                "outcome_model": outcome_model,
                "treat_values": treat_values,
                "weights": weights,
                "treat_by_covariates": by_d,
                "mediator_by_covariates": by_m,
            },
        )
        return _result
    if pvalue_method not in ("bootstrap_sign", "wald"):
        raise ValueError(
            f"pvalue_method must be 'bootstrap_sign' or 'wald'; "
            f"got {pvalue_method!r}"
        )
    analysis = MediationAnalysis(
        data=data,
        y=y,
        treat=treat,
        mediator=mediator,
        covariates=covariates,
        n_boot=n_boot,
        alpha=alpha,
        inference=inference,
        pvalue_method=pvalue_method,
        seed=seed,
    )
    _result = analysis.fit()
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.mediate",
            params={
                "y": y,
                "treat": treat,
                "mediator": mediator,
                "covariates": list(covariates) if covariates else None,
                "n_boot": n_boot,
                "alpha": alpha,
                "inference": inference,
                "pvalue_method": pvalue_method,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


class MediationAnalysis:
    """
    Causal Mediation Analysis estimator.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> treat = rng.binomial(1, 0.5, n)
    >>> x = rng.normal(0, 1, n)
    >>> m = 0.4 * treat + 0.3 * x + rng.normal(0, 1, n)
    >>> y = 0.5 * treat + 0.6 * m + 0.2 * x + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"treat": treat, "x": x, "m": m, "y": y})
    >>> ma = sp.MediationAnalysis(df, y="y", treat="treat", mediator="m",
    ...                           covariates=["x"], n_boot=100, seed=0)
    >>> res = ma.fit()
    >>> res.estimand
    'ACME'
    >>> res.method
    'Causal Mediation Analysis'
    """

    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        treat: str,
        mediator: str,
        covariates: Optional[List[str]] = None,
        n_boot: int = 1000,
        alpha: float = 0.05,
        inference: str = "bootstrap",
        pvalue_method: str = "bootstrap_sign",
        seed: int = 42,
    ) -> None:
        if inference not in ("bootstrap", "delta"):
            raise ValueError(
                f"inference must be 'bootstrap' or 'delta'; got {inference!r}"
            )
        if pvalue_method not in ("bootstrap_sign", "wald"):
            raise ValueError(
                f"pvalue_method must be 'bootstrap_sign' or 'wald'; "
                f"got {pvalue_method!r}"
            )
        self.data = data
        self.y = y
        self.treat = treat
        self.mediator = mediator
        self.covariates = covariates or []
        self.inference = inference
        self.pvalue_method = pvalue_method
        self.n_boot = n_boot
        self.alpha = alpha
        self.seed = seed

        self._validate()

    def _validate(self) -> None:
        check_columns(
            self.data,
            {
                "y": self.y,
                "treat": self.treat,
                "mediator": self.mediator,
                "covariates": list(self.covariates),
            },
            function="sp.mediate",
        )

    def fit(self) -> CausalResult:
        """Estimate mediation effects with bootstrap inference."""
        cols = [self.y, self.treat, self.mediator] + self.covariates
        clean = self.data[cols].dropna()
        n = len(clean)

        Y = clean[self.y].values.astype(float)
        from ..core._validate import treatment_as_float

        T = treatment_as_float(clean[self.treat], function="sp.mediate")
        M = clean[self.mediator].values.astype(float)

        if self.covariates:
            X = clean[self.covariates].values.astype(float)
        else:
            X = None

        # Point estimates
        acme, ade, total = self._estimate_effects(Y, T, M, X)
        prop_mediated = acme / total if abs(total) > 1e-10 else np.nan
        ci_prop: Tuple[float, float] = (float("nan"), float("nan"))

        lo = self.alpha / 2
        hi = 1 - self.alpha / 2
        if self.inference == "delta":
            se_acme, se_ade, se_total = self._delta_standard_errors(Y, T, M, X)
            zcrit = float(stats.norm.ppf(1 - lo))
            ci_acme = (float(acme - zcrit * se_acme), float(acme + zcrit * se_acme))
            ci_ade = (float(ade - zcrit * se_ade), float(ade + zcrit * se_ade))
            ci_total = (
                float(total - zcrit * se_total),
                float(total + zcrit * se_total),
            )
            n_kept = 0
            n_failed = 0
            fail_rate = 0.0
            pvalue_method_used = "wald"
            pv_acme = self._wald_pvalue(acme, se_acme)
            pv_ade = self._wald_pvalue(ade, se_ade)
            pv_total = self._wald_pvalue(total, se_total)
        else:
            # Bootstrap inference. We collect successful draws into lists rather
            # than overwriting failed draws with the point estimate (which silently
            # shrinks SE and underestimates uncertainty). Up to ``max_retries`` per
            # failure are attempted; remaining failures are dropped, and we abort
            # the SE/CI computation if the failure rate exceeds 10%.
            rng = np.random.default_rng(self.seed)
            boot_acme: List[float] = []
            boot_ade: List[float] = []
            boot_total: List[float] = []
            n_failed = 0
            max_retries = 5

            for _b in range(self.n_boot):
                success = False
                for _retry in range(max_retries):
                    idx = rng.choice(n, size=n, replace=True)
                    Y_b, T_b, M_b = Y[idx], T[idx], M[idx]
                    X_b = X[idx] if X is not None else None
                    try:
                        a, d, t = self._estimate_effects(Y_b, T_b, M_b, X_b)
                        if not (np.isfinite(a) and np.isfinite(d) and np.isfinite(t)):
                            continue
                        boot_acme.append(a)
                        boot_ade.append(d)
                        boot_total.append(t)
                        success = True
                        break
                    except (
                        FloatingPointError,
                        RuntimeError,
                        ValueError,
                        np.linalg.LinAlgError,
                    ):  # bootstrap fit failure
                        continue
                if not success:
                    n_failed += 1

            n_kept = len(boot_acme)
            if n_kept == 0:
                raise ConvergenceFailure(
                    "Mediation bootstrap: every replicate failed to fit. "
                    "Inspect data for collinearity or insufficient variation."
                )
            fail_rate = n_failed / self.n_boot
            if fail_rate > 0.10:
                warnings.warn(
                    f"Mediation bootstrap: {n_failed}/{self.n_boot} replicates "
                    f"({fail_rate:.1%}) failed after {max_retries} retries; "
                    "standard errors based on remaining draws may be unreliable.",
                    RuntimeWarning,
                    stacklevel=3,
                )

            boot_acme_arr = np.asarray(boot_acme, dtype=float)
            boot_ade_arr = np.asarray(boot_ade, dtype=float)
            boot_total_arr = np.asarray(boot_total, dtype=float)

            # Standard errors and CIs
            se_acme = float(np.std(boot_acme_arr, ddof=1))
            se_ade = float(np.std(boot_ade_arr, ddof=1))
            se_total = float(np.std(boot_total_arr, ddof=1))

            ci_acme = (
                float(np.percentile(boot_acme_arr, lo * 100)),
                float(np.percentile(boot_acme_arr, hi * 100)),
            )
            ci_ade = (
                float(np.percentile(boot_ade_arr, lo * 100)),
                float(np.percentile(boot_ade_arr, hi * 100)),
            )
            ci_total = (
                float(np.percentile(boot_total_arr, lo * 100)),
                float(np.percentile(boot_total_arr, hi * 100)),
            )

            # P-values. Dispatch on the user's declared convention so a
            # single mediate()/mediate_interventional() study can report
            # consistent p-values regardless of which family member is used.
            pvalue_method_used = self.pvalue_method
            # Proportion mediated: percentile interval of the ratio over
            # the replications. Its distribution has heavy tails when the
            # total effect is near zero, so no standard error is reported
            # for it; the interval says what the data can.
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = boot_acme_arr / boot_total_arr
            ratios = ratios[np.isfinite(ratios)]
            if ratios.size >= 2 and np.isfinite(prop_mediated):
                ci_prop = (
                    float(np.percentile(ratios, lo * 100)),
                    float(np.percentile(ratios, hi * 100)),
                )
            pv_acme = self._pvalue(boot_acme_arr, acme, se_acme)
            pv_ade = self._pvalue(boot_ade_arr, ade, se_ade)
            pv_total = self._pvalue(boot_total_arr, total, se_total)

        # Detail table
        detail = pd.DataFrame(
            {
                "effect": [
                    "ACME (indirect)",
                    "ADE (direct)",
                    "Total Effect",
                    "Prop. Mediated",
                ],
                "estimate": [acme, ade, total, prop_mediated],
                "se": [se_acme, se_ade, se_total, np.nan],
                "ci_lower": [ci_acme[0], ci_ade[0], ci_total[0], ci_prop[0]],
                "ci_upper": [ci_acme[1], ci_ade[1], ci_total[1], ci_prop[1]],
                "pvalue": [pv_acme, pv_ade, pv_total, np.nan],
            }
        )

        model_info = {
            "acme": acme,
            "ade": ade,
            "total_effect": total,
            "prop_mediated": prop_mediated,
            "n_boot_requested": self.n_boot,
            "n_boot_successful": n_kept,
            "n_boot_failed": n_failed,
            "boot_failure_rate": fail_rate,
            "inference": self.inference,
            "se_acme": se_acme,
            "se_ade": se_ade,
            "se_total": se_total,
            "ci_acme": ci_acme,
            "ci_ade": ci_ade,
            "ci_total": ci_total,
            "ci_prop_mediated": ci_prop,
            "pvalue_method": pvalue_method_used,
        }

        return CausalResult(
            method="Causal Mediation Analysis",
            estimand="ACME",
            estimate=acme,
            se=se_acme,
            pvalue=pv_acme,
            ci=ci_acme,
            alpha=self.alpha,
            n_obs=n,
            detail=detail,
            model_info=model_info,
            _citation_key="mediation",
        )

    def _estimate_effects(
        self,
        Y: np.ndarray,
        T: np.ndarray,
        M: np.ndarray,
        X: Optional[np.ndarray],
    ) -> Tuple[float, float, float]:
        """
        Estimate ACME, ADE, and total effect using the product method
        with OLS mediator and outcome models.

        Mediator model: M = a0 + a1*T + a2'*X + e_m
        Outcome model:  Y = b0 + b1*T + b2*M + b3'*X + e_y

        ACME = a1 * b2 (indirect effect)
        ADE  = b1       (direct effect)
        Total = a1*b2 + b1
        """
        n = len(Y)

        # Build design matrices
        if X is not None:
            Z_med = np.column_stack([np.ones(n), T, X])
            Z_out = np.column_stack([np.ones(n), T, M, X])
        else:
            Z_med = np.column_stack([np.ones(n), T])
            Z_out = np.column_stack([np.ones(n), T, M])

        # Mediator model: M ~ T + X
        try:
            a = np.asarray(np.linalg.lstsq(Z_med, M, rcond=None)[0], dtype=float)
        except np.linalg.LinAlgError:
            a = np.zeros(Z_med.shape[1], dtype=float)
        a1 = a[1]  # coefficient on T

        # Outcome model: Y ~ T + M + X
        try:
            b = np.asarray(np.linalg.lstsq(Z_out, Y, rcond=None)[0], dtype=float)
        except np.linalg.LinAlgError:
            b = np.zeros(Z_out.shape[1], dtype=float)
        b1 = b[1]  # direct effect (T coefficient)
        b2 = b[2]  # mediator coefficient

        acme = a1 * b2  # indirect effect
        ade = b1  # direct effect
        total = acme + ade

        return float(acme), float(ade), float(total)

    def _delta_standard_errors(
        self,
        Y: np.ndarray,
        T: np.ndarray,
        M: np.ndarray,
        X: Optional[np.ndarray],
    ) -> Tuple[float, float, float]:
        """
        Sobel/delta SEs for the linear no-interaction mediation model.

        This is the convention reported by Stata ``paramed`` for the
        linear/linear ``nointer`` specification. Cross-equation covariance
        between the mediator-model treatment coefficient and outcome-model
        coefficients is ignored, matching the standard product-of-coefficients
        delta method.
        """
        n = len(Y)
        if X is not None:
            Z_med = np.column_stack([np.ones(n), T, X])
            Z_out = np.column_stack([np.ones(n), T, M, X])
        else:
            Z_med = np.column_stack([np.ones(n), T])
            Z_out = np.column_stack([np.ones(n), T, M])

        a, cov_a = self._ols_with_cov(Z_med, M)
        b, cov_b = self._ols_with_cov(Z_out, Y)
        a1 = a[1]
        b2 = b[2]

        var_acme = b2**2 * cov_a[1, 1] + a1**2 * cov_b[2, 2]
        var_ade = cov_b[1, 1]
        var_total = var_acme + cov_b[1, 1] + 2 * a1 * cov_b[1, 2]

        return (
            float(np.sqrt(max(var_acme, 0.0))),
            float(np.sqrt(max(var_ade, 0.0))),
            float(np.sqrt(max(var_total, 0.0))),
        )

    @staticmethod
    def _ols_with_cov(
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(np.linalg.lstsq(X, y, rcond=None)[0], dtype=float)
        resid = y - X @ beta
        df_resid = len(y) - X.shape[1]
        if df_resid <= 0:
            raise DataInsufficient("Not enough residual degrees of freedom")
        xtx_inv = np.linalg.pinv(X.T @ X)
        sigma2 = float(resid @ resid / df_resid)
        return beta, np.asarray(sigma2 * xtx_inv, dtype=float)

    def _pvalue(
        self,
        boot_samples: np.ndarray,
        point: float,
        se: float,
    ) -> float:
        """Per-effect p-value using the convention declared by self.pvalue_method."""
        if self.pvalue_method == "wald":
            return self._wald_pvalue(point, se)
        return self._boot_pvalue(boot_samples)

    @staticmethod
    def _wald_pvalue(point: float, se: float) -> float:
        if se and se > 0 and np.isfinite(point):
            z = point / se
            return float(2 * stats.norm.sf(abs(z)))
        return float("nan")

    @staticmethod
    def _boot_pvalue(boot_samples: np.ndarray) -> float:
        """Two-sided bootstrap-CI-inversion p-value."""
        n = len(boot_samples)
        # Proportion of bootstrap samples with sign opposite to point estimate
        mean = np.mean(boot_samples)
        if mean >= 0:
            p = 2 * np.mean(boot_samples <= 0)
        else:
            p = 2 * np.mean(boot_samples >= 0)
        return float(np.clip(p, 1 / n, 1.0))


# Citation
CausalResult._CITATIONS["mediation"] = (
    "@article{imai2010general,\n"
    "  title={A General Approach to Causal Mediation Analysis},\n"
    "  author={Imai, Kosuke and Keele, Luke and Tingley, Dustin},\n"
    "  journal={Psychological Methods},\n"
    "  volume={15},\n"
    "  number={4},\n"
    "  pages={309--334},\n"
    "  year={2010},\n"
    "  publisher={American Psychological Association}\n"
    "}"
)


@_expands_categorical("covariates", "tv_confounders")
def mediate_interventional(
    data: pd.DataFrame,
    y: str,
    treat: str,
    mediator: str,
    covariates: Optional[List[str]] = None,
    tv_confounders: Optional[List[str]] = None,
    n_mc: Optional[int] = 500,
    n_boot: int = 500,
    alpha: float = 0.05,
    pvalue_method: str = "bootstrap_sign",
    seed: int = 42,
    interaction: bool = False,
    confounder_models: Union[str, Mapping[str, str], None] = None,
    mediator_model: str = "linear",
) -> CausalResult:
    """
    Interventional (in)direct effects (VanderWeele, Vansteelandt,
    Robins 2014).

    Decomposes the total effect into:

    * **IIE** (Interventional Indirect Effect): E[Y(1, G_{M|1})] -
      E[Y(1, G_{M|0})], i.e. the effect of shifting M's
      *post-treatment distribution* from its D=0 draw to its D=1 draw,
      while holding D fixed at 1.
    * **IDE** (Interventional Direct Effect): E[Y(1, G_{M|0})] -
      E[Y(0, G_{M|0})].
    * **Total** = IIE + IDE = E[Y(1, G_{M|1})] - E[Y(0, G_{M|0})].

    Here :math:`G_{M|d}` is the random draw from the marginal
    distribution of :math:`M` under treatment :math:`D = d` (integrated
    over covariates).

    Interventional effects are identified under the standard mediation
    assumptions **minus** the cross-world independence requirement —
    which makes them valid even when there are **treatment-induced
    mediator-outcome confounders** (``tv_confounders``). Natural effects
    are not generally identified in that case.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    treat : str
        Binary treatment (0/1).
    mediator : str
        Mediator variable.
    covariates : list of str, optional
        Baseline (pre-treatment) covariates.
    tv_confounders : list of str, optional
        Treatment-induced mediator-outcome confounders (variables
        affected by D that confound the M-Y relationship). These enter
        the outcome model but **not** the M-marginalization; each is
        modelled linearly on ``[1, D, covariates]`` and integrated over
        its law under the intervened treatment, so the D -> L -> Y path
        is part of the direct effect.
    n_mc : int or None, default 500
        Monte Carlo draws of M for the stochastic intervention. ``None``
        computes the means exactly (the outcome model is linear in the
        mediator and the confounders, so their conditional means suffice),
        as do the last three options; ``n_mc`` then plays no role.
    n_boot : int, default 500
        Nonparametric bootstrap replications.
    alpha : float, default 0.05
        Significance level.
    pvalue_method : {'bootstrap_sign', 'wald'}, default 'bootstrap_sign'
        How the per-effect p-value is computed:

        - ``'bootstrap_sign'`` (default, matches :func:`sp.mediate`):
          the bootstrap-CI-inversion p-value, i.e. twice the fraction
          of bootstrap replications on the opposite side of zero
          from the point estimate. Respects skewed bootstrap
          distributions.
        - ``'wald'``: the conventional 2*(1-Φ(|θ̂/ŝe|)) p-value,
          using the bootstrap SE. Consistent with the Wald
          pvalue convention used across the rest of StatsPAI's
          causal-inference surface (e.g. ``sp.aipw``, ``sp.dml``).
    seed : int, default 42
        Random seed.
    interaction : bool, default False
        Include the treatment x mediator product in the outcome model, as
        Stata ``cmed`` does by default.
    confounder_models : str or dict, optional
        Model of each treatment-induced confounder given treatment and
        covariates: ``'linear'`` (default), ``'logit'``, ``'poisson'`` or
        ``'ologit'``, one for all or ``{'l1': 'logit'}``.
    mediator_model : {'linear', 'logit', 'poisson', 'ologit'}, default 'linear'
        Model of the mediator given treatment and covariates.

    Returns
    -------
    CausalResult
        ``estimate`` is IIE; full decomposition lives in ``detail``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> treat = rng.binomial(1, 0.5, n)
    >>> x = rng.normal(0, 1, n)
    >>> m = 0.4 * treat + 0.3 * x + rng.normal(0, 1, n)
    >>> y = 0.5 * treat + 0.6 * m + 0.2 * x + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({"treat": treat, "x": x, "m": m, "y": y})
    >>> res = sp.mediate_interventional(
    ...     df, y="y", treat="treat", mediator="m", covariates=["x"],
    ...     n_mc=100, n_boot=100, seed=0,
    ... )
    >>> res.estimand
    'IIE'
    >>> res.method
    'Interventional Mediation Analysis'
    >>> len(res.detail["effect"])     # IIE, IDE, Total
    3

    Notes
    -----
    **Linear outcome model assumption.** The outcome regression is OLS,
    Y ~ D + M (+ D x M) + X_base + X_tv.
    This permits the Monte-Carlo integration to collapse analytically
    via the linearity of OLS predictions in the treatment-induced
    confounder block (X_tv), giving an O(n_mc + n) cost instead of
    O(n × n_mc). Non-linear outcome models (gradient boosting, neural
    nets, etc.) would break this vectorisation and are not currently
    supported; ``sp.mediate_mr(post_confounders=...)`` takes learners.

    With ``interaction=True`` and linear models the estimates equal Stata
    ``cmed linear y m l d = c`` (regression with residuals); with a logit
    confounder model they are the limit of ``cmed simulate`` as its number
    of simulations grows
    (``tests/reference_parity/test_mediation_cmed_parity.py``).

    References
    ----------
    VanderWeele, T.J., Vansteelandt, S. and Robins, J.M. (2014).
    "Effect decomposition in the presence of an exposure-induced
    mediator-outcome confounder." *Epidemiology*, 25(2), 300-306.
    [@vanderweele2014effect]
    """
    if pvalue_method not in ("bootstrap_sign", "wald"):
        raise ValueError(
            f"pvalue_method must be 'bootstrap_sign' or 'wald'; "
            f"got '{pvalue_method}'"
        )
    covariates = list(covariates or [])
    tv_confounders = list(tv_confounders or [])
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "mediator": mediator,
            "covariates": covariates,
            "tv_confounders": tv_confounders,
        },
        function="sp.mediate_interventional",
    )
    cols = [y, treat, mediator] + covariates + tv_confounders
    df = data[cols].dropna().reset_index(drop=True)
    n = len(df)

    Y = df[y].values.astype(float)
    D = df[treat].values.astype(float)
    M = df[mediator].values.astype(float)

    if not set(np.unique(D)).issubset({0, 1}):
        raise ValueError("treat must be binary (0/1).")

    X_base = df[covariates].values.astype(float) if covariates else np.zeros((n, 0))
    X_tv = (
        df[tv_confounders].values.astype(float) if tv_confounders else np.zeros((n, 0))
    )

    def _compute(
        Y_: np.ndarray,
        D_: np.ndarray,
        M_: np.ndarray,
        Xb_: np.ndarray,
        Xtv_: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[float, float, float]:
        n_ = len(Y_)
        p_base = Xb_.shape[1]
        p_tv = Xtv_.shape[1]

        # Outcome model: Y ~ [1, D, M, X_base, X_tv]
        design_y = np.column_stack([np.ones(n_), D_, M_, Xb_, Xtv_])
        beta_y, *_ = np.linalg.lstsq(design_y, Y_, rcond=None)
        b0, bD, bM = float(beta_y[0]), float(beta_y[1]), float(beta_y[2])
        b_base = beta_y[3 : 3 + p_base]
        b_tv = beta_y[3 + p_base : 3 + p_base + p_tv]

        # Mediator model: Gaussian M ~ [1, D, X_base]
        design_m = np.column_stack([np.ones(n_), D_, Xb_])
        beta_m, *_ = np.linalg.lstsq(design_m, M_, rcond=None)
        resid_m = M_ - design_m @ beta_m
        sigma_m = float(np.std(resid_m, ddof=max(1, design_m.shape[1])))
        sigma_m = max(sigma_m, 1e-6)

        # μ_M(d, x_base) = α + δ*d + β' x_base
        alpha_m, delta_m = float(beta_m[0]), float(beta_m[1])
        beta_m_base = beta_m[2 : 2 + p_base]

        # MC pool: each j is a (x_base_j, m_d1_j, m_d0_j) triple.
        # x_base drawn from the empirical marginal; m drawn from the
        # conditional Gaussian given D=d and that x_base row.
        sample_idx = rng.integers(0, n_, size=n_mc)
        Xb_pool = Xb_[sample_idx]  # (n_mc, p_base)
        eps = rng.standard_normal(n_mc)
        base_effect_m = Xb_pool @ beta_m_base  # (n_mc,)
        draws_d1 = alpha_m + delta_m * 1.0 + base_effect_m + sigma_m * eps
        draws_d0 = alpha_m + delta_m * 0.0 + base_effect_m + sigma_m * eps

        # Treatment-induced confounders L are drawn from their law under
        # the *intervened* treatment, P(L | D = d, X_base) (VanderWeele,
        # Vansteelandt & Robins 2014). Y is linear in L, so only the
        # conditional mean of each L enters: fit L ~ [1, D, X_base] and
        # evaluate it at D = d over the same X_base pool. Before 1.29 this
        # used the observed marginal mean of L for both arms, which
        # deleted the D -> L -> Y path from the direct effect (and the
        # total) whenever tv_confounders were supplied.
        design_l = np.column_stack([np.ones(n_), D_, Xb_])
        if p_tv:
            gam, *_ = np.linalg.lstsq(design_l, Xtv_, rcond=None)  # (2+p_base, p_tv)
            gam = gam.reshape(design_l.shape[1], p_tv)

            def _tv_contrib(d_val: float) -> float:
                l_pred = gam[0] + d_val * gam[1] + Xb_pool @ gam[2 : 2 + p_base]
                return float(np.mean(l_pred @ b_tv))

        else:

            def _tv_contrib(d_val: float) -> float:
                return 0.0

        base_mean_pool = Xb_pool @ b_base  # (n_mc,)

        def _EY(d_val: float, m_draws: np.ndarray) -> float:
            # b0 + bD*d + bM*m + b_base·x_base + b_tv·E[L | d, x_base]
            inner = b0 + bD * d_val + bM * m_draws + base_mean_pool
            return float(np.mean(inner)) + _tv_contrib(d_val)

        EY_11 = _EY(1.0, draws_d1)
        EY_10 = _EY(1.0, draws_d0)
        EY_00 = _EY(0.0, draws_d0)

        iie = EY_11 - EY_10
        ide = EY_10 - EY_00
        total = EY_11 - EY_00
        return float(iie), float(ide), float(total)

    exact = (
        n_mc is None
        or interaction
        or confounder_models is not None
        or mediator_model != "linear"
    )
    compute: Callable[..., Tuple[float, float, float]] = _compute
    l_families: List[str] = ["linear"] * len(tv_confounders)
    if exact:
        from . import _densities as dens
        from . import _interventional as itv

        m_family = dens.check_family(
            M, mediator_model, mediator, "mediate_interventional"
        )
        l_families = itv.families(confounder_models, tv_confounders, X_tv)
        compute = itv.exact_effects(bool(interaction), m_family, l_families)

    rng = np.random.default_rng(seed)
    iie_hat, ide_hat, total_hat = compute(Y, D, M, X_base, X_tv, rng)

    # Bootstrap — failures leave NaN and are reported rather than silently
    # substituted with the point estimate (which would shrink SE).
    boot_iie = np.full(n_boot, np.nan)
    boot_ide = np.full(n_boot, np.nan)
    boot_total = np.full(n_boot, np.nan)
    n_failed = 0
    first_err: Optional[str] = None
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            a, d, t = compute(Y[idx], D[idx], M[idx], X_base[idx], X_tv[idx], rng)
            boot_iie[b], boot_ide[b], boot_total[b] = a, d, t
        except Exception as e:
            n_failed += 1
            if first_err is None:
                first_err = f"{type(e).__name__}: {e}"

    n_success = n_boot - n_failed
    if n_success < 2:
        raise RuntimeError(
            f"Interventional mediation bootstrap failed on {n_failed}/{n_boot} "
            f"replications (only {n_success} succeeded; need ≥2 for SE). "
            f"First error: {first_err}."
        )
    if n_failed > 0:
        frac = n_failed / n_boot
        warnings.warn(
            f"Interventional mediation: {n_failed}/{n_boot} bootstrap "
            f"replications failed ({frac:.1%}). SE/CI computed over "
            f"{n_success} successes. First error: {first_err}.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _ci_pv(
        boot: np.ndarray,
        point: float,
    ) -> Tuple[float, Tuple[float, float], float]:
        se = float(np.nanstd(boot, ddof=1))
        lo = float(np.nanpercentile(boot, 100 * alpha / 2))
        hi = float(np.nanpercentile(boot, 100 * (1 - alpha / 2)))
        boot_clean = boot[~np.isnan(boot)]
        if len(boot_clean) == 0:
            return se, (lo, hi), float("nan")

        if pvalue_method == "wald":
            # Conventional Wald p-value: 2 * (1 - Φ(|θ̂/ŝe|)).
            # Consistent with sp.aipw / sp.dml family.
            if se > 0:
                z = point / se
                p = float(2 * stats.norm.sf(abs(z)))
            else:
                p = float("nan")
            return se, (lo, hi), p

        # 'bootstrap_sign' (default): bootstrap CI-inversion p-value.
        if point >= 0:
            p = 2 * float(np.mean(boot_clean <= 0))
        else:
            p = 2 * float(np.mean(boot_clean >= 0))
        p = float(np.clip(p, 1 / max(len(boot_clean), 1), 1.0))
        return se, (lo, hi), p

    se_i, ci_i, pv_i = _ci_pv(boot_iie, iie_hat)
    se_d, ci_d, pv_d = _ci_pv(boot_ide, ide_hat)
    se_t, ci_t, pv_t = _ci_pv(boot_total, total_hat)

    detail = pd.DataFrame(
        {
            "effect": [
                "IIE (interventional indirect)",
                "IDE (interventional direct)",
                "Total",
            ],
            "estimate": [iie_hat, ide_hat, total_hat],
            "se": [se_i, se_d, se_t],
            "ci_lower": [ci_i[0], ci_d[0], ci_t[0]],
            "ci_upper": [ci_i[1], ci_d[1], ci_t[1]],
            "pvalue": [pv_i, pv_d, pv_t],
        }
    )

    model_info = {
        "estimator": "Interventional (in)direct effects",
        "iie": iie_hat,
        "ide": ide_hat,
        "total_effect": total_hat,
        "n_boot": n_boot,
        "n_boot_failed": n_failed,
        "n_boot_success": n_success,
        "n_mc": None if exact else n_mc,
        "interaction": bool(interaction),
        "mediator_model": mediator_model,
        "confounder_models": dict(zip(tv_confounders, l_families)),
        "pvalue_method": pvalue_method,
        "tv_confounders": tv_confounders,
        "covariates": covariates,
    }
    if n_failed > 0:
        model_info["first_bootstrap_error"] = first_err

    _result = CausalResult(
        method="Interventional Mediation Analysis",
        estimand="IIE",
        estimate=iie_hat,
        se=se_i,
        pvalue=pv_i,
        ci=ci_i,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="mediation_interventional",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.mediate_interventional",
            params={
                "y": y,
                "treat": treat,
                "mediator": mediator,
                "covariates": list(covariates) if covariates else None,
                "tv_confounders": list(tv_confounders) if tv_confounders else None,
                "n_mc": n_mc,
                "n_boot": n_boot,
                "alpha": alpha,
                "pvalue_method": pvalue_method,
                "seed": seed,
                "interaction": bool(interaction),
                "confounder_models": confounder_models,
                "mediator_model": mediator_model,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


CausalResult._CITATIONS["mediation_interventional"] = (
    "@article{vanderweele2014effect,\n"
    "  title={Effect Decomposition in the Presence of an "
    "Exposure-Induced Mediator-Outcome Confounder},\n"
    "  author={VanderWeele, Tyler J. and Vansteelandt, Stijn and "
    "Robins, James M.},\n"
    "  journal={Epidemiology},\n"
    "  volume={25},\n"
    "  number={2},\n"
    "  pages={300--306},\n"
    "  year={2014}\n"
    "}"
)
