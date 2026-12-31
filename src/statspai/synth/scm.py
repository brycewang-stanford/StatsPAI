"""
Synthetic Control Method — Unified Entry Point.

Provides ``synth()`` as a single dispatcher for 20 SCM variants:

* **classic** �� Abadie, Diamond & Hainmueller (2010)
* **penalized / ridge** — Ridge-penalised SCM
* **demeaned / detrended** — Ferman & Pinto (2021)
* **unconstrained / elastic_net** — Doudchenko & Imbens (2016)
* **augmented / ascm** — Ben-Michael, Feller & Rothstein (2021)
* **sdid** — Arkhangelsky, Athey, Hirshberg, Imbens & Wager (2021)
* **factor / gsynth** — Xu (2017)
* **staggered** — Ben-Michael, Feller & Rothstein (2022)
* **mc / matrix_completion** — Athey, Bayati et al. (2021)
* **discos / distributional** — Gunsilius (2023)
* **multi_outcome** — Sun (2023)
* **scpi / prediction_interval** — Cattaneo, Feng & Titiunik (2021)
* **bayesian** — Bayesian SCM with MCMC posterior (Vives & Martinez 2024)
* **bsts / causal_impact** — Bayesian Structural Time Series (Brodersen et al. 2015)
* **penscm / abadie_lhour** — Penalized SCM (Abadie & L'Hour 2021)
* **fdid / forward_did** — Forward DID (Li 2024)
* **rcm / hcw** — regression control method (Hsiao, Ching & Wan 2012)
* **cluster** — Cluster SCM (Rho et al. 2025, arXiv:2503.21629)
* **sparse / lasso** — Sparse SCM (Amjad, Shah & Shen 2018)
* **kernel** — Kernel-based nonlinear SCM
* **kernel_ridge** — Kernel ridge regression SCM

Inference can be switched independently via ``inference=``:

* **placebo** (default) ��� in-space permutation
* **conformal** — Chernozhukov, Wüthrich & Zhu (2021)
* **bootstrap / jackknife** — for SDID
* **bayesian posterior** — MCMC credible intervals
* **bsts posterior** — Kalman-based uncertainty
"""

import functools
import json
import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import MissingPolicy, checks_input
from ..core.results import CausalResult
from ..exceptions import (
    AssumptionWarning,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)


def _require_dataframe(value: Any, name: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise MethodIncompatibility(
            f"`{name}` must be a pandas DataFrame.",
            diagnostics={name: value.__class__.__name__},
        )
    return value


def _require_column_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise MethodIncompatibility(
            f"`{name}` must be a non-empty column name.",
            diagnostics={name: repr(value)},
        )
    return value


def _validate_custom_v(custom_v: Any, v_method: str) -> Optional[np.ndarray]:
    """Check ``custom_v`` (Stata ``customV()``); the length is checked at fit."""
    if custom_v is None:
        return None
    if v_method in ("nested", "equal"):
        raise MethodIncompatibility(
            f"synth(custom_v=) fixes V, so it cannot be combined with "
            f"v_method={v_method!r}.",
            recovery_hint="Leave v_method='auto' (or 'regression') with custom_v=.",
            diagnostics={"v_method": v_method},
        )
    try:
        v = np.asarray(custom_v, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            "synth(custom_v=) must be a sequence of numbers."
        ) from exc
    if v.size == 0 or not np.all(np.isfinite(v)) or np.any(v < 0) or v.sum() <= 0:
        raise MethodIncompatibility(
            "synth(custom_v=) needs finite, non-negative weights, not all zero.",
            diagnostics={"custom_v": v.tolist()},
        )
    return v


def _require_string_option(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise MethodIncompatibility(
            f"`{name}` must be a string option.",
            diagnostics={name: repr(value)},
        )
    out = value.lower().strip()
    if not out:
        raise MethodIncompatibility(
            f"`{name}` must be a non-empty string option.",
            diagnostics={name: repr(value)},
        )
    return out


def _require_open_unit_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"`{name}` must be a number in (0, 1).",
            diagnostics={name: repr(value)},
        )
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be a number in (0, 1).",
            diagnostics={name: repr(value)},
        ) from exc
    if not np.isfinite(out) or not 0.0 < out < 1.0:
        raise MethodIncompatibility(
            f"`{name}` must be in (0, 1).",
            diagnostics={name: out},
        )
    return out


def _require_nonnegative_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"`{name}` must be a non-negative finite number.",
            diagnostics={name: repr(value)},
        )
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be a non-negative finite number.",
            diagnostics={name: repr(value)},
        ) from exc
    if not np.isfinite(out) or out < 0.0:
        raise MethodIncompatibility(
            f"`{name}` must be a non-negative finite number.",
            diagnostics={name: out},
        )
    return out


def _require_int_at_least(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        )
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        ) from exc
    if out != value or out < minimum:
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        )
    return out


def _coerce_column_list(
    columns: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> List[str]:
    if isinstance(columns, str):
        out = [columns]
    else:
        try:
            out = list(columns)
        except TypeError as exc:
            raise MethodIncompatibility(
                f"`{name}` must be a column name or list of column names.",
                diagnostics={name: repr(columns)},
            ) from exc
    if not allow_empty and not out:
        raise MethodIncompatibility(
            f"`{name}` must contain at least one column name.",
            diagnostics={name: out},
        )
    bad = [c for c in out if not isinstance(c, str) or not c]
    if bad:
        raise MethodIncompatibility(
            f"`{name}` must contain only non-empty string column names.",
            diagnostics={name: out, "invalid_columns": bad},
        )
    return out


def _resolve_n_jobs(value: Any) -> int:
    """Validate ``n_jobs``: a positive integer, or ``-1`` for every CPU."""
    if value is None:
        return 1
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or (value < 1 and value != -1)
    ):
        raise MethodIncompatibility(
            "n_jobs must be a positive integer or -1 (all CPUs).",
            diagnostics={"n_jobs": repr(value)},
        )
    if value == -1:
        return max(1, os.cpu_count() or 1)
    return int(value)


def _coerce_optional_column_list(columns: Any, name: str) -> Optional[List[str]]:
    if columns is None:
        return None
    return _coerce_column_list(columns, name, allow_empty=True)


@accepts_aliases(treat="treatment", _strict=True, id="unit")
@checks_input("synth", outcome=("outcome", "y"))
def synth(
    data: pd.DataFrame,
    outcome: Optional[str] = None,
    unit: Optional[str] = None,
    time: Optional[str] = None,
    treated_unit: Any = None,
    treatment_time: Any = None,
    method: str = "classic",
    covariates: Optional[List[str]] = None,
    penalization: float = 0.0,
    placebo: bool = True,
    alpha: float = 0.05,
    inference: Optional[str] = None,
    treatment: Optional[str] = None,
    y: Optional[str] = None,
    *,
    missing: MissingPolicy = "drop",
    bias_correct: Optional[Literal["ols", "ridge"]] = None,
    **kwargs: Any,
) -> CausalResult:
    """Public ``sp.synth`` entry point — see ``_dispatch_synth_impl`` for
    the full docstring on methods and parameters.

    Thin wrapper around the multi-branch dispatcher that attaches a
    :class:`Provenance` record to the returned result so downstream
    ``replication_pack`` / Quarto appendix / table footers can pick up
    the call (function name, args, data hash) without each individual
    SCM backend having to opt in. The 20-method dispatcher itself
    lives in :func:`_dispatch_synth_impl`.

    Only ``missing`` and ``bias_correct`` are described here; the other
    parameters are described in the dispatcher's docstring.

    Parameters
    ----------
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    bias_correct : {None, 'ols', 'ridge'}, default None
        Bias correction for inexact matching on the predictors
        [@abadie2021penalized], for ``method='classic'`` (and
        ``'penalized'``). A regression of each period's outcome on the
        predictors, fitted on the donors, predicts the part of the gap that
        comes from the difference between the treated unit's predictors and
        the synthetic control's, and that part is removed. ``'ols'`` is the
        default of ``bcorrect()`` in Stata's ``allsynth``. ``'ridge'`` is for
        many predictors or few donors: a ridge regression whose penalty
        minimises the leave-one-donor-out error (``bias_penalty=`` sets it;
        predictors are standardised and the objective is ``mean(e**2) +
        bias_penalty * sum(b**2)``; ``allsynth`` draws random folds for each
        period instead). ``allsynth``'s ``posonly`` is not offered: a unique
        synthetic control has at most one donor more than predictors, so that
        regression has no degrees of freedom left.

        The estimate, gap table, placebo distribution, p-value and interval
        are then the corrected ones; the others are in
        ``model_info['uncorrected']``. For the placebos the regression is
        refitted without the placebo unit; ``bias_placebo='donors'`` keeps
        the treated unit's regression instead, as Stata does.

        .. versionadded:: 1.53.0

    References
    ----------
    [@abadie2021penalized]

    Abadie, A., Diamond, A. and Hainmueller, J. (2010). Synthetic control
    methods for comparative case studies. *Journal of the American
    Statistical Association*. [@abadie2010synthetic]

    Examples
    --------
    Classic Abadie-Diamond-Hainmueller SCM on the bundled Proposition 99
    panel (39 states x 31 years):

    >>> import statspai as sp
    >>> df = sp.california_prop99()
    >>> result = sp.synth(df, outcome='packspercapita', unit='state',
    ...                   time='year', treated_unit='California',
    ...                   treatment_time=1989, method='classic')
    >>> round(result.estimate, 1)  # post-1989 ATT, packs per capita
    -18.2

    Switch estimator via ``method=`` (same call signature):

    >>> result = sp.synth(df, outcome='packspercapita', unit='state',
    ...                   time='year', treated_unit='California',
    ...                   treatment_time=1989, method='sdid')

    To fit several SCM variants at once and get a recommendation, use
    :func:`sp.synth_compare` with the same arguments.
    """
    from ..core._param_aliases import resolve_alias

    outcome = resolve_alias("outcome", outcome, "y", y)
    if outcome is None:
        raise TypeError("synth() missing required argument: 'outcome' (alias 'y')")
    if unit is None or time is None:
        raise TypeError("synth() missing required arguments: 'unit' and 'time'")
    from ._panel_checks import screen_synth_panel

    # inf / a missing treated outcome is refused; donors with missing
    # outcomes are dropped with a warning (or refused / kept, by method)
    fit_data, panel_record = screen_synth_panel(
        data,
        outcome=outcome,
        unit=unit,
        time=time,
        treated_unit=treated_unit,
        method=method,
        inference=inference,
    )
    if bias_correct is not None:
        kwargs["bias_correct"] = bias_correct
    _result = _dispatch_synth_impl(
        data=fit_data,
        outcome=outcome,
        unit=unit,
        time=time,
        treated_unit=treated_unit,
        treatment_time=treatment_time,
        method=method,
        covariates=covariates,
        penalization=penalization,
        placebo=placebo,
        alpha=alpha,
        inference=inference,
        treatment=treatment,
        **kwargs,
    )
    if panel_record and isinstance(getattr(_result, "model_info", None), dict):
        _result.model_info.update(panel_record)
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.synth",
            params={
                "outcome": outcome,
                "unit": unit,
                "time": time,
                "treated_unit": treated_unit,
                "treatment_time": treatment_time,
                "method": method,
                "covariates": covariates,
                "penalization": penalization,
                "placebo": placebo,
                "alpha": alpha,
                "inference": inference,
                "treatment": treatment,
                "bias_correct": bias_correct,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k
                    in (
                        "n_factors",
                        "outcomes",
                        "v_method",
                        "se_method",
                        "se_type",
                        "weights",
                        "l2_penalty",
                    )
                },
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover — provenance must never break fit
        pass
    return _result


def _dispatch_synth_impl(
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    treated_unit: Any = None,
    treatment_time: Any = None,
    method: str = "classic",
    covariates: Optional[List[str]] = None,
    penalization: float = 0.0,
    placebo: bool = True,
    alpha: float = 0.05,
    inference: Optional[str] = None,
    treatment: Optional[str] = None,
    **kwargs: Any,
) -> CausalResult:
    """
    Unified Synthetic Control estimator with multiple method variants.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format panel data.
    outcome : str
        Outcome variable name.
    unit : str
        Unit identifier column.
    time : str
        Time period column.
    treated_unit : any, optional
        Identifier of the treated unit. Required for all methods
        except ``'staggered'``.
    treatment_time : any, optional
        First treatment period (inclusive). Required for all methods
        except ``'staggered'``.
    method : str, default 'classic'
        SCM variant:

        * ``'classic'`` — Standard SCM (Abadie et al. 2010).
        * ``'penalized'`` / ``'ridge'`` — SCM with ridge penalty
          ``penalization * ||w||^2`` in squared units of the matched
          outcomes. With ``penalization=0`` the default is used: 0.01 times
          the variance of the donors' pre-treatment outcomes around their
          means (0.01 when covariates are matched on, which are rescaled).
        * ``'demeaned'`` — De-meaned SCM (Ferman & Pinto 2021).
        * ``'detrended'`` — De-trended SCM (Ferman & Pinto 2021).
        * ``'unconstrained'`` — No sign/sum constraints
          (Doudchenko & Imbens 2016).
        * ``'elastic_net'`` — Elastic-net regularised weights.
        * ``'augmented'`` / ``'ascm'`` — Augmented SCM
          (Ben-Michael et al. 2021).
        * ``'sdid'`` — Synthetic DID (Arkhangelsky et al. 2021).
        * ``'factor'`` / ``'gsynth'`` — Factor model (Xu 2017).
        * ``'staggered'`` — Staggered adoption (Ben-Michael et al. 2022).
        * ``'mc'`` / ``'matrix_completion'`` — Matrix completion
          (Athey et al. 2021).
        * ``'discos'`` / ``'distributional'`` — Distributional SCM
          (Gunsilius 2023).
        * ``'multi_outcome'`` / ``'multi'`` — Multiple outcomes SCM
          (Sun 2023). Requires ``outcomes`` kwarg.
        * ``'scpi'`` / ``'prediction_interval'`` — SCM with prediction
          intervals (Cattaneo et al. 2021).
        * ``'bayesian'`` — Bayesian SCM with MCMC posterior
          (Vives & Martinez 2024).
        * ``'bsts'`` / ``'causal_impact'`` — Bayesian Structural
          Time Series (Brodersen et al. 2015).
        * ``'penscm'`` / ``'abadie_lhour'`` — Penalized SCM with
          pairwise discrepancy (Abadie & L'Hour 2021).
        * ``'fdid'`` / ``'forward_did'`` — Forward DID
          (Li 2024). ``se`` is the spread of the in-space placebos;
          ``placebo=False`` gives the standard error of Li (2024) that
          Stata ``fdid`` prints, often much smaller.
        * ``'rcm'`` / ``'hcw'`` — regression control method, the panel
          data approach of Hsiao, Ching & Wan (2012): an unrestricted
          regression on control units chosen by best subset and AICc.
          Keywords ``donors=``, ``selection=``, ``criterion=``,
          ``placebo_cutoff=``, ``placebo_time=``.
        * ``'cluster'`` — Cluster SCM (Rho et al. 2025, arXiv:2503.21629). [@rho2025clustersc]
        * ``'sparse'`` / ``'lasso'`` — Sparse SCM
          (Amjad, Shah & Shen 2018).
        * ``'kernel'`` — Kernel-based nonlinear SCM.
        * ``'kernel_ridge'`` — Kernel ridge regression SCM.
    covariates : list of str, optional
        Additional covariates to match on.
    penalization : float, default 0.0
        Ridge penalty for donor weights.
    placebo : bool, default True
        Run placebo inference. For ``method='classic'`` pass ``n_jobs=``
        (e.g. ``-1``) to fit the in-space placebos in parallel worker
        processes; results are bit-identical to the serial loop. See
        :class:`SyntheticControl`. The classic fit then also returns
        ``model_info['placebo_table']`` (pre- and post-treatment MSPE and
        their ratio, per unit) and ``model_info['placebo_effects']`` (two-,
        right- and left-sided placebo p-values per post-treatment period,
        the treated unit counted among the units compared). Further
        keywords of ``method='classic'``: ``placebo_cutoff=c`` leaves out
        of those p-values the pretend units whose pre-treatment MSPE
        exceeds ``c`` times the treated unit's; ``placebo_time=t`` refits
        as if the treatment had started at ``t``
        (``model_info['placebo_time']``); ``loo=True`` drops, one at a
        time, each donor with a weight of at least 0.0005 and reports the
        range of the synthetic path (``model_info['loo']``);
        ``placebo_units=[...]`` restricts the pretend-treated units of
        those tables (and of ``pvalue``); ``pre_periods=[...]`` and
        ``post_periods=[...]`` restrict the periods the fit and the effect
        use. These are the reports of Stata's ``synth2``.
        ``mspe_period=[...]`` is Stata ``synth``'s ``mspeperiod()``: the
        periods over which the outcome MSPE that chooses the predictor
        weights ``V`` (and the regression-based ``V``) is computed, the
        pre-treatment periods by default. A list (or tuple) names the
        periods; ``slice(1985, 1993)`` is the inclusive range, as in
        ``special_predictors`` (Stata ``mspeperiod(1985(1)1993)``). A
        two-element tuple is two periods, and warns when the data hold
        periods between them. The in-space placebos use the
        same window, and each placebo's donor pool keeps the treated unit
        (Abadie, Diamond and Hainmueller's loop; ``placebo_weights`` shows
        its weight). With ``covariates=`` or ``special_predictors=`` the
        predictor weights ``V`` are the global minimum of the nested fit,
        as R ``MSCMT`` defines it. ``v_search='multistart'`` is the quicker
        search from a few points (the default before 1.66), which can stop
        at a local minimum. See :class:`SyntheticControl`.
    alpha : float, default 0.05
        Significance level.
    inference : str, optional
        Override default inference. ``'placebo'`` is the default.
        ``'conformal'`` runs :func:`conformal_synth` and ``'ttest'`` runs
        :func:`synth_ttest`, both for any ``method``; ``'bootstrap'`` and
        ``'jackknife'`` are ``method='sdid'`` only. Any other value is an
        error.
    treatment : str, optional
        Binary treatment column (required for ``method='staggered'``).
    **kwargs
        Method-specific arguments passed through to the variant.

    Returns
    -------
    CausalResult
        A unified result object. Fields common to all 20 backends:

        * ``estimate`` : float — ATT (post-treatment average effect).
        * ``se`` : float — standard error (``NaN`` if ``placebo=False``
          and the method has no analytic SE).
        * ``pvalue`` : float — permutation p-value: the treated unit's rank
          among itself and its placebos divided by ``J+1`` (so the floor is
          ``1/(J+1)``).
        * ``ci`` : tuple[float, float] — ``(1-alpha)`` confidence interval.
          For ``method='classic'`` with placebos it is the interval dual
          to ``pvalue``: the constant effects not rejected by the same
          RMSPE-ratio rank test
          (:func:`statspai.synth._core.placebo_inversion_ci`,
          [@firpo2018synthetic]). It excludes zero exactly when
          ``pvalue < alpha``, is not symmetric around the estimate, is not
          ``estimate -/+ z * se``, and has infinite ends when
          ``1 / (J + 1) > alpha`` (fewer than ``1 / alpha - 1`` donors).
          ``model_info['ci_method']`` is then ``'placebo_inversion'``.
          Through 1.38.0 ``ci`` was ``estimate -/+ z * sd(placebo ATTs)``;
          that interval is in ``model_info['ci_normal']`` and is still
          returned (``ci_method='placebo_sd'``) when the inversion is
          empty or undefined.
        * ``detail`` : pd.DataFrame — one row per post-treatment period with
          columns ``time, treated, counterfactual, effect``.
        * ``model_info`` : dict — method-specific diagnostics. Keys present
          for most methods: ``pre_rmspe``, ``post_rmspe``, ``weights``,
          ``n_donors``, ``n_pre_periods``, ``n_post_periods``. Extra keys
          are method-specific — see each variant's own docstring
          (``help(sp.mc_synth)``,
          ``help(statspai.synth.bayesian.bayesian_synth)``, ...).

    Notes
    -----
    .. versionchanged:: 1.62.0
        Estimates, intervals and p-values do not depend on the units of the
        outcome any more. Fixed tolerances and a fixed threshold for a
        "perfect" pre-treatment fit changed the placebo p-value of outcomes
        that are small shares.

    Run ``sp.synth_compare(...)`` to run every method at once and compare
    point estimates, pre-RMSPE, and placebo p-values side by side.

    Examples
    --------
    A small simulated panel (unit 0 treated from period 15) shared by all
    calls below:

    >>> import numpy as np
    >>> import statspai as sp
    >>> df = sp.dgp_synth(n_units=10, n_periods=20, treatment_time=15,
    ...                   effect=2.0, seed=0)
    >>> rng = np.random.default_rng(1)
    >>> df["emp"] = 0.5 * df["y"] + rng.normal(0, 0.1, len(df))
    >>> args = dict(outcome='y', unit='unit', time='time',
    ...             treated_unit=0, treatment_time=15)

    Classic SCM:

    >>> result = sp.synth(df, **args)
    >>> result.method
    'Synthetic Control Method'

    De-meaned:

    >>> result = sp.synth(df, **args, method='demeaned')

    Unconstrained (negative weights):

    >>> result = sp.synth(df, **args, method='unconstrained')

    Factor model:

    >>> result = sp.synth(df, **args, method='gsynth', n_factors=2)
    >>> result.method
    'Generalized Synthetic Control (Xu 2017)'

    Conformal inference:

    >>> result = sp.synth(df, **args, inference='conformal')

    Staggered adoption (binary treatment indicator instead of a single
    treated unit):

    >>> result = sp.synth(df, outcome='y', unit='unit', time='time',
    ...                   treatment='treated', method='staggered')

    Matrix completion:

    >>> result = sp.synth(df, **args, method='mc')

    Distributional synthetic controls:

    >>> result = sp.synth(df, **args, method='discos')

    Multiple outcomes:

    >>> result = sp.synth(df, **args, method='multi_outcome',
    ...                   outcomes=['y', 'emp'])

    Prediction intervals:

    >>> result = sp.synth(df, **args, method='scpi')
    >>> type(result).__name__
    'CausalResult'

    See Also
    --------
    sdid, augsynth, gsynth, demeaned_synth, robust_synth,
    staggered_synth, conformal_synth
    """
    data = _require_dataframe(data, "data")
    outcome = _require_column_name(outcome, "outcome")
    unit = _require_column_name(unit, "unit")
    time = _require_column_name(time, "time")
    method = _require_string_option(method, "method")
    covariates = _coerce_optional_column_list(covariates, "covariates")
    penalization = _require_nonnegative_float(penalization, "penalization")
    alpha = _require_open_unit_float(alpha, "alpha")
    if inference is not None:
        inference = _require_string_option(inference, "inference")
        # ``inference=`` is read by the conformal override, by the t-test
        # override, and by method='sdid' (its se_method). Any other value
        # used to be accepted and dropped, so inference='jackknife' on the
        # classic method returned placebo inference under that name.
        _sdid_only = {"bootstrap", "jackknife"}
        _everywhere = {"placebo", "conformal", "ttest"}
        if inference not in _everywhere | _sdid_only or (
            inference in _sdid_only and method != "sdid"
        ):
            raise MethodIncompatibility(
                f"synth: inference={inference!r} is not available for "
                f"method={method!r}.",
                recovery_hint=(
                    "Use inference='placebo', 'conformal' or 'ttest'; "
                    "'bootstrap' and 'jackknife' belong to method='sdid'."
                ),
                diagnostics={"inference": inference, "method": method},
            )
    # A list of treated units on the single-unit methods reached numpy as a
    # shape mismatch. Several treated units have more than one synthetic
    # control estimator; name the ones that take them.
    if (
        isinstance(treated_unit, (list, tuple, set, np.ndarray, pd.Index))
        and method != "sdid"
        and treatment is None
    ):
        _treated_list = list(treated_unit)
        if len(_treated_list) == 1:
            treated_unit = _treated_list[0]
        elif method in ("classic", "classic_adh", "adh", "penalized", "ridge"):
            raise MethodIncompatibility(
                f"synth(method={method!r}) takes one treated unit; got "
                f"{len(_treated_list)}.",
                recovery_hint=(
                    "sp.geolift(...) fits one synthetic control to the "
                    "average (or sum) of the treated units; "
                    "sp.synth(..., method='sdid') takes the list as is."
                ),
                diagnostics={"n_treated_units": len(_treated_list)},
                alternative_functions=["sp.geolift", "sp.sdid"],
            )

    if kwargs.get("bias_correct") is not None and (
        method not in ("classic", "classic_adh", "adh", "penalized", "ridge")
        or inference in ("conformal", "ttest")
        or kwargs.get("backend", "native") != "native"
    ):
        raise MethodIncompatibility(
            "synth: bias_correct= is available for method='classic' and "
            "'penalized' with placebo inference and the native backend; got "
            f"method={method!r}, inference={inference!r}.",
            recovery_hint="Drop bias_correct=, or use method='augmented' for a "
            "correction based on pre-treatment outcomes.",
        )

    # --- t-test override (debiased K-fold synthetic control) ---
    if inference == "ttest":
        from .ttest import synth_ttest

        if covariates:
            raise MethodIncompatibility(
                "synth(inference='ttest') fits the weights on pre-period "
                "outcomes only; covariates= is not used by it.",
                recovery_hint="Drop covariates=, or use inference='placebo'.",
            )
        return synth_ttest(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            penalization=penalization,
            alpha=alpha,
            **kwargs,
        )

    # --- Conformal inference override ---
    if inference == "conformal":
        from .conformal import conformal_synth

        return conformal_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            scm_method="ridge" if method in ("penalized", "ridge") else "classic",
            penalization=penalization,
            alpha=alpha,
            **kwargs,
        )

    # --- Dispatch ---
    if method in ("classic", "classic_adh", "adh", "penalized", "ridge"):
        backend = kwargs.pop("backend", "native")
        backend_norm = _require_string_option(backend, "backend").replace("-", "_")
        if backend_norm in {"synth", "r", "synth_r"}:
            if method not in ("classic", "classic_adh", "adh"):
                raise NotImplementedError(
                    "The Synth R reference backend is only available for "
                    "method='classic'. Use backend='native' for penalized SCM."
                )
            if covariates:
                raise NotImplementedError(
                    "The Synth R reference backend currently supports the "
                    "outcome-lag specification used in the parity harness; "
                    "use backend='native' for covariates."
                )
            if kwargs.get("special_predictors") is not None:
                raise NotImplementedError(
                    "The Synth R reference backend constructs the standard "
                    "pre-outcome special predictors automatically; use "
                    "backend='native' for custom special_predictors."
                )
            from ..core._vcov_spec import reject_unknown_kwargs

            kwargs.pop("special_predictors", None)
            reject_unknown_kwargs(kwargs, function="synth(backend='r')")
            return _synth_r_backend(
                data=data,
                outcome=outcome,
                unit=unit,
                time=time,
                treated_unit=treated_unit,
                treatment_time=treatment_time,
                alpha=alpha,
            )
        if backend_norm != "native":
            raise MethodIncompatibility(
                "Unknown backend. Use 'native', 'synth', or 'r'.",
                diagnostics={"backend": backend},
                alternative_functions=["sp.synth"],
            )

        default_ridge = False
        if method in ("penalized", "ridge") and penalization == 0.0:
            l2_penalty = kwargs.pop("l2_penalty", None)
            default_ridge = l2_penalty is None
            penalization = _require_nonnegative_float(
                0.01 if l2_penalty is None else l2_penalty, "l2_penalty"
            )
        special_predictors = kwargs.pop("special_predictors", None)
        v_method = kwargs.pop("v_method", "auto")
        if "standardize" in kwargs and "standardize_predictors" in kwargs:
            raise TypeError(
                "synth(): pass standardize_predictors= or its alias "
                "standardize=, not both."
            )
        # ``standardize=`` used to be dropped here (it is not the parameter's
        # name), so standardize=False silently standardized anyway.
        standardize_predictors = kwargs.pop(
            "standardize_predictors", kwargs.pop("standardize", None)
        )
        n_random_starts = kwargs.pop("n_random_starts", None)
        n_jobs = kwargs.pop("n_jobs", 1)
        perfect_fit = kwargs.pop("perfect_fit", None)
        v_search = kwargs.pop("v_search", None)
        placebo_cutoff = kwargs.pop("placebo_cutoff", None)
        placebo_time = kwargs.pop("placebo_time", None)
        placebo_units = kwargs.pop("placebo_units", None)
        pre_periods = kwargs.pop("pre_periods", None)
        post_periods = kwargs.pop("post_periods", None)
        mspe_period = kwargs.pop("mspe_period", None)
        loo = bool(kwargs.pop("loo", False))
        custom_v = kwargs.pop("custom_v", None)
        bias_correct = kwargs.pop("bias_correct", None)
        bias_penalty = kwargs.pop("bias_penalty", None)
        bias_placebo = kwargs.pop("bias_placebo", None)
        # Anything left over used to be dropped here, so a misspelled option
        # (``v_methd=``) silently fell back to the default.
        from ..core._vcov_spec import reject_unknown_kwargs

        reject_unknown_kwargs(kwargs, function=f"synth(method={method!r})")
        if post_periods is not None:
            wanted = list(post_periods)
            known = set(data[time].unique().tolist())
            bad = [t for t in wanted if t not in known or t < treatment_time]
            if bad or not wanted:
                raise MethodIncompatibility(
                    "synth(post_periods=): every entry must be a period of "
                    "the data at or after treatment_time.",
                    diagnostics={"post_periods": bad},
                )
            data = data[(data[time] < treatment_time) | data[time].isin(wanted)]
        if pre_periods is not None:
            wanted = list(pre_periods)
            known = set(data[time].unique().tolist())
            bad = [t for t in wanted if t not in known or t >= treatment_time]
            if bad or not wanted:
                raise MethodIncompatibility(
                    "synth(pre_periods=): every entry must be a period of "
                    "the data before treatment_time.",
                    diagnostics={"pre_periods": bad},
                )
            data = data[(data[time] >= treatment_time) | data[time].isin(wanted)]

        def build(*, treatment_time: Any = treatment_time, drop_unit: Any = None):
            frame = data if drop_unit is None else data[data[unit] != drop_unit]
            scm = SyntheticControl(
                data=frame,
                outcome=outcome,
                unit=unit,
                time=time,
                treated_unit=treated_unit,
                treatment_time=treatment_time,
                covariates=covariates,
                special_predictors=special_predictors,
                v_method=v_method,
                standardize_predictors=standardize_predictors,
                n_random_starts=n_random_starts,
                penalization=penalization,
                alpha=alpha,
                n_jobs=n_jobs,
                perfect_fit=perfect_fit,
                v_search=v_search,
                mspe_period=mspe_period,
                custom_v=custom_v,
            )
            if default_ridge:
                scm.use_default_ridge()
            return scm

        if bias_correct is None:
            if bias_penalty is not None or bias_placebo is not None:
                raise MethodIncompatibility(
                    "synth: bias_penalty= and bias_placebo= need bias_correct=.",
                    recovery_hint="Pass bias_correct='ols' or 'ridge'.",
                )
        else:
            from ._bias_correct import apply_bias_correction, validate_options

            bias_placebo = "refit" if bias_placebo is None else bias_placebo
            validate_options(bias_correct, bias_penalty, bias_placebo)

        def correct(fitted: CausalResult, scm: "SyntheticControl") -> CausalResult:
            if bias_correct is not None:
                apply_bias_correction(
                    fitted, scm, bias_correct, bias_penalty, bias_placebo
                )
            return fitted

        scm = build()
        result = correct(scm.fit(placebo=placebo), scm)
        from . import _classic_report as report

        info = result.model_info
        report.add_fit_statistics(info)
        if (placebo and "placebo_gaps" in info) or not (
            placebo_cutoff is None and placebo_units is None
        ):
            # without placebo fits this raises, naming the missing option
            report.add_placebo_tables(info, placebo_cutoff, placebo_units)
            if placebo_units is not None:
                result.pvalue = info["placebo_pvalue"]

        def refit(**changes: Any) -> CausalResult:
            other = build(**changes)
            return correct(other.fit(placebo=False), other)

        if placebo_time is not None:
            report.placebo_time_table(info, placebo_time, refit)
        if loo:
            report.loo_table(info, refit)
        return result

    if method in ("demeaned", "detrended"):
        from .demeaned import demeaned_synth

        return demeaned_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            variant=cast(Literal["demeaned", "detrended"], method),
            penalization=penalization,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method in ("unconstrained", "elastic_net"):
        from .robust import robust_synth

        return robust_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            variant=cast(Literal["unconstrained", "elastic_net"], method),
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method in ("augmented", "ascm"):
        from .augsynth import augsynth

        return augsynth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            # placebo= was not forwarded: sp.synth(method='augmented',
            # placebo=False) still ran the placebo loop.
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method == "sdid":
        from .sdid import sdid as _sdid

        # sdid's own name for this option is ``se_method``; accept it here
        # too rather than passing it down twice.
        own_se_method = kwargs.pop("se_method", None)
        if own_se_method and inference and own_se_method != inference:
            raise MethodIncompatibility(
                f"sp.synth(method='sdid'): inference={inference!r} and "
                f"se_method={own_se_method!r} name the same option and "
                "disagree.",
                recovery_hint="Pass one of them.",
            )
        se_method = cast(
            Literal["placebo", "bootstrap", "jackknife"],
            own_se_method or inference or "placebo",
        )
        return _sdid(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            method="sdid",
            covariates=covariates,
            se_method=se_method,
            alpha=alpha,
            **kwargs,
        )

    if method in ("factor", "gsynth"):
        from .gsynth import gsynth as _gsynth

        if treatment is not None and treated_unit is None:
            kwargs.setdefault("treat", treatment)
        return _gsynth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method == "staggered":
        from .staggered import staggered_synth

        if treatment is None:
            raise MethodIncompatibility(
                "method='staggered' requires the `treatment` parameter "
                "(binary treatment indicator column name)",
                diagnostics={"method": method, "treatment": treatment},
                alternative_functions=["sp.staggered_synth", "sp.synth"],
            )
        treatment = _require_column_name(treatment, "treatment")
        return staggered_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treatment=treatment,
            penalization=penalization,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method in ("mc", "matrix_completion"):
        from .mc import mc_synth

        return mc_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            # covariates= used to be dropped here for method='mc'.
            covariates=covariates,
            alpha=alpha,
            placebo=placebo,
            **kwargs,
        )

    if method in ("discos", "distributional"):
        from .discos import discos

        if not data.duplicated([unit, time]).any():
            raise MethodIncompatibility(
                f"synth(method={method!r}): the distributional synthetic "
                "control compares the distribution of individual outcomes "
                "within each unit and period, and this panel has one value "
                "for each.",
                recovery_hint="For the average effect use method='classic', "
                "'augmented' or 'sdid'. For the effect on the distribution "
                "pass the individual rows (several per unit and period).",
                diagnostics={"method": method},
                alternative_functions=["sp.synth", "sp.sdid", "sp.discos"],
            )
        return discos(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            alpha=alpha,
            placebo=placebo,
            **kwargs,
        )

    if method in ("multi_outcome", "multi"):
        from .multi_outcome import multi_outcome_synth

        outcomes = kwargs.pop("outcomes", None)
        if outcomes is None:
            outcomes = [outcome]
        return multi_outcome_synth(
            data=data,
            outcomes=outcomes,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            penalization=penalization,
            alpha=alpha,
            placebo=placebo,
            **kwargs,
        )

    if method in ("scpi", "prediction_interval"):
        from .scpi import scpi

        return scpi(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            alpha=alpha,
            **kwargs,
        )

    # --- New methods (v0.9) ---

    if method == "bayesian":
        from .bayesian import bayesian_synth

        return bayesian_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            alpha=alpha,
            **kwargs,
        )

    if method in ("bsts", "causal_impact"):
        from .bsts import bsts_synth

        return bsts_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            alpha=alpha,
            **kwargs,
        )

    if method in ("penscm", "abadie_lhour", "pairwise"):
        from .penscm import penalized_synth

        return penalized_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method in ("fdid", "forward_did"):
        from .fdid import fdid as _fdid

        return _fdid(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method in ("rcm", "hcw", "regression_control", "pda"):
        from .rcm import rcm as _rcm

        return _rcm(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method == "cluster":
        from .cluster import cluster_synth

        return cluster_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method in ("sparse", "lasso"):
        from .sparse import sparse_synth

        return sparse_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method == "kernel":
        from .kernel import kernel_synth

        return kernel_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    if method == "kernel_ridge":
        from .kernel import kernel_ridge_synth

        return kernel_ridge_synth(
            data=data,
            outcome=outcome,
            unit=unit,
            time=time,
            treated_unit=treated_unit,
            treatment_time=treatment_time,
            covariates=covariates,
            placebo=placebo,
            alpha=alpha,
            **kwargs,
        )

    raise MethodIncompatibility(
        f"Unknown method {method!r}. Choose from: 'classic', 'penalized', "
        f"'ridge', 'demeaned', 'detrended', 'unconstrained', 'elastic_net', "
        f"'augmented', 'ascm', 'sdid', 'factor', 'gsynth', 'staggered', "
        f"'mc', 'discos', 'multi_outcome', 'scpi', "
        f"'bayesian', 'bsts', 'causal_impact', 'penscm', 'abadie_lhour', "
        f"'fdid', 'forward_did', 'rcm', 'hcw', 'cluster', 'sparse', 'lasso', "
        f"'kernel', 'kernel_ridge'.",
        diagnostics={"method": method},
        alternative_functions=["sp.synth_compare", "sp.synth"],
    )


SpecialPredictor = Tuple[str, Any, str]  # (col, period_spec, op)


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
    raise ConvergenceFailure(
        "The Synth backend requires Rscript plus the R packages "
        "'Synth' and 'jsonlite'. Install R or use backend='native'.",
        recovery_hint="Install Rscript and Synth/jsonlite, or set backend='native'.",
        alternative_functions=["sp.synth"],
    )


def _synth_r_backend(
    *,
    data: pd.DataFrame,
    outcome: str,
    unit: str,
    time: str,
    treated_unit: Any,
    treatment_time: Any,
    alpha: float,
) -> CausalResult:
    """Delegate classical SCM estimation to R ``Synth`` for parity."""
    if treated_unit is None or treatment_time is None:
        raise MethodIncompatibility(
            "treated_unit and treatment_time are required",
            diagnostics={
                "treated_unit": treated_unit,
                "treatment_time": treatment_time,
            },
        )
    if not pd.api.types.is_numeric_dtype(data[time]):
        raise MethodIncompatibility(
            "The Synth R backend requires a numeric time column so it can "
            "construct pre-treatment special predictors.",
            diagnostics={"time": time, "dtype": str(data[time].dtype)},
            alternative_functions=["sp.synth"],
        )

    unit_col = "statspai_unit"
    time_col = "statspai_time"
    outcome_col = "statspai_outcome"
    panel_df = (
        pd.DataFrame(
            {
                unit_col: data[unit],
                time_col: data[time],
                outcome_col: data[outcome],
            }
        )
        .sort_values([unit_col, time_col])
        .reset_index(drop=True)
    )

    r_script = r"""
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("expected 4 arguments: input output treated_unit treatment_time")
}
input_path <- args[[1]]
output_path <- args[[2]]
treated_unit <- args[[3]]
treatment_time <- as.numeric(args[[4]])

suppressPackageStartupMessages({
  library(Synth)
  library(jsonlite)
})

df <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
df$unit_num <- as.integer(as.factor(df$statspai_unit))
units <- unique(df[, c("statspai_unit", "unit_num")])
units <- units[order(units$unit_num), ]
treated_id <- units$unit_num[units$statspai_unit == treated_unit]
controls <- setdiff(units$unit_num, treated_id)

pre_years <- sort(unique(df$statspai_time[df$statspai_time < treatment_time]))
post_years <- sort(unique(df$statspai_time[df$statspai_time >= treatment_time]))
special_preds <- lapply(pre_years, function(yr) {
  list("statspai_outcome", yr, "mean")
})

dp <- Synth::dataprep(
  foo = df,
  predictors = NULL,
  predictors.op = "mean",
  dependent = "statspai_outcome",
  unit.variable = "unit_num",
  time.variable = "statspai_time",
  special.predictors = special_preds,
  treatment.identifier = treated_id,
  controls.identifier = controls,
  time.predictors.prior = pre_years,
  time.optimize.ssr = pre_years,
  time.plot = c(pre_years, post_years),
  unit.names.variable = "statspai_unit"
)

sy <- Synth::synth(data.prep.obj = dp, optimxmethod = "BFGS", verbose = FALSE)
w_unit <- as.numeric(sy$solution.w)
donor_names <- units$statspai_unit[units$unit_num %in% controls]
names(w_unit) <- donor_names

Y0_synth <- dp$Y0plot %*% sy$solution.w
Y1_treat <- dp$Y1plot
gap <- Y1_treat - Y0_synth
post_idx <- which(rownames(Y1_treat) %in% as.character(post_years))
pre_idx <- which(rownames(Y1_treat) %in% as.character(pre_years))
avg_post_gap <- mean(gap[post_idx])
pre_rmse <- sqrt(mean(gap[pre_idx]^2))

weights <- lapply(sort(donor_names), function(nm) {
  list(unit = nm, weight = unname(w_unit[nm]))
})

payload <- list(
  estimate = as.numeric(avg_post_gap),
  pre_rmse = as.numeric(pre_rmse),
  n_obs = nrow(df),
  n_time_periods = length(unique(df$statspai_time)),
  n_donors = length(controls),
  n_pre_periods = length(pre_years),
  n_post_periods = length(post_years),
  weights = weights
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
    with tempfile.TemporaryDirectory(prefix="statspai_synth_") as tmp:
        tmp_path = Path(tmp)
        data_path = tmp_path / "panel.csv"
        script_path = tmp_path / "synth_backend.R"
        out_path = tmp_path / "result.json"
        panel_df.to_csv(data_path, index=False)
        script_path.write_text(r_script, encoding="utf-8")

        proc = subprocess.run(
            [
                rscript,
                str(script_path),
                str(data_path),
                str(out_path),
                str(treated_unit),
                str(float(treatment_time)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ConvergenceFailure(
                "R Synth backend failed. stderr:\n" f"{proc.stderr.strip()}",
                recovery_hint=(
                    "Check the R Synth/jsonlite installation or rerun with "
                    "backend='native'."
                ),
                diagnostics={"returncode": proc.returncode},
                alternative_functions=["sp.synth"],
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    weight_df = (
        pd.DataFrame(payload["weights"])
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )
    pre_rmse = float(payload["pre_rmse"])
    model_info = {
        "backend": "synth",
        "r_package": "Synth",
        "validation_tier": "reference_backend_bridge",
        "reference_backend": "Synth",
        "validation_note": (
            "This result delegates to Synth::dataprep and Synth::synth. It "
            "is useful for exact reference-package numbers, but it is not "
            "counted as native Python parity evidence because the reference "
            "backend is the estimator itself."
        ),
        "optimxmethod": "BFGS",
        "n_donors": int(payload["n_donors"]),
        "n_pre_periods": int(payload["n_pre_periods"]),
        "n_post_periods": int(payload["n_post_periods"]),
        "pre_treatment_rmse": pre_rmse,
        "pre_treatment_mspe": pre_rmse**2,
        "treatment_time": treatment_time,
        "treated_unit": treated_unit,
        "weights": weight_df,
    }

    return CausalResult(
        method="Synthetic Control Method (R Synth reference backend)",
        estimand="ATT",
        estimate=float(payload["estimate"]),
        se=float("nan"),
        pvalue=float("nan"),
        ci=(float("nan"), float("nan")),
        alpha=alpha,
        n_obs=int(payload["n_time_periods"]),
        detail=weight_df,
        model_info=model_info,
        _citation_key="synth",
    )


class SyntheticControl:
    """
    Canonical Synthetic Control estimator (Abadie, Diamond & Hainmueller
    2010) with nested V-W optimization.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format panel ``(unit, time, outcome, ...)``.
    outcome, unit, time : str
        Column names.
    treated_unit : any
        Identifier of the treated unit.
    treatment_time : any
        First treatment period (inclusive).
    covariates : list of str, optional
        Column names whose pre-treatment means are used as predictors for
        the V-weighted matching problem.
    special_predictors : list of tuple, optional
        R/Stata ``Synth``-style predictor specifications. Each entry is
        ``(column, period_spec, op)`` where ``period_spec`` is a scalar
        year, a list of years, or a ``slice(start, stop)`` (inclusive),
        and ``op`` is ``'mean'`` or ``'sum'``. When omitted together with
        ``covariates``, the pre-treatment outcome vector itself is used as
        the predictor (V has no identifying power and is fixed to the
        identity, following Kaul et al. 2022).
    v_method : {'auto', 'nested', 'equal', 'regression'}, default 'auto'
        ``'auto'`` → nested V-W when covariates / special predictors are
        supplied, equal V otherwise. ``'nested'`` forces the outer V
        optimisation even when only Y lags are used (note: the outer
        problem is then under-identified, per Kaul et al. 2022). With
        equal V and no predictors the weights are the simplex-constrained
        least-squares fit to the pre-treatment outcomes, which is what
        ``augsynth(progfunc = "None")`` returns and what a nested V on
        the outcome lags converges to.
        ``'regression'`` is the default of Stata ``synth`` (without its
        ``nested`` option): V comes from regressing the pre-treatment
        outcomes on the predictors, with no search, so the fit is
        deterministic and instant, and the donor weights reproduce Stata's
        (its pre-treatment RMSPE to 3e-9 on the Proposition 99 data).
        It needs ``covariates`` or ``special_predictors``.
    standardize_predictors : bool, optional
        Rescale each predictor to unit range before the V optimization.
        ``None`` (default) rescales ``covariates`` and
        ``special_predictors``, which come in different units, and leaves
        the pre-treatment outcomes alone when they are the only predictors:
        they are one variable in one unit, and rescaling each period by its
        range across units would weight the periods unequally. ``True`` /
        ``False`` force the choice either way.

        .. versionchanged:: 1.39.0
           ⚠️ The default used to be ``True`` in every case, so a fit
           without predictors did not minimise the pre-treatment squared
           error. Pass ``standardize_predictors=True`` for those numbers.
    n_random_starts : int, optional
        Additional random Dirichlet starts of ``v_search='multistart'``,
        4 if not given. Passing a number selects that search.
    penalization : float, default 0.0
        Ridge penalty on donor weights.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    n_jobs : int, default 1
        Worker processes for the in-space placebo loop; ``-1`` uses every
        CPU. Each placebo fit is independent and runs the same code, so the
        results are bit-identical to ``n_jobs=1``. This matters most with
        ``covariates`` / ``special_predictors``, where every placebo re-solves
        the nested V-W problem. Workers are started with ``spawn``: in a
        script, call from under ``if __name__ == "__main__":``. If the
        process pool cannot start, the loop falls back to serial with a
        ``RuntimeWarning`` and records why in
        ``model_info['placebo_parallel_fallback']``.
    perfect_fit : {'legacy', 'exact_balance'}, optional
        ``v_search='global'``, the default, always follows
        ``'exact_balance'``; passing ``'legacy'`` selects
        ``v_search='multistart'``, whose rule it is unless told otherwise.
        Rule for the nested V-W fit when the treated unit's predictors lie
        inside the convex hull of the donors' predictors, which is checked
        exactly by linear programming and reported as
        ``model_info['in_predictor_hull']``. Inside the hull every V with
        full support fits the predictors perfectly and infinitely many
        donor-weight vectors do so. ``'legacy'`` runs the ADH outer
        V search regardless, and for each V takes the minimum-norm weights
        among those that fit equally well, so the weights are a function of
        V and not of an optimiser's path (through 1.35 they were SLSQP's
        choice from a uniform start, and a fit could take minutes).
        ``'exact_balance'`` instead returns, among the weights that balance
        *every* predictor exactly, the one with the smallest pre-treatment
        outcome MSPE: a convex QP solved once in well under a second and
        certified by a Frank-Wolfe gap; ``model_info['v_identified']`` is
        then False and the reported V is the identity. With the entries of
        V bounded below (see ``v_search``) no V fits the outcome better: on
        Prop 99 with four covariates the pre-period sum of squares of
        Montana is 12417 under ``'exact_balance'`` and 34345 under
        ``'multistart'``. Placebo fits follow the same rule. It does not
        apply with ``penalization > 0`` or on the outcome-lags-only equal-V
        path.
    custom_v : sequence of float, optional
        User-supplied predictor weights (Stata ``synth, customV()``): one
        non-negative number per predictor, in predictor order (covariates,
        then special predictors, or the pre-treatment outcomes when there
        are no other predictors), not all zero. They are normalised
        (``model_info['custom_v']`` sums to one, as Stata reports V) and
        applied to the predictors divided by their standard deviation
        across units, Stata's scaling for both its regression V and
        ``customV()``, so ``standardize_predictors`` does not apply. The
        donor weights then solve the inner problem once, for the treated
        fit and for every placebo. Works with ``v_method='auto'`` or
        ``'regression'`` (the custom V replaces the regression V);
        ``'nested'`` and ``'equal'`` are refused.
    v_search : {'global', 'multistart'}, optional
        How the nested fit looks for the predictor weights V. The loss has
        many local minima. ``'global'`` looks for the
        global minimum, as defined by Becker and Klößner (2018)
        [@becker2018fast] and R ``MSCMT``: predictors are divided by their
        standard deviation across units, no entry of V may be below 1e-8
        times the largest, and a unit inside the donors' predictor hull gets
        the weights of ``perfect_fit='exact_balance'``. It uses differential
        evolution from a fixed seed, so results repeat. A fit takes seconds
        with up to about ten predictors and minutes with thirty, and so does
        each placebo (see ``n_jobs``). ``n_random_starts``,
        ``standardize_predictors`` and ``perfect_fit`` do not apply.
        ``'multistart'`` runs a simplex search from
        ``2 + n_random_starts`` points and can stop at a local minimum, as
        Stata ``synth, nested`` and R ``Synth`` do. It keeps V within the
        same bound: further apart the donor weights are lost to rounding.

        By default a nested fit uses ``'global'``, except where an option
        that only ``'multistart'`` has is given: a ridge penalty,
        ``n_random_starts``, ``standardize_predictors=False`` or
        ``perfect_fit='legacy'``. ``model_info['v_search']`` says which one
        ran.

        .. versionchanged:: 1.66.0
           ⚠️ The default was ``'multistart'``. Pass it for the old numbers.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.california_prop99()
    >>> sc = sp.SyntheticControl(
    ...     df, outcome='packspercapita', unit='state', time='year',
    ...     treated_unit='California', treatment_time=1989,
    ... )
    >>> res = sc.fit(placebo=False)
    >>> res.method
    'Synthetic Control Method'
    >>> bool(res.estimate < 0)  # cigarette sales fell after Prop 99
    True
    """

    def __init__(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        treated_unit: Any,
        treatment_time: Any,
        covariates: Optional[List[str]] = None,
        special_predictors: Optional[List[SpecialPredictor]] = None,
        v_method: str = "auto",
        standardize_predictors: Optional[bool] = None,
        n_random_starts: Optional[int] = None,
        penalization: float = 0.0,
        alpha: float = 0.05,
        n_jobs: Optional[int] = 1,
        perfect_fit: Optional[str] = None,
        mspe_period: Optional[Union[Sequence[Any], slice]] = None,
        custom_v: Optional[Sequence[float]] = None,
        v_search: Optional[Literal["global", "multistart"]] = None,
    ):
        self.data = _require_dataframe(data, "data")
        self._mspe_period_spec = mspe_period
        self._mspe_period = (
            None
            if mspe_period is None or isinstance(mspe_period, slice)
            else list(mspe_period)
        )
        self.outcome = _require_column_name(outcome, "outcome")
        self.unit = _require_column_name(unit, "unit")
        self.time = _require_column_name(time, "time")
        if treated_unit is None or treatment_time is None:
            raise MethodIncompatibility(
                "treated_unit and treatment_time are required",
                diagnostics={
                    "treated_unit": treated_unit,
                    "treatment_time": treatment_time,
                },
                alternative_functions=["sp.synth"],
            )
        self.treated_unit = treated_unit
        self.treatment_time = treatment_time
        self.covariates = _coerce_optional_column_list(covariates, "covariates") or []
        self.special_predictors = special_predictors or []
        self.v_method = _require_string_option(v_method, "v_method")
        if self.v_method not in {"auto", "equal", "nested", "regression"}:
            raise MethodIncompatibility(
                "v_method must be one of 'auto', 'equal', 'nested' or 'regression'.",
                diagnostics={"v_method": v_method},
            )
        if standardize_predictors is not None and not isinstance(
            standardize_predictors, (bool, np.bool_)
        ):
            raise MethodIncompatibility(
                "standardize_predictors must be True, False or None.",
                diagnostics={"standardize_predictors": repr(standardize_predictors)},
            )
        # None is resolved once the predictors are built: rescale covariates
        # and special predictors, leave pre-treatment outcomes as they are.
        self._standardize_requested = (
            None if standardize_predictors is None else bool(standardize_predictors)
        )
        self.standardize_predictors = bool(standardize_predictors)
        self.n_random_starts = _require_int_at_least(
            4 if n_random_starts is None else n_random_starts, "n_random_starts", 0
        )
        self.penalization = _require_nonnegative_float(penalization, "penalization")
        self.alpha = _require_open_unit_float(alpha, "alpha")
        self.n_jobs = _resolve_n_jobs(n_jobs)
        self.perfect_fit = _require_string_option(
            "legacy" if perfect_fit is None else perfect_fit, "perfect_fit"
        )
        if self.perfect_fit not in {"legacy", "exact_balance"}:
            raise MethodIncompatibility(
                "perfect_fit must be 'legacy' or 'exact_balance'.",
                diagnostics={"perfect_fit": perfect_fit},
            )

        self._custom_v = _validate_custom_v(custom_v, self.v_method)
        # Options of the multistart search only. Given one of them, the
        # default is that search, so that nothing the user set is ignored.
        self._multistart_option = (
            n_random_starts is not None
            or self._standardize_requested is False
            or perfect_fit == "legacy"
        )
        from ._core import check_v_search

        if v_search is not None:
            check_v_search(
                _require_string_option(v_search, "v_search"), self.penalization
            )

        self._validate()
        self._prepare_matrices()
        if v_search == "global" and not self._should_run_nested():
            raise MethodIncompatibility(
                "v_search='global' needs a nested fit: covariates or "
                "special_predictors (or v_method='nested'), and no "
                "custom_v.",
                recovery_hint="Drop v_search= or pass v_method='nested'.",
                diagnostics={"v_method": self.v_method},
            )
        if v_search is None:
            use_global = (
                self._should_run_nested()
                and self.penalization == 0
                and not self._multistart_option
            )
            v_search = "global" if use_global else "multistart"
        self.v_search: str = v_search
        if self.v_search == "global":
            # part of the definition: see the docstring
            self.perfect_fit = "exact_balance"

    # ------------------------------------------------------------------
    # Validation & data prep
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        for col in [self.outcome, self.unit, self.time] + self.covariates:
            if col not in self.data.columns:
                raise MethodIncompatibility(
                    f"Column '{col}' not found in data",
                    diagnostics={
                        "missing_column": col,
                        "available_columns": list(self.data.columns),
                    },
                )
        if self.treated_unit not in self.data[self.unit].values:
            raise DataInsufficient(
                f"Treated unit '{self.treated_unit}' not found in '{self.unit}'",
                recovery_hint="Check treated_unit or filter the data to include it.",
                diagnostics={
                    "treated_unit": self.treated_unit,
                    "unit": self.unit,
                },
            )

    def _prepare_matrices(self) -> None:
        """Pivot data into (T x J) outcome matrix and build predictor tables."""
        from ._panel_checks import outcome_panel_gaps, warn_dropped_donors

        # inf in the outcome, or a treated outcome missing in any period, is
        # refused; donors with missing periods are reported for the drop below
        donor_gaps = outcome_panel_gaps(
            self.data,
            outcome=self.outcome,
            unit=self.unit,
            time=self.time,
            treated_units=[self.treated_unit],
            function="sp.synth",
        )
        pivot = self.data.pivot_table(
            index=self.time,
            columns=self.unit,
            values=self.outcome,
        )

        if self.treated_unit not in pivot.columns:
            raise DataInsufficient(
                f"Treated unit '{self.treated_unit}' missing after pivot",
                diagnostics={"treated_unit": self.treated_unit},
            )

        self.times = pivot.index.values
        try:
            self.pre_mask = self.times < self.treatment_time
            self.post_mask = self.times >= self.treatment_time
        except TypeError as exc:
            raise MethodIncompatibility(
                "treatment_time must be comparable with the time column.",
                diagnostics={
                    "treatment_time": repr(self.treatment_time),
                    "time": self.time,
                },
            ) from exc

        # The periods whose outcome MSPE the weights minimise (Stata's
        # ``mspeperiod()``); the pre-treatment periods unless given.
        self.mspe_mask = self.pre_mask
        if isinstance(self._mspe_period_spec, slice):
            # an inclusive range, as in special_predictors
            self._mspe_period = self._resolve_period_spec(self._mspe_period_spec)
        elif (
            isinstance(self._mspe_period_spec, tuple)
            and len(self._mspe_period_spec) == 2
        ):
            lo, hi = self._mspe_period_spec
            try:
                between = [t for t in self.times.tolist() if lo < t < hi]
            except TypeError:
                between = []
            if between:
                warnings.warn(
                    f"synth(mspe_period={self._mspe_period_spec!r}) uses the "
                    f"two periods {lo!r} and {hi!r} only, not the "
                    f"{len(between)} between them. For the range (Stata "
                    f"mspeperiod({lo}({1}){hi})) pass "
                    f"mspe_period=slice({lo!r}, {hi!r}) or a list.",
                    UserWarning,
                    stacklevel=4,
                )
        if self._mspe_period is not None:
            known = set(self.times.tolist())
            bad = [t for t in self._mspe_period if t not in known]
            if bad or not self._mspe_period:
                raise MethodIncompatibility(
                    "synth(mspe_period=): every entry must be a period of the " "data.",
                    diagnostics={"mspe_period": bad},
                )
            self.mspe_mask = np.isin(self.times, self._mspe_period)
            if np.any(self.mspe_mask & self.post_mask):
                warnings.warn(
                    "synth(mspe_period=) includes periods at or after "
                    "treatment_time: the weights are then fitted to "
                    "outcomes the treatment may already have moved.",
                    AssumptionWarning,
                    stacklevel=4,
                )
        if self.pre_mask.sum() < 2:
            raise DataInsufficient(
                "Need at least 2 pre-treatment periods",
                recovery_hint="Choose an earlier treatment_time or add pre-period rows.",
                diagnostics={"n_pre_periods": int(self.pre_mask.sum())},
            )
        if self.post_mask.sum() < 1:
            raise DataInsufficient(
                "Need at least 1 post-treatment period",
                recovery_hint="Choose a later treatment_time or add post-period rows.",
                diagnostics={"n_post_periods": int(self.post_mask.sum())},
            )

        self.Y_treated = pivot[self.treated_unit].values  # (T,)
        donor_cols = [c for c in pivot.columns if c != self.treated_unit]
        self.donor_units = donor_cols
        self.Y_donors = pivot[donor_cols].values  # (T, J)

        # Drop donors with a missing outcome in any period, and say so. Only
        # pre-period gaps used to count (silently); a post-period gap left a
        # NaN synthetic path and a NaN estimate.
        valid = ~np.any(np.isnan(self.Y_donors), axis=0)
        if valid.sum() == 0:
            raise DataInsufficient(
                "No valid donor units (every donor has a missing outcome in "
                "some period)",
                recovery_hint="Add donor units with fully observed outcomes.",
                diagnostics={"n_donors": len(self.donor_units)},
            )
        self._dropped_donors: Dict[str, Any] = {}
        if not valid.all():
            dropped = {
                u: int(donor_gaps.get(u, int(np.isnan(self.Y_donors[:, j]).sum())))
                for j, u in enumerate(self.donor_units)
                if not valid[j]
            }
            self._dropped_donors = warn_dropped_donors(
                dropped,
                function="sp.synth",
                n_donors=len(self.donor_units),
                stacklevel=5,
            )
        self.Y_donors = self.Y_donors[:, valid]
        self.donor_units = [
            self.donor_units[i] for i in range(len(self.donor_units)) if valid[i]
        ]

        # Build predictor table X (K, 1+J)
        all_units = [self.treated_unit] + list(self.donor_units)
        self._predictor_names: List[str] = []
        predictor_rows: List[np.ndarray] = []

        # 1. Simple covariate means over the pre-treatment window
        if self.covariates:
            pre_data = self.data[self.data[self.time] < self.treatment_time]
            for col in self.covariates:
                row = []
                for u in all_units:
                    vals = pre_data.loc[pre_data[self.unit] == u, col]
                    row.append(vals.mean() if len(vals) else np.nan)
                predictor_rows.append(np.asarray(row, dtype=float))
                self._predictor_names.append(f"{col}[mean]")

        # 2. Special predictors (R/Stata-style)
        if self.special_predictors:
            for col, period_spec, op in self.special_predictors:
                if col not in self.data.columns:
                    raise MethodIncompatibility(
                        f"special_predictor column '{col}' not in data",
                        diagnostics={
                            "missing_column": col,
                            "available_columns": list(self.data.columns),
                        },
                    )
                row = []
                years = self._resolve_period_spec(period_spec)
                spec_df = self.data[self.data[self.time].isin(years)]
                for u in all_units:
                    vals = spec_df.loc[spec_df[self.unit] == u, col]
                    if len(vals) == 0:
                        row.append(np.nan)
                    elif op == "mean":
                        row.append(vals.mean())
                    elif op == "sum":
                        row.append(vals.sum())
                    else:
                        raise MethodIncompatibility(
                            f"special_predictor op must be 'mean' or 'sum', "
                            f"got '{op}'",
                            diagnostics={"op": op},
                        )
                predictor_rows.append(np.asarray(row, dtype=float))
                label = (
                    f"{col}[{years[0]}]"
                    if len(years) == 1
                    else f"{col}[{years[0]}-{years[-1]},{op}]"
                )
                self._predictor_names.append(label)

        if predictor_rows:
            X_full = np.vstack(predictor_rows)  # (K, J+1)
            if np.any(~np.isfinite(X_full)):
                raise DataInsufficient(  # pragma: no cover
                    "Predictor matrix contains NaN/Inf — check data coverage.",
                    recovery_hint=(
                        "Add complete pre-treatment covariate or special "
                        "predictor coverage for the treated and donor units."
                    ),
                )
            self.X_treated = X_full[:, 0]  # (K,)
            self.X_donors = X_full[:, 1:]  # (K, J)
            self._has_predictors = True
            if self._standardize_requested is None:
                self.standardize_predictors = True
        else:
            # No covariates / special predictors → use pre-period Y
            # as predictors.  V optimisation is under-identified here
            # (Kaul et al. 2022), so we'll fix V = I in _solve_weights.
            self.X_treated = self.Y_treated[self.pre_mask].copy()
            self.X_donors = self.Y_donors[self.pre_mask].copy()
            self._predictor_names = [
                f"{self.outcome}[{t}]" for t in self.times[self.pre_mask]
            ]
            self._has_predictors = False
            if self._standardize_requested is None:
                # one variable in one unit: nothing to put on a common
                # scale, and rescaling each period by its range would weight
                # the periods unequally
                self.standardize_predictors = False

    def _resolve_period_spec(self, period_spec: Any) -> List[Any]:
        """Expand scalar / list / slice specs into a concrete year list."""
        all_times = list(self.times)
        if isinstance(period_spec, slice):
            start = period_spec.start if period_spec.start is not None else all_times[0]
            stop = period_spec.stop if period_spec.stop is not None else all_times[-1]
            return [t for t in all_times if start <= t <= stop]
        if isinstance(period_spec, (list, tuple, np.ndarray)):
            return list(period_spec)
        return [period_spec]

    # ------------------------------------------------------------------
    # Weight optimization
    # ------------------------------------------------------------------

    def _solve_weights(
        self,
        Y_treated_pre: np.ndarray,
        Y_donors_pre: np.ndarray,
        X_treated: np.ndarray,
        X_donors: np.ndarray,
        run_nested: bool,
    ) -> Dict[str, Any]:
        """
        Nested V-W solver.

        * ``run_nested=True`` — full ADH(2010) outer V + inner W loop.
        * ``run_nested=False`` — equal V, solve inner W once.  Used when
          predictors are just the pre-period outcomes (V unidentified,
          per Kaul et al. 2022).

        Returns dict with keys ``w``, ``v``, ``loss``, ``inner_loss``,
        ``scale``, ``n_starts``, ``converged``.
        """
        from ._core import (
            _inner_w_given_v,
            custom_v_weights,
            polish_simplex_weights,
            refine_simplex_weights,
            regression_based_v,
            solve_synth_weights_adh,
            standardize_predictors,
        )

        custom_v = getattr(self, "_custom_v", None)
        if custom_v is not None or getattr(self, "v_method", "auto") == "regression":
            if custom_v is not None:
                V, scale = custom_v_weights(custom_v, X_treated, X_donors)
                v_source = "custom"
            else:
                V, scale = regression_based_v(
                    X_treated, X_donors, Y_treated_pre, Y_donors_pre
                )
                v_source = "regression"
            X1s = X_treated / scale
            X0s = X_donors / scale[:, None]
            w = _inner_w_given_v(V, X1s, X0s, penalization=self.penalization)
            if self.penalization == 0:
                # V is fixed here, so the donor weights are a plain convex
                # problem: solve it to full precision.
                sqrt_v = np.sqrt(V)
                y_v, X_v = sqrt_v * X1s, sqrt_v[:, None] * X0s
                w = polish_simplex_weights(y_v, X_v, w)
                w = refine_simplex_weights(y_v, X_v, w)
            r_outer = Y_treated_pre - Y_donors_pre @ w
            r_inner = X1s - X0s @ w
            loss = float(r_outer @ r_outer)
            inner_loss = float(np.sum(V * r_inner**2))
            return {
                "w": w,
                "v": V,
                "loss": loss,
                "inner_loss": inner_loss,
                "scale": scale,
                "n_starts": 1,
                "converged": True,
                "best_start": v_source,
                "start_diagnostics": [
                    {
                        "start": v_source,
                        "success": True,
                        "loss": loss,
                        "inner_loss": inner_loss,
                        "weights": w,
                        "v": V,
                    }
                ],
            }

        if run_nested:
            return solve_synth_weights_adh(
                X_treated,
                X_donors,
                Y_treated_pre,
                Y_donors_pre,
                standardize=self.standardize_predictors,
                n_random_starts=self.n_random_starts,
                penalization=self.penalization,
                perfect_fit=self.perfect_fit,
                v_search=getattr(self, "v_search", "multistart"),
            )

        # Equal V path (also used as a fast fallback)
        if self.standardize_predictors:
            X1s, X0s, scale = standardize_predictors(X_treated, X_donors)
        else:
            X1s, X0s = X_treated, X_donors
            scale = np.ones(X_treated.shape[0])
        K = X_treated.shape[0]
        V = np.ones(K)
        w = _inner_w_given_v(V, X1s, X0s, penalization=self.penalization)
        r_outer = Y_treated_pre - Y_donors_pre @ w
        r_inner = X1s - X0s @ w
        loss = float(r_outer @ r_outer)
        inner_loss = float(np.sum(V * r_inner**2))
        return {
            "w": w,
            "v": V,
            "loss": loss,
            "inner_loss": inner_loss,
            "scale": scale,
            "n_starts": 1,
            "converged": True,
            "best_start": "equal",
            "start_diagnostics": [
                {
                    "start": "equal",
                    "success": True,
                    "loss": loss,
                    "inner_loss": inner_loss,
                    "weights": w,
                    "v": V,
                }
            ],
        }

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------

    def use_default_ridge(self) -> None:
        """Set the ridge penalty to its default, 0.01 on predictors of unit
        variance.

        Predictors that are rescaled before the weights are fitted already
        have order one; pre-treatment outcomes are matched on in their own
        units, and the penalty is then 0.01 times their variance.
        """
        from ._core import default_ridge_penalty

        rescaled = (
            self._has_predictors
            or self.standardize_predictors
            or self._custom_v is not None
        )
        self.penalization = (
            0.01 if rescaled else default_ridge_penalty(self.Y_donors[self.pre_mask])
        )

    def _should_run_nested(self) -> bool:
        """Decide whether to run the outer V optimization."""
        if self.v_method in ("equal", "regression"):
            return False
        if getattr(self, "_custom_v", None) is not None:
            return False
        if self.v_method == "nested":
            return True
        # 'auto': run nested iff predictors come from covariates /
        # special predictors, not purely pre-outcome lags.
        return bool(self._has_predictors)

    def fit(self, placebo: bool = True) -> CausalResult:
        """
        Fit the Synthetic Control model.

        Parameters
        ----------
        placebo : bool, default True
            Run in-space placebo tests across all donor units.

        Returns
        -------
        CausalResult
        """
        from ._core import perfect_fit_floor, report_rmspe, rmspe_ratio

        Y_pre_treated = self.Y_treated[self.mspe_mask]
        Y_pre_donors = self.Y_donors[self.mspe_mask]

        if self.v_method == "regression" and not self._has_predictors:
            raise MethodIncompatibility(
                "synth(v_method='regression') weights predictors by how well "
                "they explain the pre-treatment outcomes, so it needs "
                "predictors other than those outcomes themselves.",
                recovery_hint=(
                    "Pass covariates= or special_predictors=, or leave "
                    "v_method='auto' for the outcome-only fit."
                ),
                diagnostics={"v_method": self.v_method},
            )

        run_nested = self._should_run_nested()
        solver_out = self._solve_weights(
            Y_pre_treated,
            Y_pre_donors,
            self.X_treated,
            self.X_donors,
            run_nested=run_nested,
        )
        weights = solver_out["w"]
        V = solver_out["v"]

        # Synthetic control trajectory
        Y_synth = self.Y_donors @ weights  # (T,)

        # Treatment effect (gap)
        gap = self.Y_treated - Y_synth  # (T,)
        gap_post = gap[self.post_mask]
        gap_pre = gap[self.pre_mask]

        # Average treatment effect on treated (post-period)
        att = float(np.mean(gap_post))

        # Pre-treatment MSPE (fit quality)
        pre_mspe = float(np.mean(gap_pre**2))

        # --- Placebo inference ---
        # One threshold for "exact pre-treatment fit", the same for the
        # treated unit and every placebo.
        fit_floor = perfect_fit_floor(
            self.Y_treated[self.pre_mask], self.Y_donors[self.pre_mask]
        )
        post_mspe = float(np.mean(gap_post**2))
        ratio_treated = rmspe_ratio(post_mspe, pre_mspe, fit_floor)

        placebo_result: Dict[str, Any] = {}
        if placebo and len(self.donor_units) >= 2:
            placebo_result = self._run_placebos()

        placebo_atts = placebo_result.get("atts", [])

        # P-value from placebo distribution
        if len(placebo_atts) > 0:
            from ._core import placebo_rank_pvalue

            # Rank of the treated post/pre RMSPE ratio among itself and
            # the placebos, divided by J+1 (ADH 2010).
            pvalue = placebo_rank_pvalue(ratio_treated, placebo_result["ratios"])

            se = float(np.std(placebo_atts)) if len(placebo_atts) > 1 else 0.0
            # Constant-effect confidence interval dual to that p-value.
            from ._core import placebo_inversion_ci

            ci_permutation = placebo_inversion_ci(
                gap,
                placebo_result["gaps"],
                np.asarray(placebo_result["weights"])[:, 0],
                self.pre_mask,
                self.post_mask,
                alpha=self.alpha,
                floor=fit_floor,
            )
        else:
            ci_permutation = None
            pvalue = np.nan
            se = float(np.std(gap_post)) / max(np.sqrt(len(gap_post)), 1)

        z_crit = stats.norm.ppf(1 - self.alpha / 2)
        ci_normal = (att - z_crit * se, att + z_crit * se)
        # Report the interval that the reported p-value implies. The normal
        # approximation around the placebo spread is kept as a fallback
        # (no usable placebos, perfect pre-fit, or every constant effect
        # rejected) and in ``model_info['ci_normal']``.
        if ci_permutation is not None and not np.isnan(ci_permutation).any():
            ci = (float(ci_permutation[0]), float(ci_permutation[1]))
            ci_method = "placebo_inversion"
        else:
            ci = ci_normal
            ci_method = "placebo_sd"

        # --- Weight table ---
        weight_df = (
            pd.DataFrame(
                {
                    "unit": self.donor_units,
                    "weight": weights,
                }
            )
            .sort_values("weight", ascending=False)
            .reset_index(drop=True)
        )
        weight_df = weight_df[weight_df["weight"] > 1e-6]

        # --- Gap table ---
        gap_df = pd.DataFrame(
            {
                "time": self.times,
                "treated": self.Y_treated,
                "synthetic": Y_synth,
                "gap": gap,
                "post_treatment": self.post_mask,
            }
        )

        # --- Predictor V table (ADH diagnostic) ---
        v_df = pd.DataFrame(
            {
                "predictor": self._predictor_names,
                "v_weight": V,
            }
        )

        # --- Predictor balance table (treated vs synthetic on matching vars) ---
        X_synth = self.X_donors @ weights
        predictor_balance_df = pd.DataFrame(
            {
                "predictor": self._predictor_names,
                "treated": self.X_treated,
                "synthetic": X_synth,
                "donor_mean": self.X_donors.mean(axis=1),
            }
        )

        # --- Weight-concentration diagnostics ---
        w_active = weights[weights > 1e-6]
        hhi = float(np.sum(weights**2))
        n_effective = 1.0 / hhi if hhi > 0 else 0.0

        # --- Multi-start solver diagnostics ---
        start_diagnostics = solver_out.get("start_diagnostics", [])
        start_diag_rows = []
        start_weight_rows = []
        start_v_rows = []
        finite_losses = [
            float(item["loss"])
            for item in start_diagnostics
            if np.isfinite(float(item.get("loss", np.inf)))
        ]
        best_start_loss = min(finite_losses) if finite_losses else np.nan
        # 1e-4 of the best loss, and when that is (close to) zero 1e-9 of the
        # variation of the outcome the loss is measured on.
        pre_variation = float(np.sum((Y_pre_treated - Y_pre_treated.mean()) ** 2))
        loss_tol = (
            max(1e-9 * pre_variation, abs(best_start_loss) * 1e-4)
            if finite_losses
            else np.nan
        )
        weight_class_l1_tol = 1e-4
        near_best_weights = []
        for item in start_diagnostics:
            loss = float(item.get("loss", np.inf))
            start_name = str(item.get("start", ""))
            start_weights = np.asarray(item.get("weights", []), dtype=float)
            start_v = np.asarray(item.get("v", []), dtype=float)
            near_best = bool(np.isfinite(loss) and loss <= best_start_loss + loss_tol)
            if near_best and start_weights.size == len(self.donor_units):
                near_best_weights.append(start_weights)
            start_diag_rows.append(
                {
                    "start": start_name,
                    "success": bool(item.get("success", False)),
                    "loss": loss,
                    "inner_loss": float(item.get("inner_loss", np.nan)),
                    "near_best": near_best,
                    "n_active_donors": (
                        int(np.sum(start_weights > 1e-6)) if start_weights.size else 0
                    ),
                    "weight_hhi": (
                        float(np.nansum(start_weights**2))
                        if start_weights.size
                        else np.nan
                    ),
                }
            )
            if start_weights.size == len(self.donor_units):
                for donor, weight in zip(self.donor_units, start_weights):
                    start_weight_rows.append(
                        {
                            "start": start_name,
                            "unit": donor,
                            "weight": float(weight),
                            "loss": loss,
                            "near_best": near_best,
                        }
                    )
            if start_v.size == len(self._predictor_names):
                for predictor, v_weight in zip(self._predictor_names, start_v):
                    start_v_rows.append(
                        {
                            "start": start_name,
                            "predictor": predictor,
                            "v_weight": float(v_weight),
                            "loss": loss,
                            "near_best": near_best,
                        }
                    )

        solver_start_diagnostics = pd.DataFrame(start_diag_rows)
        solver_start_weights = pd.DataFrame(start_weight_rows)
        solver_start_v_weights = pd.DataFrame(start_v_rows)
        near_best_weight_l1_max = 0.0
        weight_class_reps: list[np.ndarray] = []
        for candidate in near_best_weights:
            if weight_class_reps:
                near_best_weight_l1_max = max(
                    near_best_weight_l1_max,
                    max(
                        float(np.sum(np.abs(candidate - rep)))
                        for rep in weight_class_reps
                    ),
                )
            if not any(
                float(np.sum(np.abs(candidate - rep))) <= weight_class_l1_tol
                for rep in weight_class_reps
            ):
                weight_class_reps.append(candidate)

        # Uniqueness of the donor weights. The nested search compares the
        # weight classes its starts land on. With V fixed (equal or
        # regression V) there is one start, so that comparison is vacuous:
        # certify the solution of the convex W problem directly (KKT plus
        # the optimal face). Through 1.42.1 a single start was reported as
        # unique, and sp.validation_scope credited reference rows that hold
        # only for unique weights to fits whose weights were not.
        if run_nested and not str(solver_out.get("best_start")).startswith("global"):
            weight_uniqueness = "multistart"
            weights_nonunique: Optional[bool] = bool(
                len(weight_class_reps) > 1 and near_best_weight_l1_max > 1e-3
            )
        else:
            from ._core import simplex_weights_unique

            sqrt_v = np.sqrt(np.maximum(np.asarray(V, dtype=float), 0.0))
            scale_v = np.asarray(solver_out["scale"], dtype=float)
            unique = simplex_weights_unique(
                sqrt_v * (self.X_treated / scale_v),
                sqrt_v[:, None] * (self.X_donors / scale_v[:, None]),
                weights,
                penalization=self.penalization,
            )
            weight_uniqueness = "kkt" if unique is not None else "uncertified"
            weights_nonunique = None if unique is None else not unique

        if solver_out.get("in_predictor_hull") is True and (
            self.perfect_fit == "legacy"
        ):
            # Documented under ``perfect_fit``, but it used to be silent:
            # one covariate and 38 donors returned 36 non-zero weights and
            # a pre-period RMSPE seven times the outcome-only fit.
            warnings.warn(
                "The predictors do not pin down the donor weights: the "
                "treated unit lies inside the convex hull of the donors' "
                "predictors, so infinitely many weight vectors fit them "
                "exactly and the minimum-norm one is returned. The "
                "pre-treatment outcome path was not part of the fit unless "
                "listed. Add pre-treatment outcomes through "
                "special_predictors=[(outcome, [periods], 'mean'), ...], or "
                "pass perfect_fit='exact_balance' to choose, among the "
                "exactly balancing weights, the ones that track the "
                "pre-treatment outcome best. See "
                "model_info['in_predictor_hull'].",
                UserWarning,
                stacklevel=2,
            )

        # --- Model info ---
        model_info: Dict[str, Any] = {
            "backend": "native",
            "validation_tier": "identification_dependent_native",
            "reference_backend": "Synth",
            "validation_note": (
                "Native classical SCM is certified on uniquely identified "
                "synthetic-control DGPs. Empirical applications with "
                "non-unique V/W solutions are treated as T4 non-uniqueness "
                "disclosures; use "
                "backend='synth' when exact R Synth numbers are required."
            ),
            "n_donors": len(self.donor_units),
            "n_pre_periods": int(self.pre_mask.sum()),
            "n_post_periods": int(self.post_mask.sum()),
            "pre_treatment_mspe": report_rmspe(pre_mspe, fit_floor, root=False),
            "pre_treatment_rmse": report_rmspe(pre_mspe, fit_floor, root=True),
            "penalization": self.penalization,
            "treatment_time": self.treatment_time,
            "treated_unit": self.treated_unit,
            "weights": weight_df,
            "v_weights": v_df,
            "predictor_balance": predictor_balance_df,
            "gap_table": gap_df,
            "Y_synth": Y_synth,
            "Y_treated": self.Y_treated,
            "times": self.times,
            "v_method": (
                "custom"
                if self._custom_v is not None
                else (
                    "regression"
                    if self.v_method == "regression"
                    else "nested" if run_nested else "equal"
                )
            ),
            "n_starts": solver_out["n_starts"],
            # a non-finite loss is not a converged fit, whatever the
            # optimiser's own flag says
            "converged": (
                solver_out["converged"] if np.isfinite(solver_out["loss"]) else False
            ),
            "perfect_fit": self.perfect_fit,
            "v_search": self.v_search if run_nested else None,
            # None on the equal-V path (no predictor hull) or if the LP
            # check did not finish.
            "in_predictor_hull": solver_out.get("in_predictor_hull"),
            "v_identified": solver_out.get("v_identified"),
            "solver_best_start": solver_out.get("best_start"),
            "solver_start_diagnostics": solver_start_diagnostics,
            "solver_start_weights": solver_start_weights,
            "solver_start_v_weights": solver_start_v_weights,
            "solver_best_loss": best_start_loss,
            "solver_near_best_loss_tol": loss_tol,
            "solver_near_best_start_count": int(len(near_best_weights)),
            "solver_weight_class_l1_tol": weight_class_l1_tol,
            "solver_near_best_weight_l1_max": near_best_weight_l1_max,
            "solver_near_best_weight_class_count": int(len(weight_class_reps)),
            # True / False, or None when nothing certified it (see above)
            "weight_solution_nonunique": weights_nonunique,
            "weight_uniqueness_method": weight_uniqueness,
            "n_active_donors": int(len(w_active)),
            "weight_hhi": hhi,
            "effective_n_donors": n_effective,
        }
        model_info.update(getattr(self, "_dropped_donors", {}))
        if self._custom_v is not None:
            # Stata reports V normalised to sum to one; the predictors were
            # divided by their standard deviations across units.
            model_info["custom_v"] = (self._custom_v / self._custom_v.sum()).tolist()
            model_info["predictor_scale"] = np.asarray(
                solver_out["scale"], dtype=float
            ).tolist()

        if len(placebo_atts) > 0:
            model_info["placebo_atts"] = placebo_atts
            model_info["placebo_pre_mspes"] = placebo_result["pre_mspes"]
            model_info["placebo_ratios"] = placebo_result["ratios"]
            model_info["placebo_gaps"] = placebo_result["gaps"]
            model_info["placebo_units"] = placebo_result["units"]
            model_info["placebo_weights"] = placebo_result["weights"]
            model_info["placebo_failures"] = placebo_result["failures"]
            model_info["placebo_n_jobs"] = placebo_result["n_jobs"]
            model_info["placebo_parallel_fallback"] = placebo_result[
                "parallel_fallback"
            ]
            model_info["treated_ratio"] = ratio_treated
            model_info["n_placebos"] = len(placebo_atts)
            model_info["ci_normal"] = ci_normal
            model_info["ci_method"] = ci_method
            if ci_permutation is not None:
                model_info["ci_permutation"] = ci_permutation
                model_info["ci_permutation_lower"] = ci_permutation[0]
                model_info["ci_permutation_upper"] = ci_permutation[1]

        return CausalResult(
            method="Synthetic Control Method",
            estimand="ATT",
            estimate=att,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=self.alpha,
            n_obs=len(self.Y_treated),
            detail=weight_df,
            model_info=model_info,
            _citation_key="synth",
        )

    def _run_placebos(self) -> Dict[str, Any]:
        """
        Run placebo SCM for each donor unit (in-space placebo).

        Placebo predictor matrices are rebuilt per unit so covariates /
        special predictors are re-averaged on the right unit set.

        Returns
        -------
        dict with keys
            atts, pre_mspes, post_mspes, ratios : list
            gaps : np.ndarray (T, n_placebos)
            units : list
        """
        from ._core import perfect_fit_floor

        atts: List[float] = []
        pre_mspes: List[float] = []
        post_mspes: List[float] = []
        ratios: List[float] = []
        gap_trajectories: List[np.ndarray] = []
        weight_rows: List[np.ndarray] = []
        units: List[Any] = []
        failed: List[Dict[str, str]] = []

        common = {
            "Y_all": np.column_stack([self.Y_treated[:, np.newaxis], self.Y_donors]),
            # Placebo predictor matrix: column 0 = treated, 1..J = donors
            "X_all": np.column_stack([self.X_treated[:, None], self.X_donors]),
            "pre_mask": self.pre_mask,
            "post_mask": self.post_mask,
            "mspe_mask": self.mspe_mask,
            "has_predictors": self._has_predictors,
            "run_nested": self._should_run_nested(),
            "fit_floor": perfect_fit_floor(
                self.Y_treated[self.pre_mask], self.Y_donors[self.pre_mask]
            ),
        }
        n_placebos = len(self.donor_units)
        n_workers = min(self.n_jobs, n_placebos)
        parallel_fallback: Optional[str] = None
        outcomes: Optional[List[Dict[str, Any]]] = None

        if n_workers > 1:
            # Workers receive ``_solve_weights`` itself bound to a picklable
            # stand-in carrying only the solver settings it reads, so the
            # parallel path executes exactly the serial code.
            settings = SimpleNamespace(
                standardize_predictors=self.standardize_predictors,
                n_random_starts=self.n_random_starts,
                penalization=self.penalization,
                perfect_fit=self.perfect_fit,
                v_search=self.v_search,
                v_method=self.v_method,
                _custom_v=self._custom_v,
            )
            task = functools.partial(
                _placebo_one,
                solve=functools.partial(SyntheticControl._solve_weights, settings),
                **common,
            )
            try:
                outcomes = _map_in_processes(task, n_placebos, n_workers)
            except Exception as exc:
                parallel_fallback = f"{type(exc).__name__}: {exc}"
                warnings.warn(
                    f"Parallel placebo loop failed ({parallel_fallback}); "
                    "fell back to serial (n_jobs=1). See "
                    "model_info['placebo_parallel_fallback'].",
                    RuntimeWarning,
                    stacklevel=3,
                )
                outcomes = None
        if outcomes is None:
            n_workers = 1
            task = functools.partial(_placebo_one, solve=self._solve_weights, **common)
            outcomes = [task(i) for i in range(n_placebos)]

        for i, (placebo_unit, out) in enumerate(zip(self.donor_units, outcomes)):
            if out["ok"]:
                atts.append(out["att"])
                pre_mspes.append(out["pre_mspe"])
                post_mspes.append(out["post_mspe"])
                ratios.append(out["ratio"])
                gap_trajectories.append(out["gap"])
                # weights over [treated] + donors, NaN in the unit's own place
                weight_rows.append(np.insert(out["w"], i + 1, np.nan))
                units.append(placebo_unit)
            else:
                # A dropped placebo shrinks the permutation distribution
                # and moves the p-value, so it must not vanish silently.
                failed.append(
                    {
                        "unit": placebo_unit,
                        "error_type": out["error_type"],
                        "message": out["message"],
                    }
                )

        if failed:
            warnings.warn(
                f"{len(failed)} of {len(self.donor_units)} in-space placebo "
                "fits failed and were dropped; the placebo p-value is "
                f"computed over {len(units)} placebos. See "
                "model_info['placebo_failures'].",
                RuntimeWarning,
                stacklevel=3,
            )

        gaps = (
            np.column_stack(gap_trajectories)
            if gap_trajectories
            else np.empty((len(self.times), 0))
        )

        return {
            "atts": atts,
            "pre_mspes": pre_mspes,
            "post_mspes": post_mspes,
            "ratios": ratios,
            "gaps": gaps,
            "units": units,
            "weights": pd.DataFrame(
                np.array(weight_rows).reshape(len(units), n_placebos + 1),
                index=units,
                columns=[self.treated_unit] + list(self.donor_units),
            ),
            "failures": failed,
            "n_jobs": n_workers,
            "parallel_fallback": parallel_fallback,
        }


def _placebo_one(
    i: int,
    *,
    solve: Any,
    Y_all: np.ndarray,
    X_all: np.ndarray,
    pre_mask: np.ndarray,
    post_mask: np.ndarray,
    has_predictors: bool,
    run_nested: bool,
    mspe_mask: Optional[np.ndarray] = None,
    fit_floor: float = 0.0,
) -> Dict[str, Any]:
    """Fit the in-space placebo for donor ``i`` (column ``i + 1``).

    Module-level so the parallel placebo loop can pickle it. Returns the
    placebo's statistics, or its failure (never raises), so both loops
    report failures identically.
    """
    from ._core import rmspe_ratio

    idx_placebo = i + 1  # treated at column 0
    Y_placebo = Y_all[:, idx_placebo]
    donor_idx = [j for j in range(Y_all.shape[1]) if j != idx_placebo]
    Y_placebo_donors = Y_all[:, donor_idx]

    Y_pre_p = Y_placebo[pre_mask]
    Y_pre_d = Y_placebo_donors[pre_mask]

    # Swap predictor columns accordingly
    X_placebo = X_all[:, idx_placebo]
    X_placebo_donors = X_all[:, donor_idx]
    # When no covariates were given, X = pre-outcome of the
    # placebo unit (which just swapped).
    if not has_predictors:
        X_placebo = Y_pre_p
        X_placebo_donors = Y_pre_d
    if mspe_mask is not None:
        # the outcome rows the weights are fitted to (mspe_period=)
        Y_pre_p = Y_placebo[mspe_mask]
        Y_pre_d = Y_placebo_donors[mspe_mask]

    try:
        sol = solve(
            Y_pre_p,
            Y_pre_d,
            X_placebo,
            X_placebo_donors,
            run_nested=run_nested,
        )
        w = sol["w"]
        synth_p = Y_placebo_donors @ w
        gap_p = Y_placebo - synth_p

        pre_mspe_p = float(np.mean(gap_p[pre_mask] ** 2))
        post_mspe_p = float(np.mean(gap_p[post_mask] ** 2))
        att_p = float(np.mean(gap_p[post_mask]))
        ratio_p = rmspe_ratio(post_mspe_p, pre_mspe_p, fit_floor)
    except Exception as exc:
        return {"ok": False, "error_type": type(exc).__name__, "message": str(exc)}
    return {
        "ok": True,
        "att": att_p,
        "pre_mspe": pre_mspe_p,
        "post_mspe": post_mspe_p,
        "ratio": ratio_p,
        "gap": gap_p,
        "w": np.asarray(w, dtype=np.float64),
    }


def _map_in_processes(task: Any, n_tasks: int, n_workers: int) -> List[Any]:
    """Run ``task(i)`` for ``i in range(n_tasks)`` in spawned processes.

    ``spawn`` rather than the platform default so behaviour is the same on
    Linux, macOS and Windows and never forks a multithreaded parent.
    Results come back in task order.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        return list(pool.map(task, range(n_tasks)))


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------


def synthplot(
    result: CausalResult,
    type: str = "trajectory",
    ax: Any = None,
    figsize: tuple[float, float] = (10, 7),
    title: Optional[str] = None,
) -> tuple[Any, Any]:
    """
    Standard synthetic control plots.

    Parameters
    ----------
    result : CausalResult
        Result from ``synth()`` or ``sdid()``.
    type : str, default 'trajectory'
        Plot type:
        - 'trajectory': treated vs synthetic over time
        - 'gap': treatment effect (gap) over time
        - 'both': two-panel (trajectory + gap)
    ax : matplotlib Axes, optional
        Only used for 'trajectory' or 'gap'. Ignored for 'both'.
    figsize : tuple
    title : str, optional

    Returns
    -------
    (fig, ax) or (fig, axes) for 'both'
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required. Install: pip install matplotlib")

    mi = result.model_info
    gap_df = mi.get("gap_table")
    if gap_df is None:
        raise MethodIncompatibility(
            "No gap_table in model_info. Use synth() result.",
            alternative_functions=["sp.synth"],
        )

    times = gap_df["time"].values
    treated = gap_df["treated"].values
    synthetic = gap_df["synthetic"].values
    gap = gap_df["gap"].values
    treatment_time = mi.get("treatment_time")
    treated_unit = mi.get("treated_unit", "Treated")

    if type == "both":
        fig, axes = plt.subplots(
            2, 1, figsize=(figsize[0], figsize[1] * 1.3), sharex=True
        )
        # Top: trajectory
        _trajectory_panel(
            axes[0], times, treated, synthetic, treatment_time, treated_unit
        )
        # Bottom: gap
        _gap_panel(axes[1], times, gap, treatment_time)
        fig.suptitle(title or f"Synthetic Control: {treated_unit}", fontsize=14, y=1.01)
        fig.tight_layout()
        return fig, axes

    if type == "gap":
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()
        _gap_panel(ax, times, gap, treatment_time)
        ax.set_title(title or f"Gap Plot: {treated_unit}", fontsize=13)
        fig.tight_layout()
        return fig, ax

    # Default: trajectory
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    _trajectory_panel(ax, times, treated, synthetic, treatment_time, treated_unit)
    ax.set_title(title or f"Synthetic Control: {treated_unit}", fontsize=13)
    fig.tight_layout()
    return fig, ax


def _trajectory_panel(
    ax: Any,
    times: Any,
    treated: Any,
    synthetic: Any,
    treatment_time: Any,
    treated_unit: Any,
) -> None:
    ax.plot(times, treated, color="#2C3E50", linewidth=2, label=str(treated_unit))
    ax.plot(
        times,
        synthetic,
        color="#E74C3C",
        linewidth=2,
        linestyle="--",
        label="Synthetic",
    )
    if treatment_time is not None:
        ax.axvline(
            x=treatment_time,
            color="gray",
            linestyle=":",
            linewidth=1,
            alpha=0.7,
            label="Treatment",
        )
    ax.set_ylabel("Outcome", fontsize=11)
    ax.legend(fontsize=10, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _gap_panel(ax: Any, times: Any, gap: Any, treatment_time: Any) -> None:
    ax.plot(times, gap, color="#2C3E50", linewidth=2)
    ax.fill_between(times, 0, gap, alpha=0.15, color="#3498DB")
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    if treatment_time is not None:
        ax.axvline(
            x=treatment_time, color="gray", linestyle=":", linewidth=1, alpha=0.7
        )
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Gap (Treated - Synthetic)", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ------------------------------------------------------------------
# Citation
# ------------------------------------------------------------------

# Add to CausalResult citation registry
CausalResult._CITATIONS["synth"] = (
    "@article{abadie2010synthetic,\n"
    "  title={Synthetic Control Methods for Comparative Case Studies: "
    "Estimating the Effect of California's Tobacco Control Program},\n"
    "  author={Abadie, Alberto and Diamond, Alexis and Hainmueller, Jens},\n"
    "  journal={Journal of the American Statistical Association},\n"
    "  volume={105},\n"
    "  number={490},\n"
    "  pages={493--505},\n"
    "  year={2010},\n"
    "  publisher={Taylor \\& Francis}\n"
    "}"
)
