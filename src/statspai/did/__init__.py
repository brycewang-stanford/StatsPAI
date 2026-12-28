"""
Difference-in-Differences (DID) module for StatsPAI.

Provides estimators for:
- Classic 2×2 DID (two groups, two periods)
- Triple Differences / DDD (two groups, two periods, within-unit subgroup)
- Callaway & Sant'Anna (2021) — staggered DID with DR/IPW/REG
- Sun & Abraham (2021) — interaction-weighted event study
- Synthetic DID (Arkhangelsky et al. 2021)
- Goodman-Bacon (2021) — TWFE decomposition diagnostic
- Honest DID (Rambachan & Roth 2023) — parallel trends sensitivity
- de Chaisemartin & D'Haultfoeuille (2020) — DID with treatment switching
- Borusyak, Jaravel & Spiess (2024) — imputation DID estimator
- Stacked DID (Cengiz, Dube, Lindner & Zipperer, 2019)
- did_analysis() — one-call DID workflow
- Wooldridge (2021) — extended TWFE with cohort × time interactions
- Sant'Anna & Zhao (2020) — doubly robust DID
- TWFE decomposition — Bacon (2021) + de Chaisemartin–D'Haultfoeuille (2020) weights
"""

from __future__ import annotations

import warnings
from numbers import Real
from typing import Any, Dict, List, Literal, Optional, Sequence, cast

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import MissingPolicy, checks_input
from ..core._call_record import records_call
from ..core.results import CausalResult
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    DataInsufficient,
    MethodIncompatibility,
)
from . import _cs_conventions as _conv
from ._absorbing import AbsorbingCheck, check_absorbing
from ._core import require_bool as _require_bool
from ._equivalence import EquivalenceResult, pretrend_equivalence, pretrends_equivalence
from ._staggered_rollout import (
    StaggeredRolloutResult,
    staggered_cs,
    staggered_rollout,
    staggered_sa,
)
from ._validate import known_treatment_status
from ._workflow_spec import DiDStep, did_protocol
from ._xtevent_smpath import xtevent_smpath
from .aggte import aggte
from .analysis import DIDAnalysis, did_analysis
from .bacon import bacon_decomposition
from .balance import DiDBalanceResult, did_balance
from .bjs_inference import bjs_pretrend_joint
from .calibrated_simulation import DidSimulationStudy, did_calibrated_simulation
from .callaway_santanna import callaway_santanna
from .cdlz_bunching import cdlz_bunching
from .cgs_continuous import ContinuousDoseResult, cgs_continuous_did
from .cic import cic
from .cohort_anchored import cohort_anchored_event_study
from .continuous_did import continuous_did
from .cs_jackknife import cs_jackknife
from .ddd import ddd
from .design_audit import (
    DiDClusterDiagnostics,
    DiDDesignContract,
    did_cluster_diagnostics,
    did_design_contract,
)
from .design_robust import design_robust_event_study
from .did_2x2 import did_2x2
from .did_bcf import did_bcf
from .did_forest import DIDForestResult, did_forest
from .did_imputation import did_imputation
from .did_multiplegt import did_multiplegt
from .did_multiplegt_stat import did_multiplegt_stat
from .didregress import didregress
from .es_convention import (
    EventStudyConventionResult,
    compare_event_study_conventions,
    event_study_convention,
)
from .es_inference import event_study_vcov, uniform_bands
from .event_study import event_study
from .few_treated import did_few_treated
from .functional_form import (
    DistributionalDiDResult,
    FunctionalFormResult,
    distributional_did,
    functional_form_test,
)
from .fuzzy_did import FuzzyDiDResult, fuzzy_did
from .gardner_2s import did_2stage, gardner_did
from .harvest import HarvestDIDResult, harvest_did
from .honest_did import (
    breakdown_m,
    honest_did,
    honest_did_from_moments,
    honest_did_from_result,
)
from .influence import aggte_from_influence, influence_functions
from .jwdid import jwdid
from .misclassified import did_misclassified
from .overlap_did import dl_propensity_score, overlap_weighted_did
from .placebo_dates import assign_placebo_dates
from .plots import bacon_plot, cohort_event_study_plot, did_plot, did_summary_plot
from .plots import event_study_plot as enhanced_event_study_plot
from .plots import (
    ggdid,
    group_time_plot,
    panel_view,
    parallel_trends_plot,
    sensitivity_plot,
    treatment_rollout_plot,
)
from .pmatch import panel_match
from .pretrends import (
    SensitivityResult,
    pretrends_power,
    pretrends_slope_for_power,
    pretrends_summary,
    pretrends_test,
    sensitivity_rr,
)
from .report import CSReport, cs_report
from .robustness_pipeline import (
    ParallelTrendsRobustnessResult,
    parallel_trends_robustness,
)
from .spillover_rings import SpilloverRingResult, spillover_did
from .stacked_did import stacked_did
from .summary import (
    did_report,
    did_summary,
    did_summary_to_latex,
    did_summary_to_markdown,
)
from .sun_abraham import sun_abraham
from .twowayfeweights import twowayfeweights
from .wooldridge_did import drdid, etwfe, etwfe_emfx, twfe_decomposition, wooldridge_did
from .workflow import DiDWorkflow, did_workflow
from .xtevent import xtevent

bjs = did_imputation
borusyak_jaravel_spiess = did_imputation

_SDIDSeMethod = Literal["placebo", "bootstrap", "jackknife"]


class DIDInputTypeError(MethodIncompatibility, TypeError):
    """DID input type error that preserves the historical TypeError catch."""


def _require_dataframe(data: Any) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise DIDInputTypeError(
            f"'data' must be a pandas DataFrame, got {type(data).__name__}.",
            recovery_hint="Pass DID data as a pandas DataFrame.",
            diagnostics={"argument": "data", "type": type(data).__name__},
        )
    if data.empty:
        raise DataInsufficient(
            "DataFrame is empty — no observations for DID.",
            recovery_hint="Provide non-empty DID data after filtering.",
            diagnostics={"argument": "data", "n_rows": 0},
        )
    return data


def _require_column_name(name: Any, *, argument: str) -> str:
    if not isinstance(name, str) or not name:
        raise MethodIncompatibility(
            f"`{argument}` must be a non-empty column name string.",
            recovery_hint=(
                f"Pass the name of an existing DataFrame column for `{argument}`."
            ),
            diagnostics={"argument": argument, "type": type(name).__name__},
        )
    return name


def _coerce_optional_columns(
    columns: Optional[Sequence[str] | str],
    *,
    argument: str,
) -> Optional[List[str]]:
    if columns is None:
        return None
    if isinstance(columns, str):
        out = [columns]
    else:
        try:
            out = list(columns)
        except TypeError as exc:
            raise MethodIncompatibility(
                f"`{argument}` must be a column name or a sequence of column names.",
                recovery_hint=f"Pass `{argument}` as 'x' or ['x1', 'x2'].",
                diagnostics={"argument": argument, "type": type(columns).__name__},
            ) from exc
    return [_require_column_name(col, argument=argument) for col in out]


def _require_string_option(value: Any, *, argument: str) -> str:
    if not isinstance(value, str) or not value:
        raise MethodIncompatibility(
            f"`{argument}` must be a non-empty string.",
            recovery_hint=f"Pass a supported string value for `{argument}`.",
            diagnostics={"argument": argument, "type": type(value).__name__},
        )
    return value


def _require_alpha(alpha: Any) -> float:
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
        raise MethodIncompatibility(
            "`alpha` must be a finite number in (0, 1).",
            recovery_hint="Pass a significance level such as alpha=0.05.",
            diagnostics={"argument": "alpha", "value": alpha},
        )
    out = float(alpha)
    if not np.isfinite(out) or not (0.0 < out < 1.0):
        raise MethodIncompatibility(
            "`alpha` must be a finite number in (0, 1).",
            recovery_hint="Pass a significance level such as alpha=0.05.",
            diagnostics={"argument": "alpha", "value": alpha},
        )
    return out


def _require_int_at_least(value: Any, *, argument: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"`{argument}` must be an integer >= {minimum}.",
            recovery_hint=f"Pass an integer value for `{argument}`.",
            diagnostics={"argument": argument, "value": value},
        )
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{argument}` must be an integer >= {minimum}.",
            recovery_hint=f"Pass an integer value for `{argument}`.",
            diagnostics={"argument": argument, "type": type(value).__name__},
        ) from exc
    if out < minimum:
        raise MethodIncompatibility(
            f"`{argument}` must be an integer >= {minimum}.",
            recovery_hint=f"Increase `{argument}` to at least {minimum}.",
            diagnostics={"argument": argument, "value": value},
        )
    return out


def _indicator_to_cohort(
    data: pd.DataFrame, *, treat: str, id: str, time: str
) -> pd.Series:
    """Map a 0/1 treatment indicator to the first-treatment-period cohort.

    Never-treated units get 0 (the R ``did`` convention). Raises when the
    indicator is not absorbing (a unit switches back to 0), because then
    no single first-treatment period exists and the user has to say
    which estimator they mean.
    """
    d = data[[id, time, treat]].copy()
    d[treat] = known_treatment_status(
        d, unit=id, time=time, treat=treat, function="sp.did"
    )
    first = d[d[treat] == 1].groupby(id)[time].min().rename("_first")
    merged = d.merge(first, left_on=id, right_index=True, how="left")
    # Absorbing check: once treated, a unit must stay treated.
    post = merged["_first"].notna() & (merged[time] >= merged["_first"])
    if bool(((merged[treat] == 0) & post).any()):
        raise MethodIncompatibility(
            f"Treatment indicator {treat!r} switches back to 0 after "
            "treatment, so no first-treatment period can be derived for "
            "the staggered estimator.",
            recovery_hint=(
                "A treatment that switches off needs an estimator that takes "
                "the 0/1 path: sp.did_multiplegt_dyn (no restriction on "
                "carry-over; by_path= separates the paths), "
                "sp.lp_did(nonabsorbing=L) or sp.lp_did(first_treatment=True), "
                "sp.fect, sp.panel_match. sp.check_absorbing counts the "
                "reversals. If the reversals are coding errors, fix them and "
                "pass a first-treatment-period (cohort) column as treat=."
            ),
            diagnostics={"treat": treat},
        )
    cohort = merged["_first"].fillna(0)
    cohort.index = data.index
    return cohort


_DESIGN_DID_METHODS = frozenset({"2x2", "callaway_santanna", "cs"})


def _refuse_did_design(method: str, aggregation: Optional[str]) -> None:
    """``design=`` reaches only the estimators with a survey variance."""
    if method not in _DESIGN_DID_METHODS:
        raise MethodIncompatibility(
            f"sp.did: design= (a complex survey design) is implemented for "
            f"method='2x2' and method='cs' only; got method={method!r}. "
            "The other DID estimators have no survey-linearisation variance, "
            "and ignoring the strata and PSUs would understate the SE.",
            recovery_hint="Use method='2x2' (two periods) or method='cs' "
            "(staggered panel), or drop design= and pass weights= / cluster=.",
            diagnostics={"method": method},
            alternative_functions=["sp.did_2x2", "sp.callaway_santanna"],
        )
    if aggregation is not None:
        raise MethodIncompatibility(
            "sp.did: aggregation= re-aggregates ATT(g,t) through sp.aggte, "
            "which has no survey-design variance. A design= fit already "
            "reports the simple ATT as its headline and the event study in "
            "model_info['event_study'], both with design standard errors.",
            recovery_hint="Drop aggregation=; read result.estimate (simple "
            "ATT) and result.model_info['event_study'] (dynamic).",
            diagnostics={"aggregation": aggregation},
        )


#: sp.did methods whose estimator takes ``parity=`` (and where it goes).
_PARITY_METHODS = frozenset(
    {"2x2", "callaway_santanna", "cs", "sun_abraham", "sa", "sunab"}
)

#: sp.did methods whose estimator takes ``crit_dist=``, with the value that
#: ``crit_dist='legacy'`` stands for there (the default before 1.41, for
#: ``ddd`` before 1.62).
_CRIT_LEGACY = {
    "2x2": "residual",
    "ddd": "residual",
    "sun_abraham": "normal",
    "sa": "normal",
    "sunab": "normal",
}


def _did2s_alias(data: pd.DataFrame, **kwargs: Any) -> CausalResult:
    """``did_2x2`` for ``sp.did(method='did2s')``.

    Same estimate. When the data are not two groups by two periods, the
    error says that this is not Gardner's estimator and where that one is.
    """
    try:
        return did_2x2(data, **kwargs)
    except MethodIncompatibility as exc:
        if "n_unique_values" not in exc.diagnostics:
            raise
        raise MethodIncompatibility(
            "sp.did(method='did2s') runs the 2x2 estimator, not Gardner's "
            f"two-stage estimator. {exc.args[0]}",
            recovery_hint=(
                "For the two-stage estimator of R / Stata did2s call "
                "sp.gardner_did(data, y=, group=<unit>, time=, "
                "first_treat=<first treated period, 0 if never treated>)."
            ),
            diagnostics={**exc.diagnostics, "method": "did2s"},
            alternative_functions=["sp.gardner_did", "sp.did_imputation"],
        ) from exc


@records_call("did")
@accepts_aliases(
    _strict=True, unit="id", controls="covariates", outcome="y", treatment="treat"
)
@checks_input("did", outcome=("y",), nan_ok=("treat",), inf_ok=("treat",))
@_conv.track_explicit
def did(
    data: pd.DataFrame,
    y: str,
    treat: str,
    time: str,
    id: Optional[str] = None,
    covariates: Optional[Any] = None,
    method: str = "auto",
    estimator: str = "dr",
    control_group: str = "nevertreated",
    base_period: str = "universal",
    cluster: Optional[str] = None,
    robust: bool = True,
    alpha: float = 0.05,
    weights: Optional[str] = None,
    # DDD-specific
    subgroup: Optional[str] = None,
    # SDID-specific
    treat_unit: Any = None,
    treat_time: Any = None,
    se_method: str = "placebo",
    # CS aggte-dispatch (v0.7.1+)
    aggregation: Optional[str] = None,
    n_boot: int = 1000,
    random_state: Optional[int] = None,
    panel: bool = True,
    allow_unbalanced_panel: bool = False,
    anticipation: int = 0,
    vce: Optional[str] = None,
    wild_reps: int = 999,
    wild_weight_type: str = "rademacher",
    seed: Optional[int] = None,
    design: Any = None,
    parity: Optional[Literal["r", "stata"]] = None,
    crit_dist: Optional[str] = None,
    *,
    missing: MissingPolicy = "drop",
    **kwargs: Any,
) -> CausalResult:
    """
    Difference-in-Differences estimation.

    Unified entry point that auto-detects design type and dispatches to
    the appropriate estimator.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    treat : str
        Treatment variable. **The column semantics depend on the design** —
        one of the most common pitfalls in DID:

        - **2×2 DID** (no ``id``, two periods): a 0/1 group indicator
          (treated vs. control), identical to a standard DID dummy.
        - **Staggered DID** (Callaway–Sant'Anna, Sun–Abraham, SDID,
          Borusyak–Jaravel–Spiess, de Chaisemartin–D'Haultfœuille,
          Wooldridge etwfe): the **first treatment period** for each unit
          (aka the cohort / g-variable in R's ``did`` package). Never-treated
          units must have ``0`` (or ``NaN``), **not ``1``**. A plain 0/1
          indicator will silently be interpreted as "everyone was first
          treated in period 1," producing nonsense estimates.

        If you only have a 0/1 ``treated`` column, construct ``first_treat``
        per unit and broadcast it to all of that unit's rows::

            # First treated year per unit (NaN for never-treated units)
            first = (df.loc[df['treated'] == 1]
                       .groupby('id')['year'].min())
            df['first_treat'] = df['id'].map(first).fillna(0).astype(int)
            sp.did(df, y='y', treat='first_treat', time='year', id='id')
    time : str
        Time period variable.
    id : str, optional
        Unit identifier. Required for staggered DID and SDID.
    covariates : list of str, optional
        Covariate names for conditional parallel trends / controls.
    method : str, default 'auto'
        - ``'auto'`` — 2×2 if ``id`` is None and treatment is binary,
          else Callaway-Sant'Anna. One exception: a 0/1 group flag with a
          0/1 ``time`` and several rows per unit and period (daily data
          with a ``post`` column) is the 2×2 design too, and is estimated
          as such with standard errors clustered on ``id``.
        - ``'2x2'`` — classic two-period, two-group DID.
        - ``'ddd'`` — triple differences (requires ``subgroup``).
        - ``'callaway_santanna'`` or ``'cs'`` — staggered DID.
        - ``'sun_abraham'``, ``'sa'``, or ``'sunab'`` — IW event study.
        - ``'bjs'`` or ``'did_imputation'`` — Borusyak-Jaravel-Spiess
          imputation DID.
        - ``'sdid'`` — synthetic DID (Arkhangelsky et al. 2021).
        - ``'did2s'`` runs the ``'2x2'`` estimator. It is **not** Gardner's
          two-stage estimator (R / Stata ``did2s``), which is
          :func:`gardner_did`. With two groups and two periods the point
          estimates agree and the standard errors differ. Any other design
          raises.
    estimator : str, default 'dr'
        For staggered DID: ``'dr'`` (doubly robust), ``'ipw'``, ``'reg'``.
    control_group : str, default 'nevertreated'
        For staggered DID: ``'nevertreated'`` or ``'notyettreated'``.
    base_period : str, default 'universal'
        For staggered DID: ``'universal'`` or ``'varying'``.
    cluster : str, optional
        Cluster variable for standard errors.
    robust : bool, default True
        HC1 robust standard errors (2×2 / DDD only).
    alpha : float, default 0.05
        Significance level for confidence intervals.
    weights : str, optional
        Column name for analytical weights (e.g. population weights).
        Supported for ``'2x2'``, ``'ddd'``, and event study methods.
        Equivalent to Stata's ``[aweight=...]``.
    subgroup : str, optional
        For DDD: binary affected-subgroup indicator.
    treat_unit : optional
        For SDID: treated unit(s).
    treat_time : optional
        For SDID: treatment time.
    se_method : str, default 'placebo'
        For SDID: 'placebo', 'bootstrap', or 'jackknife'.
    aggregation : str, optional
        When set and ``method`` is Callaway–Sant'Anna, the raw ATT(g,t)
        result is passed through :func:`aggte` with ``type=aggregation``
        (``'simple'``, ``'dynamic'``, ``'group'``, or ``'calendar'``),
        delivering the aggregated ATT with Mammen multiplier-bootstrap
        uniform confidence bands in a single call.
    n_boot : int, default 1000
        Bootstrap replications for the multiplier bootstrap when
        ``aggregation`` is set.
    random_state : int, optional
        Seed for the multiplier bootstrap.
    panel : bool, default True
        Forwarded to :func:`callaway_santanna`; set ``panel=False`` for
        repeated cross-sections.
    allow_unbalanced_panel : bool, default False
        Forwarded to :func:`callaway_santanna`. ``True`` keeps units that
        are missing periods by switching to the repeated-cross-section
        estimators (R ``did::att_gt(allow_unbalanced_panel = TRUE)``)
        instead of letting them drop out cell by cell. Only consulted on
        the staggered (``method='cs'``) path.

        .. versionadded:: 1.23.0
    anticipation : int, default 0
        Forwarded to :func:`callaway_santanna`.
    design : SurveyDesign, optional
        A complex survey design from :func:`sp.svydesign` declared on the
        same rows as ``data``. Forwarded to :func:`did_2x2` (``method``
        ``'2x2'`` / ``'classic'`` / ``'twfe'``) or :func:`callaway_santanna`
        (``'cs'``, panel, analytic SEs): the design weights are the unit
        weights and the standard errors are the survey linearisation of
        the influence functions over strata / PSUs / fpc, with t
        intervals on the design df. Other methods, ``aggregation=``,
        ``weights=`` and ``cluster=`` are refused with ``design=``.
        A replicate-weight design (:func:`sp.svrepdesign`) is accepted
        too: the estimator is refitted with every replicate's weights
        and the replicate variance replaces the linearisation (R
        ``svrepdesign`` / Stata ``svy brr`` / ``svy jackknife``).

        .. versionadded:: 1.40.0
    parity : {'r', 'stata'}, optional
        Forwarded to the estimator ``method`` resolves to, which sets the
        conventions of R or Stata in one argument:
        :func:`callaway_santanna` (and :func:`aggte` when
        ``aggregation`` is set, which inherits it), :func:`sun_abraham`
        and :func:`did_2x2`. Any other method raises. Under ``parity=``,
        ``base_period`` reaches :func:`callaway_santanna` only when passed,
        so that the program's base period applies, and under
        ``parity='stata'`` the same holds for ``n_boot`` /
        ``random_state`` on the aggregation (``csdid``'s ``estat`` reports
        analytic standard errors); a value that contradicts the parity
        raises there. Otherwise ``sp.did(..., parity=p)`` is the same call
        as the estimator's with ``parity=p``.

        .. versionadded:: 1.40.1
    crit_dist : {'t', 'residual', 'normal', 'legacy'}, optional
        Critical-value rule, forwarded to :func:`did_2x2` (``'t'`` /
        ``'residual'``), :func:`ddd` (the same two) or
        :func:`sun_abraham` (``'t'`` / ``'normal'``) when ``method``
        resolves to one of them; ``sp.did(...,
        crit_dist=c)`` is then the same call as the estimator's. Left
        unset, all use ``'t'``, the Stata / fixest rule (the default
        since 1.41, for ``ddd`` since 1.62). ``'legacy'`` keeps the older
        rule of whichever estimator runs (``'residual'`` / ``'normal'``) and
        is a no-op for the methods without the option and under ``parity=``, so it can be
        passed before the method is known. Any other value with a method that has no
        ``crit_dist`` raises (Callaway-Sant'Anna uses normal critical
        values).

        .. versionadded:: 1.40.1
    **kwargs
        Branch-specific options: ``horizon`` / ``event_window`` /
        ``pretrends`` / ``pretrend_method`` for the BJS imputation
        method, the synthetic-DiD options for ``'sdid'``. Anything else
        raises rather than being ignored.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count. A
        missing cohort in ``treat`` means never treated and is not counted.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.

    Returns
    -------
    CausalResult
        Estimation results with ``.summary()``, ``.plot()``,
        ``.to_latex()``, ``.cite()`` methods.

    References
    ----------
    Callaway, B. and Sant'Anna, P. H. C. (2021). Difference-in-differences
    with multiple time periods. *Journal of Econometrics*, 225(2),
    200-230. [@callaway2021difference]

    Sant'Anna, P. H. C. and Zhao, J. (2020). Doubly Robust
    Difference-in-Differences Estimators. *Journal of Econometrics*,
    219(1), 101-122. [@santanna2020doubly]

    Goodman-Bacon, A. (2021). Difference-in-differences with variation in
    treatment timing. *Journal of Econometrics*, 225(2), 254-277.
    [@goodmanbacon2021difference]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)

    Classic 2x2 DID (one binary treatment, two periods):

    >>> n = 200
    >>> df = pd.DataFrame({
    ...     'treated': np.repeat(rng.integers(0, 2, n), 2),
    ...     'post': np.tile([0, 1], n),
    ... })
    >>> df['wage'] = (1.0 + 2.0 * df['treated'] + 1.5 * df['post']
    ...               + 3.0 * df['treated'] * df['post']
    ...               + rng.normal(0, 1, len(df)))
    >>> result = sp.did(df, y='wage', treat='treated', time='post')
    >>> bool(result.estimate > 0)
    True

    Triple Differences (a third dimension via ``subgroup``):

    >>> df['low_wage'] = np.repeat(rng.integers(0, 2, n), 2)
    >>> ddd = sp.did(df, y='wage', treat='treated', time='post',
    ...              method='ddd', subgroup='low_wage')

    Staggered DID (cohort column gives first-treatment time; 0 = never):

    >>> rows = []
    >>> for u in range(30):
    ...     first = int(rng.choice([2003, 2005, 0]))
    ...     for yr in range(2000, 2008):
    ...         on = 1 if (first != 0 and yr >= first) else 0
    ...         rows.append({'unit': u, 'year': yr, 'first_treat': first,
    ...                      'y': 5 + 2.0 * on + rng.normal(0, 1)})
    >>> panel = pd.DataFrame(rows)
    >>> staggered = sp.did(panel, y='y', treat='first_treat',
    ...                    time='year', id='unit')
    >>> bool(staggered.estimate == staggered.estimate)  # finite
    True
    """
    # --- Input validation (Stata-quality error messages) ---
    data = _require_dataframe(data)
    y = _require_column_name(y, argument="y")
    treat = _require_column_name(treat, argument="treat")
    time = _require_column_name(time, argument="time")
    if id is not None:
        id = _require_column_name(id, argument="id")
    if subgroup is not None:
        subgroup = _require_column_name(subgroup, argument="subgroup")
    if weights is not None:
        weights = _require_column_name(weights, argument="weights")
    if cluster is not None:
        cluster = _require_column_name(cluster, argument="cluster")
    covariates = _coerce_optional_columns(covariates, argument="covariates")
    method = _require_string_option(method, argument="method")
    estimator = _require_string_option(estimator, argument="estimator")
    control_group = _require_string_option(control_group, argument="control_group")
    base_period = _require_string_option(base_period, argument="base_period")
    se_method = _require_string_option(se_method, argument="se_method")
    if aggregation is not None:
        aggregation = _require_string_option(aggregation, argument="aggregation")
    robust = _require_bool(robust, argument="robust")
    panel = _require_bool(panel, argument="panel")
    alpha = _require_alpha(alpha)
    n_boot = _require_int_at_least(n_boot, argument="n_boot", minimum=1)
    anticipation = _require_int_at_least(
        anticipation,
        argument="anticipation",
        minimum=0,
    )
    required = {"y": y, "treat": treat, "time": time}
    if id is not None:
        required["id"] = id
    if subgroup is not None:
        required["subgroup"] = subgroup
    if weights is not None:
        required["weights"] = weights
    if covariates:
        for c in covariates:
            required[f"covariate ({c})"] = c
    missing = {label: col for label, col in required.items() if col not in data.columns}
    if missing:
        # ColumnNotFound is a MethodIncompatibility (and ValueError), so the
        # historical except-clauses keep working; it adds did_you_mean.
        raise ColumnNotFound.from_missing(missing, list(data.columns))

    # If estimator-specific aggregation arguments are passed with auto,
    # choose the estimator whose aggregation vocabulary was requested.
    _sa_aggregations = {
        "event_time",
        "event_time_equal",
        "equal_event_time",
        "fixest",
        "fixest_att",
        "treated_cell",
        "treated_cell_weighted",
    }
    if aggregation is not None and method == "auto" and id is not None:
        method = (
            "sun_abraham" if aggregation in _sa_aggregations else "callaway_santanna"
        )

    # Validate that CS-only arguments were not paired with a non-CS
    # method — fail loudly rather than swallow the argument.
    _cs_methods = {"callaway_santanna", "cs", "auto"}
    _sa_methods = {"sun_abraham", "sa", "sunab"}
    if aggregation is not None and method not in (_cs_methods | _sa_methods):
        raise MethodIncompatibility(
            f"`aggregation={aggregation!r}` is only supported with the "
            f"Callaway-Sant'Anna estimator (method='cs') or the "
            f"Sun-Abraham estimator (method='sun_abraham'); got "
            f"method={method!r}.",
            recovery_hint=(
                "Use method='cs' or method='sun_abraham' when passing " "aggregation."
            ),
            diagnostics={"aggregation": aggregation, "method": method},
        )
    if (not panel) and method not in _cs_methods:
        raise MethodIncompatibility(
            f"`panel=False` is only supported with Callaway-Sant'Anna; "
            f"got method={method!r}.",
            recovery_hint="Use panel=False only with method='cs'/'callaway_santanna'.",
            diagnostics={"panel": panel, "method": method},
        )
    if anticipation != 0 and method not in _cs_methods:
        raise MethodIncompatibility(
            f"`anticipation={anticipation}` is only supported with "
            f"Callaway-Sant'Anna; got method={method!r}.",
            recovery_hint="Use anticipation only with method='cs'/'callaway_santanna'.",
            diagnostics={"anticipation": anticipation, "method": method},
        )

    # Auto-detect if subgroup is provided → DDD
    if method == "auto" and subgroup is not None:
        method = "ddd"

    # Auto-detect method
    if method == "auto":
        if id is not None:
            method = "callaway_santanna"
            treat_vals = set(data[treat].dropna().unique())
            if treat_vals <= {0, 1, True, False}:
                # ``treat`` is documented as "indicator OR first-treatment
                # period", but Callaway-Sant'Anna needs the cohort coding.
                # A 0/1 column that switches *within* unit is a treatment
                # indicator; derive the cohort (first period with treat==1,
                # 0 = never treated) instead of failing with "no cohorts".
                # A 0/1 column that is constant within unit is already a
                # cohort column (period 1) or a time-invariant group flag,
                # and is left alone.
                within = data.groupby(id)[treat].nunique(dropna=True)
                if (within > 1).any():
                    derived = _indicator_to_cohort(data, treat=treat, id=id, time=time)
                    data = data.copy()
                    data["_statspai_cohort"] = derived
                    treat = "_statspai_cohort"
                elif treat_vals & {1, True}:
                    time_vals = set(data[time].dropna().unique())
                    if time_vals <= {0, 1, True, False}:
                        # Group flag x pre/post flag: the 2x2 design, whatever
                        # the number of rows behind each cell. With repeated
                        # rows per unit and period there is no panel to hand
                        # to Callaway-Sant'Anna; run the 2x2 regression and
                        # cluster on the unit, which is what repeats.
                        if data.duplicated(subset=[id, time]).any():
                            method = "2x2"
                            if cluster is None and vce is None and design is None:
                                cluster = id
                    else:
                        warnings.warn(
                            f"sp.did: {treat!r} is a 0/1 column that never "
                            f"changes within {id!r}, and {time!r} has "
                            f"{len(time_vals)} periods. It is read as the "
                            "cohort column, so the units with 1 count as "
                            f"first treated in period {time!r} == 1. If it is "
                            "a treated-group flag, pass the first treated "
                            "period instead (0 for never-treated units); see "
                            "the `treat` entry of the docstring.",
                            AssumptionWarning,
                            stacklevel=2,
                        )
        else:
            treat_vals = set(data[treat].dropna().unique())
            if treat_vals <= {0, 1, True, False}:
                method = "2x2"
            else:
                shown_vals = sorted(treat_vals, key=repr)
                raise MethodIncompatibility(
                    f"Cannot auto-detect DID type. Treatment '{treat}' has "
                    f"values {shown_vals}. Provide 'id' for staggered "
                    "DID, or set method='2x2' or method='callaway_santanna'.",
                    recovery_hint=(
                        "Pass id=... for staggered DID, or set method explicitly "
                        "for non-binary treatment coding."
                    ),
                    diagnostics={"treat": treat, "values": shown_vals},
                )

    # ── Normalize aliases ─────────────────────────────────────────── #
    # 'did2s' has always meant the 2x2 estimator here, not Gardner's
    # two-stage one. did_2x2 refuses any other design; _did2s_alias adds the
    # name of the function the caller was looking for to that refusal.
    _METHOD_ALIASES = {"did2s": "2x2"}
    _asked_did2s = method == "did2s"
    method = _METHOD_ALIASES.get(method, method)

    # A cohort estimator named explicitly gets the same reading of a 0/1
    # treatment indicator as method='auto': the cohort is the first period
    # with treat == 1 (0 = never treated).
    if (
        method in ("callaway_santanna", "cs", "sun_abraham", "sa", "sunab")
        and id is not None
        and treat != "_statspai_cohort"
        and treat in data.columns
        and set(data[treat].dropna().unique()) <= {0, 1, True, False}
        and (data.groupby(id)[treat].nunique(dropna=True) > 1).any()
    ):
        derived = _indicator_to_cohort(data, treat=treat, id=id, time=time)
        data = data.copy()
        data["_statspai_cohort"] = derived
        treat = "_statspai_cohort"

    # Methods whose estimator honours unit weights end-to-end (point
    # estimate, aggregation shares, and influence-function SEs).
    _WEIGHT_AWARE_METHODS = frozenset(
        {
            "2x2",
            "classic",
            "twfe",
            "ddd",
            "callaway_santanna",
            "cs",
            "sun_abraham",
            "sa",
            "sunab",
        }
    )

    # 'classic' / 'twfe': run 2x2 DID.
    # If time has >2 values, collapse into pre/post using median split.
    if method in ("classic", "twfe"):
        n_time = data[time].nunique()
        if n_time > 2:
            # This is the static-TWFE shortcut of Baker et al. (2026,
            # eq. 22), and it does NOT estimate the average post-treatment
            # ATT. Collapsing to pre/post means and running a 2x2 gives
            #
            #     beta_OLS = ATT_avg - (average pre-period differential
            #                           trend, including the zero at g-1)
            #
            # so it silently requires parallel trends in *every*
            # pre-period, not just post-treatment ones — and the two
            # summary numbers can be far apart. In the paper's own
            # Medicaid data: ATT_avg = -0.70 vs beta_OLS = -2.53 (§5.1.3).
            # Returning that number without saying so lets a user read a
            # pre-trend as a treatment effect.
            time_mid = data[time].median()
            warnings.warn(
                f"sp.did(method={method!r}) collapsed {n_time} periods "
                f"into pre/post at the median ({time_mid}) and is "
                "estimating a static 2x2 DID. This is NOT the average "
                "post-treatment ATT: it equals ATT_avg minus the average "
                "pre-period differential trend, so it additionally "
                "assumes parallel trends in every pre-period. Use "
                "sp.callaway_santanna(...) + sp.aggte(..., type='simple') "
                "for the average post-treatment ATT, or "
                "sp.aggte(..., type='dynamic') for the event study.",
                AssumptionWarning,
                stacklevel=2,
            )
            data = data.copy()
            data["_post"] = (data[time] >= time_mid).astype(int)
            time = "_post"
        method = "2x2"

    # ── parity= goes to the estimators that implement it ───────────── #
    if parity is not None and method not in _PARITY_METHODS:
        raise MethodIncompatibility(
            f"sp.did: parity={parity!r} is implemented by the "
            "Callaway-Sant'Anna, Sun-Abraham and 2x2 estimators; "
            f"method={method!r} has no R / Stata parity switch.",
            recovery_hint=(
                "Use method='cs', 'sun_abraham' or '2x2' with parity=, or "
                "drop parity= and set the estimator's conventions directly."
            ),
            diagnostics={"method": method, "parity": parity},
            alternative_functions=[
                "sp.callaway_santanna",
                "sp.sun_abraham",
                "sp.did_2x2",
            ],
        )
    _parity_kw: Dict[str, Any] = {} if parity is None else {"parity": parity}
    _explicit = _conv.explicit_args()

    # ── crit_dist= goes to the 2x2, DDD and Sun-Abraham estimators ── #
    _crit_kw: Dict[str, Any] = {}
    if crit_dist is not None:
        _crit = crit_dist.strip().lower() if isinstance(crit_dist, str) else crit_dist
        if _crit == "legacy":
            # Each estimator's older rule; parity= sets its own.
            if method in _CRIT_LEGACY and parity is None:
                _crit_kw["crit_dist"] = _CRIT_LEGACY[method]
        elif method in _CRIT_LEGACY:
            _crit_kw["crit_dist"] = crit_dist
        else:
            raise MethodIncompatibility(
                f"sp.did: crit_dist={crit_dist!r} is implemented by the 2x2, "
                f"DDD and Sun-Abraham estimators; method={method!r} has no "
                "crit_dist option (Callaway-Sant'Anna uses normal critical "
                "values).",
                recovery_hint=(
                    "Use method='2x2', 'ddd' or 'sun_abraham' with crit_dist=, drop "
                    "crit_dist=, or pass crit_dist='legacy' to keep each "
                    "estimator's current rule whatever the method."
                ),
                diagnostics={"method": method, "crit_dist": crit_dist},
                alternative_functions=["sp.did_2x2", "sp.sun_abraham"],
            )

    # ── Reject unknown keyword arguments ───────────────────────────── #
    #
    # ``**kwargs`` exists to forward branch-specific options (sdid's
    # estimator options; bjs's horizon/event_window).  Every other branch
    # drops it on the floor, so a typo or a stale argument copied from an
    # old tutorial — ``sp.did(..., post='post')``, ``repeated_cs=True`` —
    # used to be accepted and silently do nothing.  A no-op argument that
    # the user believes changed the estimand is exactly the failure mode
    # §3.7 exists to prevent.
    if kwargs:
        _BJS_FORWARDED = frozenset(
            {"horizon", "event_window", "pretrends", "pretrend_method"}
        )
        _allowed: Dict[str, frozenset] = {
            # pretrends / pretrend_method belong here because the leads are
            # the object the reference convention changes (Roth 2026); a
            # user who cannot reach the option through sp.did() gets the
            # default silently.
            "bjs": _BJS_FORWARDED,
            "did_imputation": _BJS_FORWARDED,
            "borusyak_jaravel_spiess": _BJS_FORWARDED,
            "borusyak": _BJS_FORWARDED,
        }
        permitted = _allowed.get(method, frozenset())
        # sdid forwards everything it does not recognise to sp.synth's
        # sdid entry point, which validates on its own behalf.
        if method != "sdid":
            unknown = sorted(set(kwargs) - permitted)
            if unknown:
                raise MethodIncompatibility(
                    f"sp.did received unknown keyword argument(s) "
                    f"{unknown} for method={method!r}. These would be "
                    "ignored, which looks like they took effect.",
                    recovery_hint=(
                        "Check the spelling against `sp.describe_function"
                        "('did')`. Common stale arguments: `post=` (the "
                        "post indicator is inferred from `time`), "
                        "`repeated_cs=` (use `panel=False`), `d=` (use "
                        "`treat=`), `max_M=` (that is `sp.honest_did`'s "
                        "`m_grid=`)."
                    ),
                    diagnostics={"method": method, "unknown": unknown},
                )

    # ── Dispatch ───────────────────────────────────────────────────── #

    if design is not None:
        _refuse_did_design(method, aggregation)

    if method == "2x2":
        _run_2x2 = _did2s_alias if _asked_did2s else did_2x2
        return _run_2x2(
            data,
            y=y,
            treat=treat,
            time=time,
            covariates=covariates,
            cluster=cluster,
            robust=robust,
            alpha=alpha,
            weights=weights,
            vce=vce,
            wild_reps=wild_reps,
            wild_weight_type=wild_weight_type,
            seed=seed,
            design=design,
            **_parity_kw,
            **_crit_kw,
        )

    # ── ω guard ────────────────────────────────────────────────────── #
    #
    # Unit weights are part of the *estimand*, not a precision knob: the
    # unweighted ATT averages over treated units, the ω-weighted ATT
    # averages over the population those units represent, and the two can
    # differ in sign [@baker2026difference, §3.1].  Historically `weights`
    # was validated here and then dropped on the way to every staggered
    # branch, so `sp.did(..., weights='pop')` silently returned the
    # unweighted estimand.  Refuse instead (CLAUDE.md §3.7).
    if weights is not None and method not in _WEIGHT_AWARE_METHODS:
        raise MethodIncompatibility(
            f"method={method!r} does not implement unit weights, and "
            f"weights={weights!r} was supplied. Unit weights change the "
            "target parameter (the average over treated *units* becomes "
            "the average over the population they represent), so silently "
            "ignoring them would answer a different question than the one "
            "asked.",
            recovery_hint=(
                "Use a weight-aware estimator — "
                f"{sorted(_WEIGHT_AWARE_METHODS)} — most commonly "
                "method='cs' (sp.callaway_santanna, which mirrors R "
                "did::att_gt(weightsname=)); or drop weights= and report "
                "the unweighted estimand explicitly."
            ),
            diagnostics={"method": method, "weights": weights},
        )

    if vce is not None:
        raise MethodIncompatibility(
            f"vce={vce!r} is only supported for method='2x2' — staggered "
            "estimators use their own design-specific inference "
            "(Callaway-Sant'Anna: influence-function multiplier bootstrap).",
            recovery_hint="Use method='2x2' for the wild cluster bootstrap, "
            "or the estimator's native inference options.",
        )

    if method == "ddd":
        if subgroup is None:
            raise MethodIncompatibility(
                "'subgroup' is required for Triple Differences (DDD). "
                "Provide the name of a binary column indicating the "
                "affected subgroup.",
                recovery_hint="Pass subgroup='...' for method='ddd'.",
                diagnostics={"method": method},
            )
        return ddd(
            data,
            y=y,
            treat=treat,
            time=time,
            subgroup=subgroup,
            covariates=covariates,
            cluster=cluster,
            robust=robust,
            alpha=alpha,
            weights=weights,
            **_crit_kw,
        )

    if method in ("callaway_santanna", "cs"):
        if id is None:
            raise MethodIncompatibility(
                "'id' (unit identifier) is required for staggered DID.",
                recovery_hint="Pass id='unit_column' for method='cs'.",
                diagnostics={"method": method},
            )
        # Under parity= the program's base period applies unless one was
        # passed (callaway_santanna refuses a contradicting one).
        _base_kw: Dict[str, Any] = (
            {"base_period": base_period}
            if parity is None or "base_period" in _explicit
            else {}
        )
        cs_result = callaway_santanna(
            data,
            y=y,
            g=treat,
            t=time,
            i=id,
            x=covariates,
            weights=weights,
            estimator=estimator,
            control_group=control_group,
            **_base_kw,
            alpha=alpha,
            anticipation=anticipation,
            panel=panel,
            allow_unbalanced_panel=allow_unbalanced_panel,
            design=design,
            # cluster= used to be dropped on this branch, so the standard
            # errors stayed clustered on the unit whatever was passed.
            **({"clustervars": cluster} if cluster is not None else {}),
            **_parity_kw,
        )
        if aggregation is not None:
            if aggregation not in ("simple", "dynamic", "group", "calendar"):
                raise MethodIncompatibility(
                    f"aggregation must be one of "
                    f"'simple'/'dynamic'/'group'/'calendar', "
                    f"got {aggregation!r}",
                    recovery_hint=(
                        "Use aggregation='simple', 'dynamic', 'group', or "
                        "'calendar'."
                    ),
                    diagnostics={"aggregation": aggregation},
                )
            # Stata csdid's estat reports analytic SEs, so under
            # parity='stata' the bootstrap is not requested unless asked for
            # (aggte refuses an explicit one). R did bootstraps by default.
            _boot_kw: Dict[str, Any] = {
                k: v
                for k, v in (("n_boot", n_boot), ("random_state", random_state))
                if parity != "stata" or k in _explicit
            }
            return aggte(
                cs_result,
                type=aggregation,
                alpha=alpha,
                **_boot_kw,
            )
        return cs_result

    if method in ("sun_abraham", "sa", "sunab"):
        if id is None:
            raise MethodIncompatibility(
                "'id' (unit identifier) is required for Sun-Abraham.",
                recovery_hint="Pass id='unit_column' for method='sun_abraham'.",
                diagnostics={"method": method},
            )
        return sun_abraham(
            data,
            y=y,
            g=treat,
            t=time,
            i=id,
            covariates=covariates,
            weights=weights,
            cluster=cluster,
            aggregation=aggregation,
            alpha=alpha,
            **_parity_kw,
            **_crit_kw,
        )

    if method in (
        "bjs",
        "did_imputation",
        "borusyak_jaravel_spiess",
        "borusyak",
    ):
        if id is None:
            raise MethodIncompatibility(
                "'id' (unit identifier) is required for BJS imputation.",
                recovery_hint="Pass id='unit_column' for method='bjs'.",
                diagnostics={"method": method},
            )
        horizon = kwargs.pop("horizon", None)
        event_window = kwargs.pop("event_window", None)
        if horizon is None and event_window is not None:
            lo, hi = int(event_window[0]), int(event_window[1])
            horizon = list(range(lo, hi + 1))
        # Forwarded, not merely accepted: an argument the allowlist admits
        # and the call then drops is the failure mode the allowlist exists
        # to prevent.
        forwarded: Dict[str, Any] = {}
        if "pretrends" in kwargs:
            forwarded["pretrends"] = kwargs.pop("pretrends")
        if "pretrend_method" in kwargs:
            forwarded["pretrend_method"] = kwargs.pop("pretrend_method")
        return did_imputation(
            data,
            y=y,
            group=id,
            time=time,
            first_treat=treat,
            controls=covariates,
            horizon=horizon,
            cluster=cluster,
            alpha=alpha,
            **forwarded,
        )

    if method == "sdid":
        from ..synth.sdid import sdid as _sdid

        if se_method not in {"placebo", "bootstrap", "jackknife"}:
            raise MethodIncompatibility(
                "se_method for method='sdid' must be 'placebo', 'bootstrap', "
                "or 'jackknife'.",
                recovery_hint="Use se_method='placebo', 'bootstrap', or "
                "'jackknife'.",
                diagnostics={"method": method, "se_method": se_method},
            )
        sdid_se_method = cast(_SDIDSeMethod, se_method)
        # The placebo / bootstrap draws were unseeded here through 1.31:
        # seed= and random_state= were accepted and not passed on.
        sdid_seed = seed if seed is not None else random_state
        if id is None:
            raise MethodIncompatibility(
                "'id' (unit identifier) is required for SDID.",
                recovery_hint="Pass id='unit_column' for method='sdid'.",
                diagnostics={"method": method},
            )
        # Infer treat_unit / treat_time from the treat column if not provided
        _treat_unit = treat_unit
        _treat_time = treat_time
        if _treat_unit is None and _treat_time is None:
            # treat column encodes first treatment period (0 = never treated);
            # several adoption periods are estimated cohort by cohort.
            from ..synth.sdid import _sdid_on_cohort_column

            return _sdid_on_cohort_column(
                data,
                y=y,
                unit=id,
                time=time,
                cohort=treat,
                method="sdid",
                covariates=covariates,
                se_method=sdid_se_method,
                alpha=alpha,
                seed=sdid_seed,
                **kwargs,
            )
        return _sdid(
            data,
            y=y,
            unit=id,
            time=time,
            treat_unit=_treat_unit,
            treat_time=_treat_time,
            method="sdid",
            covariates=covariates,
            se_method=sdid_se_method,
            alpha=alpha,
            seed=sdid_seed,
            **kwargs,
        )

    if method in ("staggered_rollout", "staggered_cs", "staggered_sa"):
        # Design-based: identification is random adoption *timing*, not
        # parallel trends. Routed through did_analysis so the parallel-trends
        # diagnostics it would otherwise run are explicitly skipped.
        ignored = {"covariates": covariates, "cluster": cluster}
        ignored = {k: v for k, v in ignored.items() if v}
        if ignored:
            raise MethodIncompatibility(
                f"method={method!r} does not use {sorted(ignored)}: the "
                "estimators for a randomised rollout take neither covariates "
                "nor another cluster variable.",
                recovery_hint="Drop the argument, or use method='cs' for "
                "parallel trends given covariates.",
                diagnostics={"method": method, "ignored": sorted(ignored)},
            )
        from .analysis import did_analysis as _did_analysis

        return _did_analysis(
            data,
            y=y,
            treat=treat,
            time=time,
            id=id,
            method=method,
            alpha=alpha,
            run_bacon=False,
            **kwargs,
        ).main_result

    raise MethodIncompatibility(
        f"Unknown DID method: '{method}'. "
        "Available: '2x2' (or 'classic', 'twfe'), 'ddd', "
        "'callaway_santanna' (or 'cs'), 'sun_abraham' (or 'sa'), "
        "'bjs' (or 'did_imputation'), 'sdid'; design-based (random adoption "
        "timing): 'staggered_rollout', 'staggered_cs', 'staggered_sa'.",
        recovery_hint="Choose one of the supported DID method strings.",
        diagnostics={"method": method},
    )


__all__ = [
    "did",
    "did_2x2",
    "did_balance",
    "DiDBalanceResult",
    "overlap_weighted_did",
    "dl_propensity_score",
    "ddd",
    "callaway_santanna",
    "aggte",
    "cs_jackknife",
    "did_calibrated_simulation",
    "DidSimulationStudy",
    "did_few_treated",
    "event_study_vcov",
    "uniform_bands",
    "influence_functions",
    "aggte_from_influence",
    "cs_report",
    "CSReport",
    "bjs_pretrend_joint",
    "sun_abraham",
    "bacon_decomposition",
    "didregress",
    "honest_did",
    "honest_did_from_moments",
    "honest_did_from_result",
    "breakdown_m",
    "DiDClusterDiagnostics",
    "DiDDesignContract",
    "EventStudyConventionResult",
    "did_cluster_diagnostics",
    "did_design_contract",
    "compare_event_study_conventions",
    "event_study",
    "event_study_convention",
    "did_analysis",
    "DIDAnalysis",
    "did_workflow",
    "did_protocol",
    "DiDWorkflow",
    "DiDStep",
    "did_multiplegt",
    "did_multiplegt_stat",
    "did_imputation",
    "bjs",
    "borusyak_jaravel_spiess",
    "stacked_did",
    "cdlz_bunching",
    "xtevent",
    "xtevent_smpath",
    "fuzzy_did",
    "FuzzyDiDResult",
    "assign_placebo_dates",
    "panel_match",
    "gardner_did",
    "did_2stage",
    "harvest_did",
    "HarvestDIDResult",
    "EquivalenceResult",
    "AbsorbingCheck",
    "check_absorbing",
    "cic",
    "StaggeredRolloutResult",
    "staggered_rollout",
    "staggered_cs",
    "staggered_sa",
    "pretrend_equivalence",
    "pretrends_equivalence",
    # Wooldridge / DR-DID / TWFE decomposition
    "wooldridge_did",
    "etwfe",
    "etwfe_emfx",
    "jwdid",
    "did_summary",
    "did_summary_to_markdown",
    "did_summary_to_latex",
    "did_report",
    "drdid",
    "twfe_decomposition",
    "twowayfeweights",
    # v0.10 staggered DiD frontier
    "did_bcf",
    "did_forest",
    "DIDForestResult",
    "cohort_anchored_event_study",
    "design_robust_event_study",
    "did_misclassified",
    # Pre-trends
    "pretrends_test",
    "cgs_continuous_did",
    "spillover_did",
    "functional_form_test",
    "distributional_did",
    "DistributionalDiDResult",
    "FunctionalFormResult",
    "pretrends_power",
    "pretrends_slope_for_power",
    "sensitivity_rr",
    "SensitivityResult",
    "pretrends_summary",
    "parallel_trends_robustness",
    "ParallelTrendsRobustnessResult",
    # Plots
    "parallel_trends_plot",
    "bacon_plot",
    "group_time_plot",
    "did_plot",
    "enhanced_event_study_plot",
    "treatment_rollout_plot",
    "panel_view",
    "sensitivity_plot",
    "cohort_event_study_plot",
    "ggdid",
    "did_summary_plot",
    "continuous_did",
]
