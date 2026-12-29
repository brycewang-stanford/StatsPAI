"""Local-Projections DiD (LP-DiD) à la Dube, Girardi, Jordà & Taylor.

References
----------
Dube, A., Girardi, D., Jordà, Ò. and Taylor, A. M. (2025). "A Local
Projections Approach to Difference-in-Differences." *Journal of Applied
Econometrics*, 40(7), 741-758. [@dube2025local]

.. note::
   The citation above is verified (Crossref: DOI 10.1002/jae.70000, authors,
   volume, issue and pages all confirmed). The absorbing-treatment path is
   pinned against the authors' Stata ``lpdid`` 1.0.2 on the castle-doctrine
   and no-fault-divorce panels (every lead, lag and pooled window: estimates
   to reghdfe's 1e-7 solver tolerance, standard errors to 1e-8, identical
   per-horizon sample sizes; ``tests/test_lp_did_lpdid_reference.py`` and the
   parity suite's module ``83_lpdid``). The clean-control window at lead
   ``h < 0`` is ``[t+h, t-1]``, lpdid's ``CCS_m<h> = CCS_0`` rule. A
   treatment that switches off and on again is handled by ``nonabsorbing=``
   and ``first_treatment=`` (``_lp_did_nonabsorbing.py``), pinned against
   ``lpdid``'s ``nonabsorbing()`` option on panels with entries, exits and
   re-entries (``tests/reference_parity/test_lp_did_nonabsorbing_stata.py``).
   ``reweight=True`` is pinned against ``rw``, with and without a
   covariate (``tests/reference_parity/test_lp_did_reweight_stata.py``).
   Covariates, outcome lags and absorbed effects are pinned in
   ``tests/reference_parity/test_lp_did_covariates_stata.py``.

Scope
-----
Runs an LP-DiD event-study: at each horizon h ∈ {−P, ..., −1, 0, 1, ..., H}
fit

    Y_{i, t+h} − Y_{i, t−1} = α_t + β_h · Δd_{i, t} + X_{i, t} γ + ε

on the "clean control" sample — units whose treatment stayed unchanged
from t−1 through t+h. Estimator interpretation (see the warning above):
under standard LP-DiD assumptions (parallel trends + no anticipation), β_h is the ATT
at horizon h for units who newly switched treatment at time t. Pre-
treatment horizons (h < 0) function as placebo checks.

Inference is cluster-robust at the unit level. Long differences across
adjacent horizons share the same base period Y_{i, t−1}, inducing cross-
horizon covariance — addressed via a per-horizon OLS with the same
base period fixed within each horizon regression.

**Limitations flagged for reviewer**
- The paper's "clean control" construction has two variants (never-
  treated only, vs. not-yet-treated through t+h). This implementation
  offers both via the ``clean_controls=`` argument; default matches
  the paper's leading spec; not verified against the published text.
- Joint tests across horizons (e.g., H0: all placebos = 0) are NOT
  implemented in this first cut. Use ``sp.honest_did`` on the
  event-study output for parallel-trends sensitivity.
- Weighting: the default regression weights each period's effect by the
  variance of treatment in it; ``reweight=True`` weights every treated
  observation equally.
"""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns, weight_rule
from ..core._call_record import records_call
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _core as _dc
from . import _crit
from ._lp_did_checks import (
    _check_lags,
    _check_n_boot,
    _check_pre_mean,
    _check_weights,
    _check_window,
    _warn_if_spells,
)
from ._lp_did_core import (  # noqa: F401
    _baseline,
    _build_lp_did_sample,
    _close_gaps,
    _equally_weighted_att,
    _is_spanned,
    _lag_columns,
    _ols_with_cluster_se,
    _stable_zero_window,
    _stable_zero_window_by_unit,
)
from ._lp_did_nonabsorbing import NonabsorbingDesign, has_reversal
from ._lp_did_wild import wild_lp_did


@records_call("lp_did")
@accepts_aliases(_strict=True, id="unit", treat="treatment", covariates="controls")
@accepts_vce(default="cluster")
@_expands_categorical("controls")
@weight_rule("lp_did", unit="unit")
def lp_did(
    data: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treatment: str,
    *,
    horizons: Tuple[int, int] = (-3, 5),
    controls: Optional[List[str]] = None,
    clean_controls: Optional[str] = None,
    time_fe: bool = True,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    nonabsorbing: Optional[int] = None,
    first_treatment: bool = False,
    one_off: bool = False,
    reweight: bool = False,
    fixed_sample: bool = False,
    pre_mean: Optional[Union[int, str]] = None,
    n_boot: Optional[int] = None,
    seed: Optional[int] = None,
    y_lags: Optional[int] = None,
    dy_lags: Optional[int] = None,
    absorb: Optional[Union[str, List[str]]] = None,
    weights: Optional[str] = None,
    pooled_post: Optional[Tuple[int, int]] = None,
    pooled_pre: Optional[Tuple[int, int]] = None,
    crit_dist: Optional[Literal["t", "normal"]] = None,
) -> CausalResult:
    """Local-Projections DiD event-study estimator.

    Parameters
    ----------
    data : DataFrame
        Long-format panel, one row per unit × period.
    y : str
        Outcome column.
    unit : str
        Unit identifier (panel id).
    time : str
        Integer-valued time column. Values must be consecutive or LP-DiD
        cannot compute long differences at each horizon.
    treatment : str
        Binary time-varying treatment indicator (0/1). When some units
        leave treatment (and possibly return), pass ``nonabsorbing=`` or
        ``first_treatment=True``; without either the absorbing-treatment
        sample rule is applied to the reversing panel and a warning says so.
    horizons : (int, int), default ``(-3, 5)``
        Inclusive (min, max) event-time horizons. Negative values are
        placebo pre-treatment leads.
    controls : list of str, optional
        Additional covariates added to each horizon-h regression.
    clean_controls : {'not_yet_treated', 'never_treated', 'stabilized'}, optional
        Which observations serve as controls at each horizon. The default is
        ``'not_yet_treated'``, or ``'stabilized'`` when ``nonabsorbing=`` is
        given.
        'not_yet_treated' keeps units whose treatment == 0 from t−1
        through t+h (with ``nonabsorbing=`` or ``first_treatment=``: units
        untreated in every period up to t+h); 'never_treated' keeps only
        units never treated during the sample; 'stabilized' (needs
        ``nonabsorbing=``) keeps every observation whose treatment status
        did not change in the ``nonabsorbing`` periods before t nor up to
        t+h, treated or not.
    time_fe : bool, default True
        Include calendar-time fixed effects.
    cluster : str, optional
        Cluster variable for robust SE (defaults to ``unit``).
    alpha : float, default 0.05
        Significance level for confidence intervals.
    nonabsorbing : int, optional
        For a treatment that can be reversed (units leave treatment and may
        return): the number of periods ``L`` after which the effect of a
        treatment event is assumed to stop changing. Stata
        ``lpdid, nonabsorbing(L)``. The treated arm is every entry into
        treatment whose unit had no change of status in the ``L`` periods
        before and stays treated through t+h; exits are not events, they make
        the unit unclean for ``L`` periods. With the default
        ``clean_controls='stabilized'`` a unit whose status has been stable
        for ``L`` periods is a control again, at 0 or at 1. ``β_h`` is then
        the effect of entering treatment and staying treated for h periods.
        A short ``L`` keeps more observations and assumes more: check that
        the estimates stop moving as ``L`` grows.
    first_treatment : bool, default False
        Keep only each unit's first entry into treatment in the treated arm
        (``lpdid, nonabsorbing(, firsttreat)``). With
        ``clean_controls='not_yet_treated'`` (the default when
        ``nonabsorbing`` is not given) or ``'never_treated'`` this is the
        effect of entering for the first time and staying treated against
        remaining untreated, and needs no stabilization assumption. Later
        spells of the same unit are not used.
    one_off : bool, default False
        The treatment is a shock confined to one period (a hurricane, a
        strike): the indicator is 1 in the period of the shock and 0 after
        it, although the effect may last (``lpdid``'s ``oneoff``). Every 1 is
        an event and the return to 0 is not an exit. Needs ``nonabsorbing=L``
        (effect stable ``L`` periods after a shock) or
        ``first_treatment=True`` (first shock). With ``nonabsorbing=L`` an
        event is a shock with no other shock in the ``L`` periods before it
        nor up to t+h, and the whole window must be observed, so the first
        ``L`` periods of the panel are not used. With
        ``first_treatment=True`` later shocks do not remove a unit, so a lag
        includes the effect of any further shock by then.
    reweight : bool, default False
        Estimate the equally weighted ATT (``lpdid``'s ``rw``): the mean over
        treated observations of the long difference minus the mean long
        difference of the clean controls in the same period. The default
        regression gives a variance-weighted average instead, with positive
        weights that favour periods where the treated and control shares are
        balanced. The two agree when effects are homogeneous. With
        ``controls`` the estimator is regression adjustment: period effects
        and slopes come from the clean controls, so effects may vary with the
        covariates.
    fixed_sample : bool, default False
        Use the same observations at every horizon h >= 0, so that the path of
        the estimates is not moved by units leaving the sample (``lpdid``'s
        ``nocomp``). An observation is kept when it is in the sample of every
        one of those horizons, which costs the entries of the last ``h_max``
        periods. A lead uses the same observations where its own outcome is
        observed. With a stabilization window (``nonabsorbing=L``) the leads
        are held to the same observations too.
    pre_mean : int or 'max', optional
        Measure changes from the mean outcome of the last ``pre_mean`` periods
        before t, or of all of them with ``'max'``, instead of from Y_{t−1}
        alone (``lpdid``'s ``pmd``). A number needs an outcome in each of
        those periods; ``'max'`` is the mean of the earlier outcomes there
        are. It is less noisy when the outcome has little serial correlation
        and leans on parallel trends over the whole baseline. With ``nonabsorbing=L`` every baseline period must itself be
        clean, which costs ``pre_mean`` more periods, and ``'max'`` is not
        available. Horizon −1 is then no longer the zero reference: it is
        estimated like any other lead (``lpdid`` leaves it at 0).
    n_boot : int, optional
        Take p-values and confidence intervals from a wild cluster bootstrap
        with this many draws (``lpdid``'s ``bootstrap()``), for every horizon
        and both pooled windows. Use it with few clusters, or few treated
        ones, where the t approximation can still reject too often. Rademacher
        weights, null imposed; the interval inverts the test and need not be
        symmetric. With G clusters and ``2**G <= n_boot`` all sign vectors are
        used once and the result does not depend on ``seed``. ``se`` stays the
        cluster-robust standard error. Not available for ``reweight=True``
        with ``controls``, which is not one regression.
    seed : int, optional
        Seed of the bootstrap draws.
    y_lags : int, optional
        Control for the outcome in the ``y_lags`` periods before t
        (``lpdid``'s ``ylags()``).
    dy_lags : int, optional
        Control for the ``dy_lags`` changes of the outcome before t, the
        first being Y_{t−1} − Y_{t−2} (``lpdid``'s ``dylags()``). Outcome
        lags fit the shallow leads exactly: with ``y_lags=k`` every lead down
        to −k is zero by construction and is reported as NaN with a warning
        (−k−1 with ``dy_lags=k``). Judge pre-trends on deeper leads.
    absorb : str or list of str, optional
        Categorical columns whose effects are added to the period effects
        (``lpdid``'s ``absorb()``). Unit effects are already removed by
        differencing; absorbing the unit adds unit-specific linear trends.
        With ``reweight=True`` outcome lags and absorbed effects enter the
        regression adjustment, like ``controls``.
    weights : str, optional
        Column of sampling weights, read at t (``lpdid``'s ``weights()``).
        Only their relative size matters. Rows with a missing or zero weight
        leave the regression. With ``reweight=True`` the estimate is the
        weighted mean effect over treated observations.
    pooled_post, pooled_pre : (int, int), optional
        Event-time windows, ends included, of the pooled estimates in
        ``model_info['pooled']`` (``lpdid``'s ``post_pooled()`` and
        ``pre_pooled()``), e.g. ``pooled_post=(1, 4)``,
        ``pooled_pre=(-4, -3)``. The defaults are ``(0, h_max)`` and
        ``(h_min, -2)``. The sample is the one that is clean over the whole
        window.
    crit_dist : {'t', 'normal'}, optional
        Distribution behind the p-values and confidence limits. ``'t'`` is
        Student t with G − 1 degrees of freedom, G the clusters in that
        horizon's (or pooled window's) own sample; ``'normal'`` was the only
        rule through 1.61. The default is ``lpdid``'s choice: ``'t'``, except
        for regression adjustment (``reweight=True`` with ``controls``,
        outcome lags or ``absorb``), where it is ``'normal'``. Estimates and
        standard errors do not depend on it. Not used with ``n_boot``, whose
        p-values come from the draws.

        .. versionadded:: 1.62.0

    Returns
    -------
    CausalResult
        ``estimate`` is the ATT at horizon 0 (``β_0``); the full
        event-study is in ``model_info['event_study']`` with the
        canonical columns via :func:`statspai.did._core.event_study_frame`.
        A horizon whose sample has no period holding both a treated
        observation and a clean control is not identified: it is reported
        as NaN with a ``UserWarning`` and listed in
        ``model_info['horizons_without_comparison']``.

    Raises
    ------
    DataInsufficient
        Horizon 0 has no period with both a treated observation and a
        clean control.
    MethodIncompatibility
        ``nonabsorbing`` is not a positive integer,
        ``clean_controls='stabilized'`` is given without ``nonabsorbing``,
        ``one_off`` is given without ``nonabsorbing`` or ``first_treatment``
        or with a first shock against stabilized controls, ``pre_mean`` is
        not a positive integer or ``'max'`` (or is ``'max'`` with a
        stabilization window), ``y_lags`` or ``dy_lags`` is not a positive
        integer, ``weights`` holds a negative value, a pooled window is not
        ordered or on the wrong side of t, ``n_boot`` is below 99 or meets ``reweight=True`` with
        covariates, ``crit_dist`` is unknown or given with ``n_boot``, or
        the data have duplicate unit-period rows.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(40):
    ...     g = 6 if i % 2 == 0 else 10**9   # half treated at t=6, half never
    ...     fe = rng.normal()
    ...     for t in range(12):
    ...         d = 1 if t >= g else 0
    ...         te = 2.0 * (t - g + 1) if d else 0.0
    ...         y = fe + 0.3 * t + te + rng.normal(0, 0.5)
    ...         rows.append({"i": i, "t": t, "y": y, "d": d})
    >>> df = pd.DataFrame(rows)
    >>> r = sp.lp_did(df, y='y', unit='i', time='t', treatment='d',
    ...               horizons=(-3, 5))
    >>> es = r.model_info['event_study']   # DataFrame of per-horizon beta_h
    >>> isinstance(es, pd.DataFrame)
    True
    >>> h = sp.honest_did(r, m_grid=[0.5])   # Rambachan-Roth on the paths

    Notes
    -----
    The ``clean_controls='not_yet_treated'`` option mirrors what
    Dube-Girardi-Jordà-Taylor (2023) call the main LP-DiD specification
    (not verified against the published paper); switching to
    ``clean_controls='never_treated'`` removes the cleanest subset of
    controls at the cost of ignoring late-treated units.

    **Treatment that switches off and on again.** Three questions can be
    asked of such a panel and each has its own call:

    * the effect of a treatment event, every spell counted, under effect
      stabilization: ``nonabsorbing=L``;
    * the effect of entering for the first time and staying treated:
      ``first_treatment=True``;
    * the same against never-treated units only:
      ``first_treatment=True, clean_controls='never_treated'``.

    When the indicator marks shocks that last one period, add
    ``one_off=True`` to any of them. Without it a unit has to stay treated
    through t+h to count, and no shock does.

    In every mode periods are matched on the calendar: a missing row is a
    missing outcome, and the time column's sorted distinct values are taken
    to be consecutive periods. The estimates reproduce Stata ``lpdid``'s
    ``nonabsorbing()`` option. ``sp.did_multiplegt_dyn`` (no restriction on
    carry-over, ``by_path=`` to separate the paths), ``sp.fect`` and
    ``sp.panel_match`` answer neighbouring questions; see the guide
    "Treatment that switches off and on again".

    .. versionchanged:: 1.67
        The default (absorbing) mode counted the rows of a unit instead of
        periods, so in a panel with skipped periods a two-year change stood
        in for a one-year change. Panels without skipped periods are not
        affected. Duplicate unit-period rows are refused in every mode.
    """
    nonabs_mode = nonabsorbing is not None or bool(first_treatment)
    if clean_controls is None:
        clean_controls = "stabilized" if nonabsorbing is not None else "not_yet_treated"
    if clean_controls not in {"not_yet_treated", "never_treated", "stabilized"}:
        raise ValueError(
            f"clean_controls={clean_controls!r} must be "
            "'not_yet_treated', 'never_treated' or 'stabilized'"
        )
    if nonabsorbing is not None and (
        isinstance(nonabsorbing, bool)
        or int(nonabsorbing) != nonabsorbing
        or int(nonabsorbing) < 1
    ):
        raise MethodIncompatibility(
            f"nonabsorbing must be a positive integer, got {nonabsorbing!r}.",
            recovery_hint=(
                "Pass the number of periods after which the effect of a "
                "treatment event is assumed stable, e.g. nonabsorbing=5."
            ),
            diagnostics={"nonabsorbing": repr(nonabsorbing)},
        )
    if clean_controls == "stabilized" and nonabsorbing is None:
        raise MethodIncompatibility(
            "clean_controls='stabilized' needs the stabilization window: "
            "units return to the control group once their treatment status "
            "has been stable for that many periods.",
            recovery_hint=(
                "Pass nonabsorbing=L, or use clean_controls='not_yet_treated' "
                "/ 'never_treated' with first_treatment=True."
            ),
            diagnostics={"clean_controls": clean_controls},
        )
    if one_off and not nonabs_mode:
        raise MethodIncompatibility(
            "one_off=True needs to know which units are clean after a shock.",
            recovery_hint=(
                "Pass nonabsorbing=L (effect stable L periods after a shock) "
                "or first_treatment=True (first shock against units not yet "
                "hit)."
            ),
            diagnostics={"one_off": True},
        )
    if one_off and first_treatment and clean_controls == "stabilized":
        raise MethodIncompatibility(
            "one_off=True with first_treatment=True compares a first shock "
            "with units never hit so far; 'stabilized' controls are not "
            "available for it.",
            recovery_hint=(
                "Use clean_controls='not_yet_treated' or 'never_treated', or "
                "drop first_treatment to use every shock with nonabsorbing=L."
            ),
            diagnostics={"clean_controls": clean_controls},
        )

    windowed = nonabsorbing is not None and not (
        first_treatment and clean_controls != "stabilized"
    )
    _check_pre_mean(pre_mean, windowed)
    _check_lags(y_lags=y_lags, dy_lags=dy_lags)
    effects = [absorb] if isinstance(absorb, str) else list(absorb or [])
    effects = [c for c in dict.fromkeys(effects) if not (time_fe and c == time)]
    adjusted = bool(reweight and (controls or y_lags or dy_lags or effects))
    _check_n_boot(n_boot, adjusted)
    crit_arg = _crit.check_crit_dist(
        crit_dist, None, function="lp_did", legacy="normal", since="1.62"
    )
    if crit_arg is not None and n_boot is not None:
        raise MethodIncompatibility(
            "crit_dist= has no effect with n_boot=: the p-values and limits "
            "come from the bootstrap draws.",
            recovery_hint="Drop crit_dist= or n_boot=.",
            diagnostics={"crit_dist": crit_arg, "n_boot": int(n_boot)},
        )
    # lpdid: t(G - 1) after a regression, normal after regression adjustment.
    dist = crit_arg or ("normal" if adjusted else "t")

    _check_window("pooled_post", pooled_post, 0, None)
    _check_window("pooled_pre", pooled_pre, None, -2 if pre_mean is None else -1)

    df = data.copy()
    check_columns(
        df,
        {
            "y": y,
            "unit": unit,
            "time": time,
            "treatment": treatment,
            "controls": None if controls is None else list(controls),
            "cluster": cluster,
            "absorb": effects or None,
            "weights": weights,
        },
        function="sp.lp_did",
    )

    # Ensure sorted and treatment binary.
    if not set(df[treatment].dropna().unique()) <= {0, 1}:
        raise ValueError(f"Treatment column {treatment!r} must be binary 0/1")
    if weights is not None:
        _check_weights(df[weights])
    # A row without a unit or a period has no place on the calendar grid.
    df = df[df[unit].notna() & df[time].notna()]
    df = df.sort_values([unit, time]).reset_index(drop=True)
    if bool(df.duplicated([unit, time]).any()):
        raise MethodIncompatibility(
            "sp.lp_did needs one row per unit and period; "
            f"({unit!r}, {time!r}) has duplicates.",
            recovery_hint="Aggregate to one row per unit and period first.",
            diagnostics={"n_duplicates": int(df.duplicated([unit, time]).sum())},
        )

    regressors = list(controls or []) + _lag_columns(
        df, y, unit, time, int(y_lags or 0), int(dy_lags or 0)
    )
    cluster_var = cluster if cluster is not None else unit
    design: Optional[NonabsorbingDesign] = None
    if nonabs_mode:
        design = NonabsorbingDesign(
            df,
            y=y,
            unit=unit,
            time=time,
            treatment=treatment,
            stabilization=None if nonabsorbing is None else int(nonabsorbing),
            first_treatment=bool(first_treatment),
            clean_controls=clean_controls,
            carry=regressors + effects + [cluster_var] + ([weights] if weights else []),
            one_off=bool(one_off),
            pre_mean=pre_mean,
        )
        if one_off:
            _warn_if_spells(df, unit, treatment)
    elif has_reversal(df, unit, treatment):
        warnings.warn(
            f"sp.lp_did: treatment {treatment!r} switches back off in some "
            "units, and the absorbing-treatment sample rule is being applied: "
            "every entry is an event whether or not the unit stays treated, "
            "and a unit that left treatment is a control again one period "
            "later. Pass nonabsorbing=L (effects assumed stable after L "
            "periods, Stata lpdid's nonabsorbing(L)) or first_treatment=True "
            "(first entry against not-yet-treated units), and add "
            "one_off=True if each 1 is a shock confined to one period.",
            UserWarning,
            stacklevel=2,
        )

    if design is None:
        df, known = _close_gaps(df, unit, time, treatment)
        df["_d_window"] = known

    # Long-panel treatment change Δd_{i,t}.
    df["_d_prev"] = df.groupby(unit)[treatment].shift(1)
    df["_delta_d"] = df[treatment] - df["_d_prev"]

    # Identify "newly treated" events: delta_d == 1 (switch on).
    # LP-DiD canonical spec uses these as the treated arm at event time t.
    # A treatment that also switches off goes through ``design`` above
    # (nonabsorbing= / first_treatment=), not through this rule.

    h_min, h_max = horizons
    if h_min > h_max:
        raise ValueError("horizons must satisfy min <= max")

    # never-treated set (stable across horizons)
    if clean_controls == "never_treated":
        # Units that never have d == 1 in the whole sample.
        treated_ever = df.groupby(unit)[treatment].max()
        never_treated_ids = set(treated_ever[treated_ever == 0].index)
    else:
        never_treated_ids = None  # unused

    extra_cols = [
        c
        for c in dict.fromkeys([cluster_var] + effects + ([weights] if weights else []))
        if c not in (unit, time)
    ]

    def _own_sample(h: int) -> Optional[pd.DataFrame]:
        rows = _unweighted_sample(h)
        if rows is None or weights is None:
            return rows
        return rows[(rows[weights] > 0).to_numpy()]

    def _unweighted_sample(h: int) -> Optional[pd.DataFrame]:
        if design is not None:
            return design.sample(h)
        rows = _build_lp_did_sample(
            df=df,
            y=y,
            unit=unit,
            time=time,
            treatment=treatment,
            h=h,
            controls=regressors,
            clean_controls=clean_controls,
            never_treated_ids=never_treated_ids,
            extra_cols=extra_cols,
            pre_mean=pre_mean,
        )
        # A row with no cluster cannot enter the cluster-robust variance, so
        # it does not enter the regression either (as Stata's vce(cluster)).
        # Nor does a row whose absorbed effect is unknown.
        needed = effects + ([] if cluster is None else [cluster_var])
        if rows is None or not needed:
            return rows
        return rows[rows[needed].notna().all(axis=1).to_numpy()]

    common: Optional[pd.Index] = None
    if fixed_sample:
        for h in range(h_min if windowed else max(h_min, 0), h_max + 1):
            rows = _own_sample(h)
            index = pd.Index([]) if rows is None else rows.index
            common = index if common is None else common.intersection(index)

    def _sample(h: int) -> Optional[pd.DataFrame]:
        rows = _own_sample(h)
        if rows is None or common is None:
            return rows
        return rows[rows.index.isin(common)]

    estimator = partial(
        _equally_weighted_att if reweight else _ols_with_cluster_se,
        absorb=effects,
        weights=weights,
    )

    def _spanned(rows: pd.DataFrame, y_col: str) -> bool:
        if not (y_lags or dy_lags or effects):
            return False
        return _is_spanned(
            rows,
            y_col=y_col,
            x_cols=["_delta_d"] + regressors,
            time_col=time,
            time_fe=time_fe,
            absorb=effects,
        )

    def _bootstrap(
        rows: pd.DataFrame, y_col: str, se: Optional[float]
    ) -> Optional[Tuple[float, float, float]]:
        if n_boot is None or se is None or not (np.isfinite(se) and se > 0):
            return None
        return wild_lp_did(
            rows,
            y_col=y_col,
            x_cols=["_delta_d"] + regressors,
            time_col=time,
            cluster_col=cluster_var,
            time_fe=time_fe,
            absorb=effects,
            weights=weights,
            reweight=bool(reweight),
            n_boot=int(n_boot),
            seed=seed,
            alpha=alpha,
            se=float(se),
        )

    # Per-horizon regression
    es_rows: List[Dict[str, Any]] = []
    horizon_range = list(range(h_min, h_max + 1))
    horizon_scores: Dict[int, Dict[Any, float]] = {}
    no_comparison: List[int] = []
    spanned: List[int] = []

    for h in horizon_range:
        # Build long-difference sample: for each (i, t) where Δd_{i,t} is
        # observed, check that (i, t+h) exists, and that the "clean control"
        # condition holds across the relevant window.

        rows = _sample(h)
        usable = (
            rows is not None and len(rows) > 0 and _has_comparison(rows, time, time_fe)
        )
        if usable and _spanned(rows, "_dy"):
            usable = False
            spanned.append(h)
        elif not usable:
            no_comparison.append(h)
        if rows is None or not usable:
            # No sample, or no period in it holds both a treated observation
            # and a clean control: the coefficient is not identified (the
            # treated indicator is collinear with the period effects). Or the
            # covariates fit the treatment or the outcome exactly.
            es_rows.append(
                {
                    "relative_time": h,
                    "att": np.nan,
                    "se": np.nan,
                    "pvalue": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "type": "placebo" if h < 0 else "dynamic",
                    "n_obs": 0 if rows is None else int(len(rows)),
                }
            )
            continue

        # Regression: Δy ~ Δd + controls + time FE
        y_col = "_dy"
        x_cols = ["_delta_d"] + regressors
        horizon_scores[h] = {}
        beta_h, se_h, n_obs = estimator(
            rows,
            y_col=y_col,
            x_cols=x_cols,
            time_col=time,
            cluster_col=cluster_var,
            time_fe=time_fe,
            scores_out=horizon_scores[h],
        )

        z = beta_h / se_h if (se_h is not None and se_h > 0) else np.nan
        df_h = len(horizon_scores[h]) - 1
        p = _crit.two_sided_p(z, dist, df_h) if np.isfinite(z) else np.nan
        z_crit = _crit.crit_value(alpha, dist, df_h)
        es_rows.append(
            {
                "relative_time": h,
                "att": float(beta_h) if np.isfinite(beta_h) else np.nan,
                "se": (
                    float(se_h) if (se_h is not None and np.isfinite(se_h)) else np.nan
                ),
                "pvalue": p,
                "ci_lower": (
                    float(beta_h - z_crit * se_h)
                    if (se_h and np.isfinite(se_h))
                    else np.nan
                ),
                "ci_upper": (
                    float(beta_h + z_crit * se_h)
                    if (se_h and np.isfinite(se_h))
                    else np.nan
                ),
                "type": "placebo" if h < 0 else "dynamic",
                "n_obs": int(n_obs),
            }
        )
        boot = _bootstrap(rows, y_col, se_h)
        if boot is not None:
            es_rows[-1].update(zip(("pvalue", "ci_lower", "ci_upper"), boot))

    if 0 in no_comparison:
        raise DataInsufficient(
            "sp.lp_did: at horizon 0 no period holds both a unit entering "
            f"treatment and a clean control (clean_controls={clean_controls!r}), "
            "so the effect is not identified.",
            recovery_hint=(
                "Widen the control group: clean_controls='not_yet_treated', or "
                "with a treatment that switches off nonabsorbing=L with a "
                "smaller L. sp.check_absorbing describes the treatment paths."
                + (
                    " fixed_sample=True keeps only observations clean at every "
                    "horizon: shorten horizons or drop it."
                    if fixed_sample
                    else ""
                )
            ),
            diagnostics={
                "clean_controls": clean_controls,
                "horizons_without_comparison": no_comparison,
            },
        )
    if no_comparison:
        warnings.warn(
            f"sp.lp_did: horizon(s) {no_comparison} have no period with both a "
            "treated observation and a clean control and are not estimable "
            "(reported as NaN).",
            UserWarning,
            stacklevel=2,
        )

    if 0 in spanned:
        raise DataInsufficient(
            "sp.lp_did: at horizon 0 the covariates and absorbed effects "
            "reproduce the treatment indicator, so its effect is not identified.",
            recovery_hint="Drop absorb= columns that determine treatment timing.",
            diagnostics={"absorb": effects, "horizons_fitted_exactly": spanned},
        )
    if spanned:
        warnings.warn(
            f"sp.lp_did: at horizon(s) {spanned} the covariates fit the long "
            "difference or the treatment exactly, so there is nothing to "
            "estimate (reported as NaN). Outcome lags do this to the shallow "
            "leads; judge pre-trends on deeper ones.",
            UserWarning,
            stacklevel=2,
        )

    es_df = _dc.event_study_frame(es_rows)

    # Joint covariance across horizons. Each horizon is its own regression,
    # but all of them are clustered on the same units, so stacking their
    # per-cluster scores gives the cross-horizon covariance (Stata ``suest``
    # logic); the diagonal is exactly each regression's CR1 variance.
    _est_h = [
        r["relative_time"]
        for r in es_rows
        if np.isfinite(r["se"]) and horizon_scores.get(r["relative_time"])
    ]
    es_vcov = None
    if _est_h:
        _S = pd.DataFrame({h: pd.Series(horizon_scores[h]) for h in _est_h}).fillna(0.0)
        _M = _S.to_numpy()
        es_vcov = pd.DataFrame(_M.T @ _M, index=_est_h, columns=_est_h)

    # Pooled estimates, as Stata ``lpdid`` reports them: one regression whose
    # left-hand side is the *average* long difference over the post window,
    # ``mean_{h=0..H} Y_{t+h} - Y_{t-1}``, on the sample that is a clean
    # control through ``t+H`` (the horizon-``H`` sample); and the mirror
    # image over the pre window ``[h_min, -2]`` (``-1`` is the reference).
    pooled: Dict[str, Any] = {}
    post = pooled_post or (0, h_max)
    pre = pooled_pre or (h_min, -2)
    for label, hs, h_anchor in (
        ("post", list(range(post[0], post[1] + 1)), post[1]),
        ("pre", list(range(pre[0], pre[1] + 1)), pre[0]),
    ):
        if not hs:
            continue
        pooled[label] = _pooled_lp_did(
            df=df,
            y=y,
            unit=unit,
            time=time,
            hs=hs,
            sample=None if h_anchor in no_comparison else _sample(h_anchor),
            pooled_outcome=None if design is None else design.pooled_outcome(hs),
            controls=regressors,
            cluster_var=cluster_var,
            time_fe=time_fe,
            alpha=alpha,
            estimator=estimator,
            pre_mean=pre_mean,
            bootstrap=_bootstrap,
            spanned=_spanned,
            dist=dist,
        )

    # Headline estimate: ATT at horizon 0.
    n_clusters = len(horizon_scores.get(0, {}))
    h0_row = next((r for r in es_rows if r["relative_time"] == 0), None)
    if h0_row is None:
        headline_est = np.nan
        headline_se = np.nan
        headline_ci = (np.nan, np.nan)
        headline_p = np.nan
    else:
        headline_est = h0_row["att"]
        headline_se = h0_row["se"]
        headline_ci = (h0_row["ci_lower"], h0_row["ci_upper"])
        headline_p = h0_row["pvalue"]

    return CausalResult(
        method="LP-DiD (Dube-Girardi-Jordà-Taylor 2023)",
        estimand=(
            "ATT at event-time h=0"
            if not nonabs_mode
            else (
                f"ATT of {'a first' if first_treatment else 'a'} one-period "
                "shock at event-time h=0"
                if one_off
                else (
                    "ATT of a first entry into treatment at event-time h=0"
                    if first_treatment
                    else "ATT of an entry into treatment at event-time h=0"
                )
            )
        ),
        estimate=headline_est,
        se=headline_se,
        pvalue=headline_p,
        ci=headline_ci,
        alpha=alpha,
        n_obs=int(len(df)),
        model_info={
            "event_study": es_df,
            "event_study_vcov": es_vcov,
            "horizons": horizon_range,
            "clean_controls": clean_controls,
            "nonabsorbing": None if nonabsorbing is None else int(nonabsorbing),
            "first_treatment": bool(first_treatment),
            "one_off": bool(one_off),
            "reweight": bool(reweight),
            "fixed_sample": bool(fixed_sample),
            "pre_mean": pre_mean,
            "inference": (
                "cluster-robust"
                if n_boot is None
                else "wild cluster bootstrap (restricted, Rademacher)"
            ),
            "n_boot": None if n_boot is None else int(n_boot),
            # Horizon 0. The other horizons use the clusters of their sample.
            "n_clusters": n_clusters,
            "conventions": _crit.conventions(
                None,
                dist if n_boot is None else "bootstrap",
                n_clusters - 1 if n_boot is None and dist == "t" else None,
            ),
            "time_fe": time_fe,
            "cluster_var": cluster_var,
            "unit_var": unit,
            "controls": controls,
            # ``pooled['post']`` / ``pooled['pre']``: the lpdid pooled
            # regressions over the post window [0, h_max] and the pre window
            # [h_min, -2]; each is {estimate, se, pvalue, ci_lower, ci_upper,
            # n_obs, horizons}.
            "pooled": pooled,
            # Horizons whose sample had no treated-versus-control comparison.
            "horizons_without_comparison": no_comparison,
            # Horizons the covariates or absorbed effects fit exactly.
            "horizons_fitted_exactly": spanned,
            "y_lags": y_lags,
            "dy_lags": dy_lags,
            "absorb": effects or None,
            "weights": weights,
            # Not implemented: joint placebo test + overall Wald across horizons
            # will follow a subsequent PR; left out here to keep MVP honest.
            "joint_placebo_test": None,
            "joint_overall_test": None,
        },
    )


def _has_comparison(sample: pd.DataFrame, time: str, time_fe: bool) -> bool:
    """Whether the treated indicator varies where it has to.

    With period effects the coefficient is identified only from periods that
    hold both a treated observation and a control; without them, from the
    sample holding both.
    """
    d = sample["_delta_d"]
    if not time_fe:
        return bool(d.nunique() > 1)
    return bool((d.groupby(sample[time]).nunique() > 1).any())


def _pooled_lp_did(
    *,
    df: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    hs: List[int],
    sample: Optional[pd.DataFrame],
    pooled_outcome: Optional[pd.DataFrame],
    controls: List[str],
    cluster_var: str,
    time_fe: bool,
    alpha: float,
    estimator: Any,
    pre_mean: Optional[Union[int, str]],
    bootstrap: Any,
    spanned: Any,
    dist: str,
) -> Dict[str, Any]:
    """One pooled LP-DiD regression over the horizons ``hs``.

    Mirrors ``lpdid``: the left-hand side is the average of ``Y_{t+h}`` over
    ``hs`` minus ``Y_{t-1}`` and the sample is the clean-control sample of the
    anchor horizon (the end of the window), so every observation in it has a
    clean window covering all of ``hs``. ``sample`` is that anchor sample;
    ``pooled_outcome`` carries the averaged long difference when it has
    already been formed on the calendar grid (the non-absorbing modes).
    """
    empty = {
        "estimate": np.nan,
        "se": np.nan,
        "pvalue": np.nan,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "n_obs": 0,
        "horizons": list(hs),
    }
    if sample is None or len(sample) == 0:
        return empty
    if pooled_outcome is not None:
        local = pooled_outcome
    else:
        local = df[[unit, time, y]].copy()
        grp = local.groupby(unit)[y]
        local["_y_base"] = _baseline(local, y, unit, pre_mean)
        leads = np.column_stack([grp.shift(-h).values for h in hs])
        local["_y_avg"] = leads.mean(axis=1)
        local["_dy_pooled"] = local["_y_avg"] - local["_y_base"]
    merged = sample.merge(
        local[[unit, time, "_dy_pooled"]], on=[unit, time], how="left"
    )
    merged = merged[np.isfinite(merged["_dy_pooled"].values)]
    if len(merged) == 0:
        return empty
    if not _has_comparison(merged, time, time_fe) or spanned(merged, "_dy_pooled"):
        return {**empty, "n_obs": int(len(merged))}
    scores: Dict[Any, float] = {}
    beta, se, n_obs = estimator(
        merged,
        y_col="_dy_pooled",
        x_cols=["_delta_d"] + controls,
        time_col=time,
        cluster_col=cluster_var,
        time_fe=time_fe,
        scores_out=scores,
    )
    if se is None or not np.isfinite(se) or se <= 0:
        return {
            **empty,
            "estimate": float(beta) if np.isfinite(beta) else np.nan,
            "n_obs": int(n_obs),
        }
    df_crit = len(scores) - 1
    z_crit = _crit.crit_value(alpha, dist, df_crit)
    pvalue, lower, upper = bootstrap(merged, "_dy_pooled", se) or (
        _crit.two_sided_p(beta / se, dist, df_crit),
        beta - z_crit * se,
        beta + z_crit * se,
    )
    return {
        "estimate": float(beta),
        "se": float(se),
        "pvalue": float(pvalue),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "n_obs": int(n_obs),
        "horizons": list(hs),
    }
