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
   Not verified against ``lpdid``: the ``rw`` reweighting option and
   covariates.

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
- Weighting: untreated-unit aggregation uses equal weights per the
  paper's "regression LP-DiD"; the reweighted variant is out of scope
  for this MVP.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _core as _dc
from ._lp_did_nonabsorbing import NonabsorbingDesign, has_reversal
from .event_study import _outer_sum, _unsortable


@records_call("lp_did")
@accepts_aliases(_strict=True, id="unit", treat="treatment", covariates="controls")
@accepts_vce(default="cluster")
@_expands_categorical("controls")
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
        or a non-absorbing mode meets duplicate unit-period rows.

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

    In these modes periods are matched on the calendar: the panel is
    completed to the full unit x period grid, a missing row is a missing
    outcome, and the time column's sorted distinct values are taken to be
    consecutive periods. The estimates reproduce Stata ``lpdid``'s
    ``nonabsorbing()`` option. ``sp.did_multiplegt_dyn`` (no restriction on
    carry-over, ``by_path=`` to separate the paths), ``sp.fect`` and
    ``sp.panel_match`` answer neighbouring questions; see the guide
    "Treatment that switches off and on again".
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
        },
        function="sp.lp_did",
    )

    # Ensure sorted and treatment binary.
    if not set(df[treatment].dropna().unique()) <= {0, 1}:
        raise ValueError(f"Treatment column {treatment!r} must be binary 0/1")
    if nonabs_mode:
        # A row without a unit or a period has no place on the calendar grid.
        df = df[df[unit].notna() & df[time].notna()]
    df = df.sort_values([unit, time]).reset_index(drop=True)

    cluster_var = cluster if cluster is not None else unit
    design: Optional[NonabsorbingDesign] = None
    if nonabs_mode:
        if bool(df.duplicated([unit, time]).any()):
            raise MethodIncompatibility(
                "nonabsorbing= / first_treatment= need one row per unit and "
                f"period; ({unit!r}, {time!r}) has duplicates.",
                recovery_hint="Aggregate to one row per unit and period first.",
                diagnostics={"n_duplicates": int(df.duplicated([unit, time]).sum())},
            )
        design = NonabsorbingDesign(
            df,
            y=y,
            unit=unit,
            time=time,
            treatment=treatment,
            stabilization=None if nonabsorbing is None else int(nonabsorbing),
            first_treatment=bool(first_treatment),
            clean_controls=clean_controls,
            carry=list(controls or []) + [cluster_var],
        )
    elif has_reversal(df, unit, treatment):
        warnings.warn(
            f"sp.lp_did: treatment {treatment!r} switches back off in some "
            "units, and the absorbing-treatment sample rule is being applied: "
            "every entry is an event whether or not the unit stays treated, "
            "and a unit that left treatment is a control again one period "
            "later. Pass nonabsorbing=L (effects assumed stable after L "
            "periods, Stata lpdid's nonabsorbing(L)) or first_treatment=True "
            "(first entry against not-yet-treated units).",
            UserWarning,
            stacklevel=2,
        )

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

    extra_cols = [cluster_var] if cluster_var not in (unit, time) else []

    def _sample(h: int) -> Optional[pd.DataFrame]:
        if design is not None:
            return design.sample(h)
        rows = _build_lp_did_sample(
            df=df,
            y=y,
            unit=unit,
            time=time,
            treatment=treatment,
            h=h,
            controls=controls or [],
            clean_controls=clean_controls,
            never_treated_ids=never_treated_ids,
            extra_cols=extra_cols,
        )
        if rows is None or cluster is None:
            return rows
        # A row with no cluster cannot enter the cluster-robust variance, so
        # it does not enter the regression either (as Stata's vce(cluster)).
        return rows[rows[cluster_var].notna().to_numpy()]

    # Per-horizon regression
    es_rows: List[Dict[str, Any]] = []
    horizon_range = list(range(h_min, h_max + 1))
    horizon_scores: Dict[int, Dict[Any, float]] = {}
    no_comparison: List[int] = []

    for h in horizon_range:
        # Build long-difference sample: for each (i, t) where Δd_{i,t} is
        # observed, check that (i, t+h) exists, and that the "clean control"
        # condition holds across the relevant window.

        rows = _sample(h)
        if rows is None or len(rows) == 0 or not _has_comparison(rows, time, time_fe):
            # No sample, or no period in it holds both a treated observation
            # and a clean control: the coefficient is not identified (the
            # treated indicator is collinear with the period effects).
            no_comparison.append(h)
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
        x_cols = ["_delta_d"] + (controls or [])
        horizon_scores[h] = {}
        beta_h, se_h, n_obs = _ols_with_cluster_se(
            rows,
            y_col=y_col,
            x_cols=x_cols,
            time_col=time,
            cluster_col=cluster_var,
            time_fe=time_fe,
            scores_out=horizon_scores[h],
        )

        z = beta_h / se_h if (se_h is not None and se_h > 0) else np.nan
        p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
        z_crit = stats.norm.ppf(1 - alpha / 2)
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

    if 0 in no_comparison:
        raise DataInsufficient(
            "sp.lp_did: at horizon 0 no period holds both a unit entering "
            f"treatment and a clean control (clean_controls={clean_controls!r}), "
            "so the effect is not identified.",
            recovery_hint=(
                "Widen the control group: clean_controls='not_yet_treated', or "
                "with a treatment that switches off nonabsorbing=L with a "
                "smaller L. sp.check_absorbing describes the treatment paths."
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
    for label, hs, h_anchor in (
        ("post", list(range(0, h_max + 1)), h_max),
        ("pre", list(range(h_min, -1)), h_min),
    ):
        if not hs or (label == "post" and h_max < 0) or (label == "pre" and h_min > -2):
            continue
        pooled[label] = _pooled_lp_did(
            df=df,
            y=y,
            unit=unit,
            time=time,
            hs=hs,
            sample=None if h_anchor in no_comparison else _sample(h_anchor),
            pooled_outcome=None if design is None else design.pooled_outcome(hs),
            controls=controls or [],
            cluster_var=cluster_var,
            time_fe=time_fe,
            alpha=alpha,
        )

    # Headline estimate: ATT at horizon 0.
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
                "ATT of a first entry into treatment at event-time h=0"
                if first_treatment
                else "ATT of an entry into treatment at event-time h=0"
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
            "time_fe": time_fe,
            "cluster_var": cluster_var,
            "controls": controls,
            # ``pooled['post']`` / ``pooled['pre']``: the lpdid pooled
            # regressions over the post window [0, h_max] and the pre window
            # [h_min, -2]; each is {estimate, se, pvalue, ci_lower, ci_upper,
            # n_obs, horizons}.
            "pooled": pooled,
            # Horizons whose sample had no treated-versus-control comparison.
            "horizons_without_comparison": no_comparison,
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
        local["_y_base"] = grp.shift(1)
        leads = np.column_stack([grp.shift(-h).values for h in hs])
        local["_y_avg"] = leads.mean(axis=1)
        local["_dy_pooled"] = local["_y_avg"] - local["_y_base"]
    merged = sample.merge(
        local[[unit, time, "_dy_pooled"]], on=[unit, time], how="left"
    )
    merged = merged[np.isfinite(merged["_dy_pooled"].values)]
    if len(merged) == 0:
        return empty
    if not _has_comparison(merged, time, time_fe):
        return {**empty, "n_obs": int(len(merged))}
    beta, se, n_obs = _ols_with_cluster_se(
        merged,
        y_col="_dy_pooled",
        x_cols=["_delta_d"] + controls,
        time_col=time,
        cluster_col=cluster_var,
        time_fe=time_fe,
    )
    if se is None or not np.isfinite(se) or se <= 0:
        return {
            **empty,
            "estimate": float(beta) if np.isfinite(beta) else np.nan,
            "n_obs": int(n_obs),
        }
    z_crit = stats.norm.ppf(1 - alpha / 2)
    z = beta / se
    return {
        "estimate": float(beta),
        "se": float(se),
        "pvalue": float(2 * (1 - stats.norm.cdf(abs(z)))),
        "ci_lower": float(beta - z_crit * se),
        "ci_upper": float(beta + z_crit * se),
        "n_obs": int(n_obs),
        "horizons": list(hs),
    }


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------


def _build_lp_did_sample(
    *,
    df: pd.DataFrame,
    y: str,
    unit: str,
    time: str,
    treatment: str,
    h: int,
    controls: List[str],
    clean_controls: str,
    never_treated_ids: Optional[set],
    extra_cols: Optional[List[str]] = None,
) -> Optional[pd.DataFrame]:
    """Assemble the regression sample at horizon h.

    For each unit × period where treatment change Δd_{i,t} is observed
    (delta_d ∈ {-1, 0, 1}), include the observation if
    - Y_{i, t+h} exists (period t+h observed for unit i),
    - Y_{i, t-1} exists (already guaranteed since we computed delta_d),
    - "clean control" condition holds: treatment is stable (equal to
      pre-switch value) from t−1 through t+h for the control arm.

    Returns a DataFrame with columns
    [unit, time, _dy, _delta_d, *controls] or None if empty.
    """
    # Compute Δy_{i, t+h} = Y_{i, t+h} − Y_{i, t−1}
    # In the long panel, Y_{i, t−1} is the lag of y at t; Y_{i, t+h} is the
    # lead by h relative to t.
    df_local = df.copy()
    df_local["_y_base"] = df_local.groupby(unit)[y].shift(1)  # Y_{t−1}
    df_local["_y_future"] = df_local.groupby(unit)[y].shift(-h)  # Y_{t+h}
    df_local["_dy"] = df_local["_y_future"] - df_local["_y_base"]

    # Clean control condition.
    # For switch-on event at t (delta_d == 1):
    #   control units have d_{t−1} == 0 AND stable 0 through t+h.
    # For stay-at-zero control:
    #   d_{t−1} == 0 AND d stays == 0 through t+h.
    # We implement this by requiring, for each row:
    #   treatment value at t equals treatment value at t-1 OR the unit is
    #   "newly treated" (treated arm). The controls must have d == 0 from
    #   t−1 through t+h.

    # Stable-0 flag for each (i, t): treatment equals 0 for all periods in
    # [t−1, t+h] for this unit. For h >= 0, we check [t−1, t+h]; for h < 0
    # (placebo), we check [t+h, t−1] -- the periods whose outcomes enter the
    # long difference Y_{t+h} - Y_{t-1}.  This is the Stata ``lpdid`` rule
    # (``CCS_m<h> = CCS_0``: a control is any observation untreated at t,
    # with the lead-h difference observed).  Requiring one period more,
    # [t+h-1, t-1], drops the earliest observable calendar year at every
    # lead: the pure-control observations it removes leave the coefficient
    # unchanged but shift the residual degrees of freedom, and at the deepest
    # lead it removes early switchers and moves the point estimate.
    window_start_offset = min(-1, h)
    window_end_offset = max(0, h)

    is_stable_zero = _stable_zero_window(
        df_local, unit, time, treatment, window_start_offset, window_end_offset
    )

    df_local["_stable_zero_window"] = is_stable_zero

    # Sample: rows where Δy is computable AND
    # (treated: delta_d == 1) OR
    # (clean control: stable zero across the window AND
    #   if clean_controls == 'never_treated', unit is in never_treated set)
    treated_mask = df_local["_delta_d"] == 1
    if clean_controls == "never_treated":
        control_mask = (
            df_local[unit].isin(never_treated_ids) & df_local["_stable_zero_window"]
        )
    else:
        control_mask = df_local["_stable_zero_window"] & (df_local["_delta_d"] == 0)

    keep = (treated_mask | control_mask) & df_local["_dy"].notna()
    for c in controls:
        keep &= df_local[c].notna()

    carried = [c for c in (extra_cols or []) if c not in controls]
    sample = df_local.loc[
        keep, [unit, time, "_dy", "_delta_d"] + controls + carried
    ].copy()
    if len(sample) == 0:
        return None
    # Ensure delta_d is coded 0/1 for the regression (treated = 1).
    sample["_delta_d"] = sample["_delta_d"].clip(lower=0).astype(float)
    return sample


def _stable_zero_window(
    df: pd.DataFrame, unit: str, time: str, treatment: str, lo: int, hi: int
) -> np.ndarray:
    """Rows whose unit has treatment 0 at every row position in ``[k+lo, k+hi]``.

    The window is counted in **rows of the unit**, not calendar periods, and
    must lie entirely inside the unit's rows. ``df`` is sorted by
    ``[unit, time]`` with a default index.
    """
    codes = df.groupby(unit).ngroup().to_numpy()
    n = len(codes)
    if n == 0:
        return np.zeros(0, dtype=bool)
    new_run = np.r_[True, codes[1:] != codes[:-1]]
    times = df[time]
    tied = (
        bool(times.isna().any())
        or bool(df.duplicated([unit, time]).any())
        or int(new_run.sum()) != len(np.unique(codes))
    )
    if tied:
        # Ties in (unit, time) leave the within-unit order to the sort; only
        # the per-unit definition reproduces it.
        return _stable_zero_window_by_unit(df, unit, time, treatment, lo, hi)
    starts = np.flatnonzero(new_run)
    run_id = np.cumsum(new_run) - 1
    sizes = np.diff(np.r_[starts, n])
    pos = np.arange(n) - starts[run_id]
    inside = (pos + lo >= 0) & (pos + hi < sizes[run_id]) & (codes >= 0)
    not_zero = np.r_[0, np.cumsum(~(df[treatment].to_numpy() == 0))]
    rows = np.flatnonzero(inside)
    out = np.zeros(n, dtype=bool)
    out[rows] = not_zero[rows + hi + 1] == not_zero[rows + lo]
    return out


def _stable_zero_window_by_unit(
    df: pd.DataFrame, unit: str, time: str, treatment: str, lo: int, hi: int
) -> np.ndarray:
    """Per-unit definition of :func:`_stable_zero_window` (tied rows)."""
    out = np.zeros(len(df), dtype=bool)
    for _uid, idx in df.groupby(unit).groups.items():
        u_df = df.loc[idx].sort_values(time)
        treat_vals = u_df[treatment].values
        n = len(treat_vals)
        for k in range(n):
            w_lo = k + lo
            w_hi = k + hi
            if w_lo < 0 or w_hi >= n:
                continue
            if np.all(treat_vals[w_lo : w_hi + 1] == 0):
                out[u_df.index[k]] = True
    return out


def _ols_with_cluster_se(
    sample: pd.DataFrame,
    *,
    y_col: str,
    x_cols: List[str],
    time_col: str,
    cluster_col: str,
    time_fe: bool,
    scores_out: Optional[Dict[Any, float]] = None,
) -> Tuple[float, Optional[float], int]:
    """OLS with cluster-robust SE. Returns (β on first x, SE on first x, n).

    When ``scores_out`` is a dict it is filled with the per-cluster
    influence of the first coefficient, ``sqrt(c) * [(X'X)^-1 X_g' u_g]_0``
    with ``c`` this regression's CR1 factor, so the squared scores sum to
    the reported variance and scores from several horizons' regressions
    give their joint (``suest``-style) covariance.
    """
    y = sample[y_col].values.astype(float)
    X_parts = [sample[c].values.astype(float).reshape(-1, 1) for c in x_cols]

    # Time FE via one-hot minus baseline.
    if time_fe:
        time_vals = sample[time_col].values
        unique_times = np.unique(time_vals)
        if len(unique_times) > 1:
            # Drop one for identification.
            for t in unique_times[1:]:
                X_parts.append((time_vals == t).astype(float).reshape(-1, 1))

    # Intercept.
    X_parts.append(np.ones((len(y), 1)))

    X = np.hstack(X_parts)

    # Drop rows with any NaN in X or y.
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[valid], y[valid]
    n, k = X.shape
    if n <= k:
        return np.nan, None, 0

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Cluster-robust SE.
    clusters = (
        sample.loc[sample.index[valid[: len(sample)]], cluster_col].values
        if valid.sum() == len(sample)
        else sample[cluster_col].values[valid]
    )
    if _unsortable(np.asarray(clusters)):
        unique_clusters = np.unique(clusters)
        n_cl = len(unique_clusters)
        cluster_scores = np.vstack(
            [X[clusters == c].T @ resid[clusters == c] for c in unique_clusters]
        )
    else:
        # Rows are gathered cluster by cluster (stable, so in their original
        # order) and each score is the same BLAS product the masked loop
        # formed. The operands are copied out of the sorted arrays because a
        # BLAS kernel can round differently on an unaligned view.
        unique_clusters, codes = np.unique(clusters, return_inverse=True)
        codes = np.asarray(codes).reshape(-1)
        n_cl = len(unique_clusters)
        order = np.argsort(codes, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=n_cl))]
        # ``clusters == nan`` never matched: a missing cluster is counted but
        # carries a zero score.
        matched = ~pd.isna(unique_clusters)
        Xs, rs = X[order], resid[order]
        cluster_scores = np.zeros((n_cl, k))
        for g in np.flatnonzero(matched):
            lo, hi = bounds[g], bounds[g + 1]
            cluster_scores[g] = Xs[lo:hi].copy().T @ rs[lo:hi].copy()
    meat = _outer_sum(cluster_scores)
    correction = (n_cl / max(n_cl - 1, 1)) * ((n - 1) / max(n - k, 1))
    var_cov = correction * (XtX_inv @ meat @ XtX_inv)
    if scores_out is not None:
        row0 = XtX_inv[0]
        root_c = float(np.sqrt(correction))
        for g, c in enumerate(unique_clusters):
            scores_out[c] = root_c * float(row0 @ cluster_scores[g].copy())

    beta_first = float(beta[0])
    se_first = float(np.sqrt(max(var_cov[0, 0], 0.0)))
    return beta_first, se_first, int(n)
