"""
DID Analysis Workflow — one-call DID analysis.

Automates the standard DID workflow from Cunningham (2021, *Causal
Inference: The Mixtape*):

1. Design detection — 2×2, staggered, or panel
2. Bacon decomposition — diagnose TWFE issues (staggered only)
3. Method selection — auto-pick best estimator or use user's choice
4. Main estimation — ATT with chosen estimator
5. Event study — dynamic treatment effects + pre-trend test
6. Sensitivity — honest_did parallel trends sensitivity (optional)

Returns a ``DIDAnalysis`` result object that bundles everything.

References
----------
Cunningham, S. (2021). *Causal Inference: The Mixtape*. Yale University
Press. Ch. 9: Difference-in-Differences.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._input_validation import require_choice
from ..core._call_record import records_call
from ..core._critical import level_label
from ..core._vcov_spec import accepts_vce
from ..core.results import CausalResult
from ._core import require_bool


@dataclass
class DIDAnalysis:
    """Bundled results from a full DID analysis workflow.

    Returned by :func:`sp.did_analysis`; bundles the detected design, the
    main ATT estimate, optional event study / Bacon decomposition /
    honest-DID sensitivity, and a step-by-step log. Use ``.summary()``
    for a human-readable report and ``.plot()`` for the event study.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> post = np.tile([0, 1], n)
    >>> policy = np.repeat(rng.integers(0, 2, size=n), 2)
    >>> wage = (2.0 + 0.5 * post + 1.0 * (policy * post)
    ...         + rng.normal(size=2 * n))
    >>> df = pd.DataFrame({'post': post, 'policy': policy, 'wage': wage})
    >>> report = sp.did_analysis(df, y='wage', treat='policy',
    ...                          time='post', run_sensitivity=False)
    >>> isinstance(report, sp.DIDAnalysis)
    True
    >>> report.design
    '2x2'
    """

    design: str
    method_used: str
    main_result: CausalResult
    event_study_result: Optional[CausalResult] = None
    bacon: Optional[Dict[str, Any]] = None
    sensitivity: Optional[pd.DataFrame] = None
    diagnostics: Optional[Dict[str, Any]] = None
    steps_log: List[str] = field(default_factory=list)
    degradations: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        """Print comprehensive analysis summary."""
        lines = []
        lines.append("=" * 65)
        lines.append("DID Analysis Report")
        lines.append("=" * 65)
        lines.append(f"Design detected : {self.design}")
        lines.append(f"Method used     : {self.method_used}")
        lines.append("")

        # Main result
        r = self.main_result
        lines.append("--- Main Estimate ---")
        lines.append(f"  ATT      = {r.estimate:.6f}")
        lines.append(f"  SE       = {r.se:.6f}")
        lines.append(f"  p-value  = {r.pvalue:.4f}")
        lines.append(
            f"  {level_label(getattr(r, 'alpha', None))} CI   = [{r.ci[0]:.6f}, {r.ci[1]:.6f}]"
        )
        lines.append(f"  N        = {r.n_obs}")
        lines.append("")

        # Bacon decomposition
        if self.bacon is not None:
            lines.append("--- Bacon Decomposition ---")
            forbidden = float(self.bacon.get("already_treated_control_weight_share", 0))
            lines.append(
                f"  TWFE estimate          = {self.bacon.get('beta_twfe', 'N/A'):.6f}"
            )
            lines.append(f"  Already-treated controls = {forbidden:.1%} of the weight")
            if forbidden > 0:
                lines.append(
                    "  ⚠ TWFE uses already-treated units as controls; it is biased"
                )
                lines.append(
                    "    when effects differ across cohorts or over time. Report a"
                )
                lines.append("    heterogeneity-robust estimator (Callaway-Sant'Anna).")
            else:
                lines.append(
                    "  ✓ No comparison uses already-treated units as controls."
                )
            lines.append("")

        # Event study
        if self.event_study_result is not None:
            raw_mi = self.event_study_result.model_info
            mi = raw_mi if isinstance(raw_mi, dict) else {}
            lines.append("--- Event Study ---")
            pretrend_p = (self.diagnostics or {}).get("pretrend_pvalue")
            if pretrend_p is None:
                pretrend_p = mi.get("pretrend_pvalue")
            if pretrend_p is None and isinstance(mi.get("pretrend_test"), dict):
                pretrend_p = mi["pretrend_test"].get("pvalue")
            source = (self.diagnostics or {}).get("event_study_source")
            if source:
                lines.append(f"  Path from              : {source}")
            if pretrend_p is not None:
                lines.append(f"  Pre-trend test p-value = {pretrend_p:.4f}")
                if pretrend_p < 0.05:
                    lines.append(
                        "  ⚠ Pre-trend test rejects at 5% — parallel trends concern."
                    )
                else:
                    lines.append(
                        "  Pre-trend test does not reject at 5% -- not evidence "
                        "that parallel trends hold (low power; see "
                        "sp.pretrends_power / sp.honest_did)."
                    )
            lines.append("")

        # Sensitivity
        if self.sensitivity is not None and len(self.sensitivity) > 0:
            lines.append("--- Sensitivity (Honest DID) ---")
            m_star = self.sensitivity.attrs.get("breakdown_m")
            if m_star is None:
                last = self.sensitivity[self.sensitivity["rejects_zero"]].tail(1)
                m_star = last.iloc[0]["M"] if len(last) else None
            if m_star is not None and bool(self.sensitivity["rejects_zero"].iloc[0]):
                lines.append(f"  Breakdown M* = {float(m_star):.4f}")
                lines.append(
                    "  (Largest violation magnitude where effect remains significant)"
                )
            else:
                lines.append("  Effect not significant even at M=0.")
            lines.append("")

        # Steps log
        if self.steps_log:
            lines.append("--- Analysis Steps ---")
            for i, step in enumerate(self.steps_log, 1):
                lines.append(f"  {i}. {step}")

        lines.append("=" * 65)
        return "\n".join(lines)

    def plot(self, **kwargs: Any) -> Any:
        """Plot event study if available, else main result."""
        if self.event_study_result is not None:
            return self.event_study_result.plot(**kwargs)
        return self.main_result.plot(**kwargs)


def _default_bjs_leads(data: pd.DataFrame, cohort: str, time: str) -> int:
    """Leads the imputation pre-trend regression can carry by default.

    At most four, and at most one fewer than the longest pre-treatment
    history: with a lead for every pre-treatment period no reference period
    is left and ``did_imputation`` refuses.
    """
    periods = np.sort(pd.unique(data[time].dropna()))
    g = pd.to_numeric(data[cohort], errors="coerce")
    g = g[np.isfinite(g) & (g > 0) & (g <= periods[-1])]
    if g.empty:
        return 0
    longest = int(np.searchsorted(periods, g.max(), side="left"))
    return int(max(0, min(4, longest - 1)))


# Design-based estimators: identification comes from random adoption *timing*,
# not parallel trends. They are reachable through this dispatcher, but the
# parallel-trends diagnostics below (event study, pre-trend test, honest-DiD)
# do not apply to them and are deliberately skipped rather than reported as
# passing.
_DESIGN_BASED_METHODS = ("staggered_rollout", "staggered_cs", "staggered_sa")


@records_call("did_analysis")
@accepts_vce(default=("hc1", "robust"), native={"nonrobust": {"robust": False}})
def did_analysis(
    data: pd.DataFrame,
    y: str,
    treat: str,
    time: str,
    id: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    method: str = "auto",
    estimator: str = "dr",
    control_group: str = "nevertreated",
    run_bacon: bool = True,
    run_event_study: bool = True,
    run_sensitivity: bool = True,
    event_window: Optional[tuple[int, int]] = None,
    cluster: Optional[str] = None,
    robust: bool = True,
    alpha: float = 0.05,
    **kwargs: Any,
) -> DIDAnalysis:
    """
    Comprehensive DID analysis workflow.

    Runs the full DID analysis pipeline in one call: design detection,
    Bacon decomposition (staggered), estimation, event study, and
    honest_did sensitivity analysis.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable name.
    treat : str
        Treatment variable. For 2×2: binary (0/1).
        For staggered: first treatment period (0 = never treated).
    time : str
        Time period variable.
    id : str, optional
        Unit identifier. Required for staggered designs.
    covariates : list of str, optional
        Control variables.
    method : str, default 'auto'
        Estimation method: 'auto', '2x2', 'cs', 'sa', 'bjs', 'sdid'.
    estimator : str, default 'dr'
        For CS: 'dr', 'ipw', or 'reg'.
    control_group : str, default 'nevertreated'
        For CS/SA: 'nevertreated' or 'notyettreated'.
    run_bacon : bool, default True
        Run Bacon decomposition for staggered designs.
    run_event_study : bool, default True
        Run event study for dynamic effects + pre-trend test.
    run_sensitivity : bool, default True
        Run honest_did sensitivity analysis.
    event_window : tuple of (int, int), optional
        Event study window, e.g. (-5, 5). Auto-detected if None.
    cluster : str, optional
        Cluster variable for standard errors.
    robust : bool, default True
        HC1 robust standard errors.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    DIDAnalysis
        Bundled results with ``.summary()``, ``.plot()`` methods.

    Examples
    --------
    Classic 2×2:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> post = np.tile([0, 1], n)
    >>> policy = np.repeat(rng.integers(0, 2, size=n), 2)
    >>> wage = 2.0 + 0.5 * post + 1.0 * (policy * post) + rng.normal(size=2 * n)
    >>> df = pd.DataFrame({'post': post, 'policy': policy, 'wage': wage})
    >>> report = sp.did_analysis(df, y='wage', treat='policy', time='post')
    >>> type(report).__name__
    'DIDAnalysis'
    >>> print(report.summary())  # doctest: +SKIP

    Staggered — full pipeline (design auto-detected from ``id``):

    >>> rows = []
    >>> cohorts = rng.choice([0, 3, 4], size=60)
    >>> for i in range(60):
    ...     g = cohorts[i]
    ...     for t in range(1, 7):
    ...         treated = 1 if (g > 0 and t >= g) else 0
    ...         earn = 1.0 + 0.3 * t + 1.5 * treated + rng.normal()
    ...         rows.append({'worker': i, 'year': t,
    ...                      'first_treat': g, 'earnings': earn})
    >>> panel = pd.DataFrame(rows)
    >>> report = sp.did_analysis(panel, y='earnings', treat='first_treat',
    ...                          time='year', id='worker')
    >>> report.design
    'staggered'
    >>> report.plot()  # doctest: +SKIP

    Quick estimate only (skip diagnostics):

    >>> report = sp.did_analysis(panel, y='earnings', treat='first_treat',
    ...                          time='year', id='worker',
    ...                          run_bacon=False, run_sensitivity=False)
    """
    require_choice(
        control_group,
        ("nevertreated", "notyettreated"),
        argument="control_group",
        function="did_analysis",
    )
    require_choice(
        estimator,
        ("dr", "drimp", "ipw", "stdipw", "ipw_abadie", "reg"),
        argument="estimator",
        function="did_analysis",
    )
    robust = require_bool(robust, argument="robust")
    from ..workflow._degradation import record_degradation
    from .aggte import aggte
    from .bacon import bacon_decomposition
    from .callaway_santanna import callaway_santanna
    from .did_2x2 import did_2x2
    from .did_imputation import did_imputation
    from .honest_did import honest_did
    from .pretrends import pretrends_test
    from .sun_abraham import sun_abraham

    steps: List[str] = []
    bacon_result = None
    es_result = None
    sens_result = None
    diag: Dict[str, Any] = {}
    degradations: List[Dict[str, Any]] = []

    def _degrade(section: str, exc: BaseException) -> None:
        record_degradation(degradations, section=f"did_analysis.{section}", exc=exc)

    # ── Step 1: Detect design ──────────────────────────────────────── #
    if method == "auto":
        if id is None:
            treat_vals = set(data[treat].dropna().unique())
            if treat_vals <= {0, 1, True, False}:
                design = "2x2"
                method = "2x2"
            else:
                raise ValueError(
                    f"Cannot auto-detect design. Treatment '{treat}' has "
                    f"values {sorted(treat_vals)}. Provide 'id' for staggered."
                )
        else:
            design = "staggered"
            method = "cs"
        steps.append(f"Design detected: {design}")
    else:
        design = "2x2" if method == "2x2" else "staggered"
        steps.append(f"Design set by user: {design} (method={method})")

    # ── Step 2: Bacon decomposition (staggered only) ───────────────── #
    if run_bacon and method in _DESIGN_BASED_METHODS:
        steps.append(
            "Bacon decomposition skipped: it diagnoses TWFE's "
            "forbidden comparisons under parallel trends, and its "
            "'switch to Callaway-Sant'Anna' advice does not apply to a "
            "design-based estimator."
        )
    elif run_bacon and design == "staggered" and id is not None:
        try:
            bacon_data = data.copy()
            bacon_treat = "__statspai_bacon_treat__"
            while bacon_treat in bacon_data.columns:
                bacon_treat += "_"
            cohort = bacon_data[treat]
            bacon_data[bacon_treat] = (
                cohort.notna()
                & np.isfinite(cohort.astype(float))
                & (cohort.astype(float) > 0)
                & (bacon_data[time].astype(float) >= cohort.astype(float))
            ).astype(int)
            bacon_result = bacon_decomposition(
                bacon_data,
                y=y,
                treat=bacon_treat,
                time=time,
                id=id,
                alpha=alpha,
            )
            forbidden = float(
                bacon_result.get("already_treated_control_weight_share", 0)
            )
            steps.append(
                f"Bacon decomposition: {bacon_result.get('n_comparisons', '?')} "
                f"sub-comparisons, {forbidden:.1%} of the TWFE weight on "
                "already-treated controls"
            )
            if forbidden > 0:
                steps.append(
                    "⚠ TWFE uses already-treated units as controls — report a "
                    "heterogeneity-robust estimator."
                )
            diag["bacon"] = bacon_result
        except Exception as e:
            _degrade("bacon_decomposition", e)
            steps.append(f"Bacon decomposition skipped: {e}")

    # ── Step 3: Main estimation ────────────────────────────────────── #
    if method == "2x2":
        main_result = did_2x2(
            data,
            y=y,
            treat=treat,
            time=time,
            covariates=covariates,
            cluster=cluster,
            robust=robust,
            alpha=alpha,
        )
        method_label = "DID 2×2 (OLS)"
    elif method in ("cs", "callaway_santanna"):
        if id is None:
            from statspai.exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                "'id' is required for Callaway-Sant'Anna.",
                recovery_hint=(
                    "Pass the unit identifier column via id='...', or use "
                    "method='2x2' if you only have two periods."
                ),
                diagnostics={"method": "callaway_santanna", "missing": "id"},
                alternative_functions=["sp.did"],
            )
        main_result = callaway_santanna(
            data,
            y=y,
            g=treat,
            t=time,
            i=id,
            x=covariates,
            estimator=estimator,
            control_group=control_group,
            alpha=alpha,
            clustervars=cluster if cluster and cluster != id else None,
        )
        method_label = f"Callaway-Sant'Anna ({estimator.upper()})"
    elif method in ("sa", "sun_abraham", "sunab"):
        if id is None:
            from statspai.exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                "'id' is required for Sun-Abraham.",
                recovery_hint=(
                    "Pass the unit identifier column via id='...', or use "
                    "method='2x2' if you only have two periods."
                ),
                diagnostics={"method": "sun_abraham", "missing": "id"},
                alternative_functions=["sp.did"],
            )
        main_result = sun_abraham(
            data,
            y=y,
            g=treat,
            t=time,
            i=id,
            covariates=covariates,
            cluster=cluster,
            alpha=alpha,
        )
        method_label = "Sun-Abraham (IW)"
    elif method in ("bjs", "did_imputation", "borusyak_jaravel_spiess"):
        if id is None:
            from statspai.exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                "'id' is required for BJS imputation.",
                recovery_hint=(
                    "Pass the unit identifier column via id='...', or use "
                    "method='2x2' if you only have two periods."
                ),
                diagnostics={"method": "did_imputation", "missing": "id"},
                alternative_functions=["sp.did"],
            )
        bjs_horizon = None
        if run_event_study:
            lo, hi = event_window or (-_default_bjs_leads(data, treat, time), 4)
            bjs_horizon = list(range(int(lo), int(hi) + 1))
        main_result = did_imputation(
            data,
            y=y,
            group=id,
            time=time,
            first_treat=treat,
            controls=covariates,
            horizon=bjs_horizon,
            cluster=cluster,
            alpha=alpha,
        )
        if bjs_horizon is not None and "event_study" in main_result.model_info:
            es_result = main_result
        method_label = "Borusyak-Jaravel-Spiess (Imputation)"
    elif method in _DESIGN_BASED_METHODS:
        if id is None:
            from statspai.exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"'id' is required for {method!r}.",
                recovery_hint="Pass the unit identifier column via id='...'.",
                diagnostics={"method": method, "missing": "id"},
                alternative_functions=["sp.did"],
            )
        from ._staggered_rollout import staggered_cs, staggered_rollout, staggered_sa

        fn = {
            "staggered_rollout": staggered_rollout,
            "staggered_cs": staggered_cs,
            "staggered_sa": staggered_sa,
        }[method]
        main_result = fn(data, y=y, i=id, t=time, g=treat, alpha=alpha, **kwargs)
        method_label = main_result.method
    elif method == "sdid":
        from ..synth.sdid import _sdid_on_cohort_column

        # The treat column holds each unit's first treated period; several
        # adoption periods are estimated cohort by cohort.
        if id is None:
            from statspai.exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                "did_analysis(method='sdid') needs id= (the unit identifier).",
                recovery_hint="Pass id='unit_column'.",
            )
        main_result = _sdid_on_cohort_column(
            data,
            y=y,
            unit=id,
            time=time,
            cohort=treat,
            method="sdid",
            alpha=alpha,
            **kwargs,
        )
        method_label = "Synthetic DID (Arkhangelsky et al.)"
    else:
        raise ValueError(f"Unknown method: '{method}'")

    steps.append(f"Main estimation: {method_label}")
    steps.append(
        f"ATT = {main_result.estimate:.6f} "
        f"(SE = {main_result.se:.6f}, p = {main_result.pvalue:.4f})"
    )

    # ── Step 4: Event study, from the estimator that was reported ───── #
    # The path, the pre-trend test and the sensitivity analysis describe the
    # main estimate only if they come from the same estimator. Releases through
    # 1.44.6 ran a TWFE event study here, whatever the main estimator was.
    cs_methods = ("cs", "callaway_santanna")
    sa_methods = ("sa", "sun_abraham", "sunab")
    if run_event_study and method in _DESIGN_BASED_METHODS:
        steps.append(
            "Event study / pre-trend test skipped: this estimator identifies "
            "off random adoption timing, not parallel trends, so a pre-trend "
            "test neither supports nor threatens it. Use "
            "estimand='eventstudy' for the design-based event study."
        )
    elif run_event_study and method in cs_methods:
        window_kw: Dict[str, Any] = {}
        if event_window is not None:
            window_kw = {"min_e": event_window[0], "max_e": event_window[1]}
        es_result = aggte(main_result, type="dynamic", alpha=alpha, **window_kw)
        diag["event_study_source"] = "Callaway-Sant'Anna, aggte(type='dynamic')"
    elif run_event_study and method in sa_methods:
        es_result = main_result
        diag["event_study_source"] = "Sun-Abraham interaction-weighted path"
    elif run_event_study and es_result is not None:
        diag["event_study_source"] = "BJS imputation (pre-trend leads included)"
    elif run_event_study and method == "sdid":
        steps.append(
            "Event study skipped: synthetic DiD reports one effect per "
            "cohort, not a path of leads and lags."
        )

    if es_result is not None:
        pretrend_p = None
        try:
            pretrend_p = float(pretrends_test(es_result, alpha=alpha)["pvalue"])
        except Exception as e:
            _degrade("pretrends_test", e)
        if pretrend_p is not None:
            steps.append(
                f"Event study ({diag['event_study_source']}): pre-trend test "
                f"p = {pretrend_p:.4f}"
                + (" ✓" if pretrend_p >= 0.05 else " ⚠ VIOLATION")
            )
        else:
            steps.append(
                f"Event study ({diag['event_study_source']}): computed "
                "(no pre-trend p-value)"
            )
        diag["pretrend_pvalue"] = pretrend_p

    # ── Step 5: Honest DID sensitivity ─────────────────────────────── #
    if run_sensitivity and method in _DESIGN_BASED_METHODS:
        steps.append(
            "Honest-DiD sensitivity skipped: it relaxes parallel trends, "
            "which this estimator does not assume."
        )
    elif run_sensitivity and es_result is not None:
        try:
            sens_result = honest_did(es_result, e=0, method="smoothness", alpha=alpha)
            steps.append("Honest DID sensitivity analysis: computed")
        except Exception as e:
            _degrade("honest_did", e)
            steps.append(f"Sensitivity analysis skipped: {e}")

    steps.append(
        "For the graded nine-step protocol (design audit, power of the "
        "pre-test, robustness, reporting statement) see sp.did_workflow."
    )

    return DIDAnalysis(
        design=design,
        method_used=method_label,
        main_result=main_result,
        event_study_result=es_result,
        bacon=bacon_result,
        sensitivity=sens_result,
        diagnostics=diag,
        steps_log=steps,
        degradations=degradations,
    )
