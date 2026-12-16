"""Error -> actionable-fix registry for agent self-repair loops.

Given a Python exception raised from a StatsPAI tool call, ``remediate()``
returns a structured suggestion the agent can use to repair its next
attempt.  The registry covers the most common failure modes seen in
practice:

- Missing columns / typos
- Non-binary treatment / wrong dtype
- Too few observations per cohort
- Identification blockers from ``strict=True`` mode
- Formula-parse errors
- Missing dependencies (sklearn, matplotlib, ...)

Four failure families are recognised *structurally* before the regex
registry runs, because the agent can repair them mechanically:

- ``column_not_found`` — any error whose ``diagnostics`` carry
  ``missing_columns`` + ``available_columns`` (``ColumnNotFound`` and the
  many per-estimator validators that use the same keys); adds
  ``did_you_mean``.
- ``missing_dependency`` — ``ImportError`` / ``ModuleNotFoundError`` /
  ``MissingDependencyError``; adds ``install`` (the ``pip install``
  command, extracted from the message when present) and ``package``.
- ``missing_arguments`` — ``TypeError: f() missing N required ...``; adds
  ``missing_arguments`` and the function's schema ``required`` list.
- ``unknown_argument`` — ``TypeError: ... unexpected keyword argument``;
  adds ``unknown_arguments`` and ``did_you_mean`` against the function's
  parameter names and accepted aliases.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
#
# Each pattern:
#   'match'       : regex matched against str(exception)
#   'exception'   : optional type constraint (class name string)
#   'category'    : short label
#   'diagnosis'   : what went wrong (for the agent to understand)
#   'fix'         : concrete next action (what the agent should try)

REMEDIATIONS: List[Dict[str, Any]] = [
    # --- Column errors ---
    {
        # KeyError itself; any message inside (quoted column name);
        # also catches "not in index" / "column not found" for other types.
        "match": r".*",  # matches when 'exception' filter hits
        "exception": ["KeyError"],
        "category": "missing_column",
        "diagnosis": (
            "A requested column is not in the DataFrame. Most common "
            "cause: typo, or column belongs to a different design."
        ),
        "fix": (
            "Print df.columns and pick the correct name.  If the "
            "estimator needs a cohort column (g=) but you only have "
            "a binary treat, derive it first:\n"
            "  treated = df[df[treat] == 1]; cohort_per_unit = "
            "treated.groupby('id')['time'].min()"
        ),
    },
    {
        # Non-KeyError variants that still indicate missing columns
        "match": r"(column not found|not in index|column.*does not exist)",
        "category": "missing_column",
        "diagnosis": "A requested column is not in the DataFrame.",
        "fix": "Print df.columns and pick the correct name.",
    },
    # --- Treatment variable errors ---
    {
        "match": r"(treatment must be binary|could not convert|invalid " r"treat)",
        "category": "non_binary_treatment",
        "diagnosis": (
            "Treatment column is not binary/integer-coded (0/1).  DID "
            "and most matching estimators require 0/1 coding."
        ),
        "fix": ("Recode: df['treat'] = (df['treat_original'] == 'yes').astype(int)."),
    },
    # --- Identification blockers ---
    {
        "match": r"Identification has .* blocker",
        "exception": ["IdentificationError"],
        "category": "identification_blocker",
        "diagnosis": (
            "strict=True + check_identification found a design blocker "
            "(no overlap / near-separation / no controls / etc.).  "
            "Do NOT retry the same spec; fix the design first."
        ),
        "fix": (
            "Re-run check_identification(strict=False) to see the full "
            "report.  Common fixes: (a) drop bad controls, (b) trim "
            "extreme propensity scores, (c) expand the sample, (d) "
            "pick a different design (e.g. IV instead of observational)."
        ),
    },
    # --- Singular matrix / collinearity ---
    {
        "match": r"(Singular matrix|LinAlgError|not.+invert|perfectly " r"collinear)",
        "category": "collinearity",
        "diagnosis": (
            "Design matrix is rank-deficient — two or more covariates "
            "are linearly dependent, or you're including a variable "
            "that's perfectly predicted by fixed effects."
        ),
        "fix": (
            "Drop one of the collinear variables, or use sp.vif(df) "
            "to identify them.  If you're using FE, make sure no "
            "time-invariant covariate enters alongside entity FE."
        ),
    },
    # --- Weak instrument ---
    {
        "match": r"(weak instrument|first-stage F.*<|first stage is " r"undefined)",
        "category": "weak_instrument",
        "diagnosis": (
            "First-stage F below Staiger-Stock threshold; 2SLS point "
            "estimate unreliable.  Your CI is not a valid 95% "
            "confidence region for the LATE."
        ),
        "fix": (
            "Use sp.liml() instead of ivreg (less bias under weak IVs), "
            "or construct Anderson-Rubin confidence sets with "
            "sp.anderson_rubin_ci(...).  Alternatively, find "
            "a stronger instrument or collect a larger sample."
        ),
    },
    # --- Sample size / cohort size ---
    {
        "match": r"(too few|n_units.*<|small sample|insufficient "
        r"observations|no observations)",
        "category": "sample_size",
        "diagnosis": (
            "Sample / subsample / cohort is too small for the " "requested estimator."
        ),
        "fix": (
            "For DID with thin cohorts, aggregate cohorts (e.g. by year "
            "range) or report the simple ATT only.  For RD near the "
            "cutoff, widen the bandwidth.  For matching, relax the "
            "caliper or use coarsened exact matching."
        ),
    },
    # --- Formula parsing ---
    {
        "match": r"(PatsyError|Error evaluating factor|not in formula|" r"tilde|'~')",
        "category": "formula",
        "diagnosis": "Wilkinson-formula syntax error.",
        "fix": (
            "Ensure the formula has the form 'y ~ x1 + x2'.  For IV: "
            "'y ~ exog_x + (endog_d ~ instrument)'.  For interactions: "
            "'y ~ x1 * x2' (expands to x1 + x2 + x1:x2).  Column names "
            "with dots / spaces need backticks: `y` ~ `x 1`."
        ),
    },
    # --- Missing dependency ---
    {
        "match": r"(No module named|ModuleNotFoundError|ImportError)",
        "exception": ["ImportError", "ModuleNotFoundError"],
        "category": "missing_dependency",
        "diagnosis": (
            "An optional dependency is missing (sklearn / matplotlib "
            "/ torch / pyarrow).  StatsPAI core works without these; "
            "specific estimators or plots may need them."
        ),
        "fix": (
            "Install the extra: e.g. `pip install scikit-learn` for "
            "CBPS/ML-based estimators; `pip install matplotlib` for "
            "plots; `pip install torch` for deep-learning estimators "
            "(dragonnet, deepiv)."
        ),
    },
    # --- Bad kwargs ---
    {
        "match": r"(unexpected keyword argument|got an unexpected " r"keyword)",
        "exception": ["TypeError"],
        "category": "unknown_argument",
        "diagnosis": ("Passed a keyword that the target function doesn't accept."),
        "fix": (
            "Check the function signature: `help(sp.<fn>)` or "
            "`sp.<fn>?` in IPython.  Tool-manifest JSON schemas list "
            "every accepted argument."
        ),
    },
    # --- Data type ---
    {
        "match": r"(cannot convert|could not cast|not a valid type)",
        "category": "data_type",
        "diagnosis": (
            "A column's dtype is not what the estimator expects "
            "(e.g. object/string where numeric is needed)."
        ),
        "fix": (
            "Coerce the column: df[col] = pd.to_numeric(df[col], "
            "errors='coerce').  Drop or impute resulting NaNs before "
            "re-running."
        ),
    },
    # ==================================================================
    # Causal-specific failure modes (P0 expansion, 2026-04-21)
    # ==================================================================
    # --- DID: parallel trends ---
    {
        "match": r"(parallel trend|pre-trend|pretrend).{0,40}(reject|violat|fail)",
        "category": "parallel_trends_fail",
        "diagnosis": (
            "The parallel-trends assumption is in doubt — a pre-trend "
            "joint test rejects.  Two-way fixed-effects ATT estimates "
            "are likely biased."
        ),
        "fix": (
            "Run sp.honest_did(result) / sp.breakdown_m(result) for "
            "Rambachan-Roth (2023) honest CIs.  Or switch to sp.callaway_santanna / "
            "sp.did_imputation which are robust to heterogeneous "
            "effects.  Consider dropping the longest-pre-period cohorts."
        ),
    },
    # --- DID: negative weights under TWFE ---
    {
        "match": r"(negative weight|forbidden comparison|bacon.*decomp)",
        "category": "negative_weights_twfe",
        "diagnosis": (
            "Two-way FE gives negative weights to some 2x2 comparisons "
            "(Goodman-Bacon / de Chaisemartin).  Under heterogeneous "
            "effects the aggregate ATT estimate can flip sign."
        ),
        "fix": (
            "Switch to sp.callaway_santanna (group-time ATT) or "
            "sp.did_multiplegt (de Chaisemartin).  Run sp.bacon_decomposition "
            "to quantify how bad the weighting is."
        ),
    },
    # --- RD: McCrary / manipulation ---
    {
        "match": (
            r"(mccrary|manipulation|density discontinuity).{0,40}(reject|significant|"
            r"detect)"
        ),
        "category": "mccrary_reject",
        "diagnosis": (
            "Running-variable density has a discontinuity at the "
            "cutoff (McCrary test rejects).  Sorting/manipulation "
            "undermines the continuity assumption — estimates may be "
            "confounded with selection."
        ),
        "fix": (
            "Try sp.rdrobust(..., donut=h) to exclude units just around the "
            "cutoff, "
            "or sp.bounds for partial identification.  Investigate the "
            "mechanism — administrative rounding often causes benign "
            "discontinuities."
        ),
    },
    # --- DML: orthogonality / score mean ≠ 0 ---
    {
        "match": (
            r"(orthogonal.{0,20}(fail|violat)|score mean.{0,10}\u2260|"
            r"score mean.{0,10}!=|dml.*bias)"
        ),
        "category": "dml_ortho_fail",
        "diagnosis": (
            "Double-ML nuisance estimates did not yield a zero-mean "
            "orthogonal score — the debiasing step is compromised."
        ),
        "fix": (
            "Increase cross-fitting folds (n_folds=10+), use richer "
            "nuisance learners (GradientBoosting / XGBoost), and check "
            "propensity-score overlap.  For small n consider sp.tmle."
        ),
    },
    # --- Bayesian convergence ---
    {
        "match": r"(rhat.{0,6}>|max.?rhat|ess.{0,8}<|divergen|target_accept)",
        "category": "bayes_convergence",
        "diagnosis": (
            "MCMC convergence diagnostics failed: rhat > 1.01, low ESS, "
            "or post-warmup divergences.  Posterior summaries are "
            "unreliable."
        ),
        "fix": (
            "Raise tune and draws (tune=4000, draws=4000).  Increase "
            "target_accept to 0.95+.  For funnel geometries use non-"
            "centered parametrisation.  Check priors for improper "
            "support."
        ),
    },
    # --- Matching / IPW: overlap violation ---
    {
        "match": (
            r"(overlap.{0,40}(violat|fail|thin|poor)|common support|"
            r"extreme propensity)"
        ),
        "category": "overlap_violation",
        "diagnosis": (
            "Propensity-score overlap is thin — treated and control "
            "populations don't cover the same covariate region.  ATT / "
            "ATE on the full sample isn't point-identified."
        ),
        "fix": (
            "Apply Crump (2009) trimming via sp.trimming, or narrow "
            "the estimand to ATT on the overlap region.  Consider "
            "sp.ebalance (entropy balancing) or sp.sbw (stable-balancing "
            "weights) which side-step the propensity-score step."
        ),
    },
    # --- SBW infeasibility ---
    {
        "match": r"(sbw.*infeasib|balance constraint.*tight|sbw.*fail)",
        "category": "sbw_infeasible",
        "diagnosis": (
            "Stable-balancing-weights optimisation is infeasible — "
            "covariate balance tolerance cannot be met given the "
            "sample."
        ),
        "fix": (
            "Relax the balance tolerance (moments=1 only, or loosen "
            "SMD target to 0.10).  Drop units with extreme propensity "
            "scores first.  Alternatively use sp.ebalance which is "
            "always feasible."
        ),
    },
    # --- Matching: post-match imbalance ---
    {
        "match": r"(smd.{0,6}>|covariates unbalanc|imbalance.{0,20}match)",
        "category": "matching_unbalanced",
        "diagnosis": (
            "Matching left covariates unbalanced (max SMD > 0.10) — "
            "propensity-score model may be mis-specified."
        ),
        "fix": (
            "Tighten the caliper, add interactions / higher-order terms "
            "to the PS model, or switch to sp.match(..., method='cem') "
            "(coarsened exact matching) or sp.ebalance (entropy balancing)."
        ),
    },
    # --- Synthetic control: poor pre-fit ---
    {
        "match": (
            r"(pre.?treatment rmse.{0,20}(large|high)|synth.{0,20}no.?fit|"
            r"pre.fit poor)"
        ),
        "category": "synth_no_pretrend_fit",
        "diagnosis": (
            "Pre-treatment RMSE is large relative to outcome scale — "
            "donor pool does not fit the treated unit well.  ATT "
            "estimates are noisy and placebo inference is weak."
        ),
        "fix": (
            "Expand the donor pool, add more pre-treatment predictors, "
            "or switch to sp.sdid (synthetic DiD) or sp.gsynth "
            "(generalized synthetic control), which share information "
            "across treated units."
        ),
    },
    # --- Over-identification test reject (Hansen J) ---
    {
        "match": r"(hansen.?j.{0,20}reject|over.?id.{0,15}reject|sargan.{0,15}reject)",
        "category": "iv_exclusion_fail",
        "diagnosis": (
            "The over-identification test rejects — at least one "
            "instrument fails the exclusion restriction.  2SLS point "
            "estimate is biased even with strong first stage."
        ),
        "fix": (
            "Drop the weakest-theoretical instrument and re-estimate.  "
            "Or accept point-identification loss and use sp.bounds for "
            "partial identification.  For heterogeneous effects, "
            "sp.liml has smaller bias than 2SLS."
        ),
    },
    # --- Hausman test reject (FE vs RE) ---
    {
        "match": r"hausman.{0,15}reject",
        "category": "hausman_reject",
        "diagnosis": (
            "Hausman test rejects random effects in favour of fixed "
            "effects.  RE estimates are inconsistent for this panel."
        ),
        "fix": (
            "Use fixed-effects estimation: sp.feols('y ~ x | id + time', data=df) "
            "or sp.panel(method='within').  If FE is infeasible "
            "(time-invariant treatment), consider Mundlak's device."
        ),
    },
    # --- Placebo test fails ---
    {
        "match": r"(placebo.{0,20}(significant|reject)|anticipation.{0,20}detect)",
        "category": "placebo_fail",
        "diagnosis": (
            "A placebo test (pre-treatment 'effect') is significant — "
            "suggests anticipation, mis-timed treatment, or bad "
            "controls."
        ),
        "fix": (
            "Inspect event-study pre-period coefficients.  Consider "
            "sp.did_imputation (Borusyak-Jaravel-Spiess) which "
            "explicitly models anticipation, or exclude "
            "anticipating cohorts."
        ),
    },
    # --- Conformal / coverage failure ---
    {
        "match": r"(conformal.{0,20}(coverage|fail)|empirical coverage.{0,15}<)",
        "category": "ci_coverage_fail",
        "diagnosis": (
            "Conformal prediction intervals under-cover the nominal "
            "1-alpha level on validation data."
        ),
        "fix": (
            "Increase the calibration-set share, use "
            "sp.conformal_regression(..., method='jackknife+') "
            "(Barber et al. 2021) instead of split-conformal, or "
            "switch to a more flexible nuisance learner."
        ),
    },
    # --- Sample / cohort too thin (expanded) ---
    {
        "match": (
            r"(thin cohort|single treated|only one treatment|"
            r"cohort size.{0,10}[=<]\s*1)"
        ),
        "category": "small_cohort",
        "diagnosis": (
            "One or more cohorts has too few units to estimate "
            "group-time ATTs reliably.  Most staggered DID estimators "
            "need ≥ 10 treated units per cohort."
        ),
        "fix": (
            "Aggregate cohorts by treatment year range (e.g. 2010-2012 "
            "→ one cohort).  Or report only the simple pooled ATT with "
            "sp.did(method='2x2')."
        ),
    },
    # --- Design unknown ---
    {
        "match": (
            r"(design.{0,20}(not inferr|unknown|ambiguous)|"
            r"could not.{0,10}identif.{0,10}design)"
        ),
        "category": "identification_unknown",
        "diagnosis": (
            "sp.recommend / sp.causal could not unambiguously infer "
            "the research design from the provided columns."
        ),
        "fix": (
            "Call sp.check_identification(design='...') explicitly — "
            "one of 'did', 'rd', 'iv', 'observational', 'panel', 'rct'. "
            "Or call sp.recommend(design='...') to constrain the search."
        ),
    },
    # ==================================================================
    # StatsPAIError taxonomy bridge — explicit exception classes raised
    # by estimators already carry recovery_hint; this section makes sure
    # agents see them even if they match via regex first.
    # ==================================================================
    {
        "match": r".*",
        "exception": ["IdentificationFailure"],
        "category": "identification_failure",
        "diagnosis": (
            "The estimand is not identified under the chosen design — "
            "no re-tuning within this method will fix it."
        ),
        "fix": (
            "Inspect the exception's recovery_hint and "
            "alternative_functions.  Typically: change design (IV over "
            "observational), add structure (DAG / bounds), or narrow "
            "the estimand (ATT over ATE on overlap)."
        ),
    },
    {
        "match": r".*",
        "exception": ["AssumptionViolation"],
        "category": "assumption_violation",
        "diagnosis": (
            "A statistical / identifying assumption is violated by "
            "the data (parallel trends, exclusion, overlap, SUTVA, …)."
        ),
        "fix": (
            "Read err.recovery_hint for the exact violated assumption "
            "and try err.alternative_functions[0].  Common switches: "
            "sp.callaway_santanna (parallel trends), sp.liml / "
            "sp.anderson_rubin_ci (weak/exogenous IV), sp.ebalance "
            "(overlap)."
        ),
    },
    {
        "match": r".*",
        "exception": ["ConvergenceFailure"],
        "category": "convergence_failure",
        "diagnosis": (
            "An iterative algorithm (optimizer / EM / MCMC / cross-fit) "
            "did not reach tolerance."
        ),
        "fix": (
            "Inspect err.diagnostics for the failing metric.  Typical "
            "fixes: raise max_iter, loosen tol, reparameterise, or "
            "switch solver (L-BFGS-B ↔ trust-constr; NUTS ↔ ADVI)."
        ),
    },
    {
        "match": r".*",
        "exception": ["NumericalInstability"],
        "category": "numerical_instability",
        "diagnosis": (
            "Computation hit a numerical corner case — singular design "
            "matrix, near-zero weights, NaN in variance."
        ),
        "fix": (
            "Run sp.vif / sp.estat to find collinearity.  Drop near-"
            "zero-variance covariates.  If weights explode, apply "
            "trimming via sp.trimming."
        ),
    },
    {
        "match": r".*",
        "exception": ["MethodIncompatibility"],
        "category": "method_incompatibility",
        "diagnosis": (
            "The method is incompatible with the data shape / options "
            "you passed (e.g. HAC without time index)."
        ),
        "fix": (
            "Read err.recovery_hint for the offending option; common "
            "fixes are setting the correct fe= / time= argument, or "
            "switching method (panel → cross-section with sp.regress)."
        ),
    },
    {
        "match": r".*",
        "exception": ["DataInsufficient"],
        "category": "data_insufficient",
        "diagnosis": (
            "Sample / cohorts / clusters are too small for the "
            "requested estimator (check err.diagnostics)."
        ),
        "fix": (
            "Aggregate cohorts / use simpler estimator / collect more "
            "data.  For inference, sp.wild_cluster_bootstrap or sp.cr2_se "
            "handle "
            "few-cluster scenarios better than sandwich."
        ),
    },
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _is_plain_json(v: Any, depth: int = 0) -> bool:
    """Scalars, or small lists / dicts of scalars (e.g. ``did_you_mean``)."""
    if isinstance(v, (int, float, str, bool)) or v is None:
        return True
    if depth >= 2:
        return False
    if isinstance(v, (list, tuple)):
        return all(_is_plain_json(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return all(
            isinstance(k, str) and _is_plain_json(x, depth + 1) for k, x in v.items()
        )
    return False


def _enrich_with_statspai_error(
    result: Dict[str, Any], error: BaseException
) -> Dict[str, Any]:
    """If ``error`` is a :class:`StatsPAIError`, fold its ``recovery_hint``,
    ``diagnostics`` and ``alternative_functions`` into the remediation
    payload.  Hand-written hints on the exception win over registry
    boilerplate because they know the specific failing metric.
    """
    try:
        from ..exceptions import StatsPAIError
    except Exception:
        return result
    if not isinstance(error, StatsPAIError):
        return result

    hint = getattr(error, "recovery_hint", "") or ""
    diag = getattr(error, "diagnostics", {}) or {}
    alts = getattr(error, "alternative_functions", []) or []

    if hint:
        # The exception's own hint is the fix. The category-level text the
        # registry matched ("Read err.recovery_hint ...", "For DID with thin
        # cohorts ...") is kept under its own key: appended to ``fix`` it
        # followed a specific instruction with advice for another design.
        generic = result.get("fix")
        result["fix"] = hint
        if generic and generic != hint:
            result["category_fix"] = generic
    if diag:
        result["diagnostics"] = {
            str(k): v for k, v in diag.items() if _is_plain_json(v)
        }
    if alts:
        result["alternative_functions"] = [str(a) for a in alts]
    return result


_QUOTED = re.compile(r"'([^']+)'")
_FN_PREFIX = re.compile(r"^\s*([A-Za-z_][\w.]*)\(\)")
_PIP_CMD = re.compile(r"pip install\s+(\"[^\"]+\"|'[^']+'|[^\s`'\"]+)")


def _candidate_function_names(
    err_msg: str, context: Optional[Dict[str, Any]]
) -> List[str]:
    """Names to look up in the registry, most specific first.

    The ``f()`` prefix of a Python ``TypeError`` names the function that
    actually rejected the call, so it outranks the dispatching tool name.
    """
    names: List[str] = []
    m = _FN_PREFIX.match(err_msg)
    if m:
        names.append(m.group(1).split(".")[-1])
    if context:
        for key in ("function", "tool"):
            val = context.get(key)
            if isinstance(val, str) and val:
                names.append(val)
    return list(dict.fromkeys(names))


def _function_signature_info(
    names: List[str],
) -> Tuple[Optional[str], List[str], List[str], Dict[str, str]]:
    """``(name, params, required, aliases)`` from the registry schema.

    Only a registry miss (``KeyError``) is treated as "no information";
    anything else propagates, so a broken registry fails loudly.
    """
    import statspai as sp

    for name in names:
        try:
            schema = sp.function_schema(name)
        except KeyError:
            continue
        params_block = schema.get("parameters", {}) or {}
        params = list((params_block.get("properties") or {}).keys())
        required = list(params_block.get("required") or [])
        fn = getattr(sp, name, None)
        aliases = dict(getattr(fn, "__statspai_aliases__", {}) or {})
        return name, params, required, aliases
    return None, [], [], {}


def _structured_remediation(
    error: BaseException, err_msg: str, context: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Mechanically repairable failures, recognised before the regex table."""
    diag = getattr(error, "diagnostics", None)
    if (
        isinstance(diag, dict)
        and "missing_columns" in diag
        and "available_columns" in diag
    ):
        from ..exceptions import suggest_columns

        missing = diag["missing_columns"]
        pairs = (
            [(str(k), v) for k, v in missing.items()]
            if isinstance(missing, dict)
            else [(str(c), c) for c in (missing or [])]
        )
        dym = diag.get("did_you_mean")
        if not isinstance(dym, dict):
            sug = suggest_columns([c for _, c in pairs], diag["available_columns"])
            dym = {label: sug[str(col)] for label, col in pairs if sug.get(str(col))}
        fix_bits = [
            (
                f"{label}={col!r} -> {dym[label]!r}"
                if label in dym
                else f"{col!r}: no close match"
            )
            for label, col in pairs
        ]
        return {
            "category": "column_not_found",
            "diagnosis": "A column named in the call is not in the DataFrame.",
            "fix": (
                "Rename the argument(s): " + "; ".join(fix_bits) + "."
                if dym
                else "Print df.columns and pick the correct name."
            ),
            "did_you_mean": dict(dym),
        }

    if isinstance(error, ImportError):
        install = None
        package = None
        if isinstance(diag, dict):
            install = diag.get("install")
            package = diag.get("package")
        if not install:
            m = _PIP_CMD.search(err_msg)
            if m:
                install = "pip install " + m.group(1).rstrip(".,;:)")
        if not package:
            package = getattr(error, "name", None)
            if not package:
                m = re.search(r"No module named '([^']+)'", err_msg)
                package = m.group(1) if m else None
            if package:
                package = str(package).split(".")[0]
        if not install and package:
            install = f"pip install {package}"
        out: Dict[str, Any] = {
            "category": "missing_dependency",
            "diagnosis": (
                "An optional dependency is not installed.  StatsPAI core "
                "works without it; this function needs it."
            ),
            "fix": (
                f"Run: {install}"
                if install
                else "Install the missing package named in the message."
            ),
        }
        if install:
            out["install"] = install
        if package:
            out["package"] = package
        return out

    if isinstance(error, TypeError):
        missing_m = re.search(
            r"missing (?:\d+ |a )?required (?:positional |keyword-only )?"
            r"arguments?:?(.*)",
            err_msg,
        )
        if missing_m:
            missing = _QUOTED.findall(missing_m.group(1))
            name, _params, required, _aliases = _function_signature_info(
                _candidate_function_names(err_msg, context)
            )
            out = {
                "category": "missing_arguments",
                "diagnosis": "Required argument(s) were not supplied.",
                "fix": (
                    "Pass "
                    + ", ".join(f"{m}=..." for m in missing)
                    + (f" to sp.{name}" if name else "")
                    + "."
                    if missing
                    else "Supply every required argument."
                ),
                "missing_arguments": missing,
            }
            if name:
                out["function"] = name
                out["required"] = required
            return out
        unexp_m = re.search(r"unexpected keyword argument(?:\(s\))?:?\s*(.*)", err_msg)
        if unexp_m:
            tail = unexp_m.group(1)
            unknown = []
            for part in tail.split(";"):
                q = _QUOTED.search(part)
                if q:
                    unknown.append(q.group(1))
            name, params, _required, aliases = _function_signature_info(
                _candidate_function_names(err_msg, context)
            )
            import difflib

            vocab = list(dict.fromkeys(list(params) + list(aliases)))
            arg_dym: Dict[str, str] = {}
            for u in unknown:
                close = difflib.get_close_matches(u, vocab, n=1, cutoff=0.6)
                if close:
                    arg_dym[u] = close[0]
            out = {
                "category": "unknown_argument",
                "diagnosis": "Passed a keyword the target function does not accept.",
                "fix": (
                    "Rename: "
                    + "; ".join(f"{k}= -> {v}=" for k, v in arg_dym.items())
                    + "."
                    if arg_dym
                    else (
                        f"Check the accepted parameters: sp.function_schema({name!r})."
                        if name
                        else "Check the function signature (sp.function_schema(name))."
                    )
                ),
                "unknown_arguments": unknown,
                "did_you_mean": arg_dym,
            }
            if name:
                out["function"] = name
                out["accepted_parameters"] = params
                if aliases:
                    out["aliases"] = aliases
            return out
    return None


#: The four ways an MCP call names its dataset (server-handled arguments).
MCP_DATA_SOURCES = ("data_id", "data_path", "data_records", "data_csv")

MCP_DATA_HINT = (
    "Pass the dataset with one of data_id (a handle from load_data), "
    "data_path (a file on the server), data_records (inline row objects) "
    "or data_csv (inline CSV text)."
)

#: Python-API phrasings and their MCP equivalents.
_MCP_REWRITES: Tuple[Tuple[str, str], ...] = (
    (r"sp\.function_schema\((['\"]?)([\w.]+)\1\)", r"describe_function(name='\2')"),
    (r"sp\.function_schema\(name\)", "describe_function(name=...)"),
    (r"sp\.agent\.tool_manifest\(\)", "tools/list"),
    (
        r"`help\(sp\.<fn>\)` or\s+`sp\.<fn>\?` in IPython\.\s+Tool-manifest JSON "
        r"schemas list\s+every accepted argument\.",
        "describe_function(name=<tool>) lists every accepted argument.",
    ),
    (r"the target function's help string", "describe_function(name=<tool>)"),
)


def mcp_remediation(remediation: Dict[str, Any], *, tool: str = "") -> Dict[str, Any]:
    """Rephrase a :func:`remediate` payload for an MCP client.

    :func:`remediate` speaks to a Python caller ("Pass data=... to
    sp.regress", "sp.agent.tool_manifest()"). Over MCP the dataset is a
    server argument (``data_id`` / ``data_path`` / ``data_records`` /
    ``data_csv``), the schema is in ``tools/list`` and a function's
    parameters come from ``describe_function``. The original sentence is
    kept under ``python_fix``; ``fix`` is replaced.
    """
    if not isinstance(remediation, dict):
        return remediation
    out = dict(remediation)
    fix = out.get("fix")
    if not isinstance(fix, str):
        return out
    name = out.get("function") or tool or "<tool>"
    new_fix = fix
    category = out.get("category")
    if category == "missing_arguments":
        missing = [str(m) for m in out.get("missing_arguments") or []]
        parts = []
        if "data" in missing:
            parts.append(MCP_DATA_HINT)
            out["data_sources"] = list(MCP_DATA_SOURCES)
        rest = [m for m in missing if m != "data"]
        if rest:
            parts.append(
                "Add "
                + ", ".join(f"`{m}`" for m in rest)
                + f" to the {name} arguments."
            )
        if parts:
            new_fix = " ".join(parts)
    elif category == "unknown_argument":
        dym = out.get("did_you_mean") or {}
        if isinstance(dym, dict) and dym:
            new_fix = (
                "Rename in the tool arguments: "
                + "; ".join(f"{k} -> {v}" for k, v in dym.items())
                + "."
            )
        else:
            new_fix = f"describe_function(name={name!r}) lists the accepted parameters."
    for pattern, repl in _MCP_REWRITES:
        new_fix = re.sub(pattern, repl.replace("<tool>", repr(str(name))), new_fix)
    if new_fix != fix:
        out["python_fix"] = fix
        out["fix"] = new_fix
    if re.search(r"\bsp\.[A-Za-z_]\w*", new_fix):
        out["mcp_note"] = (
            "sp.<name> refers to a StatsPAI function: call it as the tool "
            "<name>, or through call_function(function='<name>')."
        )
    return out


def remediate(
    error: BaseException, context: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Return a structured remediation suggestion for an exception.

    Parameters
    ----------
    error : BaseException
        The exception raised from a failed tool call.
    context : dict, optional
        Extra info to include in the response (e.g. which tool failed,
        what arguments were passed).  Forwarded verbatim.

    Returns
    -------
    dict with keys:
        'category'             : short label
        'diagnosis'            : human-readable explanation
        'fix'                  : concrete next action
        'matched'              : True if a registry entry matched
        'exception_type'       : class name of the raised error
        'exception_message'    : str(error) (truncated on the agent side)
        'recovery_hint'        : (StatsPAIError only) hint from the raiser
        'diagnostics'          : (StatsPAIError only) scalar-key map
        'alternative_functions': (StatsPAIError only) ranked sp.* names
    """
    err_type = type(error).__name__
    err_msg = str(error)
    # Match exception class AND all of its base classes so registry
    # entries keyed on 'AssumptionViolation' also fire for
    # 'IdentificationFailure' etc.
    err_mro = [c.__name__ for c in type(error).__mro__]

    special = _structured_remediation(error, err_msg, context)
    if special is not None:
        result = {
            **special,
            "matched": True,
            "exception_type": err_type,
            "exception_message": err_msg,
        }
        if context:
            result["context"] = context
        return _enrich_with_statspai_error(result, error)

    for entry in REMEDIATIONS:
        exc_filter = entry.get("exception")
        if exc_filter:
            if not any(t in exc_filter for t in err_mro):
                continue
        pat = entry["match"]
        if re.search(pat, err_msg, flags=re.IGNORECASE):
            result = {
                "category": entry["category"],
                "diagnosis": entry["diagnosis"],
                "fix": entry["fix"],
                "matched": True,
                "exception_type": err_type,
                "exception_message": err_msg,
            }
            if context:
                result["context"] = context
            return _enrich_with_statspai_error(result, error)

    # Generic fallback
    result = {
        "category": "unknown",
        "diagnosis": (
            f"{err_type} raised; no registry match.  "
            f"This is likely a novel error pattern."
        ),
        "fix": (
            f"Read the full message: {err_msg[:300]}... "
            f"Check the tool's input_schema in sp.agent.tool_manifest() "
            f"and the target function's help string."
        ),
        "matched": False,
        "exception_type": err_type,
        "exception_message": err_msg,
        **({"context": context} if context else {}),
    }
    return _enrich_with_statspai_error(result, error)
