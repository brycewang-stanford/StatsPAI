"""Canonical public-API parameter vocabulary — the StatsPAI house style.

This module is the single source of truth for how inference / data / design
keyword arguments should be *spelled* across the public API.  Two consumers
read it:

* ``scripts/signature_house_style.py`` — the CI lint that flags public
  functions whose parameters use a non-canonical spelling of a known theme.
* ``statspai._aliases.accepts_aliases`` (grammar-convergence step) — the
  decorator that lets estimators accept legacy spellings while the canonical
  one becomes the documented default.

Design notes
------------
* The vocabulary is **additive and reversible** (CLAUDE.md §3 + the JSS-review
  constraint): naming a spelling "legacy" here does *not* change any runtime
  behaviour on its own.  Convergence happens later, opt-in, via the alias
  decorator — with deprecation warnings held off during JSS review.
* ``FALSE_FRIENDS`` is the critical noise-suppression layer.  Several params
  *look* like an inference/weight keyword but mean something orthogonal:

  - ``w`` / ``W`` — spatial weight matrix in spatial econometrics, and the
    EconML-mirrored treatment symbol in the CATE family.
  - ``cov_type`` — the random-effects covariance *structure* in mixed models
    (``'unstructured'`` / ``'independent'``), **not** an SE type.
  - ``group`` — a comparison/cohort group in decompositions and DiD, **not**
    a clustering variable.  (Hence ``group`` is deliberately *not* a cluster
    alias below.)
  - ``Y`` / ``T`` — EconML-mirrored outcome/treatment in ``causal_forest`` &
    friends, kept verbatim so EconML users migrate without relearning.

  Anything listed here is reported separately as "acknowledged" and never
  counted as a violation, or the lint becomes noise and gets ignored.

The canonical choices below were ratified by the maintainer (2026-06-30):
SE keyword ``vce=`` (Stata muscle memory), outcome ``y``, treatment ``treat``.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

#: SE / variance keyword.  Stata's ``vce()`` is the universality benchmark the
#: reviewer invoked, and it matches the muscle memory of migrating Stata users.
CANONICAL_SE = "vce"

#: Outcome variable.  ``y`` dominates the existing surface (313 uses) and is
#: the terse terminal-friendly default.
CANONICAL_OUTCOME = "y"

#: Treatment variable.  ``treat`` dominates (98 uses) over ``treatment`` (61).
CANONICAL_TREATMENT = "treat"

#: Panel identifier.  ``id`` (sp.did, sp.causal, Stata's ``xtset id``),
#: ratified 2026-09-15 over ``unit`` (more uses, but mostly the synth family).
CANONICAL_UNIT = "id"

#: Adjustment covariates, ratified 2026-09-15 (160 uses vs 26 ``controls``).
CANONICAL_COVARIATES = "covariates"


#: theme -> (canonical spelling, legacy spellings to converge toward it).
#:
#: Only *high-confidence* synonyms live here.  Ambiguous symbols (``group``,
#: ``w``/``W``, ``cov_type``) are intentionally absent — they are handled by
#: ``FALSE_FRIENDS`` so the lint never penalises a semantically-distinct param.
THEMES: Dict[str, Dict[str, object]] = {
    "se": {
        "canonical": CANONICAL_SE,
        "aliases": (
            "robust",
            "vcov",
            "se_type",
            "vcov_type",
            "variance_type",
            "cov_type",  # exempted on mixed-model family via FALSE_FRIENDS
        ),
        "note": (
            "Standard-error / variance type.  `vcov` is the pyfixest/R-fixest "
            "spelling and stays a permanently-accepted alias on the fixest "
            "family; `robust` is additionally type-overloaded (see "
            "ROBUST_BOOL_HINTS); `cov_type` is a false friend on mixed models "
            "(random-effects covariance structure) and is exempted there."
        ),
    },
    "cluster": {
        "canonical": "cluster",
        "aliases": ("cluster_var", "clustervar", "cluster_col"),
        "note": (
            "Clustering variable.  `clusters` (plural) is reserved for the "
            "multiway helpers that take a *list* of cluster keys, so it is not "
            "treated as a violation."
        ),
    },
    "weights": {
        "canonical": "weights",
        "aliases": ("weight", "sample_weight", "obs_weights"),
        "note": (
            "Observation weights.  `w`/`W` are NOT weights here (spatial weight "
            "matrix / EconML treatment) — see FALSE_FRIENDS."
        ),
    },
    "data": {
        "canonical": "data",
        "aliases": ("df", "frame", "dataset"),
        "note": "Input dataframe.  `data` is already near-universal (486 uses).",
    },
    "outcome": {
        "canonical": CANONICAL_OUTCOME,
        "aliases": ("outcome", "depvar", "dependent", "yname", "y_col", "Y"),
        "note": (
            "Outcome / dependent variable.  EconML-mirrored `Y` is exempt on "
            "the CATE / forest family (FALSE_FRIENDS)."
        ),
    },
    "treatment": {
        "canonical": CANONICAL_TREATMENT,
        "aliases": ("treatment", "treatvar", "treat_var", "d_var", "T", "W"),
        "note": (
            "Treatment variable.  EconML-mirrored `T` / `W` is exempt on the "
            "CATE / forest family, and `w`/`W` is exempt on spatial models "
            "(spatial weight matrix) — both via FALSE_FRIENDS."
        ),
    },
    # Ratified by the maintainer 2026-09-15 (grammar-convergence step P1).
    "unit": {
        "canonical": CANONICAL_UNIT,
        "aliases": ("unit", "i", "idname", "panel_id", "ivar", "entity"),
        "note": (
            "Panel / cluster-of-observations identifier.  `group` is NOT an "
            "alias: it means a comparison or cohort group in decompositions "
            "and several DiD estimators (see FALSE_FRIENDS)."
        ),
    },
    "time": {
        "canonical": "time",
        "aliases": ("t", "tname", "period", "time_col"),
        "note": "Time / period identifier of a panel.",
    },
    # Ratified 2026-10-17 (week roadmap P1): ``seed`` has 218 uses against
    # 93 ``random_state``; every random_state-only entry point now also
    # accepts ``seed=`` through ``@accepts_aliases``.
    "seed": {
        "canonical": "seed",
        "aliases": ("random_state", "random_seed", "rng_seed", "boot_seed"),
        "note": (
            "Random-number seed.  ``random_state`` stays the signature name "
            "where it mirrors scikit-learn / EconML and is forwarded there. "
            "``boot_seed`` (the BJS / Gardner cluster bootstrap) added "
            "2026-10-21."
        ),
    },
    # Added 2026-10-21 (DiD replication report, item 6). Counts on the
    # public surface that day: ``first_treat`` 15 signatures, ``cohort`` 13,
    # ``g`` 11 (plus ``bma``'s unrelated Zellner g). ``cohort`` is chosen
    # over the slightly more common ``first_treat`` for the same reason
    # ``id`` was chosen over ``unit``: it names the concept, not one coding
    # of it (``first_treat`` reads as a period, while the column may hold
    # dates, Periods or 0/NaN for never treated). It is also fixest
    # ``sunab(cohort, period)``'s word. Every legacy site accepts
    # ``cohort=`` through ``@accepts_aliases``; nothing was renamed.
    "cohort": {
        "canonical": "cohort",
        "aliases": ("first_treat", "g", "gname"),
        "note": (
            "Cohort column of a staggered design: the first treated period "
            "of each unit, 0 / NaN / inf for never treated.  Not the unit id "
            "and not the treatment dummy."
        ),
    },
    "covariates": {
        "canonical": CANONICAL_COVARIATES,
        "aliases": ("controls", "covs", "X", "xvars", "covars"),
        "note": (
            "Adjustment covariates.  Bare `x` is not listed: in the RD family "
            "it is the running variable (rdrobust's own name) and in the "
            "limited-dependent-variable family it is the regressor list."
        ),
    },
}


#: param spelling -> function names (or ``module:`` prefixes) where that
#: spelling is semantically unrelated to any theme and must NOT be flagged.
#: A ``module:`` entry matches when the resolved function's ``__module__``
#: contains that substring (e.g. ``"spatial"`` matches ``statspai.spatial.*``).
FALSE_FRIENDS: Dict[str, Tuple[str, ...]] = {
    # marginaleffects' vcov=False: a switch that drops the standard errors,
    # not a variance type (the variance is the fit's own).
    "vcov": (
        "predictions",
        "avg_predictions",
        "comparisons",
        "avg_comparisons",
        "slopes",
        "avg_slopes",
        "margins",
        "margins_at",
    ),
    # Spatial weight matrix W / w — orthogonal to observation weights.
    "w": ("module:spatial", "moran", "geary", "getis_ord_g", "lisa"),
    "W": (
        "module:spatial",
        # EconML-mirrored treatment symbol on the CATE / forest family.
        "module:metalearners",
        "module:neural_causal",
        "module:forest",
        # W is a *matrix*, not a treatment, in these contexts:
        "module:gmm",  # GMM weighting matrix
        "module:dag",  # do-calculus graph node set
        "module:interference",  # network adjacency matrix
        "rd_flex",  # RD flexible-adjustment covariate vector W
        "causal_forest",
        "average_treatment_effect",
        "cate_eval",
        "rate",
        "policy_tree",
    ),
    # Design-based variance *estimator*, not an SE type in the vce= sense.
    # In the Roth-Sant'Anna staggered-rollout family the choice is between
    # the conservative Neyman bound and the randomisation-adjusted variance
    # that subtracts the part the random adoption timing identifies. Neither
    # is a robust/cluster option, so spelling it vce= would invite users to
    # pass vce="cluster" and get a TypeError for a keyword that looks like
    # every other estimator's.
    # A test option, not an SE type: Stata `xtunitroot hadri, robust` makes the
    # Hadri LM statistic robust to cross-unit heteroskedasticity. Spelling it
    # vce= would promise vce="cluster" on a unit-root test.
    # Also not an SE type: the robustness iterations of the STL loess, which
    # down-weight outliers in the decomposition.
    "robust": ("panel_unitroot", "stl"),
    # Display options of the table builders: where the standard error goes
    # ("parentheses", "brackets") and which statistic sits under the
    # coefficient ("se", "t", "p", "ci"), not which variance is computed.
    "se_type": (
        "staggered_rollout",
        "staggered_cs",
        "staggered_sa",
        "modelsummary",
        "regtable",
    ),
    # Length unit of a distance ("km", "mi"), not a panel identifier.
    "unit": ("distance_to_feature", "line_length_in_polygon"),
    # esttab's switch for printing t statistics instead of standard errors.
    "t": ("esttab",),
    # The two nodes of a dyad, not a panel unit.
    "i": ("dyadic_regression",),
    # Zellner's g-prior in Bayesian model averaging, not a cohort column.
    # did_balance's ``g`` is a cohort column, but its ``cohort=`` already
    # selects one cohort *value*, so ``cohort`` cannot be an alias there.
    "g": ("bma", "did_balance"),
    "cohort": ("did_balance",),
    # The length of the seasonal cycle (4 quarterly, 12 monthly), not the
    # column that identifies time in a panel. `time=` here would read as a
    # column name; R's forecast/fable and statsforecast call it the period
    # (or season length).
    "period": (
        "ets",
        "simple_forecast",
        "forecast_accuracy",
        "tscv",
        "stl",
        "classical_decompose",
        "ljungbox",
        "nsdiffs",
        "boxcox_lambda",
        "fourier_terms",
        "arima",
        "ts_features",
        "bootstrap_series",
        "bagged_forecast",
        "seasonal_dummies",
        "tssmooth",
        "hegy_test",
        # One of the three axes of an age-period-cohort model (the column
        # of calendar periods next to age= and cohort=), as in R-INLA and
        # the APC literature; time= would hide which axis it is.
        "bayes_apc",
    ),
    # Degrees of freedom of the reference distribution (marginaleffects'
    # `df=`), not a data frame.
    "df": (
        "predictions",
        "avg_predictions",
        "comparisons",
        "avg_comparisons",
        "slopes",
        "avg_slopes",
        "hypotheses",
    ),
    # Random-effects covariance *structure*, not an SE type.
    "cov_type": (
        "mixed",
        "meglm",
        "melogit",
        "meologit",
        "menbreg",
        "mepoisson",
        "megamma",
        "module:multilevel",
    ),
    # EconML / array-convention outcome & treatment, kept verbatim for
    # migration parity, plus do-calculus node labels.
    "Y": (
        "module:metalearners",
        "module:neural_causal",
        "module:forest",
        "module:dag",  # P(Y | do(X)) node label
        "module:interference",  # array-style outcome vector
        "causal_forest",
        "cate_eval",
        "rate",
    ),
    "T": (
        "module:metalearners",
        "module:neural_causal",
        "module:forest",
        "causal_forest",
        "average_treatment_effect",
    ),
}


#: Functions where a parameter named ``robust`` carries a *boolean* on/off
#: meaning rather than the HC-type *string* meaning it has in the regression
#: family.  This is the highest-impact hazard from the signature audit: the
#: same keyword name takes incompatible types across estimators.  The lint
#: surfaces the split from live defaults; this set documents the known
#: bool-typed sites for the convergence step (each should additionally accept
#: a `vce=` string alias).
ROBUST_BOOL_HINTS: Tuple[str, ...] = (
    "did",
    "ddd",
    "did_2x2",
    "did_analysis",
    "interactive_fe",
    "mixlogit",
    "xtabond",
    "xtdpdsys",
    "westfall_young",
)


def is_false_friend(
    spelling: str,
    func_name: str,
    module: str,
    params: Optional[Iterable[str]] = None,
) -> bool:
    """Return True if ``spelling`` is an acknowledged false friend for a call.

    Parameters
    ----------
    spelling : str
        The parameter name as written in the signature.
    func_name : str
        The public function name (e.g. ``"causal_forest"``).
    module : str
        The function's ``__module__`` (e.g. ``"statspai.spatial.sar"``).
    params : iterable of str, optional
        The call's parameter names. ``X`` on a function without ``data=`` is
        a design matrix in the array convention (``rlasso(X, y)``,
        ``super_learner(X, y)``), not a list of covariate columns.
    """
    if spelling == "X" and params is not None and "data" not in set(params):
        return True
    entries = FALSE_FRIENDS.get(spelling)
    if not entries:
        return False
    for entry in entries:
        if entry.startswith("module:"):
            if entry[len("module:") :] in (module or ""):
                return True
        elif entry == func_name:
            return True
    return False


def alias_index() -> Dict[str, str]:
    """Map every legacy spelling to its canonical spelling.

    Returns
    -------
    dict
        e.g. ``{"robust": "vce", "vcov": "vce", "outcome": "y", ...}``.
        Used by both the lint and the alias decorator.
    """
    out: Dict[str, str] = {}
    for theme in THEMES.values():
        canonical = str(theme["canonical"])
        for alias in theme["aliases"]:  # type: ignore[union-attr]
            out[str(alias)] = canonical
    return out


def canonical_for(spelling: str) -> str | None:
    """Return the canonical spelling for ``spelling`` (or None if unknown)."""
    if any(spelling == str(t["canonical"]) for t in THEMES.values()):
        return spelling
    return alias_index().get(spelling)
