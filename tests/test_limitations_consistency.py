"""Runtime consistency tests for ``FunctionSpec.limitations``.

The ``limitations`` field on every :class:`statspai.registry.FunctionSpec`
declares parameter values / variant gaps that are documented as
not-yet-implemented inside an otherwise stable function — see
``docs/guides/stability.md``. Without this test those advertisements
silently rot the moment the underlying code learns a new variant or the
function is renamed: the registry would still claim the gap exists but
the runtime no longer enforces it (or vice versa).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

ALLOWED_PHRASES: Tuple[str, ...] = (
    "not yet implemented",
    "not implemented",
    "not yet supported",
    "is not supported",
    "not currently supported",
    "raises notimplementederror",
    "raises importerror",
    "currently requires",
    "currently falls back",
    "is an mvp",
    "mvp",
    "only",
    "fallback",
    "silently",
    "deterministic fallback",
    # Vetted convention-gap vocabulary: T4-style disclosures that an
    # estimand is identified but the implementation-level object is not
    # unique, or that a default selector/aggregation convention differs
    # from the reference. These describe a documented parity boundary
    # (Section 5.4 validation tiers), not a code path that raises.
    "convention",
    "can differ",
)


LIMITATIONS_DESCRIPTIVE_ONLY: Dict[str, List[str]] = {
    # Frontier method cards (registry._FRONTIER_METHOD_LIMITATIONS): evidence
    # statements, not code paths that raise.
    **{
        n: ["no numerical evidence -- only API/unit tests"]
        for n in ("tarnet", "cfrnet", "dragonnet", "cevae", "gnn_causal", "deepiv")
    },
    **{
        n: ["LLM output is a proposal, not evidence"]
        for n in (
            "llm_dag_propose",
            "llm_dag_constrained",
            "llm_dag_validate",
            "llm_dag",
            "llm_unobserved_confounders",
            "llm_sensitivity_priors",
            "llm_causal_assess",
            "causal_mas",
        )
    },
    "dml": [
        # Interface-scope statements about the opt-in OOF audit path, not
        # code paths that raise: the three controls are keyword-only Python
        # objects that the JSON/MCP schema deliberately omits, and retained
        # records live on the result object rather than in its serialization.
        "Python-only and absent from JSON/MCP inputs",
        "in memory only; ordinary serialization omits them",
    ],
    "fect": [
        # Scope statements, not code paths that raise: fect's inference is
        # resampling-based by design (the R package offers bootstrap and
        # jackknife only). fect's cross-validation is ported (cv=True, since
        # 1.29.0), but its folds are random, so Track A module 86 pins the
        # fixed-r / fixed-lambda fits and that is all the parity claim covers.
        "the default returns point estimates only",
        "cross-language parity covers only fits at a user-supplied r / lam",
    ],
    "distributional_did": [
        # Scope statements, not code paths that raise. The reference
        # (didFF::distDD) reports point estimates and standard errors and runs
        # no test; matching that is the design, not a gap to be closed by
        # inventing a test the paper does not define.
        "reports point estimates and standard errors only",
        # Pointwise standard errors are what the per-bin influence functions
        # deliver. Simultaneous bands would need a multiplier bootstrap over
        # bins; the honest disclosure is that reading several bins at once
        # overstates joint confidence, not that the function refuses to run.
        "simultaneous (uniform) confidence bands over bins are not",
    ],
    "did_balance": [
        # Scope statements about what the estimator deliberately does not
        # compute, not code paths that raise. There is no survey-design
        # argument to reject, and no inference to switch on: the
        # normalized difference is reported as a descriptive effect size
        # by design (Imbens & Rubin 2015, ch. 14 — the whole point of the
        # statistic is that it does not shrink with n the way a t-test
        # does, so attaching a test would invite the reading it exists to
        # avoid).
        "only the reliability-weight variance correction",
        "inference is not implemented",
        # Documented convention divergence, not a code path that raises:
        # cobalt fixes the denominator at the unweighted pooled SD so
        # balance is comparable before/after reweighting; this follows
        # Baker et al. (2026) §4.1 instead. Pinned in
        # tests/reference_parity/test_did_balance_parity.py.
        "the weighted denominator convention differs from",
    ],
    "llm_annotator_correct": [
        # Scope statement about the identification assumption of the
        # continuous regression-calibration path, not a code path that
        # raises: differential measurement error is unobservable from
        # the data alone.
        "continuous correction assumes non-differential",
    ],
    "match": [
        # Both are documented parity boundaries, not code paths that raise:
        # greedy matching without replacement is genuinely order-dependent
        # (every package picks a convention), and the with-replacement tie
        # rule differs from Matching::Match. Pinned in
        # tests/reference_parity/test_matching_r_parity.py.
        "greedy nearest-neighbour matching without replacement is",
        "bias_correction=True follows a different convention",
    ],
    "did_multiplegt_dyn": [
        "the heteroskedastic-weights variant (dCDH 2023 EJ survey)",
        "the default se_method is the cluster bootstrap",
        # Documented parity boundary, not a code path that raises: the
        # headline weights differ from DIDmultiplegtDYN's Av_tot_eff and
        # both are reachable. Pinned in Track A module 78.
        "the headline aggregation convention differs",
    ],
    "spillover_did": [
        # Scope statements, not code paths that raise. The first is the
        # honest headline: this estimator has no reference implementation.
        "there is no reference implementation",
        "ring boundaries are the analyst's choice",
        "covariate adjustment is not implemented",
    ],
    "fuzzy_did": [
        # Scope statement, not a code path that raises: sp.fuzzy_did has no
        # argument for these fuzzydid options, so there is nothing to reject.
        "fuzzydid lqte (quantile effects), partial (bounds without a stable",
    ],
    "cgs_continuous_did": [
        # All three are scope statements about this implementation, not
        # code paths that raise. The per-cell estimator is pinned; what is
        # not implemented is named.
        "standard errors come from the per-cell influence function",
        "staggered designs aggregate cells with StatsPAI's own",
        "the cck (nonparametric) dose estimator is not implemented",
    ],
    "functional_form_test": [
        # Both are properties of the test, not code paths that raise: it is
        # a moment-inequality test, so failing to reject is not evidence of
        # the null, and its critical value is asymptotic by construction.
        "a large p-value is only a failure to reject",
        "standard errors and the critical value are asymptotic",
    ],
    "ddd_heterogeneous": [
        # Same shape: the (g, t) cells match triplediff::ddd exactly and
        # only the aggregation weights and the SE method differ, both
        # documented and both pinned in Track A module 77.
        "the placebo joint test is only produced on the bootstrap path",
        "control_group='notyettreated' is only partially comparable",
        "the aggregation convention differs",
    ],
    "continuous_did": [
        # a first look by design; the estimator is sp.cgs_continuous_did
        "method='att_gt' and 'dose_response' are only heuristics",
    ],
    "text_treatment_effect": [
        "embedder='sbert' requires the optional sentence-transformers",
        "linear adjustment for one embedding only",
    ],
    "bf_correlation": [
        "one-sided values: the convention can differ from R's",
    ],
    "principal_strat": [
        # The function now implements the basic AIR / Wald LATE under
        # the encouragement-design path (Step G); the remaining gap is
        # always-survivor SACE under Mealli & Pacini (2013) partial
        # identification, which has no hard exception to test.
        "Always-survivor SACE under encouragement design",
    ],
    # ----- T4-style documented convention-gap disclosures -------------
    # These describe a parity boundary (default selector/aggregation
    # convention, or implementation-level non-uniqueness) rather than a
    # code path that raises; they are graded T4 in Section 5.4 and the
    # cross-language row is retained only as a disclosed gap.
    "causal_forest": [
        "validated against grf on clean-overlap designs only",
        "compared with grf only statistically",
        "calibration slope tests for heterogeneity",
    ],
    "did_imputation": [
        "untreated-only TWFE",
        "simple ATT convention only",
    ],
    "etwfe": [
        "aggregation-convention sensitive",
        "cohort-share weighting convention",
        # Describes what the nonlinear branch *returns* (a response-scale
        # average marginal effect, matching R etwfe::emfx) rather than a code
        # path that raises, so it is descriptive.  The numeric claim is pinned
        # in tests/reference_parity/test_etwfe_glm_parity.py.
        "reports an average marginal effect",
        # T4 reference difference: R etwfe 0.6.2's summed period slope for
        # a factor xvar; pinned in test_etwfe_poisson_xvar_R_parity.py.
        "keeps one period slope per level",
        # A documented convention difference in how the response-scale SE
        # is computed (profiled unit effect vs. jwdid's margins), not a code
        # path that raises; pinned in the module docstring of
        # statspai.did._etwfe_nonlinear and CHANGELOG.
        "response-scale SEs under fe='unit'",
    ],
    "pretrends_equivalence": [
        # Describes an intentionally absent default (the equivalence bound is
        # a substantive judgement in outcome units), not a code path that
        # raises. Pinned in test_fect_equivalence_parity.py.
        "the TOST is computed only when tost_threshold is supplied",
    ],
    "rddensity": [
        "not a reference-parity guarantee",
    ],
    "rdrobust": [
        "R-parity certification applies",
    ],
    "synth": [
        "documented Kaul-style convention",
        "regularisation or local-optimum convention gaps",
        "documented local-optimum convention",
    ],
}


def _runtime_map() -> (
    Dict[Tuple[str, str], Tuple[Callable[[], Any], type | tuple[type, ...]]]
):
    """Build the (function_name, limitation_substring) -> (call, exc) map."""
    import statspai as sp
    from statspai.exceptions import MethodIncompatibility

    rng = np.random.default_rng(0)
    n = 200

    df_panel = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "i": np.repeat(np.arange(n // 4), 4),
            "t": np.tile(np.arange(4), n // 4),
            "g": np.repeat(rng.choice([0, 2, 3], size=n // 4), 4),
            "d": rng.binomial(1, 0.4, size=n),
            "dose": rng.uniform(0, 1, size=n),
            # time-invariant cluster label
            "cl": np.repeat(rng.integers(0, 5, size=n // 4), 4),
            # time-varying cluster label, for the clustervars limitation
            "cl_tv": rng.integers(0, 5, size=n),
        }
    )

    df_cs = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "d": rng.binomial(1, 0.5, size=n).astype(float),
            "s": rng.binomial(1, 0.5, size=n).astype(float),
            "x": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "z": rng.binomial(1, 0.5, size=n).astype(float),
            "w": rng.normal(size=n),
            "score": rng.normal(size=n),
        }
    )

    df_irm = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "d": rng.integers(0, 2, size=n),
            "x": rng.normal(size=n),
        }
    )
    folds_irm = np.arange(n) % 5

    def _fe_forest_average():
        panel = pd.DataFrame(
            {
                "y": rng.normal(size=160),
                "unit": np.repeat(np.arange(40), 4),
                "time": np.tile(np.arange(4), 40),
                "x": np.repeat(rng.normal(size=40), 4),
            }
        )
        panel["d"] = (
            (panel["time"] >= np.repeat(rng.choice([2, 3, 9], size=40), 4))
        ).astype(float)
        forest = sp.causal_forest(
            data=panel,
            y="y",
            d="d",
            x=["x"],
            id="unit",
            time="time",
            fe="twoway",
            n_estimators=50,
            random_state=0,
        )
        return forest.average_treatment_effect()

    return {
        ("dml", "internal explicit fold_indices require n_rep=1"): (
            lambda: sp.dml(
                df_irm,
                y="y",
                treat="d",
                covariates=["x"],
                model="irm",
                fold_indices=folds_irm,
                n_rep=2,
                store_oof=True,
            ),
            MethodIncompatibility,
        ),
        ("causal_forest", "not implemented for fe= forests"): (
            # A within-unit design has no propensity score, so the
            # doubly-robust score is undefined; the call is refused.
            _fe_forest_average,
            MethodIncompatibility,
        ),
        ("did_balance", "one table per treated cohort"): (
            # The normalized difference is a two-group statistic, so the
            # audit is per-cohort. Asking for several at once is rejected
            # rather than silently pooling them into a comparison whose
            # treated arm mixes cohorts with different treatment dates.
            lambda: sp.did_balance(
                df_panel, ["dose"], g="g", t="t", i="i", cohort=[2, 3]
            ),
            MethodIncompatibility,
        ),
        ("hal_tmle", "variant='projection'"): (
            lambda: sp.hal_tmle(
                df_cs,
                y="y",
                treat="d",
                covariates=["x1", "x2"],
                variant="projection",
            ),
            NotImplementedError,
        ),
        ("callaway_santanna", "clustervars"): (
            # Analytic and bootstrap SEs both honour clustervars now; on a
            # panel the influence functions are per unit, so a cluster that
            # varies within unit needs panel=False.
            lambda: sp.callaway_santanna(
                df_panel,
                y="y",
                g="g",
                t="t",
                i="i",
                estimator="dr",
                clustervars=["i", "cl_tv"],
            ),
            MethodIncompatibility,
        ),
        ("etwfe", "cgroup='nevertreated' combined with panel=False"): (
            lambda: sp.etwfe(
                df_panel,
                y="y",
                group="i",
                time="t",
                first_treat="g",
                cgroup="nevertreated",
                panel=False,
            ),
            NotImplementedError,
        ),
        ("etwfe", "family='poisson'/'logit' with panel=False or weights="): (
            lambda: sp.etwfe(
                df_panel,
                y="y",
                group="i",
                time="t",
                first_treat="g",
                family="poisson",
                panel=False,
            ),
            MethodIncompatibility,
        ),
        ("etwfe", "linear hettype= combined with fe='cohort'"): (
            lambda: sp.etwfe(
                df_panel,
                y="y",
                group="i",
                time="t",
                first_treat="g",
                hettype="event",
                fe="cohort",
            ),
            MethodIncompatibility,
        ),
        ("etwfe", "weights= is not yet supported together with xvar"): (
            lambda: sp.etwfe(
                df_panel,
                y="y",
                group="i",
                time="t",
                first_treat="g",
                xvar="dose",
                weights="dose",
            ),
            MethodIncompatibility,
        ),
        ("rdrobust", "the weighted rbc bootstrap is not supported"): (
            lambda: sp.rdrobust(
                df_cs,
                y="y",
                x="x",
                c=0.0,
                weights="w",
                bootstrap="rbc",
            ),
            MethodIncompatibility,
        ),
        ("llm_annotator_correct", "logistic and Bayesian variants"): (
            lambda: sp.llm_annotator_correct(
                annotations_llm=df_cs["d"],
                outcome=df_cs["y"],
                annotations_human=df_cs["d"][:60],
                method="logistic",
            ),
            (NotImplementedError, ValueError),
        ),
        ("factorial_design", "Mixed-level fractions only as columns of L18"): (
            lambda: sp.factorial_design(3, levels=[2, 4, 3], n_runs=12),
            MethodIncompatibility,
        ),
        ("factorial_design", "Minimum-aberration search only up to"): (
            lambda: sp.factorial_design(20, n_runs=128),
            MethodIncompatibility,
        ),
        ("space_filling", "Qualitative factors only with method='maxpro'"): (
            lambda: sp.space_filling(
                6, 2, method="maximin", qualitative={"g": ["a", "b"]}
            ),
            MethodIncompatibility,
        ),
    }


def _matches_allowed_vocabulary(limitation: str) -> bool:
    low = limitation.lower()
    return any(phrase in low for phrase in ALLOWED_PHRASES)


def _all_limitations() -> List[Tuple[str, str]]:
    """List every (function_name, limitation_string) pair in the registry.

    Forces a full submodule import first so the registry is fully
    populated regardless of which other tests have run in the same
    process; otherwise the parametrised set would be import-order
    dependent and the contract could pass standalone but fail in a full
    suite run (or vice versa).
    """
    import importlib
    import pkgutil

    import statspai
    import statspai as sp

    sp.list_functions()
    for _m in pkgutil.walk_packages(statspai.__path__, "statspai."):
        try:
            importlib.import_module(_m.name)
        except Exception:
            # Optional-extra modules (torch/jax/pymc) may be absent; the
            # registry entries we audit do not depend on importing them.
            pass
    from statspai.registry import _REGISTRY

    out: List[Tuple[str, str]] = []
    for name, spec in sorted(_REGISTRY.items()):
        for lim in spec.limitations:
            out.append((name, lim))
    return out


@pytest.mark.parametrize("name,limitation", _all_limitations())
def test_limitation_uses_allowed_vocabulary(name: str, limitation: str) -> None:
    """Every registered limitation must use vetted phrasing."""
    assert _matches_allowed_vocabulary(
        limitation
    ), f"sp.{name} limitation does not use vetted vocabulary: {limitation!r}"


def test_every_limitation_is_classified() -> None:
    """Every limitation must be either runtime-tested or explicitly descriptive."""
    runtime_keys = {key for key in _runtime_map().keys()}
    descriptive_keys = {
        (fn, sub) for fn, subs in LIMITATIONS_DESCRIPTIVE_ONLY.items() for sub in subs
    }

    unclassified: List[Tuple[str, str]] = []
    for name, limitation in _all_limitations():
        runtime_match = any(
            fn == name and sub in limitation for fn, sub in runtime_keys
        )
        descriptive_match = any(
            fn == name and sub in limitation for fn, sub in descriptive_keys
        )
        if not (runtime_match or descriptive_match):
            unclassified.append((name, limitation))

    assert not unclassified, (
        "The following limitations are not classified as either "
        "runtime-testable or descriptive:\n"
        + "\n".join(f"  sp.{n}: {lim!r}" for n, lim in unclassified)
    )


@pytest.mark.parametrize(
    "key",
    list(_runtime_map().keys()),
    ids=lambda k: f"{k[0]}::{k[1][:40]}",
)
def test_limitation_actually_raises(
    key: Tuple[str, str],
) -> None:
    """The documented limitation must trigger the documented exception."""
    call, exc = _runtime_map()[key]
    with pytest.raises(exc):
        call()
