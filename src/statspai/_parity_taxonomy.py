"""Single source of truth for the parity systems' shared vocabulary.

Two independent subsystems used to keep private copies of the same two
tables and drifted apart:

* :mod:`statspai.registry` derived ``validation_status`` from a hand-written
  Track A alias table plus a scan of ``tests/reference_parity``.
* ``scripts/build_parity_index.py`` derived the parity grade from the
  committed Track A / reference-parity / external-parity artifacts, with a
  *second*, differently-populated alias table and its own non-estimator
  exclusion set.

The result was a reconciliation gap in both directions (the registry
under-stated 85 functions that had cross-language evidence and over-stated
3 that did not) and — worse — a circular citation: the index credited an
alias because "the registry marks it certified", while the registry marked
it certified because of its own hand-written table. Neither side held an
artifact. CLAUDE.md §10 forbids exactly that.

This module holds both tables once. Every alias entry names the pytest that
*proves* the equivalence on the committed Track A bytes, so "alias of a
certified module" is an auditable claim rather than an assertion.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, Tuple

#: pytest that runs every entry of :data:`TRACK_A_ALIASES` against its
#: canonical entry point on the committed Track A CSV bytes.
ALIAS_PROOF_TEST = "tests/reference_parity/test_track_a_alias_equivalence.py"


class AliasProof:
    """One proven alias: same estimator core, same numbers, same bytes.

    ``legs`` records, per measured leg, the maximum relative deviation
    :data:`ALIAS_PROOF_TEST` actually observed when the entry was added, and
    the budget that leg must stay inside. Legs are separated because an
    alias can be exact on the point estimate and merely machine-precise on a
    clustered standard error: collapsing them into one number would hide
    which half of the claim is strong. A reader sees the strength of each
    half without running the suite, and a regression that stays inside the
    budget but degrades the observed value is still caught.
    """

    __slots__ = ("alias", "canonical", "module", "call", "legs", "note")

    def __init__(
        self,
        alias: str,
        canonical: str,
        module: str,
        call: str,
        legs: Dict[str, Tuple[float, float]],
        note: str = "",
    ) -> None:
        self.alias = alias
        self.canonical = canonical
        self.module = module
        self.call = call
        #: leg name -> (registered budget, observed maximum relative deviation)
        self.legs = legs
        self.note = note

    @property
    def rtol(self) -> float:
        """Loosest registered budget across this alias's legs."""
        return max(budget for budget, _ in self.legs.values())

    @property
    def observed(self) -> float:
        """Largest deviation actually measured across this alias's legs."""
        return max(seen for _, seen in self.legs.values())

    def evidence_note(self) -> str:
        return (
            f"Alias of {self.call} -- proven equivalent on the committed "
            f"{self.module} bytes to rtol {self.rtol:g} (observed "
            f"{self.observed:g}) by {ALIAS_PROOF_TEST}."
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"AliasProof({self.alias!r} -> {self.canonical!r} @ {self.module})"


#: Standalone public functions that reach the *same* estimator core as a
#: Track A module's canonical entry point, and therefore inherit that
#: module's parity grade.
#:
#: Admission rule: an entry may only exist here if
#: :data:`ALIAS_PROOF_TEST` asserts the two entry points agree on the
#: module's committed CSV bytes. An alias that cannot be proven is not
#: demoted quietly — it is deleted from this table and the function falls
#: back to whatever its own evidence supports.
TRACK_A_ALIASES: Dict[str, AliasProof] = {
    "iv": AliasProof(
        alias="iv",
        canonical="ivreg",
        module="02_iv",
        call="sp.ivreg",
        legs={"coef": (1e-12, 0.0), "se": (1e-12, 0.0)},
        note=(
            "sp.ivreg is a thin keyword-normalising wrapper that returns "
            "iv(formula=..., data=..., robust=..., cluster=..., **kwargs) "
            "(src/statspai/regression/iv.py), so the agreement is exact by "
            "construction as well as by measurement."
        ),
    ),
    "hdfe_ols": AliasProof(
        alias="hdfe_ols",
        canonical="feols",
        module="03_hdfe + 15_hdfe_cluster",
        call="sp.fast.feols(ssc='fixest')",
        legs={
            "coef": (1e-12, 3.6e-15),
            "se_iid": (1e-12, 2.6e-15),
            "se_cluster": (1e-10, 1.9e-12),
        },
        note=(
            "Two different absorption implementations of the same within "
            "estimator, so agreement is at floating-point noise rather than "
            "exactly zero. The legs are budgeted separately because the "
            "mechanism differs: the coefficient and the iid standard error "
            "agree to ~3e-15 on both modules, while the CR1 clustered "
            "standard error reaches 1.9e-12 -- residual differences of order "
            "1e-15 are summed within cluster and squared in the sandwich "
            "meat matrix, which amplifies them by about three orders. This "
            "is floating-point accumulation in a shared estimator, not a "
            "convention difference, and it is four orders inside the loosest "
            "parity tier (1e-6)."
        ),
    ),
    "oaxaca": AliasProof(
        alias="oaxaca",
        canonical="decompose",
        module="30_oaxaca",
        call="sp.decompose('oaxaca')",
        legs={"components": (1e-12, 0.0)},
    ),
    "dfl_decompose": AliasProof(
        alias="dfl_decompose",
        canonical="decompose",
        module="31_dfl",
        call="sp.decompose('dfl')",
        legs={"components": (1e-12, 0.0)},
    ),
    "rdd": AliasProof(
        alias="rdd",
        canonical="rdrobust",
        module="06_rd",
        call="sp.rdrobust",
        legs={"estimates": (1e-12, 0.0), "bandwidths": (1e-12, 0.0)},
        note=(
            "sp.rdd renames running= / cutoff= to x= / c= and returns "
            "rdrobust(data=..., y=..., x=running, c=cutoff, fuzzy=..., "
            "**kwargs) (src/statspai/_article_aliases.py), so the agreement "
            "is exact by construction as well as by measurement."
        ),
    ),
    "geographic_rd": AliasProof(
        alias="geographic_rd",
        canonical="rdms",
        module="89_rdms",
        call="sp.rdms",
        legs={"estimates": (1e-12, 0.0)},
        note=(
            "sp.geographic_rd returns rdms(*args, **kwargs) unchanged "
            "(src/statspai/rd/_aliases.py); measured at all three boundary "
            "points of module 89."
        ),
    ),
    "mediate": AliasProof(
        alias="mediate",
        canonical="mediation",
        module="36_mediation",
        call="sp.mediation",
        legs={"effects": (1e-12, 0.0)},
        note=(
            "The bootstrap leg is seeded, so the alias reproduces the "
            "canonical ACME/ADE and their standard errors exactly, not "
            "merely within Monte Carlo error."
        ),
    ),
    "bjs": AliasProof(
        alias="bjs",
        canonical="did_imputation",
        module="16_bjs",
        call="sp.did_imputation",
        legs={"att": (1e-12, 0.0), "se": (1e-12, 0.0)},
        note=(
            "src/statspai/did/__init__.py binds `bjs = did_imputation`: the "
            "two names are the same function object, which the proof test "
            "asserts alongside the numbers."
        ),
    ),
    "borusyak_jaravel_spiess": AliasProof(
        alias="borusyak_jaravel_spiess",
        canonical="did_imputation",
        module="16_bjs",
        call="sp.did_imputation",
        legs={"att": (1e-12, 0.0), "se": (1e-12, 0.0)},
        note=(
            "src/statspai/did/__init__.py binds `borusyak_jaravel_spiess = "
            "did_imputation`: the two names are the same function object, "
            "which the proof test asserts alongside the numbers."
        ),
    ),
    "did_2stage": AliasProof(
        alias="did_2stage",
        canonical="gardner_did",
        module="73_did2s",
        call="sp.gardner_did",
        legs={"att": (1e-12, 0.0), "se": (1e-12, 0.0)},
        note=(
            "src/statspai/did/gardner_2s.py binds `did_2stage = gardner_did`: "
            "the two names are the same function object, which the proof "
            "test asserts alongside the numbers."
        ),
    ),
    "synthdid_estimate": AliasProof(
        alias="synthdid_estimate",
        canonical="sdid",
        module="12_sdid",
        call="sp.sdid(method='sdid', backend='native')",
        legs={"att": (1e-12, 0.0), "se_placebo": (1e-12, 0.0)},
        note=(
            "sp.synthdid_estimate is a positional wrapper that returns "
            "sdid(data, y, unit, time, treat_unit, treat_time, "
            "method='sdid', **kw) (src/statspai/synth/sdid.py). Its siblings "
            "sp.sc_estimate and sp.did_estimate are NOT aliases of module "
            "12_sdid -- they are different estimators (method='sc' / 'did') "
            "and carry their own evidence against synthdid::sc_estimate / "
            "did_estimate."
        ),
    ),
}


#: Track A modules whose Python side calls a *sub-namespace* entry point
#: (``sp.fast.feols``) whose leaf name is registered for a different
#: top-level object (``sp.feols``, which parses fixest formulas and fits
#: plain ones on the same engine, delegating the rest to pyfixest).
#:
#: ``build_parity_index`` credits a module to the leaf names of its call, so
#: before this table existed ``sp.feols`` silently inherited modules
#: ``03_hdfe`` / ``15_hdfe_cluster`` although neither ever called it -- the
#: implicit-inheritance failure the alias table exists to prevent, reached
#: through name resolution instead of an alias entry. The builder now
#: refuses such a credit unless an entry here names the measurement, and
#: :data:`ALIAS_PROOF_TEST` runs it on the module's own bytes.
SUBNAMESPACE_LEAF_PROOFS: Dict[str, AliasProof] = {
    "sp.fast.feols": AliasProof(
        alias="feols",
        canonical="fast.feols",
        module="03_hdfe + 15_hdfe_cluster",
        call="sp.fast.feols(ssc='fixest')",
        legs={
            "coef": (1e-12, 0.0),
            "se_iid": (1e-12, 0.0),
            "se_cluster": (1e-12, 0.0),
        },
        note=(
            "The module runs the native sp.fast.feols; the registered name "
            "feols is the top-level sp.feols, which fits these calls on the "
            "same engine (model_info['backend'] == 'statspai-native'), so "
            "the legs are identities on the module bytes. Until 2026-10 "
            "sp.feols delegated them to pyfixest and the clustered leg "
            "moved by up to 3.3e-9 with pyfixest's iterative demeaning "
            "(budget 1e-7 then)."
        ),
    ),
}


#: Aliases that a previous release asserted and that measurement refuted.
#: Kept as a data record so the removal is auditable and cannot be
#: reintroduced by someone re-reading the old docstrings.
REFUTED_ALIASES: Dict[str, str] = {
    "wooldridge_did": (
        "Was credited with Track A module 17_etwfe as an alias of sp.etwfe. "
        "It is not one, and the 1.26.0 audit that withdrew the alias got the "
        "reason wrong -- it recorded the two as 'different estimators "
        "(saturated cohort x post TWFE versus ETWFE)'. sp.wooldridge_did's "
        "design was not saturated at all: through 1.26.0 its headline and "
        "cohort ATTs came from a cohort x post regression carrying one post "
        "dummy per cohort, which under dynamic effects is contaminated by "
        "already-treated cohorts through the period fixed effects. That was "
        "a defect, fixed in 1.27.0; sp.wooldridge_did now estimates the "
        "saturated cohort x period design and reproduces R "
        "etwfe(cgroup='never') + emfx(type='group') to 3e-13 per cohort. "
        "Module 17_etwfe calls it directly for those rows, so it carries "
        "cross-language evidence in its own right and needs no alias. "
        "The alias claim itself stays refuted: on the committed 17_etwfe "
        "bytes sp.wooldridge_did returns -0.0295136544694 (the cohort-size- "
        "weighted average of ATT(g) under a never-treated comparison group) "
        "while sp.etwfe returns -0.0351082766081 under its default "
        "not-yet-treated group and -0.0329765138097 under "
        "cgroup='nevertreated' -- 15.9% and 10.5% apart, because sp.etwfe's "
        "headline is the treated-observation-weighted simple ATT that R "
        "emfx(type='simple') and Stata jwdid, estat simple report. Two "
        "documented aggregations of one estimator family are not aliases."
    ),
}


#: Leaves that a naive ``sp.<name>(`` scan of a parity test picks up but that
#: are not estimators — dataset loaders, DGP helpers, and calibration
#: fixtures. They appear in parity tests because they *build* the fixture,
#: not because anything about them was compared against R or Stata, so they
#: must never receive a parity grade or a validation tier.
NON_ESTIMATOR_LEAVES: FrozenSet[str] = frozenset(
    {
        # DGP helpers
        "dgp_bartik",
        "dgp_bunching",
        "dgp_cluster_rct",
        "dgp_did",
        "dgp_iv",
        "dgp_observational",
        "dgp_panel",
        "dgp_rct",
        "dgp_rd",
        "dgp_rd_2d",
        "dgp_rd_hte",
        "dgp_rd_kink",
        "dgp_rd_multi",
        "dgp_rdit",
        "dgp_synth",
        "dgp_ddc",
        "dag_simulate",
        # Dataset loaders / calibrated replicas
        "list_datasets",
        "mpdta",
        "nsw_dw",
        "nsw_lalonde",
        "card_1995",
        "nhefs",
        "angrist_krueger_1991",
        "lee_2008_senate",
        "basque_terrorism",
        "california_prop99",
        "california_tobacco",
        "german_reunification",
        "chilean_households",
        "cps_wage",
        "mincer_wage_panel",
        # Introspection and rendering. A parity test calls these to check
        # metadata or resolve a citation, never to compare a number, so a
        # bare call-site scan credited them with the grade of whatever
        # estimator the test was actually about. `sp.bibtex` was recorded as
        # `external-replication` -- a citation resolver graded as if it had
        # reproduced published estimates.
        "describe_function",
        "function_schema",
        "list_functions",
        "search_functions",
        "bibtex",
        "bib_for",
        "citation",
        "replicate",
        "list_replications",
        "parity_status",
        "parity_matrix",
        "parity_summary",
    }
)


#: Registry categories whose members render, orchestrate or introspect
#: rather than estimate. Excluded from the estimator denominator.
#:
#: ``other`` and ``experimental`` are deliberately absent even though an
#: earlier hand-maintained inventory listed them: they are catch-alls
#: holding real estimators (``sp.ancova``, ``sp.geolift``, ``sp.negd``,
#: ``sp.attrition_test``, ``sp.optimal_design``), and excluding them would
#: have quietly shrunk the denominator that coverage is measured against.
INFRASTRUCTURE_CATEGORIES: FrozenSet[str] = frozenset(
    {
        "agent",
        "core",
        "datasets",
        "output",
        "plots",
        "smart",
        "utils",
        "validation",
        "workflow",
    }
)


#: Registered callables outside the infrastructure categories that cannot
#: carry a numerical-evidence grade, with the reason.
#:
#: The registry files a function under the module it lives in, so a plot of
#: a DiD result is ``causal`` and a bundled dataset in the decomposition
#: module is ``decomposition``. Counting them as estimators awaiting
#: evidence misstates the gap: no reference value exists for a figure, a
#: rendered table, a data loader, a catalogue listing or a call to a
#: language model. They are counted with the infrastructure.
#:
#: Admission rule, one of:
#:
#: * ``plot`` -- returns a figure or axes;
#: * ``dataset`` -- returns bundled or simulated data;
#: * ``export`` -- renders or reshapes a result that is already computed
#:   (LaTeX / Markdown / Excel / HTML, a tidy frame, a table adapter);
#: * ``llm`` -- its output is, or depends on, a language-model response;
#: * ``catalog`` -- lists names or metadata, or reports what a result
#:   supports.
#:
#: A function that computes an estimate, a test statistic or a
#: classification of its own does not belong here even when it also draws
#: (``lisa_cluster_map``) or summarises several fits (``did_summary``,
#: ``rd_compare``): those can be checked against their components.
#: ``tests/test_parity_taxonomy_non_numeric.py`` holds the list to that
#: rule, and fails if a listed name acquires an evidence record.
NON_NUMERIC_CALLABLES: Dict[str, str] = {
    # plot
    "bacon_plot": "plot",
    "balanceplot": "plot",
    "cate_group_plot": "plot",
    "cate_plot": "plot",
    "cohort_event_study_plot": "plot",
    "did_plot": "plot",
    "did_summary_plot": "plot",
    "discos_plot": "plot",
    "enhanced_event_study_plot": "plot",
    "ggdid": "plot",
    "group_time_plot": "plot",
    "impactplot": "plot",
    "love_plot": "plot",
    "overlap_plot": "plot",
    "panel_view": "plot",
    "parallel_trends_plot": "plot",
    "psplot": "plot",
    "rd2d_plot": "plot",
    "rd_dashboard": "plot",
    "sensitivity_plot": "plot",
    "synth_power_plot": "plot",
    "synth_sensitivity_plot": "plot",
    "synthdid_plot": "plot",
    "synthdid_rmse_plot": "plot",
    "synthdid_units_plot": "plot",
    "synthplot": "plot",
    "treatment_rollout_plot": "plot",
    "neural_causal_plot": "plot",
    "margins_at_plot": "plot",
    "marginsplot": "plot",
    "moran_plot": "plot",
    "mr_funnel_plot": "plot",
    "mr_scatter_plot": "plot",
    "interflex_plot": "plot",
    "network_plot": "plot",
    "binned_residuals_plot": "plot",
    "rdmcplot": "plot",
    # dataset
    "basque_terrorism": "dataset",
    "dag_simulate": "dataset",
    # simulates a Rust-style bus panel; sp.ddc recovering its parameters is
    # evidence for sp.ddc (tests/test_ddc.py), not a grade for the simulator
    "dgp_ddc": "dataset",
    "california_prop99": "dataset",
    "california_tobacco": "dataset",
    "german_reunification": "dataset",
    "dag_example": "dataset",
    "chilean_households": "dataset",
    "cps_wage": "dataset",
    "disparity_panel": "dataset",
    "mincer_wage_panel": "dataset",
    # export
    "did_summary_to_latex": "export",
    "did_summary_to_markdown": "export",
    "synth_to_excel": "export",
    "synth_to_latex": "export",
    "synth_to_markdown": "export",
    "synth_report_to_file": "export",
    "neural_causal_to_excel": "export",
    "neural_causal_to_html": "export",
    "neural_causal_to_markdown": "export",
    "neural_effects_frame": "export",
    "neural_summary_frame": "export",
    "neural_training_frame": "export",
    "event_study_table": "export",
    "margins_table": "export",
    "etable": "export",
    # llm
    "llm_dag_propose": "llm",
    "llm_sensitivity_priors": "llm",
    "llm_unobserved_confounders": "llm",
    "llm_causal_assess": "llm",
    "llm_dag": "llm",
    "llm_dag_constrained": "llm",
    "pairwise_causal_benchmark": "llm",
    "anthropic_client": "llm",
    "echo_client": "llm",
    "openai_client": "llm",
    "causal_mas": "llm",
    # the codes are LLM replies; the agreement statistics on them are
    # checked against direct computation in tests/test_llm_code_responses.py
    "llm_code_responses": "llm",
    # catalog
    "did_design_contract": "catalog",
    "event_study_convention": "catalog",
    "dag_example_positions": "catalog",
    "dag_examples": "catalog",
    "dag_recommend_estimator": "catalog",
    "postestimation_contract": "catalog",
    "postestimation_report": "catalog",
    "available_methods": "catalog",
    "conformal_available_kinds": "catalog",
    "mr_available_methods": "catalog",
    "interference_available_designs": "catalog",
    "parity_matrix": "catalog",
    "parity_status": "catalog",
    "parity_summary": "catalog",
    "version_info": "catalog",
}


#: Parity grades that mean "compared against a named external reference
#: implementation on identical inputs" (evidence tier T2), as opposed to
#: recovering a known truth with no second implementation in the loop.
CROSS_LANGUAGE_STATUSES: Tuple[str, ...] = ("bit-exact", "aligned")

#: The T2 rows whose canonical reference implementation is Python, not
#: R or Stata (two when this was written; the list has grown since).
#:
#: CLAUDE.md §5.1 says to follow the implementation the method's own authors
#: maintain, and for these rows that implementation is a Python package --
#: comparing against an R port instead would be comparing against a bridge.
#: The evidence is therefore cross-*package* but not cross-*language*, and
#: any prose claiming "every certified symbol links to an R or Stata module"
#: has to name them. Pinned so the set cannot grow without the claim being
#: revisited (``tests/test_parity_index.py``). One row, semiparametric_bayes,
#: has neither an R nor a Python reference: its authors' code is Matlab, run
#: under GNU Octave. It is pinned here for the same reason.
PYTHON_REFERENCE_ROWS: Dict[str, str] = {
    "metalearner": "econml.metalearners (SLearner / TLearner)",
    "dml_sensitivity": "doubleml (Python) DoubleML.sensitivity_analysis",
    "blp": "pyblp (Python; Conlon & Gortmaker) with identical Halton agent draws",
    "ips": "obp (Python; Open Bandit Pipeline) 0.5.7 InverseProbabilityWeighting",
    "snips": (
        "obp (Python; Open Bandit Pipeline) 0.5.7 "
        "SelfNormalizedInverseProbabilityWeighting"
    ),
    "direct_method": "obp (Python; Open Bandit Pipeline) 0.5.7 DirectMethod",
    "doubly_robust": "obp (Python; Open Bandit Pipeline) 0.5.7 DoublyRobust",
    "dml_did": "doubleml (Python) 0.11.3 DoubleMLDID / DoubleMLDIDCS",
    "lingam": "lingam (Python) 1.13.0 DirectLiNGAM: causal order",
    "pcmci": "tigramite (Python) 5.2.10.1 PCMCI.run_pcmci with ParCorr",
    "notears": "notears (Python; Zheng et al.) notears_linear",
    "predict_cate": "econml.metalearners 0.16.0 SLearner / TLearner / XLearner",
    "cate_gain_curve": "fklearn (Python) 4.3.0 effect_curves / effect_by_segment",
    "anm": "causal-learn (Python) 0.1.4.8 ANM",
    "kci_test": "causal-learn (Python) 0.1.4.8 kci",
    "resit": "lingam (Python) 1.13.0 RESIT",
    "golem": "gcastle (Python) 1.0.4 GOLEM",
    "notears_mlp": "notears (Python; the authors' package) 3.0 notears_nonlinear",
    "fit_scm": "dowhy.gcm (Python) 0.14",
    "snet": "catenets (Python) 0.2.4 SNet",
    "fv": "numpy-financial (Python) 1.0.0 fv",
    "interest_rate": "numpy-financial (Python) 1.0.0 rate",
    "ipmt": "numpy-financial (Python) 1.0.0 ipmt",
    "irr": "numpy-financial (Python) 1.0.0 irr",
    "mirr": "numpy-financial (Python) 1.0.0 mirr",
    "nper": "numpy-financial (Python) 1.0.0 nper",
    "npv": "numpy-financial (Python) 1.0.0 npv",
    "pmt": "numpy-financial (Python) 1.0.0 pmt",
    "ppmt": "numpy-financial (Python) 1.0.0 ppmt",
    "pv": "numpy-financial (Python) 1.0.0 pv",
    "semiparametric_bayes": (
        "Mueller and Norets's replication package (Matlab, Zenodo 18929290) "
        "under GNU Octave 11.3.0"
    ),
}

#: Parity grades backed by an artifact that is *not* an external software
#: reference: a deterministic DGP whose population parameter is known (T1),
#: or published paper numbers reproduced on a calibrated replica.
INTERNAL_EVIDENCE_STATUSES: Tuple[str, ...] = (
    "analytical-only",
    "external-replication",
)


def count_reference_languages(sides: Iterable[Iterable[str]]) -> Dict[str, int]:
    """How many compared functions have an R and how many a Stata reference.

    ``sides`` holds the ``sides`` field of each cross-language record. ``R``
    and ``Stata`` overlap in ``both``; ``R_or_Stata`` counts a function once.
    ``other_only`` rows were compared only with a Python package or
    another language, and are not evidence of agreement with R or Stata.
    """
    langs = [set(s) for s in sides]
    r = sum("R" in s for s in langs)
    stata = sum("Stata" in s for s in langs)
    both = sum({"R", "Stata"} <= s for s in langs)
    return {
        "R": r,
        "Stata": stata,
        "both": both,
        "R_or_Stata": r + stata - both,
        "other_only": len(langs) - (r + stata - both),
    }


def validation_tier_for(status: str) -> str:
    """Map a parity grade onto the registry's ``validation_status`` tier.

    This is the *only* mapping between the two vocabularies. Both the
    registry and ``scripts/build_parity_index.py`` call it, so the two
    systems cannot disagree about a function by construction.
    """
    if status in CROSS_LANGUAGE_STATUSES:
        return "certified"
    if status in INTERNAL_EVIDENCE_STATUSES:
        return "validated"
    return "api_stable"
