"""
StatsPAI: Validation-tiered statistics and econometrics workflows for Python

Unified API for causal inference and econometrics:

>>> import os
>>> import tempfile
>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(0)
>>> n = 400
>>> df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
...                    "treated": rng.binomial(1, 0.5, n),
...                    "post": rng.binomial(1, 0.5, n)})
>>> df["y"] = 1 + df["x1"] + 0.5 * df["treated"] * df["post"] + rng.normal(size=n)

OLS regression

>>> ols = sp.regress("y ~ x1 + x2", data=df)
>>> type(ols).__name__
'EconometricResults'

Difference-in-Differences

>>> result = sp.did(df, y="y", treat="treated", time="post")
>>> type(result).__name__
'CausalResult'

Staggered DID (Callaway & Sant'Anna)

>>> panel = sp.dgp_did(n_units=50, n_periods=6, staggered=True, seed=0)
>>> result = sp.did(panel, y="y", treat="first_treat",
...                 time="time", id="unit")
>>> result.method
"Callaway and Sant'Anna (2021)"

Causal Forest

>>> cf = sp.causal_forest("y ~ treated | x1 + x2", data=df,
...                       n_estimators=50, random_state=0)
>>> type(cf).__name__
'CausalForest'

Publication-quality export

>>> with tempfile.TemporaryDirectory() as tmp:
...     table = sp.regtable(ols, filename=os.path.join(tmp, "results.xlsx"))
...     os.listdir(tmp)
['results.xlsx']
"""

__version__ = "1.52.0"
__author__ = "Biaoyue Wang and Scott Rozelle"
__email__ = "brycew6m@stanford.edu"

from ._citation import citation

__citation__ = citation("bibtex")

# (lazy) spatial: see _LAZY_SUBMODULES / _LAZY_ATTRS
# NOTE: `from . import iv` would be shadowed by the `iv` function imported
# on line 31 from `.regression.iv`, so we load the subpackage explicitly.
import importlib as _importlib

# Agent-native exception taxonomy (load early for registered estimators)
from . import exceptions as exceptions  # noqa: F401
from ._build_info import version_info

# Eager: ``bartik`` collides (function + subpackage of same name).
from .bartik import (
    BartikIV,
    ShiftSharePoliticalPanelResult,
    ShiftSharePoliticalResult,
    bartik,
    rotemberg_summary,
    shift_share_political,
    shift_share_political_panel,
    shift_share_se,
    ssaggregate,
)

# Eager: ``causal_impact`` collides (function + subpackage of same name).
from .causal_impact import CausalImpactEstimator, causal_impact, impactplot
from .core.effect_summary import EffectSummary, effect_summary  # noqa: E402
from .core.results import CausalResult, EconometricResults, ScalarEffect
from .core.ssc_presets import ssc  # noqa: E402

# Eager: ``deepiv`` is both a function (sp.deepiv(...)) and a subpackage.
# Lazy-loading collides with the subpackage attachment — see the
# "PEP 562 collision" note at the bottom of this file.
from .deepiv import DeepIV, deepiv
from .diagnostics import (
    EvidenceFactorsResult,
    KitagawaResult,
    RosenbaumResult,
    SensitivityTestResult,
    WeakRobustResult,
    WeightedRankPowerResult,
    WeightedRankResult,
    amplify,
    anderson_rubin_test,
    bias_factor,
    binned_residuals,
    binned_residuals_plot,
    causal_gap,
    cmtest,
    confounder_adjust,
    confounder_tip,
    diagnose,
    diagnose_result,
    dwtest,
    effective_f_test,
    estat,
    evalue,
    evalue_from_result,
    evalue_rd,
    evidence_factors,
    gqtest,
    hausman,
    hausman_test,
    het_test,
    influence_measures,
    kitagawa_test,
    logit_gof,
    logit_influence,
    mccrary_test,
    mhbounds,
    noether_test,
    oster_bounds,
    rddensity,
    reset_test,
    rosenbaum_bounds,
    rosenbaum_gamma,
    rosenbaum_stratified,
    sensemakr,
    tF_critical_value,
    truncated_product,
    vif,
    vuong,
    weakrobust,
    weighted_rank,
    weighted_rank_power,
)

# (lazy) forest: see _LAZY_SUBMODULES / _LAZY_ATTRS below.  Eagerly
# importing ``forest.causal_forest`` etc. pulled ~245 sklearn submodules
# into every ``import statspai`` (~270 ms cumulative on cold cache),
# even for sessions that never touch heterogeneous-effect forests.  The
# ``forest`` name does *not* collide with a top-level function (no
# ``sp.forest`` callable export), so the standard lazy path is safe.
from .did import (
    CSReport,
    DIDAnalysis,
    DIDForestResult,
    DiDStep,
    DiDWorkflow,
    FuzzyDiDResult,
    HarvestDIDResult,
    ParallelTrendsRobustnessResult,
    SensitivityResult,
    aggte,
    aggte_from_influence,
    assign_placebo_dates,
    bacon_decomposition,
    bacon_plot,
    bjs,
    bjs_pretrend_joint,
    borusyak_jaravel_spiess,
    breakdown_m,
    callaway_santanna,
    cdlz_bunching,
    cgs_continuous_did,
    check_absorbing,
    cic,
    cohort_anchored_event_study,
    cohort_event_study_plot,
    compare_event_study_conventions,
    cs_jackknife,
    cs_report,
    ddd,
    design_robust_event_study,
    did,
    did_2stage,
    did_2x2,
    did_analysis,
    did_balance,
    did_bcf,
    did_calibrated_simulation,
    did_cluster_diagnostics,
    did_design_contract,
    did_few_treated,
    did_forest,
    did_imputation,
    did_misclassified,
    did_multiplegt,
    did_multiplegt_stat,
    did_plot,
    did_protocol,
    did_report,
    did_summary,
    did_summary_plot,
    did_summary_to_latex,
    did_summary_to_markdown,
    did_workflow,
    didregress,
    distributional_did,
    dl_propensity_score,
    drdid,
    enhanced_event_study_plot,
    etwfe,
    etwfe_emfx,
    event_study,
    event_study_convention,
    event_study_vcov,
    functional_form_test,
    fuzzy_did,
    gardner_did,
    ggdid,
    group_time_plot,
    harvest_did,
    honest_did,
    honest_did_from_moments,
    honest_did_from_result,
    influence_functions,
    jwdid,
    overlap_weighted_did,
    panel_match,
    panel_view,
    parallel_trends_plot,
    parallel_trends_robustness,
    pretrends_equivalence,
    pretrends_power,
    pretrends_slope_for_power,
    pretrends_summary,
    pretrends_test,
    sensitivity_plot,
    sensitivity_rr,
    spillover_did,
    stacked_did,
    staggered_cs,
    staggered_rollout,
    staggered_sa,
    sun_abraham,
    treatment_rollout_plot,
    twfe_decomposition,
    uniform_bands,
    wooldridge_did,
    xtevent,
    xtevent_smpath,
)
from .dml import (  # v1.7 long-panel DML; v1.13 DML-OVB sensitivity + diagnostics
    DMLAveragingResult,
    DMLDiagnostics,
    DMLPanelResult,
    DMLSensitivityResult,
    DoubleML,
    DoubleMLIIVM,
    DoubleMLIRM,
    DoubleMLPLIV,
    DoubleMLPLR,
    DynamicDMLResult,
    OOFBundle,
    OOFPredictions,
    dml,
    dml_diagnostics,
    dml_did,
    dml_model_averaging,
    dml_panel,
    dml_sensitivity,
    dynamic_dml,
    model_averaging_dml,
)
from .exceptions import (
    AssumptionViolation,
    AssumptionWarning,
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIError,
    StatsPAIWarning,
)
from .inference import (
    BiTestResult,
    BootstrapResult,
    ClassicTestResult,
    ConleySensitivityResult,
    FisherResult,
    IbragimovMuellerResult,
    MetaAnalysisResult,
    MetaRegressionResult,
    PATEEstimator,
    RITestResult,
    SDTestResult,
    SuestResult,
    TrimFillResult,
    TTestResult,
    aipw,
    bitest,
    bootstrap,
    ci,
    cluster_robust_se,
    conley,
    conley_sensitivity,
    cor_test,
    cr2_se,
    cr3_jackknife_vcov,
    cronbach_alpha,
    difference_in_means,
    esize,
    fisher_exact,
    fisher_test,
    front_door,
    g_computation,
    ibragimov_mueller,
    ipw,
    iv_wild_bootstrap,
    jackknife_se,
    ksmirnov,
    ktau,
    kwallis,
    lm_lin,
    loneway,
    median_test,
    meta_analysis,
    meta_regression,
    moulton,
    multiway_cluster_vcov,
    oneway,
    pate,
    ppi_mean,
    ppi_ols,
    prtest,
    ranksum,
    ri_test,
    robvar,
    sdtest,
    signrank,
    sktest,
    spearman,
    subcluster_wild_bootstrap,
    suest,
    swilk,
    trim_and_fill,
    ttest,
    twoway_cluster,
    vcov,
    vcov_compare,
    wild_cluster_boot,
    wild_cluster_bootstrap,
    wild_cluster_ci_inv,
    ztest,
)
from .matching import (
    BalanceDiagnosticsResult,
    BalanceRandomizationResult,
    BalTabResult,
    CardinalityMatchResult,
    FullMatchResult,
    GenMatchResult,
    MatchEstimator,
    OptimalMatchResult,
    PSBalanceResult,
    PScoreResult,
    PSMatch2Result,
    SBWResult,
    TwoCriteriaMatchResult,
    WeightItResult,
    bal_tab,
    balance_diagnostics,
    balance_vs_randomization,
    balanceplot,
    cardinality_match,
    cbps,
    ebalance,
    energy_distance,
    ess,
    full_match,
    genmatch,
    implied_weights,
    l1_imbalance,
    love_plot,
    match,
    optimal_match,
    overlap_plot,
    overlap_weights,
    propensity_score,
    ps_balance,
    ps_weights,
    pscore,
    psmatch2,
    psplot,
    residual_balance,
    sbw,
    tighten_blocks,
    trimming,
    two_criteria_match,
    weightit,
)
from .mediation import (
    FourWayResult,
    IVMediateResult,
    MediationAnalysis,
    four_way_decomposition,
    iv_mediate,
    mediate,
    mediate_interventional,
    mediate_paths,
    mediate_sensitivity,
)

# Eager: ``msm`` collides (function + subpackage of same name).
from .msm import MarginalStructuralModel, msm, stabilized_weights
from .output._bibliography import (
    citations_to_bib_entries,
    csl_filename,
    csl_url,
    list_csl_styles,
    make_bib_key,
    parse_citation_to_bib,
    write_bib,
)
from .output._gt import is_great_tables_available
from .output._gt import to_gt as gt
from .output._inline import cite
from .output._journals import JOURNALS as JOURNAL_PRESETS
from .output._journals import get_template as get_journal_template
from .output._journals import list_templates as list_journal_templates
from .output._lineage import (
    Provenance,
    attach_provenance,
    compute_data_hash,
    format_provenance,
    get_provenance,
    lineage_summary,
)
from .output._replication_pack import ReplicationPack, replication_pack
from .output._replication_verify import ReplicationVerification, verify_replication_pack
from .output.collection import Collection, CollectionItem, collect
from .output.estimates import estclear, eststo, esttab
from .output.modelsummary import coefplot, coefplot_tikz, modelsummary
from .output.outreg2 import OutReg2, outreg2
from .output.paper_tables import TEMPLATES as PAPER_TABLE_TEMPLATES
from .output.paper_tables import PaperTables, paper_tables
from .output.regression_table import (
    MeanComparisonResult,
    RegtableResult,
    mean_comparison,
    regtable,
)
from .output.sumstats import balance_table, sumstats
from .output.tab import tab
from .panel import (
    Absorber,
    FEOLSResult,
    PanelCompareResults,
    PanelRegression,
    PanelResults,
    PCDTestResult,
    SlopeSpec,
    absorb_ols,
    balance_panel,
    cips,
    cortab,
    demean,
    hdfe_ols,
    panel,
    panel_compare,
    pcdtest,
    pggls,
    xtmg,
    xtrc,
)
from .postestimation import (
    anova,
    avg_comparisons,
    avg_predictions,
    avg_slopes,
    cfregress,
    comparisons,
    contrast,
    event_study_table,
    fitstat,
    fracpoly,
    hetprobit,
    hetregress,
    hypotheses,
    levpredict,
    lincom,
    margins,
    margins_at,
    margins_at_plot,
    margins_table,
    marginsplot,
    mkspline,
    mle,
    nlcom,
    nnest,
    postestimation_contract,
    postestimation_report,
    predictions,
    pwcompare,
    rreg,
    slopes,
    standardize_coefs,
    test,
    tnbreg,
    tpoisson,
    xttest0,
)

# Eager: ``principal_strat`` collides (function + subpackage of same name).
from .principal_strat import (
    PrincipalStratResult,
    principal_strat,
    survivor_average_causal_effect,
)

# Eager: ``proximal`` collides (function + subpackage of same name).
from .proximal import (
    NegativeControlResult,
    ProximalCausalInference,
    ProximalRegResult,
    ProxyScoreResult,
    bidirectional_pci,
    double_negative_control,
    fortified_pci,
    negative_control_exposure,
    negative_control_outcome,
    pci_mtp,
    proximal,
    proximal_regression,
    select_pci_proxies,
)
from .rd import (  # v1.15 polish
    BayesRDHTEResult,
    DDDResult,
    DistRDResult,
    MultiScoreRDResult,
    RDInterferenceResult,
    rd_bayes_hte,
    rd_bias_aware_fuzzy,
    rd_boost,
    rd_cate_summary,
    rd_compare,
    rd_dashboard,
    rd_diff_in_disc,
    rd_discrete,
    rd_distribution,
    rd_distributional_design,
    rd_external_validity,
    rd_extrapolate,
    rd_flex,
    rd_forest,
    rd_honest,
    rd_interference,
    rd_lasso,
    rd_multi_extrapolate,
    rd_multi_score,
    rd_optimized,
    rd_robustness_table,
    rdbalance,
    rdbwhte,
    rdbwselect,
    rdbwsensitivity,
    rdhte,
    rdhte_lincom,
    rdit,
    rdplacebo,
    rdplot,
    rdplotdensity,
    rdpower,
    rdrandinf,
    rdrbounds,
    rdsampsi,
    rdsensitivity,
    rdsummary,
    rdwinselect,
    rkd,
)

# The function itself: ``statspai.rd.rdrobust`` is the (callable) module.
from .rd.rdrobust import rdrobust  # noqa: E402

# NB: ``iv`` is intentionally NOT imported here.  ``sp.iv`` resolves to the
# callable :mod:`statspai.iv` subpackage (loaded via ``from .iv.* import``
# below), which dispatches ``method=``/2sls/liml/fuller/gmm/jive/kernel/...
# Importing the function at the top level would shadow the subpackage and
# break ``sp.iv("y ~ (d ~ z)", data=df)``.
from .regression.interflex import interflex, interflex_plot
from .regression.iv import IVRegression, ivreg
from .regression.ols import regress
from .regression.prais import prais
from .regression.rolling import rolling
from .regression.scaling import invlogit, standardize
from .synth import SynthComparison, SyntheticControl, augsynth
from .synth import california_prop99 as _synth_california_prop99
from .synth import (
    california_tobacco,
    conformal_synth,
    demeaned_synth,
    did_estimate,
    discos,
    discos_plot,
    discos_test,
    fect,
    gsynth,
    mc_synth,
    multi_outcome_synth,
    qqsynth,
    robust_synth,
    sc_estimate,
    scdata,
    scest,
    scpi,
    sdid,
    staggered_synth,
    stochastic_dominance,
    synth,
    synth_compare,
    synth_donor_sensitivity,
    synth_loo,
    synth_mde,
    synth_power,
    synth_power_plot,
    synth_recommend,
    synth_report,
    synth_report_to_file,
    synth_rmspe_filter,
    synth_sensitivity,
    synth_sensitivity_plot,
    synth_time_placebo,
    synth_to_excel,
    synth_to_latex,
    synth_to_markdown,
    synth_ttest,
    synthdid_estimate,
    synthdid_placebo,
    synthdid_plot,
    synthdid_rmse_plot,
    synthdid_units_plot,
    synthplot,
)
from .synth.experimental_design import (
    SynthExperimentalDesignResult,
    synth_experimental_design,
)
from .synth.sequential_sdid import SequentialSDIDResult, sequential_sdid
from .synth.survival import SyntheticSurvivalResult, synth_survival

iv = _importlib.import_module(".iv", __name__)
del _importlib
# === LLM agent tool-definition surface ===
# === Canonical datasets (consolidated facade) ===
# === Causal-question DSL (estimand-first workflow) ===
from . import agent  # noqa: F401 — exposed as ``sp.agent``
from . import datasets  # noqa: F401 — exposed as ``sp.datasets``
from . import question
from ._agent_docs import render_agent_block, render_agent_blocks

# === Article-facing aliases (sp.rdd / sp.frontdoor / sp.xlearner / ...) ===
# Thin wrappers around existing implementations; see _article_aliases.py
from ._article_aliases import (  # noqa: E402,F811
    anderson_rubin_ci,
    conditional_lr_ci,
    conformal_ite,
    evalue_rr,
    frontdoor,
    partial_identification,
    psm,
    rdd,
    tF_adjustment,
    xlearner,
)

# === Auto-race estimators (CS/SA/BJS DiD + 2SLS/LIML/JIVE IV) ===
from ._auto_estimators import AutoDIDResult, AutoIVResult, auto_did, auto_iv
from ._routing import decision_guide, route

# ``OPEResult`` is intentionally *not* eagerly imported from
# ``.policy_learning`` here: the canonical class lives in
# ``statspai.ope.estimators`` and is what ``sp.ope.ips(...)`` returns.
# Letting ``sp.OPEResult`` resolve via the lazy ``_register_lazy("ope",
# "OPEResult", ...)`` table keeps ``isinstance(res, sp.OPEResult)`` true
# for results produced by ``sp.ope.*`` (matching v1.12.2 semantics).
# (lazy) conformal_causal: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Eager: ``bcf`` collides (function + subpackage of same name).
from .bcf import (
    BayesianCausalForest,
    BCFFactorExposureResult,
    BCFLongResult,
    BCFOrdinalResult,
    bcf,
    bcf_factor_exposure,
    bcf_longitudinal,
    bcf_ordinal,
)

# === Bridging theorems (DiD≡SC, EWM≡CATE, CB≡IPW, Kink≡RDD,
#     DR-Calib, Surrogate≡PCI) ===
# Eager: ``bridge`` collides (function + subpackage of same name).
from .bridge import BridgeResult, bridge

# Eager: ``bunching`` collides (function + subpackage of same name).
from .bunching import (
    BunchingEstimator,
    GeneralBunchingResult,
    KinkUnifiedResult,
    NotchResult,
    bunching,
    general_bunching,
    kink_unified,
    notch,
)

# neural_causal — lazy-loaded (torch); see _LAZY_ATTRS below.
from .causal_discovery import (
    NOTEARS,
    DYNOTEARSResult,
    FCIResult,
    GESResult,
    ICPResult,
    IDAResult,
    LiNGAMResult,
    LPCMCIResult,
    PCAlgorithm,
    PCMCIResult,
    bootstrap_edges,
    dynotears,
    fci,
    ges,
    hill_climb,
    icp,
    ida,
    lingam,
    lpcmci,
    mmhc,
    mmpc,
    nonlinear_icp,
    notears,
    partial_corr_pvalue,
    pc_algorithm,
    pcmci,
)

# === Cross-engine validation ===
# sp.cross_validate runs one estimand through independent engines (StatsPAI,
# pyfixest, linearmodels, DoubleML, R::fixest, Stata) and reports whether they
# agree. Heavy backends import lazily inside each adapter, so this eager import
# stays light (numpy / pandas only).
from .crossval import CrossValidationResult, cross_validate

# Experimental Design
# (lazy) experimental: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Missing Data / Imputation
# (lazy) imputation: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Mendelian Randomization
# NOTE: v1.5 replaces the `sp.mr` module alias with a dispatcher
# function `sp.mr(method=..., ...)` mirroring sp.synth / sp.decompose /
# sp.dml.  Use `sp.mendelian` for module-level access.
# (lazy) mendelian: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Expose recommend_estimator at top level too
# (lazy) robustness_a: see _LAZY_SUBMODULES / _LAZY_ATTRS
# (lazy) survey: see _LAZY_SUBMODULES / _LAZY_ATTRS
from .dag import (
    DAG,
    SCM,
    BayesNet,
    CounterfactualIdentification,
    IdentificationResult,
    LLMCausalAssessResult,
    LLMDAGResult,
    PairwiseBenchmarkResult,
    RuleCheck,
    SWIGGraph,
)
from .dag import apply_rules as do_calculus_apply
from .dag import (
    bayes_net,
    dag,
    dag_example,
    dag_example_positions,
    dag_examples,
    dag_simulate,
    identify,
    identify_counterfactual,
    llm_causal_assess,
    llm_dag,
    pairwise_causal_benchmark,
)
from .dag import recommend_estimator as dag_recommend_estimator
from .dag import rule1 as do_rule1
from .dag import rule2 as do_rule2
from .dag import rule3 as do_rule3
from .dag import swig

# Data-source ingestion normalisers, also surfaced at top level so an agent can
# reshape a World Bank / FRED / OECD-SDMX payload with one call before fitting.
from .datasets import list_datasets, load_dataset
from .datasets.ingest import from_fred, from_sdmx, from_worldbank
from .decomposition import (  # Tier C additions
    GelbachResult,
    OaxacaResult,
    ShapleyR2Result,
    YuElwertResult,
    available_methods,
    bauer_sinning,
    cfm_decompose,
    chilean_households,
    cps_wage,
    das_gupta,
    decompose,
    dfl_decompose,
    disparity_decompose,
    disparity_panel,
    diversity_index,
    fairlie,
    ffl_decompose,
    gap_closing,
    gelbach,
    inequality_index,
    kitagawa_decompose,
    machado_mata,
    mediation_decompose,
    melly_decompose,
    mincer_wage_panel,
    oaxaca,
    rif_decomposition,
    rifreg,
    shapley_inequality,
    shapley_r2,
    source_decompose,
    subgroup_decompose,
    yu_elwert_decompose,
    yun_nonlinear,
)

# Continuous Treatment DID
from .did import continuous_did
from .did.ddd_heterogeneous import ddd_heterogeneous
from .did.did_had import did_had, quasi_untreated_test, yatchew_linearity_test
from .did.did_multiplegt_dyn import did_multiplegt_dyn
from .did.lp_did import lp_did
from .did.timevarying_covariates import did_timevarying_covariates
from .did.twowayfeweights import twowayfeweights

# Eager: ``dose_response`` collides (function + subpackage of same name).
from .dose_response import DoseResponse, VCNetResult, dose_response, scigan, vcnet

# High-dimensional fixed effects (pyfixest backend)
# These are thin wrappers; actual import of pyfixest is deferred to call time
# via fixest.wrapper._check_pyfixest, so top-level import never fails.
from .fixest import etable, feglm, feols, fepois

# Interactive Fixed Effects
# (already imported in round 2)
# Mixed Effects / Multilevel
# (lazy) multilevel: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Stochastic Frontier
# Eager: ``frontier`` collides (function + subpackage of same name).
from .frontier import (
    FrontierResult,
    MalmquistResult,
    MetafrontierResult,
    frontier,
    lcsf,
    malmquist,
    metafrontier,
    te_rank,
    te_summary,
    translog_design,
    xtfrontier,
    zisf,
)

# General GMM
from .gmm import gmm, smm, xtabond, xtdpdsys, xtlsdvc

# Unified help entry point (aggregates registry + docstring + category + search)
from .help import HelpResult, help

# (lazy) bounds: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Eager: ``interference`` collides (function + subpackage of same name).
from .interference import (
    CrossClusterRCTResult,
    DNCGNNDiDResult,
    InterferenceTestResult,
    InwardOutwardResult,
    MatchedPairResult,
    NetworkExposureResult,
    NetworkHTEResult,
    PeerEffectsResult,
    SpilloverEstimator,
    StaggeredClusterRCTResult,
    cluster_cross_interference,
    cluster_matched_pair,
    cluster_staggered_rollout,
    dnc_gnn_did,
    interference,
    interference_available_designs,
    interference_test,
    inward_outward_spillover,
    network_exposure,
    network_hte,
    peer_effects,
    spillover,
    two_stage_interference,
)
from .iv.continuous_late import ContinuousLATEResult, continuous_iv_late

# Modern IV reporting bundle (post-2022 standard) — top-level for ergonomics.
from .iv.iv_diag import IVDiagResult, iv_compare, iv_diag

# Expose Kernel IV / Continuous-LATE at top level for agent discoverability.
from .iv.kernel_iv import KernelIVResult, kernel_iv

# Zero-first-stage exclusion test (van Kippersluis-Rietveld 2018).
from .iv.zero_first_stage import ZeroFirstStageResult, zero_first_stage
from .ledger import (
    ledger_plan,
    ledger_record,
    ledger_seal,
    ledger_summary,
    ledger_verify,
)
from .matrix_completion import MCPanel, mc_panel

# Bayesian econometrics by MCMC (NumPy samplers; no PyMC)
from .mcmc import (
    BARTResult,
    BayesCausalResult,
    BayesFactorResult,
    BayesMixedResult,
    BayesR2Result,
    BayesRegressResult,
    BMAResult,
    GPResult,
    LOOResult,
    MCMCDiagnostic,
    PPCResult,
    PSISResult,
    abc,
    bart,
    bart_causal,
    bayes_arima,
    bayes_bootstrap,
    bayes_factor,
    bayes_ivreg,
    bayes_mixed,
    bayes_mixture,
    bayes_mnprobit,
    bayes_mvprobit,
    bayes_r2,
    bayes_regress,
    bayes_shrink,
    bayes_sur,
    bma,
    gelman_rubin,
    geweke_diag,
    gp_regress,
    heidel_diag,
    hpd_interval,
    kfold,
    kfold_split,
    loo,
    loo_compare,
    loo_predict,
    loo_r2,
    mad_sd,
    mcmc_ess,
    mcmc_summary,
    ppc,
    psis,
    raftery_diag,
    savage_dickey,
    stochvol,
    waic,
)
from .metalearners import (
    AutoCATEResult,
    CATEEvalResult,
    CATEGainCurveResult,
    ClusterCATEResult,
    DRLearner,
    FunctionalCATEResult,
    RLearner,
    SLearner,
    TLearner,
    XLearner,
    auto_cate,
    auto_cate_tuned,
    blp_test,
    cate_by_group,
    cate_eval,
    cate_gain_curve,
    cate_group_plot,
    cate_plot,
    cate_summary,
    cluster_cate,
    compare_metalearners,
    focal_cate,
    gate_test,
    metalearner,
    predict_cate,
)

# (lazy) dtr: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Eager: ``multi_treatment`` collides (function + subpackage of same name).
from .multi_treatment import MultiTreatment, multi_treatment

# Social network analysis (sp.network). Eager so the SNA surface is on the
# top-level namespace; the subpackage is reachable as ``sp.network``.
from .network import (
    CentralityResult,
    CommunityResult,
    ComponentsResult,
    DyadicRegressionResult,
    ERGMResult,
    Graph,
    NetworkSummaryResult,
    QAPResult,
    assortativity,
    betweenness_centrality,
    bonacich_power,
    centrality,
    closeness_centrality,
    clustering,
    community_detection,
    degree_centrality,
    dyadic_regression,
    eigenvector_centrality,
    ergm,
    florentine_families,
    hits,
    karate_club,
    katz_centrality,
    netlm,
    netlogit,
    network_components,
    network_graph,
    network_modularity,
    network_plot,
    network_summary,
    pagerank,
    reciprocity,
    transitivity,
)
from .panel.fama_macbeth import fama_macbeth

# === NEW v0.6 Round 2 ===
# Interactive Fixed Effects
from .panel.interactive_fe import interactive_fe

# Panel Binary (Logit/Probit FE/RE)
from .panel.panel_binary import panel_logit, panel_probit

# Panel FGLS
from .panel.panel_fgls import panel_fgls
from .panel.portfolio_sort import (  # noqa: E402
    PortfolioSortResult,
    assign_portfolios,
    portfolio_sort,
)

# Panel Unit Root Tests
from .panel.unit_root import PanelUnitRootResult, panel_unitroot
from .panel.xt_tools import xtoverid, xtserial, xtsum
from .parity import ParityStatus, parity_matrix, parity_status, parity_summary
from .plots import (  # noqa: E402
    binscatter,
    counterfactual_data,
    counterfactual_plot,
    list_themes,
    set_theme,
    use_chinese,
)
from .policy_learning import (
    PolicyTree,
    PolicyTreeResult,
    direct_method,
    doubly_robust,
    ips,
    policy_targeting,
    policy_tree,
    policy_value,
    snips,
)
from .power import (
    PowerResult,
    RetrodesignResult,
    mde,
    power,
    power_case_control,
    power_cluster_rct,
    power_did,
    power_iv,
    power_logrank,
    power_ols,
    power_rct,
    power_rd,
    power_ttest,
    power_two_proportions,
    retrodesign,
)

# Distributional Treatment Effects
from .qte import (
    BeyondAverageResult,
    DistIVResult,
    DTEResult,
    HDPanelQTEResult,
    QTEResult,
    beyond_average_late,
    dist_iv,
    distributional_te,
    panel_qtet,
    qdid,
    qte,
    qte_hd_panel,
)
from .quasi import ancova, negd
from .question import (
    CausalQuestion,
    EstimationResult,
    IdentificationPlan,
    causal_question,
    load_preregister,
    preregister,
)

# 2D Boundary RD (Cattaneo, Titiunik, Yu 2025)
# Multi-cutoff / Geographic RD
from .rd import (
    RDMultiResult,
    boundary_rd,
    geographic_rd,
    multi_cutoff_rd,
    multi_score_rd,
    rd2d,
    rd2d_bw,
    rd2d_plot,
    rdmc,
    rdmcplot,
    rdms,
)

# (lazy) mht: see _LAZY_SUBMODULES / _LAZY_ATTRS
from .registry import (
    STABILITY_TIERS,
    VALIDATION_STATUSES,
    FailureMode,
    agent_card,
    agent_cards,
    agent_schema,
    all_schemas,
    describe_function,
    function_schema,
    list_functions,
    search_functions,
    support_tier,
)

# Count Data
from .regression._dispersion_test import dispersiontest

# Advanced IV
from .regression.advanced_iv import jive, lasso_iv, liml
from .regression.boxcox import BoxCoxResult, boxcox
from .regression.count import nbreg, poisson, ppmlhdfe, xtnbreg
from .regression.et_count import etpoisson

# Fractional Response & Beta Regression
from .regression.fmm import FMMResult, fmm
from .regression.fracreg import betareg, fracreg
from .regression.gam import GAMResult, gam
from .regression.gee import gee
from .regression.glm import GLMEstimator, GLMRegression, glm
from .regression.gologit import gologit

# bayes — lazy-loaded (PyMC pulls heavy deps); see _LAZY_ATTRS below.
from .regression.heckman import heckman
from .regression.heckprobit import heckprobit
from .regression.intreg import intreg
from .regression.iv_count import ivpoisson
from .regression.iv_limited import ivprobit, ivtobit
from .regression.iv_quantile import ivqreg
from .regression.logit_probit import cloglog, logit, probit
from .regression.mixed_logit import mixlogit
from .regression.multinomial import clogit, mlogit, ologit, oprobit

# === NEW MODULES (v0.6) ===
# GLM & Discrete Choice — ``glm``/``logit``/``probit``/``cloglog``/
# ``poisson``/``nbreg``/``xtnbreg``/``ppmlhdfe`` are already imported above in the
# core regression block; we only add what's new here.
from .regression.nested_logit import nlogit
from .regression.quantile import qreg, sqreg
from .regression.ridge import RidgeResult, ridge
from .regression.robreg import robreg

# Sample Selection Models
from .regression.selection import biprobit, etregress

# SUR & 3SLS
from .regression.sur import SURResult, sureg, three_sls
from .regression.tobit import tobit

# === NEW v0.6 Round 3 ===
# Truncated Regression
from .regression.truncreg import truncreg
from .regression.zeroinflated import hurdle, zinb, zip_model
from .result_card import ResultCard, result_card

# Rigorous (data-driven) Lasso — faithful port of R's hdm package
from .rlasso import (  # noqa: E402
    RlassoClassifier,
    RlassologitClassifier,
    RlassoRegressor,
    rlasso,
    rlasso_effect,
    rlasso_effects,
    rlasso_iv,
    rlassologit,
    rlassologit_effect,
    rlassologit_effects,
)
from .robustness.itcv import itcv
from .selection import (
    CVErrorResult,
    GlmnetResult,
    PLSResult,
    SelectionResult,
    ShrinkageResult,
    best_subset,
    cv_error,
    glmnet,
    lasso_select,
    pls,
    shrinkage,
    stepwise,
)

# === Smart Workflow Engine ===
from .smart import (
    AssumptionResult,
    ComparisonResult,
    DiagnosticFinding,
    IdentificationError,
    IdentificationReport,
    IntakeResult,
    PubReadyResult,
    RecommendationResult,
    SensitivityDashboard,
    assumption_audit,
    audit,
    bib_for,
    bibtex,
    brief,
    check_identification,
    compare_estimators,
    design_intake,
    detect_design,
    examples,
    list_replications,
    methods_appendix,
    preflight,
    pub_ready,
    recommend,
    replicate,
    sensitivity_dashboard,
    session,
)

# Cointegration
# Survival / Duration
# (lazy) survival: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Nonparametric
# (lazy) nonparametric: see _LAZY_SUBMODULES / _LAZY_ATTRS
# Time Series (for causal inference)
from .timeseries import (
    ACDResult,
    ARDLResult,
    ARIMAResult,
    BaggedForecastResult,
    BeveridgeNelsonResult,
    BVARResult,
    CointegrationResult,
    CrossCorrelogram,
    CumulativePeriodogramResult,
    DecompositionResult,
    FilterResult,
    GARCHResult,
    Hierarchy,
    ITSResult,
    JohansenLRTest,
    KalmanResult,
    LocalProjectionsResult,
    LongRunVariance,
    MarkovSwitchingLRTest,
    MarkovSwitchingResult,
    MIDASResult,
    NonlinearityTestResult,
    PanelVARResult,
    PhillipsOuliarisResult,
    ReconcileResult,
    RunsTestResult,
    SimpleForecastResult,
    SpectrumResult,
    StateSpaceResult,
    StructuralBreakResult,
    SVARResult,
    TSCVResult,
    TSSmoothResult,
    TVARResult,
    TVPVARResult,
    UnitRootResult,
    VARResult,
    VECResult,
    ZivotAndrewsResult,
    acd,
    ar_yw,
    ardl,
    arfima,
    arima,
    arma_acf,
    arma_roots,
    arma_to_ar,
    arma_to_ma,
    bagged_forecast,
    bds,
    beveridge_nelson,
    bootstrap_series,
    boxcox_lambda,
    bvar,
    chow_test,
    clark_west,
    classical_decompose,
    corrgram,
    cross_spectrum,
    cumulative_periodogram_test,
    cusum_test,
    dm_test,
    engle_granger,
    fluctuation_test,
    forecast_accuracy,
    fourier_terms,
    garch,
    gph,
    granger_causality,
    gw_test,
    hierarchy,
    irf,
    its,
    johansen,
    johansen_lrtest,
    kalman_filter,
    keenan_test,
    ljungbox,
    local_projections,
    lrvar,
    midas,
    midas_lags,
    mswitch,
    mswitch_lrtest,
    ndiffs,
    nsdiffs,
    panel_var,
    periodogram,
    phillips_ouliaris,
    reconcile,
    runtest,
    seasonal_dummies,
    simple_forecast,
    statespace,
    stl,
    structural_break,
    svar,
    ts_features,
    tsay_test,
    tscv,
    tsfilter,
    tssmooth,
    tvar,
    tvp_var,
    ucm,
    unitroot,
    var,
    varsoc,
    vec,
    xcorr,
    zivot_andrews,
)
from .timeseries.abnormal_returns import AbnormalReturnsResult, abnormal_returns
from .timeseries.dlm import DLMResult, dlm

# Eager: ``tmle`` collides (function + subpackage of same name).
from .tmle import (
    TMLE,
    HALClassifier,
    HALRegressor,
    LTMLEMSMResult,
    LTMLEResult,
    LTMLESurvivalResult,
    SuperLearner,
    ctmle,
    hal_tmle,
    lmtp,
    ltmle,
    ltmle_msm,
    ltmle_survival,
    super_learner,
    tmle,
)
from .utils import (
    collapse,
    decode,
    describe,
    dgp_bartik,
    dgp_bunching,
    dgp_cluster_rct,
    dgp_did,
    dgp_iv,
    dgp_observational,
    dgp_panel,
    dgp_rct,
    dgp_rd,
    dgp_rd_2d,
    dgp_rd_hte,
    dgp_rd_kink,
    dgp_rd_multi,
    dgp_rdit,
    dgp_synth,
    diff,
    ecdf,
    egen,
    get_label,
    get_labels,
    ipolate,
    label_values,
    label_var,
    label_vars,
    lag,
    lead,
    outlier_indicator,
    pwcorr,
    rank,
    read_data,
    reshape,
    rowcount,
    rowmax,
    rowmean,
    rowmin,
    rowsd,
    rowtotal,
    scalar_iv_projection,
    winsor,
    write_data,
    xtset,
)
from .validation import (
    ReproductionResult,
    ReproductionStep,
    ValidationReport,
    coverage_matrix,
    parity_gap_report,
    reproduce_jss_tables,
    validation_report,
)
from .validation_scope import ValidationScope, validation_scope

# === End-to-end workflow orchestrator ===
# After ``import statspai.causal`` (the deprecated forest-shim) Python rebinds
# ``sp.causal`` to that submodule, shadowing this function.  The shim works
# around it by making its module object callable (see ``causal/__init__.py``),
# so ``sp.causal(df, y=, treatment=, ...)`` keeps dispatching to this
# workflow function in either order.
from .workflow import (  # noqa: F401 — ``causal`` kept for the shadowing dance
    CausalWorkflow,
    PaperDraft,
    causal,
    paper,
)

# === LLM × Causal (DAG / E-value / sensitivity priors) ===
# (lazy) causal_llm: see _LAZY_SUBMODULES / _LAZY_ATTRS

# causal_text / causal_rl / surrogate / assimilation / fairness — lazy-loaded;
# the seven heavy/niche subtrees are wired through _LAZY_SUBMODULES /
# _LAZY_ATTRS at the bottom of this file so cold ``import statspai``
# does not pay for them up front.

# === Transportability (Pearl-Bareinboim + Dahabreh-Stuart) ===
# (lazy) transport: see _LAZY_SUBMODULES / _LAZY_ATTRS

# === Off-Policy Evaluation (contextual bandits) ===
# (lazy) ope: see _LAZY_SUBMODULES / _LAZY_ATTRS

# === Parametric g-formula (iterative conditional expectation) ===
# (lazy) gformula: see _LAZY_SUBMODULES / _LAZY_ATTRS

# === Target Trial Emulation (JAMA 2022 framework) ===
# (lazy) target_trial: see _LAZY_SUBMODULES / _LAZY_ATTRS
# === Inverse probability of censoring weights ===
# (lazy) censoring: see _LAZY_SUBMODULES / _LAZY_ATTRS

# === Epidemiology primitives (OR / RR / MH / standardization / BH) ===
# (lazy) epi: see _LAZY_SUBMODULES / _LAZY_ATTRS

# === Longitudinal causal inference (What If Layer 4) ===
# (lazy) longitudinal: see _LAZY_SUBMODULES / _LAZY_ATTRS


# === Unified sensitivity dashboard ===
# (lazy) robustness_b: see _LAZY_SUBMODULES / _LAZY_ATTRS


# Structural Estimation (BLP, production functions)
# (lazy) structural_a: see _LAZY_SUBMODULES / _LAZY_ATTRS
# (lazy) structural_b: see _LAZY_SUBMODULES / _LAZY_ATTRS


# verify / verify_recommendation / verify_benchmark are loaded lazily via
# __getattr__ at the bottom of this file so that `import statspai` doesn't
# drag in the resampling-stability machinery unless the caller actually
# asks for it. Preserves the "zero overhead when verify=False" guarantee
# in recommend().


# The synth module's top-level dataset helpers carry the provenance flag and
# the simulated-replica warning too. ``sp.california_prop99`` is the
# simulated synthdid-layout panel, not ``sp.datasets.california_prop99`` (the
# real ADH data): same name, different data, so the warning names the other.
basque_terrorism = datasets.basque_terrorism
german_reunification = datasets.german_reunification
california_prop99 = datasets._flagged(
    "california_prop99",
    _synth_california_prop99,
    call="sp.california_prop99",
    real_alternative=(
        "sp.load_dataset('california_prop99'), the Abadie-Diamond-Hainmueller panel"
    ),
)

__all__ = [
    # Core
    "EconometricResults",
    "CausalResult",
    "ScalarEffect",
    "EffectSummary",
    "effect_summary",
    # Agent-native exception taxonomy
    "exceptions",
    "StatsPAIError",
    "AssumptionViolation",
    "IdentificationFailure",
    "DataInsufficient",
    "ConvergenceFailure",
    "NumericalInstability",
    "MethodIncompatibility",
    "StatsPAIWarning",
    "ConvergenceWarning",
    "AssumptionWarning",
    # Regression
    "regress",
    "interflex",
    "interflex_plot",
    "iv",
    "ivreg",
    "IVRegression",
    # DID
    "did",
    "did_2x2",
    "did_balance",
    "ddd",
    "callaway_santanna",
    "sun_abraham",
    "bacon_decomposition",
    "didregress",
    "honest_did",
    "honest_did_from_moments",
    "honest_did_from_result",
    "breakdown_m",
    "compare_event_study_conventions",
    "did_cluster_diagnostics",
    "did_design_contract",
    "event_study",
    "event_study_convention",
    "did_analysis",
    "did_workflow",
    "did_protocol",
    "DiDWorkflow",
    "DiDStep",
    "DIDAnalysis",
    "did_multiplegt",
    "did_multiplegt_stat",
    "did_imputation",
    "bjs",
    "borusyak_jaravel_spiess",
    "stacked_did",
    "xtevent",
    "xtevent_smpath",
    "fuzzy_did",
    "FuzzyDiDResult",
    "assign_placebo_dates",
    "panel_match",
    "cdlz_bunching",
    "gardner_did",
    "did_2stage",
    "cic",
    "check_absorbing",
    "pretrends_equivalence",
    "staggered_rollout",
    "staggered_cs",
    "staggered_sa",
    "pretrends_test",
    "cgs_continuous_did",
    "spillover_did",
    "functional_form_test",
    "distributional_did",
    "pretrends_power",
    "pretrends_slope_for_power",
    "sensitivity_rr",
    "SensitivityResult",
    "pretrends_summary",
    "parallel_trends_robustness",
    "ParallelTrendsRobustnessResult",
    "parallel_trends_plot",
    "bacon_plot",
    "group_time_plot",
    "did_plot",
    "enhanced_event_study_plot",
    "treatment_rollout_plot",
    "panel_view",
    "sensitivity_plot",
    "cohort_event_study_plot",
    "did_summary_plot",
    # Wooldridge / DR-DID / TWFE Decomposition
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
    # RD
    "rd",
    "rdrobust",
    "rdplot",
    "rdplotdensity",
    "rdbwselect",
    "rdbwsensitivity",
    "rdbalance",
    "rdplacebo",
    "rd_diff_in_disc",
    "ssc",
    "rdsummary",
    "rkd",
    "rd_honest",
    "rd_optimized",
    "rdit",
    "rdrandinf",
    "rdwinselect",
    "rdsensitivity",
    "rdrbounds",
    "rdhte",
    "rdbwhte",
    "rdhte_lincom",
    "rd_forest",
    "rd_boost",
    "rd_lasso",
    "rd_cate_summary",
    "rd_extrapolate",
    "rd_multi_extrapolate",
    "rd_external_validity",
    # Synthetic Control
    "synth",
    "SyntheticControl",
    "demeaned_synth",
    "robust_synth",
    "gsynth",
    "fect",
    "staggered_synth",
    "conformal_synth",
    "synth_ttest",
    "sdid",
    "synthdid_estimate",
    "sc_estimate",
    "did_estimate",
    "synthdid_placebo",
    "synthdid_plot",
    "synthdid_units_plot",
    "synthdid_rmse_plot",
    "california_prop99",
    "augsynth",
    "mc_synth",
    # Matching
    "match",
    "MatchEstimator",
    "ebalance",
    "balanceplot",
    "psplot",
    # PS Diagnostics
    "propensity_score",
    "overlap_plot",
    "trimming",
    "love_plot",
    "ps_balance",
    "PSBalanceResult",
    "balance_diagnostics",
    "BalanceDiagnosticsResult",
    # Double ML
    "dml",
    "DoubleML",
    "DoubleMLPLR",
    "DoubleMLIRM",
    "DoubleMLPLIV",
    "DoubleMLIIVM",
    "OOFBundle",
    "OOFPredictions",
    "dml_model_averaging",
    "model_averaging_dml",
    "DMLAveragingResult",
    # v1.13 DML-OVB sensitivity + diagnostics (Chernozhukov-Cinelli-Newey 2022)
    "dml_sensitivity",
    "DMLSensitivityResult",
    "dml_diagnostics",
    "DMLDiagnostics",
    # v1.7 long-panel DML
    "dml_panel",
    "dml_did",
    "DMLPanelResult",
    # dynamic (sequential) treatment DML
    "dynamic_dml",
    "DynamicDMLResult",
    # DeepIV
    "deepiv",
    "DeepIV",
    # Panel
    "panel",
    "panel_compare",
    "balance_panel",
    "PanelResults",
    "PanelCompareResults",
    "PanelRegression",
    # Causal Impact
    "causal_impact",
    "CausalImpactEstimator",
    # Causal Forest + GRF inference
    "CausalForest",
    "causal_forest",
    "calibrate_cate",
    "calibration_test",
    "test_calibration",  # GRF-compatible alias of calibration_test
    "grf_calibration",
    "rate",
    "rate_split",
    "forest_policy_tree",
    "forest_group_effects",
    "forest_support",
    "cate_pretrend_test",
    "honest_variance",
    "average_treatment_effect",
    "forest_diagnostics",
    "tune_causal_forest",
    # HDFE primitives
    "Absorber",
    "SlopeSpec",
    "demean",
    "absorb_ols",
    "hdfe_ols",
    "FEOLSResult",
    # Matching extensions
    "overlap_weights",
    "ps_weights",
    "weightit",
    "WeightItResult",
    "bal_tab",
    "l1_imbalance",
    "BalTabResult",
    "ess",
    "energy_distance",
    "implied_weights",
    "cbps",
    "sbw",
    "SBWResult",
    "residual_balance",
    "genmatch",
    "GenMatchResult",
    "psmatch2",
    "PSMatch2Result",
    "pscore",
    "PScoreResult",
    # Inference primitives
    "subcluster_wild_bootstrap",
    "wild_cluster_ci_inv",
    "ibragimov_mueller",
    "IbragimovMuellerResult",
    "conley_sensitivity",
    "ConleySensitivityResult",
    "standardize_coefs",
    "multiway_cluster_vcov",
    "cluster_robust_se",
    "cr3_jackknife_vcov",
    # Output
    "OutReg2",
    "outreg2",
    "modelsummary",
    "coefplot",
    "coefplot_tikz",
    "sumstats",
    "balance_table",
    "tab",
    "eststo",
    "estclear",
    "esttab",
    "regtable",
    "RegtableResult",
    "mean_comparison",
    "MeanComparisonResult",
    "Collection",
    "CollectionItem",
    "collect",
    "paper_tables",
    "PaperTables",
    "PAPER_TABLE_TEMPLATES",
    "cite",
    "citation",
    "JOURNAL_PRESETS",
    "list_journal_templates",
    "get_journal_template",
    # Lineage / provenance (numerical traceability)
    "Provenance",
    "attach_provenance",
    "get_provenance",
    "version_info",
    "doctor",
    "compute_data_hash",
    "format_provenance",
    "lineage_summary",
    # Replication pack (audited archive)
    "ReplicationPack",
    "replication_pack",
    "verify_replication_pack",
    "ReplicationVerification",
    # great_tables adapter (manuscript/reporting tables)
    "gt",
    "is_great_tables_available",
    # Bibliography / CSL (Quarto citation pipeline)
    "csl_url",
    "csl_filename",
    "list_csl_styles",
    "parse_citation_to_bib",
    "make_bib_key",
    "citations_to_bib_entries",
    "write_bib",
    # Plots
    "ancova",
    "binscatter",
    "counterfactual_data",
    "counterfactual_plot",
    "geolift",
    "negd",
    "set_theme",
    "list_themes",
    "use_chinese",
    "interactive",
    "get_code",
    "refresh_legend",
    # Stata / R migration on-ramps
    "from_stata",
    "stata",
    "from_r",
    "translation_coverage",
    # Utils
    "label_var",
    "label_vars",
    "label_values",
    "decode",
    "get_label",
    "get_labels",
    "describe",
    "pwcorr",
    "ecdf",
    "winsor",
    "ipolate",
    "xtset",
    "lag",
    "lead",
    "diff",
    "reshape",
    "collapse",
    "egen",
    "rowmean",
    "rowtotal",
    "rowmax",
    "rowmin",
    "rowsd",
    "rowcount",
    "rank",
    "outlier_indicator",
    "read_data",
    "write_data",
    "scalar_iv_projection",
    # Dynamic Panel GMM
    "xtabond",
    "xtdpdsys",
    "xtlsdvc",
    "heckman",
    "heckprobit",
    "gologit",
    "intreg",
    "qreg",
    "sqreg",
    "tobit",
    "ivprobit",
    "ivtobit",
    "ivpoisson",
    "etpoisson",
    "nlogit",
    "logit",
    "probit",
    "cloglog",
    "glm",
    "GLMRegression",
    "GLMEstimator",
    "poisson",
    "nbreg",
    "xtnbreg",
    "ppmlhdfe",
    # Post-estimation
    "margins",
    "margins_table",
    "event_study_table",
    "marginsplot",
    "margins_at",
    "margins_at_plot",
    "contrast",
    "anova",
    "cfregress",
    "fracpoly",
    "mkspline",
    "levpredict",
    "nnest",
    "xttest0",
    "pwcompare",
    "test",
    "lincom",
    "nlcom",
    "predictions",
    "avg_predictions",
    "comparisons",
    "avg_comparisons",
    "slopes",
    "avg_slopes",
    "hypotheses",
    "postestimation_contract",
    "postestimation_report",
    # Mediation
    "mediate",
    "MediationAnalysis",
    "mediate_interventional",
    # Bartik IV
    "bartik",
    "BartikIV",
    "ssaggregate",
    "rotemberg_summary",
    "shift_share_se",
    # Diagnostics
    "oster_bounds",
    "mccrary_test",
    "diagnose",
    "het_test",
    "reset_test",
    "cmtest",
    "vuong",
    "vif",
    "sensemakr",
    "rddensity",
    "hausman",
    "influence_measures",
    "logit_gof",
    "logit_influence",
    "hausman_test",
    "xtsum",
    "xtserial",
    "xtoverid",
    "xtrc",
    "xtmg",
    "pggls",
    "pcdtest",
    "cortab",
    "PCDTestResult",
    "cips",
    "anderson_rubin_test",
    "effective_f_test",
    "tF_critical_value",
    "weakrobust",
    "WeakRobustResult",
    "evalue",
    "evalue_from_result",
    "evalue_rd",
    "bias_factor",
    "causal_gap",
    "confounder_adjust",
    "confounder_tip",
    "diagnose_result",
    "estat",
    "gqtest",
    "dwtest",
    "kitagawa_test",
    "KitagawaResult",
    # Inference
    "wild_cluster_bootstrap",
    "suest",
    "SuestResult",
    "ttest",
    "TTestResult",
    "sdtest",
    "SDTestResult",
    "ztest",
    "prtest",
    "ranksum",
    "signrank",
    "kwallis",
    "spearman",
    "cor_test",
    "esize",
    "ktau",
    "ksmirnov",
    "median_test",
    "robvar",
    "oneway",
    "loneway",
    "cronbach_alpha",
    "moulton",
    "ClassicTestResult",
    "sktest",
    "swilk",
    "jarque_bera",
    "JarqueBeraResult",
    "ci",
    "bitest",
    "BiTestResult",
    "difference_in_means",
    "lm_lin",
    "aipw",
    "ri_test",
    "ipw",
    "iv_wild_bootstrap",
    "bootstrap",
    "BootstrapResult",
    "twoway_cluster",
    "conley",
    "pate",
    "PATEEstimator",
    "fisher_exact",
    "fisher_test",
    "FisherResult",
    "RITestResult",
    "jackknife_se",
    "cr2_se",
    "vcov",
    "vcov_compare",
    "wild_cluster_boot",
    # G-methods family (g-computation / front-door)
    "g_computation",
    "front_door",
    # Meta-analysis (evidence synthesis)
    "meta_analysis",
    "MetaAnalysisResult",
    "meta_regression",
    "MetaRegressionResult",
    "trim_and_fill",
    "TrimFillResult",
    # Prediction-powered inference (AI/ML-labeled data)
    "ppi_mean",
    "ppi_ols",
    # Marginal Structural Models (time-varying treatment)
    "msm",
    "MarginalStructuralModel",
    "stabilized_weights",
    # Proximal Causal Inference (unobserved confounding via proxies)
    "proximal",
    "ProximalCausalInference",
    # Principal Stratification (post-treatment variable strata)
    "principal_strat",
    "PrincipalStratResult",
    "survivor_average_causal_effect",
    # Spatial Econometrics
    "sar",
    "sem",
    "sdm",
    "SpatialModel",
    "spatial_did",
    "SpatialDiDResult",
    "spatial_iv",
    "SpatialIVResult",
    # Meta-Learners (HTE)
    "metalearner",
    "SLearner",
    "TLearner",
    "XLearner",
    "RLearner",
    "DRLearner",
    # CATE Diagnostics
    "cate_summary",
    "cate_by_group",
    "cate_plot",
    "cate_group_plot",
    "predict_cate",
    "compare_metalearners",
    "gate_test",
    "blp_test",
    "auto_cate",
    "AutoCATEResult",
    "auto_cate_tuned",
    # Bayesian Causal Models
    "bayes_did",
    "bayes_rd",
    "bayes_its",
    "bayes_synth",
    "bayes_iv",
    "bayes_fuzzy_rd",
    "bayes_hte_iv",
    "bayes_mte",
    "BayesianCausalResult",
    "BayesianDIDResult",
    "BayesianHTEIVResult",
    "BayesianIVResult",
    "BayesianMTEResult",
    "policy_weight_ate",
    "policy_weight_subsidy",
    "policy_weight_prte",
    "policy_weight_marginal",
    "policy_weight_observed_prte",
    # Neural Causal Models
    "tarnet",
    "cfrnet",
    "dragonnet",
    "TARNet",
    "CFRNet",
    "DragonNet",
    "neural_effects_frame",
    "neural_summary_frame",
    "neural_training_frame",
    "neural_causal_to_markdown",
    "neural_causal_to_html",
    "neural_causal_to_excel",
    "neural_causal_plot",
    # Causal Discovery
    "notears",
    "NOTEARS",
    "pc_algorithm",
    "PCAlgorithm",
    "hill_climb",
    "mmpc",
    "mmhc",
    "bootstrap_edges",
    # TMLE
    "tmle",
    "TMLE",
    "super_learner",
    "SuperLearner",
    "ctmle",
    "hal_tmle",
    "HALRegressor",
    "HALClassifier",
    # Policy Learning
    "policy_tree",
    "PolicyTree",
    "PolicyTreeResult",
    "policy_value",
    "policy_targeting",
    # Conformal Causal Inference
    "conformal_cate",
    "ConformalCATE",
    # Bayesian Causal Forest
    "bcf",
    "BayesianCausalForest",
    # Bunching
    "bunching",
    "BunchingEstimator",
    "notch",
    "NotchResult",
    # Matrix Completion
    "mc_panel",
    "MCPanel",
    # Dose-Response
    "dose_response",
    "DoseResponse",
    # Bounds
    "lee_bounds",
    "manski_bounds",
    "BoundsResult",
    "horowitz_manski",
    "iv_bounds",
    "oster_delta",
    "selection_bounds",
    "breakdown_frontier",
    # Interference
    "spillover",
    "two_stage_interference",
    "SpilloverEstimator",
    # Dynamic Treatment Regimes
    "g_estimation",
    "GEstimation",
    # Multi-valued Treatment
    "multi_treatment",
    "MultiTreatment",
    # Robustness
    "spec_curve",
    "SpecCurveResult",
    "robustness_report",
    "RobustnessResult",
    "subgroup_analysis",
    "SubgroupResult",
    "refute",
    "RefutationResult",
    # Survey Design
    "svydesign",
    "SurveyDesign",
    "svrepdesign",
    "as_svrepdesign",
    "ReplicateDesign",
    "svymean",
    "svytotal",
    "svyglm",
    # DAG
    "dag",
    "DAG",
    "dag_example",
    "dag_examples",
    "dag_example_positions",
    "dag_simulate",
    "bayes_net",
    "BayesNet",
    "identify_counterfactual",
    "CounterfactualIdentification",
    # Power Analysis
    "power",
    "PowerResult",
    "power_rct",
    "power_did",
    "power_rd",
    "power_iv",
    "power_cluster_rct",
    "power_ols",
    "mde",
    "power_two_proportions",
    "power_ttest",
    "power_logrank",
    "power_case_control",
    # Decomposition
    "oaxaca",
    "gelbach",
    "OaxacaResult",
    "GelbachResult",
    # Variable Selection
    "stepwise",
    "lasso_select",
    "best_subset",
    "gam",
    "GAMResult",
    "fmm",
    "FMMResult",
    "gee",
    "ridge",
    "robreg",
    "abnormal_returns",
    "AbnormalReturnsResult",
    "fama_macbeth",
    "assign_portfolios",
    "portfolio_sort",
    "PortfolioSortResult",
    "itcv",
    "RidgeResult",
    # Bayesian econometrics by MCMC
    "bayes_regress",
    "BayesRegressResult",
    "bayes_mixed",
    "BayesMixedResult",
    "bayes_ivreg",
    "bayes_shrink",
    "bayes_sur",
    "BARTResult",
    "BayesCausalResult",
    "bart_causal",
    "GPResult",
    "bart",
    "abc",
    "gp_regress",
    "bayes_mixture",
    "bayes_mnprobit",
    "bayes_mvprobit",
    "bayes_arima",
    "stochvol",
    "bma",
    "BMAResult",
    "bayes_factor",
    "BayesFactorResult",
    "savage_dickey",
    "bayes_bootstrap",
    "loo",
    "LOOResult",
    "waic",
    "kfold",
    "kfold_split",
    "loo_compare",
    "loo_predict",
    "psis",
    "PSISResult",
    "ppc",
    "PPCResult",
    "bayes_r2",
    "loo_r2",
    "BayesR2Result",
    "mad_sd",
    "binned_residuals",
    "binned_residuals_plot",
    "standardize",
    "invlogit",
    "retrodesign",
    "RetrodesignResult",
    "poststratify",
    "PoststratResult",
    "mcmc_summary",
    "mcmc_ess",
    "hpd_interval",
    "geweke_diag",
    "raftery_diag",
    "heidel_diag",
    "gelman_rubin",
    "MCMCDiagnostic",
    "boxcox",
    "BoxCoxResult",
    "shrinkage",
    "ShrinkageResult",
    "glmnet",
    "GlmnetResult",
    "SelectionResult",
    # Quantile Treatment Effects
    "qdid",
    "qte",
    "QTEResult",
    # Multiple Hypothesis Testing
    "romano_wolf",
    "westfall_young",
    "RomanoWolfResult",
    "adjust_pvalues",
    "bonferroni",
    "holm",
    "benjamini_hochberg",
    "sharpened_qvalues",
    "summary_index",
    "SummaryIndexResult",
    # AI / Agent Registry
    "list_functions",
    "support_tier",
    "decision_guide",
    "describe_function",
    "function_schema",
    "agent_schema",
    "route",
    "search_functions",
    "all_schemas",
    "agent_card",
    "agent_cards",
    "FailureMode",
    "STABILITY_TIERS",
    "VALIDATION_STATUSES",
    "render_agent_block",
    "render_agent_blocks",
    "ReproductionResult",
    "ReproductionStep",
    "ValidationReport",
    "coverage_matrix",
    "parity_gap_report",
    "reproduce_jss_tables",
    "validation_report",
    "ParityStatus",
    "parity_matrix",
    "parity_status",
    "parity_summary",
    "validation_scope",
    "ledger_plan",
    "ledger_seal",
    "ledger_verify",
    "ledger_summary",
    "ledger_record",
    "match_analyses",
    "AnalysisMatches",
    "replay_correction",
    "ReplayCorrection",
    "ValidationScope",
    "result_card",
    "ResultCard",
    "help",
    "HelpResult",
    # Data Generating Processes
    "dgp_did",
    "dgp_rd",
    "dgp_iv",
    "dgp_rct",
    "dgp_panel",
    "dgp_observational",
    "dgp_cluster_rct",
    "dgp_bunching",
    "dgp_synth",
    "dgp_bartik",
    # === NEW v0.6 ===
    # GLM & Discrete Choice (glm/logit/probit/cloglog already in regression block above)
    "mlogit",
    "ologit",
    "oprobit",
    "clogit",
    "mixlogit",
    "ivqreg",
    # Count Data (poisson/nbreg/xtnbreg/ppmlhdfe already in regression block above)
    "zip_model",
    "zinb",
    "hurdle",
    "dispersiontest",
    # Advanced IV
    "liml",
    "jive",
    "lasso_iv",
    "rlasso",
    "rlasso_effect",
    "rlasso_effects",
    "rlasso_iv",
    "rlassologit",
    "rlassologit_effect",
    "rlassologit_effects",
    "RlassoRegressor",
    "RlassoClassifier",
    "RlassologitClassifier",
    # High-dimensional FE (pyfixest backend, optional)
    "feols",
    "fepois",
    "feglm",
    "etable",
    # Survival
    "cox",
    "kaplan_meier",
    "survreg",
    "CoxResult",
    "KMResult",
    "logrank_test",
    "cuminc",
    "finegray",
    "CumIncResult",
    "FineGrayResult",
    "rmst",
    "RMSTResult",
    "stteffects",
    "snaft",
    "SNAFTResult",
    # Nonparametric
    "lpoly",
    "LPolyResult",
    "ctree",
    "CTreeResult",
    "kdensity",
    "KDensityResult",
    "histogram",
    "HistogramResult",
    "lprobust_at_point",
    "LProbustPoint",
    "lpbwselect_mse_dpi",
    "lpbwselect_mse_rot",
    "lpbwselect_imse_dpi",
    "lpbwselect_imse_rot",
    "lpbwselect_ce_rot",
    "lprobust",
    "LProbustResult",
    "mte",
    "MTEResult",
    "ivmte_bounds",
    "IVMTEBounds",
    # Time Series
    "var",
    "VARResult",
    "svar",
    "SVARResult",
    "granger_causality",
    "irf",
    "structural_break",
    "StructuralBreakResult",
    "cusum_test",
    "chow_test",
    "dm_test",
    "clark_west",
    "runtest",
    "acd",
    "ACDResult",
    "keenan_test",
    "tsay_test",
    "NonlinearityTestResult",
    "phillips_ouliaris",
    "PhillipsOuliarisResult",
    "RunsTestResult",
    "tssmooth",
    "TSSmoothResult",
    "bds",
    "rolling",
    # Experimental Design
    "randomize",
    "RandomizationResult",
    "balance_check",
    "BalanceResult",
    "attrition_test",
    "attrition_bounds",
    "AttritionResult",
    "optimal_design",
    "OptimalDesignResult",
    "switchback",
    "switchback_design",
    "bandit_allocate",
    "bandit_experiment",
    "contextual_bandit",
    "adaptive_inference",
    "BanditExperimentResult",
    "AdaptiveInferenceResult",
    "group_sequential",
    "GroupSequentialResult",
    "msprt",
    "msprt_lambda",
    "MSPRTResult",
    "cuped",
    "srm_test",
    "SRMResult",
    # Design of experiments (factorial, optimal, space-filling, sensitivity)
    "space_filling",
    "design_augment",
    "design_criteria",
    "DesignResult",
    "factorial_design",
    "design_aberration",
    "FactorialDesignResult",
    "factorial_effects",
    "FactorialEffectsResult",
    "factor_importance",
    "FactorImportanceResult",
    "mixture_design",
    "doe_optimal",
    "ModelDesignResult",
    "sobol_indices",
    "SobolResult",
    "morris_screening",
    "MorrisResult",
    "support_points",
    "SupportPointsResult",
    "split_data",
    "DataSplitResult",
    "sequential_design",
    "SequentialDesignResult",
    # Financial risk: VaR / ES, return distributions, extreme value theory
    "value_at_risk",
    "rolling_var",
    "var_backtest",
    "RollingVaRResult",
    "VaRBacktestResult",
    "sample_quantile",
    "fit_distribution",
    "hill",
    "gpd_fit",
    "gev_fit",
    "extremal_index",
    "RiskMeasureResult",
    "DistributionFitResult",
    "HillResult",
    "GPDFitResult",
    "GEVFitResult",
    "ExtremalIndexResult",
    # Missing Data
    "mice",
    "MICEResult",
    "mi_estimate",
    "mi_test",
    # Mendelian Randomization
    "mendelian_randomization",
    "MRResult",
    "mr_egger",
    "mr_ivw",
    "mr_median",
    # Multi-Cutoff / Geographic RD
    "rdmc",
    "rdmcplot",
    "rdms",
    "RDMultiResult",
    "multi_cutoff_rd",
    "geographic_rd",
    "boundary_rd",
    "multi_score_rd",
    # Continuous DID
    "continuous_did",
    # LP-DiD (Dube-Girardi-Jordà-Taylor 2023)
    "lp_did",
    # Heterogeneity-robust DDD (Olden-Møen 2022)
    "ddd_heterogeneous",
    # Time-varying covariates DiD (Caetano et al. 2022)
    "did_timevarying_covariates",
    # dCDH (2024) intertemporal event-study DiD (MVP — see RFC)
    "did_had",
    "twowayfeweights",
    "quasi_untreated_test",
    "yatchew_linearity_test",
    "did_multiplegt_dyn",
    # === v0.6 Round 2 ===
    "interactive_fe",
    "panel_unitroot",
    "PanelUnitRootResult",
    "unitroot",
    "UnitRootResult",
    "ardl",
    "ARDLResult",
    "corrgram",
    "prais",
    "cnsreg",
    "nls",
    "threshold",
    "mprobit",
    "series",
    "xthtaylor",
    "xtivreg",
    "xtpcse",
    "xtintreg",
    "xtregar",
    "mmqreg",
    "xttobit",
    "akm",
    "AKMResult",
    "leave_out_mean",
    "two_step_bootstrap",
    "model_average",
    "ModelAverageResult",
    "jackknife",
    "JackknifeResult",
    "pca",
    "PCAResult",
    "factor",
    "FactorResult",
    "kmeans",
    "KMeansResult",
    "hclust",
    "HClustResult",
    "discrim",
    "DiscrimResult",
    "lowess",
    "LowessResult",
    "pls",
    "PLSResult",
    "cv_error",
    "CVErrorResult",
    # Econometrica 94(5) round (2026-10-28)
    "recentered_iv",
    "spatial_treatment",
    "SpatialTreatmentResult",
    "eivreg",
    "simex",
    "noisy_covariates",
    "positive_correlation_test",
    "efc_welfare",
    "pooled_price_ratio",
    "PositiveCorrelationResult",
    "EFCWelfareResult",
    "PooledPriceRatioResult",
    "risk_class_selection",
    "RiskClassSelectionResult",
    "private_info_bound",
    "PrivateInfoBoundResult",
    "ddc",
    "dgp_ddc",
    "DDCResult",
    "semiparametric_bayes",
    "SemiparametricBayesResult",
    "varsoc",
    "vec",
    "VECResult",
    # forecasting toolkit
    "ets",
    "ETSResult",
    "simple_forecast",
    "SimpleForecastResult",
    "forecast_accuracy",
    "tscv",
    "TSCVResult",
    "stl",
    "classical_decompose",
    "DecompositionResult",
    "ljungbox",
    "ndiffs",
    "nsdiffs",
    "boxcox_lambda",
    "fourier_terms",
    "hierarchy",
    "Hierarchy",
    "reconcile",
    "ReconcileResult",
    "ts_features",
    "bootstrap_series",
    "bagged_forecast",
    "BaggedForecastResult",
    "seasonal_dummies",
    "engle_granger",
    "johansen",
    "CointegrationResult",
    "fracreg",
    "betareg",
    "biprobit",
    "etregress",
    "distributional_te",
    "DTEResult",
    # Structural Estimation
    "blp",
    "blp_instruments",
    "BLPResult",
    "choo_siow",
    "ChooSiowResult",
    "MatchingEquilibrium",
    "path_analysis",
    "PathAnalysisResult",
    # Production functions (proxy-variable estimators)
    "prod_fn",
    "olley_pakes",
    "opreg",
    "levinsohn_petrin",
    "levpet",
    "ackerberg_caves_frazer",
    "acf",
    "wooldridge_prod",
    "markup",
    "ProductionResult",
    # === Smart Workflow Engine ===
    "recommend",
    "RecommendationResult",
    "design_intake",
    "IntakeResult",
    "check_identification",
    "IdentificationReport",
    "DiagnosticFinding",
    "IdentificationError",
    "compare_estimators",
    "ComparisonResult",
    "cross_validate",
    "CrossValidationResult",
    "from_worldbank",
    "from_fred",
    "from_sdmx",
    "list_datasets",
    "load_dataset",
    "assumption_audit",
    "AssumptionResult",
    "audit",
    "bib_for",
    "methods_appendix",
    "bibtex",
    "brief",
    "detect_design",
    "examples",
    "preflight",
    "session",
    "reset_spec_counter",
    "silence",
    "sensitivity_dashboard",
    "SensitivityDashboard",
    "pub_ready",
    "PubReadyResult",
    "replicate",
    "list_replications",
    "verify",
    "verify_recommendation",
    "verify_benchmark",
    "recommend_benchmark",
    # === v0.6 Round 3 ===
    "truncreg",
    "tpoisson",
    "tnbreg",
    "hetregress",
    "hetprobit",
    "rreg",
    "mle",
    "fitstat",
    "sureg",
    "SURResult",
    "three_sls",
    "panel_logit",
    "panel_probit",
    "panel_fgls",
    "mixed",
    "MixedResult",
    "meglm",
    "melogit",
    "mepoisson",
    "menbreg",
    "megamma",
    "meologit",
    "meprobit",
    "mecloglog",
    "meoprobit",
    "xtpoisson",
    "MEGLMResult",
    "icc",
    "lrtest",
    "frontier",
    "xtfrontier",
    "FrontierResult",
    "metafrontier",
    "MetafrontierResult",
    "malmquist",
    "MalmquistResult",
    "translog_design",
    "zisf",
    "lcsf",
    "te_summary",
    "te_rank",
    "gmm",
    "smm",
    # ---- v0.9.3 __all__ completeness pass ----
    # Items below were imported at the top of the file but previously
    # missing from __all__, breaking `from statspai import *` and some
    # IDE autocompleters. Grouped by subsystem for readability.
    # Causal impact / mediation
    "impactplot",
    "mediate_sensitivity",
    # Synth suite
    "synthplot",
    "multi_outcome_synth",
    "scpi",
    "scest",
    "scdata",
    "discos",
    "discos_test",
    "discos_plot",
    "qqsynth",
    "stochastic_dominance",
    "synth_loo",
    "synth_time_placebo",
    "synth_donor_sensitivity",
    "synth_rmspe_filter",
    "synth_sensitivity",
    "synth_sensitivity_plot",
    "synth_power",
    "synth_mde",
    "synth_power_plot",
    "synth_compare",
    "synth_recommend",
    "SynthComparison",
    "synth_report",
    "synth_report_to_file",
    "synth_to_latex",
    "synth_to_markdown",
    "synth_to_excel",
    "german_reunification",
    "basque_terrorism",
    "california_tobacco",
    # Spatial
    "W",
    "moran",
    "moran_local",
    "moran_plot",
    "moran_residuals",
    "geary",
    "getis_ord_g",
    "getis_ord_local",
    "join_counts",
    "spatial_gini",
    "centrography",
    "quadrat_test",
    "ripley",
    "SpatialGiniResult",
    "CentrographyResult",
    "QuadratResult",
    "RipleyResult",
    "lisa_cluster_map",
    "lm_tests",
    "impacts",
    "line_length_in_polygon",
    "share_within_buffer",
    "distance_to_feature",
    "queen_weights",
    "rook_weights",
    "knn_weights",
    "distance_band",
    "kernel_weights",
    "block_weights",
    "gwr",
    "mgwr",
    "gwr_bandwidth",
    "sac",
    "sdem",
    "gns",
    "slx",
    "sar_gmm",
    "sarar_gmm",
    "sem_gmm",
    "spatial_panel",
    # RD
    "rd2d",
    "rd2d_bw",
    "rd2d_plot",
    "rdpower",
    "rdsampsi",
    "dgp_rd_2d",
    "dgp_rd_hte",
    "dgp_rd_kink",
    "dgp_rd_multi",
    "dgp_rdit",
    # Decomposition
    "decompose",
    "dfl_decompose",
    "machado_mata",
    "melly_decompose",
    "rifreg",
    "rif_decomposition",
    "ffl_decompose",
    "fairlie",
    "yun_nonlinear",
    "cfm_decompose",
    "bauer_sinning",
    "das_gupta",
    "gap_closing",
    "kitagawa_decompose",
    "source_decompose",
    "subgroup_decompose",
    "disparity_decompose",
    "disparity_panel",
    "mediation_decompose",
    "yu_elwert_decompose",
    "YuElwertResult",
    "diversity_index",
    "inequality_index",
    "shapley_inequality",
    "shapley_r2",
    "ShapleyR2Result",
    # Panel / DID extras
    "aggte",
    "cs_jackknife",
    "did_calibrated_simulation",
    "did_few_treated",
    "event_study_vcov",
    "uniform_bands",
    "influence_functions",
    "aggte_from_influence",
    "ggdid",
    "bjs_pretrend_joint",
    "cs_report",
    "CSReport",
    "local_projections",
    "LocalProjectionsResult",
    # Matching / survey / survival
    "cardinality_match",
    "CardinalityMatchResult",
    "optimal_match",
    "OptimalMatchResult",
    "full_match",
    "FullMatchResult",
    "linear_calibration",
    "rake",
    "aft",
    "cox_frailty",
    # Causal discovery (notears/NOTEARS/pc_algorithm/PCAlgorithm already listed above)
    "lingam",
    "LiNGAMResult",
    "ges",
    "GESResult",
    "fci",
    "FCIResult",
    # Time series
    "arima",
    "arma_acf",
    "arma_roots",
    "arma_to_ar",
    "arma_to_ma",
    "ARIMAResult",
    "bvar",
    "dlm",
    "DLMResult",
    "beveridge_nelson",
    "BeveridgeNelsonResult",
    "johansen_lrtest",
    "JohansenLRTest",
    "lrvar",
    "LongRunVariance",
    "periodogram",
    "SpectrumResult",
    "ar_yw",
    "arfima",
    "cross_spectrum",
    "gph",
    "ucm",
    "cumulative_periodogram_test",
    "CumulativePeriodogramResult",
    "tsfilter",
    "FilterResult",
    "xcorr",
    "CrossCorrelogram",
    "zivot_andrews",
    "ZivotAndrewsResult",
    "kalman_filter",
    "KalmanResult",
    "statespace",
    "StateSpaceResult",
    "tvp_var",
    "TVPVARResult",
    "gw_test",
    "fluctuation_test",
    "midas",
    "midas_lags",
    "MIDASResult",
    "panel_var",
    "PanelVARResult",
    "tvar",
    "TVARResult",
    "mswitch",
    "MarkovSwitchingResult",
    "tvp_var_sv",
    "TVPVARSVResult",
    "arma_spectrum",
    "eacf",
    "EACFResult",
    "boxcox_ar",
    "BoxCoxARResult",
    "HuberLocationResult",
    "PSBlocksResult",
    "PSSelectResult",
    "bayes_custom",
    "conjugate_mvreg",
    "ConjugateMVRegResult",
    "dirichlet_multinomial",
    "DirichletMultinomialResult",
    "dirichlet_mle",
    "DirichletMLEResult",
    "check_zeroinflation",
    "corr2data",
    "huber_location",
    "march_test",
    "match_distance",
    "mq",
    "pcorr",
    "power_onecorrelation",
    "ps_blocks",
    "ps_select",
    "random_sample",
    "read_gal",
    "read_gwt",
    "spatial_correlogram",
    "var_autocov",
    "mswitch_lrtest",
    "MarkovSwitchingLRTest",
    "BVARResult",
    "garch",
    "GARCHResult",
    # Datasets
    "cps_wage",
    "mincer_wage_panel",
    "chilean_households",
    # IV frontier (v1.1)
    "kernel_iv",
    "zero_first_stage",
    "ZeroFirstStageResult",
    "expected_instrument",
    "ExpectedInstrumentResult",
    "KernelIVResult",
    "continuous_iv_late",
    "ContinuousLATEResult",
    "iv_diag",
    "iv_compare",
    "IVDiagResult",
    "c_statistic",
    "CStatisticResult",
    "iv_redundancy",
    "IVRedundancyResult",
    "pagan_hall",
    "PaganHallResult",
    "cumby_huizinga",
    "CumbyHuizingaResult",
    # Recommendations metadata
    "available_methods",
    # === Article-facing aliases (blog API sugar) ===
    "rdd",
    "frontdoor",
    "xlearner",
    "conformal_ite",
    "psm",
    "partial_identification",
    "anderson_rubin_ci",
    "conditional_lr_ci",
    "tF_adjustment",
    # === Auto-race estimators ===
    "auto_did",
    "AutoDIDResult",
    "auto_iv",
    "AutoIVResult",
    # === Namespace-collision fixes + kwarg-alignment wrappers ===
    # These names shadow earlier bindings (submodules / functions with
    # mismatched kwargs) — see the `# Late-bind shadowing` block below.
    "matrix_completion",
    "causal_discovery",
    "mediation",
    "evalue_rr",
    # === v0.9.16 breadth-expansion API (Sprint 1-6) ===
    "ipcw",
    "IPCWResult",
    "icp",
    "nonlinear_icp",
    "ICPResult",
    "ida",
    "IDAResult",
    "identify",
    "IdentificationResult",
    "do_rule1",
    "do_rule2",
    "do_rule3",
    "do_calculus_apply",
    "RuleCheck",
    "swig",
    "SWIGGraph",
    "SCM",
    "cevae",
    "CEVAE",
    "CEVAEResult",
    "TargetTrialProtocol",
    "TargetTrialResult",
    "CloneCensorWeightResult",
    "target_trial_protocol",
    "target_trial_emulate",
    "target_trial_report",
    "clone_censor_weight",
    "immortal_time_check",
    "tte",
    "TransportWeightResult",
    "TransportIdentificationResult",
    "transport_generalize",
    "transport_weights_fn",
    "identify_transport",
    "OPEResult",
    "gformula_ice_fn",
    "ICEResult",
    "gformula_mc",
    "MCGFormulaResult",
    "gformula_survival",
    "GFormulaSurvivalResult",
    # v0.9.17 additions (epi primitives)
    "epi",
    "odds_ratio",
    "relative_risk",
    "risk_difference",
    "attributable_risk",
    "incidence_rate_ratio",
    "number_needed_to_treat",
    "prevalence_ratio",
    "mantel_haenszel",
    "breslow_day_test",
    "direct_standardize",
    "indirect_standardize",
    "bradford_hill",
    # v0.9.17 additions (epi clinical diagnostics)
    "diagnostic_test",
    "sensitivity_specificity",
    "roc_curve",
    "auc",
    "ndcg",
    "cohen_kappa",
    "DiagnosticTestResult",
    "ROCResult",
    "KappaResult",
    "krippendorff_alpha",
    "KrippendorffAlphaResult",
    # v0.9.17 additions (MR full suite)
    "mr",
    "mendelian",
    "mr_heterogeneity",
    "mr_pleiotropy_egger",
    "mr_leave_one_out",
    "mr_steiger",
    "mr_presso",
    "mr_radial",
    "HeterogeneityResult",
    "PleiotropyResult",
    "LeaveOneOutResult",
    "SteigerResult",
    "MRPressoResult",
    "RadialResult",
    # v0.9.17 additions (MR deepening)
    "mr_mode",
    "mr_f_statistic",
    "mr_funnel_plot",
    "mr_scatter_plot",
    "ModeBasedResult",
    "FStatisticResult",
    # v0.9.17 additions (longitudinal unified)
    "longitudinal",
    "longitudinal_analyze",
    "longitudinal_contrast",
    "regime",
    "always_treat",
    "never_treat",
    "LongitudinalResult",
    "Regime",
    # v0.9.17 additions (causal-question DSL + pre-registration)
    "question",
    "causal_question",
    "CausalQuestion",
    "IdentificationPlan",
    "EstimationResult",
    "preregister",
    "load_preregister",
    "paper",
    # v0.9.17 additions (unified sensitivity; SensitivityDashboard already exported)
    "unified_sensitivity",
    # v0.9.17 additions (DAG UX)
    "dag_recommend_estimator",
    # v1.0 — bridging theorems
    "bridge",
    "BridgeResult",
    # v1.0 — DiD frontiers (scaffolded)
    "did_bcf",
    "did_forest",
    "DIDForestResult",
    "cohort_anchored_event_study",
    "design_robust_event_study",
    "did_misclassified",
    # v1.0 — conformal frontiers
    "conformal_debiased_ml",
    "DebiasedConformalResult",
    "conformal_density_ite",
    "ConformalDensityResult",
    "conformal_fair_ite",
    "FairConformalResult",
    "conformal_ite_multidp",
    "MultiDPConformalResult",
    # v1.0 — proximal frontiers
    "fortified_pci",
    "bidirectional_pci",
    "pci_mtp",
    "select_pci_proxies",
    "ProxyScoreResult",
    # v1.0 — QTE / RD frontiers
    "beyond_average_late",
    "panel_qtet",
    "BeyondAverageResult",
    "qte_hd_panel",
    "HDPanelQTEResult",
    "rd_distribution",
    "DistRDResult",
    "rd_interference",
    "RDInterferenceResult",
    "rd_multi_score",
    "MultiScoreRDResult",
    # v1.0 — time-series causal discovery
    "pcmci",
    "PCMCIResult",
    "lpcmci",
    "LPCMCIResult",
    "dynotears",
    "DYNOTEARSResult",
    "partial_corr_pvalue",
    # v1.0 — LTMLE survival + BCF longitudinal
    "ltmle_survival",
    "LTMLESurvivalResult",
    # v1.0 — sequential SDID
    "sequential_sdid",
    "SequentialSDIDResult",
    "synth_survival",
    "SyntheticSurvivalResult",
    # v1.0 — ML bounds
    "ml_bounds",
    # v1.0 — TARGET Statement 2025
    "target_trial_checklist",
    # v1.0 — frontier sensitivity
    "copula_sensitivity",
    "survival_sensitivity",
    "calibrate_confounding_strength",
    "FrontierSensitivityResult",
    # === v0.10 / v1.0 frontier additions (most are already exported above) ===
    # Distributional / panel QTE — only the new dist_iv/DistIVResult here
    "dist_iv",
    "DistIVResult",
    # RDD frontier — only the new rd_bayes_hte / rd_distributional_design here
    "rd_bayes_hte",
    "BayesRDHTEResult",
    "rd_distributional_design",
    "DDDResult",
    # v1.15 RDD polish (recent literature)
    "rd_flex",
    "rd_bias_aware_fuzzy",
    "rd_discrete",
    "rd_dashboard",
    "rd_compare",
    "rd_robustness_table",
    # Causal × LLM
    "llm_dag_propose",
    "LLMDAGProposal",
    "llm_unobserved_confounders",
    "UnobservedConfounderProposal",
    "llm_sensitivity_priors",
    "SensitivityPriorProposal",
    "llm_dag_constrained",
    "llm_dag_validate",
    "LLMConstrainedDAGResult",
    "DAGValidationResult",
    # Causal × Text (P1-B v1.6 experimental)
    "text_treatment_effect",
    "TextTreatmentResult",
    "llm_annotator_correct",
    "LLMAnnotatorResult",
    "llm_code_responses",
    "LLMCodingResult",
    "LLMClientRequired",
    # Causal RL
    "causal_dqn",
    "CausalDQNResult",
    "causal_rl_benchmark",
    "BanditBenchmarkResult",
    "offline_safe_policy",
    "OfflineSafeResult",
    "structural_mdp",
    # Cluster RCT × interference
    "cluster_matched_pair",
    "MatchedPairResult",
    "cluster_cross_interference",
    "CrossClusterRCTResult",
    "cluster_staggered_rollout",
    "StaggeredClusterRCTResult",
    "dnc_gnn_did",
    "DNCGNNDiDResult",
    # Meta-learner frontier
    "focal_cate",
    "FunctionalCATEResult",
    "cluster_cate",
    "ClusterCATEResult",
    # v1.13 backbone-agnostic CATE evaluation (RATE / AUTOC / Qini)
    "cate_eval",
    "CATEEvalResult",
    "cate_gain_curve",
    "CATEGainCurveResult",
    # Bunching frontier
    "general_bunching",
    "GeneralBunchingResult",
    "kink_unified",
    "KinkUnifiedResult",
    # v1.6 MR frontier: sample-overlap / clusters / profile-LL / cML / RAPS
    "mr_lap",
    "mr_clust",
    "grapple",
    "mr_cml",
    "mr_raps",
    "MRLapResult",
    "MRClustResult",
    "GrappleResult",
    "MRcMLResult",
    "MRRapsResult",
    # v1.5 unified family dispatchers (mr already exported above as the dispatcher)
    "mr_available_methods",
    "conformal",
    "conformal_available_kinds",
    "interference",
    "interference_available_designs",
    # Social network analysis (sp.network)
    "network_graph",
    "Graph",
    "network_summary",
    "NetworkSummaryResult",
    "transitivity",
    "clustering",
    "reciprocity",
    "assortativity",
    "network_components",
    "ComponentsResult",
    "centrality",
    "CentralityResult",
    "degree_centrality",
    "closeness_centrality",
    "betweenness_centrality",
    "eigenvector_centrality",
    "katz_centrality",
    "pagerank",
    "bonacich_power",
    "hits",
    "community_detection",
    "CommunityResult",
    "network_modularity",
    "netlm",
    "netlogit",
    "QAPResult",
    "dyadic_regression",
    "DyadicRegressionResult",
    "ergm",
    "ERGMResult",
    "karate_club",
    "florentine_families",
    "network_plot",
    # v1.5 registry coverage fixes for previously-exposed-but-unregistered
    # single-family functions (now reachable via sp.describe_function too)
    "network_exposure",
    "NetworkExposureResult",
    "interference_test",
    "InterferenceTestResult",
    "peer_effects",
    "PeerEffectsResult",
    "weighted_conformal_prediction",
    "conformal_regression",
    "conformal_counterfactual",
    "ConformalCounterfactualResult",
    "conformal_ite_interval",
    "ConformalITEResult",
    # Registry/API surface consistency guards
    "mr_mediation",
    "orthogonal_to_bias",
    "surrogate_index",
    "synthesise_evidence",
    # ---- __all__ / registry drift repair (agent-native discoverability) ----
    # These estimators + their result objects were eagerly imported into the
    # ``statspai`` namespace (so ``sp.xxx`` already worked) but were absent
    # from ``__all__``.  The auto-registration pass in ``registry.py`` walks
    # ``__all__``, so every name below was invisible to ``sp.list_functions``,
    # ``sp.describe_function`` and ``sp.function_schema`` — a direct violation
    # of the agent-native design contract ("help tools must resolve for every
    # public symbol").  All run cleanly and build valid schemas; listing them
    # here closes the drift and makes ``from statspai import *`` complete.
    # Lazily exported but absent from __all__ until 1.31 (so invisible to
    # sp.list_functions); tests/test_lazy_exports_in_all.py now forbids this.
    "ALearningResult",
    "AssimilationResult",
    "BalkePearlResult",
    "BayesianDMLResult",
    "CFPolicyResult",
    "CausalBanditResult",
    "CausalMASResult",
    "CausalPolicyForestResult",
    "ConcordanceResult",
    "ContinuousConformalResult",
    "EvidenceSynthesisResult",
    "EvidenceWithoutInjusticeResult",
    "FairnessAudit",
    "FairnessResult",
    "GNNCausalResult",
    "InterferenceConformalResult",
    "MLBoundsResult",
    "MRBMAResult",
    "MVMRResult",
    "MediationMRResult",
    "QLearningResult",
    "SNMMResult",
    "SharpOPEResult",
    "StructuralMDPResult",
    "a_learning",
    "anthropic_client",
    "assimilative_causal",
    "balke_pearl",
    "bayes_dml",
    "causal_bandit",
    "causal_kalman",
    "causal_mas",
    "causal_policy_forest",
    "conformal_continuous",
    "conformal_interference",
    "counterfactual_fairness",
    "counterfactual_policy_optimization",
    "demographic_parity",
    "echo_client",
    "equalized_odds",
    "evidence_without_injustice",
    "fairness_audit",
    "gnn_causal",
    "heterogeneity_of_effect",
    "long_term_from_short",
    "mr_bma",
    "mr_multivariable",
    "openai_client",
    "particle_filter",
    "proximal_surrogate_index",
    "q_learning",
    "rwd_rct_concordance",
    "sharp_ope_unobserved",
    "mdp_policy_value",
    "MDPPolicyValueResult",
    "marginal_policy_effect",
    "MarginalPolicyEffectResult",
    "snmm",
    # GRF family: these were reachable as sp.<name> through _register_lazy
    # but absent from __all__, so sp.list_functions() never saw them.
    "iv_forest",
    "instrumental_forest",
    "IVForestResult",
    "multi_arm_forest",
    "MultiArmForestResult",
    "lm_forest",
    "LMForestResult",
    "regression_forest",
    "multi_regression_forest",
    "probability_forest",
    "quantile_forest",
    "PredictionForest",
    "survival_forest",
    "SurvivalForestResult",
    "causal_survival_forest",
    "causal_survival",
    "CausalSurvivalForestResult",
    "variable_importance",
    "best_linear_projection",
    "get_scores",
    # BCF extensions
    "bcf_factor_exposure",
    "bcf_longitudinal",
    "bcf_ordinal",
    "BCFFactorExposureResult",
    "BCFLongResult",
    "BCFOrdinalResult",
    # Proximal / negative-control identification
    "double_negative_control",
    "negative_control_exposure",
    "negative_control_outcome",
    "proximal_regression",
    "NegativeControlResult",
    "ProximalRegResult",
    # Off-policy evaluation estimators
    "direct_method",
    "doubly_robust",
    "ips",
    "snips",
    # Mediation
    "mediate_paths",
    "four_way_decomposition",
    "FourWayResult",
    "iv_mediate",
    "IVMediateResult",
    # Interrupted time series
    "its",
    "ITSResult",
    # Longitudinal TMLE
    "ltmle",
    "ltmle_msm",
    "lmtp",
    "LTMLEResult",
    "LTMLEMSMResult",
    # DiD-family extras
    "harvest_did",
    "overlap_weighted_did",
    "HarvestDIDResult",
    # Spillover / network heterogeneity
    "inward_outward_spillover",
    "network_hte",
    "InwardOutwardResult",
    "NetworkHTEResult",
    # Shift-share (Bartik) political-economy designs
    "shift_share_political",
    "shift_share_political_panel",
    "ShiftSharePoliticalResult",
    "ShiftSharePoliticalPanelResult",
    # Dose-response (neural)
    "scigan",
    "vcnet",
    "VCNetResult",
    # DAG / LLM-causal helpers
    "llm_dag",
    "llm_causal_assess",
    "LLMDAGResult",
    "LLMCausalAssessResult",
    # Workflow / design helpers
    # NB: ``causal`` is intentionally *not* listed — the bare name collides
    # with the ``causal`` category and the ``statspai.causal`` submodule, so
    # registering it as a function would shadow ``sp.help("causal")``'s
    # category listing.  The workflow stays reachable as ``sp.causal(...)``.
    "dl_propensity_score",
    "synth_experimental_design",
    "pairwise_causal_benchmark",
    "CausalWorkflow",
    "SynthExperimentalDesignResult",
    "PairwiseBenchmarkResult",
    "PaperDraft",
    # Rosenbaum sensitivity bounds
    "rosenbaum_bounds",
    "rosenbaum_gamma",
    "RosenbaumResult",
    # Sensitivity analysis for block designs and strata; design of matched
    # samples (Rosenbaum, Introduction to the Theory of Observational Studies)
    "weighted_rank",
    "weighted_rank_power",
    "WeightedRankResult",
    "WeightedRankPowerResult",
    "rosenbaum_stratified",
    "mhbounds",
    "noether_test",
    "evidence_factors",
    "truncated_product",
    "amplify",
    "SensitivityTestResult",
    "EvidenceFactorsResult",
    "two_criteria_match",
    "tighten_blocks",
    "TwoCriteriaMatchResult",
    "balance_vs_randomization",
    "BalanceRandomizationResult",
]


def _dedupe_public_exports(names):
    """Preserve the first occurrence of each public export name.

    ``__all__`` is also the seed for parts of the registry/help surface;
    duplicate names create avoidable drift in docs and tooling while
    adding no value at runtime.
    """
    seen = set()
    out = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


# In-place dedup: keep ``__all__`` bound to the literal list above so static
# analysers (pyflakes/flake8 F401) can still see the export set. Rebinding it to
# a function-call result made pyflakes treat ``__all__`` as dynamic and wrongly
# flag ~747 re-exported names as unused imports.
__all__[:] = _dedupe_public_exports(__all__)
del _dedupe_public_exports


# ---------------------------------------------------------------------
# Late-bind shadowing
# ---------------------------------------------------------------------
# `sp.matrix_completion`, `sp.causal_discovery`, `sp.mediation` are
# bound to submodules earlier in this file; `sp.policy_tree` and
# `sp.dml` are bound to functions with different kwargs than the blog
# post advertises.  Importing the article-facing wrappers HERE (after
# all earlier bindings) is what actually makes `sp.mediation(df, ...)`
# callable, and what normalises policy_tree's `depth=` / dml's
# `model_y=` kwargs.  Same trick the package already uses on L127-129
# to re-bind `sp.iv` to the submodule.
# ---------------------------------------------------------------------
from ._article_aliases import (  # noqa: E402,F811
    causal_discovery,
    dml,
    matrix_completion,
    mediation,
    policy_tree,
)

# ---------------------------------------------------------------------
# Lazy submodule registry (Step 1 — cold-start budget)
# ---------------------------------------------------------------------
# Heavy / niche subtrees that ~99% of sessions never touch but whose eager
# import inflated ``import statspai`` cold start to ~1.8 s.  Listing them
# here defers the actual ``import .X`` until ``sp.<name>`` is first
# accessed; afterwards the result is cached in ``globals()`` so the
# ``__getattr__`` hop only happens once per name.
#
# - ``_LAZY_SUBMODULES`` — public name → dotted submodule path; access
#   returns the module object so ``sp.fairness.demographic_parity``-style
#   namespacing keeps working.  Aliases (e.g. ``sp.tte`` for
#   ``target_trial``) are expressed by mapping two public names to the
#   same path.
# - ``_LAZY_ATTRS`` — public leaf name → (submodule path, source attr).
#   ``source_attr`` may differ from public name to express
#   ``from .X import name as alias`` import aliasing.
#
# ``from statspai import *`` still triggers every lazy import via
# ``__all__`` iteration — intentional; the lazy path only buys back cold
# import time for the dominant ``import statspai as sp`` flow.
#
# **PEP 562 collision rule.**  When a public function and its parent
# submodule share a name (``proximal`` / ``principal_strat`` / ``bartik``
# / ``bridge`` / ``causal_impact`` / ``bcf`` / ``bunching`` / ``deepiv``
# / ``dose_response`` / ``frontier`` / ``interference`` / ``msm`` /
# ``multi_treatment`` / ``tmle``), Python's import machinery insists on
# attaching ``statspai.X = <submodule>`` whenever any code path runs
# ``from statspai.X import Y`` (very common in tests).  ``__getattr__``
# can re-bind ``sp.X`` once, but the next ``from-import`` attaches the
# module again — defeating the rebind.  These 14 names are therefore
# imported eagerly above so the standard ``from .X import X`` rebinding
# happens at module load and survives subsequent ``from statspai.X
# import …`` calls.  Do **not** move them into the lazy table without
# also resolving the collision (e.g. by renaming the function).
# ---------------------------------------------------------------------
_LAZY_SUBMODULES: dict = {
    # name on sp -> dotted submodule path (relative to statspai)
    "bayes": "bayes",
    "neural_causal": "neural_causal",
    "causal_text": "causal_text",
    "causal_rl": "causal_rl",
    "fairness": "fairness",
    "assimilation": "assimilation",
    "surrogate": "surrogate",
    "bounds": "bounds",
    "dtr": "dtr",
    "spatial": "spatial",
    "forest": "forest",
    "conformal_causal": "conformal_causal",
    "ope": "ope",
    "censoring": "censoring",
    "epi": "epi",
    "longitudinal": "longitudinal",
    "gformula": "gformula",
    "target_trial": "target_trial",
    "tte": "target_trial",  # short alias
    "transport": "transport",
    "mendelian": "mendelian",
    "experimental": "experimental",
    "doe": "doe",
    "risk": "risk",
    "imputation": "imputation",
    "survey": "survey",
    "survival": "survival",
    "nonparametric": "nonparametric",
    "multilevel": "multilevel",
    "structural": "structural",
    "causal_llm": "causal_llm",
    "mht": "mht",
    "robustness": "robustness",
}


def _register_lazy(modname, *names):
    """Register leaf names exported from a lazy submodule.

    Each ``names`` item is either a bare string (public name == source
    attr) or a ``(public_name, source_attr)`` tuple to express
    ``from .X import attr as public_name`` aliasing.  All entries land
    in ``_LAZY_ATTRS`` keyed by public name.
    """
    for item in names:
        if isinstance(item, str):
            _LAZY_ATTRS[item] = (modname, item)
        else:
            public, source = item
            _LAZY_ATTRS[public] = (modname, source)


_LAZY_ATTRS: dict = {}

# Stata / R migration on-ramps (and their coverage matrix). Lazily exposed so a
# Python user can call ``sp.from_stata(...)`` / ``sp.from_r(...)`` directly,
# mirroring the MCP translator tools. Bound to the leaf modules (not the
# ``agent._translation`` package facade) so resolution is robust to changes in
# the package ``__init__`` re-exports.
# ``sp.ets`` compiles its recursions with numba; bound to the leaf module so
# that ``import statspai`` does not import numba.
_register_lazy("timeseries._ets", "ets", "ETSResult")
_register_lazy("timeseries._tvp_var_sv", "tvp_var_sv", "TVPVARSVResult")
_register_lazy("timeseries._arma_utils", "arma_spectrum")
_register_lazy("timeseries.eacf", "eacf", "EACFResult")
_register_lazy("timeseries.boxcox_ar", "boxcox_ar", "BoxCoxARResult")
_register_lazy("inference.huber_location", "huber_location", "HuberLocationResult")
# Design-based recentred formula instruments (Borusyak-Hull 2023).
_register_lazy(
    "iv.expected_instrument", "expected_instrument", "ExpectedInstrumentResult"
)
_register_lazy("agent._translation._stata", "from_stata")
_register_lazy("agent._translation._stata_run", "stata")
_register_lazy("agent._translation._r", "from_r")
_register_lazy("agent._translation._coverage", "translation_coverage")
# Replays of an analysis: same or not, and the corrected p-value.
_register_lazy("replay.matching", "match_analyses", "AnalysisMatches")
_register_lazy("replay.correction", "replay_correction", "ReplayCorrection")
# ``sp.doctor()``: which StatsPAI / Python / backends (stdlib only, but kept
# off the cold-import path because it is a diagnostic).
_register_lazy("_doctor", "doctor")
_register_lazy("regression.cnsreg", "cnsreg")
_register_lazy("regression.nls", "nls")
_register_lazy("regression.threshold", "threshold")
_register_lazy("regression.mprobit", "mprobit")
_register_lazy("regression._zero_inflation_check", "check_zeroinflation")
_register_lazy("nonparametric.series", "series")
_register_lazy("panel.hausman_taylor", "xthtaylor")
_register_lazy("panel.xtivreg", "xtivreg")
_register_lazy("panel.xtpcse", "xtpcse")
_register_lazy("panel.xtintreg", "xtintreg")
_register_lazy("panel.xtregar", "xtregar")
_register_lazy("panel.mmqreg", "mmqreg")
# AKM worker-firm effects (KSS leave-out variances), peer leave-out means and
# the two-step generated-regressor bootstrap (AER 116(10) batch, 2026-10).
_register_lazy("panel.akm", "akm", "AKMResult")
_register_lazy("panel.leave_out", "leave_out_mean")
_register_lazy("inference.two_step_bootstrap", "two_step_bootstrap")
_register_lazy("panel.xtintreg", "xttobit")
_register_lazy("regression.model_average", "model_average", "ModelAverageResult")
_register_lazy("inference._jackknife_general", "jackknife", "JackknifeResult")
_register_lazy("inference.jarque_bera", "jarque_bera", "JarqueBeraResult")
_register_lazy("nonparametric.histogram", "histogram", "HistogramResult")
# ivreg2-family specification tests after 2SLS (orthog / redundant /
# ivhettest / actest).
_register_lazy("iv.spec_tests", "c_statistic", "CStatisticResult")
_register_lazy("iv.spec_tests", "iv_redundancy", "IVRedundancyResult")
_register_lazy("iv.residual_tests", "pagan_hall", "PaganHallResult")
_register_lazy("iv.residual_tests", "cumby_huizinga", "CumbyHuizingaResult")
_register_lazy("multivariate.pca", "pca", "PCAResult")
_register_lazy("multivariate.factor", "factor", "FactorResult")
_register_lazy("multivariate.cluster", "kmeans", "KMeansResult")
_register_lazy("multivariate.cluster", "hclust", "HClustResult")
_register_lazy("multivariate.discriminant", "discrim", "DiscrimResult")
_register_lazy("nonparametric.lowess", "lowess", "LowessResult")
# Econometrica 94(5) round (2026-10-28): design-based exposure, measurement
# error, adverse selection, dynamic discrete choice, semiparametric Bayes.
_register_lazy("iv.recentered", "recentered_iv")
_register_lazy("iv.mte", "mte", "MTEResult")
_register_lazy("nonparametric.lprobust_grid", "lprobust", "LProbustResult")
_register_lazy("iv.ivmte_lp", "ivmte_bounds", "IVMTEBounds")
_register_lazy("spatial.treatments", "spatial_treatment", "SpatialTreatmentResult")
_register_lazy("spatial.weights.io", "read_gal", "read_gwt")
_register_lazy("spatial.esda.correlogram", "spatial_correlogram")
_register_lazy("measurement_error.eivreg", "eivreg")
_register_lazy("measurement_error.simex", "simex")
_register_lazy("measurement_error.noisy_covariates", "noisy_covariates")
_register_lazy("adverse_selection.tests", "positive_correlation_test", "efc_welfare")
_register_lazy(
    "adverse_selection._results",
    "PositiveCorrelationResult",
    "EFCWelfareResult",
    "PooledPriceRatioResult",
    "RiskClassSelectionResult",
    "PrivateInfoBoundResult",
)
_register_lazy("adverse_selection.unraveling", "pooled_price_ratio")
_register_lazy("adverse_selection.risk_class", "risk_class_selection")
_register_lazy("adverse_selection.elicitation", "private_info_bound")
_register_lazy("structural.ddc", "ddc", "dgp_ddc", "DDCResult")
_register_lazy(
    "mcmc.semiparametric", "semiparametric_bayes", "SemiparametricBayesResult"
)
_register_lazy(
    "plots.interactive",
    "interactive",
    "get_code",
)
_register_lazy("plots._legend_sync", "refresh_legend")
# Session spec-search counter (core/_spec_counter.py): public reset.
_register_lazy("core._spec_counter", "reset_spec_counter")
_register_lazy("core._silence", "silence")
_register_lazy(
    "geolift",
    "geolift",
)
_register_lazy(
    "bayes",
    "bayes_did",
    "bayes_rd",
    "bayes_its",
    "bayes_synth",
    "bayes_iv",
    "bayes_fuzzy_rd",
    "bayes_hte_iv",
    "bayes_mte",
    "bayes_dml",
    "BayesianDMLResult",
    "BayesianCausalResult",
    "BayesianDIDResult",
    "BayesianHTEIVResult",
    "BayesianIVResult",
    "BayesianMTEResult",
    "policy_weight_ate",
    "policy_weight_subsidy",
    "policy_weight_prte",
    "policy_weight_marginal",
    "policy_weight_observed_prte",
)
_register_lazy(
    "neural_causal.models",
    "tarnet",
    "cfrnet",
    "dragonnet",
    "TARNet",
    "CFRNet",
    "DragonNet",
)
_register_lazy(
    "neural_causal.gnn_causal",
    "gnn_causal",
    "GNNCausalResult",
)
_register_lazy(
    "neural_causal.exports",
    "neural_effects_frame",
    "neural_summary_frame",
    "neural_training_frame",
    "neural_causal_to_markdown",
    "neural_causal_to_html",
    "neural_causal_to_excel",
)
_register_lazy(
    "neural_causal.plots",
    "neural_causal_plot",
)
_register_lazy(
    "neural_causal.cevae",
    "cevae",
    "CEVAE",
    "CEVAEResult",
)
_register_lazy(
    "causal_text",
    "text_treatment_effect",
    "TextTreatmentResult",
    "llm_annotator_correct",
    "LLMAnnotatorResult",
    "llm_code_responses",
    "LLMCodingResult",
    "LLMClientRequired",
)
_register_lazy(
    "causal_rl",
    "causal_dqn",
    "CausalDQNResult",
    "causal_rl_benchmark",
    "BanditBenchmarkResult",
    "offline_safe_policy",
    "OfflineSafeResult",
    "causal_bandit",
    "counterfactual_policy_optimization",
    "structural_mdp",
    "CausalBanditResult",
    "CFPolicyResult",
    "StructuralMDPResult",
)
_register_lazy(
    "fairness",
    "counterfactual_fairness",
    "orthogonal_to_bias",
    "demographic_parity",
    "equalized_odds",
    "fairness_audit",
    "FairnessResult",
    "FairnessAudit",
    "evidence_without_injustice",
    "EvidenceWithoutInjusticeResult",
)
_register_lazy(
    "assimilation",
    "assimilative_causal",
    "causal_kalman",
    "particle_filter",
    "AssimilationResult",
)
# The three causal_llm SDK-adapter factories are advertised in the registry
# (sp.list_functions), so honor design principle #1 and make them reachable
# as sp.<name> — not only sp.causal_llm.<name>. An agent iterating the
# registry and calling getattr(sp, name) previously crashed on these four.
_register_lazy(
    "causal_llm",
    "openai_client",
    "anthropic_client",
    "echo_client",
)
_register_lazy(
    "surrogate",
    "surrogate_index",
    "long_term_from_short",
    "proximal_surrogate_index",
)
_register_lazy(
    "bounds",
    "lee_bounds",
    "manski_bounds",
    "BoundsResult",
    "horowitz_manski",
    "iv_bounds",
    "oster_delta",
    "selection_bounds",
    "breakdown_frontier",
    "balke_pearl",
    "BalkePearlResult",
    "ml_bounds",
    "MLBoundsResult",
)
_register_lazy(
    "dtr",
    "g_estimation",
    "GEstimation",
    "q_learning",
    "QLearningResult",
    "a_learning",
    "ALearningResult",
    "snmm",
    "SNMMResult",
)
_register_lazy(
    "spatial",
    "sar",
    "sem",
    "sdm",
    "slx",
    "sac",
    "sdem",
    "gns",
    "SpatialModel",
    "sar_gmm",
    "sem_gmm",
    "sarar_gmm",
    "gwr",
    "mgwr",
    "gwr_bandwidth",
    "spatial_panel",
    "W",
    "queen_weights",
    "rook_weights",
    "knn_weights",
    "distance_band",
    "kernel_weights",
    "block_weights",
    "moran",
    "moran_local",
    "geary",
    "getis_ord_g",
    "getis_ord_local",
    "join_counts",
    "moran_plot",
    "lisa_cluster_map",
    "lm_tests",
    "moran_residuals",
    "impacts",
    "spatial_did",
    "SpatialDiDResult",
    "spatial_iv",
    "SpatialIVResult",
    "line_length_in_polygon",
    "share_within_buffer",
    "distance_to_feature",
    "spatial_gini",
    "SpatialGiniResult",
    "centrography",
    "quadrat_test",
    "ripley",
    "CentrographyResult",
    "QuadratResult",
    "RipleyResult",
)
_register_lazy(
    "forest.causal_forest",
    "CausalForest",
    "causal_forest",
)
_register_lazy("forest.tuning", "tune_causal_forest")
_register_lazy(
    "forest.forest_heterogeneity",
    "forest_group_effects",
    "forest_support",
    "cate_pretrend_test",
    "rate_split",
    "forest_policy_tree",
)
_register_lazy(
    "forest.forest_inference",
    "calibrate_cate",
    "calibration_test",
    ("test_calibration", "calibration_test"),
    "grf_calibration",
    "rate",
    "honest_variance",
    "average_treatment_effect",
    "forest_diagnostics",
)
_register_lazy(
    "forest.multi_arm_forest",
    "multi_arm_forest",
    "MultiArmForestResult",
)
_register_lazy(
    "forest.iv_forest",
    "iv_forest",
    "instrumental_forest",
    "IVForestResult",
)
_register_lazy(
    "forest.lm_forest",
    "lm_forest",
    "LMForestResult",
)
_register_lazy(
    "forest.regression_forests",
    "regression_forest",
    "multi_regression_forest",
    "probability_forest",
    "quantile_forest",
    "PredictionForest",
)
_register_lazy(
    "forest.survival_forest",
    "survival_forest",
    "SurvivalForestResult",
)
_register_lazy(
    "forest.forest_tools",
    "variable_importance",
    "best_linear_projection",
    "get_scores",
)
_register_lazy(
    "conformal_causal",
    "conformal_cate",
    "ConformalCATE",
    "weighted_conformal_prediction",
    "conformal_regression",
    "conformal_counterfactual",
    "ConformalCounterfactualResult",
    "conformal_ite_interval",
    "ConformalITEResult",
    "conformal_density_ite",
    "ConformalDensityResult",
    "conformal_ite_multidp",
    "MultiDPConformalResult",
    "conformal_debiased_ml",
    "DebiasedConformalResult",
    "conformal_fair_ite",
    "FairConformalResult",
    "conformal_continuous",
    "conformal_interference",
    "ContinuousConformalResult",
    "InterferenceConformalResult",
    "conformal",
    "conformal_available_kinds",
)
_register_lazy(
    "ope",
    "OPEResult",
    "mdp_policy_value",
    "MDPPolicyValueResult",
    "marginal_policy_effect",
    "MarginalPolicyEffectResult",
    "sharp_ope_unobserved",
    "causal_policy_forest",
    "SharpOPEResult",
    "CausalPolicyForestResult",
)
_register_lazy(
    "censoring",
    "ipcw",
    "IPCWResult",
)
_register_lazy(
    "epi",
    "odds_ratio",
    "relative_risk",
    "risk_difference",
    "attributable_risk",
    "incidence_rate_ratio",
    "number_needed_to_treat",
    "prevalence_ratio",
    "mantel_haenszel",
    "breslow_day_test",
    "direct_standardize",
    "indirect_standardize",
    "bradford_hill",
    "diagnostic_test",
    "sensitivity_specificity",
    "roc_curve",
    "auc",
    "ndcg",
    "cohen_kappa",
    "DiagnosticTestResult",
    "ROCResult",
    "KappaResult",
    "krippendorff_alpha",
    "KrippendorffAlphaResult",
)
_register_lazy(
    "longitudinal",
    ("longitudinal_analyze", "analyze"),
    ("longitudinal_contrast", "contrast"),
    "regime",
    "always_treat",
    "never_treat",
    "LongitudinalResult",
    "Regime",
)
_register_lazy(
    "gformula",
    ("gformula_ice_fn", "ice"),
    "ICEResult",
    "gformula_mc",
    "MCGFormulaResult",
    "gformula_survival",
    "GFormulaSurvivalResult",
)
_register_lazy(
    "target_trial",
    ("target_trial_protocol", "protocol"),
    ("target_trial_emulate", "emulate"),
    ("target_trial_report", "to_paper"),
    ("target_trial_checklist", "target_checklist"),
    "TARGET_ITEMS",
    "clone_censor_weight",
    "immortal_time_check",
    "TargetTrialProtocol",
    "TargetTrialResult",
    "CloneCensorWeightResult",
)
_register_lazy(
    "transport",
    ("transport_weights_fn", "weights"),
    ("transport_generalize", "generalize"),
    "TransportWeightResult",
    "identify_transport",
    "TransportIdentificationResult",
    "synthesise_evidence",
    "heterogeneity_of_effect",
    "rwd_rct_concordance",
    "EvidenceSynthesisResult",
    "HeterogeneityResult",
    "ConcordanceResult",
)
_register_lazy(
    "mendelian",
    "mendelian_randomization",
    "MRResult",
    "mr_egger",
    "mr_ivw",
    "mr_median",
    "mr_heterogeneity",
    "mr_pleiotropy_egger",
    "mr_leave_one_out",
    "mr_steiger",
    "mr_presso",
    "mr_radial",
    "HeterogeneityResult",
    "PleiotropyResult",
    "LeaveOneOutResult",
    "SteigerResult",
    "MRPressoResult",
    "RadialResult",
    "mr_mode",
    "mr_f_statistic",
    "mr_funnel_plot",
    "mr_scatter_plot",
    "ModeBasedResult",
    "FStatisticResult",
    "mr_multivariable",
    "mr_mediation",
    "mr_bma",
    "MVMRResult",
    "MediationMRResult",
    "MRBMAResult",
    "mr_lap",
    "mr_clust",
    "grapple",
    "mr_cml",
    "mr_raps",
    "MRLapResult",
    "MRClustResult",
    "GrappleResult",
    "MRcMLResult",
    "MRRapsResult",
    "mr",
    "mr_available_methods",
)
_register_lazy(
    "experimental",
    "randomize",
    "RandomizationResult",
    "balance_check",
    "BalanceResult",
    "attrition_test",
    "attrition_bounds",
    "AttritionResult",
    "optimal_design",
    "OptimalDesignResult",
    "switchback",
    "switchback_design",
    "bandit_allocate",
    "bandit_experiment",
    "contextual_bandit",
    "adaptive_inference",
    "BanditExperimentResult",
    "AdaptiveInferenceResult",
    "group_sequential",
    "GroupSequentialResult",
    "msprt",
    "msprt_lambda",
    "MSPRTResult",
    "cuped",
    "srm_test",
    "SRMResult",
)
_register_lazy(
    "doe",
    "space_filling",
    "design_augment",
    "design_criteria",
    "DesignResult",
    "factorial_design",
    "design_aberration",
    "FactorialDesignResult",
    "factorial_effects",
    "FactorialEffectsResult",
    "factor_importance",
    "FactorImportanceResult",
    "mixture_design",
    "doe_optimal",
    "ModelDesignResult",
    "sobol_indices",
    "SobolResult",
    "morris_screening",
    "MorrisResult",
    "support_points",
    "SupportPointsResult",
    "split_data",
    "DataSplitResult",
    "sequential_design",
    "SequentialDesignResult",
)
_register_lazy(
    "risk",
    "value_at_risk",
    "sample_quantile",
    "fit_distribution",
    "hill",
    "gpd_fit",
    "gev_fit",
    "extremal_index",
    "RiskMeasureResult",
    "DistributionFitResult",
    "HillResult",
    "GPDFitResult",
    "GEVFitResult",
    "ExtremalIndexResult",
)
_register_lazy("risk", "rolling_var", "var_backtest")
_register_lazy("risk", "RollingVaRResult", "VaRBacktestResult")
_register_lazy(
    "imputation",
    "mice",
    "MICEResult",
    "mi_estimate",
    "mi_test",
)
_register_lazy(
    "survey",
    "svydesign",
    "SurveyDesign",
    "svrepdesign",
    "as_svrepdesign",
    "ReplicateDesign",
    "svymean",
    "svytotal",
    "svyglm",
    "rake",
    "linear_calibration",
    "poststratify",
    "PoststratResult",
)
_register_lazy(
    "survival",
    "cox",
    "kaplan_meier",
    "survreg",
    "CoxResult",
    "KMResult",
    "logrank_test",
    "cox_frailty",
    "aft",
    "causal_survival_forest",
    "causal_survival",
    "CausalSurvivalForestResult",
    "cuminc",
    "finegray",
    "CumIncResult",
    "FineGrayResult",
    "rmst",
    "RMSTResult",
    "stteffects",
    "snaft",
    "SNAFTResult",
)
_register_lazy(
    "nonparametric",
    "lpoly",
    "LPolyResult",
    "kdensity",
    "KDensityResult",
    "lprobust_at_point",
    "LProbustPoint",
    "lpbwselect_mse_dpi",
    "lpbwselect_mse_rot",
    "lpbwselect_imse_dpi",
    "lpbwselect_imse_rot",
    "lpbwselect_ce_rot",
    "ctree",
    "CTreeResult",
)
# ``mixed`` / ``MixedResult`` resolve from the leaf module: importing the
# back-compat shim ``statspai.multilevel.mixed`` rebinds the package
# attribute ``mixed`` to that module, and ``sp.mixed`` returned the module.
_register_lazy("multilevel.lmm", "mixed", "MixedResult")
_register_lazy(
    "multilevel",
    "meglm",
    "melogit",
    "mepoisson",
    "menbreg",
    "megamma",
    "meologit",
    "meprobit",
    "mecloglog",
    "meoprobit",
    "xtpoisson",
    "MEGLMResult",
    "icc",
    "lrtest",
)
_register_lazy(
    "structural",
    "blp",
    "blp_instruments",
    "BLPResult",
    "choo_siow",
    "ChooSiowResult",
    "MatchingEquilibrium",
    "path_analysis",
    "PathAnalysisResult",
    "prod_fn",
    "olley_pakes",
    "opreg",
    "levinsohn_petrin",
    "levpet",
    "ackerberg_caves_frazer",
    "acf",
    "wooldridge_prod",
    "markup",
    "ProductionResult",
)
_register_lazy(
    "causal_llm",
    "llm_dag_propose",
    "LLMDAGProposal",
    "llm_unobserved_confounders",
    "UnobservedConfounderProposal",
    "llm_sensitivity_priors",
    "SensitivityPriorProposal",
    "causal_mas",
    "CausalMASResult",
    "llm_dag_constrained",
    "llm_dag_validate",
    "LLMConstrainedDAGResult",
    "DAGValidationResult",
)
_register_lazy(
    "mht",
    "romano_wolf",
    "westfall_young",
    "RomanoWolfResult",
    "adjust_pvalues",
    "bonferroni",
    "holm",
    "benjamini_hochberg",
    "sharpened_qvalues",
    "summary_index",
    "SummaryIndexResult",
)
_register_lazy(
    "robustness",
    "spec_curve",
    "SpecCurveResult",
    "robustness_report",
    "RobustnessResult",
    "subgroup_analysis",
    "SubgroupResult",
    "refute",
    "RefutationResult",
    "copula_sensitivity",
    "survival_sensitivity",
    "calibrate_confounding_strength",
    "FrontierSensitivityResult",
    "unified_sensitivity",
    "SensitivityDashboard",
)
_register_lazy("power.correlation", "power_onecorrelation")
_register_lazy("matching.distance", "match_distance")
_register_lazy(
    "matching.ps_select", "ps_select", "PSSelectResult", "ps_blocks", "PSBlocksResult"
)
_register_lazy("experimental.sampling", "random_sample")
_register_lazy("mcmc.custom", "bayes_custom")
_register_lazy("mcmc.conjugate_mvreg", "conjugate_mvreg", "ConjugateMVRegResult")
_register_lazy("mcmc.dirichlet", "dirichlet_multinomial", "dirichlet_mle")
_register_lazy("mcmc.dirichlet", "DirichletMultinomialResult", "DirichletMLEResult")
_register_lazy("utils.pcorr", "pcorr")
_register_lazy("utils.corr2data", "corr2data")
_register_lazy("timeseries.mts_tests", "mq", "march_test")
_register_lazy("timeseries._var_tests", "var_autocov")


# Every public function accepts polars / Arrow / interchange-protocol frames:
# they are converted to pandas before the call; pandas arguments pass through
# by identity (see _frame_input).
from . import _frame_input  # noqa: E402

_frame_input.install(globals(), __all__)


def _resolve_lazy_attrs():
    """Bind every pending lazy export at once, with a single rebind pass.

    ``__getattr__`` wraps one name at a time, and each wrap scans every
    loaded ``statspai.*`` namespace. The full registry touches all ~500
    lazy names, which made that quadratic: 24 s in a fresh interpreter,
    paid by the first result card of every isolated MCP call. The final
    bindings are the same. A name whose module fails to import is left
    to ``__getattr__``, which raises as before.
    """
    import importlib

    ns = globals()
    pending = []
    for name, (modpath, attr) in _LAZY_ATTRS.items():
        if name in ns:
            continue
        try:
            module = importlib.import_module(f".{modpath}", package=__name__)
        except ImportError:
            continue  # __getattr__ reports it when the name is used
        if hasattr(module, attr):
            ns[name] = getattr(module, attr)
            pending.append(name)
    _frame_input.install(ns, pending)


def __dir__():
    """Loaded names plus every lazy export, so ``dir(sp)`` and tab
    completion list ``sp.cnsreg`` and the other deferred functions before
    their first use."""
    return sorted(set(globals()) | set(__all__))


def __getattr__(name):
    """Lazy-load heavy/optional submodules and their leaf exports.

    Three classes of lazy entry handled here:

    1. ``verify`` / ``verify_recommendation`` / ``verify_benchmark`` —
       the resampling-stability path; deferred so ``recommend(verify=False)``
       stays zero-overhead.
    2. ``fast`` — the Rust HDFE backend with NumPy fallback; deferred so
       the Phase-1 extension only loads on first ``sp.fast`` use.
    3. ``_LAZY_SUBMODULES`` / ``_LAZY_ATTRS`` (bayes, neural_causal,
       causal_text, causal_rl, fairness, assimilation, surrogate) —
       Step 1 of the cold-import diet.

    Resolved values are cached in ``globals()`` so subsequent accesses
    bypass ``__getattr__``.
    """
    if name in {"verify", "verify_recommendation"}:
        from .smart.verify import verify_recommendation as _vr

        _vr = _frame_input.wrap_public("verify_recommendation", _vr)
        globals()["verify"] = _vr
        globals()["verify_recommendation"] = _vr
        return _vr
    if name == "verify_benchmark":
        from .smart.benchmark import verify_benchmark as _vb

        _vb = _frame_input.wrap_public("verify_benchmark", _vb)

        globals()["verify_benchmark"] = _vb
        return _vb
    if name == "recommend_benchmark":
        from .smart.recommend_benchmark import recommend_benchmark as _rb

        _rb = _frame_input.wrap_public("recommend_benchmark", _rb)

        globals()["recommend_benchmark"] = _rb
        return _rb
    if name == "fast":
        # Submodule — load on demand so the Phase 1 Rust extension import
        # (and its NumPy fallback path) only fires if a user touches
        # ``sp.fast``. ``importlib.import_module`` bypasses our
        # ``__getattr__`` so we don't re-enter this branch.
        import importlib

        _fast_mod = importlib.import_module(".fast", package=__name__)
        globals()["fast"] = _fast_mod
        return _fast_mod
    if name in _LAZY_ATTRS:
        import importlib

        _modpath, _attr = _LAZY_ATTRS[name]
        _mod = importlib.import_module(f".{_modpath}", package=__name__)
        _obj = _frame_input.wrap_public(name, getattr(_mod, _attr))
        globals()[name] = _obj
        return _obj
    if name in _LAZY_SUBMODULES:
        import importlib

        _modpath = _LAZY_SUBMODULES[name]
        _mod = importlib.import_module(f".{_modpath}", package=__name__)
        globals()[name] = _mod
        return _mod
    raise AttributeError(_missing_name_message(name))


#: Names other libraries use for something that is here under another name.
#: Read by ``__getattr__`` to point at it; nothing is aliased.
_ELSEWHERE_NAMES = {
    "vecm": "sp.vec",
    "VECM": "sp.vec",
    "VAR": "sp.var",
    "ARIMA": "sp.arima",
    "SARIMAX": "sp.arima",
    "arch_model": "sp.garch",
    "adfuller": "sp.unitroot",
    "kpss": "sp.unitroot",
    "coint": "sp.engle_granger",
    "coint_johansen": "sp.johansen",
    "acorr_ljungbox": "sp.corrgram",
    "ljungbox": "sp.corrgram",
    "pacf": "sp.corrgram",
    "plot_acf": "sp.corrgram",
    "ols": "sp.regress",
    "OLS": "sp.regress",
    "lm": "sp.regress",
    "WLS": "sp.regress(..., weights=)",
    "IV2SLS": "sp.ivreg",
    "ivregress": "sp.ivreg",
    "PanelOLS": "sp.panel(..., method='fe')",
    "RandomEffects": "sp.panel(..., method='re')",
    "PooledOLS": "sp.panel(..., method='pooled')",
    "xtreg": "sp.panel",
    "newey": "sp.regress(..., robust='hac', hac_lags=)",
    "lasso": "sp.glmnet (or sp.shrinkage(..., method='lasso'), sp.rlasso)",
    "cv_glmnet": "sp.glmnet (cross-validates by default)",
    "elastic_net": "sp.glmnet(..., alpha=0.5)",
    "ElasticNet": "sp.glmnet(..., alpha=)",
    "ElasticNetCV": "sp.glmnet(..., alpha=)",
    "LassoCV": "sp.glmnet(..., alpha=1)",
    "pcr": "sp.shrinkage(..., method='pcr')",
    "pca": "sp.shrinkage(..., method='pcr')",
    "summary_col": "sp.regtable",
    "stargazer": "sp.regtable",
    "Stargazer": "sp.regtable",
    "f_test": "sp.test",
    "wald_test": "sp.test",
    "get_margeff": "sp.margins",
}

#: Public names removed after their deprecation period, with what replaces
#: them. Read by ``__getattr__`` so the AttributeError says where to go.
_REMOVED_NAMES = {
    "kan_dlate": (
        "it was removed in 1.41; call sp.dist_iv, which returned the same "
        "numbers (see MIGRATION.md)"
    ),
    "SurrogateResult": (
        "it was removed in 1.41; sp.surrogate_index, sp.long_term_from_short "
        "and sp.proximal_surrogate_index return sp.CausalResult"
    ),
}


def _missing_name_message(name):
    message = f"module 'statspai' has no attribute {name!r}"
    if name.startswith("_"):
        return message
    removed = _REMOVED_NAMES.get(name)
    if removed is not None:
        return f"{message}; {removed}"
    elsewhere = _ELSEWHERE_NAMES.get(name)
    if elsewhere is not None:
        return f"{message}; it is {elsewhere} here"
    # Stata / R command names (``csdid``, ``att_gt``, ``reghdfe``), read from
    # the sp.from_stata / sp.from_r translator tables.
    from ._discovery_commands import describe as _describe_command

    command = _describe_command(name, set(__all__))
    if command is not None:
        return f"{message}; the {command} here"
    import difflib

    close = difflib.get_close_matches(name, __all__, n=3, cutoff=0.8)
    if close:
        return f"{message}; did you mean {', '.join('sp.' + c for c in close)}?"
    return f"{message}; sp.search_functions({name!r}) lists what is close"
