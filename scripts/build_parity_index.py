#!/usr/bin/env python3
"""Build the StatsPAI parity index from committed parity artifacts.

This script is the *single producer* of ``src/statspai/_parity_index.json``,
the frozen, queryable snapshot that backs :func:`statspai.parity_status` and
:func:`statspai.parity_matrix`.

Design contract (zero-hallucination, §10 of CLAUDE.md):
  Every field in every record traces to a committed artifact in this
  checkout — the 3-way Track A harness (``tests/r_parity/`` +
  ``tests/stata_parity/``), the pinned R environment (``renv.lock`` +
  per-run ``provenance``), and the pre-registered tolerance budget
  (``tests/r_parity/compare.py::TOLERANCES``).  Nothing is asserted from
  model memory; if an artifact is absent the function is honestly marked
  ``unverified``.

Status taxonomy (the user-facing parity grade):
  * ``bit-exact``           — matches a named R/Stata reference within the
                              strict tolerance tier (rel <= 1e-6); a
                              tolerance grade, not bitwise equality.
  * ``aligned``             — matches a named R/Stata reference within a
                              documented looser tolerance (iterative /
                              moderate / methodological tier).
  * ``analytical-only``     — recovers a known population parameter on a
                              deterministic DGP (no cross-package ref).
                              [populated in a later pass from
                              tests/reference_parity/]
  * ``external-replication``— reproduces published paper numbers.
                              [populated in a later pass from
                              tests/external_parity/]
  * ``unverified``          — registered, no qualifying numerical evidence.

Usage
-----
    python scripts/build_parity_index.py            # regenerate snapshot
    python scripts/build_parity_index.py --check     # CI drift check
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Windows consoles default to cp1252, which cannot encode the status glyphs
# this script prints -- so it used to die with UnicodeEncodeError while
# reporting its own verdict, and a gate that exits non-zero for its output
# encoding is indistinguishable from a gate that found a real problem.
# Inlined rather than shared: ``scripts/`` is only on sys.path when a script is
# run directly, and the tests import some of these as ``scripts.<name>``.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import parity_acceptance as acceptance  # noqa: E402

from statspai._parity_taxonomy import (  # noqa: E402
    ALIAS_PROOF_TEST,
    CROSS_LANGUAGE_STATUSES,
    INFRASTRUCTURE_CATEGORIES,
    INTERNAL_EVIDENCE_STATUSES,
    NON_ESTIMATOR_LEAVES,
    NON_NUMERIC_CALLABLES,
    SUBNAMESPACE_LEAF_PROOFS,
    TRACK_A_ALIASES,
    count_reference_languages,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
R_PARITY = REPO_ROOT / "tests" / "r_parity"
STATA_PARITY = REPO_ROOT / "tests" / "stata_parity"
REFERENCE_PARITY = REPO_ROOT / "tests" / "reference_parity"
EXTERNAL_PARITY = REPO_ROOT / "tests" / "external_parity"
SNAPSHOT = REPO_ROOT / "src" / "statspai" / "_parity_index.json"
DOC = REPO_ROOT / "docs" / "parity.md"

# Leaf function name from any ``sp.<a>.<b>.name`` mention (paren optional, so
# README cells like ``sp.fast.feols`` match).
_SP_LEAF_RE = re.compile(r"sp\.((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*)")
# Call sites only (``sp.ipw(...)``) — excludes module refs (``sp.datasets``)
# and result-attribute access (``res.params``) when scanning test files.
_SP_CALL_RE = re.compile(r"sp\.((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*)\s*\(")

# Family dispatchers: a Track A module exercises ONE method/variant, so the
# grade is variant-specific. We say so explicitly rather than let
# "synth: bit-exact" read as "every synth method is bit-exact".
_DISPATCHERS = {"synth", "decompose", "dml", "panel"}

# Dataset loaders / DGP helpers that the test scan picks up but that are not
# estimators — they must not receive a parity grade.
# The non-estimator exclusion set and the Track A alias table are shared with
# the registry via ``statspai._parity_taxonomy`` so the two systems cannot
# drift apart (they did: see the module docstring there).
_NON_ESTIMATOR_LEAVES = NON_ESTIMATOR_LEAVES


# Curated factor-level notes. Some estimators factor into a closed-form
# operator (exactly pinnable) and a stochastic component (not pinnable
# across implementations). The module's headline tolerance necessarily
# covers the looser factor, so the record would otherwise understate the
# evidence. Every string below is copied verbatim from the asserting test
# — no model-memory facts (CLAUDE.md §10).
_FACTOR_NOTES: Dict[str, Tuple[str, ...]] = {
    "causal_forest": (
        "Factored evidence: the AIPW operator -- the closed-form map from "
        "(Y, W, tau.hat, Y.hat, W.hat) to the score vector, point estimate "
        "and standard error -- is pinned exactly. Fed grf's own forest "
        "outputs, StatsPAI reproduces grf::get_scores elementwise to "
        "2.3e-14 and grf's reported ATE and ATT (estimate and std.err) to "
        "1e-15 (tests/reference_parity/test_grf_aipw_operator_parity.py). "
        "The module tolerance below covers the forest itself, which is not "
        "pinnable across implementations; its calibration is evidenced by "
        "the Track B coverage sweep.",
    ),
}

# Curated frozen-reference promotions: functions pinned to *exact* base-R or
# closed-form numbers in tests/reference_parity but NOT covered by the Track A
# harness. Every field is copied verbatim from
# tests/reference_parity/REFERENCES.md (the "Frozen R-value fixtures" table)
# and the asserting test — no model-memory facts (CLAUDE.md §10).
_FROZEN_PROMOTIONS: Dict[str, Dict[str, Any]] = {
    # ---- Gelman, Hill and Vehtari, Regression and Other Stories (2026-10-07) ----
    "loo": {
        "status": "bit-exact",
        "reference": "loo::loo on a log-likelihood matrix (pointwise elpd, p, Pareto k, n_eff, smoothed weights, estimates)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "loo": "2.9.0"},
        "tolerance": "1e-9 abs on pointwise elpd, p, Pareto k and log weights; 1e-8 on the estimates; 1e-9 rel on n_eff",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_regression_stories_r_parity.py",
            "tests/reference_parity/_fixtures/regression_stories_R.json",
        ],
        "note": (
            "Three log-likelihood matrices built from a closed-form recipe (no random numbers, rebuilt on both sides and guarded by a checksum): well behaved, with two outlying observations whose Pareto shape exceeds 0.9, and 2,300 draws with relative efficiencies below one. PSIS was written from Vehtari et al. (2024) and Zhang and Stephens (2009); loo is GPL and was run, not read. The Monte Carlo standard error of elpd uses the delta method and agrees with loo's approximation to 1 percent only."
        ),
    },
    "psis": {
        "status": "bit-exact",
        "reference": "loo::psis through loo::loo (smoothed log weights, Pareto k, n_eff)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "loo": "2.9.0"},
        "tolerance": "1e-9 abs",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_regression_stories_r_parity.py",
            "tests/reference_parity/_fixtures/regression_stories_R.json",
        ],
        "note": (
            "Three log-likelihood matrices built from a closed-form recipe (no random numbers, rebuilt on both sides and guarded by a checksum): well behaved, with two outlying observations whose Pareto shape exceeds 0.9, and 2,300 draws with relative efficiencies below one. PSIS was written from Vehtari et al. (2024) and Zhang and Stephens (2009); loo is GPL and was run, not read. The Monte Carlo standard error of elpd uses the delta method and agrees with loo's approximation to 1 percent only."
        ),
    },
    "waic": {
        "status": "bit-exact",
        "reference": "loo::waic (estimates, pointwise elpd and p)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "loo": "2.9.0"},
        "tolerance": "1e-9 abs pointwise, 1e-8 on the estimates",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_regression_stories_r_parity.py",
            "tests/reference_parity/_fixtures/regression_stories_R.json",
        ],
        "note": ("Same matrices as the leave-one-out comparison."),
    },
    "loo_compare": {
        "status": "bit-exact",
        "reference": "loo::loo_compare (elpd_diff, se_diff, ordering)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "loo": "2.9.0"},
        "tolerance": "1e-8 abs",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_regression_stories_r_parity.py",
            "tests/reference_parity/_fixtures/regression_stories_R.json",
        ],
        "note": ("Two models on each of the three matrices."),
    },
    "binned_residuals": {
        "status": "bit-exact",
        "reference": "arm::binned.resids (xbar, ybar, n, range, 2 se; default and chosen bin counts, binning on a regressor, tied values)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "arm": "1.15.3"},
        "tolerance": "1e-8 abs",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_regression_stories_r_parity.py",
            "tests/reference_parity/_fixtures/regression_stories_R.json",
        ],
        "note": (
            "Residuals of a logit fit on 300 synthetic rows. The binning rule is the one printed in the book's notebook; arm is GPL and was run, not read."
        ),
    },
    "standardize": {
        "status": "bit-exact",
        "reference": "arm::rescale (all four binary rules) and coefficients of arm::standardize(lm) refitted on sp.standardize(df, formula=)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "arm": "1.15.3"},
        "tolerance": "1e-12 abs on rescaled columns, 1e-9 rel on refitted coefficients",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_regression_stories_r_parity.py",
            "tests/reference_parity/_fixtures/regression_stories_R.json",
        ],
        "note": (
            "A model with numeric, binary and factor inputs and an interaction. arm::standardize rescales the variable inside log(); sp.standardize leaves transformed terms alone, by design."
        ),
    },
    "retrodesign": {
        "status": "bit-exact",
        "reference": "retrodesign::retro_design_closed_form (power, type S, type M); retrodesign::retrodesign power and type S with 20 degrees of freedom",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "retrodesign": "0.2.2",
        },
        "tolerance": "1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_regression_stories_r_parity.py",
            "tests/reference_parity/_fixtures/regression_stories_R.json",
        ],
        "note": (
            "Five effect / standard error pairs from the book and Gelman and Carlin (2014). With degrees of freedom the package's exaggeration ratio is simulated from a shifted t and is not the exaggeration ratio of a t-test; that row is checked against a simulation of the test instead and is not part of this grade."
        ),
    },
    # ---- Yuksel & Aydede, Causal Inference and Machine Learning (2026-10-07) ----
    "dml_did": {
        "status": "bit-exact",
        "reference": "doubleml (Python) DoubleMLDID and DoubleMLDIDCS",
        "reference_versions": {"doubleml": "0.11.3", "scikit-learn": "1.6.1"},
        "tolerance": (
            "estimate and standard error 1e-8 on a shared fold column, "
            "linear and unpenalised-logit learners; two layouts x two "
            "scores x with and without in-sample normalisation"
        ),
        "sides": ["py"],
        "test": [
            "tests/reference_parity/test_dml_did_doubleml_parity.py",
            "tests/reference_parity/_fixtures/dml_did_doubleml.json",
        ],
        "note": (
            "Cross-package pin against doubleml-for-py, the reference "
            "implementation; R DoubleML 1.0.2 has no DiD model. The fixture "
            "holds deterministic learners only, because a random forest's "
            "fit depends on the scikit-learn version. The same file checks "
            "the identity with the score of Chang (2020) and recovery of a "
            "known effect."
        ),
    },
    "glmnet": {
        "status": "bit-exact",
        "reference": (
            "glmnet::glmnet and glmnet::cv.glmnet (gaussian, binomial; thresh ="
            " 1e-26)"
        ),
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "glmnet": "4.1.10",
        },
        "tolerance": (
            "with tol=1e-26: penalty path 1e-10 and equal length; coefficients "
            "1e-8 absolute; cross-validated error and its standard error 1e-6; "
            "lambda.min and lambda.1se the same grid point"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_glmnet_r_parity.py",
            "tests/reference_parity/_fixtures/glmnet_R.json",
        ],
        "note": (
            "Frozen-R fixture: five designs x three mixing weights, penalty "
            "factors, supplied penalties, no standardisation, the adaptive "
            "lasso. With 40 rows, 60 predictors and a penalty of 0.001 "
            "glmnet's iterate is 1e-3 from the minimiser; that point is "
            "compared at 5e-3 and the StatsPAI fit is checked against the "
            "subgradient conditions instead."
        ),
    },
    "panel_match": {
        "status": "bit-exact",
        "reference": "PanelMatch::PanelMatch / PanelEstimate / get_covariate_balance / placebo_test",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "PanelMatch": "3.1.5",
        },
        "tolerance": (
            "matched sets exact; refinement weights, estimates, conditional and "
            "unconditional SEs, balance and placebo estimates 1e-10 absolute"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_panel_match_R_parity.py",
            "tests/reference_parity/_fixtures/panel_match_R.json",
        ],
        "note": (
            "Frozen-R fixture: nineteen settings on two synthetic panels with "
            "treatment switching on and off (one with missing rows and cells). "
            "Documented departures pinned by identities: sets whose controls all "
            "violate forbid_treatment_reversal (R keeps them), the placebo "
            "estimate near the panel end (R drops the t-1 outcome), ATC "
            "propensity weights (R uses the reciprocal odds, which worsens "
            "balance), ps_match controls tied with the treated score (R drops "
            "them), CBPS refinement (sp.cbps's ATT fit, screened). Bootstrap "
            "SEs are stochastic screens. Clean-room implementation (2026-10-20): "
            "PanelMatch (GPL-3) used as a black box only."
        ),
    },
    "ctree": {
        "status": "bit-exact",
        "reference": "partykit::ctree (quadratic test statistic, Bonferroni and univariate tests)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "partykit": "1.3.0",
        },
        "tolerance": (
            "tree shape, split variables, cut points and level sets, "
            "terminal node and prediction of every row exact; test "
            "statistics 1e-9 relative; adjusted p-values 1e-7 relative"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ctree_partykit_parity.py",
            "tests/reference_parity/_fixtures/ctree_R.json",
        ],
        "note": (
            "Frozen-R fixture: twelve settings on three synthetic data "
            "sets (numeric, three-class and binary outcomes; numeric, "
            "ordered and unordered covariates; significance level, "
            "univariate test, depth and node-size limits, maximum-type "
            "split statistic). The maximum-type test statistic and Monte "
            "Carlo p-values of the R packages are not implemented."
        ),
    },
    "full_match": {
        "status": "aligned",
        "reference": "MatchIt::matchit(method = 'full') 4.7.2, optmatch 0.10.8; lm + sandwich::vcovCL",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "MatchIt": "4.7.2",
            "optmatch": "0.10.8",
            "sandwich": "3.1.1",
        },
        "tolerance": (
            "Total matched distance <= optmatch's, and equal to it to 1e-7 "
            "at optmatch tol = 1e-9. Given optmatch's matched sets: ATT, ATE "
            "and matched-set-clustered standard error 1e-9. The estimate "
            "from StatsPAI's own sets is not pinned (5% screen): the optimum "
            "is nearly flat and the sets are not unique."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_yuksel_aydede_causal_ml_parity.py",
            "tests/reference_parity/_fixtures/yuksel_aydede_causal_ml_R.json",
        ],
        "note": (
            "Frozen-R fixture. StatsPAI solves the matching exactly as a "
            "minimum-cost edge cover; optmatch rounds distances to a "
            "tolerance. Optimality is also checked by enumerating every "
            "edge cover of 40 small problems."
        ),
    },
    # ---- Neusser, Time Series Econometrics (2026-10-06) ----
    "mswitch": {
        "status": "bit-exact",
        "reference": "Stata 18 mswitch dr / ar, estat transition, estat duration, predict; statsmodels MarkovAutoregression",
        "reference_versions": {"Stata": "18", "statsmodels": "0.14.6"},
        "tolerance": "log likelihood, filtered and smoothed probabilities at Stata's estimates 1e-11; covariance 5e-6; estimates within 5e-5 standard errors, 1e-8 after Newton steps from Stata's numbers on the common likelihood",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_mswitch_parity.py",
            "tests/reference_parity/_fixtures/mswitch_Stata_1.json",
        ],
        "note": (
            "Frozen-Stata fixture: 18 models on a committed synthetic file. Three documented reference disagreements carry independent evidence in the test: Stata's predict after mswitch ar with switch(), Stata's three-state AR that does not converge, and statsmodels with switching variance at order two or more."
        ),
    },
    "tvp_var": {
        "status": "bit-exact",
        "reference": "KFAS::KFS, logLik (method='kalman'); sp.dlm per equation",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "KFAS": "1.6.0"},
        "tolerance": "proper prior: log likelihood, filtered and smoothed coefficients and variances 1e-11; diffuse prior: 1e-5 after the first k dates",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_tvp_var_parity.py",
            "tests/reference_parity/_fixtures/tvp_var_R.json",
        ],
        "note": (
            "Frozen-R fixture for the Kalman estimator at fixed variances. method='forgetting' has no package reference; it is checked against discounted least squares and an independent implementation in the same test file."
        ),
    },
    #
    # Synthetic committed series, frozen references from R 4.5.2 (stats,
    # sandwich, urca, KFAS) and Stata 18. Tolerances are those of the
    # asserting tests.
    "xcorr": {
        "status": "bit-exact",
        "reference": "stats::ccf, stats::ar; Stata 18 xcorr",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "Stata": "18"},
        "tolerance": "cross-correlations 1e-10; AR coefficients 1e-9; Haugh statistic 1e-9",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_xcorr_parity.py",
            "tests/reference_parity/_fixtures/xcorr_R.json",
            "tests/reference_parity/_fixtures/xcorr_Stata.csv",
        ],
        "note": (
            "Frozen fixtures on a committed synthetic pair. Stata's lag is the mirror image of R's and ours. Order selection by OLS on a common sample follows statsmodels, not ar.ols; fixed-order residuals agree with ar.ols."
        ),
    },
    "lrvar": {
        "status": "bit-exact",
        "reference": "sandwich::kernHAC, bwAndrews, bwNeweyWest, NeweyWest, lrvar",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sandwich": "3.1.1",
        },
        "tolerance": "long-run variance and bandwidth 1e-9 rel over 104 kernel x bandwidth x prewhitening cases",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_lrvar_parity.py",
            "tests/reference_parity/_fixtures/lrvar_R.json",
        ],
        "note": (
            "Frozen-R fixture, one and two series. The multivariate small-sample factor differs by documented convention (T/(T-1) here, T/(T-K) in sandwich for an lm with K responses) and is converted in the test."
        ),
    },
    "periodogram": {
        "status": "bit-exact",
        "reference": "stats::spec.pgram, stats::spec.ar; Stata 18 pergram",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "Stata": "18"},
        "tolerance": "frequencies, spectrum, degrees of freedom, bandwidth and band 1e-9 rel",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_spectral_parity.py",
            "tests/reference_parity/_fixtures/spectral_R.json",
            "tests/reference_parity/_fixtures/spectral_Stata.csv",
        ],
        "note": (
            "Frozen fixtures on committed synthetic series. fast=True reproduces R's padding to a 2-3-5 length; the default keeps the Fourier frequencies of the sample."
        ),
    },
    "cumulative_periodogram_test": {
        "status": "bit-exact",
        "reference": "Stata 18 wntestb",
        "reference_versions": {"Stata": "18"},
        "tolerance": "statistic 1e-12 rel; p-value 2e-8 abs",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_spectral_parity.py",
            "tests/reference_parity/_fixtures/spectral_Stata_scalars.csv",
        ],
        "note": (
            "Stata truncates the Kolmogorov series at about 1e-8; the test shows that the first four terms of ours equal Stata's p-value to 1e-13."
        ),
    },
    "tsfilter": {
        "status": "bit-exact",
        "reference": "Stata 18 tsfilter hp, bk, cf, bw; statsmodels hpfilter, bkfilter, cffilter",
        "reference_versions": {"Stata": "18", "statsmodels": "0.14.6"},
        "tolerance": "trend and cycle 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_tsfilter_parity.py",
            "tests/reference_parity/_fixtures/tsfilter_Stata.csv",
        ],
        "note": (
            "Frozen-Stata fixture. Stata's tsfilter cf, stationary and smaorder() are not implemented; the Hamilton filter is checked against the regression that defines it."
        ),
    },
    "zivot_andrews": {
        "status": "bit-exact",
        "reference": "urca::ur.za",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "urca": "1.3.4"},
        "tolerance": "minimum t statistic, the path over break dates and the regression at the break 1e-7 rel; break date equal",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_zivot_andrews_parity.py",
            "tests/reference_parity/_fixtures/zivot_andrews_R.json",
        ],
        "note": (
            "Frozen-R fixture: two synthetic series, three break models, two lag orders, with trim=0 (urca searches every date)."
        ),
    },
    "johansen_lrtest": {
        "status": "bit-exact",
        "reference": "urca::blrtest, bh5lrtest, alrtest",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "urca": "1.3.4"},
        "tolerance": "LR statistic 1e-8 rel, degrees of freedom equal, restricted vectors 1e-6",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_johansen_lrtest_parity.py",
            "tests/reference_parity/_fixtures/johansen_lrtest_R.json",
        ],
        "note": (
            "Frozen-R fixture on a synthetic four-variable system, in the three deterministic cases ca.jo supports."
        ),
    },
    "kalman_filter": {
        "status": "bit-exact",
        "reference": "KFAS::KFS, logLik; statsmodels KalmanSmoother",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "KFAS": "1.6.0",
            "statsmodels": "0.14.6",
        },
        "tolerance": "log likelihood, predicted, filtered and smoothed states and covariances 1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_statespace_parity.py",
            "tests/reference_parity/_fixtures/statespace_R.json",
        ],
        "note": (
            "Frozen-R fixture: six synthetic models including missing observations, time-varying matrices and singular covariances. The diffuse start is the large-variance approximation, not the exact one."
        ),
    },
    "statespace": {
        "status": "bit-exact",
        "reference": "statsmodels MLEModel; KFAS likelihood",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "KFAS": "1.6.0",
            "statsmodels": "0.14.6",
        },
        "tolerance": "likelihood 1e-9 rel at common parameters; estimates 1e-6; standard errors 1e-6 at the maximum of statsmodels' likelihood and against Stata sspace",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_statespace_parity.py",
            "tests/reference_parity/_fixtures/statespace_R.json",
        ],
        "note": (
            "The likelihood is the Kalman filter's, checked against KFAS on the frozen fixture; the optimum and its standard errors are compared live with statsmodels in the same test file."
        ),
    },
    # sp.dlm against R dlm on the committed dlm.csv (2026-10-07).
    "dlm": {
        "status": "bit-exact",
        "reference": "dlm::dlmFilter, dlmSmooth, dlmLL, dlmMLE",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "dlm": "1.1.6.1"},
        "tolerance": "filtered and smoothed means, filtered variances, one-step "
        "forecasts and the log likelihood 1e-9 rel at fixed variances; "
        "smoothed variances 1e-5 under the diffuse prior; maximum-likelihood "
        "variances 1e-5 as dlmMLE reports them, 1e-7 (standard errors 1e-6) "
        "at the maximum of dlm's own likelihood",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_dlm_parity.py",
            "tests/reference_parity/_fixtures/dlm_R.json",
        ],
        "note": (
            "Frozen-R fixture: a time-varying regression and a local level "
            "model on a committed synthetic series of 140 dates. Under the "
            "diffuse prior C0 = 1e7 I the first k dates are ill-conditioned "
            "by construction and are compared from date k + 1. The Gibbs "
            "sampler has no cross-language reference; it is checked against "
            "an exact posterior in the same test file."
        ),
    },
    # ---- tools of empirical accounting research (Gow and Ding) ----
    #
    # Two synthetic files, two frozen references: R 4.5.2 (plm, sandwich,
    # robustbase, MASS) in accounting_research_R.json and Stata 18 (xtfmb,
    # robreg, pkonfound) in accounting_research_Stata.csv. Tolerances are
    # the EXACT (1e-9) and ITER (1e-6) constants of the asserting test.
    "abnormal_returns": {
        "status": "bit-exact",
        "reference": "Stata 18 estudy (Pacicco, Vena and Venegoni): "
        "abnormal returns and CARs of four models; Patell, BMP and "
        "Kolari-Pynnonen statistics; Stata signrank for the signed-rank "
        "test",
        "reference_versions": {"Stata": "18"},
        "tolerance": "estudy run in double precision: abnormal returns and "
        "CARs 1e-9 rel; with variance='estudy' the standard deviations, "
        "p-values and Patell, BMP and Kolari-Pynnonen statistics 1e-9",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_event_study_returns_parity.py",
            "tests/reference_parity/_fixtures/event_study_returns_Stata.csv",
        ],
        "note": (
            "Frozen-Stata fixture on committed synthetic returns. estudy's "
            "market-model standard deviation follows a different "
            "finite-sample rule, located and rebuilt in the test, as are "
            "its factor-model standard deviations, its group row (log of "
            "the mean gross abnormal return) and its rule for a missing "
            "estimation return. Its generalized rank statistic uses L1 "
            "where the test has T = L1 + 1; ours follows the paper and "
            "reproduces estudy's number under estudy's constants. Its "
            "Wilcoxon row is not a signed-rank test and is not a "
            "reference."
        ),
    },
    "assign_portfolios": {
        "status": "bit-exact",
        "reference": "Stata 18 xtile by period (3, 5, 7 and 10 groups of a "
        "continuous and a coarse variable); base R quantile type 7",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "Stata": "18"},
        "tolerance": "identical group for each of 5,928 rows",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_portfolio_sort_parity.py",
            "tests/reference_parity/_fixtures/portfolio_sort_R.json",
            "tests/reference_parity/_fixtures/portfolio_sort_Stata.csv",
            "tests/reference_parity/_fixtures/portfolio_sort_Stata_groups.csv",
        ],
        "note": (
            "Frozen-R and frozen-Stata fixtures on a committed synthetic "
            "panel of 60 months."
        ),
    },
    "portfolio_sort": {
        "status": "bit-exact",
        "reference": "tidyfinance::compute_portfolio_returns (one-way, NYSE "
        "breakpoints, independent and dependent two-way, equal and value "
        "weights); sandwich::NeweyWest; Stata 18 newey; Stata portfolio "
        "(st0697)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "tidyfinance": "1.0.0",
            "sandwich": "3.1.1",
            "Stata": "18",
        },
        "tolerance": "portfolio returns 1e-10 abs; means, alphas, Newey-West "
        "SE and p-values 1e-10 rel (sandwich, newey); tables 1e-6 rel "
        "(st0697)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_portfolio_sort_parity.py",
            "tests/reference_parity/_fixtures/portfolio_sort_R.json",
            "tests/reference_parity/_fixtures/portfolio_sort_Stata.csv",
            "tests/reference_parity/_fixtures/portfolio_sort_Stata_groups.csv",
            "tests/reference_parity/_fixtures/portfolio_sort_st0697.csv",
        ],
        "note": (
            "Frozen fixtures on a committed synthetic panel. tidyfinance is "
            "run with a breakpoint function that puts a breakpoint back on "
            "the observation it equals: stats::quantile can exceed it by one "
            "unit in the last place, which moves that stock one portfolio "
            "down. The unmodified run is kept, and the test rebuilds it from "
            "R's floating-point rule."
        ),
    },
    "fama_macbeth": {
        "status": "bit-exact",
        "reference": "plm::pmg; sandwich::NeweyWest on the coefficient "
        "series; Stata 18 xtfmb (with and without lag())",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "plm": "2.6.7",
            "sandwich": "3.1.1",
            "Stata": "18",
        },
        "tolerance": "coefficients, covariance and Newey-West SE 1e-9 rel "
        "(R); 1e-6 rel (xtfmb keeps the per-period estimates as floats)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_accounting_research_parity.py",
            "tests/reference_parity/_fixtures/accounting_research_R.json",
            "tests/reference_parity/_fixtures/accounting_research_Stata.csv",
        ],
        "note": (
            "Frozen-R and frozen-Stata fixtures on a committed synthetic "
            "panel, balanced and with 60 firm-years removed."
        ),
    },
    "robreg": {
        "status": "bit-exact",
        "reference": "Stata 18 robreg m / s / mm (Jann); robustbase::lmrob "
        "(coefficients, scale, weights, covariance); MASS::rlm (M estimates and "
        "Huber-formula SE)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "robustbase": "0.99.7",
            "MASS": "7.3.65",
            "Stata": "18",
        },
        "tolerance": "coefficients, scale and covariance 1e-6 rel (the "
        "references iterate to their own tolerance); lmrob scale 1e-9 rel",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_accounting_research_parity.py",
            "tests/reference_parity/_fixtures/accounting_research_R.json",
            "tests/reference_parity/_fixtures/accounting_research_Stata.csv",
        ],
        "note": (
            "Frozen-R and frozen-Stata fixtures. The sandwich covariance is "
            "compared with robreg, vce='avar1' with lmrob. The two differ "
            "in how the scale equation's score is squared (located and "
            "rebuilt in the test). The scale of robreg m is compared at robreg's own "
            "value: its rule for dropping zero LAD residuals depends on "
            "rounding."
        ),
    },
    "itcv": {
        "status": "bit-exact",
        "reference": "Stata 18 pkonfound (ITCV and RIR); the formula of "
        "Frank (2000) evaluated in R",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "Stata": "18"},
        "tolerance": "threshold, correlations and benchmark impacts 1e-9 "
        "rel (R); 1e-6 rel (pkonfound, fed rounded inputs)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_accounting_research_parity.py",
            "tests/reference_parity/_fixtures/accounting_research_R.json",
            "tests/reference_parity/_fixtures/accounting_research_Stata.csv",
        ],
        "note": (
            "Frozen-R and frozen-Stata fixtures. pkonfound counts degrees "
            "of freedom as n - ncov - 2; the comparison is made at its "
            "count."
        ),
    },
    "ndcg": {
        "status": "bit-exact",
        "reference": "farr::ndcg, evaluated in R from its definition",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_accounting_research_parity.py",
            "tests/reference_parity/_fixtures/accounting_research_R.json",
        ],
        "note": "Frozen-R fixture on a committed synthetic score.",
    },
    # ---- classical tests and regression diagnostics (Kohler, Kreuter and
    # Haensch, Data Analysis Using Stata) ----
    #
    # These were graded unverified although a Stata 18 fixture is asserted
    # on every run: the test drives them through sp.stata, so no
    # ``sp.<name>(`` call appears in it for the scanners to find. Tolerances
    # are the 1e-9 default and the 1e-5 ML / SINGLE groups of the test.
    "ranksum": {
        "status": "bit-exact",
        "reference": "Stata 18 ranksum",
        "reference_versions": {"Stata": "18"},
        "tolerance": "z, rank sum and adjusted variance 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "signrank": {
        "status": "bit-exact",
        "reference": "Stata 18 signrank",
        "reference_versions": {"Stata": "18"},
        "tolerance": "z, positive rank sum and adjusted variance 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "kwallis": {
        "status": "bit-exact",
        "reference": "Stata 18 kwallis",
        "reference_versions": {"Stata": "18"},
        "tolerance": "chi-squared with and without ties 1e-5 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote. Stata builds kwallis's working variables in single precision, which bounds the gap."
        ),
    },
    "spearman": {
        "status": "bit-exact",
        "reference": "Stata 18 spearman",
        "reference_versions": {"Stata": "18"},
        "tolerance": "rho and p-value 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "ktau": {
        "status": "bit-exact",
        "reference": "Stata 18 ktau",
        "reference_versions": {"Stata": "18"},
        "tolerance": "tau-a, tau-b, score, its standard error and p-value 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "ksmirnov": {
        "status": "bit-exact",
        "reference": "Stata 18 ksmirnov",
        "reference_versions": {"Stata": "18"},
        "tolerance": "D statistics and p-values 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "median_test": {
        "status": "bit-exact",
        "reference": "Stata 18 median",
        "reference_versions": {"Stata": "18"},
        "tolerance": "chi-squared, its continuity-corrected form and p-value 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "robvar": {
        "status": "bit-exact",
        "reference": "Stata 18 robvar",
        "reference_versions": {"Stata": "18"},
        "tolerance": "W0, W50 and W10 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "oneway": {
        "status": "bit-exact",
        "reference": "Stata 18 oneway",
        "reference_versions": {"Stata": "18"},
        "tolerance": "F, sums of squares and Bartlett's test 1e-9 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote."
        ),
    },
    "influence_measures": {
        "status": "bit-exact",
        "reference": "Stata 18 predict after regress (rstandard, rstudent, cooksd, dfits, welsch, covratio, stdp, stdf, stdr) and dfbeta",
        "reference_versions": {"Stata": "18"},
        "tolerance": "mean and sd of each statistic over the sample 1e-9 rel; "
        "DFBETAs 1e-5 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote. dfbeta stores its results as float, which bounds the gap on DFBETAs."
        ),
    },
    "logit_gof": {
        "status": "bit-exact",
        "reference": "Stata 18 estat gof and estat gof, group()",
        "reference_versions": {"Stata": "18"},
        "tolerance": "chi-squared and degrees of freedom 1e-5 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote. Stata's logit stops at nrtolerance(1e-5); sp.logit iterates further."
        ),
    },
    "logit_influence": {
        "status": "bit-exact",
        "reference": "Stata 18 predict after logit (residuals, hat, rstandard, deviance, dx2, ddeviance, dbeta)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "mean and sd of each statistic over the sample 1e-5 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_kohler_kreuter_stata_parity.py",
            "tests/reference_parity/_fixtures/kk_syllabus_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture: the do-file kk_syllabus_reference.do is "
            "run through one sp.stata session on the committed synthetic "
            "file and every emitted r() / e() value is compared with what "
            "Stata 18 wrote. Stata's logit stops at nrtolerance(1e-5); sp.logit iterates further."
        ),
    },
    # MCMC diagnostics and Bayesian model averaging (Ramirez-Hassan pass,
    # 2026-10-06): deterministic functions of committed chains / data against
    # coda, BMA and BMS in bayes_mcmc_R.json. EXACT is 1e-9 in the test.
    "mcmc_summary": {
        "status": "bit-exact",
        "reference": "summary(coda::mcmc(x))",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "coda": "0.19.4.1"},
        "tolerance": "mean, sd, naive and time-series SE, quantiles 1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": (
            "Frozen-R fixture: a 4,000-draw chain of six series and a 1,237-draw prefix."
        ),
    },
    "mcmc_ess": {
        "status": "bit-exact",
        "reference": "coda::effectiveSize, coda::spectrum0.ar",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "coda": "0.19.4.1"},
        "tolerance": "1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": (
            "Frozen-R fixture: the same two chains; the AR order is chosen by AIC on both sides."
        ),
    },
    "hpd_interval": {
        "status": "bit-exact",
        "reference": "coda::HPDinterval",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "coda": "0.19.4.1"},
        "tolerance": "1e-9 rel at 95 and 80 percent",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": ("Frozen-R fixture: the same two chains."),
    },
    "geweke_diag": {
        "status": "bit-exact",
        "reference": "coda::geweke.diag",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "coda": "0.19.4.1"},
        "tolerance": "z-scores 1e-9 rel at (0.1, 0.5) and (0.2, 0.3)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": (
            "Frozen-R fixture: the same two chains; the short one has a length at which the window rounding matters."
        ),
    },
    "raftery_diag": {
        "status": "bit-exact",
        "reference": "coda::raftery.diag",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "coda": "0.19.4.1"},
        "tolerance": "burn-in, total and minimum length equal as integers; dependence factor equal after rounding to coda's three significant digits",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": ("Frozen-R fixture: three settings of (q, r, s) on the two chains."),
    },
    "heidel_diag": {
        "status": "bit-exact",
        "reference": "coda::heidel.diag",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "coda": "0.19.4.1"},
        "tolerance": "stationarity decision and start equal; p-value, mean and half-width 1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": ("Frozen-R fixture: two settings of (eps, pvalue) on the two chains."),
    },
    "gelman_rubin": {
        "status": "bit-exact",
        "reference": "coda::gelman.diag(transform = FALSE)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "coda": "0.19.4.1"},
        "tolerance": "point estimate and upper limit 1e-9 rel, with and without autoburnin",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": (
            "Frozen-R fixture: four chains of three series. The multivariate factor follows Brooks and Gelman (number of chains); coda has the number of parameters there, and the test rebuilds coda's value from the same eigenvalue."
        ),
    },
    "bma": {
        "status": "bit-exact",
        "reference": "BMS::bms (g-prior, enumeration); BMA::bic.glm; BMA::bicreg",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "BMS": "0.3.5",
            "BMA": "3.18.21",
        },
        "tolerance": "vs BMS: inclusion probabilities, posterior means and sds "
        "1e-9 abs for g = UIP, BRIC, RIC; vs bic.glm: model probabilities 1e-9 "
        "(logit, Poisson), means and sds 1e-6 with R's IRLS run to convergence "
        "(1e-5 at its default); vs bicreg: same models, BIC 1e-9 after rounding R-squared "
        "to bicreg's five decimals",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_bayes_mcmc_parity.py",
            "tests/reference_parity/_fixtures/bayes_mcmc_R.json",
        ],
        "note": (
            "Frozen-R fixture on a committed synthetic file with nine "
            "candidates. bicreg computes BIC from an R-squared rounded to "
            "five decimals, so its probabilities agree with the exact ones to "
            "about three digits; the test shows the rounding is the whole "
            "difference. Occam's window is also checked by brute force over "
            "all 512 models."
        ),
    },
    # ---- linear-model extensions (Ding, Linear Model and Extensions) ----
    #
    # One synthetic file, two frozen references: R (gee, MASS, leaps) in
    # linear_model_extensions_R.json and Stata 18 (xtgee, boxcox) in
    # linear_model_extensions_Stata.csv. Tolerances are the EXACT (1e-9)
    # and ITER (1e-6) constants of the asserting test.
    "gee": {
        "status": "bit-exact",
        "reference": "gee::gee (independence, exchangeable, AR-M); Stata 18 "
        "xtgee (independent, exchangeable, ar 1; with and without nmp)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "gee": "4.13.30",
            "Stata": "18",
        },
        "tolerance": "vs gee 1e-9 rel on coefficients, naive and robust SE, "
        "scale and alpha; vs xtgee 1e-6 rel (its convergence tolerance)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_linear_model_extensions_parity.py",
            "tests/reference_parity/_fixtures/linear_model_extensions_R.json",
            "tests/reference_parity/_fixtures/linear_model_extensions_Stata.csv",
        ],
        "note": (
            "Frozen fixtures on a committed synthetic panel (60 clusters of 4 "
            "to 12 rows), Gaussian, binomial and Poisson margins. xtgee, "
            "vce(robust) is the same sandwich times G/(G-1), and the test "
            "applies that factor. The AR(1) parameter has two moment "
            "estimators: corstr='ar1' is checked against xtgee, corstr='ar-m' "
            "against gee's AR-M."
        ),
    },
    "gam": {
        "status": "bit-exact",
        "reference": "mgcv::gam with s(x, bs = 'ps' | 'tp' | 're'), te(x, z), "
        "methods GCV.Cp and REML; summary.gam for the term tests",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "mgcv": "1.9.3",
        },
        "tolerance": (
            "at given smoothing parameters, Gaussian, binomial and Poisson: "
            "coefficients, SEs, edf, GCV / UBRE, scale, deviance and fitted "
            "values 1e-9 rel, predictions and term curves with SEs 1e-8; "
            "selected smoothing parameters 1e-6 rel; tensor, thin plate and "
            "random-effect terms 1e-9 at given parameters, 1e-6 under REML; "
            "term tests: ref.df 1e-9, p-values 5e-6 abs"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_linear_model_extensions_parity.py",
            "tests/reference_parity/_fixtures/linear_model_extensions_R.json",
        ],
        "note": (
            "Frozen-R fixture on the committed synthetic file. mgcv applies "
            "its sp to the difference penalty divided by S.scale; the test "
            "converts. REML scores are compared through the change between "
            "two parameter values, since they are defined up to a constant. "
            "by= smooths are checked the same way. The statistic of the term "
            "test depends on a sign choice that the p-value averages over; "
            "summary.gam prints one choice, so statistics agree to 12% only "
            "and are not part of the claim. The sandwich covariances "
            "are not part of this row: mgcv's differs by a finite-sample "
            "adjustment and is not used as a reference."
        ),
    },
    "ridge": {
        "status": "bit-exact",
        "reference": "MASS::lm.ridge",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "MASS": "7.3.65",
        },
        "tolerance": "coefficients, GCV, kHKB and kLW 1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_linear_model_extensions_parity.py",
            "tests/reference_parity/_fixtures/linear_model_extensions_R.json",
        ],
        "note": (
            "Frozen-R fixture: five penalties on the committed synthetic "
            "file; the same scaling (root-mean-square, divisor n) and GCV "
            "score as lm.ridge."
        ),
    },
    "boxcox": {
        "status": "bit-exact",
        "reference": "MASS::boxcox (profile); Stata 18 boxcox, model(lhsonly)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "MASS": "7.3.65",
            "Stata": "18",
        },
        "tolerance": (
            "profile log likelihood equal to MASS up to a constant (spread < "
            "1e-9); lambda 1e-7 abs, log likelihoods 1e-8 rel and LR statistics"
            " 1e-6 rel vs Stata"
        ),
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_linear_model_extensions_parity.py",
            "tests/reference_parity/_fixtures/linear_model_extensions_R.json",
            "tests/reference_parity/_fixtures/linear_model_extensions_Stata.csv",
        ],
        "note": (
            "Frozen fixtures: MASS drops the constants of the log "
            "likelihood, so the profile is compared up to a shift; Stata "
            "reports the full value, which is matched."
        ),
    },
    "best_subset": {
        "status": "bit-exact",
        "reference": "leaps::regsubsets(method = 'exhaustive')",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "leaps": "3.2",
        },
        "tolerance": "RSS and adjusted R2 of the best model of each size 1e-9 "
        "rel; Cp 1e-8 abs; the same variables at every size",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_linear_model_extensions_parity.py",
            "tests/reference_parity/_fixtures/linear_model_extensions_R.json",
        ],
        "note": (
            "Frozen-R fixture: seven candidates on the committed synthetic "
            "file. The search is also checked against brute-force "
            "enumeration with a forced regressor."
        ),
    },
    # ---- RD local randomization / power / multi-cutoff / honest CIs ----
    #
    # These six were graded `analytical-only` -- the grade whose published
    # definition is "no cross-package reference" -- while frozen fixtures
    # generated from the Cattaneo group's own R packages sat in
    # `_fixtures/` and tight equality assertions ran against them on every
    # test run. The evidence existed; only the bookkeeping was missing,
    # because `tests/reference_parity/REFERENCES.md` never listed these
    # three fixtures and this table is populated from that list. Under-
    # stating real evidence is the mirror image of over-claiming, and the
    # ledger has to be right in both directions.
    "rdrandinf": {
        "status": "bit-exact",
        "reference": "rdlocrand::rdrandinf 2.0 (Cattaneo, Titiunik & Vazquez-Bare)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdlocrand": "2.0",
        },
        "tolerance": "observed statistic & asymptotic p-value 1e-8 rel (observed 2.3e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rdlocrand_parity.py",
            "tests/reference_parity/_fixtures/rdlocrand_R.json",
        ],
        "note": (
            "Frozen-R fixture across three windows x three statistics. The "
            "randomization p-value is deliberately NOT pinned -- it is a draw "
            "from R's Mersenne stream, which Python cannot reproduce, so "
            "equality there would be a test passing for the wrong reason; it "
            "is checked by its sampling behaviour instead. The deterministic "
            "quantities are what carry this grade. Regenerate via "
            "_generate_rdlocrand_R.R."
        ),
    },
    "rdwinselect": {
        "status": "bit-exact",
        "reference": "rdlocrand::rdwinselect 2.0 (Cattaneo, Titiunik & Vazquez-Bare)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdlocrand": "2.0",
        },
        "tolerance": (
            "window grid 1e-12 rel (observed 0); per-window counts Nl / Nr "
            "asserted as exact integer equality"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rdlocrand_parity.py",
            "tests/reference_parity/_fixtures/rdlocrand_R.json",
        ],
        "note": (
            "The counts assertion is what makes this a data-dependent claim: "
            "the window grid alone is fixed by wmin/wstep and would agree "
            "with any sample. Adding it exposed that the function had no "
            "missing-data handling and was running on up to 20% more rows "
            "per window than rdlocrand; all twelve counts match exactly now. "
            "Balance p-values are randomization-based and excluded."
        ),
    },
    "rdpower": {
        "status": "bit-exact",
        "reference": "rdpower::rdpower 3.0 (Cattaneo, Titiunik & Vazquez-Bare)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdpower": "3.0",
        },
        "tolerance": "robust bias-corrected SE & power 1e-8 rel (observed 4.2e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rdlocrand_parity.py",
            "tests/reference_parity/_fixtures/rdlocrand_R.json",
        ],
        "note": (
            "Data mode: R's rdpower(data=) is rdrobust's robust SE plus the "
            "power formula, so this pins the whole chain rather than the "
            "closed form on top of it. Three effect sizes."
        ),
    },
    "rdsampsi": {
        "status": "bit-exact",
        "reference": "rdpower::rdsampsi 3.0 (Cattaneo, Titiunik & Vazquez-Bare)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdpower": "3.0",
        },
        "tolerance": (
            "required sample sizes n_left / n_right / n_total asserted as "
            "exact integer equality (no tolerance)"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rdlocrand_parity.py",
            "tests/reference_parity/_fixtures/rdlocrand_R.json",
        ],
        "note": (
            "Data mode, added in 1.27.0 so the reference call has a "
            "counterpart at all. Two details decide the answer and neither "
            "survives a tolerance band: the sample size is ceilinged inside "
            "the Newton-Raphson solve rather than at the end, and the sides "
            "are allocated by sqrt(variance) rather than by observed counts "
            "-- allocating by counts reproduces the total to ~1% while "
            "splitting the sides wrong."
        ),
    },
    "rd_honest": {
        "status": "bit-exact",
        "reference": "RDHonest::RDHonest 1.0.1.9000 (Armstrong & Kolesar)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "RDHonest": "1.0.1.9000",
        },
        "tolerance": (
            "estimate / std.error / maximum.bias / conf.low / conf.high "
            "1e-9 rel at fixed bandwidth; 1e-6 rel when the bandwidth and M "
            "are selected"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rdhonest_parity.py",
            "tests/reference_parity/_fixtures/rdhonest_R.json",
        ],
        "note": (
            "The two tiers are the honest split: the fixed-bandwidth "
            "interval is a deterministic function of the design, while the "
            "selected bandwidth and curvature bound come from an "
            "optimisation whose convergence path differs across "
            "implementations."
        ),
    },
    "rdmc": {
        "status": "bit-exact",
        "reference": "rdmulti::rdmc 2.0.0 (Cattaneo, Titiunik, Vazquez-Bare & Keele)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdmulti": "2.0.0",
        },
        "tolerance": (
            "per-cutoff coefficients, robust coefficients, robust SEs and "
            "the pooled weighted estimate 1e-9 rel; selected bandwidths "
            "1e-5 rel"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rdmulti_parity.py",
            "tests/reference_parity/_fixtures/rdmulti_R.json",
        ],
        "note": (
            "Pins the per-unit-cutoff estimator R's rdmc actually "
            "implements, in which cutoff c is identified only from the "
            "units assigned to c. Bandwidths carry the looser tier because "
            "they are selected rather than closed-form."
        ),
    },
    "panel_qtet": {
        "status": "bit-exact",
        "reference": "qte::panel.qtet 1.3.1 (Callaway & Li 2019)",
        "tolerance": (
            "all 19 quantiles: abs < 1e-8 (observed 6.8e-12); ATT abs < 1e-6. "
            "panel.qtet composes ordinary ecdf evaluations and type-7 "
            "quantiles, both of which have exact numpy equivalents, so this "
            "is machine-precision agreement rather than a tolerance band."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_panel_qtet_parity.py",
            "tests/reference_parity/_fixtures/qte_panel_qtet_nocov_R.json",
            "tests/reference_parity/test_qte21_parity.py",
            "tests/reference_parity/_fixtures/qte21_R.json",
        ],
        "note": (
            "Frozen-R fixture on qte::lalonde.psid.panel. Was reported as "
            "analytical-only because the promotion table did not list it, "
            "not because the evidence was missing. quantile_type=1 matches "
            "qte::panel_qtt 2.1.0 (type-1 quantiles) at rel 3.4e-16 on "
            "lalonde and a continuous synthetic panel (qte21_R.json)."
        ),
    },
    "qdid": {
        "status": "aligned",
        "reference": "qte::qdid / qte::mdid 2.1.0",
        "tolerance": (
            "19 quantiles, max deviation / scale < 1e-10 (observed 4.7e-16 "
            "for qdid, 4.6e-15 for method='mdid') on lalonde earnings and a "
            "continuous synthetic panel."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_qdid_parity.py",
            "tests/reference_parity/_fixtures/qte_lalonde_panel.csv",
            "tests/reference_parity/test_qte21_parity.py",
            "tests/reference_parity/_fixtures/qte21_R.json",
            "tests/reference_parity/test_qdid_ddid2_parity.py",
            "tests/reference_parity/_fixtures/qte21_ddid_R.json",
            "tests/reference_parity/test_qdid_qte131_parity.py",
            "tests/reference_parity/_fixtures/qte131_R.json",
        ],
        "note": (
            "Frozen-R fixtures. quantile_type=7 reproduces qte::QDiD 1.3.1 "
            "to machine precision (qte_panel_R.json). quantile_type=None, "
            "the default through 1.63, is no other program's rule and is "
            "within 8% of the mean effect of 1.3.1. "
            "method='mdid' with 7 reproduces qte::MDiD 1.3.1 at rel 3.8e-13 "
            "(qte131_R.json). method='ddid2' (Callaway, Li and Oka 2018) "
            "reproduces qte::ddid 2.1.0 at rel 1.2e-15 with quantile_type=1 "
            "and qte::ddid2 1.3.1 at rel 6.9e-15 with 7. The bootstrap "
            "SEs of ddid2 agree with 2,000 qte draws within Monte Carlo error; "
            "those of the other methods are not compared."
        ),
    },
    "qte": {
        "status": "aligned",
        "reference": "qte::ci.qte / qte::ci.qtet 1.3.1 (Firpo 2007)",
        "tolerance": (
            "max relative deviation < 0.01 on lalonde.exp / lalonde.psid. "
            "Both sides minimise the same weighted check function; R's "
            "BMisc::weighted_quantile uses a golden-section search whose "
            "answer on a plateau is an optimiser artifact, so point-value "
            "equality is not asserted."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_firpo_qte_parity.py",
            "tests/reference_parity/_fixtures/qte_firpo_R.json",
        ],
        "note": (
            "Frozen-R fixture on the qte package's own lalonde.exp and "
            "lalonde.psid samples."
        ),
    },
    "cbps": {
        "status": "aligned",
        "reference": "CBPS::CBPS 0.24 (Imai & Ratkovic 2014)",
        "tolerance": "All twelve fits (ATE / ATT, over / exact, three data sets) against CBPS with its optimiser run to convergence: 1e-6 (observed 2e-14 exact, 2.9e-7 over); against CBPS as shipped rel 7e-4 on three fits, and not comparable for the over-identified ATT, where it stops far from its own minimum",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_cbps_R_parity.py",
            "tests/reference_parity/test_matching_r_parity.py",
            "tests/reference_parity/_fixtures/matching_R.json",
        ],
        "note": (
            "Frozen-R fixture on MatchIt::lalonde. Just-identified CBPS "
            "additionally balances to <1e-6 |SMD| where CBPS::CBPS leaves "
            "~1e-3. See tests/reference_parity/REFERENCES.md."
        ),
    },
    "ebalance": {
        "status": "bit-exact",
        "reference": "ebal::ebalance 0.2.1 (Hainmueller 2012)",
        "tolerance": "ATT 1e-6 rel (observed 3.2e-7); moment gap <= 1e-10",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_matching_r_parity.py",
            "tests/reference_parity/_fixtures/matching_R.json",
        ],
        "note": (
            "Frozen-R fixture on MatchIt::lalonde. StatsPAI solves the "
            "entropy-balancing dual to a true stationary point (relative "
            "moment gap ~1e-15) where ebal stops around 1e-7."
        ),
    },
    "overlap_weights": {
        "status": "bit-exact",
        "reference": "WeightIt::weightit 1.7.0 (method='glm'), R 4.5.2",
        "reference_versions": {"R": "4.5.2", "WeightIt": "1.7.0"},
        "tolerance": (
            "All four estimands of the shared-propensity family (Li, Li & "
            "Li 2019 Table 1) relative to WeightIt: ATO 2.5e-14, ATE "
            "4.1e-14, ATT 2.3e-14, ATC 4.1e-14. The propensity score itself "
            "matches R glm(family=binomial) to 2.6e-14 absolute."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_overlap_weights_r_parity.py",
            "tests/reference_parity/_fixtures/overlap_weights_R.json",
        ],
        "note": (
            "Frozen-R fixture. Promoting this required fixing the estimator: "
            "overlap_weights fitted a *penalised* logit "
            "(sklearn LogisticRegression C=1e6) while the rest of the "
            "matching module used the unpenalised MLE, so one package gave "
            "two propensity scores for the same specification. The "
            "overlap-weight exact-balance property is derived at the "
            "unpenalised score equations, so this was a theory mismatch, not "
            "only a parity gap."
        ),
    },
    "sqreg": {
        "status": "bit-exact",
        "reference": "R quantreg::rq (Barrodale-Roberts), Koenker 2005",
        "reference_versions": {"quantreg": "see sqreg_R.json provenance"},
        "tolerance": (
            "Coefficients 1e-10 rel (observed 1.5e-13) against quantreg::rq at "
            "tau = 0.25 / 0.50 / 0.75. Standard errors 1e-10 rel against "
            "summary.rq(se = 'nid') with vce='nid'. The default is Stata qreg's"
            " (fitted sparsity); it differs from R's se='iid' by one scalar per"
            " quantile, the sparsity estimate, constant across coefficients to "
            "6e-16."
        ),
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_sqreg_parity.py",
            "tests/reference_parity/test_parts_m1_misc_parity.py",
        ],
        "note": (
            "Promoted in 1.27.0 by removing a defect rather than by "
            "loosening anything: sp.sqreg rounded its returned coefficients "
            "to four decimals -- in the value, not for display -- which "
            "capped agreement at 7.8e-03 on a coefficient of order 1e-3. "
            "The previous test recorded that ceiling as the estimator's "
            "accuracy and stayed at the analytical tier because of it. The "
            "default standard errors are those of Stata qreg, vce(iid)."
        ),
    },
    "centrality": {
        "status": "aligned",
        "reference": "R igraph degree / betweenness / closeness / page_rank / eigen_centrality",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "degree, betweenness (normalised and raw), closeness and PageRank at 1e-10 on Zachary's karate club. The eigenvector column is L2-normalised (networkx) where igraph max-scales it: the ratio is constant across nodes to 1e-14, so it is the same vector under a documented normalisation."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "closeness_centrality": {
        "status": "bit-exact",
        "reference": "Wasserman-Faust closeness from R igraph::distances",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Exact (0.0) on a disconnected graph with three blocks and three isolates -- the case the correction exists for; the connected-graph values also match igraph::closeness(normalized = TRUE) to 1e-10."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "pagerank": {
        "status": "bit-exact",
        "reference": "R igraph::page_rank (damping 0.85)",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": ("5e-12 undirected, 1e-12 directed."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "transitivity": {
        "status": "bit-exact",
        "reference": "R igraph::transitivity(type = 'global')",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": ("Exact on karate."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "assortativity": {
        "status": "bit-exact",
        "reference": "R igraph::assortativity_degree",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": ("1.2e-16 on karate."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "reciprocity": {
        "status": "bit-exact",
        "reference": "R igraph::reciprocity",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": ("Exact on a 40-node directed graph."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "network_modularity": {
        "status": "bit-exact",
        "reference": "R igraph::modularity",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Exact for a fixed split and for igraph's own fast-greedy partition."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "network_components": {
        "status": "bit-exact",
        "reference": "R igraph::components",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Counts and sizes exact on a disconnected graph; weak and strong counts on the directed graph."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "network_summary": {
        "status": "bit-exact",
        "reference": "R igraph edge_density / diameter / mean_distance / transitivity",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Density, diameter, mean path length, transitivity and assortativity exact; average clustering matches igraph::transitivity(type = 'average', isolates = 'zero'), the convention used here."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "bonacich_power": {
        "status": "bit-exact",
        "reference": "R igraph::power_centrality and sna::bonpow",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": ("3.9e-16 against igraph and 5.8e-16 against sna at beta = 0.1."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "katz_centrality": {
        "status": "bit-exact",
        "reference": "R igraph::alpha_centrality",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "7.1e-16 with normalized = False (normalized = True L2-scales the same vector)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "netlm": {
        "status": "bit-exact",
        "reference": "R sna::netlm",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Coefficients 2e-15 directed and undirected. QAP p-values are permutation draws and are not compared."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "netlogit": {
        "status": "bit-exact",
        "reference": "R sna::netlogit",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Coefficients 1.4e-9 (IRLS on both sides). QAP p-values are permutation draws and are not compared."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "ergm": {
        "status": "bit-exact",
        "reference": "R ergm::ergm(estimate = 'MPLE')",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Coefficients 2e-16 to 7e-13 for edges + triangle + nodematch + nodecov + absdiff (undirected) and edges + mutual (directed); standard errors 2e-8 (directed) and <= 3.2e-7 (undirected), inside the 1e-6 budget."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "dyadic_regression": {
        "status": "bit-exact",
        "reference": "R dyadRobust (Aronow-Samii-Assenova dyadic-robust variance)",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Coefficients 7e-16 and standard errors 2e-15 on undirected and directed dyads, after the 1.28.0 fix to the shared-member weighting; also asserted against a brute-force construction of the definition."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "karate_club": {
        "status": "bit-exact",
        "reference": "R igraph::make_graph('Zachary')",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": ("Adjacency matrix identical."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "florentine_families": {
        "status": "bit-exact",
        "reference": "R ergm flomarriage",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "The 20 marriage ties are identical edge for edge; the Pucci isolate is omitted (15 nodes against 16), which is documented."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "hits": {
        "status": "aligned",
        "reference": "R igraph::hits_scores",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "Hub and authority vectors are igraph's up to normalisation: L1 here (documented), max = 1 in igraph; the ratio is constant across nodes to 1e-11."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "community_detection": {
        "status": "aligned",
        "evidence_grade": "T3",
        "reference": "R igraph::cluster_louvain (T3: randomised on both sides)",
        "reference_versions": {
            "igraph": "2.3.3",
            "sna": "2.8",
            "ergm": "4.12.0",
            "dyadRobust": "0.0.1.0001",
        },
        "tolerance": (
            "T3, not T2: 200 seeded runs on karate have mean modularity within four combined standard errors of igraph's 200 runs (0.4157 vs 0.4145), and both reach the same maximum, 0.41979, the known optimum for this graph."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_network_parity.py"],
        "note": (
            "Added in 1.28.0 by the network sweep. One defect: sp.dyadic_regression weighted each pair of dyads by the NUMBER of members they share instead of whether they share one, double-counting (i, j) with (j, i) on directed data (1.8% on the SEs). One reference bug: dyadRobust recodes ego / alter inside a single dplyr::mutate(), whose sequential evaluation builds the alter codes from the already-recoded ego column; the fixture passes ids for which that recode is the identity and asserts the precondition. Louvain is compared as a 200-seed distribution -- a single-seed comparison looked like a 1% shortfall and was not one."
        ),
    },
    "moran": {
        "status": "bit-exact",
        "reference": "R spdep::moran.test (randomisation null)",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "I 1.9e-15, expectation, variance and z all at 1e-15 on the row-standardised lattice."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "moran_local": {
        "status": "bit-exact",
        "reference": "R spdep::localmoran",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": ("Every Ii at 8.1e-15."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "geary": {
        "status": "bit-exact",
        "reference": "R spdep::geary.test",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "C 2.0e-15. The closed-form variance and z are new in 1.27.0 (they were NaN whenever permutations=0) and match both spdep nulls at 1.5e-14: randomisation (with the m4/m2^2 term) and normality."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "getis_ord_g": {
        "status": "bit-exact",
        "reference": "R spdep::globalG.test (binary weights)",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "G 5.4e-16. Binary weights, which is what spdep recommends for this statistic."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "getis_ord_local": {
        "status": "bit-exact",
        "reference": "R spdep::localG",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "Gi* 1.7e-14; Gi 4.3e-13 after the star=False branch stopped borrowing Gi*'s standardisation."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "join_counts": {
        "status": "bit-exact",
        "reference": "R spdep::joincount.multi (binary weights)",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "BB, WW and BW all exact. A reference-free guard also asserts BB + WW + BW = S0/2, the identity the BW defect violated (70.75 against 50)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "lm_tests": {
        "status": "bit-exact",
        "reference": "R spdep::lm.RStests",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "All five statistics and their p-values at 1e-9. Before the fix: LM_err 39.47 against 19.58, and Robust_LM_err 20.49 (p=6e-6) against 0.0397 (p=0.84) -- the Anselin lag-vs-error decision rule, reversed."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "moran_residuals": {
        "status": "bit-exact",
        "reference": "R spdep::lm.morantest",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "Statistic 5e-16; the p-value at 1e-7 once X is supplied so the Cliff-Ord regression-residual null can be formed. Both spdep alternatives are recorded because lm.morantest defaults to one-sided."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "slx": {
        "status": "bit-exact",
        "reference": "R spatialreg::lmSLX",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": ("Every coefficient at 1e-10."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "sac": {
        "status": "bit-exact",
        "reference": "R spatialreg::sacsarlm",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "rho and lambda at 1e-5, slope coefficients at 1e-6 -- a bounded two-parameter ML line search on both sides."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "impacts": {
        "status": "bit-exact",
        "reference": "R spatialreg::impacts on a lagsarlm fit",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "Direct, indirect and total at 1e-6, inheriting the SAR rho's own agreement."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "knn_weights": {
        "status": "bit-exact",
        "reference": "R spdep::knearneigh + knn2nb",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": (
            "Neighbour sets identical for all 120 points, k=4, on a random point set chosen so no distance ties make the answer non-unique."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "distance_band": {
        "status": "bit-exact",
        "reference": "R spdep::dnearneigh",
        "reference_versions": {"spdep": "1.4.2", "spatialreg": "1.4.3"},
        "tolerance": ("Neighbour sets identical for all 120 points at a 0.25 radius."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_spdep_parity.py"],
        "note": (
            "Added in 1.27.0 by the spdep sweep, which found four correctness defects on the way: sp.lm_tests computed the wrong trace term AND built the lag statistic from W y instead of W X beta (both times the comment above the line named the right formula); sp.join_counts halved the double sum for BB and WW but not BW, breaking BB + WW + BW = S0/2; sp.getis_ord_local(star=False) standardised Gi with Gi*'s whole-sample moments; and sp.moran_residuals used the raw-variable null for OLS residuals. Weight style is not incidental here -- sp.W is binary until w.transform = 'R' while spdep's nb2listw defaults to row-standardised, and the fixture emits both so each statistic is compared under the style its reference uses."
        ),
    },
    "anderson_rubin_test": {
        "status": "bit-exact",
        "reference": "R ivmodel::AR.test",
        "reference_versions": {"ivmodel": "1.9.1", "car": "3.1.5", "metafor": "5.0.1"},
        "tolerance": (
            "Statistic 1.1e-15, p-value 1.2e-13, degrees of freedom exact, and the analytic AR confidence set 1.2e-14."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_weakiv_meta_parity.py"],
        "note": (
            "Added in 1.27.0 by the weak-IV / diagnostics sweep, which found two defects: sp.vif returned VIF rounded to two decimals and 1/VIF to four (in the frame, not a display -- the conventional threshold of 10 was being decided in the fourth significant digit), and the grid-inversion confidence sets reported the extreme grid point still inside the acceptance region as the endpoint, biasing every interval inward by up to one grid step. sp.anderson_rubin_test computed the same AR interval analytically all along, so the package disagreed with itself about one quantity by 8e-3."
        ),
    },
    "anderson_rubin_ci": {
        "status": "bit-exact",
        "reference": "R ivmodel::AR.test confidence set",
        "reference_versions": {"ivmodel": "1.9.1", "car": "3.1.5", "metafor": "5.0.1"},
        "tolerance": (
            "Both endpoints at 5e-15 after the boundary bisection replaced the grid-point endpoints (previously 8.1e-3 / 4.9e-3). A reference-free test also asserts the two AR entry points agree with each other and that neither endpoint lands exactly on a grid node."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_weakiv_meta_parity.py"],
        "note": (
            "Added in 1.27.0 by the weak-IV / diagnostics sweep, which found two defects: sp.vif returned VIF rounded to two decimals and 1/VIF to four (in the frame, not a display -- the conventional threshold of 10 was being decided in the fourth significant digit), and the grid-inversion confidence sets reported the extreme grid point still inside the acceptance region as the endpoint, biasing every interval inward by up to one grid step. sp.anderson_rubin_test computed the same AR interval analytically all along, so the package disagreed with itself about one quantity by 8e-3."
        ),
    },
    "vif": {
        "status": "bit-exact",
        "reference": "R car::vif",
        "reference_versions": {"ivmodel": "1.9.1", "car": "3.1.5", "metafor": "5.0.1"},
        "tolerance": (
            "2.0e-16 on every variance inflation factor, once the returned values stopped being rounded to two decimals."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_weakiv_meta_parity.py"],
        "note": (
            "Added in 1.27.0 by the weak-IV / diagnostics sweep, which found two defects: sp.vif returned VIF rounded to two decimals and 1/VIF to four (in the frame, not a display -- the conventional threshold of 10 was being decided in the fourth significant digit), and the grid-inversion confidence sets reported the extreme grid point still inside the acceptance region as the endpoint, biasing every interval inward by up to one grid step. sp.anderson_rubin_test computed the same AR interval analytically all along, so the package disagreed with itself about one quantity by 8e-3."
        ),
    },
    "meta_analysis": {
        "status": "bit-exact",
        "reference": "R metafor::rma (method='FE' and 'DL')",
        "reference_versions": {"ivmodel": "1.9.1", "car": "3.1.5", "metafor": "5.0.1"},
        "tolerance": (
            "6.2e-16 across all nine reported quantities: fixed and random pooled effect and standard error, tau^2, Cochran Q and its p-value, I^2 and H^2. REML is not implemented here, which is a capability gap rather than a disagreement."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_weakiv_meta_parity.py"],
        "note": (
            "Added in 1.27.0 by the weak-IV / diagnostics sweep, which found two defects: sp.vif returned VIF rounded to two decimals and 1/VIF to four (in the frame, not a display -- the conventional threshold of 10 was being decided in the fourth significant digit), and the grid-inversion confidence sets reported the extreme grid point still inside the acceptance region as the endpoint, biasing every interval inward by up to one grid step. sp.anderson_rubin_test computed the same AR interval analytically all along, so the package disagreed with itself about one quantity by 8e-3."
        ),
    },
    "conditional_lr_ci": {
        "status": "aligned",
        "reference": "R ivmodel::CLR",
        "reference_versions": {"ivmodel": "1.9.1"},
        "tolerance": "Endpoints of the integrated conditional likelihood-ratio set 1e-6 rel against ivmodel (observed 1.5e-7); the simulated version converges to them as n_sim grows",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_weakiv_meta_parity.py"],
        "note": (
            "Added in 1.27.0 by the weak-IV / diagnostics sweep, which found two defects: sp.vif returned VIF rounded to two decimals and 1/VIF to four (in the frame, not a display -- the conventional threshold of 10 was being decided in the fourth significant digit), and the grid-inversion confidence sets reported the extreme grid point still inside the acceptance region as the endpoint, biasing every interval inward by up to one grid step. sp.anderson_rubin_test computed the same AR interval analytically all along, so the package disagreed with itself about one quantity by 8e-3."
        ),
    },
    "jwdid": {
        "status": "bit-exact",
        "reference": "Stata 18 jwdid ..., method(ppmlhdfe) + estat simple",
        "reference_versions": {"Stata": "18 MP", "jwdid": "2.2", "ppmlhdfe": "2.3.3"},
        "tolerance": (
            "Link-scale simple ATT 1e-9 and its SE 1e-7 relative (observed <= 3e-14 and <= 3e-11); response-scale ATT and its default (response_se='margins') SE 1e-6 (Stata margins takes numerical derivatives; observed <= 2e-7). Sixteen specifications: every hettype(), never, i.xcat / xc covariates, over(xcat), and exovar(i.year#i.xcat), never exovar(i.year#i.xcat), exovar(c.xc#i.xcat)."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_jwdid_Stata_parity.py"],
        "note": (
            "Stata option names over sp.etwfe(fe='unit'). The exovar() fixture pinned the factor-term rule: a # product keeps every cell (Stata keeps them without the main effects) and the estimator omits the collinear ones; dropping base levels there, as for a lone i.v, gave c.xc#i.xcat two slopes instead of three and a 0.27% different ATT."
        ),
    },
    "panel_fgls": {
        "status": "bit-exact",
        "reference": "Stata 18 xtgls, panels(hetero)",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "6.3e-16 on every coefficient and 7.0e-16 on every standard error against the two-step default, and 4.7e-08 against `xtgls, igls` for the iterated variant. A reference-free test also asserts the two are distinct estimators, so a silent return to iterating fails."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_panel_stata_parity.py"],
        "note": (
            "Added in 1.27.0 by the panel sweep, which found two defects. sp.panel_fgls iterated its variance estimates unconditionally -- that is Stata's `igls` option, not the default xtgls -- while its docstring claimed equivalence to the plain command (2.8% on the slope); the default is now two-step and `igls=True` keeps the old estimator under its own name. sp.panel_logit / sp.panel_probit with method='re' built their design from the regressor list alone, which is right for conditional FE logit and wrong for RE, so both were fitted with NO intercept and every slope was biased. What identified it was the gap's stubbornness -- 0.39% at 12 and at 30 quadrature points -- rather than its size."
        ),
    },
    "panel_logit": {
        "status": "bit-exact",
        "reference": "Stata 18 xtlogit, re",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "Estimates, standard errors, sigma_u and rho 1e-8 rel and the log-"
            "likelihood 1e-11 rel (observed 1.7e-10) at 12 mean-variance "
            "adaptive nodes, the default of both, and at 60"
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_panel_stata_parity.py"],
        "note": (
            "Added in 1.27.0 by the panel sweep, which found two defects. sp.panel_fgls iterated its variance estimates unconditionally -- that is Stata's `igls` option, not the default xtgls -- while its docstring claimed equivalence to the plain command (2.8% on the slope); the default is now two-step and `igls=True` keeps the old estimator under its own name. sp.panel_logit / sp.panel_probit with method='re' built their design from the regressor list alone, which is right for conditional FE logit and wrong for RE, so both were fitted with NO intercept and every slope was biased. What identified it was the gap's stubbornness -- 0.39% at 12 and at 30 quadrature points -- rather than its size."
        ),
    },
    "panel_probit": {
        "status": "bit-exact",
        "reference": "Stata 18 xtprobit, re",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "Estimates, standard errors, sigma_u and rho 1e-8 rel and the log-"
            "likelihood 1e-11 rel (observed 1.3e-10) at 12 mean-variance "
            "adaptive nodes, the default of both, and at 60"
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_panel_stata_parity.py"],
        "note": (
            "Added in 1.27.0 by the panel sweep, which found two defects. sp.panel_fgls iterated its variance estimates unconditionally -- that is Stata's `igls` option, not the default xtgls -- while its docstring claimed equivalence to the plain command (2.8% on the slope); the default is now two-step and `igls=True` keeps the old estimator under its own name. sp.panel_logit / sp.panel_probit with method='re' built their design from the regressor list alone, which is right for conditional FE logit and wrong for RE, so both were fitted with NO intercept and every slope was biased. What identified it was the gap's stubbornness -- 0.39% at 12 and at 30 quadrature points -- rather than its size."
        ),
    },
    "etregress": {
        "status": "bit-exact",
        "reference": "Stata 18 MP official `etregress` (Maddala 1983 model)",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "Two-step: 5e-9 on every coefficient and every standard error, "
            "including the Heckman correction for the estimated first stage. "
            "ML: coefficients and OIM, robust and clustered standard errors "
            "1e-6 rel (observed 1.2e-8) against Stata run with "
            "nrtolerance(1e-14); its default rule stops 2e-5 short of the "
            "maximum. vce(robust) carries Stata's N/(N-1) meat factor and "
            "vce(cluster) its g/(g-1)."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_etregress_stata_parity.py"],
        "note": (
            "Added in 1.27.0 alongside three correctness fixes this "
            "comparison found: `method='mle'` ran a verbatim copy of the "
            "two-step branch (10.7% on the treatment effect), the two-step "
            "reported uncorrected OLS standard errors (11.2% too small), "
            "and `robust=` / `cluster=` were accepted and never used. The "
            "pre-existing analytical test could not see any of it -- a "
            "two-step also recovers delta on a known DGP."
        ),
    },
    "ivprobit": {
        "status": "bit-exact",
        "reference": "Stata 18 MP official `ivprobit` (ML and Newey two-step)",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "Every block at 1e-6. Observed: Newey two-step coefficients and "
            "standard errors 3e-10 to 2e-8 with one and with two endogenous "
            "regressors; maximum likelihood coefficients 9e-9 or better, "
            "standard errors 4e-8 or better under vce(oim), vce(robust) and "
            "vce(cluster), log-likelihood to 1e-8; the Wald test of "
            "exogeneity and the model Wald chi2 at the same level. The "
            "do-file tightens Stata's ml stopping rule (nrtolerance 1e-13): "
            "at Stata's default the ML blocks differ by up to 3e-6, which "
            "is the stopping rule and not the likelihood."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_ivprobit_ivtobit_stata_parity.py"],
        "note": (
            "Added with the estimator. Ancillary parameters are reported "
            "under Stata's names (/athrho2_1, /lnsigma2, ...) by the delta "
            "method from an unconstrained Cholesky parametrisation. "
            "micsr::ivldv (Croissant 2025) was the textbook prompt; its "
            "minimum chi-squared method errors out in micsr 0.1-5, so Stata "
            "is the only reference."
        ),
    },
    "ivtobit": {
        "status": "bit-exact",
        "reference": "Stata 18 MP official `ivtobit` (ML and Newey two-step)",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "Every block at 1e-6. Observed: Newey two-step 4e-13 to 1e-11 "
            "(left-censored, two-limit, two endogenous regressors); maximum "
            "likelihood coefficients 8e-14 or better and standard errors "
            "8e-8 or better under vce(oim), vce(robust) and vce(cluster), "
            "log-likelihood to 1e-8; both Wald statistics at the same "
            "level. Stata's ml stopping rule is tightened in the do-file "
            "(see ivprobit)."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_ivprobit_ivtobit_stata_parity.py"],
        "note": "Added with the estimator; shares its likelihood code with ivprobit.",
    },
    "ivpoisson": {
        "status": "bit-exact",
        "reference": "Stata 18 MP official `ivpoisson gmm`",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "Every block at 1e-6 on coefficients, standard errors and "
            "Hansen's J. Observed 5e-15 to 2e-7 across additive and "
            "multiplicative errors, one-step, two-step and iterated GMM, "
            "exact and over-identification, and robust, cluster and "
            "unadjusted weight matrices, including wmatrix() set apart "
            "from vce(). The residual is Stata's stopping rule for the GMM "
            "criterion."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_ivpoisson_stata_parity.py"],
        "note": (
            "Added with the estimator. One-step J is divided by the error "
            "variance as Stata does; it is chi-squared only under "
            "homoskedastic moments and the result says so. "
            "`ivpoisson cfunction` has no counterpart."
        ),
    },
    "nlogit": {
        "status": "bit-exact",
        "reference": (
            "Stata 18 MP official `nlogit` (RUM-consistent); R mlogit "
            "`mlogit(nests = ...)`"
        ),
        "reference_versions": {"Stata": "18 MP", "mlogit": "2.0.0"},
        "tolerance": (
            "Stata, every block at 1e-6: coefficients 1e-10, standard "
            "errors 4e-8 under vce(oim) and 8e-8 under vce(robust) and "
            "vce(cluster), log-likelihood 1e-11, LR test of IIA 1e-12. R: "
            "coefficients at 1e-6 and log-likelihoods at 1e-8 with "
            "separate dissimilarity parameters, a common one, and no "
            "constants."
        ),
        "sides": ["py", "Stata", "R"],
        "test": ["tests/reference_parity/test_nlogit_parity.py"],
        "note": (
            "Added with the estimator. mlogit's standard errors differ "
            "from Stata's by up to 4% at the same estimates; StatsPAI's "
            "come from the exact Hessian and equal Stata's, and the test "
            "asserts both. Two-level trees only."
        ),
    },
    "etpoisson": {
        "status": "bit-exact",
        "reference": "Stata 18 MP official `etpoisson` and `margins`",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": (
            "Every block at 1e-6; observed 3e-15 on coefficients, 8e-11 on "
            "standard errors, with 24 and 64 Gauss-Hermite points, under "
            "vce(oim), vce(robust) and vce(cluster). Log-likelihood to "
            "1e-8, the Wald test of independent equations at 1e-6. The ATE "
            "on the count scale and the two potential-outcome means agree "
            "with `margins r.d` and `margins d` to 1e-9, the delta-method "
            "standard error of the ATE to 1e-6."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_etpoisson_stata_parity.py"],
        "note": (
            "Added with the estimator. Both sides use plain (non-adaptive) "
            "Gauss-Hermite quadrature with the same number of points, "
            "which is why the agreement is at machine precision; the "
            "estimates themselves move in the fifth digit between 24 and "
            "64 points."
        ),
    },
    "vuong": {
        "status": "bit-exact",
        "reference": (
            "R pscl 1.5.9 `vuong`, on glm, MASS::glm.nb, zeroinfl and hurdle "
            "fits; Stata 18 MP `zip` / `zinb`, forcevuong"
        ),
        "reference_versions": {"pscl": "1.5.9", "Stata": "18 MP"},
        "tolerance": (
            "Raw, AIC-corrected and BIC-corrected statistics at 1e-6 on "
            "five model pairs (observed 6e-8 at worst, which is where R's "
            "optimisers stopped); the per-observation log-likelihoods "
            "under them at 1e-7 against R's own densities. pscl::vuong "
            "only prints, so the statistic is rebuilt in the R script and "
            "checked against the printed lines. Stata's forcevuong "
            "statistic for the two zero-inflated pairs agrees at 1e-6 "
            "(observed 2e-10 and 1e-9)."
        ),
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_vuong_pscl_parity.py"],
        "note": (
            "pscl counts parameters with length(coef()), which leaves a "
            "negative binomial dispersion out. Its corrected statistics "
            "differ from StatsPAI's when exactly one model of a pair is "
            "negative binomial; the test reproduces pscl's print from its "
            "count and asserts the two differ. The same comparison found "
            "that the statistic sp.zip_model and sp.zinb reported on their "
            "own used a comparison model that was not a maximum of its "
            "likelihood (13.4 where the test is 8.69)."
        ),
    },
    "cmtest": {
        "status": "bit-exact",
        "reference": "R micsr 0.1-5 `cmtest` (Croissant 2025, Microeconometrics with R)",
        "reference_versions": {"micsr": "0.1-5"},
        "tolerance": (
            "Tobit: normality, heteroskedasticity, skewness and kurtosis "
            "statistics, Hessian form and outer-product form, at 1e-9 "
            "(observed 4e-11 to 4e-16). Probit: 1e-6 (observed 8e-7 and "
            "4e-8); micsr::binomreg stops 1e-8 short of the probit optimum "
            "and the statistic inherits it, the coefficients of both sides "
            "are compared in the same test."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_cmtest_micsr_parity.py"],
        "note": (
            "micsr is GPL and is run as a program; only its output is "
            "stored. The size of the tests under the null is checked by "
            "simulation in the same file."
        ),
    },
    "psmatch2": {
        "status": "bit-exact",
        "reference": (
            "Stata 18 MP + psmatch2 4.0.12 / pstest 4.2.2 (Leuven & Sianesi 2003)"
        ),
        "reference_versions": {"Stata": "18 MP", "psmatch2": "4.0.12"},
        "tolerance": (
            "Observed py<->Stata relative gaps on the committed fixtures: "
            "nearest-neighbour ATT 1.2e-16 and its analytic SE exactly 0 "
            "(as is _weight per row); radius ATT 2.8e-16; Abadie-Imbens "
            "ai(1)/ai(2) SE 3.0e-15/1.7e-15; PSM-DID across all five weight "
            "regimes 2.0e-14; pstest per-covariate rows 1.3e-14; "
            "Mahalanobis ATT 1.2e-13; llr ATT 2.1e-10 (worst of four "
            "kernels); kernel ATT 9.1e-10; pstest summary block 1.3e-9. "
            "The two loosest rows are bounded by fixture precision, not by "
            "the estimator: pstest accumulates MeanBias/MedBias in a Stata "
            "float (2.6e-9) and r(seatt) for the llr reroute was captured "
            "at 8 significant digits (9.9e-9)."
        ),
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_psmatch2_parity.py",
            "tests/reference_parity/test_psmatch2_llr_parity.py",
            "tests/reference_parity/test_pstest_parity.py",
            "tests/reference_parity/test_psmdid_weight_parity.py",
        ],
        "note": (
            "Five frozen Stata fixtures, each regenerable from a committed "
            ".do file, covering nearest-neighbour / kernel / radius / local "
            "linear regression / Mahalanobis matching, the psmatch2 and "
            "Abadie-Imbens standard errors, the full pstest table, and the "
            "PSM-DID aweight / fweight / unweighted regimes. Reported as "
            "analytical-only before v1.22 because the promotion table did "
            "not list it, not because the evidence was missing. The "
            "fixtures also pin three psmatch2 behaviours that differ from "
            "what its option names imply -- see "
            "tests/reference_parity/REFERENCES.md."
        ),
    },
    "match": {
        "status": "bit-exact",
        "reference": "MatchIt::matchit 4.7.2 (nearest, glm/logit distance)",
        "tolerance": (
            "1:1 and 2:1 PS matching without replacement: rel <= 1e-9. "
            "Mahalanobis metric pinned against MatchIt:::mahalanobis_dist "
            "(rel <= 1e-10); greedy m_order='data'/'closest' rel <= 1e-9."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_matching_r_parity.py",
            "tests/reference_parity/_fixtures/matching_R.json",
        ],
        "note": (
            "Frozen-R fixture on MatchIt::lalonde. With replacement "
            "(ties='all', tie_tolerance=1e-5) the ATT and the Abadie-Imbens "
            "population SE (se_method='abadie_imbens_pop') also match "
            "Matching::Match 4.10-15 at M = 1 and M = 3. m_order='farthest' "
            "and the bias-correction regression convention remain "
            "documented parity boundaries (see the sp.match registry "
            "limitations), not pinned rows."
        ),
    },
    "sbw": {
        "status": "bit-exact",
        "reference": "sbw::sbw 1.2 (Zubizarreta 2015), quadprog solver",
        "tolerance": (
            "ATT rel <= 1e-8 (observed <= 4e-10) under both standardisation "
            "conventions: tolerance_scale='target' == bal_std='target' and "
            "'group' == bal_std='group', at bal_tol 0.05 and 0.02."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_matching_r_parity.py",
            "tests/reference_parity/_fixtures/matching_R.json",
        ],
        "note": (
            "Frozen-R fixture on MatchIt::lalonde. The balance tolerance is "
            "only reproducible together with the standard deviation it is "
            "quoted in; both sbw::sbw conventions are exposed."
        ),
    },
    "genmatch": {
        "status": "aligned",
        "reference": "Matching::Match 4.10-15 (Weight = 3, Weight.matrix)",
        "tolerance": "The search is random; the kernel is not: at a given diagonal W the 1-NN assignment equals Matching::Match on all 163 uniquely matched treated units, and the effect with tied controls pooled agrees to 1e-9 (observed 1e-10)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_matching_r_parity.py",
            "tests/reference_parity/_fixtures/matching_R.json",
        ],
        "note": (
            "The genetic search is stochastic and is not reproducible "
            "across languages, so what is pinned is the generalised "
            "distance + assignment kernel it optimises over."
        ),
    },
    "optimal_match": {
        "status": "aligned",
        "reference": "optmatch::pairmatch 0.10.8 on a logit propensity score",
        "tolerance": (
            "Total matched distance <= optmatch's (1 + 1e-6). The matched "
            "pairs are not pinned: the assignment problem is degenerate on "
            "this data, so equally optimal solutions report different ATTs."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_matching_r_parity.py",
            "tests/reference_parity/_fixtures/matching_R.json",
        ],
        "note": (
            "Frozen-R fixture on MatchIt::lalonde. StatsPAI solves the "
            "assignment problem exactly (Hungarian); optmatch discretises "
            "distances for its network-flow solver."
        ),
    },
    "metalearner": {
        "status": "bit-exact",
        "reference": "econml.metalearners SLearner / TLearner / XLearner",
        "tolerance": (
            "S / T / X conditional-average-treatment-effect vectors match "
            "econml elementwise to 1e-12 absolute (observed <= 1.1e-15) when "
            "both fitting stages use the same base learner"
        ),
        "sides": ["py"],
        "test": ["tests/external_parity/test_metalearner_econml_parity.py"],
        "note": (
            "Scope: the grade covers the CATE functions, which is what "
            "learner= selects. It does NOT cover result.estimate, which "
            "sp.metalearner reports as a doubly-robust AIPW ATE "
            "(model_info['ate_method'] == 'aipw_dr_pseudo_outcome') and "
            "which is deliberately invariant to learner=; that quantity's "
            "evidence is the CausalML-book replication in "
            "tests/external_parity/test_causalml_book.py. The DR-learner is "
            "not pinned elementwise and cannot be: StatsPAI fits the outcome "
            "nuisance per arm while econml's DRLearner fits one joint "
            "regression on [X, T], so with a linear learner the two agree "
            "only when the treatment effect is constant (max elementwise gap "
            "5.2e-2 under a heterogeneous effect, 4.7e-3 under a constant "
            "one, on a shared fold partition). What is pinned for DR is the "
            "operator: given the cross-fitted nuisances StatsPAI actually "
            "used, the pseudo-outcome is asserted to equal the AIPW score to "
            "1e-12, and the per-arm-vs-joint mechanism is itself asserted. "
            "The R-learner is not pinned."
        ),
    },
    "dml_sensitivity": {
        "status": "bit-exact",
        "reference": "doubleml (Python) DoubleML.sensitivity_analysis",
        "tolerance": "bias_bound and adjusted theta bounds 1e-12 (observed 2.5e-15); RV 1e-6 (observed 9.2e-8); RVa 1e-6 once the two standard errors doubleml exchanges are put back (0.3% apart as reported)",
        "sides": ["py"],
        "test": ["tests/external_parity/test_dml_sensitivity_parity.py"],
        "note": (
            "Cross-package pin against doubleml-for-py, not R: DoubleML 1.0.2 "
            "exposes no sensitivity method on DoubleMLPLR or its base class, "
            "so the DML omitted-variable-bias analysis has no R counterpart. "
            "Both engines share an explicit fold partition and the test "
            "asserts the underlying PLR fits are identical before comparing "
            "any sensitivity quantity."
        ),
    },
    "ipw": {
        "status": "bit-exact",
        "reference": "base R stats::glm(binomial) + hand-rolled Hajek weighted means",
        "tolerance": "Hajek ATE/ATT estimate 1e-9 (observed <= 2e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ipw_parity.py",
            "tests/reference_parity/_fixtures/ipw_R.json",
            "tests/reference_parity/test_teffects_design_stata_parity.py",
        ],
        "note": (
            "Frozen-R fixture: sp.ipw's propensity is the unpenalized logit MLE, "
            "so Hajek ATE/ATT reduce to base-R glm + weighted means. The "
            "sandwich standard error (se_method='sandwich') equals Stata "
            "teffects ipw, also with weights and clusters "
            "(test_teffects_design_stata_parity.py). See "
            "tests/reference_parity/REFERENCES.md."
        ),
    },
    "g_computation": {
        "status": "bit-exact",
        "reference": "base R stats::lm g-formula standardization (Robins 1986)",
        "tolerance": "psi 1e-8 (observed <= 7e-16; bootstrap SE pinned loosely +/-25%)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_gformula_parity.py",
            "tests/reference_parity/_fixtures/gformula_R.json",
        ],
        "note": (
            "Frozen-R fixture: single additive OLS Q makes the g-formula contrast "
            "collapse to the base-R lm standardization. See "
            "tests/reference_parity/REFERENCES.md."
        ),
    },
    "tmle": {
        "status": "bit-exact",
        "reference": "base R stats::glm TMLE (van der Laan & Rubin 2006)",
        "tolerance": "psi 1e-9 (observed 5.6e-12), EIF SE 1e-9, epsilon 1e-8",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_tmle_parity.py",
            "tests/reference_parity/_fixtures/tmle_R.json",
        ],
        "note": (
            "Frozen-R fixture: single-learner LogisticRegression(penalty=None) "
            "fits the identical unpenalised MLEs and solves the same 1-D "
            "fluctuation score. See tests/reference_parity/REFERENCES.md."
        ),
    },
    "kaplan_meier": {
        "status": "bit-exact",
        "reference": "survival::survfit",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survival": "3.8.3",
        },
        "tolerance": "S(t) at every event time 1e-12 (observed ~3e-17); median exact",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_survival_km_parity.py",
            "tests/reference_parity/_fixtures/survival_km_R.json",
        ],
        "note": (
            "Frozen-R fixture: the Kaplan-Meier survival curve and median match "
            "R survival::survfit to machine precision on a committed two-group "
            "dataset. Regenerate via _generate_survival_km.R."
        ),
    },
    "logrank_test": {
        "status": "bit-exact",
        "reference": "survival::survdiff",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survival": "3.8.3",
        },
        "tolerance": "chi-square 1e-10 rel (observed ~8e-16); p-value 1e-10 abs",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_survival_km_parity.py",
            "tests/reference_parity/_fixtures/survival_km_R.json",
        ],
        "note": (
            "Frozen-R fixture: the log-rank chi-square, p-value, and per-group "
            "observed/expected events match R survival::survdiff to machine "
            "precision. Regenerate via _generate_survival_km.R."
        ),
    },
    "bonferroni": {
        "status": "bit-exact",
        "reference": "base R stats::p.adjust(method='bonferroni')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "exact (atol 1e-15; observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_mht_parity.py",
            "tests/reference_parity/_fixtures/mht_R.json",
        ],
        "note": (
            "Frozen-R fixture: identical multiple-testing correction; matches "
            "base R stats::p.adjust exactly. Regenerate via _generate_mht_R.R."
        ),
    },
    "holm": {
        "status": "bit-exact",
        "reference": "base R stats::p.adjust(method='holm')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "exact (atol 1e-15; observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_mht_parity.py",
            "tests/reference_parity/_fixtures/mht_R.json",
        ],
        "note": (
            "Frozen-R fixture: identical step-down procedure; matches base R "
            "stats::p.adjust exactly. Regenerate via _generate_mht_R.R."
        ),
    },
    "benjamini_hochberg": {
        "status": "bit-exact",
        "reference": "base R stats::p.adjust(method='BH')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "exact (atol 1e-15; observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_mht_parity.py",
            "tests/reference_parity/_fixtures/mht_R.json",
        ],
        "note": (
            "Frozen-R fixture: identical FDR step-up procedure; matches base R "
            "stats::p.adjust exactly. Regenerate via _generate_mht_R.R."
        ),
    },
    "adjust_pvalues": {
        "status": "bit-exact",
        "reference": "base R stats::p.adjust (bonferroni/holm/BH)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "exact (atol 1e-15; observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_mht_parity.py",
            "tests/reference_parity/_fixtures/mht_R.json",
        ],
        "note": (
            "Frozen-R fixture: dispatcher matches base R stats::p.adjust across "
            "bonferroni/holm/BH. Regenerate via _generate_mht_R.R."
        ),
    },
    "het_test": {
        "status": "bit-exact",
        "reference": "lmtest::bptest (studentized Breusch-Pagan)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "lmtest": "0.9.40",
        },
        "tolerance": "statistic & p-value 1e-10 rel (observed ~1e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_diagnostics_parity.py",
            "tests/reference_parity/_fixtures/diagnostics_R.json",
        ],
        "note": (
            "Frozen-R fixture: studentized Breusch-Pagan matches lmtest::bptest "
            "to machine precision. Regenerate via _generate_diagnostics_R.R."
        ),
    },
    "reset_test": {
        "status": "bit-exact",
        "reference": "lmtest::resettest(power=2:3, type='fitted')",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "lmtest": "0.9.40",
        },
        "tolerance": "F-statistic & p-value 1e-10 rel (observed ~1e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_diagnostics_parity.py",
            "tests/reference_parity/_fixtures/diagnostics_R.json",
        ],
        "note": (
            "Frozen-R fixture: Ramsey RESET matches lmtest::resettest to machine "
            "precision. Regenerate via _generate_diagnostics_R.R."
        ),
    },
    "survreg": {
        "status": "bit-exact",
        "reference": (
            "Stata 18 MP `streg ..., time` (four distributions, vce(oim), "
            "vce(robust), vce(cluster), frailty(gamma)); survival::survreg "
            "(Weibull AFT)"
        ),
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "survival": "3.8.3",
        },
        "tolerance": (
            "Stata: every block at 1e-6; observed 3e-10 or better on "
            "coefficients, standard errors and the frailty variance, 5e-12 "
            "on the log-likelihood, with ml's stopping rule tightened in "
            "the do-file. R: coefficients and log-scale 5e-5 abs against a "
            "frozen fixture."
        ),
        "sides": ["py", "Stata", "R"],
        "test": [
            "tests/reference_parity/test_survreg_streg_stata_parity.py",
            "tests/reference_parity/test_aft_parity.py",
            "tests/reference_parity/_fixtures/aft_R.json",
        ],
        "note": (
            "The Stata comparison was added with a correctness fix: "
            "robust= and cluster= were accepted, recorded in model_info and "
            "ignored, so every fit returned observed-information standard "
            "errors. The fit now iterates to the optimum by Newton steps "
            "on exact scores (it stopped about 1e-5 short before). Stata's "
            "ln_p is minus log(sigma), and its log-likelihood is that of "
            "log(t) (model_info['ll_log_time']); both are mapped in the "
            "test, not tolerated. When the frailty variance goes to its "
            "boundary Stata stops near theta = 3e-8 and sp.survreg returns "
            "the model without frailty with a warning; the LR statistic "
            "(0) and p-value (1) agree."
        ),
    },
    "aft": {
        "status": "aligned",
        "reference": "survival::survreg (Weibull AFT)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survival": "3.8.3",
        },
        "tolerance": "coefficients & log-scale 5e-5 abs (observed ~1e-5)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_aft_parity.py",
            "tests/reference_parity/_fixtures/aft_R.json",
        ],
        "note": (
            "Frozen-R fixture: Weibull AFT (formula API) matches survival::survreg "
            "to iterative-MLE convergence tolerance (graded aligned). Regenerate "
            "via _generate_aft_R.R."
        ),
    },
    "fracreg": {
        "status": "bit-exact",
        "reference": "stats::glm(quasibinomial('logit')) [fractional response]",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "coefficients 1e-10 abs (observed ~8e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_glm_ext_parity.py",
            "tests/reference_parity/_fixtures/glm_ext_R.json",
        ],
        "note": (
            "Frozen-R fixture: fractional-response GLM matches base R "
            "glm(quasibinomial) to machine precision. Regenerate via "
            "_generate_glm_ext_R.R."
        ),
    },
    "hurdle": {
        "status": "bit-exact",
        "reference": "pscl::hurdle(dist='poisson', zero.dist='binomial')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "pscl": "1.5.9"},
        "tolerance": "count + zero coefficients 1e-6 abs (observed ~2e-8)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_glm_ext_parity.py",
            "tests/reference_parity/_fixtures/glm_ext_R.json",
        ],
        "note": (
            "Frozen-R fixture: Poisson-logit hurdle count + zero coefficients "
            "match pscl::hurdle to machine tolerance. Regenerate via "
            "_generate_glm_ext_R.R."
        ),
    },
    "cloglog": {
        "status": "aligned",
        "reference": "stats::glm(binomial('cloglog'))",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": (
            "coefficients and standard errors 1e-8 rel (observed 8e-11) against"
            " glm run with epsilon = 1e-15"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_glm_ext_parity.py",
            "tests/reference_parity/_fixtures/glm_ext_R.json",
        ],
        "note": (
            "Frozen-R fixture: complementary-log-log binary GLM against base R "
            "glm(binomial('cloglog')) run to convergence. Regenerate via "
            "_generate_glm_ext_R.R."
        ),
    },
    "odds_ratio": {
        "status": "bit-exact",
        "reference": "base-R closed form (Woolf logit; = epiR::epi.2by2)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate, se_log, CI 1e-12 abs (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_epi_parity.py",
            "tests/reference_parity/_fixtures/epi_R.json",
        ],
        "note": (
            "Frozen-R fixture: Woolf-logit odds ratio + CI match the canonical "
            "base-R closed form exactly. Regenerate via _generate_epi_R.R."
        ),
    },
    "relative_risk": {
        "status": "bit-exact",
        "reference": "base-R closed form (Katz-log; = epiR::epi.2by2 / Stata epitab)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate, se_log, CI 1e-12 abs (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_epi_parity.py",
            "tests/reference_parity/_fixtures/epi_R.json",
        ],
        "note": (
            "Frozen-R fixture: Katz-log relative risk + CI match the canonical "
            "base-R closed form exactly. Regenerate via _generate_epi_R.R."
        ),
    },
    "risk_difference": {
        "status": "bit-exact",
        "reference": "base-R closed form (Wald; = epiR::epi.2by2 / Stata epitab)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate, se, CI 1e-12 abs (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_epi_parity.py",
            "tests/reference_parity/_fixtures/epi_R.json",
        ],
        "note": (
            "Frozen-R fixture: Wald risk difference + CI match the canonical "
            "base-R closed form exactly. Regenerate via _generate_epi_R.R."
        ),
    },
    "mantel_haenszel": {
        "status": "bit-exact",
        "reference": "base-R closed form (Robins-Breslow-Greenland MH; = epiR)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate, se_log, CI 1e-12 abs (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_epi_parity.py",
            "tests/reference_parity/_fixtures/epi_R.json",
        ],
        "note": (
            "Frozen-R fixture: Mantel-Haenszel OR + Robins-Breslow-Greenland CI "
            "match the canonical base-R closed form exactly. Regenerate via "
            "_generate_epi_R.R."
        ),
    },
    "prevalence_ratio": {
        "status": "bit-exact",
        "reference": "base-R closed form (Katz-log; = epiR::epi.2by2)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate, se_log, CI 1e-12 abs (observed ~2e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_epi_parity.py",
            "tests/reference_parity/_fixtures/epi_R.json",
        ],
        "note": (
            "Frozen-R fixture: Katz-log prevalence ratio + CI match the canonical "
            "base-R closed form exactly. Regenerate via _generate_epi_R.R."
        ),
    },
    "number_needed_to_treat": {
        "status": "bit-exact",
        "reference": "base-R closed form (NNT = 1/risk difference)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate 1e-12 abs (observed 0); CI not pinned",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_epi_parity.py",
            "tests/reference_parity/_fixtures/epi_R.json",
        ],
        "note": (
            "Frozen-R fixture: NNT point estimate = 1/RD matches base R exactly. "
            "CI is not pinned (convention differs when the RD CI crosses zero). "
            "Regenerate via _generate_epi_R.R."
        ),
    },
    "incidence_rate_ratio": {
        "status": "bit-exact",
        "reference": "base-R closed form (rate ratio + conditional-binomial exact CI)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate 1e-12; exact CI 1e-10 abs (observed ~3e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_epi_parity.py",
            "tests/reference_parity/_fixtures/epi_R.json",
        ],
        "note": (
            "Frozen-R fixture: incidence rate ratio + conditional-binomial exact "
            "CI match the canonical base-R closed form (binom.test). Regenerate "
            "via _generate_epi_R.R."
        ),
    },
    "inequality_index": {
        "status": "bit-exact",
        "reference": "base-R closed form (Gini/Theil-T/Theil-L/Atkinson; = ineq)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "all indices 1e-12 abs (observed ~2e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_inequality_parity.py",
            "tests/reference_parity/_fixtures/inequality_R.json",
        ],
        "note": (
            "Frozen-R fixture: bias-corrected Gini, Theil-T, Theil-L (MLD) and "
            "Atkinson (epsilon=1) match the canonical base-R closed form exactly. "
            "Regenerate via _generate_inequality_R.R."
        ),
    },
    "cohen_kappa": {
        "status": "bit-exact",
        "reference": "base-R closed form (point estimate); R vcd::Kappa and confint "
        "(standard error, interval); R irr::kappa2 (z, p-value); Stata kap (z)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "irr": "0.85"},
        "tolerance": "kappa, agreements 1e-12 abs (observed ~1e-16); standard "
        "error, interval and null z 1e-11 relative, p-value 1e-7",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_parts_m1_misc_parity.py",
            "tests/reference_parity/test_epi_extra_parity.py",
            "tests/reference_parity/_fixtures/epi_extra_R.json",
            "tests/reference_parity/_fixtures/kappa_null_R.json",
        ],
        "note": (
            "Frozen-R fixture: unweighted Cohen's kappa + observed/expected "
            "agreement match base R exactly. Unweighted, linear and quadratic "
            "kappa with the asymptotic standard error and interval match vcd. "
            "z and p use the standard error under kappa = 0, as Stata kap and "
            "irr::kappa2; test_se='asymptotic' gives the z of vcd. "
            "Regenerate via _generate_epi_extra_R.R."
        ),
    },
    "attributable_risk": {
        "status": "bit-exact",
        "reference": "base-R closed form (attributable fraction exposed + PAF)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "AFE + PAF point estimates 1e-12 abs (observed 0); interval "
        "of the PAF 1e-7 relative",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_parts_m1_misc_parity.py",
            "tests/test_epi_scan_oct2026_measures.py",
            "tests/reference_parity/test_epi_extra_parity.py",
            "tests/reference_parity/_fixtures/epi_extra_R.json",
        ],
        "note": (
            "Frozen-R fixture: attributable fraction exposed (RR-1)/RR and "
            "population attributable fraction match base R exactly. Interval: "
            "prevalence='fixed' is Stata punaf, prevalence='estimated' with "
            "ddof=1 is punaf, vce(unconditional); the default leaves out its "
            "factor N / (N - 1). Regenerate via _generate_epi_extra_R.R."
        ),
    },
    "power_rct": {
        "status": "bit-exact",
        "reference": "base-R closed form (two-sample pooled-sigma z-approx power)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "power 1e-12 abs (observed ~2e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_power_parity.py",
            "tests/reference_parity/_fixtures/power_R.json",
        ],
        "note": (
            "Frozen-R fixture: two-sample RCT power matches the canonical "
            "large-sample z-approximation exactly. Regenerate via "
            "_generate_power_R.R."
        ),
    },
    "power_two_proportions": {
        "status": "bit-exact",
        "reference": (
            "base-R closed form (unpooled Wald two-proportion z-approx, test='wald')"
        ),
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "power 1e-12 abs (observed ~2e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_power_parity.py",
            "tests/reference_parity/_fixtures/power_R.json",
        ],
        "note": (
            "Frozen-R fixture: two-proportion power with test='wald' "
            "(unpooled Wald z-approx) matches base R exactly. Regenerate via "
            "_generate_power_R.R. The default since 1.43, test='chi2' "
            "(Pearson), is checked against Stata power twoproportions in "
            "tests/test_r6_open_items.py."
        ),
    },
    "power_logrank": {
        "status": "bit-exact",
        "reference": "base-R closed form (Schoenfeld log-rank power)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "power 1e-12 abs (observed ~2e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_power_parity.py",
            "tests/reference_parity/_fixtures/power_R.json",
        ],
        "note": (
            "Frozen-R fixture: Schoenfeld log-rank power matches base R exactly. "
            "Regenerate via _generate_power_R.R."
        ),
    },
    "path_analysis": {
        "status": "bit-exact",
        "reference": "R lavaan::sem / growth (ML, expected information, "
        'fixed.x) and estimator = "MLM"',
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "lavaan": "0.6.21",
        },
        "tolerance": (
            "Estimates, standard errors, standardised solution, fit measures, "
            "scaled test and factor scores 1e-6 rel, observed-variable, latent-"
            "variable and FIML models, with lavaan's optimiser run down to "
            "rounding (its default stops up to 5e-6 short)"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_path_analysis_lavaan_parity.py",
            "tests/reference_parity/_fixtures/path_analysis_lavaan_R.json",
            "tests/reference_parity/test_sem_latent_lavaan_parity.py",
            "tests/reference_parity/_fixtures/sem_latent_lavaan_R.json",
            "tests/reference_parity/test_sem_fiml_lavaan_parity.py",
            "tests/reference_parity/_fixtures/sem_fiml_lavaan_R.json",
        ],
        "note": (
            "Frozen-R fixture: four observed-variable path models (parallel "
            "mediators with a residual covariance and defined effects, an "
            "over-identified chain, an equality-constrained model with a "
            "fixed coefficient, a saturated system). Parameter table, "
            "standardised solution, chi-square, CFI / TLI / RMSEA / SRMR, "
            "log-likelihood and the Satorra-Bentler robust SEs and scaled "
            "test equal lavaan. A second fixture adds nine models with "
            "latent variables: two-factor CFA under both scalings, a "
            "structural model with latent and observed predictors, a "
            "cross-loading with a residual covariance, equality and fixed "
            "constraints, a mean structure, a linear growth curve, and two "
            "models where sem()'s automatic outcome covariances matter; "
            "parameter tables under ML and MLM, fit measures and "
            "lavPredict factor scores. A third fixture removes values "
            "(completely at random and at random given a covariate) and "
            'compares missing="fiml" with lavaan missing = "ml" on four '
            "models, to 1e-5. Regenerate via "
            "_generate_path_analysis_lavaan.R, "
            "_generate_sem_latent_lavaan.R and "
            "_generate_sem_fiml_lavaan.R."
        ),
    },
    "power_ttest": {
        "status": "bit-exact",
        "reference": "Stata 18 MP power onemean / twomeans / pairedmeans; "
        "R pwr::pwr.t.test",
        "provenance": (
            "Stata 18 MP r(power), r(delta) and r(N) captured live on 2026-10-06 "
            "for the calls listed in the test docstring, and pwr 1.3-0 fractional "
            "sample sizes from R 4.5.2; values embedded as constants."
        ),
        "reference_versions": {"Stata": "18 MP", "R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "power / delta 1e-8 rel vs Stata (observed <= 1e-11); "
        "fractional n 1e-6 rel vs pwr (its uniroot tolerance)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_effect_size_power_ttest_parity.py",
        ],
        "note": (
            "Noncentral-t power of the one-sample, two-sample and paired t "
            "test: power, detectable difference and rounded sample sizes equal "
            "Stata's power commands; the unrounded sample size equals pwr.t.test."
        ),
    },
    "esize": {
        "status": "bit-exact",
        "reference": "Stata 18 MP esize twosample, all (with and without unequal)",
        "provenance": (
            "Stata 18 MP r() scalars captured live on 2026-10-06 on the 400-row "
            "car-sales sample that the test rebuilds from its frequency table; "
            "values embedded as constants."
        ),
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": "estimates and interval limits 1e-8 rel (observed <= 1e-12)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_effect_size_power_ttest_parity.py",
        ],
        "note": (
            "Cohen's d, Hedges's g, Glass's Delta 1 and 2 and the point-biserial "
            "correlation with noncentral-t intervals equal Stata esize twosample "
            "at 95% with pooled degrees of freedom and at 90% with Satterthwaite's."
        ),
    },
    "mde": {
        "status": "bit-exact",
        "reference": "base-R closed form (RCT minimum detectable effect)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "effect size 1e-6 abs (output rounded to 6 dp; observed ~2e-8)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_power_extra_parity.py",
            "tests/reference_parity/_fixtures/power_extra_R.json",
        ],
        "note": (
            "Frozen-R fixture: MDE = (z_{1-a/2}+z_pow)/sqrt(n_g/2) matches the "
            "closed-form inverse of the two-sample power (sp rounds to 6 dp). "
            "Regenerate via _generate_power_extra_R.R."
        ),
    },
    "power_cluster_rct": {
        "status": "bit-exact",
        "reference": "base-R closed form (design-effect-inflated z-approx power)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "power 1e-12 abs (observed ~2e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_power_extra_parity.py",
            "tests/reference_parity/_fixtures/power_extra_R.json",
        ],
        "note": (
            "Frozen-R fixture: cluster-RCT power with design effect "
            "1+(m-1)*icc matches base R exactly. Regenerate via "
            "_generate_power_extra_R.R."
        ),
    },
    "evalue_rr": {
        "status": "bit-exact",
        "reference": "R EValue::evalues.RR",
        "reference_versions": {"EValue": "4.1.4"},
        "tolerance": (
            "Point and CI E-values at 1e-12 across ten cases, including RR < 1 and CIs crossing the null."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_evalue_rr_parity.py"],
        "note": (
            "Until 1.28.0 this entry was graded cross-language on a closed form typed into the test, with a docstring asserting that R's EValue implements the same formula; nothing consulted R. The fixture is now EValue's own output."
        ),
    },
    "svymean": {
        "status": "bit-exact",
        "reference": "survey::svymean (Horvitz-Thompson/Hajek + Taylor SE)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate + SE 1e-10 abs (observed ~5e-15 / 8e-17)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_survey_parity.py",
            "tests/reference_parity/_fixtures/survey_R.json",
        ],
        "note": (
            "Frozen-R fixture: weights-only design survey mean + "
            "Taylor-linearization SE match R survey::svymean to machine "
            "precision. Regenerate via _generate_survey_R.R."
        ),
    },
    "svytotal": {
        "status": "bit-exact",
        "reference": "survey::svytotal (Horvitz-Thompson + Taylor SE)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "estimate 1e-12 rel; SE 1e-10 rel (observed ~2e-12 / 1e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_survey_parity.py",
            "tests/reference_parity/_fixtures/survey_R.json",
        ],
        "note": (
            "Frozen-R fixture: weights-only design survey total + "
            "Taylor-linearization SE match R survey::svytotal to machine "
            "precision. Regenerate via _generate_survey_R.R."
        ),
    },
    "svyglm": {
        "status": "bit-exact",
        "reference": "survey::svyglm (design-based GLM + linearization SE)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": "coefficients + SE 1e-10 abs (observed ~2e-15 / 6e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_survey_parity.py",
            "tests/reference_parity/_fixtures/survey_R.json",
        ],
        "note": (
            "Frozen-R fixture: survey-weighted GLM coefficients and "
            "design-based (linearization) standard errors match R "
            "survey::svyglm to machine precision. Regenerate via "
            "_generate_survey_R.R."
        ),
    },
    "degree_centrality": {
        "status": "bit-exact",
        "reference": "R igraph::degree",
        "reference_versions": {"igraph": "2.3.3"},
        "tolerance": (
            "Normalised on karate and raw in / out / all modes on a 40-node directed graph, exact."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_network_parity.py",
            "tests/reference_parity/test_network_centrality_parity.py",
        ],
        "note": (
            "Until 1.28.0 this entry was graded cross-language on a test of closed forms (star, triangle, path) that never consulted R; the reference_versions field named an R version that nothing had run. The comparison below is real."
        ),
    },
    "betweenness_centrality": {
        "status": "bit-exact",
        "reference": "R igraph::betweenness",
        "reference_versions": {"igraph": "2.3.3"},
        "tolerance": (
            "Normalised and raw on karate, raw on the directed graph, all at 1e-10."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_network_parity.py",
            "tests/reference_parity/test_network_centrality_parity.py",
        ],
        "note": (
            "Until 1.28.0 this entry was graded cross-language on a test of closed forms (star, triangle, path) that never consulted R; the reference_versions field named an R version that nothing had run. The comparison below is real."
        ),
    },
    "clustering": {
        "status": "bit-exact",
        "reference": "R igraph::transitivity(type = 'local', isolates = 'zero')",
        "reference_versions": {"igraph": "2.3.3"},
        "tolerance": (
            "Exact on karate and on a disconnected graph whose isolates and degree-1 nodes score 0 on both sides."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_network_parity.py",
            "tests/reference_parity/test_network_centrality_parity.py",
        ],
        "note": (
            "Until 1.28.0 this entry was graded cross-language on a test of closed forms (star, triangle, path) that never consulted R; the reference_versions field named an R version that nothing had run. The comparison below is real."
        ),
    },
    "eigenvector_centrality": {
        "status": "bit-exact",
        "reference": "R sna::evcent (unit L2 norm, as here)",
        "reference_versions": {"sna": "2.8", "igraph": "2.3.3"},
        "tolerance": (
            "5e-11 undirected, 8e-11 directed -- power-iteration tolerance on both sides. igraph::eigen_centrality max-scales instead (and 2.x ignores scale = FALSE), so it agrees only up to one scalar; the earlier note claiming the igraph convention was wrong."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_network_parity.py",
            "tests/reference_parity/test_network_centrality_parity.py",
        ],
        "note": (
            "Until 1.28.0 this entry was graded cross-language on a test of closed forms (star, triangle, path) that never consulted R; the reference_versions field named an R version that nothing had run. The comparison below is real."
        ),
    },
    "glm": {
        "status": "bit-exact",
        "reference": "base R stats::glm (binomial logit + Poisson log)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": (
            "coef / logLik / AIC 1e-8 abs (observed <= 5e-13); SE 1e-7 rel "
            "(observed 2.7e-8) against glm run with epsilon = 1e-15"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_glm_parity.py",
            "tests/reference_parity/_fixtures/glm_R.json",
        ],
        "note": (
            "Frozen-R fixture: IRLS converges to the identical unpenalized MLE,"
            " so coefficients, maximized log-likelihood, and AIC match base R "
            "stats::glm to machine precision on a committed dataset, and the "
            "model-based SEs once R's IRLS is run to convergence. Regenerate "
            "via _generate_glm_R.R."
        ),
    },
    "three_sls": {
        "status": "bit-exact",
        "reference": "R systemfit::systemfit(method='3SLS')",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "systemfit": "1.1.30",
        },
        "tolerance": (
            "coef 1e-9 abs (observed <= 1e-15); SE 1e-12 rel (observed 2.6e-14)"
            " with dfk=True"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_threesls_parity.py",
            "tests/reference_parity/_fixtures/threesls_R.json",
        ],
        "note": (
            "Frozen-R fixture: 3SLS coefficients on a 2-equation simultaneous "
            "system match R systemfit to machine precision on a committed "
            "dataset; its standard errors divide the residual covariance by n -"
            " k, which is dfk=True here. Regenerate via _generate_threesls_R.R."
        ),
    },
    "biprobit": {
        "status": "bit-exact",
        "reference": "R VGAM::vglm(binom2.rho) bivariate probit",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "VGAM": "1.1.14",
        },
        "tolerance": "coef / rho 1e-6 abs (observed <= 2e-7); logLik 1e-6 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_biprobit_parity.py",
            "tests/reference_parity/_fixtures/biprobit_R.json",
        ],
        "note": (
            "Frozen-R fixture: both maximize the same joint bivariate-normal "
            "likelihood, so the two equations' coefficients and the error "
            "correlation rho match R VGAM to the shared optimizer tolerance "
            "on a committed dataset. Regenerate via _generate_biprobit_R.R."
        ),
    },
    "did_2x2": {
        "status": "bit-exact",
        "reference": "Stata 18 MP regress [aw=w], robust (aweight HC1)",
        "provenance": (
            "Stata 18 MP output captured live on 2026-07-23 from the seed-20260723 "
            "dataset rebuilt by _make_data() in the test; values embedded as constants."
        ),
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": "b / se 1e-12 abs (observed <= 3e-16)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_did2x2_ddd_weighted_robust_parity.py",
        ],
        "note": (
            "Frozen-Stata anchor (captured live 2026-07-23, asdouble import): "
            "weighted HC1-robust 2x2 DiD matches regress y treat post tp "
            "[aw=w], robust to machine precision on a deterministic seed-"
            "20260723 dataset. Pins the 2026-07 w->w^2 sandwich-meat "
            "correctness fix."
        ),
    },
    "ddd": {
        "status": "bit-exact",
        "reference": "Stata 18 MP regress [aw=w], robust (aweight HC1)",
        "provenance": (
            "Stata 18 MP output captured live on 2026-07-23 from the seed-20260723 "
            "dataset rebuilt by _make_data() in the test; values embedded as constants."
        ),
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": "b / se 1e-12 abs (observed <= 3e-15)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_did2x2_ddd_weighted_robust_parity.py",
        ],
        "note": (
            "Frozen-Stata anchor (captured live 2026-07-23, asdouble import): "
            "weighted HC1-robust triple-difference matches the saturated "
            "regress ... tps [aw=w], robust coefficient to machine precision "
            "on the same seed-20260723 dataset as did_2x2. Pins the 2026-07 "
            "w->w^2 sandwich-meat correctness fix."
        ),
    },
    "mr": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_ivw through the sp.mr dispatcher",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": ("IVW estimate and default random-effects SE, 1e-10."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_ivw": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_ivw (default / fixed / random), TwoSampleMR::mr_ivw",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "Estimate, SE under all three models, RSE and Cochran's Q at 1e-10 (observed <= 1e-15)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_egger": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_egger, TwoSampleMR::mr_egger_regression",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": ("Slope, intercept and both SEs at 1e-10."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_median": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_median (weighted / simple / penalized)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "Point estimates for all three weightings at 1e-10. The bootstrap SE is Monte Carlo on both sides and is not compared (T3)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_mode": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_mbe (weighted / unweighted, stderror = simple)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "Point estimates for both weightings at 1e-10 -- the same point of the same 512-point density grid. The bootstrap SE is Monte Carlo on both sides and is not compared (T3)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_cml": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_cML (DP = FALSE, n = 17723)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "Estimate and SE for every K = 0..6, the BIC-selected fit with its invalid set {12, 14}, and the MA-BIC average, all at 1e-9 (both sides iterate to |d theta| <= 1e-7)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_raps": {
        "status": "aligned",
        "reference": "R mr.raps 0.4.3 (simple / overdispersed / overdispersed.robust)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": "Simple and L2-overdispersed fits at 1e-8. Robust Huber / Tukey: 1e-9 against mr.raps with uniroot and integrate run tightly (observed 6e-13); as shipped it is up to 1.5e-3 away because both stop early",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_steiger": {
        "status": "bit-exact",
        "reference": "R TwoSampleMR::mr_steiger with r from get_r_from_bsen",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "R^2 on both traits and the direction at 1e-10; the p-value (1.8e-73) at 1e-12."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_radial": {
        "status": "bit-exact",
        "reference": "R RadialMR::ivw_radial (alpha = 0.05, no Bonferroni)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "Square-root weights, per-variant Q contributions and total Q at 1e-10; the outlier set is identical with bonferroni=False (StatsPAI's default applies Bonferroni)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_presso": {
        "status": "bit-exact",
        "reference": "R MRPRESSO::mr_presso (NbDistribution = 2000)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "Raw estimate and SE, observed RSS, and the outlier-corrected estimate and SE at 1e-10; outlier set {12, 14} identical. The simulated p-values are Monte Carlo on both sides (T3) and follow the reference's k / B convention."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_leave_one_out": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_ivw on each leave-one-out subset",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": ("All 28 leave-one-out estimates and default-model SEs at 1e-10."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_pleiotropy_egger": {
        "status": "bit-exact",
        "reference": "R TwoSampleMR::mr_egger_regression (intercept test)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": ("Intercept, SE and t(n - 2) p-value at 1e-10."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_heterogeneity": {
        "status": "bit-exact",
        "reference": "R TwoSampleMR::mr_ivw / mr_egger_regression (Q, Q_df, Q_pval)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": (
            "IVW and Egger (Ruecker) Q, degrees of freedom and p-values at 1e-10."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_f_statistic": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_ivw @Fstat",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": ("Mean F statistic at 1e-10."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "mr_multivariable": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_mvivw (default random effects)",
        "reference_versions": {
            "MendelianRandomization": "0.10.0",
            "TwoSampleMR": "0.7.9",
            "RadialMR": "1.2.4",
            "MRPRESSO": "1.0",
            "mr.raps": "0.4.3",
        },
        "tolerance": ("Three direct effects and SEs at 1e-10."),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_mr_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the Mendelian-randomisation sweep, on the 28-variant LDL-C / CHD data shipped with MendelianRandomization. It found: IVW reporting the fixed-effect SE regardless of heterogeneity (half the reference's here); Egger not orienting variants (slope 14%, intercept 38% off); a step weighted median, a lower-tail penalty and weights redrawn in the bootstrap; a mode-based bandwidth and grid unlike Hartwig et al.'s; cML penalising BIC by the number of variants instead of the sample size (six invalid variants selected instead of two) with a non-profile SE; mr_raps a different estimator under the name; Steiger one-sided with p = 0 from 1 - Phi; PRESSO without the Bonferroni step; and 1 - cdf p-values losing 1e-7 relative at p = 3e-10."
        ),
    },
    "das_gupta": {
        "status": "bit-exact",
        "reference": "R DasGuptR::dgnpop (product rate function, summed over strata)",
        "reference_versions": {
            "DasGuptR": "2.2.0",
            "ddecompose": "1.0.0",
            "cdgd": "1.0.1",
        },
        "tolerance": (
            "Das Gupta's Table 2.1 (two factors) and Table 6.5 (four factors x six age groups), every factor effect and both crude rates at 1e-10."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep. It found: sp.das_gupta decomposing the product of factor MEANS instead of the sum over strata of factor products its docstring stated (factor shares 0% / +333% where DasGuptR gives 37% / -52% on Das Gupta's Table 6.5); sp.gap_closing reweighting by the reciprocal of the density ratio in its IPW and AIPW paths (IPW counterfactual gap twice the observed gap on a DGP whose true value is zero); and sp.yu_elwert_decompose(method='efficient') computing selection as a covariance of DR scores, so its components did not add up to the disparity."
        ),
    },
    "kitagawa_decompose": {
        "status": "bit-exact",
        "reference": "R DasGuptR::dgnpop with ratefunction sum(size*rate)/sum(size)",
        "reference_versions": {
            "DasGuptR": "2.2.0",
            "ddecompose": "1.0.0",
            "cdgd": "1.0.1",
        },
        "tolerance": (
            "Rate and composition effects on Das Gupta's Table 5.1 at 1e-10; interaction exactly 0."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep. It found: sp.das_gupta decomposing the product of factor MEANS instead of the sum over strata of factor products its docstring stated (factor shares 0% / +333% where DasGuptR gives 37% / -52% on Das Gupta's Table 6.5); sp.gap_closing reweighting by the reciprocal of the density ratio in its IPW and AIPW paths (IPW counterfactual gap twice the observed gap on a DGP whose true value is zero); and sp.yu_elwert_decompose(method='efficient') computing selection as a covariance of DR scores, so its components did not add up to the disparity."
        ),
    },
    "gap_closing": {
        "status": "bit-exact",
        "reference": "R ddecompose::dfl_decompose (method='ipw') and ob_decompose (method='regression')",
        "reference_versions": {
            "DasGuptR": "2.2.0",
            "ddecompose": "1.0.0",
            "cdgd": "1.0.1",
        },
        "tolerance": (
            "Observed, counterfactual and closed gaps at 1e-9 for IPW in both directions (logit MLE in the path) and 1e-10 for regression. method='aipw' has no reference and is checked for double robustness on a known-truth DGP (T1)."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep. It found: sp.das_gupta decomposing the product of factor MEANS instead of the sum over strata of factor products its docstring stated (factor shares 0% / +333% where DasGuptR gives 37% / -52% on Das Gupta's Table 6.5); sp.gap_closing reweighting by the reciprocal of the density ratio in its IPW and AIPW paths (IPW counterfactual gap twice the observed gap on a DGP whose true value is zero); and sp.yu_elwert_decompose(method='efficient') computing selection as a covariance of DR scores, so its components did not add up to the disparity."
        ),
    },
    "yu_elwert_decompose": {
        "status": "bit-exact",
        "reference": "R cdgd::cdgd0_manual on independently fitted within-cell lm / within-group glm nuisances",
        "reference_versions": {
            "DasGuptR": "2.2.0",
            "ddecompose": "1.0.0",
            "cdgd": "1.0.1",
        },
        "tolerance": (
            "method='efficient': disparity, baseline, prevalence, effect, selection and their EIF standard errors at 1e-9. method='plugin' has no reference implementation and is covered by its exact additivity identity."
        ),
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep. It found: sp.das_gupta decomposing the product of factor MEANS instead of the sum over strata of factor products its docstring stated (factor shares 0% / +333% where DasGuptR gives 37% / -52% on Das Gupta's Table 6.5); sp.gap_closing reweighting by the reciprocal of the density ratio in its IPW and AIPW paths (IPW counterfactual gap twice the observed gap on a DGP whose true value is zero); and sp.yu_elwert_decompose(method='efficient') computing selection as a covariance of DR scores, so its components did not add up to the disparity."
        ),
    },
    "rifreg": {
        "status": "bit-exact",
        "reference": "Stata rifhdreg; R rifreg::rifreg (variance, quantiles) and dineq::rif + lm",
        "reference_versions": {
            "Stata": "18 MP",
            "rifhdreg": "2.55",
            "rifreg": "1.1.0",
            "dineq": "0.1.0",
            "ddecompose": "1.0.0",
        },
        "tolerance": "Coefficients and OLS standard errors at 1e-9: quantiles and interquartile range against Stata rifhdreg (the default), R rifreg ('rifreg') and dineq ('dineq'); the other statistics against rifhdreg; the Gini against rifreg with its integral exact (stock rifreg 6e-5, its quadrature)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_scope_decomposition_parity.py",
            "tests/reference_parity/test_decomp_R_parity.py",
        ],
        "note": (
            "Added in 1.28.0 by the decomposition sweep. It found the Gini RIF built from a midpoint ECDF and the n/(n-1)-corrected Gini, averaging to neither Gini (RIF-regression coefficients up to 1% off), and sp.ffl_decompose storing the specification and reweighting errors under each other's names with a sign error for reference=1, so its components did not add up."
        ),
    },
    "ffl_decompose": {
        "status": "bit-exact",
        "reference": "R ddecompose::ob_decompose(reweighting = TRUE)",
        "reference_versions": {
            "rifreg": "1.1.0",
            "dineq": "0.1.0",
            "ddecompose": "1.0.0",
        },
        "tolerance": (
            "Observed difference, composition, structure, specification and reweighting errors at 1e-9 (1e-12 absolute floor; logit MLE in the path), both reference directions, for the variance, Gini (exact RIF supplied as custom_rif_function) and 10th/50th/90th percentiles (quantile_convention='rifreg'; the default is Stata rifhdreg's rule). With weights, at three scales of the weights: 1e-9 absolute."
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_decomp_R_parity.py",
            "tests/reference_parity/test_decomp_weighted_parity.py",
        ],
        "note": (
            "Added in 1.28.0 by the decomposition sweep. It found the Gini RIF built from a midpoint ECDF and the n/(n-1)-corrected Gini, averaging to neither Gini (RIF-regression coefficients up to 1% off), and sp.ffl_decompose storing the specification and reweighting errors under each other's names with a sign error for reference=1, so its components did not add up."
        ),
    },
    "gelbach": {
        "status": "bit-exact",
        "reference": "Stata b1x2 (Gelbach's own command), robust and homoskedastic",
        "reference_versions": {"Stata": "18 MP", "b1x2": "SSC"},
        "tolerance": (
            "Per-variable contributions at 1e-10; their full covariance, SEs and the total-change variance at 1e-9, robust and homoskedastic."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep against Stata 18 MP and SSC b1x2 (Gelbach), ineqdeco (Jenkins) and descogini (Lopez-Feldman), run by tests/reference_parity/_fixtures/_generate_decomp_stata.do. It found sp.gelbach's SEs omitting the covariance between the auxiliary and long regressions."
        ),
    },
    "subgroup_decompose": {
        "status": "bit-exact",
        "reference": "Stata ineqdeco, bygroup()",
        "reference_versions": {"Stata": "18 MP", "ineqdeco": "SSC"},
        "tolerance": (
            "GE(0), GE(1), GE(2) totals and within components at 1e-12, between components at 1e-11. The Gini path (Dagum) has no ineqdeco counterpart and keeps its analytical checks."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep against Stata 18 MP and SSC b1x2 (Gelbach), ineqdeco (Jenkins) and descogini (Lopez-Feldman), run by tests/reference_parity/_fixtures/_generate_decomp_stata.do. It found sp.gelbach's SEs omitting the covariance between the auxiliary and long regressions."
        ),
    },
    "source_decompose": {
        "status": "bit-exact",
        "reference": "Stata descogini (Lerman-Yitzhaki)",
        "reference_versions": {"Stata": "18 MP", "descogini": "SSC"},
        "tolerance": (
            "With gini='population': total Gini, and each source's S_k, G_k, R_k and share of the total at 1e-12. The default n/(n-1)-corrected Gini differs by exactly that factor; S_k, R_k and shares are identical."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep against Stata 18 MP and SSC b1x2 (Gelbach), ineqdeco (Jenkins) and descogini (Lopez-Feldman), run by tests/reference_parity/_fixtures/_generate_decomp_stata.do. It found sp.gelbach's SEs omitting the covariance between the auxiliary and long regressions."
        ),
    },
    "bauer_sinning": {
        "status": "bit-exact",
        "reference": "Stata mvdcmp (Powers, Yoshioka & Yun), logit",
        "reference_versions": {"Stata": "18 MP", "mvdcmp": "SSC"},
        "tolerance": "Logit: every aggregate and detailed term, their covariance and the aggregate SEs at 1e-9. Probit 1e-6 (observed 2.8e-7, Stata's default probit tolerance)",
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_decomp_R_parity.py"],
        "note": (
            "Added in 1.28.0 by the decomposition sweep against Stata 18 MP and SSC mvdcmp (Powers, Yoshioka & Yun), run by tests/reference_parity/_fixtures/_generate_decomp_stata.do. bauer_sinning had no inference and no detailed unexplained component; both are now ports of mvdcmp. Probit is graded within logit's entry: mvdcmp's probit stops at Stata's default tolerance, so it agrees to 2e-6, and the fixture shows Stata's tightly converged probit equals StatsPAI's to 1e-12."
        ),
    },
    "xtdpdsys": {
        "status": "bit-exact",
        "reference": "Stata 18 xtdpdsys (built-in); xtabond2 iv(x, eq(diff)) h(2)",
        "reference_versions": {"Stata": "18 MP", "xtabond2": "SSC 03.07.00"},
        "tolerance": (
            "abdata, n on L.n (and w k): coefficients and SEs at 1e-9 (observed <= 6e-12) for one-step robust, two-step Windmeijer and classical one-step, instrument count equal; xtabond2 with iv(w k, eq(diff)) h(2) reproduces the same numbers."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_dynpanel_abdata_parity.py"],
        "note": (
            "Promoted in 1.28.0. sp.xtdpdsys had run xtabond2's default moment set (exogenous regressors in both equations, h(3)), so it did not reproduce the Stata command it is named after: L.n 0.686 against xtdpdsys's 0.542 on abdata. The Stata fixture already carried the xtdpdsys covariate spec, but no test read it. Now defaults to xtdpdsys's convention; iv_equation='both', h=3 gives xtabond2's."
        ),
    },
    "xtlsdvc": {
        "status": "bit-exact",
        "reference": "Stata xtlsdvc V1.0.4 (Bruno 2005), SSC",
        "reference_versions": {"Stata": "18 MP", "xtlsdvc": "1.0.4"},
        "tolerance": (
            "abdata: bias-corrected coefficients for initial(ab/ah/bb) x bias(1/2/3) and the AR(1)-only model at rtol 1e-7 (observed 4e-14 to 1.6e-9, the looser end through the Anderson-Hsiao initialiser). Standard errors are excluded by design: xtlsdvc reports the uncorrected LSDV ones, which sp.xtlsdvc reproduces and warns about."
        ),
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_lsdvc_parity.py"],
        "note": (
            "Promoted in 1.28.0. The comparison against Stata's xtlsdvc (fixture specs H1-H6) had been in the suite since the dynamic-panel campaign, but no promotion was ever registered, so the index kept the function at analytical-only."
        ),
    },
    "olley_pakes": {
        "status": "aligned",
        "reference": (
            "Stata prodest, method(op) valueadded (Rovigatti & Mollisi); R "
            "prodest::prodestOP"
        ),
        "reference_versions": {
            "Stata": "18 MP",
            "prodest": "SSC",
            "R prodest": "1.0.2",
        },
        "tolerance": (
            "Simulated unbalanced panel with 31 calendar gaps, polynomial "
            "degree 2 and 3. Free-input coefficient (stage-1 OLS) 1e-12 against"
            " both. State coefficient 1e-6 rel (observed 6.4e-7) against Stata "
            "prodest with optimizer(nr) tolerance(1e-14) and R prodest with opt"
            " = 'solnp'; their default optimisers stop up to 4.3e-3 (Stata) and"
            " 5.9e-6 (R) short of the same minimum."
        ),
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_prodest_parity.py"],
        "note": (
            "Added in 1.28.0 by the production-function sweep, run by "
            "tests/reference_parity/_fixtures/_generate_prodest_R.R and "
            "_generate_prodest_stata.do. sp.olley_pakes had estimated the free-input "
            "coefficient in a GMM second stage with contemporaneous labour as its own "
            "instrument, not from the stage-1 regression, and its lag operator shifted "
            "rows, pairing years across gaps. Aligned rather than bit-exact because the"
            " state coefficient is compared as a minimiser, not a matched number."
        ),
    },
    "levinsohn_petrin": {
        "status": "aligned",
        "reference": (
            "Stata prodest, method(lp) valueadded (Rovigatti & Mollisi); R "
            "prodest::prodestLP"
        ),
        "reference_versions": {
            "Stata": "18 MP",
            "prodest": "SSC",
            "R prodest": "1.0.2",
        },
        "tolerance": (
            "As olley_pakes with materials as the proxy: free-input coefficient"
            " at 1e-12 against both, state coefficient 1e-6 rel (observed "
            "2.4e-7) once the references' optimisers converge; their defaults "
            "stop 1.3e-6 (R) and up to 1.8e-3 (Stata) away."
        ),
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_prodest_parity.py"],
        "note": (
            "Added in 1.28.0 by the production-function sweep; same defects and fixes "
            "as olley_pakes."
        ),
    },
    "ackerberg_caves_frazer": {
        "status": "aligned",
        "reference": "Stata prodest, method(lp) acf valueadded; R prodest::prodestACF",
        "reference_versions": {
            "Stata": "18 MP",
            "prodest": "SSC",
            "R prodest": "1.0.2",
        },
        "tolerance": (
            "Coefficients 1e-6 rel (observed 7e-9) against Stata prodest with "
            "optimizer(nr) tolerance(1e-14). StatsPAI returns an exact root of "
            "the just-identified moment conditions (criterion < 1e-25), the one"
            " nearest the stage-1 coefficients. R stops 2.4e-6 from it; Stata's"
            " default Nelder-Mead stops at non-roots (criterion 4e-6 / 7e-6), "
            "which the test records. The parity panel has three roots, all "
            "reported in diagnostics['acf_roots']."
        ),
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_prodest_parity.py"],
        "note": (
            "Added in 1.28.0 by the production-function sweep. "
            "sp.ackerberg_caves_frazer used a positional lag and a linear Markov "
            "process by default, and returned whichever local optimum Nelder-Mead "
            "reached from five fixed starts, with no indication that the moment "
            "conditions had other roots."
        ),
    },
    "wooldridge_prod": {
        "status": "analytical-only",
        "reference": (
            "Known truth on the simulated parity panel; convention='prodest' against "
            "Stata prodest, method(wrdg) and R prodestWRDG"
        ),
        "tolerance": (
            "Default GMM (free Markov polynomial) recovers labour 0.60, capital 0.30 "
            "and rho 0.70 on the parity panel within 0.05 / 0.10 / 0.05. "
            "convention='prodest' matches Stata's stacked 2SLS coefficients and "
            "unadjusted variance at 1e-8 (polynomial degree 2 and 3), and R prodestWRDG"
            " is rebuilt from the same design at 1e-12."
        ),
        "sides": ["py"],
        "test": ["tests/reference_parity/test_prodest_parity.py"],
        "note": (
            "Graded on its default, which has no reference implementation: both prodest"
            " implementations impose a unit-slope Markov process, which on the parity "
            "panel (rho = 0.7) puts capital at -0.64 (Stata) and -0.79 (R) against a "
            "true 0.30. The previous sp.wooldridge_prod was a stacked NLS that treated "
            "labour as exogenous in both equations."
        ),
    },
    # ======================================================================
    # Cross-language campaign, phase 3 (2026-09). One section per family; the
    # per-function tables, defects found, before/after numbers and unresolved
    # items are in docs/dev/campaign_phase3/<family>*.md. Every field below is
    # copied from the asserting test / fixture of that family.
    # ======================================================================
    # ---- phase 3: survival / epidemiology / nonparametric (13) ----
    "auc": {
        "status": "bit-exact",
        "reference": "R pROC::auc; Stata roctab",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "pROC": "1.19.0.1",
            "Stata": "18 MP",
        },
        "tolerance": "1e-10 rel (observed 2e-16)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Ties counted one half; also asserted against the mid-rank "
        "Mann-Whitney identity.",
    },
    "breslow_day_test": {
        "status": "bit-exact",
        "reference": "R DescTools::BreslowDayTest (correct=FALSE/TRUE); Stata cc, "
        "by() bd tarone",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "DescTools": "0.99.60",
            "Stata": "18 MP",
        },
        "tolerance": "1e-10 rel (observed 1.3e-14)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Four strata, one with small cells; Mantel-Haenszel common OR on all "
        "three sides.",
    },
    "cox_frailty": {
        "status": "aligned",
        "reference": "R survival::coxph(... + frailty(id, theta=, sparse=FALSE)); "
        "Stata stcox, shared()",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survival": "3.8.3",
            "Stata": "18 MP",
        },
        "tolerance": "fixed theta: beta and SE 1e-9, integrated log likelihood 1e-10 "
        "(observed 4e-14); theta maximiser 1e-6 vs R optimize (observed "
        "5e-8) and 1e-5 vs Stata e(theta) (observed 7.6e-6; 2e-7 after "
        "Newton steps from it)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Bit-exact at a fixed theta, including at Stata's own theta. Aligned "
        "rather than bit-exact because theta is compared as the maximiser of "
        "a flat integrated likelihood; ours attains a log likelihood at least "
        "as high as Stata's. R's default sparse=TRUE / method='em' fit is not "
        "the comparison target.",
    },
    "cuminc": {
        "status": "bit-exact",
        "reference": "R cmprsk::cuminc (estimate, var, Tests); Stata stcompet (ci, "
        "se, hi, lo)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "cmprsk": "2.2.12",
            "Stata": "18 MP",
            "stcompet": "1.0.7 (06nov2012)",
        },
        "tolerance": "1e-10 rel (observed: CIF 6e-16, Gray variance 3e-13, delta SE "
        "2e-16, Gray test 9e-15)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "variance='gray' is cmprsk's asymptotic variance; variance='delta' "
        "(default) is the Marubini-Valsecchi delta method stcompet reports, "
        "conf_type='log-log' its bounds. Gray's test is cmprsk's, "
        "unstratified, rho 0 and 1, two and three groups. Tied event and "
        "censoring times in the fixture. Regenerate via "
        "_generate_survival_epi_R.R / _generate_survival_epi_stata.do.",
    },
    "diagnostic_test": {
        "status": "bit-exact",
        "reference": "R epiR::epi.tests; Stata diagti",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "epiR": "2.0.94",
            "Stata": "18 MP",
            "diagt": "2.032 (diagti 2.053)",
        },
        "tolerance": "1e-12 rel (observed 2e-15)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Alias of sensitivity_specificity; the Stata block calls "
        "sp.diagnostic_test.",
    },
    "direct_standardize": {
        "status": "bit-exact",
        "reference": "R epitools::ageadjust.direct; Stata dstdize",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "epitools": "0.5.10.1",
            "Stata": "18 MP",
        },
        "tolerance": "1e-10 rel (observed 3e-13)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "ci_method='gamma' (Poisson variance) is epitools; ci_method='normal' "
        "with variance='binomial' is dstdize. The default lognormal interval "
        "has no package reference; the rate itself is pinned to both.",
    },
    "finegray": {
        "status": "bit-exact",
        "reference": "R cmprsk::crr (coef, var, invinf, loglik); Stata stcrreg",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "cmprsk": "2.2.12",
            "Stata": "18 MP",
        },
        "tolerance": "R 1e-10 rel (observed 6e-15); Stata coefficients 1e-7 and SEs "
        "1e-8 (Stata's ml stops 5e-9 away), log likelihood 1e-10",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Censoring KM at left limits, as crr and stcrreg. vce='robust' "
        "(default) is crr's var; small_sample=True is stcrreg's N/(N-1) "
        "scaling; vce='model' is crr's invinf. Both causes. Breslow ties.",
    },
    "indirect_standardize": {
        "status": "bit-exact",
        "reference": "Stata istdize (exact CI); R epitools::ageadjust.indirect "
        "(log-normal CI)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "epitools": "0.5.10.1",
            "Stata": "18 MP",
        },
        "tolerance": "1e-10 rel (observed 6e-16)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "ci_method='exact' (default) is istdize; 'lognormal' is epitools. "
        "p_value not referenced.",
    },
    "kdensity": {
        "status": "bit-exact",
        "reference": "Stata kdensity (at(), bwidth(), kernel()); R bw.nrd0 / bw.SJ",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "Stata": "18 MP"},
        "tolerance": "density and default widths 1e-10 rel (observed 9e-16); "
        "Sheather-Jones 1e-6 vs bw.SJ(nb=1e7, tol=1e-14) (observed 2e-7, "
        "R's pair-count binning)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Kernels epanechnikov (= Stata epan2), biweight, gaussian, uniform (= "
        "rectangle), triangular (= triangle). bw_method='silverman' is "
        "bw.nrd0; 'stata' is kdensity's default width. The cosine kernel is "
        "R's 'optcosine' (Epanechnikov-like, not Stata's cosine) and is "
        "compared with density() in test_parts_m1_design_parity.py.",
    },
    "lpoly": {
        "status": "bit-exact",
        "reference": "Stata lpoly (at(), bwidth(), degree(), kernel(), se(), "
        "pwidth())",
        "reference_versions": {"Stata": "18 MP"},
        "tolerance": "1e-10 rel (observed 1.6e-12)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Degrees 0/1/2, kernels epan2 / gaussian / biweight, fits and "
        "se_method='stata' SEs with pwidth. Stata's rule-of-thumb bandwidth "
        "is not implemented; the default robust SE is not Stata's.",
    },
    "power_case_control": {
        "status": "bit-exact",
        "reference": "Stata power twoproportions; R "
        "stats::power.prop.test(strict=TRUE)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "Stata": "18 MP"},
        "tolerance": "1e-11 rel vs Stata (observed 4e-13, Stata's normal CDF); 1e-10 "
        "vs R (observed 6e-16)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "test='chi2' (pooled null, both tails), 1:1 to 1:3 allocation, one- "
        "and two-sided. The default test='wald' has no package reference.",
    },
    "roc_curve": {
        "status": "bit-exact",
        "reference": "R pROC::roc/auc/var/ci.auc (DeLong); Stata roctab (default and "
        "hanley)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "pROC": "1.19.0.1",
            "Stata": "18 MP",
        },
        "tolerance": "1e-10 rel (observed 6e-15)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Continuous and heavily tied scores. se_method='delong' is pROC and "
        "roctab's default; 'hanley-empirical' is roctab, hanley. The default "
        "'hanley' (exponential Q1/Q2 approximation) has no package reference.",
    },
    "sensitivity_specificity": {
        "status": "bit-exact",
        "reference": "R epiR::epi.tests (method wilson / exact); Stata diagti",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "epiR": "2.0.94",
            "Stata": "18 MP",
            "diagt": "2.032 (diagti 2.053)",
        },
        "tolerance": "1e-12 rel on intervals, 1e-10 on ratios (observed 2e-15)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survival_epi_R_parity.py",
            "tests/reference_parity/_fixtures/survival_epi_R.json",
            "tests/reference_parity/_fixtures/survival_epi_stata.json",
        ],
        "note": "Three tables, one with a zero cell. ci_method='wilson' (default) or "
        "'exact'.",
    },
    # ---- phase 3: time series and panel unit roots (9) ----
    "cusum_test": {
        "status": "bit-exact",
        "reference": "strucchange::efp(type = 'Rec-CUSUM') + sctest 1.5.4; Stata 18 "
        "estat sbcusum",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "strucchange": "1.5.4",
            "Stata": "18",
        },
        "tolerance": "process, statistic and p-value 1e-10 rel (observed 7.1e-14); "
        "Stata boundary constants 3e-6, strucchange's 1e-4",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "The boundary constant is the root of a crossing probability. Ours "
        "is exact by the reflection series; Stata's printed constants are "
        "up to 2.5e-6 off it and strucchange stops its root search at "
        "1e-4. The statistic agrees at 1e-10.",
    },
    "engle_granger": {
        "status": "bit-exact",
        "reference": "egranger 1.0.6 (Stata SSC); urca::ur.df on lm residuals; "
        "aTSA::coint.test",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "urca": "1.3.4",
            "aTSA": "3.1.2.1",
            "Stata": "18",
            "egranger": "1.0.6",
        },
        "tolerance": "Z(t) and step-1 coefficients 1e-10 rel (observed 2.1e-13); "
        "MacKinnon (2010) critical values 1e-12 vs egranger",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "Six cases: 2 and 3 series, lags 0/1/2, trend c/ct/ctt (egranger "
        "trend/qtrend). Residual ADF without deterministic terms; critical "
        "values at T = n - 1.",
    },
    "garch": {
        "status": "aligned",
        "reference": "Stata 18 arch; rugarch::ugarchfit 1.5.6",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rugarch": "1.5.6",
            "Stata": "18",
        },
        "tolerance": "log-likelihood at the reference optimum 1e-12 (observed "
        "8.5e-16); vs Stata: b 1e-5, SE 2e-5 (observed 8.2e-6 / 1e-5); "
        "vs rugarch: params 5e-4, SE at their parameters 1e-2",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/test_garch_variants_gap_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "Same objective on both sides (our log-likelihood at their parameters "
        "equals theirs). Parameter gaps are their optimiser's: both "
        "references stop below our optimum (Stata by 2.6e-10). Stata "
        "vce(robust) carries N/(N-1). rugarch SEs come from a second "
        "difference of the log-likelihood (.hessian2sided, step eps^(1/3)|x|) "
        "and are about 0.5% noisy; ours agree with Stata's to 4e-6 at the "
        "same parameters. 36 further variants are compared the same way on an "
        "independent likelihood; rugarch's fGARCH family smooths |z| with a "
        "constant of 0.001, reproduced in the test.",
    },
    "granger_causality": {
        "status": "bit-exact",
        "reference": "Stata 18 vargranger; vars::causality 1.6.1",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "vars": "1.6.1",
            "Stata": "18",
        },
        "tolerance": "chi2 and F 1e-10 rel (observed 4.1e-15), p-values 1e-8",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "All nine vargranger rows (incl. ALL) after var, var small, var small "
        "dfk. vars::causality F equal; its df2 is the system K(T - m), "
        "reproduced.",
    },
    "irf": {
        "status": "bit-exact",
        "reference": "vars::irf 1.6.1; Stata 18 irf create",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "vars": "1.6.1",
            "Stata": "18",
        },
        "tolerance": "1e-10 rel vs vars, 1e-9 vs Stata irf file (observed 2.6e-14)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "Orthogonalised, simple and cumulative responses. Residual covariance "
        "divisor T (Stata var) or T - m (vars::Psi, Stata var, dfk) via "
        "sigma_df.",
    },
    "its": {
        "status": "bit-exact",
        "reference": "lm + sandwich::NeweyWest 3.1.1; Stata 18 newey; itsa 1.0.0 "
        "(SSC)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sandwich": "3.1.1",
            "Stata": "18",
            "itsa": "1.0.0",
        },
        "tolerance": "coefficients and Newey-West SE 1e-10 rel (observed 7.9e-14); "
        "itsa 1e-6 (glm2 IRLS)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "Bartlett L = 4, no prewhitening. Default = NeweyWest(adjust = "
        "FALSE); hac_small_sample=True = NeweyWest(adjust = TRUE) = Stata "
        "newey.",
    },
    "johansen": {
        "status": "bit-exact",
        "reference": "urca::ca.jo 1.3.4; Stata 18 vecrank",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "urca": "1.3.4",
            "Stata": "18",
        },
        "tolerance": "eigenvalues, trace & max-eigenvalue statistics 1e-11 rel vs "
        "ca.jo, 1e-10 vs vecrank (observed 8.2e-14); Osterwald-Lenum "
        "table equal to Stata _vecgetcv cell by cell",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "lags = ca.jo K - 1 = vecrank lags() - 1. trend 'c'/'rc'/'rt' vs "
        "ca.jo ecdet none/const/trend (K = 2, 3); all five vecrank trend() "
        "cases vs Stata. ca.jo ships a different critical-value table (not "
        "asserted); ours is Stata's.",
    },
    "panel_unitroot": {
        "status": "bit-exact",
        "reference": "plm::purtest 2.6.7; Stata 18 xtunitroot",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "plm": "2.6.7",
            "Stata": "18",
        },
        "tolerance": "all statistics 1e-10 rel (observed 9.1e-15)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_timeseries_R_parity.py",
            "tests/reference_parity/_fixtures/timeseries_R.json",
            "tests/reference_parity/_fixtures/timeseries_Stata.json",
        ],
        "note": "LLC, IPS W-t-bar, Fisher (P, Z, L*, Pm), Hadri (both variants); "
        "convention='plm' vs purtest (dfcor both ways), convention='stata' vs "
        "xtunitroot. Stata LLC with trend uses sigma* = .971 at T = 40 (plm "
        ".871); rebuilt from our quantities. Stata L* uses 5N+3 in its scale "
        "constant, plm 5N+4.",
    },
    # ---- phase 3: inference and sensitivity (20) ----
    "bias_factor": {
        "status": "bit-exact",
        "reference": "R EValue::multi_bound(confounding(), RRAUc, RRUcY)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "EValue": "4.1.4"},
        "tolerance": "1e-14 rel (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
        ],
        "note": "Plus the identity B(e, e) = RR at the E-value e of RR.",
    },
    "cluster_robust_se": {
        "status": "bit-exact",
        "reference": "R sandwich::vcovCL (HC1, cadjust; HC0; two-way multi0=FALSE); "
        "Stata regress, vce(cluster)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sandwich": "3.1.1",
            "Stata": "18",
        },
        "tolerance": "SE 1e-10 rel (observed 2.1e-15 R, 9.8e-16 Stata)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "One-way CR1 = vcovCL(type='HC1', cadjust=TRUE) = Stata vce(cluster); "
        "CR0 with df_adjust=False; two-way Cameron-Gelbach-Miller with each "
        "component's own G. The two-way matrix is positive definite on the "
        "fixture, so the default PSD projection (sandwich fix=TRUE) is "
        "inactive; both fix settings are in the fixture.",
    },
    "conley": {
        "status": "bit-exact",
        "reference": "Stata acreg (Colella, Lalive, Sakalli & Thoenig)",
        "provenance": "Stata 18 MP acreg output embedded as constants in "
        "test_conley_acreg_spacetime_parity.py (commands recorded next "
        "to each oracle matrix, synthetic geo-panel regenerated from "
        "default_rng(7)); the IV case in test_iv_hdfe_stata_parity.py "
        "records acreg 1.1.0 on _fixtures/iv_hdfe_panel.csv.",
        "reference_versions": {"Stata": "18 MP", "acreg": "1.1.0"},
        "tolerance": "SE 1e-9 rel (observed ~5e-15); absorbed-IV spatial 1e-10",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_conley_acreg_spacetime_parity.py",
            "tests/reference_parity/test_iv_hdfe_stata_parity.py",
        ],
        "note": "Seven spatial / spatio-temporal kernel configurations; the full "
        "acreg e(V) is reproduced entrywise including Mata _makesymmetric. "
        "Off-diagonals of acreg depend on regressor order (asserted); "
        "StatsPAI reports the symmetric part. The IV space-time case is 1e-3 "
        "(acreg carries a numerically zero constant column).",
    },
    "cr3_jackknife_vcov": {
        "status": "bit-exact",
        "reference": "R sandwich::vcovJK(center='estimate'), summclust (CV3); Stata "
        "regress, vce(jackknife, cluster() mse double)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sandwich": "3.1.1",
            "summclust": "0.7.0",
            "Stata": "18",
        },
        "tolerance": "vcov 1e-10 rel (observed 6.5e-14 R, SE 4.3e-15 Stata)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "(G-1)/G * sum (b_(g) - b)(b_(g) - b)', centred at the full-sample "
        "estimate. clubSandwich's CR3 is the same matrix without the (G-1)/G "
        "factor, asserted as an identity. Stata's jackknife prefix stores "
        "replicates in float unless `double` (SEs move ~7e-8); the fixture "
        "uses double and records the float default.",
    },
    "evalue_from_result": {
        "status": "bit-exact",
        "reference": "R EValue::twoXtwoRR -> evalues.RR",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "EValue": "4.1.4"},
        "tolerance": "1e-13 rel (observed 3.3e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
        ],
        "note": "End-to-end chain sp.relative_risk -> "
        "sp.evalue_from_result(measure='RR') on three 2x2 tables (harmful, "
        "protective, CI crossing the null). The SMD path is covered only "
        "through sp.evalue (Track A 23_evalue).",
    },
    "evalue_rd": {
        "status": "bit-exact",
        "reference": "R EValue::evalues.RD",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "EValue": "4.1.4"},
        "tolerance": "1e-12 rel (observed 5.8e-14: grid built by seq vs np.arange)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
        ],
        "note": "Five tables incl. non-null true, alpha = 0.1, grid = 1e-3 and a CI "
        "crossing the null (E-value 1).",
    },
    "fisher_exact": {
        "status": "bit-exact",
        "reference": "R ri2::conduct_ri (randomizr full enumeration); Stata ritest "
        "over the full assignment set",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ri2": "0.5.0",
            "Stata": "18",
            "ritest": "1.1.7",
        },
        "tolerance": "p exact (k / N_assignments); statistic 1e-12 rel vs R, 2^-23 vs "
        "Stata",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_parts_m1_misc_parity.py",
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "Complete (924 assignments), cluster (70) and stratified (4900) "
        "designs; ATE, KS and rank-sum statistics. Exact enumeration when the "
        "design has <= n_perm assignments (ri2's rule) was added in this "
        "sweep. ritest stores T(obs) in single precision. The interval by "
        "test inversion equals the enumerated acceptance region in base R, and "
        "ri2 with sharp_hypothesis= rejects just outside its limits and not "
        "just inside.",
    },
    "jackknife_se": {
        "status": "bit-exact",
        "reference": "R sandwich::vcovJK(center='mean'); Stata regress, "
        "vce(jackknife, cluster() double)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sandwich": "3.1.1",
            "Stata": "18",
        },
        "tolerance": "SE / CI 1e-10 rel, p 1e-9 (observed SE 2.0e-15, p 1.4e-14, CI "
        "9.2e-12)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "Replicates centred at their mean; t(G-1) p-values and intervals as "
        "Stata reports them.",
    },
    "lincom": {
        "status": "aligned",
        "reference": "Stata 18 lincom (after regress / ivregress / logit / poisson)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-6 rel (observed <= 2.3e-15 on linear fits, <= 2.3e-8 "
        "overall)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_postestimation_stata_parity.py",
            "tests/reference_parity/_fixtures/postestimation_stata.json",
        ],
        "note": "Seven model blocks, sum and mixed contrasts with the constant. The "
        "ML-block gap is Stata's default ML convergence tolerance (see the "
        "sp.test record).",
    },
    "margins": {
        "status": "aligned",
        "reference": "Stata 18 margins, dydx(*)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-6 rel (observed 2.7e-7 AME / 7.5e-8 SE on probit and "
        "logit-with-interaction; <= 1e-10 otherwise)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_postestimation_stata_parity.py",
            "tests/reference_parity/_fixtures/postestimation_stata.json",
        ],
        "note": "Average marginal effects with delta-method SEs after logit, probit, "
        "poisson, regress-with-interaction, logit-with-interaction. The 1e-7 "
        "gap is Stata's default ML convergence: with tolerances 1e-14 Stata's "
        "AMEs match StatsPAI to 2e-12 (probit) and 1e-13 (logit interaction). "
        "The fixture's glm_cloglog_margins block is not asserted by the test.",
    },
    "oster_bounds": {
        "status": "bit-exact",
        "reference": "Stata psacalc (Oster); R robomit::o_delta / o_beta",
        "reference_versions": {
            "Stata": "18",
            "psacalc": "2.1",
            "R": "R version 4.5.2 (2025-10-31)",
            "robomit": "1.0.7",
        },
        "tolerance": "1e-12 rel vs psacalc (observed 4.4e-14); 5e-7 abs vs robomit "
        "(it rounds to 6 dp)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "Data path: Oster's exact solution (quadratic at delta = 1, cubic "
        "otherwise, psacalc's root selection). Until 1.28 the function used "
        "her first-order approximation with the two R-squared gains swapped "
        "(delta* 1.205 vs psacalc 0.904). The summary-statistics path remains "
        "the (corrected) approximation and is analytical.",
    },
    "oster_delta": {
        "status": "bit-exact",
        "reference": "Stata psacalc (Oster); R robomit::o_delta / o_beta",
        "reference_versions": {
            "Stata": "18",
            "psacalc": "2.1",
            "R": "R version 4.5.2 (2025-10-31)",
            "robomit": "1.0.7",
        },
        "tolerance": "1e-12 rel vs psacalc (observed 4.4e-14); 5e-7 abs vs robomit",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "delta_star and beta_star_delta1 only (bootstrap SEs of the bounds "
        "are not pinned). The default r_max = 1.3 now means min(1, 1.3 "
        "R_full); before it was used as an R-squared of 1.3. Extra x_base "
        "entries = psacalc mcontrol() (verified).",
    },
    "ri_test": {
        "status": "bit-exact",
        "reference": "R ri2::conduct_ri (randomizr full enumeration); Stata ritest "
        "over the full assignment set",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ri2": "0.5.0",
            "Stata": "18",
            "ritest": "1.1.7",
        },
        "tolerance": "p exact (k / N_assignments); statistic 1e-12 rel vs R, 2^-23 vs "
        "Stata",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "Difference in means, Welch t and KS; complete and cluster "
        "randomization.",
    },
    "rosenbaum_bounds": {
        "status": "bit-exact",
        "reference": "R DOS2::senWilcox (Rosenbaum); Stata rbounds; R "
        "stats::binom.test (sign test); R rbounds::psens "
        "(zero_method='wilcox', 4-dp)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "DOS2": "0.5.2",
            "rbounds": "2.2",
            "Stata": "18",
            "rbounds (Stata)": "1.1.6",
        },
        "tolerance": "bounding p-values 1e-12 rel (observed 4.6e-15); Stata sig- "
        "1e-15 abs; psens at its own 4-dp rounding",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "Fixed in this sweep: a continuity correction no reference applies, "
        "zeros dropped before ranking (DOS2 and Stata rank them with weight "
        "0; psens convention kept as zero_method='wilcox'), and a two-sided "
        "bound that evaluated the wrong tail for negative effects (p = 0 at "
        "Gamma = 3 where DOS2 gives 0.919).",
    },
    "rosenbaum_gamma": {
        "status": "bit-exact",
        "reference": "R DOS2::senWilcox (Rosenbaum); Stata rbounds",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "DOS2": "0.5.2",
            "Stata": "18",
            "rbounds (Stata)": "1.1.6",
        },
        "tolerance": "bounding p-values 1e-12 rel (observed 4.6e-15)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
        ],
        "note": "Alias of sp.rosenbaum_bounds (same object); called directly in "
        "test_rosenbaum_gamma_alias_and_long_format_agree.",
    },
    "subcluster_wild_bootstrap": {
        "status": "bit-exact",
        "reference": "Stata boottest, bootcluster() (CRVE clustered at g6, signs "
        "flipped at s12)",
        "reference_versions": {"Stata": "18", "boottest": "4.5.3"},
        "tolerance": "p exact (multiple of 1/4096); t 1e-10 rel (observed 1.8e-14)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "fwildclusterboot 0.14.3 refuses a bootcluster that is neither a "
        "clustering variable nor a regressor, so there is no R side. "
        "Rademacher only; the default Webb weights are sampled (not "
        "enumerable) and are not pinned.",
    },
    "test": {
        "status": "aligned",
        "reference": "Stata 18 test (after regress / ivregress / logit / poisson)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-6 rel (observed <= 2.3e-15 on linear fits, <= 8e-10 on ML "
        "fits, far-tail p <= 4.7e-8)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_postestimation_stata_parity.py",
            "tests/reference_parity/_fixtures/postestimation_stata.json",
        ],
        "note": "Seven model blocks. The ML-block gap is Stata's default ML "
        "convergence tolerance: refitting with "
        "nrtolerance/tolerance/ltolerance 1e-14 closes the probit AME gap "
        "from 1e-7 to 2e-12 (scratch check, 2026-09-18).",
    },
    "wild_cluster_boot": {
        "status": "bit-exact",
        "reference": "R fwildclusterboot::boottest; Stata boottest (WCR, Rademacher, "
        "full enumeration)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "fwildclusterboot": "0.14.3",
            "Stata": "18",
            "boottest": "4.5.3",
        },
        "tolerance": "p exact (multiple of 1/4096); t 1e-10 rel (observed 1.9e-14)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "Result-object entry point (sp.regress fit) to the same WCR engine as "
        "sp.wild_cluster_bootstrap.",
    },
    "wild_cluster_bootstrap": {
        "status": "bit-exact",
        "reference": "R fwildclusterboot::boottest; Stata boottest (WCR, Rademacher, "
        "full enumeration)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "fwildclusterboot": "0.14.3",
            "Stata": "18",
            "boottest": "4.5.3",
        },
        "tolerance": "p exact (multiple of 1/4096); t 1e-10 rel (observed 1.9e-14)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
            "tests/reference_parity/_fixtures/inference_sens_stata.json",
        ],
        "note": "G = 12 and B >= 2^12, so both references and StatsPAI enumerate all "
        "4096 sign vectors (boottest's rule, adopted in this sweep). p = "
        "#{|t*| > |t|}/B, strict; before the sweep StatsPAI sampled and "
        "counted ties. Nonzero null (h0 = 0.2) included.",
    },
    "wild_cluster_ci_inv": {
        "status": "bit-exact",
        "reference": "R fwildclusterboot::boottest confidence interval (uniroot tol "
        "1e-13)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "fwildclusterboot": "0.14.3",
        },
        "tolerance": "CI endpoints 1e-9 rel (observed 4.8e-12)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_inference_sens_R_parity.py",
            "tests/reference_parity/test_inference_sens_stata_parity.py",
            "tests/reference_parity/_fixtures/inference_sens_R.json",
        ],
        "note": "Endpoints are the jumps of the enumerated p(h0) step function, found "
        "by bisection (was: linear interpolation on a 41-point grid, 0.7% "
        "off). Stata boottest's CI is T4: its Chandrupatla search returns "
        "early on step functions, and both reported endpoints are values its "
        "own test rejects (p = 204/4096, 202/4096); asserted in the Stata "
        "test.",
    },
    # ---- phase 3: panel / GLMM (12) ----
    "absorb_ols": {
        "status": "bit-exact",
        "reference": "fixest::feols 0.14.0 and Stata reghdfe (Track A 03_hdfe / "
        "15_hdfe_cluster goldens); Stata reghdfe with aweights, "
        "singleton dropping, two-way clustering",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "fixest": "0.14.0",
            "Stata": "18 MP",
        },
        "tolerance": "coefficients rtol 1e-12 (observed 2e-15), iid SEs 1e-12 "
        "(observed 8e-15), clustered SEs 1e-10 (observed 5.6e-11)",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_absorb_ols_parity.py"],
        "note": "Called directly on the committed Track A bytes (the modules go "
        "through sp.fast.feols / sp.hdfe_ols). Two-way clustering: "
        "cluster_df='min' reproduces reghdfe's G_min/(G_min-1) on every "
        "inclusion-exclusion term; the default per-term factor "
        "(sandwich::vcovCL) differs by 1.8e-4 / 1.2e-2 in variance here.",
    },
    "gmm": {
        "status": "bit-exact",
        "reference": "Stata 18 gmm (linear and exponential-mean IV; twostep, igmm, "
        "onestep); R gmm::gmm",
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "gmm": "1.9.1",
        },
        "tolerance": "vs Stata estimates rtol 1e-10 (observed 1.2e-12), SEs 1e-9 "
        "linear / 1e-6 nonlinear (Stata's numerical Jacobian; observed "
        "2.5e-7), J rtol 1e-10; vs R rtol 1e-6 (observed 1.8e-7)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_panel_gmm_stata_parity.py",
            "tests/reference_parity/test_general_gmm_parity.py",
        ],
        "note": "Stata's two-step robust VCE keeps the estimation weight: "
        "sandwich_weight='estimation'; the default re-estimates S^-1 at the "
        "final estimate (R gmm), a documented 1/n-order difference (2.6e-6 "
        "linear, 4.4e-5 nonlinear here). Onestep J differs by construction "
        "(Stata recomputes an unadjusted weight). Nonlinear fits now end with "
        "Gauss-Newton steps.",
    },
    "icc": {
        "status": "bit-exact",
        "reference": "Stata 18 estat icc after mixed (ML, REML) and melogit; "
        "performance::icc; psych::ICC (balanced ANOVA identity)",
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "performance": "0.16.0",
            "psych": "2.6.5",
        },
        "tolerance": "estimate / SE rtol 1e-6, logit-scale CI rtol 2e-6 (observed <= "
        "2.4e-7 / 7e-7 / 1.2e-6); balanced REML ICC = ANOVA ICC(1) rtol "
        "1e-9",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_icc_lrtest_parity.py"],
        "note": "Before 1.28.x the SE was a heuristic (var(log s2_u) ~ 2/n_groups, no "
        "covariance) and every GLMM returned NaN silently. Now the delta "
        "method on the observed information of the variance parameters and a "
        "logit-scale Wald CI, latent residual variance pi^2/3 after melogit / "
        "meologit.",
    },
    "interactive_fe": {
        "status": "bit-exact",
        "reference": "Stata regife (SSC, Gomez) ..., noconstant; R "
        "phtt::Eup(additive.effects = 'none')",
        "reference_versions": {
            "Stata": "18 MP",
            "regife": "2026-03-30 SSC",
            "R": "R version 4.5.2 (2025-10-31)",
            "phtt": "3.1.2",
        },
        "tolerance": "slopes rtol 1e-9 vs both (observed <= 2e-11); SEs rtol 1e-9 vs "
        "regife with dof='regife' (homoskedastic and cluster), phtt SE "
        "reconstructed rtol 1e-9",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_ife_parity.py"],
        "note": "SEs are Bai's D0 with Z = M_Lambda X M_F since 1.28.x (was M_F X "
        "only). Default dof counts r(N+T-r) absorbed parameters; "
        "regife/reghdfe count r(N+T). phtt's sig2.hat demeans residuals by "
        "unit and is not copied.",
    },
    "lrtest": {
        "status": "bit-exact",
        "reference": "Stata 18 lrtest; R anova() on lme4 ML fits",
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "lme4": "2.0.1",
        },
        "tolerance": "chi2 rtol 1e-6, df exact, p rtol 1e-5 (observed chi2 <= 1e-9)",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_icc_lrtest_parity.py"],
        "note": "boundary=False reproduces Stata / R (naive chi2(df)); the default "
        "applies the chibar2 mixture, exact (Stram-Lee) for one added random "
        "effect under an unstructured covariance. df = difference in e(k); "
        "MixedResult.n_params no longer double-counts the residual variance.",
    },
    "megamma": {
        "status": "bit-exact",
        "reference": "glmmTMB 1.1.14 Gamma(link = 'log') (Laplace, AD Hessian); Stata "
        "18 meglm, family(gamma) link(log) intmethod(laplace)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "glmmTMB": "1.1.14",
            "TMB": "1.9.25",
            "Stata": "18 MP",
        },
        "tolerance": "vs glmmTMB estimates / SEs rtol 1e-6 (observed 6.9e-11 / "
        "3.8e-8); vs Stata Laplace estimates rtol 1e-6 (observed "
        "2.2e-7); objective identity rtol 1e-11",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_glmm_parity.py"],
        "note": "Before 1.28.x the Laplace used the Fisher curvature 1/phi (lme4's "
        "convention), a different approximation: _cons 0.6196 vs 0.6372. "
        "Stata's gamma SEs are not the Hessian of its own objective (5.5e-3 "
        "Laplace) and are not asserted.",
    },
    "meglm": {
        "status": "bit-exact",
        "reference": "Stata 18 meglm (gaussian; binomial with binomial()); "
        "lme4::lmer(REML = FALSE); lme4::glmer",
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "lme4": "2.0.1",
        },
        "tolerance": "gaussian vs Stata estimates / SEs rtol 1e-6 (observed 4.2e-9 / "
        "2.8e-7), vs lmer ML estimates 6.1e-11; binomial-trials vs Stata "
        "2.4e-9 / 6.6e-8",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_glmm_parity.py"],
        "note": "Before 1.28.x family='gaussian' held the residual variance at 1 (x1 "
        "SE 0.0428 vs 0.0335); it is now estimated and the fit equals "
        "sp.mixed(method='ml'). SEs are the full OIM (Stata meglm); lmer's "
        "vcov is theta-conditional (1.2e-4 away) like sp.mixed / Stata mixed.",
    },
    "menbreg": {
        "status": "bit-exact",
        "reference": "glmmTMB 1.1.14 nbinom2 (Laplace, AD Hessian); Stata 18 menbreg "
        "intmethod(laplace) / mcaghermite(7)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "glmmTMB": "1.1.14",
            "TMB": "1.9.25",
            "lme4": "2.0.1",
            "Stata": "18 MP",
        },
        "tolerance": "vs glmmTMB estimates / SEs rtol 1e-6 (observed 1.7e-11 / "
        "2.3e-7); vs Stata Laplace estimates rtol 1e-6 (observed "
        "7.5e-8); objective identity at Stata's and glmmTMB's estimates "
        "rtol 1e-11",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_glmm_parity.py"],
        "note": "Laplace with the observed curvature (curvature='observed', the "
        "default since 1.28.x; Stata, glmmTMB). curvature='expected' is "
        "lme4's PIRLS Laplace and is pinned against glmer.nb (objective "
        "1.6e-10, estimates 7.3e-7). Stata's Laplace SEs are not the Hessian "
        "of its own objective (4.5e-4) and are not asserted; glmmTMB's AD "
        "Hessian agrees with ours to 2.3e-7.",
    },
    "meologit": {
        "status": "bit-exact",
        "reference": "Stata 18 meologit intmethod(mcaghermite) intpoints(7) / "
        "intmethod(laplace); ordinal::clmm",
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "ordinal": "2025.12.29",
        },
        "tolerance": (
            "25 points on both sides: estimates, SEs incl. cutpoints and "
            "variance component, and the ICC 2e-7 rel (observed 1e-9). AGHQ-7: "
            "estimates 1e-6, SEs 2e-6 (Stata's fixed nodes leave that "
            "quadrature error); objective identity vs Stata and clmm rtol 1e-11"
            " (observed <= 1.4e-11)"
        ),
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_glmm_parity.py"],
        "note": "Observed-curvature Laplace / AGHQ since 1.28.x (was Fisher); SEs are "
        "now the full OIM with delta-method threshold SEs (was the "
        "conditional information, no cutpoint SEs). clmm stops with gradient "
        "2e-3; Stata's Laplace-ologit SEs are not the Hessian of its own "
        "objective (5e-5); neither is asserted.",
    },
    "mepoisson": {
        "status": "bit-exact",
        "reference": "Stata 18 mepoisson, intmethod(laplace) / intmethod(mcaghermite) "
        "intpoints(7); lme4::glmer(nAGQ = 1 / 7)",
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "lme4": "2.0.1",
        },
        "tolerance": "objective identity at Stata's estimates rtol 1e-11 (observed "
        "6.6e-12); Laplace estimates / SEs vs Stata rtol 1e-6 (observed "
        "9.0e-11 / 1.2e-7); AGHQ-7 vs lme4 rtol 1e-6 (observed 4.4e-8 / "
        "9.3e-8)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_panel_glmm_parity.py",
            "tests/reference_parity/test_parts_m1_me_parity.py",
        ],
        "note": "Laplace = Stata intmethod(laplace); nAGQ = k = "
        "intmethod(mcaghermite) intpoints(k). Stata's default is "
        "intmethod='mvaghermite', compared at 3 and 7 points. Stata's mcaghermite estimate "
        "stops 2.9e-5 short of the optimum of its own objective (same "
        "function to 6.6e-12, ours strictly larger); lme4 needs tolPwrss = "
        "1e-13 (its default 1e-7 leaves the Laplace fit 2.7e-4 away). The "
        "1.28.x fix finishing the optimum with Newton steps moved the Laplace "
        "estimate by 1.3e-4.",
    },
    "mixlogit": {
        "status": "bit-exact",
        "reference": "Stata mixlogit 1.4.0 (SSC, Hole), nrep(50) burn(15), on "
        "identical Halton draws",
        "reference_versions": {"Stata": "18 MP", "mixlogit": "1.4.0"},
        "tolerance": "means / SDs / Sigma / SEs rtol 1e-6 (observed <= 2.2e-7), "
        "log-likelihood rtol 1e-10 (observed 5e-13)",
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_panel_mixlogit_parity.py"],
        "note": "Deterministic, not Monte-Carlo: n_draws=50, halton_burn=15, "
        "halton_shift=False builds Stata's draw matrix invnormal(halton(50, "
        "k, 1 + 15 + 50(n-1))), so both maximise the same simulated "
        "likelihood. oim (robust=False), robust (x N/(N-1)), lognormal ln(1) "
        "and corr (compared on Sigma) all covered. With the default shifted "
        "draws the two are different simulators.",
    },
    "xtnbreg": {
        "status": "bit-exact",
        "reference": "Stata 18 xtnbreg, fe / re (Hausman-Hall-Griliches); "
        "pglm::pglm(family = negbin, model = 'within' / 'random')",
        "reference_versions": {
            "Stata": "18 MP",
            "R": "R version 4.5.2 (2025-10-31)",
            "pglm": "0.2.4",
        },
        "tolerance": "coefficients / SEs rtol 1e-7 (observed <= 2.7e-8: Stata fe's "
        "score at its own estimate is 3e-7, pglm's gradtol), "
        "log-likelihood rtol 1e-12",
        "sides": ["py", "R", "Stata"],
        "test": ["tests/reference_parity/test_panel_xtnbreg_parity.py"],
        "note": "Before 1.28.x model='fe' fitted an unconditional dummy-variable NB-2 "
        "labelled 'xtnbreg, fe' and model='re' the normal random-intercept "
        "NB-2 GLMM; both remain as model='ufe' / 'normal_re'. Conditional FE "
        "drops all-zero and singleton panels as Stata does (N = 228 of 240).",
    },
    # ---- phase 3: treatment effects (16) ----
    "aipw": {
        "status": "bit-exact",
        "reference": "Stata teffects aipw (ATE, POmeans); R AIPW::AIPW 0.6.9.3 "
        "stratified_fit(k_split = 1)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "AIPW": "0.6.9.3",
            "SuperLearner": "2.0.40",
            "Stata": "18",
        },
        "tolerance": "1e-10 rel on ATE, potential-outcome means and SEs (observed <= "
        "1.4e-14)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Full-sample nuisances (cross_fit=False). Stata's robust SE is the "
        "stacked M-estimation sandwich (se_method='sandwich'); R AIPW reports "
        "sd(EIF)/sqrt(n) (se_method='influence'). AIPW's stratified_fit() "
        "omits Q.model = FALSE for the propensity, so the R side forces "
        "SL.glm to binomial. R AIPW's ATT divides its control term by P(A = "
        "0); the test rebuilds that number from the same nuisances, and the "
        "DR ATT is cross-checked against DoubleML's ATTE score.",
    },
    "dose_response": {
        "status": "bit-exact",
        "reference": "Stata doseresponse / gpscore (Hirano-Imbens normal GPS, "
        "quadratic T and GPS with interaction)",
        "reference_versions": {"Stata": "18", "doseresponse": "SSC"},
        "tolerance": "1e-9 rel on the dose-response function at 5 doses (observed "
        "5.1e-10)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "treatment_model=LinearRegression(), "
        "outcome_model=PolynomialFeatures(2)+LinearRegression(); the default "
        "GBM path is not pinned. R causaldrf::hi_est uses the n-p sigma "
        "(convention gap).",
    },
    "four_way_decomposition": {
        "status": "bit-exact",
        "reference": "Stata med4way (yreg/mreg linear); CMAverse::cmest 0.1.0 (rb, "
        "paramfunc, delta)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "CMAverse": "0.1.0",
            "Stata": "18",
        },
        "tolerance": "components 1e-12 rel; delta SEs 1e-12 rel vs CMAverse "
        "(vcov='ols'); variances 5e-9 rel vs med4way (vcov='ml')",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "med4way fits the linear models by ML (ml maximize), so its residual "
        "variances stop at ml's tolerance (observed 6.6e-10).",
    },
    "g_estimation": {
        "status": "bit-exact",
        "reference": "DTRreg::DTRreg 2.4 (method = 'gest', treat.type = 'bin', weight "
        "= 'none')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "DTRreg": "2.4"},
        "tolerance": "1e-10 rel on each stage psi (observed 4.6e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Constant blips, logit propensity (default propensity_model); with "
        "and without separate propensity_covariates.",
    },
    "horowitz_manski": {
        "status": "bit-exact",
        "reference": "Stata tebounds 1.8 worst-case bounds (identical estimand for "
        "ATE worst-case bounds)",
        "reference_versions": {"Stata": "18", "tebounds": "1.8 (SJ15-2 st0386)"},
        "tolerance": "1e-12 rel / 1e-15 abs on both bounds",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Averaging stratum worst-case bounds is the unconditional bound "
        "exactly; also asserted with a one-arm stratum.",
    },
    "ipcw": {
        "status": "bit-exact",
        "reference": "survival::coxph(ties = 'breslow') + basehaz(centered = FALSE)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survival": "3.8.3",
        },
        "tolerance": "1e-9 rel on every weight (observed 2.0e-11)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
            "tests/reference_parity/test_parts_m2_te_parity.py",
            "tests/reference_parity/_fixtures/parts_m2_te_R.json",
        ],
        "note": "method='cox_ph' against survival. The default "
        "method='pooled_logistic' equals the ratio of two logits fitted by glm, "
        "with and without stabilisation and truncation "
        "(test_parts_m2_te_parity.py).",
    },
    "lee_bounds": {
        "status": "bit-exact",
        "reference": "Stata leebounds 1.5 (Tauchmann), vce(analytic)",
        "reference_versions": {
            "Stata": "18",
            "leebounds": "1.5 (2013-07-17, Tauchmann)",
        },
        "tolerance": "1e-10 rel on bounds and analytic variances",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
            "tests/reference_parity/test_lee_bounds_exact_threshold.py",
        ],
        "note": "trimming='quantile' matches the shipped upper bound. As "
        "shipped, leebounds keeps its threshold in a 15-digit local macro, so "
        "its lower bound drops the quantile observation; the test rebuilds "
        "that number from the rounded threshold (reference defect, T4 for "
        "that one number). trimming='exact' (fractional trimming at the "
        "quantile) is checked against exact rational bounds, the empirical "
        "quantile-function integral and Lee's Proposition 3 variance by hand "
        "(T1), and against the shipped tie branch where leebounds takes it "
        "(misc_sens attrition upper bound).",
    },
    "ltmle": {
        "status": "bit-exact",
        "reference": "ltmle::ltmle 1.3-0 (glm, gbounds c(0.01, 1), variance.method = "
        "'ic')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "ltmle": "1.3.0"},
        "tolerance": "psi1 / psi0 / ATE / SE 1e-9 rel without censoring (observed "
        "5e-13); 1e-8 with censoring nodes (observed 5e-10)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Binary and continuous outcomes; the censored rows are limited by R "
        "glm's default deviance tolerance.",
    },
    "manski_bounds": {
        "status": "bit-exact",
        "reference": "Stata tebounds 1.8 (SJ15-2 st0386), erates(0)",
        "reference_versions": {"Stata": "18", "tebounds": "1.8 (SJ15-2 st0386)"},
        "tolerance": "1e-12 rel / 1e-15 abs on both bounds",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Worst case, MTS (positive selection), MTS+MTR; binary outcome in [0, "
        "1].",
    },
    "mediate_interventional": {
        "status": "bit-exact",
        "reference": "CMAverse::cmest 0.1.0 (gformula with postc: rpnde / rpnie / te; "
        "rb paramfunc without)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "CMAverse": "0.1.0",
        },
        "tolerance": "IIE / IDE / total 1e-9 rel (observed 2.3e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Point estimates only; SEs are bootstrap on both sides.",
    },
    "msm": {
        "status": "bit-exact",
        "reference": "ipw::ipwtm + lm / glm(quasibinomial) + sandwich::vcovCL(type = "
        "'HC1')",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ipw": "1.3.0",
            "sandwich": "3.1.1",
        },
        "tolerance": "coefficients and cluster SEs 1e-9 rel (observed 1.5e-13); Stata "
        "regress / logit [pw] 1e-7",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Cumulative, ever and current exposures; gaussian and binomial. "
        "Stata's logit cluster SE omits (N-1)/(N-k), which the test applies "
        "explicitly; the Stata side is at 1e-7 because its logits stop at "
        "Stata's default tolerance.",
    },
    "multi_treatment": {
        "status": "bit-exact",
        "reference": "Stata teffects aipw with a multivalued treatment (mlogit "
        "propensity)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-10 rel on both contrasts, potential-outcome means and "
        "sandwich SEs",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "outcome_model='linear', se_method='sandwich'. The default GBM "
        "outcome model is not pinned.",
    },
    "principal_strat": {
        "status": "bit-exact",
        "reference": "AER::ivreg 1.2.16 (Wald LATE); SACE bounds via Stata leebounds",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "AER": "1.2.16"},
        "tolerance": "1e-10 rel on the monotonicity complier LATE",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "method='monotonicity'. The principal-score path is not pinned.",
    },
    "stabilized_weights": {
        "status": "bit-exact",
        "reference": "ipw::ipwtm 1.3.0 (type = 'all'; binomial logit; gaussian via "
        "geepack::geeglm)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ipw": "1.3.0",
            "geepack": "1.3.13",
        },
        "tolerance": "1e-10 rel on every weight (observed 1.5e-12)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Gaussian treatment: density_sd='ml' (geeglm's dispersion is RSS / N; "
        "the default divides by N - k).",
    },
    "survivor_average_causal_effect": {
        "status": "bit-exact",
        "reference": "Stata leebounds 1.5 (Zhang-Rubin SACE bounds = Lee bounds under "
        "monotonicity)",
        "reference_versions": {
            "Stata": "18",
            "leebounds": "1.5 (2013-07-17, Tauchmann)",
        },
        "tolerance": "1e-10 rel (upper bound; both bounds equal sp.lee_bounds)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
            "tests/reference_parity/_fixtures/teffects_Stata.json",
        ],
        "note": "Outcome missing for non-survivors, as under truncation by death.",
    },
    # ---- phase 3: spatial / survey / frontier / structural (16) ----
    "block_weights": {
        "status": "bit-exact",
        "reference": "spdep::nb2blocknb(NULL, ID) + nb2listw(style = 'W')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "spdep": "1.4.2"},
        "tolerance": "neighbour sets exact; weights 1e-12 rel (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Four regimes (POLYID %% 4) on Columbus. Regenerate via "
        "_generate_spatial_survey_R.R.",
    },
    "blp": {
        "status": "aligned",
        "reference": "pyblp 1.2.0 (Conlon & Gortmaker), identical Halton nodes via "
        "agent_data",
        "reference_versions": {"pyblp": "1.2.0", "numpy": "2.2.6", "python": "3.10.20"},
        "tolerance": "beta, sigma, SEs, objective/N, own elasticities 1e-6 rel "
        "(observed <= 1.6e-8)",
        "sides": ["py"],
        "test": [
            "tests/reference_parity/test_blp_pyblp_parity.py",
            "tests/reference_parity/_fixtures/blp_pyblp.json",
        ],
        "note": "Python cross-package reference, not R or Stata. Two-step GMM with "
        "center_moments=False. sp gmm_objective = N * pyblp objective. "
        "Random-price-coefficient elasticities are pinned at fixed parameters "
        "to 1e-8.",
    },
    "gwr": {
        "status": "bit-exact",
        "reference": "GWmodel::gwr.basic 2.4.1",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "GWmodel": "2.4.1"},
        "tolerance": "local betas and SEs 1e-9 rel (observed 1.3e-11 / 3.5e-14); RSS, "
        "AIC, AICc, BIC, enp, edf 1e-10 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Georgia, bisquare / gaussian / exponential x adaptive / fixed, "
        "fractional bw and bw > n. Fixed on the way: the exponential kernel "
        "was truncated, the adaptive Gaussian / exponential were "
        "k-NN-truncated, and fractional bw was rounded up. Local R^2 is a "
        "documented difference: StatsPAI follows mgwr (local weighted mean). "
        "GWmodel uses the global mean and, under an adaptive kernel, the "
        "transposed weight matrix; both are reconstructed and asserted. "
        "Regenerate via _generate_spatial_survey_R.R.",
    },
    "gwr_bandwidth": {
        "status": "bit-exact",
        "reference": "GWmodel::bw.gwr 2.4.1 (golden section gold(); gwr.aic / gwr.cv)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "GWmodel": "2.4.1"},
        "tolerance": "selected bandwidth 1e-10 rel (observed 0 on 8 configurations); "
        "criterion values 1e-11 rel (observed 7.0e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "AICc and CV x bisquare and gaussian x adaptive and fixed. The CV "
        "criterion used to be in-sample RSS (always the smallest bandwidth). "
        "The search now transcribes GWmodel's gold() because the criterion is "
        "not unimodal on the neighbour lattice. Regenerate via "
        "_generate_spatial_survey_R.R.",
    },
    "kernel_weights": {
        "status": "bit-exact",
        "reference": "spdep::nb2listwdist(type = 'dpd', alpha = 2) on dnearneigh(0, "
        "h); GWmodel::gw.weight",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "spdep": "1.4.2",
            "GWmodel": "2.4.1",
        },
        "tolerance": "weights 1e-12 rel / 1e-15 abs (observed 6.9e-16 rel, 3.3e-16 "
        "abs)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Fixed bisquare = dpd alpha 2, raw and row-standardised. The W "
        "comparison found W.transform rebuilding the weights from 1.0, which "
        "silently turned kernel weights binary. Fixed Gaussian, fixed "
        "bisquare and adaptive bisquare (k = gw.weight bw k + 1) are compared "
        "against gw.weight. The adaptive Gaussian keeps only the k nearest "
        "neighbours (a documented convention; GWmodel weights all points), "
        "asserted as such. Regenerate via _generate_spatial_survey_R.R.",
    },
    "lcsf": {
        "status": "aligned",
        "reference": "sfaR::sfalcmcross 1.0.1 (2 classes, half-normal)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "sfaR": "1.0.1"},
        "tolerance": "estimates 1e-6 rel (observed 1.1e-8); OIM SEs 1e-6 rel "
        "(observed 8.6e-8)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_frontier_struct_R_parity.py",
            "tests/reference_parity/_fixtures/frontier_struct_R.json",
        ],
        "note": "sfaR reports log variances; compared as ln_sigma = Zu/2. Classes "
        "matched by ascending sigma_u. Class-1 sigma_u is weakly identified, "
        "so both sides are optimiser-limited; the fixture keeps the best of "
        "four sfaR optimisers by max |gradient|, and StatsPAI's "
        "log-likelihood is at least as high. Production-with-z and "
        "cost-without-z cases.",
    },
    "linear_calibration": {
        "status": "bit-exact",
        "reference": "survey::calibrate(calfun='linear', unbounded); Stata svycal "
        "regress",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survey": "4.5",
            "Stata": "18 MP",
        },
        "tolerance": "calibrated weights 1e-12 rel (observed 5.5e-15)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survey_calib_R_parity.py",
            "tests/reference_parity/_fixtures/survey_calib_R.json",
            "tests/reference_parity/_fixtures/survey_calib_stata.json",
        ],
        "note": "No intercept added: ~0 + income + age, and ~sex + income via one / "
        "male columns. Closed-form chi-squared projection, also asserted "
        "reference-free. Regenerate via _generate_survey_calib_R.R and "
        "_fixtures/_generate_survey_calib_stata.do.",
    },
    "markup": {
        "status": "bit-exact",
        "reference": "Stata markupest 1.0.1 (Rovigatti), method(dlw) pmethod(lp)",
        "reference_versions": {"Stata": "18", "markupest": "1.0.1 10May2020"},
        "tolerance": "1e-10 rel (observed 8.1e-13 corrected, 3.4e-15 uncorrected)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_frontier_struct_R_parity.py",
            "tests/reference_parity/_fixtures/frontier_struct_stata.json",
        ],
        "note": "Markup of the free input l on the prodest parity panel; the "
        "eta-corrected and uncorrected shares are both pinned. Compared on "
        "the 2084 firm-years in StatsPAI's production sample; Stata also "
        "returns the 281 first-year rows.",
    },
    "queen_weights": {
        "status": "bit-exact",
        "reference": "spdep::poly2nb(queen = TRUE) + nb2listw(style = 'W' / 'S' / "
        "'U')",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "spdep": "1.4.2",
            "sf": "1.1.1",
            "spData": "2.3.5",
        },
        "tolerance": "neighbour sets exact; weights 1e-12 rel (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Columbus polygons (spData) as WKT at 17 digits, read by both sides. "
        "transform 'R' / 'V' / 'D' = nb2listw styles W / S / U. The 'V' "
        "comparison exposed a missing n / Q rescale. Regenerate via "
        "_generate_spatial_survey_R.R.",
    },
    "rake": {
        "status": "bit-exact",
        "reference": "survey::rake (to its fixed point) and "
        "survey::calibrate(calfun='raking'); Stata svycal rake",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survey": "4.5",
            "Stata": "18 MP",
        },
        "tolerance": "calibrated weight shares 1e-12 rel at tol=1e-14 (observed "
        "1.5e-15); 1e-8 at the default tol=1e-10 (observed 1.0e-10)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survey_calib_R_parity.py",
            "tests/reference_parity/_fixtures/survey_calib_R.json",
            "tests/reference_parity/_fixtures/survey_calib_stata.json",
        ],
        "note": "sp.rake returns weights summing to 1; references divided by their "
        "sum (N = 10000). IPF and Newton raking share one fixed point (R's "
        "two routes agree to 2e-15). Fixed here: the convergence test was an "
        "absolute change on O(1/n) weights (4.3e-4 margin error at n = "
        "100000). Weights only: fed to sp.svydesign they give the "
        "fixed-weights SE (matches R/Stata), not the calibration-adjusted SE. "
        "Regenerate via _generate_survey_calib_R.R and "
        "_fixtures/_generate_survey_calib_stata.do.",
    },
    "rook_weights": {
        "status": "bit-exact",
        "reference": "spdep::poly2nb(queen = FALSE) + nb2listw(style = 'W')",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "spdep": "1.4.2",
            "sf": "1.1.1",
            "spData": "2.3.5",
        },
        "tolerance": "neighbour sets exact; weights 1e-12 rel (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Columbus: 236 queen links vs 200 rook links, so the fixture "
        "discriminates the two criteria. Regenerate via "
        "_generate_spatial_survey_R.R.",
    },
    "sarar_gmm": {
        "status": "aligned",
        "reference": "spatialreg::gstsls 1.4.3 (Kelejian-Prucha GS2SLS)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "spatialreg": "1.4.3",
            "spdep": "1.4.2",
        },
        "tolerance": "beta, rho and SEs 1e-9 rel (observed 3.8e-11 / 3.0e-11); lambda "
        "1e-7 rel (observed 6.5e-9)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Default, robust = TRUE (HC0) and sig2n_k = TRUE. lambda is the exact "
        "admissible minimiser of the KP (1999) moment objective; gstsls's "
        "nlminb stops 6.5e-9 short on this flat objective (mpmath check). "
        "Rewritten in this sweep: the old path filtered the instruments and "
        "reported stage-1 SEs next to stage-3 estimates. sphet::spreg(model = "
        "'sarar') is the KP (2010) weighted estimator, a different estimator. "
        "Regenerate via _generate_spatial_survey_R.R.",
    },
    "spatial_iv": {
        "status": "bit-exact",
        "reference": "sphet::spreg(model = 'lag', het = TRUE) 2.1.1",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sphet": "2.1.1",
            "spdep": "1.4.2",
        },
        "tolerance": "coefficients and HC0 SEs 1e-10 rel (observed 9.5e-14 / 6.8e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Columbus: CRIME on INC with HOVAL endogenous and DISCBD excluded "
        "(not lagged), row-standardised queen W. The docstring used to claim "
        "Conley HAC SEs; the code, and sphet, report White / HC0. Regenerate "
        "via _generate_spatial_survey_R.R.",
    },
    "spatial_panel": {
        "status": "aligned",
        "reference": "splm::spml(model = 'within') 1.6.5; Stata xsmle 1.4.5 fe "
        "type(ind) vce(oim)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "splm": "1.6.5",
            "plm": "2.6.7",
            "Stata": "18",
            "xsmle": "version 1.4.5 5jun2017",
        },
        "tolerance": "vs splm: estimates and SEs 1e-7 rel (observed 7.2e-8 / 1.3e-8, "
        "the splm optimize floor); vs xsmle (tightened ml tolerances): "
        "estimates and beta SEs 1e-9 (observed 2.5e-13 / 8.5e-11), "
        "spatial-parameter SE 1e-8 (observed 3.0e-9)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
            "tests/reference_parity/_fixtures/spatial_survey_stata.json",
        ],
        "note": "Produc / usaww. SAR, SEM and SDM x individual and two-way effects "
        "against splm (SDM = SAR with per-period W-lagged raw X). Stata "
        "covers entity effects only: for two-way SAR / SDM, xsmle lags the "
        "within transform of W y and reports non-convergence, a documented "
        "reference disagreement. vce = 'information' (splm, default) or 'oim' "
        "(xsmle). Regenerate via _generate_spatial_survey_R.R and "
        "_fixtures/_generate_spatial_survey_stata.do.",
    },
    "svydesign": {
        "status": "bit-exact",
        "reference": "survey::svydesign + svymean/svytotal/svyglm/degf (strata, "
        "nested PSUs, fpc, survey.lonely.psu); Stata svyset + svy: "
        "mean/total/regress/logit/poisson + estat effects",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "survey": "4.5",
            "Stata": "18 MP",
        },
        "tolerance": "estimates, SEs, DEFF, CI bounds 1e-10 rel, p-values 1e-9 rel "
        "(observed <= 4e-14; p 6e-13)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_survey_design_R_parity.py",
            "tests/reference_parity/_fixtures/survey_design_R.json",
            "tests/reference_parity/_fixtures/survey_design_stata.json",
        ],
        "note": "Stratified clustered design with PSU ids repeating across strata, "
        "unequal weights, fpc as PSU counts / fractions / element counts, "
        "cluster-only and element designs, four lonely-PSU rules. GLM df: "
        "dof='design' = Stata e(df_r), dof='residual' = R summary.svyglm. "
        "DEFF: deff='wor' = R deff=TRUE, 'replace' = Stata without fpc. R "
        "svyglm references refitted from the converged coefficients (one-pass "
        "glm.fit weights are one step stale, ~2e-7 in the logit SE). Fixed "
        "here: fpc counts divided by elements not PSUs (NaN SE), df on "
        "non-nested ids, logit/poisson bread, scale-dependent DEFF. "
        "Regenerate via _generate_survey_design_R.R and "
        "_fixtures/_generate_survey_design_stata.do.",
    },
    # ---- phase 3: RD / IV / rlasso (24) ----
    "effective_f_test": {
        "status": "bit-exact",
        "reference": "Stata weakivtest (Montiel Olea & Pflueger) after ivreg2; R "
        "ivDiag::eff_F 1.0.6",
        "reference_versions": {
            "Stata": "18 MP",
            "weakivtest": "10/28/2020",
            "ivreg2": "4.1.12",
            "R": "R version 4.5.2 (2025-10-31)",
            "ivDiag": "1.0.6",
        },
        "tolerance": "F_eff rel 1e-9 on 6 designs (observed 3.7e-14 vs Stata, 1.3e-12 "
        "vs ivDiag for k = 1)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_rd_iv_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_Stata.json",
            "tests/reference_parity/_fixtures/rd_iv_R.json",
        ],
        "note": "k = 1 and 3 instruments, HC1 and clustered, on ivDiag::rueda and a "
        "seeded weak-IV design. ivDiag's k > 1 effective F uses the "
        "un-partialled Z'Z and differs by 13-16% from weakivtest and StatsPAI "
        "(asserted as a reference disagreement).",
    },
    "iv_diag": {
        "status": "bit-exact",
        "reference": "R ivDiag::ivDiag 1.0.6 (analytic block)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ivDiag": "1.0.6",
            "lfe": "3.1.1",
        },
        "tolerance": "2SLS / OLS coefficients and SEs, classical first-stage F, "
        "effective F, tF critical value and interval: rel 1e-9 on 6 "
        "designs (observed <= 6e-12)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_R.json",
        ],
        "note": "Bootstrap, CLR / K sets and LTZ are not part of this record. Fixed "
        "on the way: tF indexed by the homoskedastic F and reported for k > "
        "1; se_ols ignored vcov and cluster.",
    },
    "jive": {
        "status": "bit-exact",
        "reference": "Stata jive 1.0.2 (Stata Journal st0108) ujive1 / ujive2",
        "reference_versions": {"Stata": "18 MP", "jive": "1.0.2"},
        "tolerance": "coefficients and SEs (default and robust) rel 1e-9 (observed "
        "3.0e-13 / 4.4e-13)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_rd_iv_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_Stata.json",
        ],
        "note": "variant='jive1' = ujive1, 'jive2' = ujive2. Through 1.28.0 jive2 was "
        "fitted/(1-h) (not a jackknife instrument) and the default SE omitted "
        "the IV sandwich (half of Stata's). A brute-force leave-one-out "
        "reconstruction is asserted alongside.",
    },
    "mccrary_test": {
        "status": "bit-exact",
        "reference": "R rdd::DCdensity 0.57 (CRAN archive)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "rdd": "0.57"},
        "tolerance": "theta, se, z rel 1e-9; p rel 1e-8; bin width 1e-12 (observed "
        "6.5e-12)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
        ],
        "note": "Default and fixed bin/bandwidth, and the Senate data. Through 1.28.0 "
        "a different estimator with silent fallbacks.",
    },
    "multi_cutoff_rd": {
        "status": "bit-exact",
        "reference": "rdmulti::rdmc 2.0.0 (Cattaneo, Titiunik, Vazquez-Bare & Keele)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "rdmulti": "2.0.0"},
        "tolerance": "identical to sp.rdmc on the fixture (exact); per-cutoff and "
        "pooled estimates vs R 1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rdmulti_parity.py",
            "tests/reference_parity/_fixtures/rdmulti_R.json",
        ],
        "note": "Alias of sp.rdmc (returns rdmc(*args, **kwargs)); asserted equal to "
        "rdmc and to R in test_multi_cutoff_rd_is_rdmc_on_the_r_fixture.",
    },
    "rd_bias_aware_fuzzy": {
        "status": "aligned",
        "reference": "R RDHonest 1.0.1.9000, RDHonest(y | d ~ x)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "RDHonest": "1.0.1.9000",
        },
        "tolerance": "estimate, std.error, maximum.bias, conf.low/high, M, first "
        "stage: rel 1e-9 at fixed h and M (observed 1.1e-14), 1e-6 with "
        "selected h (observed 3.5e-8, optimiser)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
        ],
        "note": "The record covers every ingredient and RDHonest's linearised "
        "interval (model_info['bias_aware']['rdhonest']). The headline "
        "Anderson-Rubin-type set has no reference implementation; it is "
        "pinned by its defining identity |T(t)| = cv(b(t)) at both endpoints. "
        "Through 1.28.0 the bias bound was h^2 M / 12 (below the Holder worst "
        "case).",
    },
    "rdbwhte": {
        "status": "bit-exact",
        "reference": "R rdhte::rdbwhte 0.2.0",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdhte": "0.2.0",
            "rdrobust": "4.0.0; 4.1.4",
        },
        "tolerance": "bandwidths rel 1e-8 (continuous and per-subgroup); rel 1e-10 "
        "on 20 designs under each rdrobust release (observed 1.9e-11)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
            "tests/reference_parity/test_rdhte_release_parity.py",
        ],
        "note": "rdrobust::rdbwselect on x (per subgroup for a 0/1 moderator), of the "
        "release named in rdrobust_version, 4.1.4 when none is.",
    },
    "rdhte": {
        "status": "bit-exact",
        "reference": "R rdhte::rdhte 0.2.0 (sandwich 3.1.1)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdhte": "0.2.0",
            "sandwich": "3.1.1",
            "rdrobust": "4.0.0; 4.1.4",
        },
        "tolerance": "coef, coef.bc, se.rb, vcov rel 1e-9 (observed 2.2e-12); "
        "bandwidths 1e-8; rel 1e-10 on 20 designs under each rdrobust release "
        "(observed 1.9e-11)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
            "tests/reference_parity/test_rdhte_release_parity.py",
        ],
        "note": "11 cells: continuous and 0/1-subgroup moderators, HC0-HC3, CR1, p = "
        "2, three kernels, selected and fixed bandwidths. Through 1.28.0 "
        "inference was conventional, h a rule of thumb and binary z not "
        "subgroups.",
    },
    "rdhte_lincom": {
        "status": "bit-exact",
        "reference": "R rdhte::rdhte_lincom 0.2.0",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "rdhte": "0.2.0"},
        "tolerance": "estimate, z, CI, joint chi-square rel 1e-9; p 1e-8",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
        ],
        "note": "Subgroup difference and continuous CATE at z = 1 (linfct=).",
    },
    "rdplot": {
        "status": "bit-exact",
        "reference": "R rdrobust::rdplot 4.0.0",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdrobust": "4.0.0",
        },
        "tolerance": "J / J_IMSE / J_MV and bin counts exact; bin means, SEs, t "
        "intervals and polynomial values rel 1e-9 (observed 4.0e-12); p "
        "= 4 global polynomial coefficients rel 1e-8 (observed 1.6e-10, "
        "raw-scale conditioning)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
        ],
        "note": "All eight binselect rules, manual bins with a triangular kernel, "
        "covariates, and the Senate data (missing outcomes, mass points). "
        "Numbers returned on fig.rdplot_data. Through 1.28.0 the bin count "
        "was a rule of thumb (esmv 17/16 bins vs R's 38/41) and kernel was "
        "ignored.",
    },
    "rdplotdensity": {
        "status": "bit-exact",
        "reference": "R rddensity::rdplotdensity 2.6 (lpdensity 2.5)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rddensity": "2.6",
            "lpdensity": "2.5",
        },
        "tolerance": "f_p, f_q, se_p, se_q at every grid point rel 1e-8 (observed "
        "8.0e-12); nh exact",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
        ],
        "note": "Mass-point data and the Senate margin. Through 1.28.0 each side used "
        "its own ECDF (density at the cutoff 0.60 vs R's 0.23 on the "
        "fixture).",
    },
    "rdrbounds": {
        "status": "aligned",
        "reference": "R rdlocrand::rdrbounds 2.0",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "rdlocrand": "2.0"},
        "tolerance": "upper and lower bounds within 4 pooled binomial SEs at 4000 "
        "draws (Monte Carlo on both sides, not parity)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
        ],
        "note": "T3. Through 1.28.0 only the median threshold was used: upper bounds "
        "0.012 / 0.056 / 0.159 vs R 0.021 / 0.094 / 0.346 "
        "(anti-conservative).",
    },
    "rdsensitivity": {
        "status": "aligned",
        "reference": "R rdlocrand::rdsensitivity / rdrandinf 2.0",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "rdlocrand": "2.0"},
        "tolerance": "per-window estimates rel 1e-9 (rdrandinf observed statistic); "
        "randomization p-values within 4 pooled binomial SEs at 4000 "
        "draws (Monte Carlo on both sides, not parity)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
        ],
        "note": "T3 for the p-values. R's rdsensitivity reports a p-value surface "
        "over tau; StatsPAI's tau = 0 column is compared.",
    },
    "rkd": {
        "status": "bit-exact",
        "reference": "R rdrobust::rdrobust(deriv = 1) 4.0.0, 4.1.1 and 4.1.4; "
        "Stata rdrobust, deriv(1) 11.1.1 and 11.1.3",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "rdrobust": "4.0.0; 4.1.1; 4.1.4",
            "Stata": "18 MP",
            "rdrobust (Stata)": "11.1.1; 11.1.3",
        },
        "tolerance": "conventional and robust estimate / SE / p / CI, bandwidths: rel "
        "1e-6 (observed 3.6e-9 vs R at the default order, 1.4e-7 at p = 3; vs "
        "Stata 9.5e-8 with the matching rdrobust_version)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_rd_iv_rd_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_rd_R.json",
            "tests/reference_parity/_fixtures/rd_iv_Stata.json",
            "tests/reference_parity/test_rkd_default_order_parity.py",
            "tests/reference_parity/test_rkd_release_parity.py",
            "tests/reference_parity/test_rkd_vce_parity.py",
            "tests/reference_parity/test_rd_quartic_R_parity.py",
        ],
        "note": "sp.rkd is rdrobust(deriv=1) with the robust row as "
        "headline and the order rdrobust takes when none is given, p = 2 (p = 1 "
        "through 1.67). Until 2.0 the defaults were vce='hc1' and R 4.0.0; now "
        "they are vce='nn' and R 4.1.4 / Stata 11.1.3. Stata 11.1.1 and R 4.1.1 "
        "widen a pilot bandwidth by sqrt(eps), which moves a sharp or fuzzy "
        "estimate by more than 1e-6 in about a third of small samples and by up "
        "to 2e-3 (150 samples of 400 rows): pass rdrobust_version= to "
        "compare with an older release. p = 4 with a selected bandwidth is compared "
        "on 48 cells of sp.rdrobust, the shared path (4.4e-7; one cell at the "
        "bandwidth of R, whose own rounding moves it by 2.6e-6). "
        "Through 1.28.0 its default bandwidth was a rule of thumb "
        "and the fuzzy SE dropped the kink covariance (3.6% on the fixture). "
        "Sharp, fuzzy, clustered, fixed and selected bandwidth.",
    },
    "rlasso": {
        "status": "bit-exact",
        "reference": "R hdm::rlasso 0.3.2",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "hdm": "0.3.2"},
        "tolerance": "support exact; beta / sigma / loadings / residuals atol 1e-6, "
        "lambda0 rtol 1e-8 (observed rel <= 1.8e-12)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rlasso_parity.py",
            "tests/reference_parity/_fixtures/rlasso_R.json",
        ],
        "note": "Evidence existed since the hdm port; the tests called "
        "statspai.rlasso.* rather than sp.*, so no record was built. Four "
        "specifications (post / intercept / homoscedastic).",
    },
    "rlasso_effect": {
        "status": "bit-exact",
        "reference": "R hdm::rlassoEffect 0.3.2",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "hdm": "0.3.2"},
        "tolerance": "alpha / se atol 1e-6 (observed rel <= 3.3e-15), incl. hdm's "
        "GrowthData vignette",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rlasso_parity.py",
            "tests/reference_parity/test_rlasso_vignette_parity.py",
            "tests/reference_parity/_fixtures/rlasso_R.json",
        ],
        "note": "Partialling out and double selection.",
    },
    "rlasso_effects": {
        "status": "bit-exact",
        "reference": "R hdm::rlassoEffects 0.3.2",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "hdm": "0.3.2"},
        "tolerance": "alpha / se rtol 1e-9 on cps2012 (observed 2.8e-12); atol 1e-6 "
        "on the synthetic fixture",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rlasso_parity.py",
            "tests/reference_parity/test_rlasso_vignette_parity.py",
            "tests/reference_parity/_fixtures/rlasso_vignette_R.json",
        ],
        "note": "15 identified cps2012 targets pinned; the 16th (female:hsd08) is "
        "unidentified on both sides and now warns.",
    },
    "rlasso_iv": {
        "status": "bit-exact",
        "reference": "R hdm::rlassoIV 0.3.2",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "hdm": "0.3.2"},
        "tolerance": "coef / se atol 1e-6 (observed <= 3e-15); EminentDomain "
        "select_Z-only atol 1e-8 (observed 6.3e-13, against AER::ivreg)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rlasso_parity.py",
            "tests/reference_parity/test_rlasso_vignette_parity.py",
            "tests/reference_parity/_fixtures/rlasso_R.json",
        ],
        "note": "All four select_Z / select_X paths, BCCH EminentDomain and the AJR "
        "vignette. The select_Z-only path is pinned to hdm's first stage plus "
        "hdm's tsls with the intercept restored: rlassoIVselectZ 0.3.2 drops "
        "the second-stage intercept and transposes the sandwich bread "
        "(reference bugs, documented in sp.rlasso_iv Notes). On EminentDomain "
        "that second stage is the exact IV solve (AER::ivreg, HC0): hdm's "
        "MASS::ginv discards 34 of 81 singular values of a cond-5e13 system "
        "and prints 0.2274; the IV estimate is 0.0154.",
    },
    "rlassologit": {
        "status": "aligned",
        "reference": "R hdm::rlassologit 0.3.2 (glmnet 4.1.10 engine)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "hdm": "0.3.2",
            "glmnet": "4.1.10",
        },
        "tolerance": "support exact; post-Lasso atol 1e-5 (observed rel 1.7e-10); "
        "post=False atol 1e-4 (observed 1.3e-6: glmnet "
        "coordinate-descent convergence)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rlassologit_parity.py",
            "tests/reference_parity/_fixtures/rlassologit_R.json",
        ],
        "note": "The non-post fit inherits glmnet's stopping rule; the post-Lasso fit "
        "is an unpenalised logit and agrees to 1e-10.",
    },
    "rlassologit_effect": {
        "status": "bit-exact",
        "reference": "R hdm::rlassologitEffect 0.3.2",
        "reference_versions": {"R": "4.5.2", "hdm": "0.3.2"},
        "tolerance": "alpha / se atol 1e-6 (observed rel 1.1e-15 / 5.3e-14 post; se "
        "3.2e-7 with post=False)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rlassologit_effect_parity.py",
            "tests/reference_parity/_fixtures/rlassologit_effect_R.json",
        ],
        "note": "",
    },
    "rlassologit_effects": {
        "status": "bit-exact",
        "reference": "R hdm::rlassologitEffects 0.3.2",
        "reference_versions": {"R": "4.5.2", "hdm": "0.3.2"},
        "tolerance": "coef / se atol 1e-6 (observed rel 8.6e-16 / 2.5e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rlassologit_effect_parity.py",
            "tests/reference_parity/_fixtures/rlassologit_effect_R.json",
        ],
        "note": "",
    },
    "tF_adjustment": {
        "status": "bit-exact",
        "reference": "R ivDiag::tF 1.0.6 (LMMP 2022 tF table)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "ivDiag": "1.0.6"},
        "tolerance": "rel 1e-12 on the same 26 F values (observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_R.json",
        ],
        "note": "Thin alias of tF_critical_value, asserted directly in the same test.",
    },
    "tF_critical_value": {
        "status": "bit-exact",
        "reference": "R ivDiag::tF 1.0.6 (LMMP 2022 tF table)",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "ivDiag": "1.0.6"},
        "tolerance": "critical value at 26 F values from 4 to 1e4: rel 1e-12 "
        "(observed 0)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_iv_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_R.json",
        ],
        "note": "Through 1.28.0 the table was not LMMP's (c(10) 3.16 vs 3.4353; 1.96 "
        "from F = 75), every error anti-conservative. Now ivDiag's 84-point "
        "sqrt(F) table and interpolation. Below F = 4 StatsPAI returns inf "
        "where ivDiag clamps to 18.66.",
    },
    "weakrobust": {
        "status": "aligned",
        "reference": "R ivmodel::CLR 1.9.1; Stata weakiv 2.4.07 (md small)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ivmodel": "1.9.1",
            "Stata": "18 MP",
            "weakiv": "2.4.07",
        },
        "tolerance": "CLR statistic and p-value vs ivmodel rel 1e-9 (observed "
        "1.2e-11); CLR set vs ivmodel 5e-5 (observed 1.2e-5, ivmodel's "
        "uniroot default tolerance); CLR / K / AR vs Stata weakiv 1e-6 "
        "(observed 1.1e-7 / 1.1e-7 / 2.1e-8, not bisected further)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_rd_iv_R_parity.py",
            "tests/reference_parity/_fixtures/rd_iv_R.json",
            "tests/reference_parity/_fixtures/rd_iv_Stata.json",
        ],
        "note": "Three fixes: the orthonormalised instruments were not orthonormal "
        "for k >= 2 (CLR 4.1% high); K 'at h0' was read off the nearest grid "
        "point; the CLR critical value was simulated (now integrated exactly, "
        "clr_method='simulate' keeps the old path). The set endpoints also "
        "satisfy p_CLR(endpoint) = alpha to 1e-9 (reference-free identity).",
    },
    # ---- phase 3: DiD / synthetic control / shift-share (22) ----
    "bartik": {
        "status": "bit-exact",
        "reference": "2SLS: R AER::ivreg + sandwich (HC1 / classical), Stata "
        "ivregress 2sls, vce(robust) small / small; Rotemberg weights: R "
        "bartik.weight::bw and Stata bartik_weight (Goldsmith-Pinkham, "
        "Sorkin & Swift)",
        "reference_versions": {
            "R": "4.5.2",
            "AER": "1.2.16",
            "sandwich": "3.1.1",
            "bartik.weight": "0.1.0 (GitHub "
            "paulgp/bartik-weight@722ceb85484d6a2bf77985edf2403515eacd1770, "
            "R-code/pkg)",
            "Stata": "18 MP",
            "bartik_weight": "GitHub "
            "paulgp/bartik-weight@722ceb85484d6a2bf77985edf2403515eacd1770 "
            "code/bartik_weight.ado",
        },
        "tolerance": "1e-9 rel on all coefficients and SEs (observed <= 5.4e-15) and "
        "on Rotemberg alpha_k / beta_k (observed 2.5e-12)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_did_synth_shiftshare_parity.py",
            "tests/reference_parity/_fixtures/did_synth_shiftshare_R.json",
            "tests/reference_parity/_fixtures/did_synth_shiftshare_stata.json",
            "tests/reference_parity/test_parts_m2_te_parity.py",
            "tests/reference_parity/_fixtures/parts_m2_te_R.json",
        ],
        "note": "leave_one_out=False in the two files above; the leave-one-out "
        "instrument, the default when regional_shocks= is given, equals the same "
        "construction in R followed by AER::ivreg and sandwich "
        "(test_parts_m2_te_parity.py). Rotemberg weights are exposed in "
        "model_info['rotemberg_weights'] "
        "with the per-industry just-identified beta_k; robust= now rejects "
        "values it does not implement instead of silently using HC1.",
    },
    "breakdown_m": {
        "status": "aligned",
        "reference": "HonestDiD::findOptimalFLCI 0.2.8 (Rambachan & Roth), breakdown "
        "by uniroot on the bound facing zero",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "HonestDiD": "0.2.8",
            "CVXR": "1.8.2",
        },
        "tolerance": "vs a root found in HonestDiD with its quantile exact 1e-9 (observed 6.1e-11); vs HonestDiD as shipped 1e-3 (observed 4.3e-4), the simulation error of .qfoldednormal",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_honest_did_converged_R_parity.py",
            "tests/reference_parity/test_did_synth_R_parity.py",
            "tests/reference_parity/_fixtures/did_synth_honest_R.json",
        ],
        "note": "Grade applies to method='smoothness' with a recoverable event-study "
        "covariance (Callaway-Sant'Anna fits). method='relative_magnitude' "
        "and the covariance-free fallback invert honest_did's native "
        "approximate intervals (closed forms, T1, warned). Fixed in the "
        "did_synth sweep: breakdown_m ignored `method` and returned (|theta| "
        "- z SE)/(e+1) everywhere; the native FLCI's SLSQP stopped at its "
        "start point and froze the worst-case bias. Regenerate via "
        "_generate_did_synth_honest_R.R.",
    },
    "continuous_did": {
        "status": "bit-exact",
        "reference": "fixest::feols(y ~ dose:post | id + time) (method='twfe')",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "fixest": "0.14.0"},
        "tolerance": "slope & SE 1e-9 rel (observed 2.2e-15), iid / ~id / ~region, "
        "balanced + unbalanced",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_didvar_parity.py",
            "tests/reference_parity/_fixtures/did_synth_didvar_R.json",
        ],
        "note": "Grade covers method='twfe' only. iid SE divides by n-K with K "
        "counting every absorbed unit/period parameter; clustered SE uses "
        "G/(G-1)(n-1)/(n-K) with fixest's nested-FE rule. The default "
        "method='att_gt' (dose-bin 2x2 rollup) and 'dose_response' are "
        "heuristics with no package reference: pinned by an analytic 2x2 SE "
        "and exact linear-slope recovery instead. Not the CGS ATT(d|g,t) "
        "estimator -- that is sp.cgs_continuous_did (contdid). Regenerate via "
        "_generate_did_synth_didvar_R.R.",
    },
    "demeaned_synth": {
        "status": "aligned",
        "reference": "augsynth::augsynth(progfunc = 'None', fixedeff = TRUE) 0.2.0 "
        "(de-meaned SCM)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "augsynth": "0.2.0",
            "osqp": "1.0.0",
        },
        "tolerance": "gap path and ATT 1e-7 rel (observed 1.2e-9); weights 1e-8 abs",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_synthvar_parity.py",
            "tests/reference_parity/_fixtures/did_synth_synthvar_R.json",
        ],
        "note": "variant='demeaned' only. Limited by augsynth's synth_qp, which "
        "hard-codes OSQP at eps_abs = eps_rel = 1e-8 (R's zero weights come "
        "back as +-1e-9). variant='detrended' has no reference and is covered "
        "by an exact-fit identity.",
    },
    "did_estimate": {
        "status": "bit-exact",
        "reference": "synthdid::did_estimate 0.0.9",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "synthdid": "0.0.9",
        },
        "tolerance": "estimate and jackknife SE at 1e-9 on the Prop. 99 replica and a "
        "five-treated panel (observed est 3.1e-15, jackknife SE "
        "5.7e-16); R's 40 placebo and 40 bootstrap replications replayed "
        "at 1e-9 (observed 1.9e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_R_parity.py",
            "tests/reference_parity/_fixtures/did_synth_R.json",
        ],
        "note": "Uniform weights reduce to the 2x2 difference in means, asserted "
        "reference-free at 1e-12. Placebo/bootstrap end-to-end SE is T3 (see "
        "sc_estimate). Regenerate via _generate_did_synth_R.R.",
    },
    "did_timevarying_covariates": {
        "status": "bit-exact",
        "reference": "ptetools::pte_default(d_outcome=TRUE, est_method='reg') and "
        "did::att_gt(est_method='reg')",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ptetools": "1.0.1",
            "did": "2.5.1",
            "DRDID": "1.3.0",
        },
        "tolerance": "ATT(g,t) and overall ATT 1e-9 rel (observed 3.8e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_didvar_parity.py",
            "tests/reference_parity/_fixtures/did_synth_didvar_R.json",
        ],
        "note": "X_{g-1} outcome-regression estimator, never-treated comparison: "
        "every post-period ATT(g,t), the group-aggregated overall ATT "
        "(ptetools overall / did aggte type='group') and the simple aggregate "
        "(did aggte type='simple'), with two covariates and one. ptetools and "
        "did agree with each other to ~1e-14. Point estimates only: the SE is "
        "a unit bootstrap here and a multiplier bootstrap in ptetools (T3), "
        "not compared.",
    },
    "discos": {
        "status": "bit-exact",
        "reference": "DiSCos::DiSCo 0.1.4 (Gunsilius distributional synthetic "
        "controls), mixture = FALSE; mixture = TRUE vs GLPK on DiSCo's "
        "LP",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "DiSCos": "0.1.4",
            "pracma": "2.4.6",
            "quadprog": "1.5.8",
            "CVXR": "1.8.2",
            "Rglpk": "0.6.5.1",
        },
        "tolerance": "quantile weights 1e-11 abs (observed 4.9e-13), counterfactual "
        "quantile functions 1e-10 rel, quantile effects 1e-10 abs "
        "(observed 1.9e-12); mixture LP weights vs GLPK 1e-12 abs, vs "
        "DiSCo's SCS solution 5e-6 abs (observed 7.1e-7)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_synthvar_parity.py",
            "tests/reference_parity/_fixtures/did_synth_synthvar_R.json",
        ],
        "note": "Individual-level data only (the aggregate-panel fallback is a "
        "StatsPAI heuristic and warns). R's random quantile nodes / CDF grids "
        "are replayed from its L'Ecuyer stream and passed via q_nodes / "
        "cdf_grid. Permutation test: T4 -- DiSCos 0.1.4's DiSCo_per_iter "
        "leaves the original treated unit's quantile column at zero; StatsPAI "
        "matches the one-line-patched function (8.3e-12) and reproduces the "
        "unpatched numbers when it zeroes that column (1e-9).",
    },
    "distributional_did": {
        "status": "bit-exact",
        "reference": "didFF::distDD 0.1.0 (Roth & Sant'Anna)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "didFF": "0.1.0",
            "did": "2.5.1",
        },
        "tolerance": "per-bin effect & SE 1e-9 (observed est 2.6e-12 abs, SE 2.5e-10 "
        "rel)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_didvar_parity.py",
            "tests/reference_parity/_fixtures/did_synth_didvar_R.json",
            "tests/reference_parity/test_functional_form_extended_parity.py",
            "tests/reference_parity/_fixtures/didff_extended_reference.json",
        ],
        "note": "Fourteen configurations on did::mpdta: nbins / binpoints / discrete "
        "binning, weights, covariates under dr / reg / ipw, not-yet-treated "
        "comparisons, simple / group / dynamic / calendar aggregation and the "
        "dynamic event window. distDD itself crashes when a bin's influence "
        "function is degenerate (balance_e=1 here); that case is pinned "
        "against distDD's recipe re-run step by step in R, which first "
        "reproduces distDD's own dynamic output to 1e-12. Largest gaps are "
        "the propensity-score cases (logit iterated to tolerance on both "
        "sides).",
    },
    "harvest_did": {
        "status": "bit-exact",
        "reference": "R did::att_gt(control_group='notyettreated', "
        "base_period='universal') for every (cohort, horizon) cell; "
        "did::aggte(type='dynamic') for the event study under "
        "weighting='n_treated'",
        "reference_versions": {"did": "2.5.1", "DRDID": "1.3.0"},
        "tolerance": "Every 2x2 cell (ATT and SE) and every event-study horizon (ATT "
        "and SE) at 1e-9 relative; observed agreement 1.7e-14. The "
        "inverse-variance aggregate over horizons (the default headline), its "
        "weights, SE and pre-trend chi-squared equal at 1e-9 the combination "
        "computed in R from att_gt's cells and influence functions.",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_misc_parity.py",
            "tests/reference_parity/test_parts_m2_did_parity.py",
            "tests/reference_parity/_fixtures/parts_m2_did_R.json",
        ],
        "note": "The estimator had been attributed to Abadie, Angrist, Frandsen & "
        "Pischke (NBER WP 34550, 2025), a survey chapter that defines no such "
        "estimator; its building blocks are Callaway-Sant'Anna cells. "
        "Promoted by removing defects: pre-period placebo cells counted the "
        "treated cohort among its own controls, and every aggregation (event "
        "study, headline aggregate, pre-trend Wald test) treated cells as "
        "independent although they share units -- headline SE 0.062 before, "
        "0.101 after, Monte Carlo sd 0.114.",
    },
    "mc_panel": {
        "status": "bit-exact",
        "reference": "MCPanel::mcnnm_fit (Athey, Bayati, Doudchenko, Imbens & "
        "Khosravi; github.com/susanathey/MCPanel) and fect::fect(method "
        '= "mc")',
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "MCPanel": "0.0 @ " "6b2706fd7c35f3266048ceb22a7e9a61ae1774da",
            "fect": "2.4.1",
            "gsynth": "1.4.0",
        },
        "tolerance": "ATT and fitted untreated matrix 1e-9 rel at fixed lambda "
        "(observed <= 2.6e-13), four fixed-effect modes x two lambdas",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_mc_parity.py",
            "tests/reference_parity/_fixtures/did_synth_mc_R.json",
        ],
        "note": "Fixed lambda: StatsPAI theta = MCPanel lambda_L * |O| / 2 = fect "
        "lambda * N * T (same minimiser). fixed_effects "
        "two-way/unit/time/none = MCPanel (to_estimate_u, to_estimate_v). "
        "References run past their default stopping rules (MCPanel rel_tol = "
        "0, 3000 sweeps; fect tol 1e-15). The bootstrap SE and the heuristic "
        "default lambda have no reference and are not compared. Regenerate "
        "via _generate_did_synth_mc_R.R.",
    },
    "mc_synth": {
        "status": "bit-exact",
        "reference": "MCPanel::mcnnm_fit (Athey, Bayati, Doudchenko, Imbens & "
        "Khosravi; github.com/susanathey/MCPanel) and fect::fect(method "
        '= "mc")',
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "MCPanel": "0.0 @ " "6b2706fd7c35f3266048ceb22a7e9a61ae1774da",
            "fect": "2.4.1",
        },
        "tolerance": "ATT and fitted untreated matrix 1e-9 rel at fixed lambda "
        "(observed <= 6.0e-13), two-way and no-FE x two lambdas",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_mc_parity.py",
            "tests/reference_parity/_fixtures/did_synth_mc_R.json",
        ],
        "note": "Single treated unit (unit 40 from period 21) masked in the same 40 x "
        "25 panel; same shared solver as mc_panel. The placebo-spread SE and "
        "the default K-fold CV lambda (own random folds) have no reference "
        "and are not compared. Regenerate via _generate_did_synth_mc_R.R.",
    },
    "robust_synth": {
        "status": "bit-exact",
        "reference": "scpi::scest(w.constr = list(name = 'ols')) with scdata(constant "
        "= TRUE) and stats::lm (unconstrained SC with intercept); glmnet "
        "(ridge / lasso / elastic net, unpenalised intercept)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "scpi": "4.0.1",
            "glmnet": "4.1.10",
        },
        "tolerance": "OLS weights / intercept / fitted path 1e-10 rel (observed "
        "8.4e-13); penalised paths 1e-8 rel, weights atol 1e-10 "
        "(observed 3.4e-11 abs, glmnet's coordinate-descent stop)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_synthvar_parity.py",
            "tests/reference_parity/_fixtures/did_synth_synthvar_R.json",
        ],
        "note": "Covers variant='unconstrained' (l2 = 0 and the default 0.01) and "
        "'elastic_net'. glmnet is compared after scaling y to unit (1/n) SD "
        "with n*lambda*(1-alpha) = l2 and 2*n*lambda*alpha = l1/sd(y). "
        "variant='penalized' (simplex + ridge) and the placebo SE have no "
        "reference. No canonical package implements Doudchenko & Imbens' "
        "CV-tuned estimator end to end; the penalty is user-set here.",
    },
    "sc_estimate": {
        "status": "bit-exact",
        "reference": "synthdid::sc_estimate 0.0.9 (Arkhangelsky, Athey, Hirshberg, "
        "Imbens & Wager)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "synthdid": "0.0.9",
        },
        "tolerance": "estimate, unit/time weights and jackknife SE at 1e-9 on the "
        "Prop. 99 replica and a five-treated panel (observed est "
        "8.1e-15, jackknife SE 4.8e-15); each of R's 40 placebo and 40 "
        "bootstrap replications replayed at 1e-9 (observed 2.1e-11)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_R_parity.py",
            "tests/reference_parity/_fixtures/did_synth_R.json",
        ],
        "note": "Placebo and bootstrap SEs are Monte-Carlo draws: the replication map "
        "is pinned draw for draw against R's recorded index vectors, the "
        "end-to-end seeded SE only within pooled Monte-Carlo error (T3). "
        "Fixed in the did_synth sweep: all three SE methods now follow "
        "synthdid::vcov (warm start, frozen regularisation, fixed-weight "
        "jackknife over all units). Regenerate via _generate_did_synth_R.R.",
    },
    "scdata": {
        "status": "bit-exact",
        "reference": "R scpi::scdata (features = outcome, no cov.adj, constant = "
        "FALSE)",
        "reference_versions": {
            "scpi": "4.0.1",
            "CVXR": "1.9.2",
            "ECOSolveR": "0.6.1",
            "Qtools": "1.6.0",
            "quantreg": "6.1",
        },
        "tolerance": "A, B, P matrices identical (0 difference) on scpi_germany; "
        "donor order = R sort(B.names).",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_did_synth_scpi_parity.py"],
        "note": "Added by the phase-3 did_synth scpi sweep, which found sp.scest's "
        "lasso / ridge were penalised estimators on standardised data rather "
        "than R scpi's norm-constrained weights, and sp.scpi was not the "
        "Cattaneo-Feng-Titiunik procedure (subsampling variance + Gaussian "
        "PI; intervals 2-4x too narrow on scpi_germany). Both were rewritten; "
        "on 2026-10-20 the family was re-implemented clean-room from the "
        "papers and help pages with R scpi as a black box "
        "(docs/dev/cleanroom/scpi.md).",
    },
    "scest": {
        "status": "aligned",
        "reference": "R scpi::scest (w.constr simplex / lasso / ridge / ols / L1-L2, "
        "V = 'separate')",
        "reference_versions": {
            "scpi": "4.0.1",
            "CVXR": "1.9.2",
            "clarabel": "0.11.2",
            "osqp": "1.0.0",
        },
        "tolerance": "ols and lasso weights at 1e-9 abs; ridge Q / lambda and L1-L2 "
        "Q2 at 1e-10. simplex / ridge / L1-L2 weights are bounded by the "
        "conic solver: R's objective exceeds StatsPAI's exact optimum by "
        "<= 1e-7 relative (CLARABEL gap 1e-8), R's point is feasible, "
        "and ||w_R - w_py|| <= sqrt(gap / lambda_min(B'B)) (observed "
        "2.0e-6 / 1.4e-5 / 2.9e-7).",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_scpi_parity.py",
            "tests/reference_parity/test_scpi_cleanroom_parity.py",
        ],
        "note": "Correctness fix in the phase-3 sweep: lasso / ridge were "
        "penalised coordinate descent / ridge regression with lambda = 1 on "
        "standardised data (weights off by up to 0.23 from R); now ||w||_1 <= "
        "1 and ||w||_2 <= Q with the documented data-driven radius. "
        "lasso_lambda / ridge_lambda deprecated (ignored with "
        "DeprecationWarning); L1-L2 added. Clean-room re-implementation "
        "2026-10-20 (docs/dev/cleanroom/scpi.md); the radius rule on a "
        "screened design (T0 - J <= 10) and user radii are pinned in "
        "test_scpi_cleanroom_parity.py.",
    },
    "scpi": {
        "status": "aligned",
        "reference": "R scpi::scpi (effect = 'unit-time', u.missp, u.sigma = HC1, "
        "u.order = e.order = 1, rho = type-2, e.method = all)",
        "reference_versions": {
            "scpi": "4.0.1",
            "CVXR": "1.9.2",
            "ECOSolveR": "0.6.1",
            "Qtools": "1.6.0",
            "quantreg": "6.1",
        },
        "tolerance": "On R's weights: rho, Q.star, u.mean, Omega, Sigma, e.mean at "
        "1e-9; out-of-sample e.var and gaussian / ls / qreg bounds at "
        "1e-9 against R with rrq(method = 'br') (exact LP) and 5e-4 abs "
        "against the default Frisch-Newton rrq. In-sample simulation fed "
        "R's draws: per-draw median <= 1e-6 and max <= 2e-4 vs ECOS at "
        "1e-12, quantile bounds at 1e-5; vs default ECOS (1e-8) bounds "
        "within 2e-3 abs. Average-effect CI = scdataMulti(effect = "
        "'unit') within 5e-4. J > T0 (California, 38 donors) covered.",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_scpi_parity.py",
            "tests/reference_parity/test_scpi_cleanroom_parity.py",
        ],
        "note": "Correctness fix in the phase-3 sweep: sp.scpi was a different "
        "procedure under the scpi name (subsampling in-sample variance, "
        "residual-variance out-of-sample term, Gaussian PI, invented SE / "
        "p-value); now the Cattaneo-Feng-Titiunik procedure solved exactly "
        "(active-set QCQP per draw, exact LP quantile regressions), "
        "re-implemented clean-room on 2026-10-20 with R scpi as a black box "
        "(docs/dev/cleanroom/scpi.md); the conventions the papers leave open "
        "are pinned on 17 more configurations in "
        "test_scpi_cleanroom_parity.py. Simulated bounds with "
        "StatsPAI's own RNG are Monte Carlo relative to R (T3); pass draws= "
        "to reproduce R. Default simplex end-to-end rho / df differ from R "
        "because CLARABEL leaves one donor at 2.0e-6 >= scpi's 1e-6 active "
        "threshold (T4; R's own L1-L2 fit of the same optimum reproduces "
        "StatsPAI's rho).",
    },
    "shift_share_se": {
        "status": "bit-exact",
        "reference": "R ShiftShareSE::ivreg_ss (Adao, Kolesar & Morales), AKM row; "
        "Stata SSC ivreg_ss",
        "reference_versions": {
            "R": "4.5.2",
            "ShiftShareSE": "1.1.0",
            "Stata": "18 MP",
            "ivreg_ss": "SSC 20241116",
        },
        "tolerance": "1e-9 rel on beta and the AKM / AKM0 / EHW / Homoscedastic SEs; "
        "observed <= 6e-14",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_did_synth_shiftshare_parity.py",
            "tests/reference_parity/_fixtures/did_synth_shiftshare_R.json",
            "tests/reference_parity/_fixtures/did_synth_shiftshare_stata.json",
        ],
        "note": "Applied to an sp.bartik 2SLS fit with and without controls. Until "
        "this sweep it used the second-stage fitted values as the instrument "
        "and returned 0.0176 against AKM's 0.2904; it now raises on results "
        "that do not record the shift-share inputs.",
    },
    "spillover_did": {
        "status": "bit-exact",
        "reference": "R did::att_gt(control_group='nevertreated') + "
        "did::aggte(type='simple') per group (direct / ring r, ring "
        "cohort = exposure onset); single cohort also fixest::feols(dbar "
        "~ treat + ring1 + ring2, vcov='hetero', ssc(adj=FALSE))",
        "reference_versions": {"did": "2.5.1", "DRDID": "1.3.0", "fixest": "0.14.0"},
        "tolerance": "Direct and ring effects, their SEs and every (group, onset "
        "cohort, period) cell at 1e-9 relative on a single-cohort and a "
        "staggered spatial panel; observed agreement 1e-14. The ring "
        "construction is recomputed independently in R from the "
        "coordinates.",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_did_synth_misc_parity.py"],
        "note": "No package implements Butts's ring estimator; the regression step is "
        "pinned to the fixest form in Butts's own replication code and every "
        "design to did on the constructed groups. Promoted by removing two "
        "defects: under staggered adoption every ring unit entered every "
        "cohort's cell regardless of when it was exposed (ring effects 0.79 / "
        "0.25 against did's 1.24 / 0.40), and the cohort-share weight term "
        "was missing from the standard errors (direct SE 0.078 vs 0.091). "
        "Single-cohort output is unchanged.",
    },
    "ssaggregate": {
        "status": "bit-exact",
        "reference": "R ShiftShareSE::ivreg_ss / reg_ss (Adao, Kolesar & Morales) and "
        "ssaggregate (Borusyak, Hull & Jaravel; R kylebutts/ssaggregate "
        "+ AER::ivreg/sandwich HC0); Stata SSC ivreg_ss / reg_ss and "
        "ssaggregate + ivreg2, robust",
        "reference_versions": {
            "R": "4.5.2",
            "ShiftShareSE": "1.1.0",
            "ssaggregate (R)": "0.0.0.9000 (GitHub "
            "kylebutts/ssaggregate@22df93980250891a0cc247f6020136cd33c65ba2)",
            "AER": "1.2.16",
            "sandwich": "3.1.1",
            "Stata": "18 MP",
            "reg_ss / ivreg_ss": "SSC 20241116",
            "ssaggregate (Stata)": "SSC 1.2.2 (20200826)",
        },
        "tolerance": "1e-9 rel on beta, every SE row (Homoscedastic, EHW, Reg. "
        "cluster, AKM, AKM0), AKM/AKM0 CIs and the shock-level frame; "
        "p-values also atol 1e-15 (references use 2*(1-Phi)); observed "
        "<= 6e-14 (frame 2.9e-13)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_did_synth_shiftshare_parity.py",
            "tests/reference_parity/_fixtures/did_synth_shiftshare_R.json",
            "tests/reference_parity/_fixtures/did_synth_shiftshare_stata.json",
        ],
        "note": "Incomplete shares (row sums 0.55-0.95), IV and OLS (reduced-form) "
        "modes, with and without controls, region clustering, AKM0 at alpha "
        "0.05 and 0.10. Until this sweep the AKM SE used u_k = sum_i s_ik Z_i "
        "e_i instead of hX_k * s_k'e and was 4.4x too small on this data "
        "(0.0665 vs 0.2904); the BHJ shock-level aggregation did not exist. "
        "Regenerate via _generate_did_synth_shiftshare_R.R and "
        "_fixtures/_generate_did_synth_shiftshare_stata.do.",
    },
    "staggered_cs": {
        "status": "bit-exact",
        "reference": "staggered::staggered_cs 1.2.2 (Roth & Sant'Anna)",
        "reference_versions": {"R": "4.5.2", "staggered": "1.2.2"},
        "tolerance": "estimate, Neyman SE and adjusted SE at abs 1e-9 on mpdta, a "
        "randomised rollout and a null panel x simple/cohort/calendar "
        "(observed rel 6.6e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_staggered_extended_parity.py",
            "tests/reference_parity/_fixtures/staggered_extended_reference.json",
        ],
        "note": "Also Track A module 82_staggered row cs_simple (R and Stata). "
        "Plug-in weights (beta = 1), every not-yet-treated cohort as control, "
        "units treated in the first period dropped -- as R staggered_cs. "
        "Regenerate via _generate_staggered_extended_R.R.",
    },
    "staggered_sa": {
        "status": "bit-exact",
        "reference": "staggered::staggered_sa 1.2.2 (Roth & Sant'Anna)",
        "reference_versions": {"R": "4.5.2", "staggered": "1.2.2"},
        "tolerance": "estimate, Neyman SE and adjusted SE at abs 1e-9 on mpdta, a "
        "randomised rollout and a null panel x simple/cohort/calendar "
        "(observed rel 6.6e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_staggered_extended_parity.py",
            "tests/reference_parity/_fixtures/staggered_extended_reference.json",
        ],
        "note": "Also Track A module 82_staggered row sa_simple (R and Stata). "
        "Plug-in weights with only the last-treated cohort as control -- as R "
        "staggered_sa. Regenerate via _generate_staggered_extended_R.R.",
    },
    "staggered_synth": {
        "status": "bit-exact",
        "reference": "augsynth::multisynth 0.2.0 (Ben-Michael, Feller & Rothstein; "
        "partially pooled SCM for staggered adoption)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "augsynth": "0.2.0",
            "osqp": "1.0.0",
        },
        "tolerance": "ATT, per-unit / per-cohort ATT, event-time ATT and jackknife SE "
        "1e-8 rel (observed <= 2.6e-11); weights 1e-8 abs (observed "
        "2.1e-10); nu 1e-8, imbalance norms 1e-6 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_did_synth_synthvar_parity.py",
            "tests/reference_parity/_fixtures/did_synth_synthvar_R.json",
        ],
        "note": "Six multisynth configurations on one staggered panel: nu = 0 / 0.5 / "
        "auto, fixedeff on and off, time_cohort = TRUE, n_lags = 5 with "
        "lambda = 0.1, and multisynth's own defaults; jackknife SE via "
        "summary(inf_type = 'jackknife'). multisynth run with OSQP at eps "
        "1e-12; StatsPAI solves the same QP exactly by active set. The "
        "placebo SE (StatsPAI's default se_method) has no reference. "
        "Regenerate via _generate_did_synth_synthvar_R.R.",
    },
    # ======================================================================
    # Cross-language campaign, phase 3 round 2 (2026-09). Deliverables:
    # docs/dev/campaign_phase3/r2_<family>.md. structural_break, mgwr and
    # gformula_ice_fn supersede their round-1 records (same tests plus more).
    # ======================================================================
    # ---- round 2: round-1 open items (9) ----
    "contrast": {
        "status": "bit-exact",
        "reference": "Stata 18 margins r.g / rb3.g / ar.g / gw.g",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-10 rel (observed <= 7.9e-15 est / 4.9e-15 SE)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_r2_postest_parity.py",
            "tests/reference_parity/_fixtures/r2_postest_stata.json",
        ],
        "note": "Contrasts of predictive margins (asobserved). Stata's contrast "
        "command is asbalanced and holds interacting continuous covariates at "
        "0; both mechanisms asserted as identities.",
    },
    "gformula_ice_fn": {
        "status": "bit-exact",
        "reference": "ltmle::ltmle 1.3.0 (gcomp = TRUE, SL.library = list(Q = "
        "'SL.lm')) point estimate; base-R lm() ICE with geex::m_estimate "
        "1.1.1 sandwich SE",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ltmle": "1.3.0",
            "SuperLearner": "2.0.40",
            "geex": "1.1.1",
        },
        "tolerance": "point 1e-10 rel vs ltmle (observed 2.1e-11), 1e-12 vs hand lm "
        "(observed 2.4e-15); sandwich SE 1e-9 rel (observed 7.1e-12)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_r2_teffects_parity.py",
            "tests/reference_parity/_fixtures/r2_teffects_R.json",
            "tests/reference_parity/test_teffects_R_parity.py",
            "tests/reference_parity/_fixtures/teffects_R.json",
        ],
        "note": "Pooled sequential regression, 2- and 4-period regimes; ltmle sets "
        "past A to the regime, sp keeps them observed (identical under OLS on "
        "nested histories). SL.lm clips to [0, 1]: the binary-Yb always-treat "
        "block, where the clip binds, is a documented convention gap.",
    },
    "malmquist": {
        "status": "aligned",
        "reference": "sfaR::sfacross 1.0.1 per period + sfaR::efficiencies (teBC / "
        "teJLMS); TC from sfaR betas",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sfaR": "1.0.1",
            "metafrontier": "0.3.1",
        },
        "tolerance": "EC / TC / M 1e-6 rel (observed 2.7e-7); "
        "metafrontier::malmquist_meta(method='sfa') EC_group and "
        "1/TC_group 1e-8, and 2e-5 in the one group-period whose "
        "likelihood has its supremum at sigma_v = 0",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_r2_frontier_parity.py",
            "tests/reference_parity/_fixtures/r2_frontier_R.json",
        ],
        "note": "Default efficiency='bc': EC = TE_{t+1}/TE_t (Battese-Coelli, each "
        "period's own frontier), TC = exp(0.5 (x_t + x_{t+1})'(b_{t+1} - "
        "b_t)), M = EC * TC. metafrontier's TC_group uses Farrell distances "
        "and equals 1 / TC. efficiency='residual' (pre-1.29.0 default, "
        "composed-residual EC) has no package reference. Regenerate via "
        "_generate_r2_frontier_R.R.",
    },
    "margins_at": {
        "status": "bit-exact",
        "reference": "Stata 18 margins, at(...); R marginaleffects::avg_predictions",
        "reference_versions": {
            "Stata": "18",
            "R": "R version 4.5.2 (2025-10-31)",
            "marginaleffects": "0.32.0",
        },
        "tolerance": "1e-10 rel (observed <= 3.5e-15 est / SE; marginaleffects SE "
        "1.8e-10, numerical Jacobian)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_r2_postest_parity.py",
            "tests/reference_parity/_fixtures/r2_postest_stata.json",
            "tests/reference_parity/_fixtures/r2_postest_R.json",
        ],
        "note": "Single and multiple at-variables, at() on a factor, g##c.x and "
        "g##i.h, OLS / vce(robust) / vce(cluster). Predictive margins average "
        "over the observed covariates (asobserved).",
    },
    "mgwr": {
        "status": "bit-exact",
        "reference": "PySAL mgwr 2.2.1 Sel_BW(multi=True).search() + MGWR.fit() "
        "(authors' implementation); fixed-bandwidth back-fitting also "
        "GWmodel::gwr.multiscale 2.4.1",
        "reference_versions": {
            "python": "3.13.9",
            "mgwr": "2.2.1",
            "numpy": "2.2.6",
            "R": "R version 4.5.2 (2025-10-31)",
            "GWmodel": "2.4.1",
        },
        "tolerance": "bandwidths, initial bandwidth, bandwidth history and iteration "
        "count exact; betas 1e-9 rel (observed 3.0e-12); SEs, ENP_j, "
        "tr(S), sigma2, AICc/AIC/BIC 1e-10 rel (observed <= 1e-15); SOC "
        "path 1e-9 (observed 8e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_r2_spatial_parity.py",
            "tests/reference_parity/_fixtures/r2_spatial_mgwr.json",
            "tests/reference_parity/test_spatial_survey_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_survey_R.json",
        ],
        "note": "Georgia, y = PctBach, X = (PctFB, PctBlack, PctRural) standardised "
        "(ddof 0) as in mgwr's docs; adaptive bisquare AICc, fixed Gaussian "
        "AICc, adaptive bisquare CV (200 sweeps, not converged on either "
        "side), adaptive exponential BIC with multi_bw_min 20. The search is "
        "mgwr's golden_section (delta 0.38197, integer probes, memo, "
        "2-decimal rounding), kernel eps 1.0000001, SOC stop and 5-sweep "
        "bandwidth freeze; SEs from replaying the bandwidth history. "
        "kernel_eps = 1 reproduces GWmodel's fixed-bandwidth fixed point. "
        "GWmodel's own bandwidth search is a different algorithm and is not "
        "reproduced. Regenerate via _generate_r2_spatial_mgwr.py (mgwr on "
        "PYTHONPATH) and _generate_spatial_survey_R.R. Sides: the R leg is "
        "GWmodel::gwr.multiscale at fixed bandwidths; the bandwidth search is "
        "pinned to PySAL mgwr 2.2.1 (Python, the authors' implementation).",
    },
    "policy_value": {
        "status": "bit-exact",
        "reference": "grf::average_treatment_effect(subset = policy == 1) x "
        "mean(policy) on grf get_scores; "
        "policytree::double_robust_scores reward contrast",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "grf": "2.6.1",
            "policytree": "1.2.4",
        },
        "tolerance": "1e-12 rel (observed 6.7e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_r2_teffects_parity.py",
            "tests/reference_parity/_fixtures/r2_teffects_R.json",
        ],
        "note": "Value gain over treat-none, mean(Gamma * pi), on grf's own AIPW "
        "scores (causal_forest seed 7); the scores are an input, so forest "
        "randomness does not enter. No SE.",
    },
    "pwcompare": {
        "status": "bit-exact",
        "reference": "Stata 18 margins g, pwcompare(effects) "
        "mcompare(noadjust|bonferroni|sidak); R emmeans pairs(adjust=)",
        "reference_versions": {
            "Stata": "18",
            "R": "R version 4.5.2 (2025-10-31)",
            "emmeans": "2.0.3",
        },
        "tolerance": "1e-10 rel (observed <= 7.9e-15 diff / 4.9e-15 SE)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_r2_postest_parity.py",
            "tests/reference_parity/_fixtures/r2_postest_stata.json",
            "tests/reference_parity/_fixtures/r2_postest_R.json",
        ],
        "note": "Six pairwise comparisons, OLS / robust / cluster, additive, g##c.x "
        "and g##i.h. Holm intervals follow the emmeans convention "
        "(Bonferroni).",
    },
    "structural_break": {
        "status": "bit-exact",
        "reference": "strucchange::Fstats + sctest(type = 'supF') / breakpoints; "
        "mbreaks::dosequa (Bai-Perron sequential); Stata estat sbsingle",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "strucchange": "1.5.4",
            "mbreaks": "1.0.1",
            "Stata": "18",
        },
        "tolerance": "statistics 1e-10 rel (observed <= 1e-14); sup-F p-values 1e-10 "
        "rel for p > 1e-6, 1e-13 abs below (R uses 1 - pchisq); break "
        "dates exact",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_r2_ts_parity.py",
            "tests/reference_parity/_fixtures/r2_ts_R.json",
            "tests/reference_parity/_fixtures/r2_ts_Stata.json",
            "tests/reference_parity/test_timeseries_R_parity.py",
        ],
        "note": "sup-F p-value = Hansen (1997) pv_sup (table equal to strucchange "
        "sc.beta.sup and Stata pvalsup) at strucchange's lambda; "
        "method='bai-perron' = mbreaks::dosequa(prewhit=0, robust=0, "
        "hetdat=1, hetvar=0), 6 series x 4 levels, every step statistic "
        "matched to the traced pftest; 'global' = breakpoints (round 1). "
        "xtbreak's F(l+1|l) is the BP test with global breaks and a pooled "
        "sigma (convention, rebuilt). The default bai-perron path was a "
        "binary segmentation with a full-sample null before this round.",
    },
    "zisf": {
        "status": "aligned",
        "reference": "Stata chks 1.1 (estimation(zsf) eoption(ml)); R sfa::zsfm 1.2.0 "
        "(ZISF / ZISF_Z, likelihood at its optimum)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "sfa": "1.2.0",
            "numDeriv": "2016.8.1.1",
            "stata": "18",
            "chks": "1.1 (chks.pkg dated 20190320)",
        },
        "tolerance": "estimates and OIM SEs 1e-6 rel (observed chks 8.6e-8 / 9.4e-8; "
        "sfa likelihood at its optimum 1.3e-8 / 5.4e-8); sfa's reported "
        "L-BFGS-B point 5e-5 / 5e-4 (observed 1.6e-5 / 1.8e-4)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_r2_frontier_parity.py",
            "tests/reference_parity/_fixtures/r2_frontier_R.json",
            "tests/reference_parity/_fixtures/r2_frontier_stata.json",
        ],
        "note": "chks drops rows with y <= 0 (ln(depvar) check), so it is run on y + "
        "10 and _cons - 10 is compared. sfa ZISF parameterises P = "
        "exp(-|gamma|) and sigma as SDs (mapped by the delta method); ZISF_Z "
        "uses the same logit link; cost via inefdec=FALSE. sfa's reported "
        "point stops at score ~3e-4; the T2 comparison is its own "
        "log-likelihood Newton-polished to score <= 3.5e-8. Regenerate via "
        "_generate_r2_frontier_R.R and "
        "_fixtures/_generate_r2_frontier_stata.do.",
    },
    # ---- round 2: RD remaining (rd2d, rd_discrete) (3) ----
    "rd2d": {
        "status": "bit-exact",
        "reference": "R rd2d::rd2d / rd2d.distance 1.0.1 (Cattaneo, Titiunik & Yu)",
        "reference_versions": {"R": "4.5", "rd2d": "1.0.1", "sandwich": "3.1.1"},
        "tolerance": "estimate.p/q, std.err.p/q, t, CI, cross-point covariance rel "
        "1e-9 (observed 1.6e-11); bandwidths rel 1e-8 (observed "
        "1.2e-12); N exact",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_open_R_parity.py",
            "tests/reference_parity/_fixtures/rd_open_R.json",
        ],
        "note": "Location and distance approaches, sharp/fuzzy, clusters, HC0-3, "
        "joint/separate, 8 bwselect rules, kinks, mass points, WBATE "
        "headline. The radial kernel follows rd2d 1.0.1, also pinned to "
        "lm()+sandwich; through 1.69.0 its window was that of rd2d 1.0.0, "
        "sqrt(2) times as wide. Through 1.28.0 a different, pooled "
        "estimator.",
    },
    "rd2d_bw": {
        "status": "bit-exact",
        "reference": "R rd2d::rdbw2d / rdbw2d.distance 1.0.1",
        "reference_versions": {"R": "4.5", "rd2d": "1.0.1"},
        "tolerance": "per-point bandwidths rel 1e-8 (observed 5.0e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_open_R_parity.py",
            "tests/reference_parity/_fixtures/rd_open_R.json",
        ],
        "note": "With the selectors' own defaults (bwcheck 20, scaleregul 1). Returns "
        "a DataFrame since 1.29.0.",
    },
    "rd_discrete": {
        "status": "aligned",
        "reference": "R RDHonest::RDHonest / RDHonestBME 1.0.1.9000 (Kolesar)",
        "reference_versions": {"R": "4.5", "RDHonest": "1.0.1.9000"},
        "tolerance": "estimate, std.error, maximum.bias, conf.low/high rel 1e-9 at "
        "fixed h and for BME; 1e-6 when RDHonest selects h and M "
        "(optimiser)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_rd_open_R_parity.py",
            "tests/reference_parity/_fixtures/rd_open_R.json",
        ],
        "note": "method='bsd' = RDHonest, 'bme' = RDHonestBME. RDHonestBME's p-value "
        "adds the bias in outcome units to a z statistic; reproduced as "
        "p_value_rdhonest, headline uses bias/SE. Through 1.28.0 SEs were "
        "understated by ~sqrt(bin size).",
    },
    # ---- round 2: decomposition / QTE (5) ----
    "cfm_decompose": {
        "status": "aligned",
        "reference": "Stata cdeco, method(logit) 1.0.2 with drprocess (Chernozhukov, "
        "Fernandez-Val & Melly)",
        "reference_versions": {
            "Stata": "18.0 MP",
            "cdeco": "1.0.2 01mar2023 (bmelly/Stata "
            "counterfactual, Distribution-Date 20220803)",
        },
        "tolerance": "CDFs at the thresholds 1e-8 abs (observed 2.4e-10: Stata's "
        "logit stops at its default tolerance); quantiles 1e-12 abs "
        "(observed 0)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_decomp_qte_parity.py",
            "tests/reference_parity/_fixtures/decomp_qte_Stata.json",
        ],
        "note": "Requires thresholds= (39 shared thresholds 1.5(0.05)3.4) and "
        "inversion='step' (cdeco's getquantile). The default "
        "inversion='interpolate' is a smoothed quantile, not cdeco's.",
    },
    "fairlie": {
        "status": "bit-exact",
        "reference": "Stata fairlie 1.0.7 (Jann, SSC)",
        "reference_versions": {"Stata": "18.0 MP", "fairlie": "1.0.7 16jun2008 (SSC)"},
        "tolerance": "tightly converged logit/probit: contributions and SEs 1e-12 rel "
        "(observed 4.5e-15 / 5.4e-14); at Stata's default logit "
        "tolerance contributions 1e-8 and SEs 1e-5 (observed 1.6e-10 / "
        "1.6e-6)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_decomp_qte_parity.py",
            "tests/reference_parity/_fixtures/decomp_qte_Stata.json",
        ],
        "note": "Equal group sizes (500/500), so fairlie draws no subsample and its "
        "rank-to-rank matching is deterministic. Logit ref 0/1 and probit.",
    },
    "mediation_decompose": {
        "status": "bit-exact",
        "reference": "Stata paramed (Liu & Emsley, SSC), yreg(linear) mreg(linear) "
        "with interaction",
        "reference_versions": {"Stata": "18.0 MP", "paramed": "SSC"},
        "tolerance": "CDE/NDE/NIE/total and delta-method SEs 1e-12 rel (observed "
        "9.5e-15)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_decomp_qte_parity.py",
            "tests/reference_parity/_fixtures/decomp_qte_Stata.json",
        ],
        "note": "With covariates, all numbers match. Without covariates paramed's NIE "
        "standard error uses theta3 where theta2 + theta3 belongs; the test "
        "reconstructs paramed's number from that gradient exactly and "
        "StatsPAI's from the correct one (T4 on that single SE).",
    },
    "melly_decompose": {
        "status": "bit-exact",
        "reference": "Stata cdeco, method(qr) 1.0.2 (Chernozhukov, Fernandez-Val & "
        "Melly; bmelly/Stata counterfactual)",
        "reference_versions": {
            "Stata": "18.0 MP",
            "cdeco": "1.0.2 01mar2023 (bmelly/Stata "
            "counterfactual, Distribution-Date 20220803)",
        },
        "tolerance": "fitted and counterfactual quantiles 1e-10 rel (observed "
        "6.2e-16); QR process coefficients 1e-12 abs (observed 7.5e-15)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_decomp_qte_parity.py",
            "tests/reference_parity/_fixtures/decomp_qte_Stata.json",
        ],
        "note": "100 exact quantile regressions at (j-0.5)/100 (Stata simplex), "
        "pooled predictions inverted with mm_quantile definition 2, both "
        "reference directions. Evaluated at offset quantiles (0.10003, ...) "
        "so that tau*N is never an integer. Regenerate via "
        "_fixtures/_generate_decomp_qte_stata.do.",
    },
    "shapley_inequality": {
        "status": "aligned",
        "reference": "Stata shapley2 1.5 (Chavez Juarez) over regress + ineqdeco "
        "(Jenkins)",
        "reference_versions": {"Stata": "18.0 MP", "shapley2": "1.5 10jun15 (SSC)"},
        "tolerance": "value function v(S) 1e-11 rel (observed 1.4e-13); Shapley "
        "values 1e-6 rel (observed 2.7e-7, shapley2 routes v(S) through "
        "float variables); totals 1e-12",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_decomp_qte_parity.py",
            "tests/reference_parity/_fixtures/decomp_qte_Stata.json",
        ],
        "note": "GE(0), GE(1), GE(2). For index='gini' StatsPAI reports the "
        "bias-corrected Gini; ineqdeco's plug-in Gini value function is "
        "matched to 2e-12 by gini_population.",
    },
    # ---- QJE Nov 2026 gap pass (2026-10-28) ----
    "sharpened_qvalues": {
        "status": "bit-exact",
        "reference": "Anderson (2008) fdr_sharpened_qvalues.do (last modified "
        "11/20/07; Wayback copy, sha256 in the .do header), run unchanged",
        "reference_versions": {"Stata": "18.0 MP"},
        "tolerance": "exact equality after float rounding (16 p-vectors, 2,474 "
        "p-values, M = 1 to 2,000)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_sharpened_qvalues_stata_parity.py",
            "tests/reference_parity/_fixtures/sharpened_qvalues_Stata.csv",
        ],
        "note": "Default reproduces the do-file's 0.001 q grid, including its "
        "float storage and macro rounding; exact=True gives the continuous "
        "q-value (grid value = exact rounded up to 0.001).",
    },
    "summary_index": {
        "status": "bit-exact",
        "reference": "Stata swindex (SSC, 2021-02-24) for the Anderson index; "
        "summarize / egen / Mata by hand for KLK, weights, imputation",
        "reference_versions": {"Stata": "18.0 MP", "swindex": "2021-02-24 (SSC)"},
        "tolerance": "1e-10 rel / 1e-12 abs (observed 2.8e-15 under set type "
        "double)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_summary_index_parity.py",
            "tests/reference_parity/_fixtures/summary_index_Stata.csv",
        ],
        "note": "swindex drops a missing component from numerator and "
        "denominator (its code, not its help file); followed. Under Stata's "
        "default float storage the gap is 3e-7 and is reported, not graded.",
    },
    "shapley_r2": {
        "status": "aligned",
        "reference": "R domir 1.3.0 and relaimpo 2.2.7 (lmg); Stata shapley2 1.5",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "domir": "1.3.0",
            "relaimpo": "2.2.7",
            "Stata": "18.0 MP",
            "shapley2": "1.5 10jun15 (SSC)",
        },
        "tolerance": "R 1e-10 rel (observed 8e-15); Stata 1e-6 rel (observed "
        "3.2e-7, shapley2 stores subset R2 as float)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_shapley_r2_parity.py",
            "tests/reference_parity/_fixtures/shapley_r2_R.json",
            "tests/reference_parity/_fixtures/shapley_r2_Stata.json",
        ],
        "note": "Owen values (groups=) have no external reference; they rest on "
        "the analytic identities in the test.",
    },
    "krippendorff_alpha": {
        "status": "bit-exact",
        "reference": "Stata kalpha 1.3.0 and kappaetc 2.1.0; R irr::kripp.alpha 0.85",
        "reference_versions": {
            "Stata": "18.0 MP",
            "kalpha": "1.3.0",
            "kappaetc": "2.1.0",
            "R": "R version 4.5.2 (2025-10-31)",
            "irr": "0.85",
        },
        "tolerance": "1e-10 rel (observed 2e-16), four levels with missing codings",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_krippendorff_alpha_parity.py",
            "tests/reference_parity/_fixtures/krippendorff_R.json",
            "tests/reference_parity/_fixtures/krippendorff_Stata.json",
        ],
        "note": "The bootstrap CI is a stochastic screen against kalpha's, not "
        "graded.",
    },
    "fmm": {
        "status": "aligned",
        "reference": "Stata 18 fmm (regress / logit / poisson, lcprob()); R "
        "flexmix 2.3-20 as a second reference for Poisson",
        "reference_versions": {"Stata": "18.0 MP", "flexmix": "2.3-20"},
        "tolerance": (
            "ll 2.2e-16, coefficients and SEs 1.4e-8 on 12 of 13 cases (budget "
            "1e-6); 2-class logit without lcprob 2e-6 / 6e-6: Stata's e(ll) "
            "exceeds its own ll at e(b) by 3.6e-7, and Stata's mlexp with the "
            "likelihood written out gives our estimates (1e-10) and standard "
            "errors (7e-8)"
        ),
        "sides": ["py", "Stata", "R"],
        "test": [
            "tests/reference_parity/test_fmm_stata_parity.py",
            "tests/reference_parity/_fixtures/fmm_Stata.json",
            "tests/reference_parity/test_fmm_flexmix_parity.py",
            "tests/reference_parity/_fixtures/fmm_flexmix_R.json",
        ],
        "note": "flexmix's Gaussian variance is not the MLE (divisor "
        "(n-p)sum(post)/n); pinned as a convention row, not graded.",
    },
    "iv_mediate": {
        "status": "bit-exact",
        "reference": "Stata ivmediate 1.0.4 (Dippel, Ferrara and Heblich), SSC",
        "reference_versions": {"Stata": "18.0 MP", "ivmediate": "1.0.4"},
        "tolerance": "1e-9 rel (coefficients and F 1e-14, 3x3 V 1.6e-11)",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_iv_mediate_stata_parity.py",
            "tests/reference_parity/_fixtures/iv_mediate_Stata.json",
        ],
        "note": "Seven specifications: no controls, covariates and a 40-level "
        "absorbed factor, each under iid, robust and cluster variances.",
    },
    "suest": {
        "status": "bit-exact",
        "reference": "Stata suest after regress (one-way); stacked reghdfe "
        "6.13.1 for multi-way clusters and absorbed effects",
        "reference_versions": {"Stata": "18.0 MP", "reghdfe": "6.13.1"},
        "tolerance": "suest 1e-10 rel (observed 7e-15 on b and V); stacked "
        "identities 1e-9 after reghdfe's (N-1)/(N-K) factor",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_suest_multiway_fe_parity.py",
            "tests/reference_parity/_fixtures/suest_fe_Stata.json",
        ],
        "note": "When the two-way matrix is not PSD, reghdfe clips eigenvalues "
        "in its standardized basis and suest in original units; the test "
        "reproduces reghdfe by doing the same.",
    },
    # ---- round 2: grf operators / CATE / OPE / DML (14) ----
    "average_treatment_effect": {
        "status": "bit-exact",
        "reference": "grf::average_treatment_effect 2.6.1 (target.sample all, "
        "treated, control, overlap), forest outputs held fixed",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "grf": "2.6.1"},
        "tolerance": "estimate and std.err 1e-10 rel (observed 2.0e-15)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "Factored evidence: grf grows one causal forest (2000 trees, seed 42) "
        "and its OOB tau.hat, Y.hat and W.hat are frozen in the fixture; "
        "StatsPAI's operator runs on exactly those vectors. The forest itself "
        "is not pinnable across implementations (see causal_forest). clip=0 "
        "on the comparison (grf does not clip); the default clip=0.01 is "
        "asserted inert on this fixture.",
    },
    "blp_test": {
        "status": "bit-exact",
        "reference": "GenericML::BLP 0.2.3 (vcovHC const and HC1; with and without "
        "the baseline proxy)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "GenericML": "0.2.3",
            "sandwich": "3.1.1",
        },
        "tolerance": "beta and SE 1e-10 rel (observed 2.3e-15); one-sided p 1e-8 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "Grade covers the weighted regression given the CATE proxy, "
        "propensity and baseline proxy (identical inputs on both sides); the "
        "default out-of-fold proxy refit is StatsPAI's own.",
    },
    "grf_calibration": {
        "status": "bit-exact",
        "reference": "grf::test_calibration 2.6.1 (vcov.type HC3 default and HC1; "
        "with clusters, with and without equalize.cluster.weights), forest "
        "outputs held fixed",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "grf": "2.6.1",
            "sandwich": "3.1.1",
        },
        "tolerance": "coef, se, t 1e-10 rel without clusters, 1e-9 rel with; "
        "one-sided p-value 1e-8 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "The regression given its inputs: grf's OOB tau.hat, Y.hat and "
        "W.hat are frozen in the fixtures and passed in directly. The grade "
        "says nothing about predictions the caller makes; those must be "
        "out-of-sample for the test to be valid. Clustered rows are in "
        "tests/reference_parity/test_grf_cluster_operator_parity.py.",
    },
    "calibration_test": {
        "status": "bit-exact",
        "reference": "grf::test_calibration 2.6.1 (vcov.type HC3 default and HC1), "
        "forest outputs held fixed",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "grf": "2.6.1",
            "sandwich": "3.1.1",
        },
        "tolerance": "coef, se, t 1e-10 rel (observed 1.1e-15); one-sided p-value "
        "1e-8 rel (observed 1.6e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "Factored evidence: grf grows one causal forest (2000 trees, seed 42) "
        "and its OOB tau.hat, Y.hat and W.hat are frozen in the fixture; "
        "StatsPAI's operator runs on exactly those vectors. The forest itself "
        "is not pinnable across implementations (see causal_forest).",
    },
    "cate_eval": {
        "status": "aligned",
        "reference": "grf::rank_average_treatment_effect 2.6.1 (AUTOC, QINI, TOC), "
        "fed grf's nuisances; shares sp.rate's operator",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "grf": "2.6.1"},
        "tolerance": "Point estimate (AUTOC, QINI) and TOC curve on q = 0.1..1 exact "
        "at 1e-10 rel (observed 4.6e-15), including a 30-group "
        "tied-priority case against rank_average_treatment_effect.fit. "
        "SE is T3: the analytic rank-corrected influence-function SE is "
        "compared with grf's half-sample bootstrap (R = 2000) at 6% rel "
        "(observed 2.6% AUTOC, 1.7% QINI).",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "Given e_hat, m_hat, mu1_hat, mu0_hat from grf's forest (no internal "
        "cross-fit). Factored evidence: grf grows one causal forest (2000 "
        "trees, seed 42) and its OOB tau.hat, Y.hat and W.hat are frozen in "
        "the fixture; StatsPAI's operator runs on exactly those vectors. The "
        "forest itself is not pinnable across implementations (see "
        "causal_forest).",
    },
    "direct_method": {
        "status": "bit-exact",
        "reference": "Open Bandit Pipeline (obp) 0.5.7 DirectMethod (same "
        "reward-model matrix via q_hat=)",
        "reference_versions": {"obp": "0.5.7"},
        "tolerance": "value 1e-12 rel (observed 0.0); SE identity 1e-10",
        "sides": ["py"],
        "test": [
            "tests/reference_parity/test_ml_causal_obp_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_obp.json",
        ],
        "note": "Python cross-package reference, not R or Stata: no R/Stata "
        "implementation takes K-action logged-bandit data with given "
        "behaviour and evaluation policies. Behaviour propensities, "
        "evaluation policy and a fixed reward model (q_hat=) are columns of "
        "ml_causal_ope.csv, so the estimator is deterministic. obp reports "
        "bootstrap intervals only; the analytic SE is checked as sd(obp round "
        "rewards)/sqrt(n) at 1e-10. The default internal random-forest reward "
        "model is not graded.",
    },
    "dml_model_averaging": {
        "status": "aligned",
        "reference": "ddml::ddml_plm 0.3.1 (shortstack = TRUE, ensemble_type = "
        "'nnls1'), OLS candidates, shared folds",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ddml": "0.3.1",
            "sandwich": "3.1.1",
        },
        "tolerance": "short-stacking weights 1e-10 (observed 4.4e-14); ddml's final "
        "lm(y_r ~ d_r) with intercept and HC1 SE rebuilt from StatsPAI's "
        "stacked residuals at 1e-10 (observed 4.8e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_dml_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_panel_R.json",
            "tests/reference_parity/_fixtures/ml_causal_doubleml.json",
        ],
        "note": "Convention difference in the last step only: StatsPAI solves the "
        "no-intercept PLR moment with the HC0 sandwich (DoubleML convention); "
        "ddml fits OLS with an intercept and reports HC1. The raw point "
        "estimates differ by 1.2e-5 rel on the fixture for that reason.",
    },
    "dml_panel": {
        "status": "bit-exact",
        "reference": "fixest::demean 0.14.0 (unit and unit+time absorption, balanced "
        "and unbalanced) and ddml::ddml_plm 0.3.1 (OLS learner, unit "
        "clusters, shared folds)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "fixest": "0.14.0",
            "ddml": "0.3.1",
            "sandwich": "3.1.1",
            "doubleml": "0.11.3",
            "scikit-learn": "1.6.1",
        },
        "tolerance": "within transform 1e-10 abs (observed 2.6e-14); estimate 1e-10 "
        "rel vs ddml and DoubleML (observed 4.1e-16); SE 1e-10 rel vs "
        "DoubleML (observed 1.4e-15) and vs ddml after the CR1 factor",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_dml_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_panel_R.json",
            "tests/reference_parity/_fixtures/ml_causal_doubleml.json",
        ],
        "note": "OLS learners and shared unit-level folds (fold_indices=). R leg: "
        "fixest pins the FE absorption, ddml the PLR estimate; ddml's SE is "
        "CR1 = StatsPAI's times sqrt(G/(G-1)(n-1)/(n-2)) (tested to 1e-10). "
        "Python leg: DoubleML 0.11.3 DoubleMLPLR with one-way unit clustering "
        "on the fixest-demeaned data matches estimate and SE (R DoubleML "
        "1.0.2 refuses external splits with clustered data).",
    },
    "doubly_robust": {
        "status": "bit-exact",
        "reference": "Open Bandit Pipeline (obp) 0.5.7 DoublyRobust (lambda_ inf and "
        "2; same reward model via q_hat=)",
        "reference_versions": {"obp": "0.5.7"},
        "tolerance": "value 1e-12 rel (observed 1.8e-16); SE identity 1e-10",
        "sides": ["py"],
        "test": [
            "tests/reference_parity/test_ml_causal_obp_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_obp.json",
        ],
        "note": "Python cross-package reference, not R or Stata: no R/Stata "
        "implementation takes K-action logged-bandit data with given "
        "behaviour and evaluation policies. Behaviour propensities, "
        "evaluation policy and a fixed reward model (q_hat=) are columns of "
        "ml_causal_ope.csv, so the estimator is deterministic. obp reports "
        "bootstrap intervals only; the analytic SE is checked as sd(obp round "
        "rewards)/sqrt(n) at 1e-10. The default internal random-forest reward "
        "model is not graded.",
    },
    "gate_test": {
        "status": "bit-exact",
        "reference": "GenericML::GATES 0.2.3 (monotonize = FALSE) with "
        "GenericML::quantile_group membership",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "GenericML": "0.2.3",
            "sandwich": "3.1.1",
        },
        "tolerance": "gamma_k, SE and gamma_K - gamma_1 1e-10 rel (observed 1.9e-15); "
        "group membership identical",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "Only the y/treat/covariates (GATES regression) path is graded; the "
        "descriptive fallback without outcomes is not.",
    },
    "ips": {
        "status": "bit-exact",
        "reference": "Open Bandit Pipeline (obp) 0.5.7 InverseProbabilityWeighting "
        "(lambda_ inf and 2)",
        "reference_versions": {"obp": "0.5.7"},
        "tolerance": "value 1e-12 rel (observed 0.0); SE identity 1e-10",
        "sides": ["py"],
        "test": [
            "tests/reference_parity/test_ml_causal_obp_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_obp.json",
        ],
        "note": "Python cross-package reference, not R or Stata: no R/Stata "
        "implementation takes K-action logged-bandit data with given "
        "behaviour and evaluation policies. Behaviour propensities, "
        "evaluation policy and a fixed reward model (q_hat=) are columns of "
        "ml_causal_ope.csv, so the estimator is deterministic. obp reports "
        "bootstrap intervals only; the analytic SE is checked as sd(obp round "
        "rewards)/sqrt(n) at 1e-10.",
    },
    "model_averaging_dml": {
        "status": "aligned",
        "reference": "ddml::ddml_plm 0.3.1 (shortstack = TRUE, ensemble_type = "
        "'nnls1'), OLS candidates, shared folds",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "ddml": "0.3.1",
            "sandwich": "3.1.1",
        },
        "tolerance": "short-stacking weights 1e-10 (observed 4.4e-14); ddml's final "
        "lm(y_r ~ d_r) with intercept and HC1 SE rebuilt from StatsPAI's "
        "stacked residuals at 1e-10 (observed 4.8e-16)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_dml_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_panel_R.json",
            "tests/reference_parity/_fixtures/ml_causal_doubleml.json",
        ],
        "note": "Alias of dml_model_averaging. Convention difference in the last step "
        "only: StatsPAI solves the no-intercept PLR moment with the HC0 "
        "sandwich (DoubleML convention); ddml fits OLS with an intercept and "
        "reports HC1. The raw point estimates differ by 1.2e-5 rel on the "
        "fixture for that reason.",
    },
    "rate": {
        "status": "aligned",
        "reference": "grf::rank_average_treatment_effect and "
        "rank_average_treatment_effect.fit 2.6.1 (AUTOC, QINI, TOC), "
        "forest outputs held fixed",
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)", "grf": "2.6.1"},
        "tolerance": "Point estimate (AUTOC, QINI) and TOC curve on q = 0.1..1 exact "
        "at 1e-10 rel (observed 4.6e-15), including a 30-group "
        "tied-priority case against rank_average_treatment_effect.fit. "
        "SE is T3: the analytic rank-corrected influence-function SE is "
        "compared with grf's half-sample bootstrap (R = 2000) at 6% rel "
        "(observed 2.6% AUTOC, 1.7% QINI).",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "Factored evidence: grf grows one causal forest (2000 trees, seed 42) "
        "and its OOB tau.hat, Y.hat and W.hat are frozen in the fixture; "
        "StatsPAI's operator runs on exactly those vectors. The forest itself "
        "is not pinnable across implementations (see causal_forest).",
    },
    "snips": {
        "status": "bit-exact",
        "reference": "Open Bandit Pipeline (obp) 0.5.7 "
        "SelfNormalizedInverseProbabilityWeighting",
        "reference_versions": {"obp": "0.5.7"},
        "tolerance": "value 1e-12 rel (observed 0.0); delta-method SE identity 1e-10 "
        "and equal to sp.ope.snips",
        "sides": ["py"],
        "test": [
            "tests/reference_parity/test_ml_causal_obp_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_obp.json",
        ],
        "note": "Python cross-package reference, not R or Stata: no R/Stata "
        "implementation takes K-action logged-bandit data with given "
        "behaviour and evaluation policies. Behaviour propensities, "
        "evaluation policy and a fixed reward model (q_hat=) are columns of "
        "ml_causal_ope.csv, so the estimator is deterministic. obp reports "
        "bootstrap intervals only; the analytic SE is checked as sd(obp round "
        "rewards)/sqrt(n) at 1e-10.",
    },
    "test_calibration": {
        "status": "bit-exact",
        "reference": "grf::test_calibration 2.6.1 (vcov.type HC3 default and HC1), "
        "forest outputs held fixed",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "grf": "2.6.1",
            "sandwich": "3.1.1",
        },
        "tolerance": "coef, se, t 1e-10 rel (observed 1.1e-15); one-sided p-value "
        "1e-8 rel (observed 1.6e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ml_causal_R_parity.py",
            "tests/reference_parity/_fixtures/ml_causal_R.json",
        ],
        "note": "Alias of calibration_test (asserted to return an identical frame). "
        "Factored evidence: grf grows one causal forest (2000 trees, seed 42) "
        "and its OOB tau.hat, Y.hat and W.hat are frozen in the fixture; "
        "StatsPAI's operator runs on exactly those vectors. The forest itself "
        "is not pinnable across implementations (see causal_forest).",
    },
    # ---- round 2: MR / sensitivity / transport / experimental (17) ----
    "ancova": {
        "status": "bit-exact",
        "reference": "Stata regress, vce(robust) / vce(cluster)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-9 rel",
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_misc_sens_stata_parity.py"],
        "note": "HC1 and CR1 with t(N-k) / t(G-1).",
    },
    "attrition_bounds": {
        "status": "bit-exact",
        "reference": "Stata leebounds 1.5 as shipped (upper bound, tie branch)",
        "reference_versions": {"leebounds": "1.5", "Stata": "18"},
        "tolerance": "1e-12 rel",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_misc_sens_stata_parity.py",
            "tests/reference_parity/test_lee_bounds_exact_threshold.py",
        ],
        "note": "Default quantile rule equals sp.lee_bounds. trimming='exact' "
        "matches the shipped upper bound and its SE (leebounds takes its "
        "fractional tie branch there); the lower bound under 'exact' is "
        "checked against the empirical quantile-function integral (T1).",
    },
    "attrition_test": {
        "status": "bit-exact",
        "reference": "Stata tabulate, chi2; regress",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-10 rel",
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_misc_sens_stata_parity.py"],
        "note": "correction=False (Pearson); default keeps Yates.",
    },
    "balance_check": {
        "status": "bit-exact",
        "reference": "Stata iebaltab (ietoolkit)",
        "reference_versions": {"ietoolkit": "7.5", "Stata": "18"},
        "tolerance": "1e-9 rel",
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_misc_sens_stata_parity.py"],
        "note": "equal_var=True; iebaltab's difference is control minus treatment.",
    },
    "calibrate_confounding_strength": {
        "status": "bit-exact",
        "reference": "R sensemakr::ovb_bounds (kd = ky = k)",
        "reference_versions": {"sensemakr": "0.1.6"},
        "tolerance": "1e-12 rel (CI 1e-10)",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "Benchmark covariate x2; dof required.",
    },
    "grapple": {
        "status": "aligned",
        "reference": "GRAPPLE::grappleRobustEst (GitHub jingshuw/GRAPPLE 317e837)",
        "reference_versions": {"GRAPPLE": "0.2.2"},
        "tolerance": "beta, tau2 and SE 1e-9 against GRAPPLE with its routines run tightly (observed 1e-12); as shipped it is up to 1e-3 away",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "GRAPPLE stops its optim / uniroot early (score O(1e-3) at its "
        "estimate); StatsPAI solves the equations to machine precision.",
    },
    "heterogeneity_of_effect": {
        "status": "bit-exact",
        "reference": "R metafor::rma(method = 'DL')",
        "reference_versions": {"metafor": "5.0.1"},
        "tolerance": "1e-12 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "tau2, Q, Q p-value, I2.",
    },
    "mediate_sensitivity": {
        "status": "bit-exact",
        "reference": "R mediation::medsens (lm/lm, rho.by = 0.1)",
        "reference_versions": {"mediation": "4.5.1"},
        "tolerance": "1e-10 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "eps=sqrt(machine eps) reproduces medsens' stopping rule; default "
        "iterates to the fixed point (= medsens(eps=1e-26)).",
    },
    "mendelian_randomization": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_allmethods(method = 'main')",
        "reference_versions": {"MendelianRandomization": "0.10.0"},
        "tolerance": "1e-12 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "IVW, Egger (+intercept), weighted-median estimate; WM bootstrap SE "
        "is Monte Carlo.",
    },
    "mi_estimate": {
        "status": "bit-exact",
        "reference": "R mice::pool; Stata mi estimate: regress",
        "reference_versions": {"mice": "3.19.0", "Stata": "18"},
        "tolerance": "1e-9 rel (p, CI via t quantiles at fractional df); 1e-12 "
        "est/SE/df",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_misc_sens_R_parity.py",
            "tests/reference_parity/test_misc_sens_stata_parity.py",
        ],
        "note": "Pooling only, on R's five mice imputations; Barnard-Rubin df with "
        "dfcom = residual df. Stata's FMI is the Barnard-Rubin small-sample "
        "FMI (fmi_barnard_rubin).",
    },
    "mr_bma": {
        "status": "bit-exact",
        "reference": "Zuber et al. summary_mvMR_BF (GitHub verena-zuber/demo_AMD "
        "4981b5a)",
        "reference_versions": {"summary_mvMR_BF.R": "demo_AMD@4981b5a"},
        "tolerance": "1e-12 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "IVW-scaled Bayes factor, prior sd 0.5, prior_prob 0.5 and 0.1; "
        "method='bic' keeps the pre-1.30 quantity.",
    },
    "mr_mediation": {
        "status": "bit-exact",
        "reference": "R MendelianRandomization::mr_ivw + mr_mvivw",
        "reference_versions": {"MendelianRandomization": "0.10.0"},
        "tolerance": "1e-12 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "Total and direct effects; the indirect SE has no reference.",
    },
    "negd": {
        "status": "bit-exact",
        "reference": "Stata regress, vce(robust)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-9 rel",
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_misc_sens_stata_parity.py"],
        "note": "ANCOVA and change-score forms.",
    },
    "subgroup_analysis": {
        "status": "bit-exact",
        "reference": "Stata regress + testparm",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-9 rel",
        "sides": ["py", "Stata"],
        "test": ["tests/reference_parity/test_misc_sens_stata_parity.py"],
        "note": "HC1 and classical; interaction test as F (testparm) and chi2 = qF.",
    },
    "synthesise_evidence": {
        "status": "bit-exact",
        "reference": "R metafor::rma(method = 'FE')",
        "reference_versions": {"metafor": "5.0.1"},
        "tolerance": "1e-12 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "weight_mode='inverse_variance' only.",
    },
    "transport_weights_fn": {
        "status": "bit-exact",
        "reference": "R glm + quantile(type = 7) + sandwich::vcovHC(HC0)",
        "reference_versions": {"sandwich": "3.1.1"},
        "tolerance": "1e-12 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "Composition of base-R pieces; no canonical transport package exists.",
    },
    "unified_sensitivity": {
        "status": "bit-exact",
        "reference": "R EValue::evalues.OLS; sensemakr::sensemakr (rv_q, rv_qa)",
        "reference_versions": {"EValue": "4.1.4", "sensemakr": "0.1.6"},
        "tolerance": "1e-10 rel",
        "sides": ["py", "R"],
        "test": ["tests/reference_parity/test_misc_sens_R_parity.py"],
        "note": "Oster component equals sp.oster_delta (psacalc-graded).",
    },
    # ---- round 2: synthetic-control inference tools, shift-share political (8) ----
    "conformal_synth": {
        "status": "bit-exact",
        "reference": "scinference (Chernozhukov-Wuthrich-Zhu authors' package, GitHub "
        "kwuthrich/scinference 567c688): estimation_method='sc', "
        "permutation_method='mb'",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "scinference": "0.0.0.9000 " "567c6889ce0a1d269a62d415b88aa6baf723a3fe",
            "limSolve": "2.0.3",
            "quadprog": "1.5.8",
        },
        "tolerance": "p-values exact (rank statistics); ATT 1e-9 rel (observed "
        "9e-16); CI end points exact on the grid",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "Joint moving-block p-values on a 45-point grid, pointwise p at 0, "
        "pointwise CIs at alpha 0.1. At two extreme grid values "
        "limSolve::lsei fails (IsError) and scinference uses infeasible "
        "weights (reference defect); there StatsPAI is held to scinference's "
        "code with quadprog as the solver.",
    },
    "multi_outcome_synth": {
        "status": "bit-exact",
        "reference": "augsynth::augsynth_multiout 0.2.0 (progfunc='None', scm=TRUE, "
        "combine_method 'concat' / 'avg'); synth_qp re-run at OSQP eps "
        "1e-12",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "augsynth": "0.2.0",
            "osqp": "1.0.0",
        },
        "tolerance": "weights 1e-10 abs (observed <= 9e-15); per-outcome ATT 1e-9 rel",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "Shared weights and per-outcome ATTs only. The placebo SE / p-values "
        "and the Fisher joint p-value are StatsPAI's own (augsynth offers "
        "only conformal inference for multiple outcomes). Stock augsynth (eps "
        "1e-8) agrees to 1e-6.",
    },
    "shift_share_political": {
        "status": "bit-exact",
        "reference": "AER::ivreg + sandwich HC1; ShiftShareSE::ivreg_ss (EHW / AKM / "
        "AKM0); bartik.weight::bw; anova(lm) share balance",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "AER": "1.2.16",
            "sandwich": "3.1.1",
            "ShiftShareSE": "1.1.0",
            "bartik.weight": "0.1.0",
        },
        "tolerance": "estimate / SEs / Rotemberg / F 1e-9 rel (observed <= 5e-15); "
        "AKM p-value 1e-7 rel (ShiftShareSE uses 2*(1-pnorm), "
        "cancellation at p ~ 1e-9)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "Long difference (period 5 minus 1) with national shock g = shocks[5] "
        "- shocks[1], leave_one_out=False. AKM / AKM0 in diagnostics; "
        "Rotemberg alpha_k, beta_k are GPSS.",
    },
    "shift_share_political_panel": {
        "status": "bit-exact",
        "reference": "fixest::feols 0.14.0 (ssc adj=FALSE, cluster.adj=FALSE; unit / "
        "time / two-way clusters; unit, time, two-way FE; unbalanced "
        "panel); ShiftShareSE::ivreg_ss with FE dummies (AKM); "
        "bartik.weight::bw with FE dummies; AER + HC0 per period",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "fixest": "0.14.0",
            "ShiftShareSE": "1.1.0",
            "bartik.weight": "0.1.0",
            "AER": "1.2.16",
            "sandwich": "3.1.1",
        },
        "tolerance": "estimate / SEs / Rotemberg / first-stage F 1e-9 rel (observed "
        "<= 1.1e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "Cluster SEs are CR0 (two-way = Cameron-Gelbach-Miller); AKM shock "
        "clusters are industry x period because the fixture's shocks vary "
        "over time. first_stage_F is the textbook partial F with FE df "
        "(computed from feols RSS); fixest's fitstat 'ivf1' is a different "
        "quantity and not compared.",
    },
    "synth_donor_sensitivity": {
        "status": "bit-exact",
        "reference": "Synth::synth 1.1.10 on the replayed numpy donor subsets "
        "(custom.v matched; quadprog exact)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "Synth": "1.1.10",
            "quadprog": "1.5.8",
        },
        "tolerance": "ATT and pre-RMSPE 1e-9 rel (observed <= 1e-13)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "The subsets (k=6, n_samples=5, seed=7) are replayed in "
        "_generate_synth_rest_data.py and the test asserts the replay equals "
        "the function's draws.",
    },
    "synth_loo": {
        "status": "bit-exact",
        "reference": "Synth::synth 1.1.10 (per fit, custom.v matched; QP solved "
        "exactly by quadprog::solve.QP)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "Synth": "1.1.10",
            "quadprog": "1.5.8",
            "kernlab": "0.9.33",
        },
        "tolerance": "ATT and pre-RMSPE 1e-9 rel (observed <= 3e-14)",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "Each leave-one-out fit is Synth's QP with custom.v = var_k / "
        "range_k^2, which makes Synth's sd-scaled problem identical to "
        "StatsPAI's range-scaled equal-V problem; Synth's own ipop solve "
        "agrees at ipop precision (<= 1e-4). The se / pvalue columns are "
        "descriptive i.i.d.-gap quantities with no reference. Regenerate via "
        "_generate_synth_rest_R.R.",
    },
    "synth_rmspe_filter": {
        "status": "bit-exact",
        "reference": "SCtools::mspe.test 0.3.3.1 (discard.extreme, mspe.limit 2/5/20) "
        "on Synth fits",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "SCtools": "0.3.3.1",
            "Synth": "1.1.10",
            "quadprog": "1.5.8",
        },
        "tolerance": "placebo pre-RMSPE and ratios 1e-9 rel (observed <= 1e-13); "
        "p-values and kept counts exact",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "SCtools conventions via metric='mspe', "
        "placebo_pool='exclude_treated'; the default (RMSPE scale, treated "
        "unit in placebo pools) is also held to the same fits with "
        "placebo_pool='include_treated'. mspe.test is run on a tdf object "
        "built as generate.placebos builds it.",
    },
    "synth_time_placebo": {
        "status": "bit-exact",
        "reference": "Synth::synth 1.1.10 (per placebo time, custom.v matched; "
        "quadprog exact)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "Synth": "1.1.10",
            "quadprog": "1.5.8",
        },
        "tolerance": "placebo ATT 1e-9 rel (observed <= 1e-13) on identified placebo "
        "times",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_synth_rest_R_parity.py",
            "tests/reference_parity/_fixtures/synth_rest_R.json",
        ],
        "note": "Post-treatment rows are discarded before the placebo fits. Placebo "
        "times with fewer pre-periods than donors have non-unique weights and "
        "are not compared (7 of 12 on the fixture).",
    },
    "event_study_vcov": {
        "status": "bit-exact",
        "reference": "did::aggte(type='dynamic') 2.5.1 influence-function "
        "covariance; fixest::sunab 0.14.0 (A V A', cohort shares fixed); "
        "fixest::feols i(rel, ref=-1) 0.14.0; did2s::did2s 1.2.1; "
        "etwfe::emfx(type='event') 0.6.2; Stata 18 did_imputation "
        "(Borusyak, SSC, 2023-11-22)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "did": "2.5.1",
            "fixest": "0.14.0",
            "did2s": "1.2.1",
            "etwfe": "0.6.2",
            "marginaleffects": "0.32.0",
            "Stata": "18",
        },
        "tolerance": "full joint covariance (every off-diagonal entry) 1e-9 "
        "rel (observed 3.4e-15 cs / 5.1e-13 twfe / 8.9e-11 sunab / 6.7e-11 "
        "did2s), 1e-8 did_imputation (observed 1.2e-9), 1e-6 etwfe (observed "
        "3.4e-9 not-yet / 8.1e-8 never); coefficients 1e-9 (observed <= "
        "3.3e-10)",
        "sides": ["py", "R", "Stata"],
        "test": [
            "tests/reference_parity/test_event_study_vcov_R_parity.py",
            "tests/reference_parity/_fixtures/event_study_vcov_R.json",
            "tests/reference_parity/test_event_study_vcov_Stata_parity.py",
            "tests/reference_parity/_fixtures/did_imputation_vcov_Stata.json",
        ],
        "note": "Track A modules 05 / 17 / 73 / 85 pin only the diagonal; "
        "this pins the off-diagonal blocks that sup-t bands and the HonestDiD "
        "FLCI use, read through sp.event_study_vcov from six estimators. Each "
        "reference is run with its iterative or numerical step tightened, so "
        "it is the exact solution: did2s with fixest fixef.tol 1e-11 (the "
        "default 1e-6 is Track A module 73's ~1e-7 gap); etwfe with "
        "marginaleffects' Jacobian by Richardson extrapolation (the default "
        "forward differences leave 1e-6 to 3e-5); did_imputation with "
        "tol(1e-12) maxit(100000) on its imputation weights. did_imputation's "
        "e(b) still sits 3.6e-7 from the exact imputation because reghdfe's "
        "1e-8 solver tolerance is not exposed; a dense Stata regress in the "
        "same generator matches StatsPAI to 1.0e-11. Sun-Abraham is compared "
        "under share_variance=False, fixest's convention.",
    },
    # ---- graphs (Ness, Causal AI) ----
    #
    # One R script, _generate_ness_causal_ai.R, on data it simulates:
    # ness_categorical.csv (600 rows, six categorical columns),
    # ness_gaussian.csv (500 rows, eight columns), ness_three_causes.csv and
    # ness_latent.csv.
    # The tolerance is the TIGHT (1e-10) constant of the asserting test;
    # graph-valued results are compared for equality.
    "pc_algorithm": {
        "status": "bit-exact",
        "reference": "pcalg::pc(skel.method = 'stable') with gaussCItest, and "
        "with bnlearn::ci.test(test = 'x2-adf') as its independence test",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "pcalg": "2.7.12",
            "bnlearn": "5.2.1",
        },
        "tolerance": "graphs compared for equality: Gaussian data, every "
        "directed and undirected edge of the CPDAG and every separating set; "
        "categorical data, skeleton and every separating set",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ness_causal_ai_parity.py",
            "tests/reference_parity/_fixtures/ness_causal_ai_R.json",
        ],
        "note": (
            "Frozen-R fixture. On the categorical file two colliders claim "
            "one edge in opposite directions; which keeps it is an "
            "implementation's choice (pcalg's result has the later one, "
            "StatsPAI keeps the earlier and returns the clash in "
            "orientation_conflicts), so the orientation of that file is not "
            "compared. The result is also checked to be invariant to column "
            "order."
        ),
    },
    "fci": {
        "status": "bit-exact",
        "reference": "pcalg::fci(skel.method = 'stable') with gaussCItest",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "pcalg": "2.7.12",
        },
        "tolerance": "partial ancestral graphs compared for equality, every "
        "edge with the mark at each end, on 39 data sets",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_fci_pcalg_parity.py",
            "tests/reference_parity/_fixtures/fci_pcalg_R.json",
            "tests/reference_parity/test_ness_causal_ai_parity.py",
            "tests/reference_parity/_fixtures/ness_causal_ai_R.json",
        ],
        "note": (
            "Frozen-R fixture: 24 small-sample data sets without latent "
            "variables and 12 with two or three hidden common causes (72 "
            "bidirected edges in the references; the Possible-D-SEP pass "
            "removes 54 edges in all), plus the three designs of the Causal "
            "AI pass. Skeleton after Possible-D-SEP and every mark after "
            "Zhang's rules R1-R10 equal pcalg. The selection-bias rules "
            "R5-R7 are implemented but no reference graph here has an "
            "undirected edge, so they are exercised only by not firing."
        ),
    },
    "hill_climb": {
        "status": "bit-exact",
        "reference": 'R bnlearn::score(type = "bic" / "bic-g") and hc()',
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "bnlearn": "5.2.1",
        },
        "tolerance": "BIC of eight fixed graphs 1e-12 rel; the score hc() "
        "ends at 1e-10 rel on the two fixture data sets",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_hill_climb_bnlearn_parity.py",
            "tests/reference_parity/_fixtures/hill_climb_bnlearn_R.json",
        ],
        "note": (
            "Frozen-R fixture: the multinomial and the linear-Gaussian BIC "
            "of four fixed graphs each equal bnlearn's. The search is "
            "greedy and need not follow bnlearn's path; on the two fixture "
            "data sets it ends at the same score and skeleton, and the test "
            "also checks that the result is a local optimum."
        ),
    },
    "mmpc": {
        "status": "bit-exact",
        "reference": 'R bnlearn::mmpc and si.hiton.pc (tests "cor" / "mi", '
        "alpha 0.05)",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "bnlearn": "5.2.1",
        },
        "tolerance": "exact: the skeleton is a set of edges",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_mmhc_bnlearn_parity.py",
            "tests/reference_parity/_fixtures/mmhc_bnlearn_R.json",
        ],
        "note": (
            "Frozen-R fixture: on 24 simulated data sets (five to eight "
            "variables, Gaussian and categorical, 500 to 3,000 rows) the "
            "skeletons of both local searches equal bnlearn's. The hybrid "
            "sp.mmhc is not a parity row: both searches stop at a local "
            "optimum, and the test asserts only that the BIC is never below "
            "bnlearn's (equal on 18, higher on 6). Regenerate via "
            "_generate_mmhc_data.py and _generate_mmhc_bnlearn.R."
        ),
    },
    "bayes_net": {
        "status": "bit-exact",
        "reference": "bnlearn::bn.fit(method = 'mle') for the conditional "
        "probability tables; base R table arithmetic for a Dirichlet-smoothed "
        "table, an interventional distribution written as the truncated "
        "factorisation, and a conditional query by full enumeration",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "bnlearn": "5.2.1",
        },
        "tolerance": "1e-10 rel on every table cell and every probability",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ness_causal_ai_parity.py",
            "tests/reference_parity/_fixtures/ness_causal_ai_R.json",
        ],
        "note": (
            "Frozen-R fixture. Variable elimination is also checked against "
            "enumeration on a random six-node network to 1e-13, and the "
            "counterfactual and expected-utility queries against the numbers "
            "printed in the book (tests/test_ness_causal_ai_pass.py)."
        ),
    },
    "tune_causal_forest": {
        "status": "analytical-only",
        "reference": "a constant-effect design, where larger leaves are known to be better",
        "tolerance": "on four seeds: the tuned forest is adopted and beats the default out-of-bag error against the true effect in at least three, with min_samples_leaf above the default",
        "sides": ["py"],
        "test": ["tests/test_tune_causal_forest.py"],
        "note": "Behavioural screen on a design with a known answer, no cross-package reference and not an equivalence test. grf::tune_causal_forest is not compared.",
    },
    "identify": {
        "status": "bit-exact",
        "reference": "causaleffect::causal.effect (Shpitser-Pearl ID) for "
        "identifiability; base R table arithmetic for the value of the "
        "estimand",
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "causaleffect": "1.3.15",
        },
        "tolerance": "identifiable or not: equal on seven graphs (backdoor, "
        "bow, front door, instrument, napkin, M-bias, broken front door); "
        ".estimate(data): 1e-10 rel against the truncated factorisation",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_ness_causal_ai_parity.py",
            "tests/reference_parity/_fixtures/ness_causal_ai_R.json",
        ],
        "note": (
            "Frozen-R fixture. The printed estimand is not compared as a "
            "string: the two implementations write equivalent formulas "
            "differently. Its value on data is compared instead, and the "
            "front-door formula is checked against a known effect on an "
            "exact population in tests/test_ness_causal_ai_pass.py."
        ),
    },
    # ---- Econometrica 94(5) round (2026-10-28) ----
    "eivreg": {
        "status": "bit-exact",
        "reference": "Stata 18 eivreg (StataNow 18 MP)",
        "reference_versions": {"Stata": "18"},
        "tolerance": "1e-6 relative (CLAUDE.md 5.1 default); observed 5e-15 at worst",
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_eivreg_stata_parity.py",
            "tests/reference_parity/_fixtures/eivreg_stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture. Cases: two error-prone regressors, one, "
            "analytic weights, frequency weights, and analytic weights with "
            "zero-weight rows."
        ),
    },
    "positive_correlation_test": {
        "status": "bit-exact",
        "reference": "Stata 18 biprobit (method='biprobit')",
        "reference_versions": {"Stata": "18"},
        "tolerance": (
            "log likelihood and LR statistic 1e-12 relative; rho and athrho "
            "1e-8 (observed 1.6e-9); athrho standard error and Wald statistic "
            "1e-8 (observed 2e-10)"
        ),
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_positive_correlation_test_stata_parity.py",
            "tests/reference_parity/_fixtures/positive_correlation_test_Stata.json",
        ],
        "note": (
            "Frozen-Stata fixture: biprobit three ways (same covariates, "
            "different covariates per equation, vce(cluster g)). "
            "method='residuals' has no external reference."
        ),
    },
    "spatial_treatment": {
        "status": "bit-exact",
        "reference": (
            "Pollmann's spatialTreat-example reference code (R + Rcpp, MIT, "
            "commit a73bca9), the method author's own implementation"
        ),
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "Rcpp": "1.1.1.1.1",
            "data.table": "1.18.2.1",
        },
        "tolerance": "estimate, both means, standard error and variance components 1e-9 relative",
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_spatial_treatment_R_parity.py",
            "tests/reference_parity/_fixtures/spatial_treatment_R.json",
        ],
        "note": (
            "Frozen-R fixture on two designs. Every candidate location has a "
            "unit within reach in both, which is where the author's per-ring "
            "normalisation of the own terms coincides with Theorem 1's |S|."
        ),
    },
    "simex": {
        "status": "bit-exact",
        "reference": (
            "R simex 1.8 simex(asymptotic=TRUE) and mcsimex, fed the same "
            "pseudo-errors and re-misclassified vectors as StatsPAI"
        ),
        "reference_versions": {
            "R": "R version 4.5.2 (2025-10-31)",
            "simex": "1.8",
        },
        "tolerance": (
            "estimates and asymptotic SEs 1e-12 relative (observed 8e-15); "
            "jackknife SEs 1e-8 (observed 1.7e-9, R glm covariance at the "
            "pre-update weights); rational extrapolant 1e-6 (observed 2.9e-7, "
            "R nls stopping rule)"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_simex_r_parity.py",
            "tests/reference_parity/_fixtures/simex_det_R.txt",
        ],
        "note": (
            "Deterministic on shared draws: R's rnorm and misclass are swapped "
            "for replay of the committed draw files, so simex() and mcsimex() "
            "run unmodified. Covers least squares, logit and Poisson SIMEX and "
            "MC-SIMEX on a misclassified regressor and outcome. The S-tier "
            "screen with each side's own draws stays as a separate test."
        ),
    },
    "noisy_covariates": {
        "status": "bit-exact",
        "reference": (
            "Agarwal and Singh replication package (Zenodo "
            "10.5281/zenodo.19866751, CC-BY-4.0), src/wt/stage2.R::rrr_iv, "
            "the method authors' own code"
        ),
        "reference_versions": {"R": "R version 4.5.2 (2025-10-31)"},
        "tolerance": (
            "estimate and SE 1e-12 relative on standardised covariates "
            "(observed 1e-15), 1e-8 on raw covariates (observed 5e-12 to "
            "2.6e-10; the R reference moves 1.8e-11 across platforms)"
        ),
        "sides": ["py", "R"],
        "test": [
            "tests/reference_parity/test_noisy_covariates_authors_parity.py",
            "tests/reference_parity/_fixtures/noisy_covariates_adh_R.json",
        ],
        "note": (
            "estimand='partially_linear_iv', weighted_fit=True, rank=5 on the "
            "paper's Autor-Dorn-Hanson application, clean and with noisy, "
            "missing and privatised covariates fed to both sides. The ADH "
            "archive is fetched by SHA-256; the test skips when it is absent. "
            "The paper's own noisy rows come from one unpublished draw and are "
            "an S screen only."
        ),
    },
    "private_info_bound": {
        "status": "bit-exact",
        "reference": (
            "Hendren's own makem.do (Econometrica supplement 10931) in Stata "
            "18, the method author's code"
        ),
        "reference_versions": {"Stata": "18"},
        "tolerance": (
            "bound and Wald statistic 1e-9 relative (observed 2e-11, 1.3e-11), "
            "per-row m_Z 1e-9 (observed 1e-10), Wald p 1e-8 on a p of 4e-35"
        ),
        "sides": ["py", "Stata"],
        "test": [
            "tests/reference_parity/test_private_info_bound_stata_parity.py",
            "tests/reference_parity/_fixtures/private_info_bound_Stata.txt",
        ],
        "note": (
            "Frozen-Stata fixture on a synthetic HRS-like sample (two classes, "
            "age cells, household clusters, the pnc* basis of createhrs_all.do); "
            "probit and linear. The only change to the loop body is tighter ML "
            "tolerances. No ties in the fixture, where the tie rules differ."
        ),
    },
}

# ---- marginaleffects-style post-estimation (2026-10-17) ----
# One fixture covers all seven entry points; R marginaleffects is GPL-3 and
# was run as a black box. "aligned", not "bit-exact": the estimates agree to
# 1e-8 but marginaleffects takes the Jacobian for its standard errors by
# forward differences (up to 4e-5 off); with its Richardson option, 1e-6.
_FROZEN_PROMOTIONS.update(
    {
        _name: {
            "status": "aligned",
            "reference": (
                "marginaleffects::" + _name + " on lm / glm (logit, probit, "
                "poisson) fits with interactions, factors and squared terms"
            ),
            "reference_versions": {
                "R": "R version 4.5.2 (2025-10-31)",
                "marginaleffects": "0.32.0",
            },
            "tolerance": (
                "estimates 1e-8 relative; standard errors 1e-6 relative with "
                "the reference's Jacobian by Richardson extrapolation (up to "
                "4e-5 by its default forward differences)"
            ),
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_marginaleffects_r_parity.py",
                "tests/reference_parity/_fixtures/marginaleffects_R.json",
            ],
            "note": (
                "Conventions checked against the reference: unweighted "
                "averages and a normal reference distribution by default; "
                "'sd' contrasts mean +/- sd/2 for every row; averaged ratios "
                "are ratios of average predictions; 0/1 variables are "
                "contrasts in slopes. The GLMs are fitted in R at "
                "epsilon = 1e-14, and the probit on the StatsPAI side with "
                "information='expected' to match glm's covariance."
            ),
        }
        for _name in (
            "predictions",
            "avg_predictions",
            "comparisons",
            "avg_comparisons",
            "slopes",
            "avg_slopes",
            "hypotheses",
        )
    }
)

# ---- matching / weighting / balance family (2026-11-05) ----
# Evidence for most of these was already committed (the Barrett,
# WeightIt / cobalt, balanceHD and Rosenbaum fixtures) but never promoted;
# matching_balance_R.json and pscore_Stata.json add the options and
# versions they lacked. All R packages are GPL and were run as black
# boxes; Stata's pscore likewise.
_MB_R = "tests/reference_parity/test_matching_balance_r_parity.py"
_MB_FIX = "tests/reference_parity/_fixtures/matching_balance_R.json"
_MB_VERSIONS = {"R": "R version 4.5.2 (2025-10-31)"}
_BARRETT = "tests/reference_parity/test_barrett_causal_inference_in_r_parity.py"
_ITOS = "tests/reference_parity/test_rosenbaum_itos_parity.py"
_FROZEN_PROMOTIONS.update(
    {
        "weightit": {
            "status": "bit-exact",
            "reference": (
                "WeightIt::weightit (glm, cbps, ebal, energy; binary, "
                "multi-category and continuous treatments)"
            ),
            "reference_versions": {"WeightIt": "1.7.0", "cobalt": "4.6.2"},
            "tolerance": (
                "weights 1e-9 relative, except multinomial glm 2e-7 (WeightIt's "
                "optimiser stops at a score of order 1e-6; ours is at 1e-11, "
                "asserted) and CBPS ATT 1e-8 (WeightIt's own CBPS ATT is 2.7e-9 "
                "from its entropy-balancing ATT, which it equals exactly); "
                "energy weights 1e-9 on 14 settings"
            ),
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_weightit_cobalt_parity.py",
                "tests/reference_parity/test_weightit_energy_parity.py",
                "tests/reference_parity/_fixtures/weightit_cobalt_R.json",
                "tests/reference_parity/_fixtures/weightit_energy_R.json",
            ],
            "note": (
                "Glm, CBPS and entropy balancing for ATE / ATT / ATC / ATO / "
                "ATM, moments, interactions and d.moments; energy balancing for "
                "ATE improved / standard and ATT. One energy setting (indicator "
                "covariates, Euclidean distance) has a flat objective: there "
                "the objective values are compared (ours is lower by 1e-11), "
                "not the weights. WeightIt's continuous CBPS is not implemented."
            ),
        },
        "bal_tab": {
            "status": "bit-exact",
            "reference": (
                "cobalt::bal.tab (mean differences, variance ratios, KS, "
                "correlations, effective sample sizes; pairwise and focal "
                "multi-category summaries)"
            ),
            "reference_versions": {
                "cobalt": "4.6.2",
                "WeightIt": "1.7.0",
                **_MB_VERSIONS,
            },
            "tolerance": "every statistic 1e-9 relative (observed about 1e-15)",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_weightit_cobalt_parity.py",
                "tests/reference_parity/_fixtures/weightit_cobalt_R.json",
                _MB_R,
                _MB_FIX,
            ],
            "note": (
                "Eleven cases on the WeightIt fixture (ATE / ATT / ATC, binary "
                "= 'std', non-pairwise, continuous treatment) and five more on "
                "the matching-balance fixture (s.d.denom = 'all' / 'treated' / "
                "'control', continuous = 'raw'). cobalt does not fix the "
                "orientation of non-focal pairs, so those are matched with the "
                "sign read off their first statistic."
            ),
        },
        "ps_weights": {
            "status": "bit-exact",
            "reference": (
                "propensity::wt_ate / wt_att / wt_atu / wt_atm / wt_ato, with "
                "stabilize = TRUE and after ps_trunc (fixed and percentile)"
            ),
            "reference_versions": {"propensity": "0.1.0", **_MB_VERSIONS},
            "tolerance": "1e-9 relative (observed 2e-14)",
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX, _BARRETT],
            "note": (
                "Binary exposure on two fixtures. The continuous exposure is "
                "not part of the grade: propensity divides standard normal "
                "densities on maximum-likelihood scales (and ignores .sigma for "
                "a vector of means) where sp.ps_weights takes the ratio of the "
                "densities with the sigma it is given; R's weights are rebuilt "
                "from ours under its scale choice to 1e-9."
            ),
        },
        "ess": {
            "status": "bit-exact",
            "reference": "WeightIt::ESS and halfmoon::ess, overall and by group",
            "reference_versions": {
                "WeightIt": "1.7.0",
                "halfmoon": "0.2.0",
                **_MB_VERSIONS,
            },
            "tolerance": "1e-9 relative (observed 2e-14)",
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX, _BARRETT],
            "note": "Five sets of propensity weights on each of two fixtures.",
        },
        "energy_distance": {
            "status": "bit-exact",
            "reference": "halfmoon::bal_energy (unweighted and weighted)",
            "reference_versions": {"halfmoon": "0.2.0", **_MB_VERSIONS},
            "tolerance": "1e-9 relative (observed 1e-14)",
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX, _BARRETT],
            "note": (
                "Unweighted, ATE, ATT and ATO weights, continuous, count and "
                "0/1 covariates, and a covariate subset."
            ),
        },
        "implied_weights": {
            "status": "bit-exact",
            "reference": "lmw::lmw (URI; MRI for ATE, ATT and ATC)",
            "reference_versions": {"lmw": "0.0.2", **_MB_VERSIONS},
            "tolerance": "1e-9 relative (observed 7e-13)",
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX, _BARRETT],
            "note": "Two covariate sets on the matching-balance fixture.",
        },
        "propensity_score": {
            "status": "bit-exact",
            "reference": "stats::glm(binomial('logit' / 'probit'), epsilon = 1e-14)",
            "reference_versions": _MB_VERSIONS,
            "tolerance": (
                "logit 1e-12 relative; probit 1e-8 (glm stops with a score of "
                "order 1e-7; ours is the maximum, score below 1e-10, asserted)"
            ),
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX, _BARRETT],
            "note": (
                "Promoting the probit branch required replacing its BFGS fit, "
                "which stopped at a gradient of 1e-5 and was 6e-8 from glm, by "
                "the shared Newton fit of matching/_binary_fit.py. method='gbm' "
                "is not graded."
            ),
        },
        "trimming": {
            "status": "aligned",
            "reference": (
                "propensity::ps_trim (method = 'adaptive', the Crump et al. "
                "rule, and method = 'ps' with bounds 0.1 / 0.9)"
            ),
            "reference_versions": {"propensity": "0.1.0", **_MB_VERSIONS},
            "tolerance": (
                "fixed bounds: the kept rows are R's. Crump: cutoff 1e-10 "
                "relative and the same kept rows when the sample equation "
                "gamma = 2 mean(g | g <= gamma) has one root; with several "
                "roots each side returns a root and the kept sets differ by "
                "the rows between them"
            ),
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX, _BARRETT],
            "note": (
                "With several roots sp.trimming takes the smallest. propensity "
                "(and PSweight::PStrim(optimal = TRUE), which agrees with it on "
                "150 of 150 draws) returns the smallest, the largest or one in "
                "between depending on the data, so there is no rule to follow; "
                "the test asserts that both cutoffs solve the equation."
            ),
        },
        "balance_diagnostics": {
            "status": "bit-exact",
            "reference": (
                "cobalt::bal.tab and cobalt::col_w_smd / col_w_vr / col_w_ks / "
                "col_w_mean / col_w_sd; halfmoon::bal_energy and bal_vr"
            ),
            "reference_versions": {
                "cobalt": "4.6.2",
                "halfmoon": "0.2.0",
                "propensity": "0.1.0",
                **_MB_VERSIONS,
            },
            "tolerance": "1e-9 relative, 1e-12 absolute where a statistic is zero",
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX, _BARRETT],
            "note": (
                "ATE, ATT and ATO weights, sd_denom 'unweighted' (cobalt's "
                "pooled unweighted SD) and 'weighted' (pooled weighted group "
                "SDs from col_w_sd). A 0/1 covariate keeps the sample "
                "variance, so it equals cobalt with bin.vars = FALSE; "
                "bal.tab's own binary row (p (1 - p)) is rebuilt from our "
                "means (owner decision 10 of 2026-10-20)."
            ),
        },
        "ps_balance": {
            "status": "bit-exact",
            "reference": "cobalt::col_w_smd / col_w_vr / col_w_ks with propensity::wt_* weights",
            "reference_versions": {
                "cobalt": "4.6.2",
                "propensity": "0.1.0",
                **_MB_VERSIONS,
            },
            "tolerance": "1e-9 relative, 1e-12 absolute where a statistic is zero",
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX],
            "note": (
                "Given ATE / ATT / ATO weights and the default (ATE weights "
                "from its own logit score), both sd_denom settings; the 0/1 "
                "covariate convention is that of sp.balance_diagnostics."
            ),
        },
        "l1_imbalance": {
            "status": "bit-exact",
            "reference": "cem::imbalance(breaks =) global L1, unweighted and weighted",
            "reference_versions": {"cem": "1.1.31", **_MB_VERSIONS},
            "tolerance": "1e-12 relative",
            "sides": ["py", "R"],
            "test": [_MB_R, _MB_FIX],
            "note": (
                "cem is given the coarsening of sp.l1_imbalance (equal-width "
                "cutpoints for covariates with more than n_bins values, the "
                "others as factors) at Sturges and 3, 5, 12 bins; cem's "
                "default coarsening (Scott's rule) is a different statistic. "
                "cem 1.1.31 was installed with tcltk removed from its manifest "
                "(the GUI dependency does not load without X11); its R code "
                "is unchanged."
            ),
        },
        "pscore": {
            "status": "aligned",
            "reference": "Stata 18 pscore (Becker and Ichino, st0026_2)",
            "reference_versions": {"Stata": "18", "pscore": "st0026_2"},
            "tolerance": (
                "blocks, common-support flags and the list of unbalanced "
                "(covariate, block) pairs exact; scores and coefficients 1e-8 "
                "relative; t-test p-values 1e-10; log likelihood 1e-9; "
                "standard errors 5e-5"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_pscore_stata_parity.py",
                "tests/reference_parity/_fixtures/pscore_Stata.json",
            ],
            "note": (
                "Five specifications on MatchIt::lalonde (logit and probit, "
                "with and without comsup, numblo 3 / 5 / 8, level 0.01 / 0.05 "
                "/ 0.1). The standard-error gap (up to 2.4e-5 with coefficients "
                "at 4e-9) is the stopping point of the logit / probit pscore "
                "runs: R glm converged to 1e-14 gives our logit standard "
                "errors to 1e-10."
            ),
        },
        "residual_balance": {
            "status": "aligned",
            "reference": "balanceHD::approx.balance and residualBalance.ate (optimizer = 'quadprog', fit.method = 'none')",
            "reference_versions": {"balanceHD": "1.0"},
            "tolerance": (
                "weights and pure-weighting estimates 2e-5: balanceHD's "
                "quadprog path stops short of the optimum of the strictly "
                "convex programme (its objective is 1e-10 to 1e-8 above ours "
                "in every setting, asserted)"
            ),
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_residual_balance_balancehd.py",
                "tests/reference_parity/_fixtures/residual_balance_balancehd.json",
            ],
            "note": (
                "Three values of zeta, ATT target, negative weights allowed, "
                "ATE / ATT / ATC with and without scaling. The augmented "
                "estimate uses a cross-validated elastic net on random folds in "
                "both packages and is not compared."
            ),
        },
        "two_criteria_match": {
            "status": "aligned",
            "reference": "iTOS::makematch with addcaliper / addinteger / addMahal / addNearExact / addquantile",
            "reference_versions": {"iTOS": "1.0.3"},
            "tolerance": (
                "cost matrices 1e-10; optimal objective exactly equal on "
                "integer costs and on costs truncated to integers as makematch "
                "does; on the costs as given ours is lower and equals an "
                "independent LP solution to 1e-10"
            ),
            "sides": ["py", "R"],
            "test": [_ITOS, "tests/reference_parity/_fixtures/rosenbaum_itos_R.json"],
            "note": (
                "makematch hands its costs to rcbalance::callrelax, which "
                "truncates them to integers. The objective, not the matched "
                "sets, is compared: optimal matches need not be unique. Package "
                "version from the committed generator's header."
            ),
        },
        "tighten_blocks": {
            "status": "aligned",
            "reference": "tightenBlock::tighten",
            "reference_versions": {"tightenBlock": "0.1.7"},
            "tolerance": (
                "objective exactly equal on truncated costs, the same block "
                "penalty and the same number of dropped blocks at three subset "
                "prices"
            ),
            "sides": ["py", "R"],
            "test": [_ITOS, "tests/reference_parity/_fixtures/rosenbaum_itos_R.json"],
            "note": (
                "Same cost truncation as two_criteria_match. Package version "
                "from the committed generator's header."
            ),
        },
        "balance_vs_randomization": {
            "status": "aligned",
            "reference": "iTOS::evalBal",
            "reference_versions": {"iTOS": "1.0.3"},
            "tolerance": (
                "the p-values of the matched sample, their minimum, truncated "
                "product and count below alpha 1e-8 relative under five "
                "settings; the shares of better-balanced simulated experiments "
                "within Monte Carlo error only"
            ),
            "sides": ["py", "R"],
            "test": [_ITOS, "tests/reference_parity/_fixtures/rosenbaum_itos_R.json"],
            "note": (
                "The simulated shares use different generators on the two "
                "sides and are a stochastic screen, not part of the grade. "
                "Package version from the committed generator's header."
            ),
        },
    }
)


# ---- Panel commands that mirror Stata's xt* suite (2026-11-05) ----
# The Stata fixtures of xtivreg / xttobit / xtintreg / xtpcse / xtregar /
# mmqreg had been in tests/ since 2026-10-19/20 without a promotion, so the
# index kept the functions at unverified; xthtaylor / xtserial / xtoverid /
# xtsum had one Stata call each and no promotion. All six older fixtures
# were re-run on 2026-11-05 (Stata 18 MP, born 07 Jun 2023; mmqreg 2.6) and
# reproduce the committed numbers bit for bit; the option coverage was
# widened in the same do-files and the provenance rows recorded there.
_PANEL_XT_STATA = "18 MP (born 07 Jun 2023)"
_FROZEN_PROMOTIONS.update(
    {
        "xtivreg": {
            "status": "aligned",
            "reference": (
                "Stata 18 MP xtivreg: re (G2SLS, ec2sls, nosa), fe, be, fd; "
                "vce conventional / robust / cluster; small, first, regress; "
                "one and two endogenous regressors; unbalanced, balanced and "
                "gapped panels, time-invariant regressors and instruments. "
                "R plm within and between IV."
            ),
            "reference_versions": {
                "Stata": _PANEL_XT_STATA,
                "R": "R version 4.5.2 (2025-10-31)",
                "plm": "2.6.7",
            },
            "tolerance": (
                "1e-12 relative on coefficients, standard errors, sigma_u, "
                "sigma_e, rho and the three R-squared for 33 of 41 Stata fits "
                "(observed <= 2.3e-14) and for the 6 plm fits (observed <= "
                "3e-14). The other 8 are random-effects fits whose sigma_e "
                "divisor Stata counts differently (see note): under Stata's "
                "count 7 agree to 1e-12 on every number and the eighth's "
                "sigma_e is reproduced from our within sum of squares; by "
                "default sigma_e and rho differ by <= 2.5e-3, coefficients "
                "by <= 1.2e-4 and standard errors by <= 8.2e-4. Options "
                "(stata_xtivreg_opts.json, 20 fits and 8 first stages): "
                "coefficients and standard errors 1e-12 (observed <= 1.6e-13), "
                "model chi2 / F, small-sample df and the reported scalars "
                "1e-11 except the Stata conventions listed in the note."
            ),
            "sides": ["py", "Stata", "R"],
            "test": [
                "tests/test_xtivreg_stata.py",
                "tests/fixtures/xtivreg/stata_xtivreg.json",
                "tests/fixtures/xtivreg/stata_xtivreg_tinv.json",
                "tests/fixtures/xtivreg/stata_xtivreg_more.json",
                "tests/fixtures/xtivreg/stata_xtivreg_opts.json",
                "tests/fixtures/xtivreg/r_plm_xtivreg.json",
            ],
            "note": (
                "Two documented differences, both in the K of xtivreg, re's "
                "s2_nu = SSR_within / (N - n - K + 1), each pinned by running "
                "StatsPAI under Stata's count. (1) On an unbalanced panel with "
                "two or more endogenous regressors Stata counts them as one "
                "(found on 12 specifications), while its sigma_u uses the "
                "full K, as its manual's K = g2 + k1 says for both; StatsPAI "
                "keeps the manual's K. (2) With vce(robust) on a balanced "
                "panel Stata's K counts a continuous time-invariant regressor "
                "(rounding noise in its within transform). plm's vcovHC "
                "type='sss' leaves the constant out of K, a factor "
                "(N-K)/(N-K-1) the test reproduces. plm's random-effects IV "
                "uses other variance components and is not a reference here. "
                "Stata option conventions not followed, each asserted: with a "
                "cluster-robust variance fd's sigma_e divides rss by G - 1; on "
                "a gapped panel fd's sigma_u / rho / corr / within R-squared "
                "use a sample not recovered; fd's between R-squared is not "
                "the manual's formula; fe's chi2 without small includes the "
                "constant; re's first stage under vce(robust) is HC1 while "
                "the main fit clusters."
            ),
        },
        "xttobit": {
            "status": "bit-exact",
            "reference": (
                "Stata 18 MP xttobit (random effects): ll() and ul(), ll() "
                "only, ul() only, the 12-node default and 40 nodes, a "
                "collinear regressor"
            ),
            "reference_versions": {"Stata": _PANEL_XT_STATA},
            "tolerance": (
                "1e-6 relative on coefficients, standard errors (sigma_u and "
                "sigma_e included), rho, the log-likelihood and the LR test "
                "against the pooled tobit (observed <= 4.2e-8 on 5 fits)"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/test_xttobit_stata.py",
                "tests/fixtures/xttobit/stata_xttobit.json",
            ],
            "note": (
                "Both sides integrate the random effect by adaptive "
                "Gauss-Hermite quadrature centred differently (StatsPAI at the "
                "mode and curvature, Stata at the posterior mean and SD); both "
                "converge to the same integral, Stata's 12- and 40-node fits "
                "3e-10 apart, so the comparison is graded at 1e-6."
            ),
        },
        "xtintreg": {
            "status": "aligned",
            "reference": (
                "Stata 18 MP xtintreg: default (mvaghermite) fits at 12 and 40 "
                "nodes, non-adaptive intmethod(ghermite) intpoints(100), "
                "left- and right-censored intervals, a collinear regressor"
            ),
            "reference_versions": {"Stata": _PANEL_XT_STATA},
            "tolerance": (
                "Estimates and log-likelihood 1e-6 against every Stata fit "
                "that reached its maximum (observed <= 2e-7); standard errors "
                "1e-6 against the non-adaptive 100-node fits (observed <= "
                "6.8e-8). Against Stata's default adaptive fits the standard "
                "errors differ by up to 0.47% (interval data) and 2.3% "
                "(right-censored) on se(sigma_e), compared at 5e-2."
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/test_xttobit_stata.py",
                "tests/fixtures/xttobit/stata_xttobit.json",
            ],
            "note": (
                "Reference-side issues, with independent evidence. Stata's "
                "xtintreg uses an analytic Hessian that, under adaptive "
                "quadrature, is not the curvature of its own likelihood: "
                "central differences of Stata's e(ll) at from() iterate(0) "
                "give StatsPAI's standard errors, and with non-adaptive "
                "quadrature Stata's reported ones agree. On the right-censored "
                "intervals Stata's default fit stops after four Newton steps "
                "4.8e-8 below the maximum (its x1 4e-6 away); tightened "
                "(nrtolerance(1e-12)) it agrees to 4e-10."
            ),
        },
        "xtpcse": {
            "status": "bit-exact",
            "reference": (
                "Stata 18 MP xtpcse, 46 option combinations on a balanced and "
                "an unbalanced panel with gaps: correlation(independent / ar1 "
                "/ psar1) x rhotype(regress / freg / tscorr / dw), hetonly, "
                "independent, nmk, np1, casewise / pairwise, noconstant. R "
                "pcse for the OLS panel-corrected standard errors."
            ),
            "reference_versions": {
                "Stata": _PANEL_XT_STATA,
                "R": "R version 4.5.2 (2025-10-31)",
                "pcse": "1.9.1.1",
            },
            "tolerance": (
                "1e-12 relative on coefficients, standard errors and the AR(1) "
                "coefficients (observed <= 2.5e-14; Stata stores the "
                "panel-specific ones as a 16-decimal macro); R pcse casewise "
                "and pairwise 1e-12 (observed 1.1e-15)"
            ),
            "sides": ["py", "Stata", "R"],
            "test": [
                "tests/test_xtpcse_stata.py",
                "tests/fixtures/xtpcse/stata_xtpcse.json",
                "tests/fixtures/xtpcse/r_pcse.json",
            ],
            "note": (
                "The unbalanced panel pinned how Stata forms the common AR(1) "
                "coefficient: panels are weighted by their number of "
                "consecutive pairs (one more with np1), which is T_i - 1 only "
                "without gaps. Weights are not implemented."
            ),
        },
        "xtregar": {
            "status": "bit-exact",
            "reference": (
                "Stata 18 MP xtregar, 35 fits on a panel with gaps: fe and re "
                "with every rhotype, iterated and twostep, onestep, rhof(), "
                "lbi, the gap-free panels alone, a time-invariant regressor"
            ),
            "reference_versions": {"Stata": _PANEL_XT_STATA},
            "tolerance": (
                "1e-10 relative on coefficients, standard errors and every "
                "stored scalar (rho_ar, sigma_u, sigma_e, rho_fov, the "
                "R-squared, theta percentiles, F tests, the modified Durbin-Watson "
                "and LBI statistics); "
                "observed <= 5.1e-15"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/test_xtregar_stata.py",
                "tests/fixtures/xtregar/stata_xtregar.json",
            ],
            "note": (
                "One deliberate departure: the fixed-effects _cons. Stata "
                "divides the within intercept by 1 - rho but not its standard "
                "error; StatsPAI divides both (the test reproduces Stata's as "
                "ours times 1 - rho, and a simulation shows ours is the "
                "sampling standard deviation). The random-effects Wald test "
                "has p degrees of freedom (Stata labels p + 1). Weights are "
                "not implemented."
            ),
        },
        "mmqreg": {
            "status": "aligned",
            "reference": (
                "Stata 18 MP with SSC mmqreg 2.6 (run as a black "
                "box): one and two absorbed sets and none, q(10 / 25 / 50 / 75 "
                "/ 90), vce default (GLS) / robust / cluster"
            ),
            "reference_versions": {"Stata": _PANEL_XT_STATA, "mmqreg": "2.6"},
            "tolerance": (
                "Location, scale and quantile coefficients and the 12 x 12 "
                "covariance of the three equations 1e-10 (observed <= 4e-12) "
                "on 18 fits; density e(fden) and e(qval) 1e-10. On 6 fits "
                "where n tau is an integer Stata returns the other end of a "
                "tied sample quantile (see note): there the quantile "
                "coefficients differ by up to 1.7% and agree to 1e-10 once "
                "tau is moved 1e-11 to select that end."
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/test_mmqreg.py",
                "tests/fixtures/mmqreg/stata_mmqreg.json",
            ],
            "note": (
                "When n tau is an integer every value between two order "
                "statistics of the standardized residuals minimizes the check "
                "function (asserted). StatsPAI takes the upper end; Stata's "
                "qreg step returns either end by no rule found (on a 300-row "
                "probe the lower end at 10 of 19 percentiles, on both sides of "
                "the median). SSC xtqreg 1.3 agrees on "
                "coefficients to 1e-10 but uses another quantile covariance, "
                "documented in docs/dev/modules/panel_multilevel.md."
            ),
        },
        "xthtaylor": {
            "status": "bit-exact",
            "reference": (
                "Stata 18 MP xthtaylor: Hausman-Taylor conventional / "
                "vce(robust) / vce(cluster) with one and two endogenous "
                "time-varying regressors, Amemiya-MaCurdy (amacurdy) "
                "conventional / robust / cluster on balanced panels"
            ),
            "reference_versions": {"Stata": _PANEL_XT_STATA},
            "tolerance": (
                "1e-9 relative on coefficients, standard errors, sigma_u, "
                "sigma_e, rho and the Wald statistic (observed <= 9.6e-15 on "
                "7 fits of a panel with gaps, plus 4 fits of the Hansen "
                "textbook panel)"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_panel_xt_tools_stata_parity.py",
                "tests/reference_parity/_fixtures/panel_xt_tools_Stata.csv",
                "tests/reference_parity/test_hansen_methods_stata_parity.py",
            ],
            "note": (
                "One documented departure: with period dummies among the "
                "exogenous time-varying regressors of an unbalanced panel, "
                "Stata's estimates move with the period it omits; StatsPAI's "
                "do not (asserted in test_hansen_methods_stata_parity.py)."
            ),
        },
        "xtserial": {
            "status": "bit-exact",
            "reference": (
                "Stata xtserial 1.1.0 (Stata Journal st0039; run as a "
                "black box) on a panel with gaps, its balanced half and with a "
                "time-invariant regressor"
            ),
            "reference_versions": {"Stata": _PANEL_XT_STATA, "xtserial": "1.1.0"},
            "tolerance": (
                "1e-9 relative on F, p-value and the residual autocorrelation "
                "(observed <= 4.6e-14); degrees of freedom exact"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_panel_xt_tools_stata_parity.py",
                "tests/reference_parity/_fixtures/panel_xt_tools_Stata.csv",
                "tests/reference_parity/test_textbook_methods_stata_parity.py",
            ],
            "note": (
                "R plm::pwfdtest(h0='fe') is a different statistic on these "
                "data (F 10.24 on (1, 407) against xtserial's 11.31 on "
                "(1, 102)) and is not used as a reference."
            ),
        },
        "xtoverid": {
            "status": "bit-exact",
            "reference": (
                "SSC xtoverid 2.1.8 (run as a black "
                "box) after xtreg, re vce(robust) and vce(cluster), with and "
                "without a time-invariant regressor, full and balanced panel"
            ),
            "reference_versions": {
                "Stata": _PANEL_XT_STATA,
                "xtoverid": "2.1.8",
                "ivreg2": "4.1.12",
            },
            "tolerance": (
                "1e-9 relative on the statistic and p-value (observed <= "
                "2.5e-13); degrees of freedom exact"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_panel_xt_tools_stata_parity.py",
                "tests/reference_parity/_fixtures/panel_xt_tools_Stata.csv",
                "tests/reference_parity/test_textbook_methods_stata_parity.py",
            ],
            "note": (
                "Covers the cluster-robust test after random effects, the only "
                "form sp.xtoverid computes; xtoverid's non-robust form and its "
                "use after xtivreg / xthtaylor are not implemented."
            ),
        },
        "xtsum": {
            "status": "bit-exact",
            "reference": (
                "Stata 18 MP xtsum, every stored result (N, n, Tbar, mean, "
                "overall / between / within sd, min, max) for an outcome, a "
                "regressor, a time-invariant variable and one with missing "
                "values, on a panel with gaps"
            ),
            "reference_versions": {"Stata": _PANEL_XT_STATA},
            "tolerance": "1e-9 relative (observed <= 1.8e-14); counts exact",
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_panel_xt_tools_stata_parity.py",
                "tests/reference_parity/_fixtures/panel_xt_tools_Stata.csv",
                "tests/reference_parity/test_textbook_methods_stata_parity.py",
            ],
            "note": (
                "The within sd of a time-invariant variable is rounding noise "
                "on both sides (about 6e-17) and is compared absolutely."
            ),
        },
    }
)

# ---- Regression and inference commands vs Stata 18 / R (2026-11-05) ----
# One fixture set (regcmd_*) plus the committed Hansen and IV-report
# fixtures. Every number below is copied from the asserting tests and their
# docstrings (tests/reference_parity/test_regcmd_stata_r_parity.py,
# test_hansen_methods_stata_parity.py, test_ivreport_stata_parity.py).
_REGCMD_TEST = "tests/reference_parity/test_regcmd_stata_r_parity.py"
_REGCMD_STATA = "tests/reference_parity/_fixtures/regcmd_Stata.json"
_REGCMD_R = "tests/reference_parity/_fixtures/regcmd_R.json"
_R452 = "R version 4.5.2 (2025-10-31)"
_FROZEN_PROMOTIONS.update(
    {
        "intreg": {
            "status": "bit-exact",
            "reference": (
                "Stata intreg (oim, vce(robust), vce(cluster), [pw=], [pw=] with "
                "vce(cluster)); R survival::survreg(Surv(type = 'interval2'), "
                "dist = 'gaussian') with its observed-information covariance"
            ),
            "reference_versions": {
                "Stata": "18",
                "R": _R452,
                "survival": "3.8.3",
            },
            "tolerance": (
                "coefficients and standard errors 1e-9 relative (observed 5e-11); "
                "log likelihood 1e-12"
            ),
            "sides": ["py", "Stata", "R"],
            "test": [_REGCMD_TEST, _REGCMD_STATA, _REGCMD_R],
            "note": (
                "800 synthetic rows in 40 clusters with exact, left-, right- and "
                "interval-censored values and five rows with no bounds. The robust "
                "variance is also checked against the score sandwich written out "
                "from the normal CDF. survreg's robust = TRUE variance, built from "
                "its dfbeta residuals, does not reproduce that sandwich on "
                "interval-censored rows, so only survreg's observed information is "
                "compared."
            ),
        },
        "heckprobit": {
            "status": "bit-exact",
            "reference": (
                "Stata heckprobit (oim, vce(robust), vce(cluster), [pw=], [pw=] "
                "with vce(cluster)); R sampleSelection::selection(method = 'ml') "
                "with a binary outcome, Newton-Raphson and BHHH"
            ),
            "reference_versions": {
                "Stata": "18",
                "R": _R452,
                "sampleSelection": "1.2.14",
            },
            "tolerance": (
                "against Stata: coefficients and standard errors 1e-9 relative "
                "(observed 4e-11); against sampleSelection's Newton-Raphson fit "
                "1e-8 (observed 2e-9); log likelihood 1e-12"
            ),
            "sides": ["py", "Stata", "R"],
            "test": [_REGCMD_TEST, _REGCMD_STATA, _REGCMD_R],
            "note": (
                "sampleSelection's default maximiser is BHHH, whose covariance is "
                "the inverse outer product of the scores, a different quantity; it "
                "is rebuilt from the observed-information and robust fits and "
                "agrees to 1e-7. With [pw=] the reported log likelihood is Stata's "
                "pseudo log likelihood (corrected in this change)."
            ),
        },
        "gologit": {
            "status": "bit-exact",
            "reference": (
                "gologit2 (all, no and partial parallel lines; logit and probit "
                "links; vce(robust), vce(cluster)); R VGAM::vglm(cumulative("
                "reverse = TRUE)) coefficients"
            ),
            "reference_versions": {
                "Stata": "18",
                "gologit2": "3.2.8",
                "R": _R452,
                "VGAM": "1.1.14",
            },
            "tolerance": (
                "coefficients and standard errors 1e-6 relative (observed 4.4e-7 "
                "against gologit2, 1.7e-7 against VGAM); log likelihood 1e-12"
            ),
            "sides": ["py", "Stata", "R"],
            "test": [_REGCMD_TEST, _REGCMD_STATA, _REGCMD_R],
            "note": (
                "Both references stop where their own derivatives stop: the score "
                "of the closed-form likelihood is 4e-5 at gologit2's estimate and "
                "3e-5 at VGAM's, 6e-8 at StatsPAI's, which has the highest log "
                "likelihood of the three (asserted). VGAM's covariance is the "
                "expected information, so only its coefficients are compared. "
                "gologit2 is user-written (SSC) and was run as a black box."
            ),
        },
        "prais": {
            "status": "bit-exact",
            "reference": (
                "Stata prais: Prais-Winsten and Cochrane-Orcutt, rhotype regress / "
                "freg / tscorr / dw / theil / nagar, iterated and twostep, "
                "vce(robust) / vce(hc2) / vce(hc3)"
            ),
            "reference_versions": {"Stata": "18"},
            "tolerance": (
                "coefficients, standard errors, rho, R-squared, F, root MSE and "
                "both Durbin-Watson statistics 1e-9 relative (observed 2.5e-15)"
            ),
            "sides": ["py", "Stata"],
            "test": [_REGCMD_TEST, _REGCMD_STATA],
            "note": (
                "30 cells on the committed textbook time series, with Stata "
                "iterating to tolerance(1e-14); at Stata's default tolerance "
                "(1e-6) the iterated rows agree only to 2e-5."
            ),
        },
        "cnsreg": {
            "status": "bit-exact",
            "reference": (
                "Stata cnsreg with two linear constraints (default, vce(robust), "
                "vce(cluster))"
            ),
            "reference_versions": {"Stata": "18"},
            "tolerance": (
                "coefficients, standard errors, root MSE and F 1e-9 relative"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_hansen_methods_stata_parity.py",
                "tests/reference_parity/_fixtures/hansen_methods_Stata.csv",
            ],
            "note": (
                "The constrained coefficient is 0.5 with a zero standard error on "
                "both sides. Stata leaves the classical F of this model missing. "
                "method='emd' (efficient minimum distance) has no Stata "
                "counterpart and is checked against its closed form only."
            ),
        },
        "nls": {
            "status": "bit-exact",
            "reference": (
                "R stats::nls with the analytic gradient from deriv() and "
                "sandwich::sandwich / vcovCL (gnr, HC1, cluster); Stata nl (gnr, "
                "robust, cluster, hc2, hc3)"
            ),
            "reference_versions": {
                "R": _R452,
                "sandwich": "3.1.1",
                "Stata": "18",
            },
            "tolerance": (
                "against R: estimates and standard errors 1e-8 relative at "
                "tol=1e-12 (observed 3e-9), 1e-6 at the default tol=1e-10 "
                "(estimates 2e-7); against Stata nl: estimates 1e-7, standard "
                "errors 1e-6 (observed 4.2e-7)"
            ),
            "sides": ["py", "R", "Stata"],
            "test": [_REGCMD_TEST, _REGCMD_STATA, _REGCMD_R],
            "note": (
                "Stata nl differentiates the regression function by forward "
                "differences (delta(4e-7)), so its standard errors carry about "
                "seven digits; R's gradient is analytic. At the default tol the "
                "search stops with a score of about 1e-6."
            ),
        },
        "mprobit": {
            "status": "bit-exact",
            "reference": (
                "Stata mprobit (independent errors of variance one, "
                "intpoints(120)): base outcome 1 and 3, noconstant"
            ),
            "reference_versions": {"Stata": "18"},
            "tolerance": (
                "coefficients 1e-8 relative (observed 1.2e-9), standard errors "
                "1e-6 (observed 2.8e-7), log likelihood 1e-10"
            ),
            "sides": ["py", "Stata"],
            "test": [_REGCMD_TEST, _REGCMD_STATA],
            "note": (
                "Only correlation='independent', stddev='homoskedastic' has a "
                "deterministic reference (Stata's mprobit also integrates by "
                "quadrature); the default unstructured, heteroskedastic model "
                "corresponds to the simulated cmmprobit and is not graded here. "
                "The standard errors come from a finite difference of "
                "finite-difference scores."
            ),
        },
        "standardize_coefs": {
            "status": "bit-exact",
            "reference": (
                "Stata regress, beta (e(beta), with and without [aw=]) and regress "
                "/ ivreg2 / reghdfe / ivreghdfe on z-scored or x-only z-scored "
                "variables"
            ),
            "reference_versions": {
                "Stata": "18",
                "ivreg2": "4.1.12",
                "reghdfe": "6.13.1",
                "ivreghdfe": "1.1.4",
            },
            "tolerance": (
                "e(beta) 1e-10 relative; coefficients 1e-10 absolute and standard "
                "errors 1e-9 relative on the refits (observed 1e-13)"
            ),
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_ivreport_stata_parity.py",
                "tests/reference_parity/_fixtures/ivreport_Stata.json",
                _REGCMD_TEST,
                _REGCMD_STATA,
            ],
            "note": (
                "The standardisation is an exact reparameterisation, so the result "
                "equals the same estimator run on z-scores: robust and clustered "
                "OLS, ivreg2 with and without small, reghdfe and ivreghdfe with "
                "absorbed effects (raw standard deviations), and scale_y=False / "
                "variables= against fits on x-only z-scores."
            ),
        },
        "conley_sensitivity": {
            "status": "bit-exact",
            "reference": (
                "Stata acreg spatial HAC at 25, 75, 150 and 300 km, OLS and 2SLS, "
                "uniform and Bartlett kernels"
            ),
            "reference_versions": {"Stata": "18", "acreg": "1.1.0"},
            "tolerance": "standard errors 1e-9 relative (observed 6e-13)",
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_ivreport_stata_parity.py",
                "tests/reference_parity/_fixtures/ivreport_Stata.json",
            ],
            "note": (
                "600 grid cells with spatially correlated errors. The uniform "
                "kernel's negative variances at 300 km are missing in acreg and "
                "NaN here."
            ),
        },
        "iv_wild_bootstrap": {
            "status": "aligned",
            "reference": (
                "boottest after ivregress 2sls, small (WRE, Rademacher weights "
                "enumerated over 2^12 sign vectors): over- and just-identified, "
                "with and without an exogenous control, beta0 = 0 and 0.5, levels "
                "95 / 93.75 / 90, two endogenous regressors; the disjoint "
                "weak-IV confidence set with boottest's default and a wide grid"
            ),
            "reference_versions": {
                "Stata": "18",
                "boottest": "4.5.3",
            },
            "tolerance": (
                "p-values exact (counts over 4,096 enumerated sign vectors), "
                "t-statistics 1e-9 relative (observed 2e-15); confidence bounds "
                "within 0.02 standard errors (observed 0.006 with one endogenous "
                "regressor, 0.018 with two)"
            ),
            "sides": ["py", "Stata"],
            "test": [
                _REGCMD_TEST,
                _REGCMD_STATA,
                "tests/reference_parity/_fixtures/wre_disjoint_Stata.json",
            ],
            "note": (
                "Aligned, not bit-exact, because of the confidence set: our bounds "
                "are the exact edges of {beta0 : p(beta0) > alpha}, boottest's are "
                "not (they lie where p is still above alpha, also at levels where "
                "alpha * 4096 is an integer), while the two p-value functions agree "
                "exactly at boottest's bounds. With two endogenous regressors "
                "the set for d1 has two pieces; ci_set finds both (a grid scan "
                "over +-10 SE refined by bisection), and boottest's own p-value "
                "crosses alpha within 1e-6 of each of our four edges. boottest's "
                "default grid cuts the second piece at 1.664, where its p is "
                "still 0.063; with a wide grid it reports [1.598, 2.05], ours "
                "[1.598, 2.050]. The other endogenous regressors are re-estimated "
                "by LIML under the null, as in boottest (corrected in this change; "
                "with 2SLS the enumerated p-values differed)."
            ),
        },
    }
)

# ---- families with no cross-language evidence before (2026-11-06) ----
# doe: the Joseph (2025) fixture was committed in 1.39 but never promoted.
# Only its deterministic comparisons are credited here; the stochastic
# searches (space_filling, support_points, the SPlit mode of split_data)
# stay a screen. All R packages are GPL / LGPL and were run as black boxes.
_DOE_T = "tests/reference_parity/test_joseph_doe_parity.py"
_DOE_FIX = "tests/reference_parity/_fixtures/joseph_doe_R.json"
_R452_DOE = "R version 4.5.2 (2025-10-31)"
_FROZEN_PROMOTIONS.update(
    {
        "design_criteria": {
            "status": "bit-exact",
            "reference": "SFDesign 0.1.5 maxpro.crit, maximin.crit (plain and surrogate, r = 4), uniform.crit on a given design",
            "reference_versions": {"R": _R452_DOE, "SFDesign": "0.1.5"},
            "tolerance": "1e-12 relative",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Eight runs in three factors, with and without delta and r. SFDesign's uniform.crit returns the square root of the wraparound discrepancy and scipy the square; the comparison is on the same scale.",
        },
        "design_augment": {
            "status": "bit-exact",
            "reference": "MaxPro 4.1-2 MaxProAugment (greedy MaxPro augmentation from given candidates)",
            "reference_versions": {"R": _R452_DOE, "MaxPro": "4.1.2"},
            "tolerance": "1e-14 absolute on the chosen runs (the same six candidates in the same order)",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Six runs added to an eight-run design from 200 given candidates.",
        },
        "factorial_design": {
            "status": "aligned",
            "reference": "FrF2 2.3-5 minimum aberration catalogue (resolution and word length pattern) and DoE.base 1.2-5 GWLP of the catalogued L9 / L18 arrays",
            "reference_versions": {
                "R": _R452_DOE,
                "FrF2": "2.3.5",
                "DoE.base": "1.2.5",
            },
            "tolerance": "resolution and word length pattern equal as integers; designs compared up to isomorphism, not run by run",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Minimum aberration fractions are unique only up to relabelling and sign changes of the factors, so the invariant (the word length pattern) is compared, not the rows. The two-level search is exhaustive on both sides within its limit; L18 and three-level fractions are compared by generalized word length pattern.",
        },
        "design_aberration": {
            "status": "bit-exact",
            "reference": "DoE.base 1.2-5 GWLP (generalized word length pattern) of given designs: replicated L9, columns of L18, an unbalanced mixed-level design",
            "reference_versions": {"R": _R452_DOE, "DoE.base": "1.2.5"},
            "tolerance": "1e-10 absolute",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Deterministic given the design.",
        },
        "factorial_effects": {
            "status": "bit-exact",
            "reference": "unrepx 1.0-2 (effects and Lenth's pseudo standard error) and stats::lm on a half fraction (aliased coefficients)",
            "reference_versions": {"R": _R452_DOE, "unrepx": "1.0.2"},
            "tolerance": "effects and coefficients 1e-10 absolute; pseudo standard error 1e-12 relative",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "The default margins of error use a simulated null distribution on both sides (the unrepx rule); they agree within Monte Carlo error (3% and 8%) and are a screen, not parity. reference='t' (Lenth 1989) is checked by its closed form.",
        },
        "mixture_design": {
            "status": "bit-exact",
            "reference": "mixexp 1.2.7 SLD (simplex lattice, 3 to 5 components, degree 1 to 4) and SCD (simplex centroid, 3 to 6 components)",
            "reference_versions": {"R": _R452_DOE, "mixexp": "1.2.7"},
            "tolerance": "1e-12 absolute on every share, the set of runs compared after sorting",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_mixture_design_r_parity.py",
                "tests/reference_parity/_fixtures/mixture_design_R.json",
            ],
            "note": "mixexp is archived on CRAN and needs a Fortran compiler; it was built into a private library. Not covered: kind='space_filling' (a stochastic search). lower= is compared with mixexp's designs mapped to pseudo-components, lower + (1 - sum(lower)) * share, in test_parts_m1_design_parity.py (mixexp's own Xvert returns rows of zeros for some edge centroids of a lower-bounded region).",
        },
        "doe_optimal": {
            "status": "aligned",
            "reference": "AlgDesign 1.2.1.2 optFederov (D, A, I) on the same candidate sets",
            "reference_versions": {"R": _R452_DOE, "AlgDesign": "1.2.1.2"},
            "tolerance": "saturated degree-9 polynomial: the same ten runs (1e-12) and D value (1e-9); 14-run quadratic in three factors: D and A values 1e-9 relative, I value no worse than optFederov's design",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Two exchange optimizers of the same objective: compared by criterion value, as both find the optimum on these problems. Exact designs are not guaranteed globally optimal on either side.",
        },
        "sobol_indices": {
            "status": "aligned",
            "reference": "sensitivity 1.31.0 soboljansen on the same two input matrices (estimator='jansen')",
            "reference_versions": {"R": _R452_DOE, "sensitivity": "1.31.0"},
            "tolerance": "1e-12 absolute after the divisor rescaling",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Convention: soboljansen divides the sums of squares by 2n - 1, the Jansen (1999) estimator by 2n; the test undoes the factor and the indices agree to rounding. The default estimator (centred Saltelli) has no R counterpart in this comparison.",
        },
        "morris_screening": {
            "status": "bit-exact",
            "reference": "sensitivity 1.31.0 morris statistics (mu, mu*, sigma) from the same trajectories and responses",
            "reference_versions": {"R": _R452_DOE, "sensitivity": "1.31.0"},
            "tolerance": "1e-10 absolute on effects of order 100",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Borehole function, eight inputs; the trajectories are R's, passed as design=.",
        },
        "factor_importance": {
            "status": "bit-exact",
            "reference": "first 2.1 first (FIRST factor importance: forward selection with early dropping, backward elimination)",
            "reference_versions": {"R": _R452_DOE, "first": "2.1"},
            "tolerance": "1e-10 absolute on every importance",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Default, n_forward, n_neighbors, a factor subset, unstandardised, a noisy Ishigami function and a binary outcome. Documented departure: in a set of only categorical factors every observation of a level is a tied nearest neighbour; first takes whichever its tree returns, we take the within-level variance (asserted closer to the population value).",
        },
        "split_data": {
            "status": "bit-exact",
            "reference": "twinning 1.1 twin (method='twinning': the test rows from a given start, numeric and factor columns, rows not divisible by r) and SPlit 1.3 subsample (nearest-row rule)",
            "reference_versions": {"R": _R452_DOE, "twinning": "1.1", "SPlit": "1.3"},
            "tolerance": "identical row indices",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "Only the deterministic twinning mode is matched. The SPlit mode (method='support') is a stochastic search, screened by energy distance against five R runs; that is not parity.",
        },
        "gp_regress": {
            "status": "aligned",
            "reference": "rkriging 1.0.2 ordinary kriging, Gaussian kernel: predictions and sd at given hyperparameters, and the fitted interpolator (restricted likelihood)",
            "reference_versions": {"R": _R452_DOE, "rkriging": "1.0.2"},
            "tolerance": "at given hyperparameters 1e-10 absolute on mean, predictions and sd; fitted: hyperparameters, predictions and sd 1e-6 relative with nugget=1e-6, rkriging's own (1e-4 with the default noise variance)",
            "sides": ["py", "R"],
            "test": [_DOE_T, _DOE_FIX],
            "note": "With the hyperparameters fixed (and rkriging's 1e-6 interpolation nugget) the two agree to rounding. The fitted model compares two optimizers of the same restricted likelihood, and the nuggets differ (1e-8 against 1e-6). A noisy replicated design checks the same optimum (1e-3).",
        },
        "group_sequential": {
            "status": "bit-exact",
            "reference": "Stata 18 gsbounds (intpointsscale(60) infotol(1e-12)): 117 designs over every boundary family, one- and two-sided, efficacy, futility, binding and nonbinding",
            "reference_versions": {"Stata": "Stata 18 MP"},
            "tolerance": "3e-7 relative on every bound and on the maximum information ratio (test bound 1e-6)",
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_group_sequential_stata_parity.py",
                "tests/reference_parity/_fixtures/gsbounds_Stata.json",
                "tests/reference_parity/_fixtures/gsdesign_ess_Stata.json",
            ],
            "note": "At Stata's default tolerances futility bounds move by up to 3e-5, hence the tightened options. One far-tail first bound (6.99) is compared on the probability scale, where the two differ by 2e-16; ours is the closed form. Expected sample size with nonbinding futility is a documented different quantity (Stata counts some paths twice; its figure is rebuilt from our crossing probabilities to 1e-7).",
        },
        "optimal_design": {
            "status": "aligned",
            "reference": "Stata 18 power twomeans, knownsds (and cluster m1() m2() rho()): sample sizes, cluster counts and the minimum detectable difference",
            "reference_versions": {"Stata": "Stata 18 MP (07 Jun 2023)"},
            "tolerance": "sample sizes and cluster counts equal (integers); unrounded n and detectable difference 2.5e-6 relative, rebuilt to 1e-9",
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_optimal_design_stata_parity.py",
                "tests/reference_parity/_fixtures/optimal_design_Stata.csv",
            ],
            "note": "Convention: our closed form (z_{1-alpha/2} + z_power)^2 ignores rejection in the wrong direction; Stata's two-sided power includes it. Adding that tail to our variance formula reproduces Stata's unrounded figures to 1e-9. Equal and unequal allocation, a covariate R-squared (Stata sd scaled by sqrt(1 - R2)), two cluster designs.",
        },
        "get_scores": {
            "status": "bit-exact",
            "reference": "grf 2.6.1 get_scores (causal, instrumental, multi-arm and causal survival forests), forest outputs held fixed",
            "reference_versions": {"R": _R452_DOE, "grf": "2.6.1"},
            "tolerance": "1e-11 absolute elementwise (observed <= 2.3e-14)",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_grf_family_operator_parity.py",
                "tests/reference_parity/_fixtures/grf_family_R.json",
                "tests/reference_parity/test_grf_aipw_operator_parity.py",
                "tests/reference_parity/_fixtures/grf_scores_R.json",
            ],
            "note": "Factored evidence: fed grf's own out-of-bag predictions and nuisances, the score operators reproduce grf's scores; sp.get_scores on a fitted StatsPAI forest is asserted to be exactly that operator on the forest's own inputs. The forests themselves are not pinnable across implementations (stochastic screen only).",
        },
        "variable_importance": {
            "status": "bit-exact",
            "reference": "grf 2.6.1 variable_importance (decay 2, depth 4) from grf's split frequencies, for nine forest kinds",
            "reference_versions": {"R": _R452_DOE, "grf": "2.6.1"},
            "tolerance": "1e-12 absolute",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_grf_family_operator_parity.py",
                "tests/reference_parity/_fixtures/grf_family_R.json",
            ],
            "note": "Factored evidence: the map from split frequencies to importance is pinned on grf's own counts; sp.variable_importance on a fitted forest is asserted to be that map on the forest's counts. The split frequencies of two independently grown forests differ.",
        },
        "best_linear_projection": {
            "status": "bit-exact",
            "reference": "grf 2.6.1 best_linear_projection (HC0 to HC3, clusters and equalized cluster weights; instrumental and causal survival scores), forest outputs held fixed",
            "reference_versions": {"R": _R452_DOE, "grf": "2.6.1", "sandwich": "3.1.1"},
            "tolerance": "coefficients and SEs 1e-9 relative (observed <= 8.5e-15) with clusters; 1e-12 absolute on the family operators",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_grf_cluster_operator_parity.py",
                "tests/reference_parity/_fixtures/grf_cluster_operator_R.json",
                "tests/reference_parity/test_grf_family_operator_parity.py",
                "tests/reference_parity/_fixtures/grf_family_R.json",
            ],
            "note": "Factored evidence, as for average_treatment_effect: the projection runs on grf's scores. The published-number replication of Athey and Wager remains in external_parity.",
        },
    }
)

# target trial / longitudinal: same data, ipw / ltmle / sandwich in R.
_TTE_T = "tests/reference_parity/test_tte_longitudinal_r_parity.py"
_TTE_FIX = "tests/reference_parity/_fixtures/tte_longitudinal_R.json"
_TTE_V = {
    "R": "R version 4.5.2 (2025-10-31)",
    "ipw": "1.3.0",
    "ltmle": "1.3.0",
    "sandwich": "3.1.1",
    "SuperLearner": "2.0.40",
}
_FROZEN_PROMOTIONS.update(
    {
        "target_trial_emulate": {
            "status": "bit-exact",
            "reference": "stats::lm(Y ~ A, weights = w) + sandwich::vcovHC(type = 'HC0') on the eligible subset; weights from ipw::ipwpoint (unweighted, unstabilised, stabilised)",
            "reference_versions": _TTE_V,
            "tolerance": "1e-9 relative on estimate and SE (observed 1.2e-15)",
            "sides": ["py", "R"],
            "test": [_TTE_T, _TTE_FIX],
            "note": "Eligibility 'age >= 45 and ldl > 110' on 600 rows; the weights are read from the fixture, so the comparison is of the weighted mean difference and its sandwich SE given the weights, which are treated as known. The comparison found the weighted SE wrong before 1.43 (w in place of w^2). All R packages are GPL and were run as black boxes.",
        },
        "clone_censor_weight": {
            "status": "bit-exact",
            "reference": "ipw::ipwtm(type = 'cens', family = 'binomial', link = 'logit') on the at-risk rows of each strategy, stabilised (numerator ~1) and unstabilised",
            "reference_versions": _TTE_V,
            "tolerance": "1e-9 relative on every weight (observed 6.6e-15); uncensored (id, time) rows identical",
            "sides": ["py", "R"],
            "test": [_TTE_T, _TTE_FIX],
            "note": "400 people x 5 periods, always- and never-treat strategies, clones deviating at every time including time zero. The cloning and artificial-censoring bookkeeping is written in the R generator; the weights come from ipwtm. The comparison found the weights were not cumulative IPCW before 1.43.",
        },
        "longitudinal_analyze": {
            "status": "bit-exact",
            "reference": "IPW path: ipw::ipwpoint weights + lm(Y ~ 1, weights) + sandwich HC0; g-formula path: ltmle::ltmle(gcomp = TRUE) with SL.lm (iterated conditional expectations with linear regressions on the full history)",
            "reference_versions": _TTE_V,
            "tolerance": "IPW path 1e-9 relative on estimate and SE (observed 2.6e-15); g-formula path 1e-9 on the estimate (observed 1.9e-11)",
            "sides": ["py", "R"],
            "test": [_TTE_T, _TTE_FIX],
            "note": "The g-formula path reports a bootstrap SE (200 replicates), which is not compared; ltmle documents its gcomp SE as not accurate. The R script checks that ltmle's gcomp equals the same sequential lm regressions to 1e-10. Treatment is constant within person in the IPW fixture (the IPW path reads the last-period treatment).",
        },
        "longitudinal_contrast": {
            "status": "bit-exact",
            "reference": "IPW path: lm(Y ~ A, weights = ipwpoint weights) + sandwich HC0; g-formula path: ATE of ltmle::ltmle(gcomp = TRUE, SL.lm)",
            "reference_versions": _TTE_V,
            "tolerance": "IPW path 1e-9 relative on contrast and SE (observed 2e-15); g-formula path 1e-9 on the contrast (observed 8.4e-12)",
            "sides": ["py", "R"],
            "test": [_TTE_T, _TTE_FIX],
            "note": "On the IPW path the arms are disjoint, so sqrt(se_a^2 + se_b^2) is the HC0 SE of the lm coefficient. On the g-formula path only the point contrast is compared.",
        },
    }
)

# proximal / interference: same data, ivreg + sandwich in R and Stata 18.
_PI_PROX = "tests/reference_parity/test_proximal_r_parity.py"
_PI_INT = "tests/reference_parity/test_interference_r_parity.py"
_PI_R = "tests/reference_parity/_fixtures/proximal_interference_R.json"
_PI_S = "tests/reference_parity/_fixtures/proximal_interference_Stata.json"
_PI_VERSIONS = {
    "R": "R version 4.5.2 (2025-10-31)",
    "ivreg": "0.6.7",
    "sandwich": "3.1.1",
    "Stata": "Stata 18 MP (07 Jun 2023)",
}
_FROZEN_PROMOTIONS.update(
    {
        "proximal": {
            "status": "bit-exact",
            "reference": "ivreg::ivreg default covariance and Stata ivregress 2sls, small (outcome-bridge 2SLS: y on 1, d, X, W with instruments 1, d, X, Z)",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on estimate and SE (observed 2.3e-14 R, 2.8e-15 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_PROX, _PI_R, _PI_S],
            "note": "Just identified, over identified, two outcome proxies and no covariates, heteroskedastic data. Closed-form SE only; n_boot > 0 is a bootstrap and is not compared. The R package pci2s is not on CRAN; the estimator is linear 2SLS by construction.",
        },
        "negative_control_outcome": {
            "status": "bit-exact",
            "reference": "stats::lm + sandwich::vcovHC(type = 'HC1') and Stata regress, vce(robust)",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on estimate and SE (observed 1.2e-15 R, 2.2e-15 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_PROX, _PI_R, _PI_S],
            "note": "With and without covariates; heteroskedastic errors so HC1 differs from the classical SE.",
        },
        "negative_control_exposure": {
            "status": "bit-exact",
            "reference": "stats::lm + sandwich::vcovHC(type = 'HC1') and Stata regress, vce(robust)",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on estimate and SE (observed 2.1e-16 R, 6.7e-16 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_PROX, _PI_R, _PI_S],
            "note": "With and without covariates.",
        },
        "double_negative_control": {
            "status": "bit-exact",
            "reference": "ivreg::ivreg + sandwich::vcovHC(type = 'HC1') and Stata ivregress 2sls, vce(robust) small (y on d, nco, X with d, nce, X)",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on estimate and SE (observed 4.9e-15 R, 6.0e-15 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_PROX, _PI_R, _PI_S],
            "note": "With and without covariates.",
        },
        "inward_outward_spillover": {
            "status": "bit-exact",
            "reference": "stats::lm classical covariance and Stata regress (inward and outward exposure coefficients)",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on estimates and SEs (observed 6.7e-15 R, 9.7e-15 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_INT, _PI_R, _PI_S],
            "note": "500 units, with and without a covariate; also through sp.interference('inward_outward').",
        },
        "cluster_cross_interference": {
            "status": "bit-exact",
            "reference": "stats::lm on cluster means and Stata collapse + regress (direct and spillover coefficients, classical SE)",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on estimates and SEs (observed 6.0e-14 R, 6.9e-14 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_INT, _PI_R, _PI_S],
            "note": "70 clusters of 3 to 14 members; also through sp.interference('cluster_cross').",
        },
        "cluster_matched_pair": {
            "status": "bit-exact",
            "reference": "stats::t.test(paired = TRUE) estimate and stderr, Stata ttest on the collapsed cluster means",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on estimate and SE (observed 6.5e-16 R, 5.8e-16 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_INT, _PI_R, _PI_S],
            "note": "35 matched pairs of unequal-size clusters; also through sp.interference('matched_pair'). The size-weighted estimator of arXiv 2211.14903 is not implemented and not claimed.",
        },
        "peer_effects": {
            "status": "bit-exact",
            "reference": "ivreg::ivreg + sandwich::vcovHC(type = 'HC0') and Stata ivregress 2sls, vce(robust): y on 1, Wy, X[, WX] with instruments 1, X, WX, W^2X, W^3X",
            "reference_versions": _PI_VERSIONS,
            "tolerance": "1e-9 relative on every coefficient and SE (observed 3.8e-14 R, 2.7e-14 Stata)",
            "sides": ["py", "R", "Stata"],
            "test": [_PI_INT, _PI_R, _PI_S],
            "note": "160-node sparse graph with two isolates (zero rows of the row-normalised W); network products formed independently in R and in Stata Mata from the edge list; with and without contextual effects; also through sp.interference('peer_effects').",
        },
    }
)

# conformal_causal: cfcausal (MIT, read) and conformalInference (GPL-2,
# run as a black box) on supplied splits with least squares on both sides.
_CFC_TEST = [
    "tests/reference_parity/test_conformal_cfcausal_r_parity.py",
    "tests/reference_parity/_fixtures/conformal_cfcausal_R.json",
]
_CFC_VERSIONS = {
    "R": "R version 4.5.2 (2025-10-31)",
    "cfcausal": "0.2.1 (GitHub lihualei71/cfcausal e4ca670)",
    "conformalInference": "1.1 (GitHub ryantibs/conformal 15c51c6)",
}
_FROZEN_PROMOTIONS.update(
    {
        "weighted_conformal_prediction": {
            "status": "bit-exact",
            "reference": "cfcausal::conformal + predict.conformalSplit (type='mean', side='two'), unweighted and with density-ratio weights including the test point's own weight; conformalInference::conformal.pred.split(w=) agrees",
            "reference_versions": _CFC_VERSIONS,
            "tolerance": "1e-12 relative on lower, upper and centre (observed <= 1e-15); infinite bands at the same test points",
            "sides": ["py", "R"],
            "test": _CFC_TEST,
            "note": "Same train / calibration rows, least squares on both sides (LinearRegression / lm), closed-form weights exp(0.8 x1). R predicts with wthigh=Inf, wtlow=0 (its defaults truncate normalised weights to [0.05, 20], StatsPAI does not) and useInf=TRUE.",
        },
        "conformal_counterfactual": {
            "status": "bit-exact",
            "reference": "cfcausal conformalCf_split steps with estimand='unconditional' (cfcausal::conformal per arm, weights 1/e(x) and 1/(1-e(x))), split supplied",
            "reference_versions": _CFC_VERSIONS,
            "tolerance": "1e-12 relative on both arms' lower, upper and centre (observed <= 2.1e-15); infinite band where overlap fails",
            "sides": ["py", "R"],
            "test": _CFC_TEST,
            "note": "Known propensity e(x) = plogis(-0.3 + 0.8 x1) on both sides (StatsPAI fits its default propensity on the full sample, cfcausal on the training fold; a known e(x) removes that difference), lm outcome model, the per-arm calibration rows StatsPAI draws for the seed passed to R as trainid. Two seeds and calibration fractions.",
        },
        "conformal_ite_interval": {
            "status": "aligned",
            "reference": "cfcausal naive ITE rule (conformalIteNaive: [L1 - U0, U1 - L0] from counterfactual bands at alpha/2) on the unconditional counterfactual bands",
            "reference_versions": _CFC_VERSIONS,
            "tolerance": "1e-12 relative (observed <= 2.6e-15) with the reference run under StatsPAI's target population",
            "sides": ["py", "R"],
            "test": _CFC_TEST,
            "note": "Convention: cfcausal's naive method weights for the population whose outcome is missing ((1-e)/e); StatsPAI targets the whole population (1/e). The reference is run with the unconditional weights, under which the endpoints agree to rounding. Known propensity and lm on both sides, splits supplied.",
        },
    }
)

# 2026-11-13 parity-graph line: the six families the scorecard listed with
# the fewest matched estimators (dag, causal_discovery, tmle, iv,
# nonparametric, metalearners). The first group had committed same-data
# comparisons in tests/reference_parity that no entry here pointed at.
_PG_R = "R version 4.5.2 (2025-10-31)"
_LPR_CLEAN = [
    "tests/reference_parity/test_lprobust_cleanroom.py",
    "tests/reference_parity/_fixtures/lprobust_selectors_R.json",
    "tests/reference_parity/test_lprobust_parity.py",
]
_LPR_VERSIONS = {"R": _PG_R, "nprobust": "1.0.0", "Stata": "18 MP"}


def _lpbw_entry(selector: str, rows: str, tolerance: str) -> Dict[str, Any]:
    return {
        "status": "bit-exact",
        "reference": f"R nprobust::lpbwselect(bwselect = '{selector}') "
        "(black box); Stata nprobust lpbwselect as a cross-check",
        "reference_versions": _LPR_VERSIONS,
        "tolerance": tolerance,
        "sides": ["py", "R", "Stata"],
        "test": _LPR_CLEAN,
        "note": (
            f"Frozen-R fixture: {rows} over two designs, interior "
            "evaluation points, polynomial orders 1 to 3, four kernels and "
            "two bwcheck / bwregul settings. nprobust is GPL-3 and was run, "
            "not read. Stata's lpbwselect integrates the kernel constants "
            "numerically, so its bandwidth is the looser cross-check (1e-9 "
            "absolute on the boundary fixture)."
        ),
    }


_FROZEN_PROMOTIONS.update(
    {
        "ges": {
            "status": "bit-exact",
            "reference": "pcalg::ges(GaussL0penObsScore, phase = "
            "c('forward', 'backward'), iterate = FALSE)",
            "reference_versions": {"R": _PG_R, "pcalg": "2.7.12"},
            "tolerance": "essential graphs compared for equality, every "
            "edge with its orientation, on 30 data sets",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_ges_pcalg_parity.py",
                "tests/reference_parity/_fixtures/ges_pcalg_R.json",
            ],
            "note": (
                "Frozen-R fixture: 30 random linear-Gaussian DAGs on 4 to 7 "
                "nodes, n in {300, 1000, 3000}. The CPDAG after the forward "
                "and backward phases equals pcalg's on all 30. pcalg's "
                "default also runs a turning phase, which sp.ges does not "
                "have; the reference is run without it. pcalg is GPL and "
                "was run, not read."
            ),
        },
        "ida": {
            "status": "bit-exact",
            "reference": "pcalg::ida(method = 'local' / 'global')",
            "reference_versions": {"R": _PG_R, "pcalg": "2.7.12"},
            "tolerance": "1e-10 on the sorted multiset of possible effects",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_ida_pcalg_parity.py",
                "tests/reference_parity/_fixtures/ida_pcalg.json",
            ],
            "note": (
                "Frozen-R fixture: 40 random linear-Gaussian DAGs, their "
                "CPDAGs and sample covariances; both the local and the "
                "global method return pcalg's multiset of possible effects. "
                "pcalg is GPL and was run, not read."
            ),
        },
        "lprobust_at_point": {
            "status": "bit-exact",
            "reference": "R nprobust::lprobust and Stata nprobust lprobust "
            "at supplied bandwidths (vce nn)",
            "reference_versions": _LPR_VERSIONS,
            "tolerance": "1e-9 relative on tau_us, tau_bc, se_us, se_rb "
            "against R (192 cases); 1e-9 absolute against Stata (10 "
            "boundary cases); effective sample size exact",
            "sides": ["py", "R", "Stata"],
            "test": _LPR_CLEAN
            + [
                "tests/stata_parity/option_parity/results/86_lprobust_Stata.json",
            ],
            "note": (
                "Frozen fixtures: the estimator at supplied h and b, so a "
                "difference cannot come from bandwidth selection. R covers "
                "interior points, orders 0 to 3, derivatives, four kernels "
                "and several nearest-neighbour counts; Stata covers the "
                "boundary point with three kernels and one case with b != "
                "h. nprobust is GPL-3 and was run, not read."
            ),
        },
        "lpbwselect_mse_dpi": _lpbw_entry(
            "mse-dpi", "144 selector rows", "1e-9 relative on h and b"
        ),
        "lpbwselect_ce_rot": _lpbw_entry(
            "ce-rot", "144 selector rows", "1e-9 relative on h and b"
        ),
        "lpbwselect_mse_rot": _lpbw_entry(
            "mse-rot",
            "54 selector rows",
            "1e-9 relative on h (1e-8 at p = 3, where the reference's own "
            "degree-6 global fit rounds at 4e-9)",
        ),
        "lpbwselect_imse_dpi": _lpbw_entry(
            "imse-dpi", "48 selector rows", "1e-9 relative on h and b"
        ),
        "lpbwselect_imse_rot": _lpbw_entry(
            "imse-rot",
            "18 selector rows",
            "1e-9 relative on h (1e-8 at p = 3, where the reference's own "
            "degree-6 global fit rounds at 4e-9)",
        ),
        "recentered_iv": {
            "status": "bit-exact",
            "reference": "Stata ivreghdfe on the recentred instrument "
            "(method 'recenter' and 'control') and ritest on 200 fixed "
            "permutations",
            "reference_versions": {
                "Stata": "18 MP",
                "ivreghdfe": "1.1.4",
                "ivreg2": "4.1.12",
                "reghdfe": "6.13.1",
                "ritest": "1.1.7",
            },
            "tolerance": "1e-8 relative on coefficient and SE (observed "
            "<= 3e-15); randomisation-inference count exact and observed "
            "statistic 1e-9 relative",
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_recentered_iv_stata.py",
                "tests/reference_parity/_fixtures/_generate_recentered_iv_Stata.do",
            ],
            "note": (
                "Frozen-Stata fixture: 2SLS with the expected instrument "
                "known in closed form, one absorbed fixed effect, clustered "
                "and HC1 standard errors. The permutations are shared by "
                "both sides, so the randomisation test is deterministic. "
                "Without expected= StatsPAI centres at the mean of the "
                "supplied draws, a different exact test; that row is "
                "documented in the test, not compared."
            ),
        },
        "ltmle_msm": {
            "status": "bit-exact",
            "reference": "ltmle::ltmleMSM (glm nuisance fits, "
            "variance.method = 'ic')",
            "reference_versions": {"R": _PG_R, "ltmle": "1.3.0"},
            "tolerance": "1e-8 absolute on TMLE coefficients, 1e-8 relative "
            "on their SEs; IPTW coefficients 1e-11",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_ltmle_msm_parity.py",
                "tests/reference_parity/_fixtures/ltmle_msm_R.json",
            ],
            "note": (
                "Frozen-R fixture: two periods, static and dynamic regimes, "
                "working model Y ~ cumA, with a baseline term, censoring, a "
                "continuous outcome, observation weights and user MSM "
                "weights. The residual is R's glm deviance tolerance. ltmle "
                "is GPL-2 and was run, not read."
            ),
        },
        "lmtp": {
            "status": "bit-exact",
            "reference": "lmtp::lmtp_tmle and lmtp_sdr (SL.glm, folds = 1)",
            "reference_versions": {"R": _PG_R, "lmtp": "1.5.4"},
            "tolerance": "3e-7 relative on estimate and SE (observed <= "
            "1.9e-7 on the binary TMLE rows); density ratios 1e-11",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_lmtp_parity.py",
                "tests/reference_parity/_fixtures/lmtp_R.json",
            ],
            "note": (
                "Frozen-R fixture: a point treatment and a two-period "
                "design, also with right censoring, continuous and binary "
                "outcomes, shift policy A + 0.5, glm learners without "
                "cross-fitting. The residual is R's glm deviance tolerance. "
                "lmtp is AGPL and was run, not read."
            ),
        },
    }
)

# dag: dagitty on 120 random graphs; do-calculus through d-separation on
# graphs mutilated in R.
_DAGITTY_TEST = [
    "tests/reference_parity/test_dag_dagitty_parity.py",
    "tests/reference_parity/_fixtures/dag_dagitty_R.json",
]
_DAGITTY_VERSIONS = {"R": _PG_R, "dagitty": "0.3.4"}


def _do_rule_entry(rule: str, graph: str) -> Dict[str, Any]:
    return {
        "status": "bit-exact",
        "reference": f"dagitty::dseparated on {graph}, built in R from "
        "the definition",
        "reference_versions": _DAGITTY_VERSIONS,
        "tolerance": "exact: a truth value, on 720 queries (Y, X, Z, W)",
        "sides": ["py", "R"],
        "test": _DAGITTY_TEST,
        "note": (
            f"Frozen-R fixture: {rule} holds when Y and Z are d-separated "
            f"given X and W in {graph}. dagitty has no function for the "
            "rules of do-calculus; the reference removes the edges in R "
            "(bidirected edges written as latent common parents) and asks "
            "dagitty for the d-separation statement. 120 random graphs, a "
            "third with latent nodes and a third with bidirected edges, "
            "six queries each with disjoint sets, W empty in some."
        ),
    }


_FROZEN_PROMOTIONS.update(
    {
        "dag": {
            "status": "bit-exact",
            "reference": "dagitty::adjustmentSets(type = 'minimal'), "
            "impliedConditionalIndependencies, dseparated, "
            "instrumentalVariables, paths",
            "reference_versions": _DAGITTY_VERSIONS,
            "tolerance": "exact: sets and truth values, on 120 random "
            "graphs (1,440 d-separation statements)",
            "sides": ["py", "R"],
            "test": _DAGITTY_TEST
            + [
                "tests/reference_parity/test_ness_causal_ai_parity.py",
                "tests/reference_parity/_fixtures/ness_causal_ai_R.json",
            ],
            "note": (
                "Frozen-R fixture: random acyclic graphs on 4 to 9 nodes, "
                "a third with declared latent nodes and a third with "
                "bidirected edges. Minimal adjustment sets, implied "
                "conditional independencies, d-separation and the set of "
                "instruments equal dagitty's on every graph; paths and "
                "their open / closed status on the 80 graphs without "
                "bidirected edges. The conditioning set reported with an "
                "instrument is the smallest one here and the nearest "
                "separator in dagitty, so it is not compared. Front-door "
                "sets, bad controls and the estimator recommendation have "
                "no dagitty counterpart and are outside this grade. "
                "dagitty is GPL and was run, not read."
            ),
        },
        "do_rule1": _do_rule_entry(
            "Rule 1 (insertion or deletion of observations)",
            "the graph without the edges into X",
        ),
        "do_rule2": _do_rule_entry(
            "Rule 2 (exchange of action and observation)",
            "the graph without the edges into X and out of Z",
        ),
        "do_rule3": _do_rule_entry(
            "Rule 3 (insertion or deletion of actions)",
            "the graph without the edges into X and into the members of "
            "Z that are not ancestors of W",
        ),
        "do_calculus_apply": _do_rule_entry(
            "Each of the three rules",
            "the corresponding mutilated graph",
        ),
        "partial_corr_pvalue": {
            "status": "bit-exact",
            "reference": "pcalg::gaussCItest (Fisher z test of a zero "
            "partial correlation)",
            "reference_versions": {"R": _PG_R, "pcalg": "2.7.12"},
            "tolerance": "1e-9 relative on the p-value (observed 1.5e-12), "
            "224 tests with p from 3e-144 to 1",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_partial_corr_pcalg_parity.py",
                "tests/reference_parity/_fixtures/partial_corr_pcalg_R.json",
            ],
            "note": (
                "Frozen-R fixture: every pair of eight Gaussian columns "
                "with conditioning sets of size 0 to 3, at n = 500 and n = "
                "60. pcalg is GPL and was run, not read."
            ),
        },
        "lingam": {
            "status": "bit-exact",
            "reference": "lingam.DirectLiNGAM (Python, measure 'pwling'): "
            "causal order",
            "reference_versions": {
                "python": "3.11.15",
                "lingam": "1.13.0",
                "numpy": "2.2.6",
            },
            "tolerance": "exact: the causal order is a permutation, equal "
            "on 40 data sets",
            "sides": ["py"],
            "test": [
                "tests/reference_parity/test_lingam_package_parity.py",
                "tests/reference_parity/_fixtures/lingam_package.json",
                "tests/reference_parity/test_parts_m2_misc_parity.py",
                "tests/reference_parity/_fixtures/parts_m2_misc_R.json",
            ],
            "note": (
                "Frozen fixture from the MIT-licensed lingam package: 40 "
                "linear non-Gaussian structural equation models on 3 to 7 "
                "variables with uniform, Laplace and exponential "
                "disturbances: the causal order. The coefficient "
                "matrix equals lm of each variable on its predecessors in "
                "R at 1e-9 (test_parts_m2_misc_parity.py); the package "
                "prunes that regression with an adaptive Lasso. "
                "Through 1.43.1 the search used another independence "
                "score and matched 17 of the 40 orders."
            ),
        },
        "pcmci": {
            "status": "bit-exact",
            "reference": "tigramite PCMCI.run_pcmci(tau_min = 1) with "
            "ParCorr(significance = 'analytic')",
            "reference_versions": {
                "python": "3.11.15",
                "tigramite": "5.2.10.1",
                "numpy": "2.2.6",
            },
            "tolerance": "1e-10 absolute on the MCI p-values and partial "
            "correlations of every lagged link (observed 1e-15); link "
            "decisions exact",
            "sides": ["py"],
            "test": [
                "tests/reference_parity/test_pcmci_tigramite_parity.py",
                "tests/reference_parity/_fixtures/pcmci_tigramite.json",
            ],
            "note": (
                "Frozen fixture from tigramite (GPL-3, run as a black "
                "box): 24 simulated vector autoregressions, 3 to 5 "
                "variables, 150 to 600 time points, tau_max 2 or 3, "
                "pc_alpha 0.05 or 0.2. Non-default option: ParCorr refers "
                "the partial correlation to a t distribution and sp.pcmci "
                "defaults to the Fisher z test, so the comparison passes "
                "the t test as ci_test=. Lagged links only; tigramite's "
                "contemporaneous PCMCI+ is not implemented. Through 1.43.1 "
                "the PC stage and the MCI conditioning sets were not the "
                "published ones and 86 of 1,188 link decisions differed."
            ),
        },
    }
)

# tmle family (parity-graph line, 2026-11-13).
_FROZEN_PROMOTIONS.update(
    {
        "super_learner": {
            "status": "bit-exact",
            "reference": "SuperLearner::SuperLearner(method = "
            "'method.CC_LS') with validRows supplied",
            "reference_versions": {"R": _PG_R, "SuperLearner": "2.0.40"},
            "tolerance": "cross-validated predictions 1e-9 absolute, "
            "cross-validated risks 1e-9 relative, weights and ensemble "
            "predictions 1e-6 absolute",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_super_learner_R_parity.py",
                "tests/reference_parity/_fixtures/super_learner_R.json",
            ],
            "note": (
                "Frozen-R fixture: the same five validation folds on both "
                "sides and deterministic learners (mean, least squares on "
                "three designs, unpenalised logistic regression), for "
                "regression, regression with observation weights and "
                "classification. The reference is the convex-combination "
                "meta-learner; R's default method.NNLS is a different "
                "estimator and is not compared. Convention: with "
                "observation weights R reports the risk as mean(w * loss), "
                "StatsPAI as the weighted mean; the test rescales by the "
                "mean weight. The default library (forests, boosting) is "
                "random on both sides and outside this grade. "
                "SuperLearner is GPL-3 and was run, not read."
            ),
        },
        "ltmle_survival": {
            "status": "bit-exact",
            "reference": "ltmle::ltmle(survivalOutcome = TRUE, "
            "variance.method = 'ic'), one call per horizon",
            "reference_versions": {"R": _PG_R, "ltmle": "1.3.0"},
            "tolerance": "1e-8 absolute on the counterfactual risks "
            "(observed 1.6e-9), 1e-8 relative on their SEs and on the SE "
            "of the risk difference",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_ltmle_survival_R_parity.py",
                "tests/reference_parity/_fixtures/ltmle_survival_R.json",
            ],
            "note": (
                "Frozen-R fixture: 1,200 subjects, three intervals, "
                "time-varying covariate and treatment, with and without "
                "right censoring, always-treat against never-treat, "
                "main-terms glm fits. Survival at every horizon and the "
                "terminal risk difference equal the reference; the RMST "
                "point estimate is their sum. The RMST standard error has "
                "no counterpart in ltmle and is outside this grade. The "
                "residual is R's glm deviance tolerance. ltmle is GPL-2 "
                "and was run, not read."
            ),
        },
        "ctmle": {
            "status": "aligned",
            "reference": "ctmle::ctmleDiscrete: the greedy and the "
            "pre-ordered sequence of candidate estimators",
            "reference_versions": {"R": _PG_R, "ctmle": "0.1.2"},
            "tolerance": "1e-7 relative on the estimate at every step of "
            "the sequence (observed 5e-9), order of entry exact, 12 cases",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_ctmle_R_parity.py",
                "tests/reference_parity/_fixtures/ctmle_R.json",
            ],
            "note": (
                "Scope: the construction, not the cross-validated choice. "
                "The order in which covariates enter the propensity model "
                "and the targeted estimate at every step equal the "
                "reference in six greedy and six pre-ordered cases. The "
                "step that cross-validation selects is not compared: "
                "ctmleDiscrete ignores its folds argument, so the two "
                "sides never score the same partition. Over random "
                "partitions the cross-validated criteria agree in "
                "distribution, which is a screen, not parity. The "
                "reported estimate equals the reference's candidate at "
                "the step StatsPAI selects. ctmle is GPL and was run, not "
                "read."
            ),
        },
    }
)

# iv family (parity-graph line, 2026-11-13).
_FROZEN_PROMOTIONS.update(
    {
        "iv_compare": {
            "status": "bit-exact",
            "reference": "R ivmodel KClass(k = 1) / LIML / Fuller(b = 1); "
            "Stata ivregress 2sls / liml, ivreg2 fuller(1), jive ujive1, "
            "estat firststage, weakivtest",
            "reference_versions": {
                "R": _PG_R,
                "ivmodel": "1.9.1",
                "Stata": "18 MP",
                "ivreg2": "4.1.12",
                "jive": "1.0.2",
            },
            "tolerance": "1e-9 relative on every estimate, standard error "
            "and F statistic (observed <= 1e-11)",
            "sides": ["py", "R", "Stata"],
            "test": [
                "tests/reference_parity/test_iv_compare_parity.py",
                "tests/reference_parity/_fixtures/iv_compare_R.json",
                "tests/reference_parity/_fixtures/iv_compare_Stata.json",
                "tests/reference_parity/_fixtures/rd_iv_Stata.json",
            ],
            "note": (
                "Frozen fixtures on one file with a weak first stage (F = "
                "2.8), where the four estimators are far apart. "
                "Conventional rows equal ivmodel and Stata; robust rows "
                "equal Stata's robust VCE with small. Reference "
                "divergence, not copied: ivmodel's heteroSE for LIML and "
                "Fuller is another sandwich form (0.5482 against Stata's "
                "0.5498 for LIML); for 2SLS it is HC0 and equals "
                "robust='hc0'. ivmodel is GPL-2 and was run, not read."
            ),
        },
        "zero_first_stage": {
            "status": "bit-exact",
            "reference": "Stata regress / ivregress 2sls and reghdfe / "
            "ivreghdfe: the component fits, combined in the do-file",
            "reference_versions": {
                "Stata": "18 MP",
                "reghdfe": "6.13.1",
                "ivreghdfe": "1.1.4",
                "ivreg2": "4.1.12",
            },
            "tolerance": "1e-9 relative on the four component "
            "coefficients, their SEs, the IV estimate and SE, and the "
            "corrected estimate (observed <= 1e-14)",
            "sides": ["py", "Stata"],
            "test": [
                "tests/reference_parity/test_zero_first_stage_stata.py",
                "tests/reference_parity/_fixtures/zero_first_stage_Stata.json",
            ],
            "note": (
                "Frozen-Stata fixture: the estimator has no command of its "
                "own, so the reference is its definition evaluated in "
                "Stata, (rho_main - gamma_zfs) / pi_main, under robust, "
                "clustered and absorbed-effect designs. Scope: the "
                "bootstrap standard error and interval of the corrected "
                "estimate have no counterpart and are outside this grade. "
                "Through 1.43.1 the standard error of the uncorrected IV "
                "estimate left out the reduced form's sampling error."
            ),
        },
    }
)

# nonparametric family (parity-graph line, 2026-11-13).
_FROZEN_PROMOTIONS.update(
    {
        "series": {
            "status": "bit-exact",
            "reference": "R lm on poly(raw = TRUE) and splines::bs with "
            "sandwich::vcovHC / vcovCL",
            "reference_versions": {"R": _PG_R, "sandwich": "3.1.1"},
            "tolerance": "1e-8 relative on the cross-validation criterion, "
            "the fitted function, its standard errors and the linear "
            "coefficient (observed <= 4e-9); 1e-7 on the derivative",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_series_R_parity.py",
                "tests/reference_parity/_fixtures/series_R.json",
            ],
            "note": (
                "Frozen-R fixture: the fitted function and its standard "
                "error do not depend on how the basis is written, so "
                "least squares on R's raw polynomial and B-spline columns "
                "is a reference for a fit on powers and truncated-power "
                "pieces. Leave-one-out criterion for degrees 1 to 8 and 0 "
                "to 6 quantile knots with the selected order; function, "
                "classical / HC1 / HC2 / HC3 / clustered standard errors "
                "at degree 5 and at 3 knots; polynomial derivative. "
                "Uniform knots and the spline derivative are not in the "
                "fixture."
            ),
        },
    }
)

# metalearners family (parity-graph line, 2026-11-13).
_ML_TOOLS = "tests/reference_parity/test_metalearner_tools_parity.py"
_FROZEN_PROMOTIONS.update(
    {
        "predict_cate": {
            "status": "bit-exact",
            "reference": "econml.metalearners SLearner / TLearner / "
            "XLearner .effect() on new rows",
            "reference_versions": {
                "python": "3.11.0",
                "econml": "0.16.0",
                "scikit-learn": "1.6.1",
            },
            "tolerance": "1e-10 absolute on the predicted effect at 200 "
            "new rows (observed 1e-15)",
            "sides": ["py"],
            "test": [
                _ML_TOOLS,
                "tests/reference_parity/_fixtures/metalearner_econml.json",
            ],
            "note": (
                "Frozen fixture from the MIT-licensed econml package with "
                "the same base learners on both sides: ridge outcome "
                "models and least-squares effect models (so the T- and "
                "X-learner are different functions) and a Newton logistic "
                "propensity. The S-learner is compared with least squares "
                "only: under a penalised learner econml appends both "
                "treatment indicators and StatsPAI one, a convention the "
                "test pins on both sides. The R- and DR-learner have no "
                "same-specification counterpart in econml and are outside "
                "this grade."
            ),
        },
        "compare_metalearners": {
            "status": "bit-exact",
            "reference": "R DoubleML::DoubleMLIRM(score = 'ATE') on "
            "supplied folds for the average effect; econml TLearner / "
            "XLearner for the spread of the effects",
            "reference_versions": {
                "R": _PG_R,
                "DoubleML": "1.0.2",
                "mlr3": "1.6.0",
                "mlr3learners": "0.14.0",
                "econml": "0.16.0",
            },
            "tolerance": "1e-9 relative on the average effect and its "
            "standard error (observed 1e-15); 1e-10 absolute on cate_std "
            "and cate_iqr",
            "sides": ["py", "R"],
            "test": [
                _ML_TOOLS,
                "tests/reference_parity/_fixtures/metalearner_doubleml_R.json",
                "tests/reference_parity/_fixtures/metalearner_econml.json",
            ],
            "note": (
                "Frozen fixtures: the average effect every row reports is "
                "the cross-fitted AIPW estimate, which equals DoubleML's "
                "interactive regression model under the same five folds, "
                "least squares for the arm outcomes, logistic regression "
                "for the propensity and trimming at 0.01. Convention: "
                "DoubleML's standard error divides by n, StatsPAI's by n - "
                "1; the test rescales. The spread columns are compared "
                "for the T- and X-learner. DoubleML is MIT licensed."
            ),
        },
        "cate_gain_curve": {
            "status": "bit-exact",
            "reference": "fklearn.causal.validation.curves.effect_curves "
            "and effect_by_segment (linear_effect)",
            "reference_versions": {
                "python": "3.11.15",
                "fklearn": "4.3.0",
                "pandas": "3.1.1",
            },
            "tolerance": "1e-10 relative on the cumulative effect, the "
            "cumulative and relative gain at each of 100 steps, the area "
            "and the ten quantile effects (observed 4e-14)",
            "sides": ["py"],
            "test": [
                "tests/reference_parity/test_cate_gain_curve_fklearn_parity.py",
                "tests/reference_parity/_fixtures/cate_gain_curve_fklearn.json",
            ],
            "note": (
                "Frozen fixture from the Apache-2.0 fklearn package: "
                "3,000 randomized rows, a continuous and a binary "
                "treatment, an informative and an uninformative ranking "
                "without ties, steps at the top 30, 60, ..., 3,000 units "
                "on both sides. The bootstrap standard error of the area "
                "has no counterpart in fklearn and is outside this grade."
            ),
        },
    }
)

_FROZEN_PROMOTIONS.update(
    {
        "icp": {
            "status": "bit-exact",
            "reference": "InvariantCausalPrediction::ICP(test = 'normal', "
            "selection = 'all')",
            "reference_versions": {
                "R": _PG_R,
                "InvariantCausalPrediction": "0.8",
            },
            "tolerance": "accepted subsets and parents exact on 32 fits; "
            "1e-9 absolute on the parents' confidence intervals (observed "
            "5e-15)",
            "sides": ["py", "R"],
            "test": [
                "tests/reference_parity/test_icp_R_parity.py",
                "tests/reference_parity/_fixtures/icp_R.json",
            ],
            "note": (
                "Frozen-R fixture: 16 designs with two to four "
                "environments at alpha 0.05 and 0.01, a quarter of them "
                "with a direct shift of the response that makes the "
                "reference reject every subset. Non-default option: the "
                "comparison is on test='normal', the reference's test "
                "(each environment against the rest). The default "
                "test='anova' is another test of the same hypothesis and "
                "accepts a different collection of subsets on 8 of the 32 "
                "fits. InvariantCausalPrediction is GPL and was run, not "
                "read."
            ),
        },
    }
)

_FROZEN_PROMOTIONS.update(
    {
        "notears": {
            "status": "aligned",
            "reference": "notears.linear.notears_linear (authors' "
            "implementation, lambda1 = 0.1, least-squares loss)",
            "reference_versions": {
                "python": "3.11.15",
                "notears": "3.0 (github.com/xunzheng/notears 4a9ab19)",
                "scipy": "1.13.1",
            },
            "tolerance": "thresholded graph exact on 16 designs (44 "
            "edges); edge weights 5e-2 absolute (observed <= 1.2e-2)",
            "sides": ["py"],
            "test": [
                "tests/reference_parity/test_notears_reference_parity.py",
                "tests/reference_parity/_fixtures/notears_reference.json",
            ],
            "note": (
                "Frozen fixture from the Apache-2.0 reference code on the "
                "standardised data sp.notears builds. The graph, every "
                "edge with its direction, equals the reference on every "
                "design. The weights are not held to 1e-6 for a reason "
                "that was located: the problem is not convex and each "
                "inner problem stops at L-BFGS-B's default tolerance, so "
                "the last digits follow the optimiser's path. The "
                "reference's own weights move by up to 1.3e-2 between "
                "scipy 1.13 and 1.17 on these designs and by less than "
                "1e-10 where the path is stable; StatsPAI against it shows "
                "the same pattern. The fixture keeps designs whose "
                "weights are at least 0.1 from the threshold. Through "
                "1.43.1 the dual update was not the published one and 4 "
                "of 12 graphs differed."
            ),
        },
    }
)


#: Promotions of newer families, one JSON file per family, so that this module
#: stops growing and parallel work does not meet in one dict literal.
PROMOTION_DIR = Path(__file__).resolve().parent / "parity_promotions"


def _load_promotion_files(target: Dict[str, Dict[str, Any]]) -> None:
    for path in sorted(PROMOTION_DIR.glob("*.json")):
        entries = json.loads(path.read_text(encoding="utf-8"))
        repeated = sorted(set(entries) & set(target))
        if repeated:
            raise ValueError(f"{path.name} repeats the promotions of {repeated}")
        target.update(entries)


_load_promotion_files(_FROZEN_PROMOTIONS)


def _add_cards(ledger: str, target: Dict[str, Dict[str, Any]]) -> None:
    """Add what the acceptance cards of new functions say to one ledger."""
    entries = acceptance.ledger_entries(acceptance.new_function_cards())[ledger]
    repeated = sorted(set(entries) & set(target))
    if repeated:
        raise ValueError(f"{repeated} have an acceptance card and a {ledger} entry")
    target.update(entries)


_add_cards("promotions", _FROZEN_PROMOTIONS)


#: Promotions whose reference is a composition of standard R / Stata commands
#: written for the fixture (``lm`` + ``predict`` + ``vcovHC``, a closed form in
#: base R, a likelihood handed to ``mlexp``), because no package ships the
#: estimator. The numbers are cross-language evidence, but "agrees with the
#: maintained package" and "agrees with our own recomputation in R" are
#: different claims, so these are marked and counted apart.
_COMPOSED_REFERENCES = frozenset(
    {
        "assimilative_causal",
        "attributable_risk",
        "bayes_arima",
        "bayes_did",
        "bayes_dml",
        "bayes_fuzzy_rd",
        "bayes_hte_iv",
        "bayes_iv",
        "bayes_method_comparison",
        "bayes_mte",
        "beveridge_nelson",
        "bjs_pretrend_joint",
        "cate_by_group",
        "cfregress",
        "charma",
        "cluster_cate",
        "cohen_kappa",
        "conformal_fair_ite",
        "conformal_ite_multidp",
        "counterfactual_policy_optimization",
        "distributional_te",
        "dml_diagnostics",
        "dnc_gnn_did",
        "focal_cate",
        "forest_policy_tree",
        "forest_support",
        "fortified_pci",
        "front_door",
        "frontdoor",
        "g_computation",
        "gw_test",
        "hal_tmle",
        "importance_sampling",
        "ipw",
        "long_term_from_short",
        "marginal_policy_effect",
        "mfvar",
        "model_average",
        "moulton",
        "npshape",
        "number_needed_to_treat",
        "orthogonal_to_bias",
        "power_cluster_rct",
        "power_logrank",
        "power_two_proportions",
        "proximal_regression",
        "proximal_surrogate_index",
        "qte_hd_panel",
        "rcar",
        "rd_distribution",
        "rd_distributional_design",
        "rd_external_validity",
        "rd_flex",
        "rd_lasso",
        "snaft",
        "spillover",
        "structural_mdp",
        "surrogate_index",
        "text_treatment_effect",
        "transport_generalize",
        "transport_weights_fn",
        "two_step_bootstrap",
    }
)


#: Why a function carries no R / Stata grade. One JSON file per work package
#: under ``scripts/parity_ceiling``, keyed by function. A known-truth grade
#: says the number is right; it does not say why nobody compared it with R
#: or Stata, and "frontier method, no sibling" was asserted for hundreds of
#: functions without anyone having looked. Each entry records what was
#: checked, so the claim can be re-run.
CEILING_DIR = Path(__file__).resolve().parent / "parity_ceiling"

#: ``kind`` -> the sentence docs/parity.md prints for it.
CEILING_KINDS: Dict[str, str] = {
    "no_reference": "no R or Stata implementation of the method was found",
    "reference_unavailable": (
        "a reference exists but could not be run on the reference machine"
    ),
    "stochastic": ("random by construction, with no deterministic core left to pin"),
    "different_estimand": (
        "the nearest reference computes a documented different quantity"
    ),
    "python_reference_only": "the only reference is another Python library",
    "not_numeric": "orchestration, protocol or simulation with no estimate of its own",
    "blocked": (
        "a reference runs and the comparison is open: a gap not yet located, "
        "or a comparison not yet built"
    ),
}

_CEILING_REQUIRED = ("kind", "reason", "checked")
_CEILING_OPTIONAL = ("nearest_reference", "evidence")


def _load_ceiling_files() -> Dict[str, Dict[str, str]]:
    """Read the ledger, refusing entries that say nothing checkable."""
    out: Dict[str, Dict[str, str]] = {}
    if not CEILING_DIR.exists():
        return out
    for path in sorted(CEILING_DIR.glob("*.json")):
        entries = json.loads(path.read_text(encoding="utf-8"))
        for fn, meta in entries.items():
            if fn in out:
                raise ValueError(f"{path.name} repeats the ledger entry of {fn!r}")
            unknown = sorted(set(meta) - set(_CEILING_REQUIRED + _CEILING_OPTIONAL))
            if unknown:
                raise ValueError(f"{path.name}[{fn!r}] has unknown fields {unknown}")
            for key in _CEILING_REQUIRED:
                if not str(meta.get(key, "")).strip():
                    raise ValueError(f"{path.name}[{fn!r}] has an empty {key!r}")
            if meta["kind"] not in CEILING_KINDS:
                raise ValueError(
                    f"{path.name}[{fn!r}] has kind {meta['kind']!r}; expected one "
                    f"of {sorted(CEILING_KINDS)}"
                )
            out[fn] = {k: str(v).strip() for k, v in meta.items()}
    return out


def _attach_ceiling(
    by_fn: Dict[str, Dict[str, Any]], registered: set
) -> Dict[str, Any]:
    """The ledger restricted to functions it can honestly describe.

    An entry for a function that has since earned a cross-language grade
    would print a reason for a gap that no longer exists, and an entry for a
    name the registry does not know describes nothing. Both are refused so
    the ledger cannot outlive what it explains.
    """
    ledger = _load_ceiling_files()
    _add_cards("ceiling", ledger)
    for fn in sorted(ledger):
        if registered and fn not in registered:
            raise ValueError(f"parity_ceiling names {fn!r}, which is not registered")
        status = by_fn.get(fn, {}).get("status", "unverified")
        if status in CROSS_LANGUAGE_STATUSES:
            raise ValueError(
                f"parity_ceiling explains why {fn!r} has no R / Stata grade, but "
                f"it is graded {status}. Drop the ledger entry."
            )
    return {fn: ledger[fn] for fn in sorted(ledger)}


# --------------------------------------------------------------------------- #
#  Residual ledger: every comparison looser than 1e-6, and why
# --------------------------------------------------------------------------- #
RESIDUAL_DIR = REPO_ROOT / "scripts" / "parity_residuals"
RESIDUAL_TARGET = 1e-6
RESIDUAL_KINDS = {
    "within": "every deterministic number agrees to 1e-6 relative",
    "convention": (
        "the programs define the quantity differently, and an argument of "
        "ours gives the reference's definition to 1e-6"
    ),
    "reference_numerics": (
        "the gap is the reference's own numerics (early stopping, rounding, "
        "a numerical derivative, a defect), shown by a test"
    ),
    "stochastic": (
        "a sampling method: its deterministic parts agree, the draws cannot"
    ),
}
_RESIDUAL_REQUIRED = ("kind", "worst", "reason", "evidence")
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?e-?\d+|0\.\d+)")


def _test_ids(path: Path) -> set:
    """The ids pytest knows in a file, ``Class::test`` for methods."""
    out = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            out.add(node.name)
        elif isinstance(node, ast.ClassDef):
            out |= {
                f"{node.name}::{item.name}"
                for item in node.body
                if isinstance(item, ast.FunctionDef)
            }
    return out


def _load_residual_files() -> Dict[str, Dict[str, Any]]:
    """Read the ledger, refusing entries that show nothing.

    ``*_options.json`` files describe single options of a function and are
    read by the validation-scope tests, not here.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(RESIDUAL_DIR.glob("*.json")):
        if path.name.endswith("_options.json"):
            continue
        for fn, meta in json.loads(path.read_text(encoding="utf-8")).items():
            where = f"{path.name}[{fn!r}]"
            if fn in out:
                raise ValueError(f"{where} repeats an entry of the residual ledger")
            unknown = sorted(set(meta) - set(_RESIDUAL_REQUIRED + ("switch",)))
            if unknown:
                raise ValueError(f"{where} has unknown fields {unknown}")
            if meta.get("kind") not in RESIDUAL_KINDS:
                raise ValueError(f"{where} has kind {meta.get('kind')!r}")
            for key in ("reason", "evidence"):
                if not str(meta.get(key, "")).strip():
                    raise ValueError(f"{where} has an empty {key!r}")
            worst = meta.get("worst")
            if meta["kind"] == "within" and worst is not None:
                if not 0 <= float(worst) <= RESIDUAL_TARGET:
                    raise ValueError(f"{where} is 'within' with worst={worst}")
            if meta["kind"] == "convention" and not meta.get("switch"):
                raise ValueError(f"{where} names no switch to the reference")
            _check_evidence(where, str(meta["evidence"]))
            out[fn] = meta
    return out


def _attach_residuals(by_fn: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The ledger, refusing entries for functions with no comparison."""
    ledger = _load_residual_files()
    _add_cards("residuals", ledger)
    for fn in sorted(ledger):
        if by_fn.get(fn, {}).get("status") not in CROSS_LANGUAGE_STATUSES:
            raise ValueError(f"parity_residuals names {fn!r}, which is not compared")
    return {fn: ledger[fn] for fn in sorted(ledger)}


def _stated_slack(tolerance: str) -> Optional[float]:
    """The loosest number a tolerance text mentions, None when it has none."""
    values = [float(x) for x in _NUMBER.findall(tolerance)]
    return max(values) if values else None


def residual_gaps(index: Dict[str, Any]) -> List[str]:
    """Cross-language comparisons above 1e-6 that the ledger does not explain.

    Read off the tolerance text, so a comparison that states no number, or
    any number above the target, needs an entry. Seed-replicated (T3)
    comparisons are judged by their own equivalence margin.
    """
    ledger = index.get("residuals", {})
    gaps = []
    for rec in index["records"]:
        if rec["status"] not in CROSS_LANGUAGE_STATUSES:
            continue
        if rec.get("evidence_grade") == "T3" or rec["function"] in ledger:
            continue
        slack = _stated_slack(rec["tolerance"])
        if slack is None or slack > RESIDUAL_TARGET * 1.0001:
            gaps.append(rec["function"])
    return sorted(gaps)


# --------------------------------------------------------------------------- #
#  Second-side ledger: compared with one of R / Stata, what of the other?
# --------------------------------------------------------------------------- #
SECOND_SIDE_DIR = REPO_ROOT / "scripts" / "parity_second_side"
SECOND_SIDE_STATUSES = {
    "compared": "the second program gives the same numbers",
    "convention": (
        "the second program defines the quantity differently, and an argument "
        "of ours gives its number"
    ),
    "reference_numerics": (
        "the gap is the second program's own numerics, shown by a test"
    ),
    "stochastic": ("a sampling method: seed distributions agree, the draws cannot"),
    "alias": "a thin alias, covered by the entry of the function it calls",
    "not_comparable": "a command exists, but reports no comparable number",
    "no_reference": "the second program has no implementation we could find",
}
#: The statuses that add a program to a record's ``sides``.
_SECOND_SIDE_RUN = ("compared", "convention", "reference_numerics", "stochastic")
_SECOND_SIDE_SIDES = ("R", "Stata", "R and Stata")
_SECOND_SIDE_FIELDS = {
    "side",
    "status",
    "reference",
    "worst",
    "compares",
    "reason",
    "evidence",
    "switch",
    "searched",
}


def _check_evidence(where: str, evidence: str) -> List[str]:
    """The test files behind ``evidence``, refusing ids pytest cannot select."""
    files: List[str] = []
    for part in evidence.split(";"):
        test, _, name = part.strip().partition("::")
        source = REPO_ROOT / test
        if not source.is_file():
            raise ValueError(f"{where}: no evidence file {test!r}")
        name = name.partition("[")[0].strip()
        if name and name not in _test_ids(source):
            raise ValueError(f"{where}: {test} has no {name!r}")
        if test not in files:
            files.append(test)
    return files


def _load_second_side_files() -> Dict[str, Dict[str, Any]]:
    """Read the ledger, refusing entries that show nothing."""
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(SECOND_SIDE_DIR.glob("*.json")):
        for fn, meta in json.loads(path.read_text(encoding="utf-8")).items():
            where = f"{path.name}[{fn!r}]"
            if fn in out:
                raise ValueError(f"{where} repeats an entry of the second-side ledger")
            unknown = sorted(set(meta) - _SECOND_SIDE_FIELDS)
            if unknown:
                raise ValueError(f"{where} has unknown fields {unknown}")
            status = meta.get("status")
            if status not in SECOND_SIDE_STATUSES:
                raise ValueError(f"{where} has status {status!r}")
            if meta.get("side") not in _SECOND_SIDE_SIDES:
                raise ValueError(f"{where} has side {meta.get('side')!r}")
            needs = {
                "compared": ("reference", "evidence"),
                "convention": ("reference", "evidence", "reason", "switch"),
                "reference_numerics": ("reference", "evidence", "reason"),
                "stochastic": ("reference", "evidence", "reason"),
                "alias": ("reference",),
                "not_comparable": ("reason",),
                "no_reference": ("reason", "searched"),
            }[status]
            for key in needs:
                if not str(meta.get(key) or "").strip():
                    raise ValueError(f"{where} has an empty {key!r}")
            if status == "convention" and "=" not in str(meta["switch"]):
                raise ValueError(f"{where} names no argument in 'switch'")
            worst = meta.get("worst")
            if status == "compared" and worst is not None:
                if not 0 <= float(worst) <= RESIDUAL_TARGET:
                    raise ValueError(f"{where} is 'compared' with worst={worst}")
            if meta.get("evidence"):
                _check_evidence(where, str(meta["evidence"]))
            out[fn] = meta
    return out


def _attach_second_side(by_fn: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The ledger; a program that was run joins the record's ``sides``."""
    ledger = _load_second_side_files()
    _add_cards("second_side", ledger)
    for fn in sorted(ledger):
        meta, rec = ledger[fn], by_fn.get(fn, {})
        if rec.get("status") not in CROSS_LANGUAGE_STATUSES:
            raise ValueError(f"parity_second_side names {fn!r}, which is not compared")
        if meta["status"] == "alias" and meta["reference"] not in by_fn:
            raise ValueError(f"parity_second_side: {fn!r} aliases an unknown function")
        if meta["status"] not in _SECOND_SIDE_RUN:
            continue
        sides = rec.setdefault("sides", ["py"])
        for side in ("R", "Stata"):
            if side in meta["side"].split(" and ") and side not in sides:
                rec["sides"] = sides = [*sides, side]
        known = set(rec.get("test", [])) | set(rec.get("additional_tests", []))
        files = _check_evidence(fn, str(meta["evidence"]))
        extra = [t for t in files if t not in known]
        if extra:
            rec["additional_tests"] = [*rec.get("additional_tests", []), *extra]
    return {fn: ledger[fn] for fn in sorted(ledger)}


def second_side_gaps(index: Dict[str, Any]) -> List[str]:
    """Estimators compared with one of R / Stata and silent on the other."""
    from statspai.parity import _stratum

    ledger = index.get("second_side", {})
    return sorted(
        rec["function"]
        for rec in index["records"]
        if rec["status"] in CROSS_LANGUAGE_STATUSES
        and _stratum(rec["function"]) == "estimator"
        and not {"R", "Stata"} <= set(rec.get("sides") or ())
        and rec["function"] not in ledger
    )


def ceiling_gaps(index: Dict[str, Any]) -> List[str]:
    """Estimator callables with neither a cross-language grade nor a reason."""
    import inspect

    import statspai as sp
    from statspai import registry as R

    statuses = {r["function"]: r.get("status") for r in index.get("records", [])}
    ledger = index.get("no_cross_language", {})
    gaps: List[str] = []
    for name in sp.list_functions():
        spec = R._REGISTRY.get(name)
        if inspect.isclass(getattr(sp, name, None)):
            continue
        if (
            spec is not None and spec.category in INFRASTRUCTURE_CATEGORIES
        ) or name in NON_NUMERIC_CALLABLES:
            continue
        if statuses.get(name, "unverified") in CROSS_LANGUAGE_STATUSES:
            continue
        if name not in ledger:
            gaps.append(name)
    return sorted(gaps)


#: Reasons that promise a comparison instead of ruling one out.
_OPEN_KINDS = ("blocked", "reference_unavailable")
CATALOGUE_SNAPSHOT = REPO_ROOT / "scripts" / "parity_catalogue" / "seen.json"


def claim_basis(index: Dict[str, Any]) -> Dict[str, Any]:
    """What the sentence of ``sp.parity_summary()["claim"]`` rests on: the day
    the catalogues were last searched, and every entry still open."""
    ledger = index.get("no_cross_language", {})
    waiting = [fn for fn, meta in ledger.items() if meta.get("kind") in _OPEN_KINDS]
    gaps = [*residual_gaps(index), *second_side_gaps(index), *ceiling_gaps(index)]
    seen = json.loads(CATALOGUE_SNAPSHOT.read_text(encoding="utf-8"))
    return {"searched_on": seen["searched_on"], "open": sorted({*gaps, *waiting})}


# --------------------------------------------------------------------------- #
#  Source parsers
# --------------------------------------------------------------------------- #


def _posix(path) -> str:
    """Sort key that orders paths the same on every platform.

    ``WindowsPath`` compares case-insensitively, so ``sorted(paths)`` put
    ``test_timeseries_parity.py`` before ``test_timeseries_R_parity.py`` on
    Windows and after it elsewhere, and the generated file differed.
    """
    return path.as_posix()


def _load_compare_module() -> Any:
    """Import ``tests/r_parity/compare.py`` to reuse its registered tolerances."""
    compare = R_PARITY / "compare.py"
    spec = importlib.util.spec_from_file_location("statspai_parity_compare", compare)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot import {compare}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parse_readme_modules() -> Dict[str, Dict[str, str]]:
    """Parse the module table → ``module_number -> {label, py_api, reference}``.

    The README rows look like::

        | 03 | HDFE 2-way FE | `sp.fast.feols` | `fixest::feols` |
    """
    readme = R_PARITY / "README.md"
    out: Dict[str, Dict[str, str]] = {}
    for line in readme.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        number, label, py_api, reference = parts[:4]
        out[number.zfill(2)] = {
            "label": _strip_md(label),
            "py_api": _strip_md(py_api),
            "reference": _strip_md(reference),
        }
    return out


def _parse_renv_versions() -> Dict[str, str]:
    """Map R package name -> pinned version from ``renv.lock``."""
    lock = R_PARITY / "renv.lock"
    if not lock.exists():
        return {}
    try:
        payload = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    pkgs = payload.get("Packages", {})
    return {
        name: str(meta.get("Version", ""))
        for name, meta in pkgs.items()
        if isinstance(meta, dict)
    }


def _strip_md(text: str) -> str:
    return text.replace("`", "").replace("\\", "").strip()


def _leaf_functions(py_api: str) -> List[str]:
    """Extract every leaf ``sp.*`` function name referenced in a call string."""
    names: List[str] = []
    for match in _SP_LEAF_RE.findall(py_api):
        leaf = match.split(".")[-1]
        if leaf and leaf not in names:
            names.append(leaf)
    return names


def _subnamespace_credit(py_api: str, leaf: str) -> Tuple[List[str], List[str]]:
    """Notes and tests that justify crediting ``leaf`` from a dotted call.

    ``_leaf_functions`` credits ``sp.fast.feols`` to the registered name
    ``feols``. That is only right when ``sp.feols`` *is* ``sp.fast.feols``;
    when the top-level name is a different object the module never ran it,
    and the credit needs a measured proof in
    ``_parity_taxonomy.SUBNAMESPACE_LEAF_PROOFS``. Without one the build
    fails instead of attaching the evidence silently.
    """
    import statspai as sp

    for match in _SP_LEAF_RE.findall(py_api):
        if "." not in match or match.split(".")[-1] != leaf:
            continue
        obj: Any = sp
        for part in match.split("."):
            obj = getattr(obj, part, None)

        # Compare beneath the sp.* frame-input wrapper: a lazily exported
        # name is wrapped when first resolved, so whichever path is read
        # first can still hold the bare function.
        from statspai._frame_input import bare

        if obj is not None and bare(getattr(sp, leaf, None)) is bare(obj):
            continue
        proof = SUBNAMESPACE_LEAF_PROOFS.get(f"sp.{match}")
        if proof is None or proof.alias != leaf:
            raise ValueError(
                f"sp.{match} is credited to the registered name {leaf!r}, but "
                f"sp.{leaf} is a different object that the module never ran. "
                "Measure the two on the module bytes and add the proof to "
                "_parity_taxonomy.SUBNAMESPACE_LEAF_PROOFS, or stop crediting it."
            )
        return [proof.evidence_note(), proof.note], [ALIAS_PROOF_TEST]
    return [], []


def _reference_packages(reference: str) -> List[str]:
    """Pull the R package names (token before ``::``) out of a reference cell."""
    return re.findall(r"([A-Za-z][A-Za-z0-9.]*)::", reference)


# --------------------------------------------------------------------------- #
#  Per-module result joining
# --------------------------------------------------------------------------- #
def _max_attr(rows: List[Any], attr: str) -> Optional[float]:
    """Worst-case value of ``attr`` over ``rows`` (compare.RowDiff objects)."""
    vals = [
        v
        for d in rows
        if (v := getattr(d, attr, None)) is not None and math.isfinite(v)
    ]
    return max(vals) if vals else None


def _headline_attrs(metric: str) -> Tuple[str, str, str]:
    """Map a HEADLINE ``metric`` to (R-attr, Stata-attr, TOLERANCES key)."""
    if metric == "abs_est":
        return "abs_est", "abs_est_st", "abs_est"
    if metric == "rel_se":
        return "rel_se", "rel_se_st", "rel_se"
    return "rel_est", "rel_est_st", "rel_est"


def _module_provenance(module_id: str) -> Dict[str, Any]:
    """Read the R-side provenance block (versions, platform) for a module."""
    path = R_PARITY / "results" / f"{module_id}_R.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload.get("provenance", {}) if isinstance(payload, dict) else {}


# --------------------------------------------------------------------------- #
#  Index assembly
# --------------------------------------------------------------------------- #
def build_track_a_records(
    compare: Any,
    renv: Dict[str, str],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    """Build one parity record per (function, Track A module).

    The headline statistic, metric, and pass verdict are taken from the
    project's own ``compare.HEADLINE`` / ``compare.collect`` /
    ``compare.TOLERANCES`` — the exact selection the JSS Appendix B
    reports — so the index never claims a tighter grade than the
    committed comparison actually supports.
    """
    modules = _parse_readme_modules()
    records: List[Dict[str, Any]] = []

    for module_num, meta in modules.items():
        py_json = sorted((R_PARITY / "results").glob(f"{module_num}_*_py.json"))
        if not py_json:
            continue
        module_id = py_json[0].stem[: -len("_py")]

        diffs = compare.collect(module_id)
        if not diffs:
            continue
        stata_present = any(getattr(d, "Stata_est", None) is not None for d in diffs)
        sides = ["py", "R"] + (["Stata"] if stata_present else [])

        hspec = compare.HEADLINE.get(module_id, {})
        metric = hspec.get("metric", "rel_est")
        filt = hspec.get("headline_filter")
        hrows = [d for d in diffs if filt(d)] if filt else list(diffs)
        if not hrows:
            hrows = list(diffs)

        est_attr, st_attr, tol_key = _headline_attrs(metric)
        tol = compare.TOLERANCES.get(module_id, {})
        tol_val = tol.get(tol_key)
        tier = compare.tolerance_tier(module_id)

        rel_vs_R = _max_attr(hrows, est_attr)
        rel_vs_St = _max_attr(hrows, st_attr)

        # Guard: the committed golden must satisfy its own registered
        # tolerance at the headline. If it does not, fail loud (CLAUDE.md
        # §7) rather than ship an over-claimed grade.
        def _ok(v: Optional[float]) -> bool:
            return v is None or tol_val is None or v <= tol_val * (1 + 1e-9)

        # A module may carry a *registered* Stata-side convention gap, where
        # the third language disagrees for a documented, located reason while
        # py<->R stays inside budget. compare.py::STATA_HEADLINE_GAP_EXCEPTIONS
        # is where that is declared, with the evidence. Such a module is not
        # over-claiming: it demotes to `aligned` (never `bit-exact`) and the
        # gap is recorded in its note rather than warned away, but it is not a
        # budget violation of the py<->R contract the tolerance governs.
        stata_gap_documented = module_id in compare.STATA_HEADLINE_GAP_EXCEPTIONS
        r_passes = _ok(rel_vs_R)
        stata_passes = _ok(rel_vs_St)
        passes = r_passes and stata_passes
        if not passes and not (r_passes and stata_gap_documented):
            worst = max(v for v in (rel_vs_R, rel_vs_St) if v is not None)
            warnings.append(
                f"{module_id}: headline {metric}={worst:.3g} "
                f"exceeds registered {tol_key}<={tol_val:g}"
            )

        status = "bit-exact" if (tier == "machine" and passes) else "aligned"

        provenance = _module_provenance(module_id)
        ref_pkgs = _reference_packages(meta["reference"])
        ref_versions: Dict[str, str] = {}
        r_version = provenance.get("r_version", "")
        if r_version:
            ref_versions["R"] = r_version
        for pkg in ref_pkgs:
            if pkg in renv:
                ref_versions[pkg] = renv[pkg]

        tests = [f"tests/r_parity/{module_id}.py", f"tests/r_parity/{module_id}.R"]
        if stata_present:
            tests.append(f"tests/stata_parity/{module_id}.do")

        tol_str = ", ".join(
            f"{k}<={v:g}" for k, v in tol.items() if isinstance(v, (int, float))
        )

        for fn in _leaf_functions(meta["py_api"]):
            leaf_notes, leaf_tests = _subnamespace_credit(meta["py_api"], fn)
            records.append(
                {
                    "function": fn,
                    "status": status,
                    "source": "track_a",
                    "module_id": module_id,
                    "label": meta["label"],
                    "reference": meta["reference"],
                    "reference_versions": ref_versions,
                    "python_call": meta["py_api"],
                    # What the StatsPAI side of the module executes; checked
                    # against a call trace (test_parity_implementation_provenance).
                    "implementation": compare.implementation_kind(module_id),
                    # T2 same-byte parity, T3 seed-replicated stochastic
                    # equivalence, or T4 documented reference disagreement.
                    "evidence_grade": compare.evidence_grade(module_id),
                    "tolerance": tol_str,
                    "tier": tier,
                    "sides": sides,
                    "headline": {
                        "statistic": [d.statistic for d in hrows],
                        "metric": metric,
                        "tolerance": tol_val,
                        "rel_vs_R": rel_vs_R,
                        "rel_vs_Stata": rel_vs_St,
                    },
                    "point_estimate_rel": {
                        "R": _max_attr(hrows, "rel_est"),
                        "Stata": _max_attr(hrows, "rel_est_st"),
                    },
                    "se_rel": {
                        "R": _max_attr(hrows, "rel_se"),
                        "Stata": _max_attr(hrows, "rel_se_st"),
                    },
                    "test": tests + leaf_tests,
                    "last_verified": r_version,
                    "notes": leaf_notes,
                }
            )
    return records


def _registered_functions() -> set:
    """Public surface via ``sp.list_functions()``; empty set if unimportable."""
    try:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        import statspai as sp

        return set(sp.list_functions())
    except Exception:  # pragma: no cover - keep generator usable off-tree
        return set()


def _scan_test_calls(directory: Path) -> Dict[str, List[str]]:
    """Map ``leaf_function -> sorted [test file relpaths]`` for a test dir."""
    out: Dict[str, List[str]] = {}
    if not directory.exists():
        return out
    for path in sorted(directory.glob("test_*.py"), key=_posix):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        leaves = {m.split(".")[-1] for m in _SP_CALL_RE.findall(text)}
        for leaf in leaves:
            if leaf and not leaf.startswith("_") and leaf not in _NON_ESTIMATOR_LEAVES:
                out.setdefault(leaf, []).append(rel)
    return out


def build_reference_parity_records() -> List[Dict[str, Any]]:
    """Deterministic-DGP / closed-form recovery tests -> analytical-only.

    A safe floor: these recover a known truth within a tolerance but carry no
    cross-package reference, so the honest grade is ``analytical-only``.
    Functions that ALSO have a frozen cross-package reference get promoted in
    :data:`_FROZEN_PROMOTIONS` (merged separately, strongest grade wins).
    """
    records: List[Dict[str, Any]] = []
    for fn, tests in _scan_test_calls(REFERENCE_PARITY).items():
        records.append(
            {
                "function": fn,
                "status": "analytical-only",
                "source": "reference_parity",
                "reference": "",
                "reference_versions": {},
                "tolerance": "",
                "sides": ["py"],
                "test": tests,
                "notes": [
                    "Recovers a known population parameter / closed-form identity "
                    "on a deterministic DGP within tolerance; no cross-package "
                    "reference. See tests/reference_parity/REFERENCES.md."
                ],
            }
        )
    return records


def build_external_parity_records() -> List[Dict[str, Any]]:
    """Published-paper-number replication tests -> external-replication."""
    records: List[Dict[str, Any]] = []
    for fn, tests in _scan_test_calls(EXTERNAL_PARITY).items():
        records.append(
            {
                "function": fn,
                "status": "external-replication",
                "source": "external_parity",
                "reference": (
                    "published reference values "
                    "(tests/external_parity/PUBLISHED_REFERENCE_VALUES.md)"
                ),
                "reference_versions": {},
                "tolerance": "",
                "sides": ["py"],
                "test": tests,
                "notes": [
                    "Reproduces published-paper numbers on a calibrated replica. "
                    "See tests/external_parity/PUBLISHED_REFERENCE_VALUES.md."
                ],
            }
        )
    return records


def build_dispatcher_alias_records(
    track_a: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Credit aliases that reach a Track A module's estimator core.

    The alias table lives in ``statspai._parity_taxonomy`` and every entry
    names the pytest that proves the equivalence on the module's committed
    bytes. This function used to justify the credit by pointing at the
    registry's ``validation_status`` while the registry justified that
    status with its own copy of this table -- a circular citation with no
    artifact behind it (CLAUDE.md §10). The credit is now transitive from a
    measurement instead.
    """
    by_key = {(r["function"], r["module_id"]): r for r in track_a}
    records: List[Dict[str, Any]] = []
    for alias, proof in TRACK_A_ALIASES.items():
        base = None
        for module in proof.module.split(" + "):
            base = by_key.get((proof.canonical, module))
            if base is not None:
                break
        if base is None:
            continue
        rec = dict(base)
        rec["function"] = alias
        rec["source"] = "track_a_alias"
        # The base record may carry the sub-namespace proof of *its own*
        # leaf name (sp.feols is a pyfixest delegate); that note describes
        # the base, not this alias, so it is not inherited.
        leaf_only = {
            n
            for leaf_proof in SUBNAMESPACE_LEAF_PROOFS.values()
            for n in (leaf_proof.evidence_note(), leaf_proof.note)
        }
        notes = [n for n in base.get("notes", []) if n not in leaf_only]
        notes.append(proof.evidence_note())
        if proof.note:
            notes.append(proof.note)
        rec["notes"] = notes
        tests = list(base.get("test", []) or [])
        if ALIAS_PROOF_TEST not in tests:
            tests.append(ALIAS_PROOF_TEST)
        rec["test"] = tests
        records.append(rec)
    return records


# A test counts as touching an external reference if it loads a committed
# fixture (written by an R / Stata generator) or calls R itself.
_EXTERNAL_EVIDENCE = re.compile(
    r"_fixtures|_FIX\b|Rscript|rpy2|_R\.json|_Stata\.json|_stata\.json"
    r"|backend\s*=\s*[\"']r[\"']"
)


def _check_external_evidence(fn: str, meta: Dict[str, Any]) -> None:
    """Refuse a cross-language grade that no test backs.

    Through 1.27.0, 32 promotions were graded bit-exact against R or Stata
    on tests of closed-form identities that never consulted either -- several
    with a ``reference_versions`` naming an R build nothing had run, one
    asserting in its docstring that an R package "implements the identical
    closed form" in place of comparing against it. Cross-language evidence
    has to be evidence: at least one listed test must load a reference
    fixture or call R, or the entry must say where its embedded constants
    came from in ``provenance`` (the live-captured Stata values behind
    ``did_2x2`` / ``ddd``). Anything else belongs in ``analytical-only``,
    which the reference_parity scan already assigns without an entry here.
    """
    if "sides" not in meta:
        raise ValueError(
            f"_FROZEN_PROMOTIONS[{fn!r}] has no 'sides'. It used to default to "
            "['py', 'R'], which let an entry claim an R comparison by omission."
        )
    if not set(meta["sides"]) & {"R", "Stata"} or meta.get("provenance"):
        return
    for rel in meta["test"]:
        path = REPO_ROOT / rel
        if path.exists() and _EXTERNAL_EVIDENCE.search(
            path.read_text(encoding="utf-8")
        ):
            return
    raise ValueError(
        f"_FROZEN_PROMOTIONS[{fn!r}] claims sides {meta['sides']} but none of "
        f"{meta['test']} loads a reference fixture or calls R, and it records no "
        "'provenance' for embedded constants. Build a real comparison or drop the "
        "entry (the function then keeps its analytical-only grade)."
    )


def build_frozen_promotion_records() -> List[Dict[str, Any]]:
    """Curated frozen-reference bit-exact promotions (see _FROZEN_PROMOTIONS)."""
    records: List[Dict[str, Any]] = []
    for fn, meta in _FROZEN_PROMOTIONS.items():
        _check_external_evidence(fn, meta)
        records.append(
            {
                "function": fn,
                "status": meta["status"],
                "source": "reference_parity_frozen",
                "reference": meta["reference"],
                "reference_versions": meta.get("reference_versions", {}),
                "tolerance": meta["tolerance"],
                "sides": meta["sides"],
                "test": meta["test"],
                "notes": [meta["note"]],
            }
        )
        if fn in _COMPOSED_REFERENCES:
            records[-1]["reference_kind"] = "composed"
        if meta.get("evidence_grade"):
            # A promotion whose comparison is not strict parity (T3 / T4)
            # says so here; without it the registry derives T2 from the
            # status and prints "Cross-language parity" for it.
            records[-1]["evidence_grade"] = meta["evidence_grade"]
    return records


_GRADE_RANK = {
    "bit-exact": 0,
    "aligned": 1,
    "external-replication": 2,
    "analytical-only": 3,
    "unverified": 4,
}


def build_index() -> Tuple[Dict[str, Any], List[str]]:
    compare = _load_compare_module()
    renv = _parse_renv_versions()
    warnings: List[str] = []
    track_a = build_track_a_records(compare, renv, warnings)
    aliases = build_dispatcher_alias_records(track_a)
    reference = build_reference_parity_records()
    external = build_external_parity_records()
    frozen = build_frozen_promotion_records()

    grade_rank = _GRADE_RANK
    # Merge order matters only for tie context; grade rank decides the winner.
    all_records = track_a + aliases + frozen + external + reference
    # A parity test calls `sp.describe_function` to check metadata and
    # `sp.bibtex` to resolve a citation; neither compares a number, so the
    # call-site scan that builds `reference` would otherwise hand them the
    # grade of whatever estimator the test was really about -- `sp.bibtex`
    # was being published as `external-replication`. Filtering here rather
    # than only in the registry keeps docs/parity.md from printing a claim
    # the registry itself refuses to make.
    all_records = [
        rec for rec in all_records if rec["function"] not in _NON_ESTIMATOR_LEAVES
    ]

    by_fn: Dict[str, Dict[str, Any]] = {}
    extra_modules: Dict[str, List[str]] = {}
    # Every distinct ``sp.*`` call string a dispatcher was certified under,
    # so the variant-specificity note can enumerate them instead of naming
    # only whichever module happened to win the grade tie-break.
    extra_calls: Dict[str, List[str]] = {}
    sources: Dict[str, List[str]] = {}
    all_tests: Dict[str, List[str]] = {}
    for rec in all_records:
        fn = rec["function"]
        sources.setdefault(fn, [])
        if rec["source"] not in sources[fn]:
            sources[fn].append(rec["source"])
        all_tests.setdefault(fn, [])
        for t in rec.get("test", []):
            if t not in all_tests[fn]:
                all_tests[fn].append(t)
        if rec.get("module_id"):
            extra_modules.setdefault(fn, []).append(rec["module_id"])
            call = rec.get("python_call")
            if call:
                extra_calls.setdefault(fn, [])
                if call not in extra_calls[fn]:
                    extra_calls[fn].append(call)
        cur = by_fn.get(fn)
        if cur is None or grade_rank[rec["status"]] < grade_rank[cur["status"]]:
            by_fn[fn] = rec

    for fn, rec in by_fn.items():
        mods = sorted(set(extra_modules.get(fn, [])))
        if len(mods) > 1:
            rec["also_in_modules"] = [m for m in mods if m != rec.get("module_id")]
        other_sources = [s for s in sources.get(fn, []) if s != rec["source"]]
        if other_sources:
            rec["also_verified_by"] = other_sources
        # Record every test that touches this function, not just the winner's.
        winner_tests = set(rec.get("test", []))
        extra_tests = [t for t in all_tests.get(fn, []) if t not in winner_tests]
        if extra_tests:
            rec["additional_tests"] = extra_tests
        # Variant-specificity honesty note for family dispatchers.
        if fn in _DISPATCHERS and rec["status"] in {"bit-exact", "aligned"}:
            calls = extra_calls.get(fn) or [rec.get("python_call", "") or fn]
            certified = ", ".join(sorted(calls))
            note = (
                f"Grade is variant-specific: certified for the tested "
                f"{'calls' if len(calls) > 1 else 'call'} "
                f"({certified}); other {fn}() methods/variants may differ."
            )
            if note not in rec.get("notes", []):
                rec.setdefault("notes", []).append(note)
        # Curated factor-level notes: where an estimator splits into a
        # pinnable closed-form operator and an unpinnable stochastic
        # component, the headline grade alone under-describes the
        # evidence. Copied verbatim from the asserting test.
        for note in _FACTOR_NOTES.get(fn, ()):
            if note not in rec.get("notes", []):
                rec.setdefault("notes", []).append(note)

    # Keep only records for registered public functions. Anything dropped is
    # either scan noise (dataset loaders) or a tested-but-unregistered function
    # (a real registry gap worth flagging) — surface the latter as a warning.
    registered = _registered_functions()
    if registered:
        dropped = sorted(fn for fn in by_fn if fn not in registered)
        for fn in dropped:
            warnings.append(
                f"tested function not registered (invisible to sp.list_functions): {fn}"
            )
        by_fn = {fn: rec for fn, rec in by_fn.items() if fn in registered}

    second_side = _attach_second_side(by_fn)
    index = {
        "schema_version": 1,
        "generator": "scripts/build_parity_index.py",
        "taxonomy": [
            "bit-exact",
            "aligned",
            "analytical-only",
            "external-replication",
            "unverified",
        ],
        "records": sorted(by_fn.values(), key=lambda r: r["function"]),
        "no_cross_language": _attach_ceiling(by_fn, registered),
        "residuals": _attach_residuals(by_fn),
        "second_side": second_side,
    }
    index["claim"] = claim_basis(index)
    return index, warnings


# --------------------------------------------------------------------------- #
#  Public markdown matrix (docs/parity.md)
# --------------------------------------------------------------------------- #
def _fmt_rel(x: Optional[float]) -> str:
    if x is None:
        return "—"
    if x == 0:
        return "0"
    return f"{x:.1e}"


def _fmt_versions(versions: Dict[str, str]) -> str:
    parts: List[str] = []
    for pkg, ver in versions.items():
        if pkg == "R":
            m = re.search(r"\d+\.\d+\.\d+", ver)
            parts.append(f"R {m.group(0)}" if m else "R")
        else:
            parts.append(f"{pkg} {ver}")
    return "; ".join(parts) if parts else "—"


def _primary_test_link(rec: Dict[str, Any]) -> str:
    tests = rec.get("test", [])
    if not tests:
        return "—"
    rel = tests[0]
    name = rel.split("/")[-1]
    extra = f" (+{len(tests) - 1})" if len(tests) > 1 else ""
    return f"[`{name}`](../{rel}){extra}"


def _denominators(index: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    """Split the registered surface into parity-applicable strata.

    A single ``verified / total`` fraction over every registered symbol is
    not a meaningful coverage metric: roughly a quarter of the surface is
    result and exception classes, and another sixth is infrastructure. Both
    are counted here so the honest fraction is visible without anyone having
    to recompute it, and so the paper and the docs quote the same split.
    """
    import inspect

    import statspai as sp
    from statspai import registry as R

    infra_categories = INFRASTRUCTURE_CATEGORIES
    statuses = {
        rec["function"]: rec.get("status", "unverified")
        for rec in index.get("records", [])
    }
    buckets = {
        k: {"cross": 0, "verified": 0, "total": 0}
        for k in ("estimator", "infra", "classes", "all")
    }
    for name in sp.list_functions():
        spec = R._REGISTRY.get(name)
        status = statuses.get(name, "unverified")
        obj = getattr(sp, name, None)
        if inspect.isclass(obj):
            key = "classes"
        elif (
            spec is not None and spec.category in infra_categories
        ) or name in NON_NUMERIC_CALLABLES:
            key = "infra"
        else:
            key = "estimator"
        for target in (key, "all"):
            buckets[target]["total"] += 1
            if status != "unverified":
                buckets[target]["verified"] += 1
            if status in CROSS_LANGUAGE_STATUSES:
                buckets[target]["cross"] += 1
    return buckets


def _family_coverage(
    index: Dict[str, Any],
) -> List[Tuple[str, Dict[str, int]]]:
    """Per-registry-category coverage over estimator callables only.

    Result classes and infrastructure are excluded for the same reason they
    are excluded from the honest denominators above: they cannot carry a
    parity grade, so counting them would make every family look worse than
    it is. Sorted by size so the largest gaps read first.
    """
    import inspect

    import statspai as sp
    from statspai import registry as R

    infra_categories = INFRASTRUCTURE_CATEGORIES
    # Iterate the *registered* surface, not the index records: the index
    # holds only functions that carry evidence, so keying off it would make
    # every family's denominator equal its numerator and report 100%
    # coverage everywhere.
    statuses = {
        rec["function"]: rec.get("status", "unverified")
        for rec in index.get("records", [])
    }
    families: Dict[str, Dict[str, int]] = {}
    for name in sp.list_functions():
        spec = R._REGISTRY.get(name)
        if spec is None or spec.category in infra_categories:
            continue
        if name in NON_NUMERIC_CALLABLES:
            continue
        if inspect.isclass(getattr(sp, name, None)):
            continue
        bucket = families.setdefault(
            spec.category, {"cross": 0, "verified": 0, "total": 0}
        )
        bucket["total"] += 1
        status = statuses.get(name, "unverified")
        if status != "unverified":
            bucket["verified"] += 1
        if status in CROSS_LANGUAGE_STATUSES:
            bucket["cross"] += 1
    return sorted(families.items(), key=lambda kv: -kv[1]["total"])


def _claim_from_index(index: Dict[str, Any]) -> Dict[str, Any]:
    from statspai.parity import build_claim

    grade = {r["function"]: r for r in index["records"]}
    rows = [
        {
            "function": fn,
            "status": grade.get(fn, {}).get("status", "unverified"),
            "sides": grade.get(fn, {}).get("sides", ()),
        }
        for fn in _registered_functions() or list(grade)
    ]
    return build_claim(rows, index["claim"], index["no_cross_language"])


def render_parity_doc(index: Dict[str, Any], total_functions: int) -> str:
    records = index["records"]
    by_status: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_status.setdefault(rec["status"], []).append(rec)
    counts = {k: len(v) for k, v in by_status.items()}
    verified = sum(
        counts.get(g, 0)
        for g in ("bit-exact", "aligned", "analytical-only", "external-replication")
    )
    unverified = total_functions - verified

    out: List[str] = []
    w = out.append
    w("# Cross-language parity matrix")
    w("")
    w(
        "> **Auto-generated — do not hand-edit.** Regenerate with "
        "`python scripts/build_parity_index.py`. Every row traces to a "
        "committed test artifact; nothing here is asserted from memory."
    )
    w("")
    w(
        "StatsPAI's promise is that every number it reports is either "
        "*aligned with an external reference implementation*, *recovered "
        "against a known truth*, or *honestly marked as neither*. This page "
        "makes that promise auditable function-by-function, and keeps the "
        "three cases apart — a method with no Stata or R sibling can reach "
        "the second and never the first, and saying so is the point. Query "
        "any function programmatically:"
    )
    w("")
    w("```python")
    w("import statspai as sp")
    w('sp.parity_status("feols")     # one function')
    w("sp.parity_matrix()            # the whole matrix")
    w("sp.parity_summary()           # honest coverage counts")
    w("```")
    w("")
    claim = _claim_from_index(index)
    if claim["holds"]:
        w("## The claim")
        w("")
        # without the version, so that a release does not change this page
        w("> " + claim["statement"].replace(f" {claim['version']} have", " have"))
        w("")
        w(
            f"{claim['limit']} `sp.parity_summary()[\"claim\"]` builds the "
            "sentence from the ledgers and returns none while an entry is open."
        )
        w("")
    w("## Taxonomy")
    w("")
    w("| grade | meaning |")
    w("| --- | --- |")
    w(
        "| `bit-exact` | matches a named R/Stata reference on identical input "
        "bytes within the strict pre-registered tolerance (headline estimate "
        "and SE relative error ≤ 1e-6; most modules land at 1e-9 to 1e-15). "
        "A numerical-tolerance grade, not IEEE bitwise equality, and a "
        "statement about the compared configuration only — see "
        "`sp.validation_scope` for which options and outputs were compared |"
    )
    w(
        "| `aligned` | matches a named reference within a documented, "
        "pre-registered looser tolerance (cross-fit / convention disagreement) |"
    )
    w(
        "| `analytical-only` | recovers a known population parameter on a "
        "deterministic DGP, or a closed-form identity (no cross-package reference) |"
    )
    w(
        "| `external-replication` | reproduces published-paper numbers on a "
        "calibrated replica |"
    )
    w(
        "| `unverified` | registered public API, no qualifying numerical-parity "
        "evidence attached yet — **the honest gap** |"
    )
    w("")
    cross = sum(counts.get(g, 0) for g in CROSS_LANGUAGE_STATUSES)
    internal = sum(counts.get(g, 0) for g in INTERNAL_EVIDENCE_STATUSES)
    denom = _denominators(index)

    w("## Coverage at a glance")
    w("")
    w(
        "Read the two evidence kinds separately. Only the first answers "
        '"does StatsPAI agree with other software"; the second answers "does '
        'StatsPAI recover the right answer", which is a different — and for '
        "methods with no Stata/R sibling, the only available — question. "
        'Summing them into one "verified" figure would let the smaller '
        "claim borrow the authority of the larger one, so this page does not "
        "print that total."
    )
    w("")
    w("| evidence kind | grade | functions |")
    w("| --- | --- | ---: |")
    w(
        f"| **Compared against an external implementation** | bit-exact | "
        f"{counts.get('bit-exact', 0)} |"
    )
    w(f"| | aligned | {counts.get('aligned', 0)} |")
    w(f"| | **subtotal** | **{cross}** |")
    composed = sum(1 for r in index["records"] if r.get("reference_kind") == "composed")
    seeded = sum(
        1
        for r in index["records"]
        if r["status"] in CROSS_LANGUAGE_STATUSES and r.get("evidence_grade") == "T3"
    )
    disputed = sum(
        1
        for r in index["records"]
        if r["status"] in CROSS_LANGUAGE_STATUSES and r.get("evidence_grade") == "T4"
    )
    w(f"| | of which the same numbers (T2) | {cross - seeded - disputed} |")
    w(f"| | of which seed-replicated equivalence (T3, see below) | {seeded} |")
    w(f"| | of which a documented disagreement with the reference (T4) | {disputed} |")
    w(f"| | of which the reference is composed (see below) | {composed} |")
    w(
        f"| **No external software reference** | analytical-only (T1) | "
        f"{counts.get('analytical-only', 0)} |"
    )
    w(
        f"| | external-replication (published numbers) | "
        f"{counts.get('external-replication', 0)} |"
    )
    w(f"| | **subtotal** | **{internal}** |")
    w(f"| No numerical evidence yet | unverified | {unverified} |")
    w("")
    w(
        "**Seed-replicated equivalence.** Two random estimators cannot return "
        "the same number, because the generators of R, Stata and NumPy differ. "
        "Those rows compare the distribution over seeds on the same data, "
        "against the equivalence margin stated in the row or its test. They "
        "are graded `aligned`, carry `evidence_grade: T3`, and are not a claim of equal output."
    )
    w("")
    w(
        "**Composed references.** For most rows the reference is a maintained "
        "R package or Stata command. Where no package ships the estimator, it "
        "is a script of standard commands (`lm`, `predict`, `vcovHC`, "
        "`mlexp`) written for the comparison. That checks our arithmetic "
        "against another language, not against another team's reading of the "
        "method, so these rows carry `reference_kind: composed` and are "
        "counted apart."
    )
    w("")
    w("### Honest denominators")
    w("")
    w(
        "The all-registered denominator understates coverage: it counts "
        "result and exception classes, which can never carry a parity grade, "
        "and infrastructure functions that render tables, draw plots, build "
        "agent schemas or load data. Infrastructure is the registry's "
        "infrastructure categories plus the plots, bundled datasets, "
        "exporters, language-model helpers and catalogue listings that live "
        "in estimator modules, listed by name with the reason in "
        "`statspai._parity_taxonomy.NON_NUMERIC_CALLABLES`. The estimator "
        "denominator is the number to drive release over release."
    )
    w("")
    w("| denominator | cross-language | any evidence | total | cross-lang share |")
    w("| --- | ---: | ---: | ---: | ---: |")
    for label, key in (
        ("estimator callables", "estimator"),
        ("infrastructure (parity N/A)", "infra"),
        ("result / exception classes", "classes"),
        ("**all registered**", "all"),
    ):
        d = denom[key]
        share = f"{d['cross'] / d['total'] * 100:.1f}%" if d["total"] else "—"
        w(f"| {label} | {d['cross']} | {d['verified']} | {d['total']} " f"| {share} |")
    w("")

    from statspai.parity import _stratum

    lang = count_reference_languages(
        r["sides"]
        for r in index["records"]
        if r["status"] in CROSS_LANGUAGE_STATUSES
        and _stratum(r["function"]) == "estimator"
    )
    w("### Which software the estimators are compared with")
    w("")
    w(
        "An estimator with both an R and a Stata reference is in both of the "
        "first two rows and once in the total. The last row holds methods "
        "whose only reference is a Python package or Octave code: "
        "a comparison with other software, but not with R or Stata."
    )
    w("")
    w("| reference | estimators | share |")
    w("| --- | ---: | ---: |")
    n_est = denom["estimator"]["total"]
    for label, key in (
        ("R", "R"),
        ("Stata", "Stata"),
        ("both R and Stata", "both"),
        ("**R or Stata**", "R_or_Stata"),
        ("only another reference (Python, Octave)", "other_only"),
    ):
        w(f"| {label} | {lang[key]} | {lang[key] / n_est * 100:.1f}% |")
    w("")

    w("### Coverage by estimator family")
    w("")
    w(
        "Families with zero cross-language rows are the highest-leverage "
        "targets when a reference implementation exists, and the honest "
        "ceiling when one does not — a method with no Stata/R sibling can "
        "reach `analytical-only` and no further. This table is generated "
        "from the same records as the rest of the page, so it cannot drift "
        "from them."
    )
    w("")
    w("| family | cross-language | any evidence | estimator callables |")
    w("| --- | ---: | ---: | ---: |")
    for family, counts_ in _family_coverage(index):
        w(
            f"| {family} | {counts_['cross']} | {counts_['verified']} "
            f"| {counts_['total']} |"
        )
    w("")

    # Bit-exact + aligned: full cross-language detail.
    for grade, blurb in (
        ("bit-exact", "Machine-tolerance agreement with a named R/Stata reference."),
        ("aligned", "Agreement within a documented, pre-registered looser tolerance."),
    ):
        recs = sorted(by_status.get(grade, []), key=lambda r: r["function"])
        if not recs:
            continue
        w(f"## {grade} — {len(recs)} functions")
        w("")
        w(f"{blurb}")
        w("")
        w(
            "| function | reference | versions | tolerance "
            "| rel err (R / Stata) | test |"
        )
        w("| --- | --- | --- | --- | --- | --- |")
        for r in recs:
            head = r.get("headline", {}) or {}
            rel = (
                f"{_fmt_rel(head.get('rel_vs_R'))} / "
                f"{_fmt_rel(head.get('rel_vs_Stata'))}"
            )
            w(
                f"| `{r['function']}` | {r.get('reference', '') or '—'} "
                f"| {_fmt_versions(r.get('reference_versions', {}))} "
                f"| {r.get('tolerance', '') or '—'} | {rel} "
                f"| {_primary_test_link(r)} |"
            )
        w("")

    # External replication.
    recs = sorted(
        by_status.get("external-replication", []), key=lambda r: r["function"]
    )
    if recs:
        w(f"## external-replication — {len(recs)} functions")
        w("")
        w(
            "Reproduces published-paper numbers; sources in "
            "`tests/external_parity/PUBLISHED_REFERENCE_VALUES.md`."
        )
        w("")
        w("| function | test |")
        w("| --- | --- |")
        for r in recs:
            w(f"| `{r['function']}` | {_primary_test_link(r)} |")
        w("")

    # Analytical-only.
    recs = sorted(by_status.get("analytical-only", []), key=lambda r: r["function"])
    if recs:
        w(f"## analytical-only — {len(recs)} functions")
        w("")
        w(
            "Recovers a known DGP truth / closed-form identity within tolerance; "
            "no cross-package reference. See "
            "`tests/reference_parity/REFERENCES.md`."
        )
        w("")
        w("| function | test |")
        w("| --- | --- |")
        for r in recs:
            w(f"| `{r['function']}` | {_primary_test_link(r)} |")
        w("")

    ledger = index.get("no_cross_language", {})
    if ledger:
        status_of = {r["function"]: r["status"] for r in index["records"]}
        w(f"## Why {len(ledger)} functions carry no R / Stata grade")
        w("")
        w(
            "A known-truth grade says a number is right. It does not say why "
            "nobody compared it with R or Stata. This ledger does, one "
            "function at a time, with what was checked. Source: "
            "`scripts/parity_ceiling/*.json`; `sp.parity_status(name)` "
            "returns the same entry under `no_cross_language`."
        )
        w("")
        w("| reason | functions |")
        w("| --- | ---: |")
        kind_counts: Dict[str, int] = {}
        for meta in ledger.values():
            kind_counts[meta["kind"]] = kind_counts.get(meta["kind"], 0) + 1
        for kind in CEILING_KINDS:
            if kind_counts.get(kind):
                w(f"| `{kind}`: {CEILING_KINDS[kind]} | {kind_counts[kind]} |")
        w("")
        for kind in CEILING_KINDS:
            rows = [(fn, m) for fn, m in ledger.items() if m["kind"] == kind]
            if not rows:
                continue
            w(f"### `{kind}` — {len(rows)} functions")
            w("")
            w("| function | grade | why | what was checked |")
            w("| --- | --- | --- | --- |")
            for fn, m in rows:
                cells = [
                    m["reason"]
                    + (
                        f" Nearest reference: {m['nearest_reference']}"
                        if m.get("nearest_reference")
                        else ""
                    ),
                    m["checked"]
                    + (f" Evidence: {m['evidence']}" if m.get("evidence") else ""),
                ]
                cells = [c.replace("|", "\\|").replace("\n", " ") for c in cells]
                # A search pattern such as ``[Dd][Mm]`` would read as a link.
                cells = [c.replace("][", "]\\[") for c in cells]
                w(
                    f"| `{fn}` | {status_of.get(fn, 'unverified')} | "
                    f"{cells[0]} | {cells[1]} |"
                )
            w("")

    residuals = index.get("residuals", {})
    if residuals:
        w(f"## Comparisons that needed a second look — {len(residuals)} functions")
        w("")
        w(
            "The bar is a relative difference of 1e-6. Every comparison whose "
            "stated tolerance mentions a looser number, or none, was rerun and "
            "is listed here with the result. Source: "
            "`scripts/parity_residuals/*.json`."
        )
        w("")
        w("| outcome | functions |")
        w("| --- | ---: |")
        for kind, text in RESIDUAL_KINDS.items():
            n = sum(m["kind"] == kind for m in residuals.values())
            w(f"| `{kind}`: {text} | {n} |")
        w("")
        for kind in RESIDUAL_KINDS:
            rows = [(fn, m) for fn, m in residuals.items() if m["kind"] == kind]
            if not rows or kind == "within":
                continue
            w(f"### `{kind}` — {len(rows)} functions")
            w("")
            w("| function | largest gap | why | how to get the reference's number |")
            w("| --- | ---: | --- | --- |")
            for fn, m in rows:
                gap = "—" if m["worst"] is None else f"{float(m['worst']):.1e}"
                switch = f"`{m['switch']}`" if m.get("switch") else "—"
                why = m["reason"].replace("|", "\\|").replace("\n", " ")
                w(f"| `{fn}` | {gap} | {why} | {switch} |")
            w("")

    second = index.get("second_side", {})
    if second:
        w(f"## The other of R and Stata — {len(second)} functions")
        w("")
        w(
            "A function compared with only one of the two programs was looked up "
            "in the other. Where a command for the same quantity exists it was "
            "run. Source: `scripts/parity_second_side/*.json`; "
            "`sp.parity_status()` returns the entry under `second_side`."
        )
        w("")
        w("| outcome | functions |")
        w("| --- | ---: |")
        for status, text in SECOND_SIDE_STATUSES.items():
            n = sum(m["status"] == status for m in second.values())
            w(f"| `{status}`: {text} | {n} |")
        w("")
        for status in (
            "convention",
            "reference_numerics",
            "stochastic",
            "not_comparable",
        ):
            chosen = [(fn, m) for fn, m in second.items() if m["status"] == status]
            if not chosen:
                continue
            w(f"### Second program: `{status}` — {len(chosen)} functions")
            w("")
            w("| function | program | reference | why | how to get its number |")
            w("| --- | --- | --- | --- | --- |")
            for fn, m in chosen:
                why = m["reason"].replace("|", "\\|").replace("\n", " ")
                ref = str(m.get("reference") or "—").replace("|", "\\|")
                switch = f"`{m['switch']}`" if m.get("switch") else "—"
                w(f"| `{fn}` | {m['side']} | {ref} | {why} | {switch} |")
            w("")

    w(f"## unverified — {unverified} functions")
    w("")
    w(
        "These are registered public functions with no cross-language or "
        "published-reference parity evidence attached **yet**. This is the "
        "honest coverage gap, not a claim of incorrectness — many are frontier "
        "methods with no Stata/R sibling to align against. Query any of them "
        "with `sp.parity_status(name)`; the closing roadmap lives in "
        "[`docs/dev/parity_status_roadmap.md`](dev/parity_status_roadmap.md)."
    )
    w("")
    return "\n".join(out).rstrip() + "\n"


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the committed snapshot is stale (CI drift gate).",
    )
    args = parser.parse_args(argv)

    index, warnings = build_index()
    serialized = json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    total_functions = len(_registered_functions()) or len(index["records"])
    doc = render_parity_doc(index, total_functions)

    if warnings:
        print("PARITY GUARD WARNINGS (committed golden under-performs its budget):")
        for w in warnings:
            print(f"  ! {w}", file=sys.stderr)

    if args.check:
        stale = []
        cur_json = SNAPSHOT.read_text(encoding="utf-8") if SNAPSHOT.exists() else ""
        cur_doc = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
        if cur_json != serialized:
            stale.append("src/statspai/_parity_index.json")
        if cur_doc != doc:
            stale.append("docs/parity.md")
        if stale:
            print(
                "parity artifacts stale: " + ", ".join(stale) + "\n"
                "Run: python scripts/build_parity_index.py",
                file=sys.stderr,
            )
            return 1
        print(f"parity index up to date ({len(index['records'])} function records).")
        return 0

    SNAPSHOT.write_text(serialized, encoding="utf-8")
    DOC.write_text(doc, encoding="utf-8")
    counts: Dict[str, int] = {}
    for rec in index["records"]:
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    print(f"wrote {SNAPSHOT.relative_to(REPO_ROOT)} ({len(index['records'])} records)")
    print(f"wrote {DOC.relative_to(REPO_ROOT)}")
    for status, n in sorted(counts.items()):
        print(f"  {status:22s} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
