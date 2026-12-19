"""Fast metadata tests for the cross-language parity harness.

These tests do not run R or Stata. They make the already-materialized
parity artifacts a pytest-enforced contract so the published tables,
registered tolerances, and validation APIs cannot silently drift apart.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
R_PARITY = ROOT / "tests" / "r_parity"
R_RESULTS = R_PARITY / "results"
STATA_RESULTS = ROOT / "tests" / "stata_parity" / "results"
STATA_PARITY = ROOT / "tests" / "stata_parity"
FIXTURE_LOCK_SCRIPT = ROOT / "scripts" / "tier_a_fixture_lock.py"


def _load_compare() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "statspai_r_parity_compare_for_tests",
        R_PARITY / "compare.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_fixture_lock() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "statspai_tier_a_fixture_lock_for_tests",
        FIXTURE_LOCK_SCRIPT,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _module_stems(root: Path, suffix: str) -> set[str]:
    return {path.stem[: -len(suffix)] for path in root.glob(f"*{suffix}.json")}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _readme_module_numbers(path: Path) -> set[str]:
    numbers: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\|\s*(\d{2})\s*\|", line)
        if match:
            numbers.add(match.group(1))
    return numbers


def _headline_rows(
    compare: ModuleType,
    module: str,
) -> tuple[dict[str, Any], list[Any]]:
    cfg = compare.HEADLINE[module]
    diffs = compare.collect(module)
    filtered = [diff for diff in diffs if cfg["headline_filter"](diff)]
    return cfg, filtered or diffs


def _snapshot_tol_value(text: str) -> float:
    match = re.fullmatch(r"\\\(10\^\{(-?\d+)\}\\\)", text)
    if match:
        return 10.0 ** int(match.group(1))
    match = re.fullmatch(r"\\\((\d+(?:\.\d+)?)\\times10\^\{(-?\d+)\}\\\)", text)
    if match:
        return float(match.group(1)) * 10.0 ** int(match.group(2))
    return float(text)


def test_parity_artifact_inventory_has_explicit_contracts():
    compare = _load_compare()
    py_modules = _module_stems(R_RESULTS, "_py")
    r_modules = _module_stems(R_RESULTS, "_R")
    stata_modules = _module_stems(STATA_RESULTS, "_Stata")

    assert len(py_modules) >= 64
    assert len(py_modules & r_modules) >= 64
    assert len(stata_modules) >= 61
    assert py_modules == set(compare.TOLERANCES)
    assert py_modules == set(compare.HEADLINE)
    # Every Track A module now carries an R reference (50_xtabond gained its
    # plm::pgmm golden artifact, closing the last R-side gap).
    assert py_modules - r_modules == set()
    assert set(compare.STATA_SKIP_REASON) == py_modules - stata_modules
    assert set(compare.STATA_HEADLINE_GAP_EXCEPTIONS) <= stata_modules

    for module in sorted(py_modules & r_modules):
        assert compare.collect(module), f"{module} has no joined py/R rows"


def test_every_stata_artifact_joins_a_headline_row():
    """A Stata column that compares nothing is not coverage.

    The over-budget guard skips a module when no headline row carries a Stata
    value, so a bridge could exist, be counted in the "68 of 81 modules have a
    Stata reference" headline, and silently compare zero statistics. That is
    what ``34_lp`` did: its Stata artifact emitted ``irf_direct_ols_h*`` rows
    that the R side did not, and ``compare.collect`` drops any Python row
    without an R counterpart, so the whole Stata column fell out of the join.

    ``compare.stata_headline_audit`` reports those modules. A module may opt
    out only by registering a reason in ``STATA_NO_HEADLINE_JOIN_REASON``.
    """
    compare = _load_compare()
    problems = [p for p in compare.stata_headline_audit() if "no headline row" in p]
    assert not problems, "Stata artifacts that join nothing:\n" + "\n".join(
        f"  - {p}" for p in problems
    )


def test_registered_stata_gap_exceptions_carry_a_measurement():
    """An exception must state a number, not just an opinion.

    The register exists so a documented disagreement stays auditable. A row
    that says "conventions differ" and stops is indistinguishable from a
    silently widened tolerance, so each entry has to name the module it
    applies to, quote at least one measured relative error, and say which
    pair of implementations disagrees.
    """
    compare = _load_compare()
    stata_modules = _module_stems(STATA_RESULTS, "_Stata")
    for module_id, reason in compare.STATA_HEADLINE_GAP_EXCEPTIONS.items():
        assert module_id in stata_modules, (
            f"{module_id} is registered as a Stata gap exception but has no "
            "Stata artifact"
        )
        assert re.search(r"\d\.?\d*e-\d+", reason), (
            f"{module_id}: gap exception does not quote a measured relative " "error"
        )
        assert len(reason) > 200, (
            f"{module_id}: gap exception is too short to have explained " "anything"
        )


def test_track_a_snapshot_tolerances_match_registered_budget():
    compare = _load_compare()
    special_rows = {"07_scm"}  # displays the T4 reference-disagreement threshold.
    for spec in compare.TRACK_A_SNAPSHOT_ROWS:
        module = spec["module"]
        if module in special_rows:
            continue
        tol = compare.TOLERANCES[module]
        registered = tol.get("rel_est", tol.get("abs_est"))
        assert registered is not None, module
        assert _snapshot_tol_value(spec["tol"]) == pytest.approx(registered), module


def test_strictness_tier_breakdown_matches_current_artifacts():
    compare = _load_compare()
    rendered_modules = [
        module
        for module in sorted(_module_stems(R_RESULTS, "_py"))
        if compare.collect(module)
    ]

    # 68 machine-level: 73_did2s (rel_est 4.8e-08 vs did2s), 74_cic
    # (worst 4.1e-15 vs qte::cic 2.1.0; see below) and 75_stacked
    # (worst 1.3e-13 vs a hand-written fixest stack) joined at machine tier.
    # 76_pretrends joined the iterative tier: pretrends integrates its
    # rejection probability with mvtnorm's randomised Genz-Bretz
    # algorithm, so the R side is itself only reproducible to ~5e-4.
    # 77_ddd joined the machine tier: the six post-treatment ATT(g,t) cells
    # and the cohort-weighted aggregate match triplediff::ddd at 1e-14.
    # 78_multiplegt_dyn likewise, against DIDmultiplegtDYN at 5e-15.
    # 81_didm joins the machine tier against the ARCHIVED DIDmultiplegt
    # 0.1.4; the 2.x rewrite's mode="old" returns NaN on its own example.
    # 80_contdid joins the machine tier against contdid::cont_did at 1e-12.
    # 83_lpdid joins the machine tier against the authors' own Stata `lpdid`
    # (Busch & Girardi, the companion package to Dube-Girardi-Jorda-Taylor
    # 2025 JAE): all four post-treatment horizons match on both coefficient
    # and SE at ~1e-15, with identical per-horizon sample sizes. The single
    # pre-treatment lead is deliberately outside the headline filter -- the
    # coefficient agrees to 2e-14 but lpdid reports it on a different row
    # count (990 vs 790), so the placebo sample construction differs and is
    # recorded rather than tuned away.
    # 82_staggered joins the machine tier against staggered::staggered /
    # staggered_cs / staggered_sa (Roth and Sant'Anna's own package): 33 rows
    # covering the efficient and plug-in estimators across four aggregations
    # plus the CS/SA comparisons, each with both the Neyman-conservative and
    # the randomisation-adjusted standard error, worst row 3.5e-15. It is the
    # only design-based module in the harness -- identification is random
    # adoption timing, not parallel trends.
    # 79_didff joined the machine tier in 2026-10: its simulated p-value
    # (one row per design) is a registered stochastic-screen row, and the
    # sixteen implied-density bins agree at 1.2e-15.
    # 76_pretrends joined the machine tier in 2026-10: the headline is the
    # threshold=1.96 rows against pretrends with an exact integrator
    # (1.6e-8); its old iterative budget had absorbed pretrends' fixed 1.96
    # cutoff as if it were integrator noise.
    # 84_bjs_pretrends joins the machine tier on point estimates: the three
    # leads reproduce Stata did_imputation, pretrends(3) at ~1e-15 on both
    # coefficient and SE, and the four horizons reproduce both references
    # at ~1e-8. Its horizon standard errors are NOT in the tolerance budget
    # and are recorded as an open defect: StatsPAI differs from the
    # references by 4.9-13% with non-uniform sign while R didimputation and
    # Stata agree with each other to ~3e-9.
    # 85_twfe_event_study joins the machine tier: the dynamic TWFE
    # benchmark specification against fixest::feols, estimate and SE both
    # at ~1e-12, once fixest's absorbed-FE degrees-of-freedom convention
    # is matched with ssc(fixef.K = "none"). Non-staggered by design --
    # the saturated specification is under-identified with few cohorts
    # and is the contaminated object Sun-Abraham describes when it is not.
    # 88_rdbwselect joins the machine tier: all ten CCT bandwidth selectors
    # across polynomial orders 1-3, three kernels, covariate adjustment,
    # clustering and the RKD derivative -- 68 bandwidths at 1.8e-12 against
    # rdrobust::rdbwselect and 3.7e-9 against the Stata ado, both of them
    # Cattaneo-group code rather than a bridge. Four cells (`certwo`) were
    # R-only while Stata rdbwselect 10.0.0 exited r(3200) on that selector.
    # 2026-12-16: 06 / 88 / 89 re-anchored to rdrobust 4.1.3 and the Stata
    # 11.1.1 ado (Python side passes rdrobust_version="4.1.1"); 88 is now
    # 1.7e-10 on both sides with certwo in Stata too, 89 is 3e-11 / 2.3e-11.
    # 89_rdms joins the machine tier: three boundary points along one
    # boundary, each pinning the bias-corrected and conventional estimate,
    # their standard errors, the selected bandwidth and the effective
    # sample size on each side -- 7.6e-12 against rdmulti::rdms and 3.3e-9
    # against the Stata ado, with the six effective sample sizes exactly
    # equal on all three sides. That last row is the one that matters: the
    # superseded implementation used 8-27 observations where the reference
    # used 519-743, and integer counts cannot be reconciled by a tolerance.
    # 27_glmm_aghq moved from the machine tier to the iterative tier on
    # 2026-09-22 (rel_est 1e-6 -> 5e-6). Not a convention gap: all three
    # sides maximise the same 8-point AGQ likelihood (logLik joins R at
    # 1e-13) but the objective is flat along (intercept, sqrt(var)), and
    # lme4's own optimisers scatter by 1e-6..1e-5 around bobyqa at the
    # same deviance to 1e-10. The budget is the measured reference-side
    # optimiser noise floor; see compare.py and r_parity_tolerances.md.
    # 10_honest_did moved from the iterative tier to the machine tier in
    # 1.31 (abs_est 5e-4 -> 1e-6) when it stopped calling the R backend: the
    # native FLCI is held against HonestDiD with the exact folded-normal
    # quantile and against the closed form at M = 0, and the old 5e-4 budget
    # only ever covered HonestDiD's simulated quantile.
    # 90_eivreg and 91_biprobit join the machine tier: Stata eivreg and
    # eivtools at 7e-15; Stata biprobit at 7e-12 and GJRM at 5e-7 (GJRM's
    # bivariate normal CDF, VGAM::pbinorm, is accurate to about 1e-7).
    # 74_cic left the machine tier on 2026-12-15 (rel_est 2e-3) when sp.cic
    # stopped rounding its counterfactual ranks the way qte 2.0.0's CiC()
    # did, and came back on 2026-12-16 when the golden moved to qte 2.1.0,
    # which fixed that rounding upstream (worst 4.1e-15).
    # 92_lpdid_nonabsorbing joins the machine tier: sp.lp_did's
    # nonabsorbing= and first_treatment= against Stata lpdid's
    # nonabsorbing() at 5e-14 on identical samples.
    assert compare.tier_breakdown(rendered_modules) == {
        "machine": 85,
        "iterative": 5,
        "moderate": 1,
        "methodological": 1,
    }


def test_machine_level_promotions_have_headline_headroom():
    compare = _load_compare()
    promoted = {
        "04_csdid",
        "05_sunab",
        "06_rd",
        "14_ols_cluster",
        "20_bacon",
        "24_coxph",
        "25_lmm",
        # 27_glmm_aghq: iterative tier since 2026-09-22 (optimiser noise
        # floor on a flat AGQ objective), guarded by its own test below.
        "28_frontier",
        "30_oaxaca",
        "31_dfl",
        "32_rif",
        "33_var",
        "35_panel",
        "37_ppmlhdfe",
        "38_drdid",
        "39_arima",
        "40_qreg",
        "41_tobit",
        "42_nbreg",
        "43_heckman",
        "44_mlogit",
        "45_ologit",
        "46_clogit",
        "47_ppmlhdfe_3fe",
        "48_probit",
        "49_oprobit",
        "51_newey",
        "52_scm_unique",
    }

    for module in sorted(promoted):
        assert compare.TOLERANCES[module]["rel_est"] == 1e-6
        assert compare.tolerance_tier(module) == "machine"
        cfg, rows = _headline_rows(compare, module)
        assert cfg["metric"] == "rel_est", module
        values = [
            value
            for row in rows
            for value in (row.rel_est, row.rel_est_st)
            if value is not None and math.isfinite(value)
        ]
        assert values, module
        assert max(values) <= 1e-6, module


def test_tier_a_parity_fixture_lock_is_current():
    lock = _load_fixture_lock()
    ok, diff = lock.verify()
    assert ok, (
        "Tier A parity fixture lock is stale. Review the fixture change, then "
        "refresh the committed lock with "
        "`python scripts/tier_a_fixture_lock.py --write`.\n" + diff
    )


def test_parity_json_rows_keep_the_joinable_schema():
    artifacts = [
        *R_RESULTS.glob("*_py.json"),
        *R_RESULTS.glob("*_R.json"),
        *STATA_RESULTS.glob("*_Stata.json"),
    ]
    assert artifacts

    for path in artifacts:
        payload = _read_json(path)
        if path.name.endswith("_py.json"):
            module, side = path.stem[:-3], "py"
        elif path.name.endswith("_R.json"):
            module, side = path.stem[:-2], "R"
        else:
            module, side = path.stem[:-6], "Stata"

        assert payload["module"] == module
        assert payload["side"] == side
        assert payload["rows"], f"{path.name} has no parity rows"

        seen: set[str] = set()
        for row in payload["rows"]:
            assert row["module"] == module
            assert row["side"] == side
            assert isinstance(row["statistic"], str) and row["statistic"]
            assert row["statistic"] not in seen
            seen.add(row["statistic"])

            for key in ("estimate", "se", "ci_lo", "ci_hi"):
                value = row.get(key)
                assert value is None or isinstance(value, (int, float))
                assert not isinstance(value, float) or math.isfinite(value)


def test_frontier_efficiency_rows_do_not_mix_jlms_and_bc_definitions():
    """R/sfaR and Stata/frontier name technical-efficiency predictors
    differently; the parity artifacts must not compare them under one
    ambiguous statistic name.
    """
    py_stats = {
        row["statistic"]
        for row in _read_json(R_RESULTS / "28_frontier_py.json")["rows"]
    }
    r_stats = {
        row["statistic"] for row in _read_json(R_RESULTS / "28_frontier_R.json")["rows"]
    }
    stata_stats = {
        row["statistic"]
        for row in _read_json(STATA_RESULTS / "28_frontier_Stata.json")["rows"]
    }

    assert "mean_efficiency" not in py_stats | r_stats | stata_stats
    assert "mean_efficiency_jlms" in py_stats & r_stats
    assert "mean_efficiency_bc" in py_stats & stata_stats


def test_psm_control_count_rows_use_explicit_support_definitions():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "11_psm_py.json")
    r_payload = _read_json(R_RESULTS / "11_psm_R.json")
    stata_payload = _read_json(STATA_RESULTS / "11_psm_Stata.json")
    rows = {row.statistic: row for row in compare.collect("11_psm")}
    py_rows = {row["statistic"]: row for row in py_payload["rows"]}
    r_rows = {row["statistic"]: row for row in r_payload["rows"]}
    stata_rows = {row["statistic"]: row for row in stata_payload["rows"]}
    py_stats = set(py_rows)
    r_stats = set(r_rows)
    stata_stats = set(stata_rows)

    assert "n_control" not in py_stats | r_stats | stata_stats
    assert "n_control_full" in py_stats & r_stats & stata_stats
    assert "n_control_matched" in r_stats
    assert py_rows["att_psm"]["se"] is None
    assert r_rows["att_psm"]["se"] is None
    assert stata_rows["att_psm"]["se"] is None
    assert "se_abadie_imbens" in py_stats
    assert "se_matchit_lm" in r_stats
    assert "se_teffects_ai" in stata_stats
    assert "se_reference" in py_payload["extra"]
    assert "se_convention_note" not in py_payload["extra"]
    assert compare.TOLERANCES["11_psm"]["rel_est"] == 1e-6
    assert compare.tolerance_tier("11_psm") == "machine"
    assert rows["att_psm"].rel_est < 1e-12
    assert rows["att_psm"].rel_est_st < 1e-12


def test_mediation_point_effects_are_exact_with_se_convention_guard():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "36_mediation_py.json")
    r_payload = _read_json(R_RESULTS / "36_mediation_R.json")
    stata_payload = _read_json(STATA_RESULTS / "36_mediation_Stata.json")
    rows = {row.statistic: row for row in compare.collect("36_mediation")}

    assert compare.TOLERANCES["36_mediation"] == {
        "rel_est": 1e-6,
        "rel_se": 1e-6,
    }
    for side in ("R", "Stata"):
        for statistic in ("acme", "ade"):
            note = compare.row_gap_note("36_mediation", side, "se", statistic)
            assert note and note["kind"] == "stochastic_reference"
    assert compare.tolerance_tier("36_mediation") == "machine"
    assert "bootstrap" in py_payload["extra"]["se_note"]
    assert r_payload["extra"]["method"] == ["mediation::mediate"]
    assert stata_payload["extra"]["se_method"] == "delta"
    assert "SEs differ" in stata_payload["extra"]["note"]

    for statistic in ("acme", "ade", "total_effect", "prop_mediated"):
        assert rows[statistic].rel_est < 1e-12
        assert (rows[statistic].rel_est_st or 0.0) < 1e-12

    assert rows["acme"].rel_se < 0.10
    assert rows["acme"].rel_se_st < 0.10
    assert rows["ade"].rel_se < 0.10
    assert rows["ade"].rel_se_st < 0.10


def test_glmm_parity_uses_tight_optimizer_solution_with_se_convention_guard():
    compare = _load_compare()

    expected = {
        "26_glmm_logit": 2e-4,
    }
    for module, rel_tol in expected.items():
        py_payload = _read_json(R_RESULTS / f"{module}_py.json")
        rows = {row.statistic: row for row in compare.collect(module)}

        assert compare.TOLERANCES[module]["rel_est"] == rel_tol
        assert compare.TOLERANCES[module]["rel_se"] == 1e-6
        assert compare.tolerance_tier(module) == "iterative"
        assert py_payload["extra"]["optimizer_tol"] == 1e-8
        assert (
            "tracks lme4/Stata fixed effects" in py_payload["extra"]["optimizer_note"]
        )

        for statistic in ("beta_intercept", "beta_x1"):
            assert rows[statistic].rel_est < rel_tol
            assert rows[statistic].rel_est_st < rel_tol
            # Full observed-information covariance (1.24.0): Stata
            # melogit vce(oim) at machine level, lme4 within its own
            # Laplace-optimum offset.
            assert rows[statistic].rel_se < 1e-2
            assert rows[statistic].rel_se_st < 1e-5

    py_payload = _read_json(R_RESULTS / "27_glmm_aghq_py.json")
    rows = {row.statistic: row for row in compare.collect("27_glmm_aghq")}

    # 5e-6 is the reference-side optimiser noise floor on this fixture:
    # lme4 bobyqa / nloptwrap / optimx-nlminb land 1.1e-6..1.5e-6 apart in
    # the intercept while reproducing the deviance to 1e-10, and Stata
    # melogit (mvaghermite) sits 2e-8 from StatsPAI. The logLik row is
    # the proof that the likelihood itself is shared (rel 1e-13 vs R).
    assert compare.TOLERANCES["27_glmm_aghq"]["rel_est"] == 5e-6
    assert compare.TOLERANCES["27_glmm_aghq"]["rel_se"] == 1e-6
    assert compare.tolerance_tier("27_glmm_aghq") == "iterative"
    assert py_payload["extra"]["optimizer_tol"] == 1e-12
    assert py_payload["extra"]["optimizer_maxiter"] == 5000
    assert "AGHQ reference optimiser budget" in py_payload["extra"]["optimizer_note"]

    for statistic in ("beta_intercept", "beta_x1"):
        assert rows[statistic].rel_est < 5e-6
        assert rows[statistic].rel_est_st < 5e-6
        assert rows[statistic].rel_se < 5e-2
        assert rows[statistic].rel_se_st < 5e-2
    # The shared-likelihood guard: if this ever drifts, the sides are no
    # longer computing the same quadrature approximation and the 5e-6
    # optimiser-noise budget is no longer the right explanation.
    assert rows["logLik"].rel_est < 1e-9


def test_oaxaca_rows_do_not_mix_twofold_and_threefold_definitions():
    py_payload = _read_json(R_RESULTS / "30_oaxaca_py.json")
    py_stats = {row["statistic"] for row in py_payload["rows"]}
    r_stats = {
        row["statistic"] for row in _read_json(R_RESULTS / "30_oaxaca_R.json")["rows"]
    }
    stata_stats = {
        row["statistic"]
        for row in _read_json(STATA_RESULTS / "30_oaxaca_Stata.json")["rows"]
    }

    assert "explained" not in py_stats | r_stats | stata_stats
    assert "explained_twofold" in py_stats & r_stats & stata_stats
    assert "explained_threefold_endowments" in r_stats & stata_stats
    assert "interaction_threefold" in r_stats & stata_stats
    assert "explained_educ" not in py_stats | r_stats
    assert "decomposition_reference" in py_payload["extra"]
    assert "decomposition_note" not in py_payload["extra"]

    # Per-variable twofold terms join both references on the estimate. The
    # default (HC1, fixed means) SE joins Stata's vce(robust) fixed only:
    # the R bootstrap estimates the stochastic-means quantity and may not
    # sit on the default row.
    compare = _load_compare()
    rows = {row.statistic: row for row in compare.collect("30_oaxaca")}
    for var in ("educ", "exper"):
        default = rows[f"explained_twofold_{var}"]
        assert default.rel_est < 1e-12 and default.rel_est_st < 1e-12
        assert default.R_se is None
        assert default.rel_se_st < 1e-9
        stochastic = rows[f"explained_twofold_{var}_analytic_stochastic"]
        assert stochastic.rel_se_st < 1e-9
        assert stochastic.py_se > default.py_se


def test_dfl_uses_ddecompose_reference_mapping_for_component_parity():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "31_dfl_py.json")
    stata_payload = _read_json(STATA_RESULTS / "31_dfl_Stata.json")
    py_stats = {row["statistic"] for row in py_payload["rows"]}
    rows = {row.statistic: row for row in compare.collect("31_dfl")}

    assert "31_dfl" not in compare.STATA_SKIP_REASON
    assert (
        stata_payload["extra"]["stata_bridge_status"]
        == "audited Stata/Mata algorithm bridge"
    )
    assert "Newton-Raphson logit" in stata_payload["extra"]["stata_algorithm"]
    assert {"gap", "composition", "structure"} <= py_stats
    assert py_payload["extra"]["reference"] == 1
    assert "decomposition_note" not in py_payload["extra"]
    assert "ddecompose_reference_mapping" in py_payload["extra"]

    for statistic in ("gap", "composition", "structure"):
        assert rows[statistic].rel_est < 1e-8
        assert (rows[statistic].rel_est_st or 0.0) < 1e-8

    cfg, headline_rows = _headline_rows(compare, "31_dfl")
    assert cfg["metric"] == "rel_est"
    assert {row.statistic for row in headline_rows} == {
        "gap",
        "composition",
        "structure",
    }


def test_rif_uses_dineq_quantile_convention_with_tight_bridge():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "32_rif_py.json")
    stata_payload = _read_json(STATA_RESULTS / "32_rif_Stata.json")
    rows = {row.statistic: row for row in compare.collect("32_rif")}

    assert compare.TOLERANCES["32_rif"]["rel_est"] == 1e-6
    assert compare.tolerance_tier("32_rif") == "machine"
    assert py_payload["extra"]["quantile_convention"] == "dineq"
    assert stata_payload["extra"]["quantile_convention"] == "dineq"
    assert (
        "R stats::density binned Gaussian density"
        in stata_payload["extra"]["stata_algorithm"]
    )

    for statistic in (
        "total_diff",
        "explained",
        "unexplained",
        "explained_educ",
        "explained_exper",
    ):
        assert rows[statistic].rel_est < 1e-12
        assert (rows[statistic].rel_est_st or 0.0) < 1e-12

    cfg, headline_rows = _headline_rows(compare, "32_rif")
    assert cfg["metric"] == "rel_est"
    assert {row.statistic for row in headline_rows} == {"total_diff"}
    assert max(row.rel_est or 0.0 for row in headline_rows) < 1e-7


def test_drdid_has_materialized_stata_bridge():
    compare = _load_compare()
    script = STATA_PARITY / "38_drdid.do"

    assert script.exists()
    source = script.read_text(encoding="utf-8")
    py_payload = _read_json(R_RESULTS / "38_drdid_py.json")
    payload = _read_json(STATA_RESULTS / "38_drdid_Stata.json")
    extra = payload["extra"]
    assert py_payload["extra"]["id"] == "id"
    assert py_payload["extra"]["se_method"] == "influence_function"
    assert "calibrated propensity" in py_payload["extra"]["reference_method_note"]
    assert "38_drdid" not in compare.STATA_SKIP_REASON
    assert compare.TOLERANCES["38_drdid"]["rel_est"] == 1e-6
    assert compare.TOLERANCES["38_drdid"]["rel_se"] == 1e-6
    assert extra["stata_bridge_status"] == "materialized with licensed Stata/MP 18"
    assert (
        extra["stata_command"]
        == "drdid y x, ivar(id) time(post) treatment(treated) drimp"
    )
    assert "drdid y x, ivar(id) time(post) treatment(treated) drimp" in source
    assert "matrix B = e(b)" in source
    assert "matrix V = e(V)" in source
    rows = compare.collect("38_drdid")
    assert {row.statistic for row in rows} == {"att", "ci_lower", "ci_upper"}
    assert max(row.rel_est or 0.0 for row in rows) < 1e-6
    assert max(row.rel_est_st or 0.0 for row in rows) < 1e-6
    assert max(row.rel_se or 0.0 for row in rows) < 1e-6
    assert max(row.rel_se_st or 0.0 for row in rows) < 1e-6


def test_sdid_att_row_is_point_only_with_backend_se_diagnostics():
    py_payload = _read_json(R_RESULTS / "12_sdid_py.json")
    r_payload = _read_json(R_RESULTS / "12_sdid_R.json")
    stata_payload = _read_json(STATA_RESULTS / "12_sdid_Stata.json")
    py_rows = {row["statistic"]: row for row in py_payload["rows"]}
    r_rows = {row["statistic"]: row for row in r_payload["rows"]}
    stata_rows = {row["statistic"]: row for row in stata_payload["rows"]}

    assert py_rows["att_sdid"]["se"] is None
    assert r_rows["att_sdid"]["se"] is None
    assert stata_rows["att_sdid"]["se"] is None
    assert "se_native_placebo" in py_rows
    assert "se_synthdid_placebo" in r_rows
    assert "se_stata_sdid_placebo" in stata_rows
    assert py_rows["se_native_placebo"]["estimate"] > 0
    assert r_rows["se_synthdid_placebo"]["estimate"] > 0
    assert stata_rows["se_stata_sdid_placebo"]["estimate"] > 0
    assert "native_note" not in py_payload["extra"]
    assert "native_parity_note" in py_payload["extra"]


def test_rd_default_rows_run_the_native_selector_not_the_port():
    """Module 06's headline is StatsPAI's own CCT cascade.

    ``bwselect="cct"`` delegates to the official rdrobust Python port; its
    rows are kept as a port-vs-native convergence check under names that
    never join an R or Stata row.
    """
    compare = _load_compare()
    py = _read_json(R_RESULTS / "06_rd_py.json")
    r_stats = {
        row["statistic"] for row in _read_json(R_RESULTS / "06_rd_R.json")["rows"]
    }
    stata_stats = {
        row["statistic"]
        for row in _read_json(STATA_RESULTS / "06_rd_Stata.json")["rows"]
    }

    assert py["extra"]["bwselect"] == "mserd"
    assert py["extra"]["backend"] == "native"
    assert "bandwidth_selector_gap" not in py["extra"]

    py_stats = {row["statistic"] for row in py["rows"]}
    assert "default_robust_est" in py_stats & r_stats & stata_stats
    assert "default_bandwidth_h" in py_stats & r_stats & stata_stats
    assert "cct_port_default_bandwidth_h" in py_stats
    assert "cct_port_default_bandwidth_h" not in r_stats | stata_stats

    cfg, rows = _headline_rows(compare, "06_rd")
    assert cfg["metric"] == "rel_est"
    assert {row.statistic for row in rows} == {
        "default_conventional_est",
        "default_robust_est",
    }
    assert max(row.rel_est or 0.0 for row in rows) < 1e-9
    assert max(row.rel_est_st or 0.0 for row in rows) < 1e-8


def test_sunab_weighted_att_uses_fixest_aggregation_not_event_time_average():
    compare = _load_compare()
    py = _read_json(R_RESULTS / "05_sunab_py.json")
    r_stats = {
        row["statistic"] for row in _read_json(R_RESULTS / "05_sunab_R.json")["rows"]
    }
    stata_stats = {
        row["statistic"]
        for row in _read_json(STATA_RESULTS / "05_sunab_Stata.json")["rows"]
    }

    assert py["extra"]["aggregation"] == "fixest_att"
    assert "aggregation_note" not in py["extra"]

    py_stats = {row["statistic"] for row in py["rows"]}
    assert "weighted_avg_ATT" in py_stats & r_stats & stata_stats
    # The equal-weighted post average is a different aggregate from the
    # headline. It joins both references since 2026-12-20: fixest with the
    # shares held fixed, eventstudyinteract with the share term.
    assert "event_time_avg_ATT" in py_stats & r_stats & stata_stats
    assert "event_time_avg_ATT_sharevar" in py_stats & stata_stats
    assert "event_time_avg_ATT_sharevar" not in r_stats

    rows = {row.statistic: row for row in compare.collect("05_sunab")}
    assert rows["weighted_avg_ATT"].rel_est < 1e-10
    assert rows["weighted_avg_ATT"].rel_est_st < 1e-10

    avg = rows["event_time_avg_ATT"]
    assert abs(avg.py_est - rows["weighted_avg_ATT"].py_est) > 1e-4
    assert avg.rel_est < 1e-9 and avg.rel_se < 1e-9
    assert avg.rel_est_st < 1e-9
    # Stata's lincom SE carries the share term: larger, by a registered
    # convention that the *_sharevar row reproduces.
    assert avg.Stata_se > avg.py_se
    assert rows["event_time_avg_ATT_sharevar"].rel_se_st < 1e-9

    cfg, headline_rows = _headline_rows(compare, "05_sunab")
    assert cfg["metric"] == "rel_est"
    assert any(row.statistic == "weighted_avg_ATT" for row in headline_rows)
    assert max(row.rel_est or 0.0 for row in headline_rows) < 1e-9


def test_bacon_decomposition_uses_r_stata_bacondecomp_conventions():
    compare = _load_compare()
    py = _read_json(R_RESULTS / "20_bacon_py.json")
    rows = {row.statistic: row for row in compare.collect("20_bacon")}

    assert py["extra"]["n_comparisons"] == 9
    assert "differ across implementations" not in py["extra"]["decomposition_note"]
    assert py["extra"]["already_treated_control_weight_share"] > 0.0

    for statistic in (
        "beta_twfe",
        "weighted_sum",
        "negative_weight_share",
        "pair_2006_vs_2004_est",
        "pair_2004_vs_2006_est",
        "pair_2004_vs_never_est",
    ):
        assert rows[statistic].rel_est < 1e-10

    assert rows["weighted_sum"].rel_est_st < 1e-8
    assert rows["negative_weight_share"].abs_est_st == 0.0


def test_native_synth_backend_notes_are_positive_parity_notes():
    for module in ("18_augsynth", "19_gsynth"):
        payload = _read_json(R_RESULTS / f"{module}_py.json")
        assert "native_parity_note" in payload["extra"]
        assert "native_note" not in payload["extra"]


def test_hdfe_parity_uses_fixest_small_sample_corrections():
    compare = _load_compare()
    hdfe = _read_json(R_RESULTS / "03_hdfe_py.json")
    hdfe_cluster = _read_json(R_RESULTS / "15_hdfe_cluster_py.json")

    assert hdfe["extra"]["ssc"] == "fixest"
    assert "df_convention" not in hdfe["extra"]
    assert hdfe_cluster["extra"]["ssc"] == "fixest"
    assert "cluster_ssc_note" not in hdfe_cluster["extra"]

    for module in ("03_hdfe", "15_hdfe_cluster"):
        rows = [
            row for row in compare.collect(module) if row.statistic.startswith("beta_")
        ]
        assert rows
        assert max(row.rel_est or 0.0 for row in rows) < 1e-12
        assert max(row.rel_se or 0.0 for row in rows) < 1e-10
        assert max(row.rel_est_st or 0.0 for row in rows) < 1e-8
        assert max(row.rel_se_st or 0.0 for row in rows) < 1e-8


def test_dml_plr_parity_uses_shared_explicit_folds():
    compare = _load_compare()
    py = _read_json(R_RESULTS / "08_dml_py.json")
    r = _read_json(R_RESULTS / "08_dml_R.json")
    stata = _read_json(STATA_RESULTS / "08_dml_Stata.json")
    row = {diff.statistic: diff for diff in compare.collect("08_dml")}["theta_DML_PLR"]

    assert "08_dml" not in compare.STATA_SKIP_REASON
    assert py["extra"]["fold_source"] == "user"
    assert py["extra"]["fold_column"] == "fold_id"
    assert "fold_split_note" not in py["extra"]
    assert r["extra"]["fold_source"] == ["user"]
    assert r["extra"]["fold_column"] == ["fold_id"]
    assert stata["extra"]["fold_source"] == "user"
    assert stata["extra"]["fold_column"] == "fold_id"
    assert (
        stata["extra"]["stata_bridge_status"] == "audited Stata/Mata algorithm bridge"
    )
    assert "foldwise OLS residualization" in stata["extra"]["stata_algorithm"]
    assert row.rel_est < 1e-12
    assert row.rel_se < 1e-12
    assert row.rel_est_st < 1e-12
    assert row.rel_se_st < 1e-12


def test_panel_hausman_uses_plm_style_covariance_and_splits_stata_sigmamore():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "35_panel_py.json")
    r_payload = _read_json(R_RESULTS / "35_panel_R.json")
    stata_payload = _read_json(STATA_RESULTS / "35_panel_Stata.json")
    py_rows = {row["statistic"]: row for row in py_payload["rows"]}
    r_rows = {row["statistic"]: row for row in r_payload["rows"]}
    stata_rows = {row["statistic"]: row for row in stata_payload["rows"]}

    assert py_payload["extra"]["hausman_parity_note"]
    assert "hausman_note" not in py_payload["extra"]
    assert "hausman_chi2" in set(py_rows) & set(r_rows)
    assert "hausman_pvalue" in set(py_rows) & set(r_rows)
    assert "hausman_chi2" not in stata_rows
    assert "hausman_pvalue" not in stata_rows
    assert "hausman_chi2_stata_sigmamore" in stata_rows
    assert "hausman_pvalue_stata_sigmamore" in stata_rows

    rows = {diff.statistic: diff for diff in compare.collect("35_panel")}
    assert rows["hausman_chi2"].rel_est < 1e-12
    assert rows["hausman_pvalue"].rel_est < 1e-12


def test_local_projection_splits_lpirfs_headline_and_stata_direct_ols():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "34_lp_py.json")
    stata_payload = _read_json(STATA_RESULTS / "34_lp_Stata.json")
    py_rows = {row["statistic"]: row for row in py_payload["rows"]}
    stata_rows = {row["statistic"]: row for row in stata_payload["rows"]}

    assert "r_identification_reference" in py_payload["extra"]
    assert "identification_note" not in py_payload["extra"]
    assert "34_lp" not in compare.STATA_HEADLINE_GAP_EXCEPTIONS

    headline = {
        diff.statistic: diff
        for diff in compare.collect("34_lp")
        if diff.statistic.startswith("irf_h")
    }
    assert set(headline) == {f"irf_h{h}" for h in range(6)}
    assert max(row.rel_est or 0.0 for row in headline.values()) < 1e-12

    for h in range(6):
        stat = f"irf_direct_ols_h{h}"
        assert stat in py_rows
        assert stat in stata_rows
        assert py_rows[stat]["estimate"] == pytest.approx(
            stata_rows[stat]["estimate"], abs=1e-12
        )


def test_multiway_cluster_matches_sandwich_and_bounds_reghdfe_convention():
    compare = _load_compare()
    expected_reghdfe_bounds = {
        "54_twoway_cluster": 0.007,
        "56_multiway_cluster": 0.012,
    }

    for module, reghdfe_bound in expected_reghdfe_bounds.items():
        py_payload = _read_json(R_RESULTS / f"{module}_py.json")
        stata_payload = _read_json(STATA_RESULTS / f"{module}_Stata.json")
        assert "convention" not in py_payload["extra"]
        extra = stata_payload["extra"]
        assert extra["stata_bridge_status"] == "audited Stata/Mata algorithm bridge"
        assert "Cameron-Gelbach-Miller" in extra["stata_algorithm"]
        assert "sandwich::vcovCL HC1/cadjust" in extra["stata_algorithm"]
        assert "reghdfe 6.12.3" in extra["stata_cluster_reference"]
        assert float(extra["stata_reghdfe_max_rel_py_se_diff"]) <= reghdfe_bound
        assert module not in compare.STATA_HEADLINE_GAP_EXCEPTIONS

        for row in compare.collect(module):
            assert row.rel_est < 1e-12
            assert row.rel_se < 1e-12
            assert (row.rel_est_st or 0.0) < 1e-12
            assert (row.rel_se_st or 0.0) < 1e-12


def test_cr2_cr3_both_match_clubsandwich_reference():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "53_cr2_py.json")
    stata_payload = _read_json(STATA_RESULTS / "53_cr2_Stata.json")

    assert "cr3_reference" in py_payload["extra"]
    assert "cr3_convention" not in py_payload["extra"]
    assert "53_cr2" not in compare.STATA_SKIP_REASON
    assert (
        stata_payload["extra"]["stata_bridge_status"]
        == "audited Stata/Mata algorithm bridge"
    )
    assert "cluster hat blocks" in stata_payload["extra"]["stata_reference_note"]

    rows = compare.collect("53_cr2")
    assert {row.statistic for row in rows} == {
        "cr2_(Intercept)",
        "cr3_(Intercept)",
        "cr2_treat",
        "cr3_treat",
        "cr2_year",
        "cr3_year",
    }
    assert max(row.rel_se or 0.0 for row in rows) < 1e-7
    assert max(row.rel_se_st or 0.0 for row in rows) < 1e-6


def test_arima_uses_innovations_mle_reference_mode_for_r_stata_coefficients():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "39_arima_py.json")
    r_payload = _read_json(R_RESULTS / "39_arima_R.json")
    stata_payload = _read_json(STATA_RESULTS / "39_arima_Stata.json")

    assert py_payload["extra"]["method"] == "innovations_mle"
    assert "innovations_mle" in py_payload["extra"]["reference_method_note"]
    assert "stats::arima(method='ML')" in py_payload["extra"]["reference_method_note"]
    assert "loglik_note" not in py_payload["extra"]
    assert r_payload["extra"]["package"] == ["stats::arima"]
    assert r_payload["extra"]["method"] == ["ML"]
    assert stata_payload["extra"]["method"] == "exact MLE"
    assert compare.TOLERANCES["39_arima"]["rel_est"] == 1e-6
    assert "tightly converged Stata arima" in compare.HEADLINE["39_arima"]["gap_note"]

    rows = [
        row
        for row in compare.collect("39_arima")
        if row.statistic.startswith("ar") or row.statistic == "logLik"
    ]
    assert {row.statistic for row in rows} == {"ar1", "ar2", "logLik"}
    assert max(row.rel_est or 0.0 for row in rows) < 1e-6
    assert max(row.rel_est_st or 0.0 for row in rows) < 1e-6


def test_R_golden_json_carry_engine_provenance():
    """Every committed _R.json must carry a `provenance` block recording the
    R version and the package set that produced it, so the golden value is
    self-describing for JSS reproducibility. This guards against a future
    regeneration (or a hand edit) silently dropping provenance.
    """
    r_files = sorted(R_RESULTS.glob("*_R.json"))
    assert r_files, "no _R.json golden files found"
    missing = []
    for path in r_files:
        prov = _read_json(path).get("provenance")
        if (
            not isinstance(prov, dict)
            or not prov.get("r_version")
            or not isinstance(prov.get("packages"), dict)
            or not prov["packages"]
        ):
            missing.append(path.name)
    assert not missing, (
        "These _R.json lack a complete provenance block (r_version + "
        "non-empty packages); regenerate via tests/r_parity and re-commit: "
        + ", ".join(missing)
    )


def test_Stata_golden_json_carry_engine_provenance():
    """Every committed _Stata.json must carry a `provenance` block recording
    the Stata engine (version + edition) that produced it. The community ado
    versions live in tests/stata_parity/STATA_ENVIRONMENT.md (Stata has no
    per-result packageVersion() primitive), so we assert the engine fields
    here, not a package map.
    """
    stata_files = sorted(STATA_RESULTS.glob("*_Stata.json"))
    assert stata_files, "no _Stata.json golden files found"
    missing = []
    for path in stata_files:
        prov = _read_json(path).get("provenance")
        if (
            not isinstance(prov, dict)
            or not prov.get("stata_version")
            or not prov.get("edition")
        ):
            missing.append(path.name)
    assert not missing, (
        "These _Stata.json lack a complete provenance block (stata_version + "
        "edition); regenerate via tests/stata_parity and re-commit: "
        + ", ".join(missing)
    )


def test_headline_passes_are_inside_registered_r_tolerance():
    compare = _load_compare()
    r_modules = _module_stems(R_RESULTS, "_R")

    for module in sorted(r_modules):
        cfg, rows = _headline_rows(compare, module)
        metric = cfg["metric"]
        values = [
            getattr(row, metric) for row in rows if getattr(row, metric) is not None
        ]
        assert values, f"{module} headline has no {metric} values"

        if "PASS" not in cfg["verdict"]:
            continue
        tolerance = compare.TOLERANCES[module].get(metric)
        assert tolerance is not None, f"{module} PASS lacks {metric} tolerance"
        assert (
            max(values) <= tolerance
        ), f"{module} R headline {metric}={max(values):.6g} exceeds {tolerance}"


def test_csdid_group_overall_stata_se_is_the_fixed_share_aggregation():
    """Module 04's one non-three-way row is reproduced, not just recorded.

    csdid's `estat group` GAverage standard error differs from R
    did::aggte(type="group") and sp.aggte by 0.27%. The mechanism is that
    csdid aggregates the per-cohort influence functions with the cohort
    shares held *fixed*, whereas did (and StatsPAI) add the
    share-estimation term (did:::wif). Rebuilding the fixed-share
    aggregate from StatsPAI's own joint cell influence functions returns
    csdid's number to 1e-8; the earlier independent-cell reconstruction
    overshot because it dropped the cross-cell covariance.
    """
    import numpy as np
    import pandas as pd

    import statspai as sp

    stata = _read_json(STATA_RESULTS / "04_csdid_Stata.json")
    se_csdid = next(
        row["se"] for row in stata["rows"] if row["statistic"] == "group_overall"
    )
    df = pd.read_csv(R_RESULTS.parent / "data" / "04_csdid.csv")
    cs = sp.callaway_santanna(
        df,
        y="lemp",
        t="year",
        i="countyreal",
        g="first_treat",
        control_group="nevertreated",
        estimator="reg",
        base_period="universal",
    )
    ag = sp.aggte(cs, type="group", bstrap=False, cband=False)
    inf = np.asarray(cs._influence_funcs)
    det = cs.detail
    n = inf.shape[0]
    sizes = cs.model_info["cohort_sizes"]
    groups = sorted(det["group"].unique())
    w = np.array([float(sizes[g]) for g in groups])
    w /= w.sum()
    psi_fixed = np.zeros(n)
    for wg, g in zip(w, groups):
        cells = np.where(((det["group"] == g) & (det["time"] >= g)).values)[0]
        psi_fixed += wg * inf[:, cells].mean(axis=1)
    se_fixed = float(np.sqrt(np.mean(psi_fixed**2) / n))
    assert abs(se_fixed / se_csdid - 1.0) < 1e-8, (se_fixed, se_csdid)
    # And the share-estimation term is what separates it from did/StatsPAI.
    assert ag.se > se_fixed
    assert abs(ag.se / se_csdid - 1.0) < 3e-3


def test_every_r_se_row_is_inside_budget():
    """Every SE row of a PASS module, headline or not, is inside rel_se.

    The headline check gates one metric on the headline rows; this test
    closes the "headline-only enforcement" weak spot by gating the
    registered rel_se budget on *all* R-joined rows with an SE on both
    sides. Point-only modules register a sentinel rel_se and have no
    SE rows, so they pass vacuously.
    """
    compare = _load_compare()
    for module in sorted(_module_stems(R_RESULTS, "_R")):
        cfg = compare.HEADLINE[module]
        if "PASS" not in cfg["verdict"]:
            continue
        budget = compare.TOLERANCES[module].get("rel_se")
        if budget is None:
            continue
        values = [
            (row.statistic, row.rel_se)
            for row in compare.collect(module)
            if row.rel_se is not None
            and compare.row_gap_note(module, "R", "se", row.statistic) is None
        ]
        over = [(s, v) for s, v in values if v > budget]
        assert not over, f"{module}: R SE rows over rel_se={budget:g}: {over}"


def test_every_stata_se_row_is_inside_budget_or_registered():
    """Stata SE rows over budget must be registered with a mechanism."""
    compare = _load_compare()
    for module in sorted(_module_stems(STATA_RESULTS, "_Stata")):
        rows = compare.collect(module)
        if not rows:
            continue
        cfg = compare.HEADLINE[module]
        if "PASS" not in cfg["verdict"]:
            continue
        budget = compare.TOLERANCES[module].get("rel_se")
        if budget is None:
            continue
        over = [
            (row.statistic, row.rel_se_st)
            for row in rows
            if row.rel_se_st is not None
            and row.rel_se_st > budget
            and compare.row_gap_note(module, "Stata", "se", row.statistic) is None
        ]
        registered = (
            module in compare.STATA_HEADLINE_GAP_EXCEPTIONS
            or module in compare.STATA_SE_GAP_NOTES
        )
        assert not over or registered, (
            f"{module}: Stata SE rows over rel_se={budget:g} without a "
            f"STATA_SE_GAP_NOTES entry: {over}"
        )
        if module in compare.STATA_SE_GAP_NOTES:
            assert (
                over
            ), f"{module}: STATA_SE_GAP_NOTES entry is stale (no row over budget)"


def _rows_over_machine_level(compare: ModuleType):
    """(module, side, quantity, statistic, rel) for every joined row of a T2
    module whose gap exceeds machine level."""
    out = []
    for module in sorted(_module_stems(R_RESULTS, "_py")):
        if compare.evidence_grade(module) != "T2":
            continue
        for row in compare.collect(module):
            for side, quantity, rel, abs_gap in (
                ("R", "est", row.rel_est, row.abs_est),
                ("R", "se", row.rel_se, row.abs_se),
                ("Stata", "est", row.rel_est_st, row.abs_est_st),
                ("Stata", "se", row.rel_se_st, row.abs_se_st),
            ):
                if compare.over_machine_level(rel, abs_gap):
                    out.append((module, side, quantity, row.statistic, rel))
    return out


def _registered_elsewhere(compare: ModuleType, module, side, quantity) -> bool:
    """Stata gaps registered in the two older, module-level tables."""
    if side != "Stata":
        return False
    if quantity == "se" and module in compare.STATA_SE_GAP_NOTES:
        return True
    return quantity == "est" and module in compare.STATA_HEADLINE_GAP_EXCEPTIONS


def test_every_gap_over_machine_level_is_registered():
    """No joined row of a T2 module differs by more than machine level
    without a written reason.

    A module budget bounds how far rows may drift; it does not say why a
    row is not at machine level, and a budget justified by one row can
    silently cover another (the Oaxaca Stata SE sat 1.2% away under a 5e-2
    budget written for the R bootstrap). Every such row, on either side,
    for the estimate or the SE, must match a ROW_GAP_NOTES entry.
    """
    compare = _load_compare()
    unexplained = [
        item
        for item in _rows_over_machine_level(compare)
        if compare.row_gap_note(*item[:4]) is None
        and not _registered_elsewhere(compare, *item[:3])
    ]
    assert not unexplained, (
        "rows over machine level without a ROW_GAP_NOTES entry: " f"{unexplained}"
    )


def test_row_gap_notes_are_not_stale():
    """Each ROW_GAP_NOTES entry still explains at least one row."""
    compare = _load_compare()
    over = _rows_over_machine_level(compare)
    for module, entries in compare.ROW_GAP_NOTES.items():
        assert module in compare.TOLERANCES, module
        for entry in entries:
            assert entry["kind"] in {
                "convention",
                "reference_numerics",
                "stochastic_reference",
            }, (module, entry["kind"])
            assert entry["note"].strip(), module
            hits = [
                item
                for item in over
                if item[0] == module and compare.row_gap_note(*item[:4]) is entry
            ]
            assert hits, f"{module}: stale ROW_GAP_NOTES entry {entry['rows']!r}"


def test_registered_pins_join_at_machine_level():
    """A pinned mechanism is demonstrated: the pinning rows join their side
    at machine level on the registered quantity."""
    compare = _load_compare()
    for module, entries in compare.ROW_GAP_NOTES.items():
        rows = compare.collect(module)
        for entry in entries:
            pin = entry.get("pinned_by")
            if entry["kind"] == "convention" and module not in {
                "17_etwfe",
                "27_glmm_aghq",
            }:
                # Every convention gap carries rows that reproduce it, except
                # the two whose reconstruction is a different fit, recorded in
                # the note: 17_etwfe (sp.etwfe(fe="unit") is jwdid's design,
                # pinned in test_track_a_convention_switches.py) and 27 (30
                # quadrature points).
                assert pin, f"{module}: convention entry without pinned_by"
            if not pin:
                continue
            side = entry["pin_side"]
            pinned = [r for r in rows if re.search(pin, r.statistic)]
            joined = []
            for r in pinned:
                for quantity in entry["quantity"].split("|"):
                    rel, abs_gap = {
                        ("R", "est"): (r.rel_est, r.abs_est),
                        ("R", "se"): (r.rel_se, r.abs_se),
                        ("Stata", "est"): (r.rel_est_st, r.abs_est_st),
                        ("Stata", "se"): (r.rel_se_st, r.abs_se_st),
                    }[(side, quantity)]
                    if rel is not None:
                        joined.append((r.statistic, quantity, rel, abs_gap))
            assert joined, f"{module}: pin {pin!r} joins nothing on {side}"
            bad = [j for j in joined if compare.over_machine_level(j[2], j[3])]
            assert not bad, f"{module}: pinning rows over machine level: {bad}"


def test_every_unmatched_row_is_registered():
    """A Python statistic that neither reference side carries has a
    registered kind and reason.

    "Emitted and never compared" is how an unpinned number hides. A row may
    stay unjoined only when UNMATCHED_ROW_NOTES says what it is and what was
    run to establish that the references cannot report it.
    """
    compare = _load_compare()
    missing = [
        f"{module}:{statistic}"
        for module, statistics in compare.unmatched_rows().items()
        for statistic in statistics
        if compare.unmatched_row_note(module, statistic) is None
    ]
    assert not missing, (
        "Python rows with no R or Stata counterpart and no "
        f"UNMATCHED_ROW_NOTES entry: {missing}. Add the statistic to the R "
        "script or the do-file if the reference can report it; otherwise "
        "register the reason."
    )


def test_unmatched_row_notes_are_not_stale():
    """Each UNMATCHED_ROW_NOTES entry still covers an unjoined row, and the
    first matching entry is the one that covers it."""
    compare = _load_compare()
    unmatched = compare.unmatched_rows()
    for module, entries in compare.UNMATCHED_ROW_NOTES.items():
        assert module in compare.TOLERANCES, module
        for entry in entries:
            hits = [
                statistic
                for statistic in unmatched.get(module, [])
                if compare.unmatched_row_note(module, statistic) is entry
            ]
            assert hits, (
                f"{module}: stale UNMATCHED_ROW_NOTES entry {entry['rows']!r} "
                "(every row it names now joins a reference, or is gone)"
            )


def test_unmatched_row_notes_use_the_closed_kind_set():
    compare = _load_compare()
    assert set(compare.UNMATCHED_ROW_KINDS) == {
        "port_side_evidence",
        "stochastic",
        "legacy_diagnostic",
        "alternative_convention",
        "derived_diagnostic",
    }
    for module, entries in compare.UNMATCHED_ROW_NOTES.items():
        for entry in entries:
            assert set(entry) == {"rows", "kind", "reason"}, (module, entry)
            assert entry["kind"] in compare.UNMATCHED_ROW_KINDS, (
                module,
                entry["kind"],
            )
            assert len(entry["reason"].strip()) >= 40, module
            re.compile(entry["rows"])


def test_collect_and_unmatched_rows_agree():
    """``collect`` and ``unmatched_rows`` report the same unjoined rows for
    every R-joined module, however often ``collect`` is called."""
    compare = _load_compare()
    compare.UNMATCHED_ROWS.clear()
    for _ in range(2):
        for module in sorted(_module_stems(R_RESULTS, "_R")):
            compare.collect(module)
    direct = compare.unmatched_rows()
    for module, statistics in compare.UNMATCHED_ROWS.items():
        assert statistics == direct[module], module
        assert len(statistics) == len(set(statistics)), module


def test_stata_headline_over_budget_modules_are_explicitly_registered():
    compare = _load_compare()
    stata_modules = _module_stems(STATA_RESULTS, "_Stata")
    over_budget: dict[str, tuple[float, float]] = {}

    for module in sorted(stata_modules):
        if not compare.collect(module):
            continue
        cfg, rows = _headline_rows(compare, module)
        metric = cfg["metric"]
        if metric == "rel_est":
            stata_metric = "rel_est_st"
        elif metric == "rel_se":
            stata_metric = "rel_se_st"
        else:
            stata_metric = "abs_est_st"
        values = [
            getattr(row, stata_metric)
            for row in rows
            if getattr(row, stata_metric) is not None
        ]
        if not values:
            continue
        tolerance = compare.TOLERANCES[module].get(metric)
        if tolerance is not None and max(values) > tolerance:
            over_budget[module] = (max(values), tolerance)

    assert set(over_budget) == set(compare.STATA_HEADLINE_GAP_EXCEPTIONS)


def test_honest_did_smoothness_runs_the_native_flci():
    """Module 10 must exercise the native FLCI, not the R backend.

    Comparing ``backend="honestdid"`` with R HonestDiD compares R with
    itself. The native solver is held to 1e-6 against HonestDiD with the
    exact folded-normal quantile (M > 0) and against the closed form at
    M = 0, where HonestDiD's own solver is the less accurate of the two.
    """
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "10_honest_did_py.json")

    assert py_payload["extra"]["backend"] == "native"
    assert py_payload["extra"]["interval"] == "flci"
    assert compare.TOLERANCES["10_honest_did"]["abs_est"] == 1e-6
    assert compare.HEADLINE["10_honest_did"]["metric"] == "abs_est"

    rows = {row.statistic: row for row in compare.collect("10_honest_did")}
    headline = [
        row
        for row in rows.values()
        if compare.HEADLINE["10_honest_did"]["headline_filter"](row)
    ]
    assert {r.statistic for r in headline} >= {
        "analytic_ci_lower_M_0",
        "analytic_ci_upper_M_0",
        "ci_lower_M_0.5",
    }
    assert max(row.abs_est for row in headline) < 1e-7
    # The Stata honestdid port joins the like-for-like rows.
    assert max(row.abs_est_st for row in headline if row.abs_est_st is not None) < 1e-7
    # At M = 0 HonestDiD's cone solver is further from the closed form than
    # the native solver: the reference, not StatsPAI, carries that gap.
    assert rows["ci_lower_M_0"].abs_est > 10 * rows["analytic_ci_lower_M_0"].abs_est
    # The shipped simulated quantile is displayed, never a headline row.
    assert 1e-4 < rows["shipped_ci_lower_M_0.05"].abs_est < 1e-3


def test_honest_relmags_conditional_bridge_is_exact_and_versioned():
    """Module 21 runs the native ARP conditional set, not the R backend.

    A correct port of a finite-grid confidence set agrees exactly: both
    sides report the smallest and largest accepted grid point.
    """
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "21_honest_relmags_py.json")
    r_payload = _read_json(R_RESULTS / "21_honest_relmags_R.json")
    stata_payload = _read_json(STATA_RESULTS / "21_honest_relmags_Stata.json")
    py_rows = {row["statistic"]: row["estimate"] for row in py_payload["rows"]}
    r_rows = {row["statistic"]: row["estimate"] for row in r_payload["rows"]}
    stata_rows = {row["statistic"]: row["estimate"] for row in stata_payload["rows"]}
    extra = stata_payload["extra"]

    assert py_payload["extra"]["backend"] == "native"
    assert py_payload["extra"]["interval"] == "arp_conditional"
    assert py_payload["extra"]["honestdid_method"] == "Conditional"
    assert r_payload["extra"]["honestdid_method"] == ["Conditional"]
    assert extra["honestdid_method"] == "Conditional"
    assert extra["stata_reference_package"] == "honestdid 1.3.0"
    assert "method(Conditional) gridPoints(1000)" in extra["stata_command"]
    assert "grid_lb(-2) grid_ub(2)" in extra["stata_command"]
    assert "R HonestDiD 0.2.8" in extra["stata_precision_note"]

    max_abs_py_r = max(abs(py_rows[k] - r_rows[k]) for k in py_rows)
    max_abs_py_stata = max(abs(py_rows[k] - stata_rows[k]) for k in py_rows)
    assert max_abs_py_r <= 1e-12
    assert max_abs_py_stata == pytest.approx(
        float(extra["stata_reference_max_abs_py_diff"]),
        abs=1e-15,
    )
    assert max_abs_py_stata <= 1e-12
    assert "21_honest_relmags" not in compare.STATA_HEADLINE_GAP_EXCEPTIONS


def test_bjs_stata_never_treated_coding_matches_r_path():
    compare = _load_compare()
    py_payload = _read_json(R_RESULTS / "16_bjs_py.json")
    r_payload = _read_json(R_RESULTS / "16_bjs_R.json")
    stata_payload = _read_json(STATA_RESULTS / "16_bjs_Stata.json")
    py_rows = {row["statistic"]: row for row in py_payload["rows"]}
    r_rows = {row["statistic"]: row for row in r_payload["rows"]}
    stata_rows = {row["statistic"]: row for row in stata_payload["rows"]}
    row = {diff.statistic: diff for diff in compare.collect("16_bjs")}["att_bjs"]

    assert row.rel_est < 1e-6
    assert py_rows["att_bjs"]["se"] is None
    assert r_rows["att_bjs"]["se"] is None
    assert stata_rows["att_bjs"]["se"] is None
    # All three sides report the overall ATT standard error under the SAME
    # statistic name, so the comparator actually joins it. Until v1.23.0
    # they were se_cluster_if / se_didimputation / se_stata_did_imputation,
    # which meant the row never joined and an 18% gap sat in the archive
    # uncompared by construction. Asserting the shared name is what stops
    # that from being reintroduced.
    assert py_rows["se_att"]["estimate"] > 0
    assert r_rows["se_att"]["estimate"] > 0
    assert stata_rows["se_att"]["estimate"] > 0
    se_row = {diff.statistic: diff for diff in compare.collect("16_bjs")}["se_att"]
    assert se_row.rel_est < 1e-6
    assert se_row.rel_est_st < 1e-6
    assert row.rel_est_st < 1e-6
    assert "stata_never_treated_coding" in py_payload["extra"]
    assert "never_treated_coding" in stata_payload["extra"]
    assert "16_bjs" not in compare.STATA_HEADLINE_GAP_EXCEPTIONS


def test_panel_sfa_three_sides_share_the_half_normal_likelihood():
    """Stata xtfrontier is run with [mu]_cons = 0 (2026-09), so its rows
    are the same Pitt-Lee half-normal model as StatsPAI and frontier::sfa;
    Stata's analytic-Hessian SEs pin the StatsPAI OIM, frontier's mleCov
    is the loose side."""
    compare = _load_compare()
    cfg, headline_rows = _headline_rows(compare, "29_panel_sfa")
    rows = {diff.statistic: diff for diff in compare.collect("29_panel_sfa")}
    stata_payload = _read_json(STATA_RESULTS / "29_panel_sfa_Stata.json")

    assert cfg["metric"] == "rel_est"
    assert {row.statistic for row in headline_rows} == {"beta_lnk", "beta_lnl"}
    assert "constraints(1)" in stata_payload["extra"]["stata_command"]
    for statistic in ("beta_intercept", "beta_lnk", "beta_lnl"):
        # Iterative ML on both sides: Stata's ml converges to ~1e-6.
        assert rows[statistic].rel_est_st < 1e-5
        assert rows[statistic].rel_se_st < 1e-5
        assert rows[statistic].rel_est < 1e-5
        assert rows[statistic].rel_se < 5e-2
    assert rows["sigma_u"].rel_est_st < 1e-5
    assert rows["sigma_v"].rel_est_st < 1e-5
    assert "29_panel_sfa" not in compare.STATA_HEADLINE_GAP_EXCEPTIONS


def test_generated_parity_tables_are_in_sync_with_comparator():
    compare = _load_compare()
    modules = sorted(
        path.stem.replace("_py", "") for path in R_RESULTS.glob("*_py.json")
    )

    assert (R_RESULTS / "parity_table.md").read_text(encoding="utf-8") == (
        compare.render_md(modules)
    )
    assert (R_RESULTS / "parity_table.tex").read_text(encoding="utf-8") == (
        compare.render_tex(modules)
    )
    assert (R_RESULTS / "parity_table_3way.md").read_text(encoding="utf-8") == (
        compare.render_md_3way(modules)
    )
    assert (R_RESULTS / "parity_table_3way.tex").read_text(encoding="utf-8") == (
        compare.render_tex_3way(modules)
    )


def test_parity_readmes_match_current_artifact_inventory():
    # The StatsPAI<->R table lists the current R-joined module inventory.
    # The historical 50_xtabond R-side gap is now closed through plm::pgmm,
    # so the readme inventory should cover every committed Python module row.
    py_numbers = {
        module.split("_", 1)[0]
        for module in _module_stems(R_RESULTS, "_py")
        if (R_RESULTS / f"{module}_R.json").exists()
    }
    stata_numbers = {
        module.split("_", 1)[0] for module in _module_stems(STATA_RESULTS, "_Stata")
    }

    r_readme = R_PARITY / "README.md"
    stata_readme = ROOT / "tests" / "stata_parity" / "README.md"

    assert py_numbers <= _readme_module_numbers(r_readme)
    assert stata_numbers == _readme_module_numbers(stata_readme)
    assert "Modules (36)" not in r_readme.read_text(encoding="utf-8")
    assert "21 of 36" not in stata_readme.read_text(encoding="utf-8")
    assert (R_PARITY / "50_xtabond.R").exists()


def test_twfe_event_study_is_three_way_machine_level_with_default_dof():
    """Module 85: sp.event_study, fixest::feols and reghdfe agree on every
    event-time SE at machine level with *default* settings.

    Until 1.24.0 sp.event_study counted only the eight event-time
    coefficients in the cluster-robust small-sample factor, so the R side
    had to be run with ssc(fixef.K = "none") and reghdfe sat a uniform
    0.28% away; the gap was reconstructed from the two K values. Both
    references count the absorbed time effects, which are not nested in
    the unit cluster (K = 8 + 9 = 17), and sp.event_study now applies the
    same nested rule, so the reconstruction is no longer needed and any
    d.f. drift on either side shows up here directly.
    """
    compare = _load_compare()
    stata = _read_json(STATA_RESULTS / "85_twfe_event_study_Stata.json")
    r_payload = _read_json(R_RESULTS / "85_twfe_event_study_R.json")
    assert stata["extra"]["stata_K"] == 17
    assert stata["extra"]["statspai_K"] == 17
    assert "fixef.K=none" not in r_payload["extra"].get("ssc", "")
    rows = {row.statistic: row for row in compare.collect("85_twfe_event_study")}
    assert len(rows) == 8
    for row in rows.values():
        assert row.rel_est < 1e-9 and row.rel_se < 1e-9, row.statistic
        assert row.rel_est_st < 1e-9 and row.rel_se_st < 1e-9, row.statistic
