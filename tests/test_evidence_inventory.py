"""``docs/evidence_inventory.{json,md}`` is generated, current and honest.

The inventory is the entry x configuration x output view of
``sp.validation_scope`` (2026-10-02 review, R1 / R3). It replaces a
hand-maintained point-in-time table, so the properties worth guarding are
that it cannot go stale and that its counts are what a direct query
returns.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest

import statspai as sp
from statspai.validation_scope import SCOPE_FUNCTIONS, SCOPES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_evidence_inventory.py"
JSON_OUT = ROOT / "docs" / "evidence_inventory.json"
MD_OUT = ROOT / "docs" / "evidence_inventory.md"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="source checkout only (scripts/ not installed)"
)


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("build_evidence_inventory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(builder):
    return builder.build()


def test_committed_inventory_is_current(builder, built):
    assert json.loads(JSON_OUT.read_text(encoding="utf-8")) == built, (
        "docs/evidence_inventory.json is stale: "
        "run python scripts/build_evidence_inventory.py"
    )
    assert MD_OUT.read_text(encoding="utf-8") == builder.render(built)


def test_every_scope_function_is_inventoried_over_its_whole_grid(built):
    assert set(built["functions"]) == set(SCOPE_FUNCTIONS)
    for name, inv in built["functions"].items():
        scope = SCOPES[name]
        cells = math.prod(len(scope.domains[d]) for d in scope.dimensions)
        assert inv["cells"] == cells
        assert sum(inv["overall"].values()) == cells
        for out, counts in inv["by_output"].items():
            assert sum(counts.values()) == cells, (name, out)
        assert len(inv["rows"]) == len(scope.rows)


def test_counts_agree_with_direct_queries(built):
    """Spot checks against ``sp.validation_scope`` itself, by hand."""
    reg = built["functions"]["regress"]
    # joint Wald F is pinned for classical / hc1 / hc2 / hc3 / cr1, unweighted.
    assert reg["by_output"]["joint_test"]["reference"] == 5
    direct = sp.validation_scope(function="regress", vce="hac", weights="none")
    assert direct["outputs"]["joint_test"]["status"] == "not_covered"

    sa = built["functions"]["sun_abraham"]
    # fixed shares x two summary aggregations x never-treated controls, on
    # the saturated regression (window_rule='report'), at every critical
    # value (the covariance does not depend on it).
    assert sa["by_output"]["vcov"]["reference"] == 2 * 3
    # 3 control groups (never treated, last cohort, a named cohort)
    # x 2 aggregations x 2 share conventions x 3 window rules
    # x 3 critical-value distributions (normal, t(N-K), t(G-1))
    assert sa["cells"] == 108
    # intervals with the t(G-1) limits of fixest. 'report': never treated by
    # event time (2 share conventions) and as fixest's ATT (fixed shares), the
    # other two control groups (2 x 2 aggregations x 2 shares). 'bin': one.
    # 'reference': 2 control groups x 2 x 2. Then t(N-K) for the first pair.
    # The normal default has no reference.
    assert sa["by_output"]["interval"]["reference"] == (2 + 1 + 8) + 1 + 8 + 2

    forest = built["functions"]["causal_forest"]
    # A forest is never a same-byte reference: T3 / S / B only.
    assert "reference" not in forest["by_output"]["estimate"]
    assert forest["overall"].get("covered", 0) == 0


def test_no_function_is_fully_covered_on_its_whole_grid(built):
    """The inventory exists because a function tier overstates this."""
    full = {
        name
        for name, inv in built["functions"].items()
        if inv["overall"].get("covered", 0) == inv["cells"]
    }
    # Estimate, SE and interval are compared for every covariance option of
    # these four, whose maps have one or two dimensions.
    assert full == {"biprobit", "ologit", "oprobit", "zip_model"}
    for name in full:
        assert built["functions"][name]["cells"] <= 10
        assert set(built["functions"][name]["by_output"]["interval"]) == {"reference"}
    assert len(built["functions"]) >= 14


def test_joint_covariance_evidence_is_counted_where_it_exists(built):
    """The entries whose full covariance matrix is pinned to a reference."""
    with_vcov = {
        name: inv["by_output"]["vcov"].get("reference", 0)
        for name, inv in built["functions"].items()
        if "vcov" in inv["by_output"]
    }
    assert with_vcov == {
        "callaway_santanna": 1,
        "did_imputation": 1,
        # grid cells pinned to Stata e(V) by option fixture 97
        "did_multiplegt_dyn": 26,
        "etwfe": 3,
        # x 3 critical-value distributions, which the covariance ignores
        "event_study": 1 * 3,
        "gardner_did": 1,
        # kernel and cluster covariance vs Stata qreg2 e(V), element by element
        "qreg": 2,
        "sun_abraham": 2 * 3,
        # left truncation, three covariances vs Stata e(V)
        "truncreg": 3,
    }


def test_option_fixtures_are_read_and_hashed(built):
    fixtures = built["option_fixtures"]
    on_disk = sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "tests/stata_parity/option_parity").rglob("*_Stata.json")
    )
    assert [fx["fixture"] for fx in fixtures] == on_disk
    assert len(fixtures) >= 6
    for fx in fixtures:
        assert fx["consumers"], f"{fx['fixture']} is read by no test"
        digest = hashlib.sha256((ROOT / fx["fixture"]).read_bytes()).hexdigest()
        assert fx["sha256"] == digest


def test_reliability_rates_keep_every_replication_in_the_denominator(built):
    """Coverage is covered / B with failures counted, never covered / successes."""
    rel = built["inference_reliability"]
    assert len(rel["coverage"]) >= 13
    for row in rel["coverage"]:
        assert row["rate"] == pytest.approx(row["covered"] / row["B"], abs=1e-12)
        assert row["failures"] >= 0 and row["covered"] + row["failures"] <= row["B"]
        expected_se = (row["rate"] * (1 - row["rate"]) / row["B"]) ** 0.5
        assert row["mc_se"] == pytest.approx(expected_se, abs=5e-5)


def test_reliability_flags_the_designs_that_miss_nominal(built):
    """The table must not round a real shortfall into 'covers'."""
    rows = {r["design"]: r for r in built["inference_reliability"]["coverage"]}
    plr = rows["sp.dml(model='plr') theta"]
    assert plr["rate"] == pytest.approx(0.883, abs=1e-9)
    assert plr["within_2_mc_se_of_nominal"] is False
    assert rows["sp.regress (HC1) on RCT"]["within_2_mc_se_of_nominal"] is True
    stress = built["inference_reliability"]["stress_designs"]
    weak = next(r for r in stress if "weak instrument" in r["design"])
    lo, hi = weak["documented_band"]
    assert lo <= weak["rate"] <= hi < 0.96


def test_reliability_studies_are_tabulated_from_the_stored_files(built):
    """Every study under tests/reliability/ is in the view, row for row."""
    import json as _json
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parent / "reliability"
    studies = {s["study"]: s for s in built["inference_reliability"]["studies"]}
    stored = sorted(root.glob("*_results.json"))
    assert len(stored) >= 6 and len(studies) == len(stored)
    for path in stored:
        payload = _json.loads(path.read_text(encoding="utf-8"))
        study = studies[payload["study"]]
        assert (root.parent.parent / study["script"]).exists()
        assert study["rows"], payload["study"]
        for row in study["rows"]:
            expected = (row["rate"] * (1 - row["rate"]) / row["B"]) ** 0.5
            # both numbers are stored to four decimals
            assert row["mc_se"] == pytest.approx(expected, abs=1e-4)
            assert row["nominal"] == (0.95 if row["quantity"] == "coverage" else 0.05)


def test_a_refused_fit_counts_against_the_rate(built):
    """rd_mass_points, masspoints='off', 5 support points: 969 of 1,000 refused.

    With the bandwidths that match R rdrobust (since the mass-point fix that
    floors only the pilot bandwidth), 5 support points a side leave fewer
    distinct values in the window than the local polynomial has coefficients,
    so the fit is refused instead of returning a pseudo-inverse number.
    """
    studies = {s["study"]: s for s in built["inference_reliability"]["studies"]}
    (row,) = [
        r
        for r in studies["rd_mass_points"]["rows"]
        if r["method"] == "off" and r["design"] == "n=1000, support_per_side=5"
    ]
    assert row["refused"] == 969
    # 28 of the 31 fits that ran covered; over all 1,000 that is 2.8%
    assert row["rate"] == pytest.approx(0.028, abs=1e-3)
    assert row["within_2_mc_se_of_nominal"] is False


def test_reliability_studies_flag_what_their_readme_reports(built):
    studies = {s["study"]: s for s in built["inference_reliability"]["studies"]}

    def rate(study, method, design):
        (row,) = [
            r
            for r in studies[study]["rows"]
            if r["method"] == method and r["design"] == design and r["block"] == "cells"
        ]
        return row

    row = rate("unbalanced_panel", "cs_rcs", "pattern=attrit_level, N=400")
    assert row["rate"] == pytest.approx(0.030, abs=1e-9)
    assert not row["within_2_mc_se_of_nominal"]
    assert rate("unbalanced_panel", "cs", "pattern=attrit_level, N=400")[
        "within_2_mc_se_of_nominal"
    ]
    assert rate("dml_learners", "lasso", "shape=nonlinear, n=2000")["rate"] == 0.0
    assert rate("dml_learners", "stacking", "shape=linear, n=2000")[
        "within_2_mc_se_of_nominal"
    ]


def test_joint_test_evidence_reaches_iv_and_panel(built):
    """Until 2026-10 only sp.regress had a joint-test reference."""
    with_joint = {
        name: inv["by_output"]["joint_test"].get("reference", 0)
        for name, inv in built["functions"].items()
        if "joint_test" in inv["by_output"]
    }
    assert with_joint["regress"] == 5
    assert with_joint["iv"] == with_joint["ivreg"] == 3
    assert with_joint["panel"] == 5
    panel = built["functions"]["panel"]["by_output"]["joint_test"]
    assert panel["disclosure"] == 1  # clustered, default small-sample convention
