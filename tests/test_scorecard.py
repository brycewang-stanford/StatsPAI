"""``scripts/build_scorecard.py`` reports the same numbers as the parity API.

The scorecard is the page a sceptical reader is sent to, so its figures must
be the ones ``sp.parity_summary()`` / ``sp.parity_status()`` return, not a
second computation that can drift from them. The page itself is refreshed at
release (``release_gate --fix-census``) and is not compared here.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

import statspai as sp

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def scorecard():
    spec = importlib.util.spec_from_file_location(
        "statspai_build_scorecard_for_tests",
        REPO_ROOT / "scripts" / "build_scorecard.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cell(page: str, label: str) -> int:
    match = re.search(rf"^\| {re.escape(label)} \| ([\d,]+) \|", page, re.MULTILINE)
    assert match, label
    return int(match.group(1).replace(",", ""))


def test_correctness_counts_equal_the_estimator_stratum(scorecard):
    page = scorecard.render()
    stratum = sp.parity_summary()["denominators"]["estimator"]
    assert _cell(page, "Registered estimators") == stratum["total"]
    assert _cell(page, "With numerical evidence of any kind") == stratum["verified"]
    compared = _cell(
        page, "Compared on the same data with an R / Stata / author reference"
    )
    assert compared == stratum["cross_language"]
    # A T3 comparison of seed distributions is not same-number parity.
    same = _cell(page, "of which the same numbers (T2)")
    seeded = _cell(
        page, "of which seed-replicated equivalence of a random estimator (T3)"
    )
    grades = [
        sp.parity_status(r["name"]).get("evidence_grade")
        for r in scorecard._estimator_rows()
    ]
    assert seeded == grades.count("T3") > 0
    # Nor is a comparison whose outcome is a documented disagreement.
    disputed = _cell(page, "of which a documented disagreement with the reference (T4)")
    assert disputed == grades.count("T4")
    assert same + seeded + disputed == compared
    # The authors' Python package is not R or Stata.
    lang = sp.parity_summary()["estimators_by_reference_language"]
    in_r_or_stata = _cell(page, "of which with an R or a Stata reference")
    assert in_r_or_stata == lang["R_or_Stata"]
    assert in_r_or_stata + lang["other_only"] == compared


def test_rows_read_by_the_home_page_keep_their_wording(scorecard):
    """statspai.com reads these lines; a reworded one froze its counts once.

    The patterns are those of ``parseScorecard`` in ``lib/evidence-live.ts`` of
    the site. Change both together.
    """
    page = scorecard.render()
    count = r"([\d,]+)"
    version = re.search(r"package version (\d+\.\d+\.\d+)", page)
    assert version and version.group(1) == sp.__version__
    rows = {
        name: re.search(pattern, page)
        for name, pattern in {
            "estimators": rf"\| Registered estimators \| {count} \|",
            "compared": rf"\| of which with an R or a Stata reference \| {count} \|",
            "unverified": rf"\| No evidence \(`unverified`[^|]*\| {count} \|",
            "track_a": rf"Track A harness runs {count} modules on the same CSV bytes"
            rf"\s+in Python and R; {count} of them also run in Stata",
        }.items()
    }
    assert [name for name, match in rows.items() if match is None] == []
    stratum = sp.parity_summary()["denominators"]["estimator"]
    unverified = int(rows["unverified"].group(1).replace(",", ""))
    assert unverified == stratum["total"] - stratum["verified"]


def test_unverified_list_is_every_unverified_estimator(scorecard):
    rows = scorecard._estimator_rows()
    listed = {r["name"] for r in rows if r["status"] == "unverified"}
    assert listed == {
        r["name"] for r in rows if sp.parity_status(r["name"])["status"] == "unverified"
    }
    total = sp.parity_summary()["denominators"]["estimator"]
    assert len(listed) == total["total"] - total["verified"]


def test_coverage_band_is_the_coverage_suites_band(scorecard):
    from tests.coverage_monte_carlo.test_coverage import _wilson_bounds

    for draws in (300, 1000):
        assert scorecard._wilson(0.95, draws) == pytest.approx(_wilson_bounds(draws))


def test_coverage_verdicts_follow_the_committed_rates(scorecard):
    rows = json.loads(
        (scorecard.TRACK_B / "coverage_b1000.json").read_text(encoding="utf-8")
    )
    lo, hi = scorecard._wilson(0.95, 1000)
    inside = sum(lo <= r["rate"] <= hi + scorecard.UPPER_SLACK for r in rows)
    assert f"**{inside} of {len(rows)} rows inside the band.**" in "\n".join(
        scorecard._calibration()
    )


def test_speed_rows_use_the_reference_compare_perf_declares(scorecard):
    # Read ESTIMATORS without importing compare_perf: importing it creates
    # Paper-JSS/manuscript/{tables,figures}, and in a worktree that empty
    # tree turns the JSS tests' designed skips into failures.
    import ast

    tree = ast.parse(
        (REPO_ROOT / "tests" / "perf" / "compare_perf.py").read_text(encoding="utf-8")
    )
    node = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "ESTIMATORS" for t in n.targets)
    )
    estimators = ast.literal_eval(node)
    declared = {stem: meta.get("ref_side", "R") for stem, meta in estimators.items()}
    for stem, _label, _ref, side in scorecard.PERF_MODULES:
        assert declared[stem] == side, stem
