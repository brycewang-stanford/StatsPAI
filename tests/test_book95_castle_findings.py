"""Findings of the statspai-book session on a staggered panel (2026-12-09).

A simulated panel with the shape of the castle-doctrine data: staggered
adoption, a dose-like treatment, a post indicator, a treatment date that
only the treated units have, and the outcome in levels next to its log.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.smart.recommend import _outcome_transforms, _structural_columns


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(95)
    units, years = 40, np.arange(2000, 2011)
    adopt = np.r_[np.zeros(20), rng.choice([2005, 2006, 2007, 2008], 20)]
    rows = []
    for u in range(units):
        level = rng.normal()
        for t in years:
            on = adopt[u] > 0 and t >= adopt[u]
            # the adoption year is treated for part of the year
            dose = 0.5 if (on and t == adopt[u]) else float(on)
            rows.append(
                {
                    "sid": u,
                    "year": t,
                    "dose": dose,
                    "post": float(on and t > adopt[u]),
                    "first": int(adopt[u]),
                    "treat_date": adopt[u] - 1 if adopt[u] > 0 else np.nan,
                    "x": rng.normal(),
                    "ly": level + 0.05 * (t - 2000) + 0.3 * dose + rng.normal(0, 0.3),
                }
            )
    d = pd.DataFrame(rows)
    d["y_level"] = np.exp(d["ly"])
    return d


def test_causal_question_passes_cohort_to_the_did_estimator(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = sp.causal_question(
            "dose",
            "ly",
            data=panel,
            design="did",
            time="year",
            id="sid",
            cohort="first",
        )
        got = q.estimate()
        direct = sp.did(panel, y="ly", treat="first", time="year", id="sid")
    assert got.estimate == pytest.approx(float(direct.estimate), rel=1e-12)


def test_assumption_audit_reads_the_staggered_pretrend_test(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bad = panel.copy()
        # a pre-trend only the treated units have
        bad["ly"] = bad["ly"] + 0.4 * (bad["first"] > 0) * (bad["year"] - 2000)
        result = sp.callaway_santanna(bad, y="ly", g="first", t="year", i="sid")
        audit = sp.assumption_audit(result, bad, verbose=False)
    p = result.model_info["pretrend_test"]["pvalue"]
    assert p < 0.05
    trend = [c for c in audit.checks if c.assumption == "Parallel trends"]
    assert len(trend) == 1 and trend[0].passed is False
    assert trend[0].p_value == pytest.approx(p)
    assert "Parallel trends" in audit.critical_failures
    assert audit.overall_grade not in ("A", "?")


def test_no_letter_grade_when_only_the_sample_size_was_checked():
    class _Bare:
        method = "an estimator without registered checks"
        model_info = {}
        params = pd.Series([1.0], index=["b"])
        nobs = 500
        data_info = {"nobs": 500}

    audit = sp.assumption_audit(_Bare(), verbose=False)
    assert [c.assumption for c in audit.checks] == ["Sufficient sample size"]
    assert audit.overall_grade == "?"
    assert "Not graded" in audit.summary()


def test_default_covariates_leave_out_timing_and_outcome_columns(panel):
    structural = set(_structural_columns(panel, "dose", "sid", "year"))
    assert {"post", "first", "treat_date"} <= structural
    assert "x" not in structural
    assert _outcome_transforms(panel, "ly", ["y_level", "x"]) == ["y_level"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = sp.recommend(panel, y="ly", treatment="dose", id="sid", time="year")
    left_out = [n for n in rec.summary().splitlines() if "Left out" in n]
    assert len(left_out) == 2
    assert all(name in left_out[0] for name in ("post", "first", "treat_date"))
    assert "y_level" in left_out[1]
    for item in rec.recommendations:
        for leaked in ("y_level", "post", "treat_date"):
            assert leaked not in item["code"]
