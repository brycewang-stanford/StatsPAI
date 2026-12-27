"""ATT(g, t) cells whose covariates separate the cohort: left out, as in R.

A treated unit beyond every comparison unit in some direction of the covariates
has no propensity score, so the cell has no IPW or doubly robust estimate. R
``did`` 2.5.1 gives NA there and Stata ``csdid`` 1.81 a zero with a zero
standard error (it means "not estimated"); ``sp.callaway_santanna`` used to
print a number that depended on where the logit had stopped.

A fitted score that only comes close to one is another matter: R leaves the
cell out from 0.999 on, ``csdid`` estimates it. StatsPAI estimates it with a
warning, and the number is that of ``csdid``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.did._cs_overlap import cohort_is_separated
from statspai.exceptions import AssumptionWarning, DataInsufficient

FIX = Path(__file__).parent / "_fixtures"
KW = dict(y="y", t="t", i="id", g="g")


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FIX / "cs_separation_panel.csv")


@pytest.fixture(scope="module")
def r_did():
    return pd.read_csv(FIX / "cs_separation_panel_R.csv")


def _fit(df, x, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sp.callaway_santanna(df, x=x, **{**KW, **kw})
    return res, [w for w in caught if issubclass(w.category, AssumptionWarning)]


@pytest.mark.parametrize("weights", ["none", "w"])
@pytest.mark.parametrize("method", ["dr", "ipw"])
@pytest.mark.parametrize("covariate", ["separated", "controls_apart"])
def test_cells_and_aggregates_equal_r_did(panel, r_did, covariate, method, weights):
    ref = r_did[
        (r_did["set"] == covariate)
        & (r_did["method"] == method)
        & (r_did["weights"] == weights)
    ]
    res, caught = _fit(
        panel,
        ["x", covariate],
        estimator=method,
        base_period="universal",
        weights=None if weights == "none" else weights,
    )
    cells = ref[ref["what"] == "cell"]
    # R prints the base period as 0 with no standard error; it is no estimate.
    r_na = {(g, t) for g, t, a in zip(cells.g, cells.t, cells.att) if np.isnan(a)}
    assert set(res.model_info["separated_cells"]) == r_na
    assert len(r_na) == (5 if covariate == "separated" else 0)
    assert r_na <= set(res.model_info["dropped_gt_cells"])
    assert len([w for w in caught if "separate" in str(w.message)]) == bool(r_na)

    est = cells[cells["se"].notna()].merge(
        res.detail, left_on=["g", "t"], right_on=["group", "time"], suffixes=("_R", "")
    )
    assert len(est) == cells["se"].notna().sum() == (10 if r_na else 15)
    # the logit iterations of R stop at 1e-8 in the deviance
    np.testing.assert_allclose(est["att"], est["att_R"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(est["se"], est["se_R"], rtol=1e-6)

    simple = ref[ref["what"] == "simple"].iloc[0]
    assert res.estimate == pytest.approx(simple["att"], rel=1e-6)
    assert res.se == pytest.approx(simple["se"], rel=1e-6)
    dyn = ref[(ref["what"] == "dynamic") & ref["se"].notna()].merge(
        res.model_info["event_study"],
        left_on="t",
        right_on="relative_time",
        suffixes=("_R", ""),
    )
    assert len(dyn) == 7
    np.testing.assert_allclose(dyn["att"], dyn["att_R"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(dyn["se"], dyn["se_R"], rtol=1e-6)


@pytest.mark.parametrize("estimator", ["dr", "drimp", "ipw", "ipw_abadie"])
def test_a_trait_that_only_some_treated_units_have_separates_the_cohort(
    panel, estimator
):
    """Five units of cohort 4 have it, no other unit does. That cohort goes;
    for the others the trait is constant and changes nothing."""
    res, _ = _fit(panel, ["x", "one_treated_apart"], estimator=estimator)
    without, _ = _fit(panel, ["x"], estimator=estimator)
    assert {g for g, _ in res.model_info["separated_cells"]} == {4}
    assert set(res.detail["group"]) == {3, 5}
    kept = without.detail[without.detail["group"] != 4].reset_index(drop=True)
    np.testing.assert_allclose(res.detail["att"], kept["att"], rtol=1e-9)
    np.testing.assert_allclose(res.detail["se"], kept["se"], rtol=1e-9)


def test_outcome_regression_needs_no_propensity_score(panel):
    res, _ = _fit(panel, ["x", "separated"], estimator="reg")
    assert res.model_info["separated_cells"] == []
    assert set(res.detail["group"]) == {3, 4, 5}


def test_when_every_cell_is_separated_the_error_says_so(panel):
    df = panel[panel["g"].isin([0, 4])]
    with pytest.raises(DataInsufficient, match="covariates separate the cohort"):
        sp.callaway_santanna(df, x=["separated"], **KW)


def test_a_score_close_to_one_is_estimated_as_in_csdid():
    """Ten treated, 40 comparison units, fitted score up to 0.99987. Stata
    ``csdid y z, ivar(id) time(t) gvar(g) method(dripw)`` and ``method(stdipw)``;
    R ``did`` reports "overlap condition violated" and NA."""
    df = pd.read_csv(FIX / "cs_near_overlap.csv")
    stata = {
        "dr": (1.6808023208426, 0.412769355807574),
        "ipw": (1.89285299366987, 0.417917356187502),
    }
    for estimator, (att, se) in stata.items():
        res, caught = _fit(df, ["z"], estimator=estimator)
        assert res.model_info["low_overlap_cells"] == [(2, 2)]
        assert res.model_info["separated_cells"] == []
        assert any("0.999 or more" in str(w.message) for w in caught)
        assert res.detail["att"].iloc[0] == pytest.approx(att, rel=1e-6)
        assert res.detail["se"].iloc[0] == pytest.approx(se, rel=1e-6)


def test_the_rule_against_the_order_statistics_of_one_covariate():
    """With one covariate, a treated unit is beyond every comparison unit, and
    no treated unit is on the other side, exactly when the ranges say so."""
    rng = np.random.default_rng(5)
    seen = []
    for _ in range(400):
        n1, n0 = int(rng.integers(2, 6)), int(rng.integers(3, 9))
        # few distinct values, so that ties at the border occur
        z1 = rng.integers(0, 6, n1) + 1e4
        z0 = rng.integers(0, 5, n0) + 1e4
        above = z1.min() >= z0.max() and z1.max() > z0.max()
        below = z1.max() <= z0.min() and z1.min() < z0.min()
        d = np.r_[np.ones(n1), np.zeros(n0)]
        x = np.r_[z1, z0][:, None]
        # a unit of weight zero does not count
        got = cohort_is_separated(
            np.r_[d, 1.0], np.vstack([x, [[1e4 + 99]]]), np.r_[np.ones(n1 + n0), 0.0]
        )
        assert got == (above or below)
        seen.append(got)
    assert 20 < sum(seen) < 380
