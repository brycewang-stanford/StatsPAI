"""``sp.tebalance``, ``sp.matched_set_balance`` and the clustered standard
errors of ``sp.g_computation`` against Stata 18 on the same file.

``_fixtures/_generate_te_balance_Stata.do`` runs ``tebalance summarize`` /
``overid`` after ``teffects ipw``, ``teffects ra`` / ``ipwra`` with
``vce(cluster)`` and SSC ``imbalance`` 1.0.0 as black boxes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = ["x1", "x2", "x3"]


def _reference():
    out = {}
    for line in (FIX / "te_balance_Stata.txt").read_text("utf-8").splitlines():
        cells = [c.strip() for c in line.split("|")]
        split = {"overid": 3, "summ": 4, "ra": 4, "ipwra": 4, "imbalance": 3}[cells[0]]
        out[tuple(cells[:split])] = [float(c) for c in cells[split:]]
    return out


REF = _reference()


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "te_balance_data.csv")


@pytest.mark.parametrize("model", ["logit", "probit"])
@pytest.mark.parametrize("stat", ["ate", "atet"])
def test_binary_treatment_summary_and_overid(df, model, stat):
    res = sp.tebalance(
        df, "d", X, ps_model=model, estimand={"ate": "ATE", "atet": "ATT"}[stat]
    )
    for x in X:
        # observed below 1e-11; both sides solve the same score equations
        assert res.table.loc[x].tolist() == pytest.approx(
            REF["summ", model, stat, x], rel=1e-8
        )
    chi2, dof, p = REF["overid", model, stat]
    assert res.overid["df"] == dof
    # both sides minimise the same criterion; observed 6e-11
    assert res.overid["chi2"] == pytest.approx(chi2, rel=1e-8)
    assert res.overid["pvalue"] == pytest.approx(p, rel=1e-8)


def test_overid_of_base_covariates_only(df):
    cov = X + ["I(x1**2)", "x1:x2"]
    full = sp.tebalance(df, "d", cov)
    base = sp.tebalance(df, "d", cov, balance=X)
    # Stata's optimiser stops 1.7e-8 (relative) above the minimum here
    for res, key in ((full, "all"), (base, "bconly")):
        chi2, dof, _ = REF["overid", "int", key]
        assert res.overid["df"] == dof
        assert res.overid["chi2"] == pytest.approx(chi2, rel=1e-7)
        assert res.overid["chi2"] <= chi2


def test_multivalued_treatment_summary(df):
    res = sp.tebalance(df, "m", X)
    for g in (1, 2):
        for x in X:
            assert res.table.loc[(g, x)].tolist() == pytest.approx(
                REF["summ", "multi", str(g), x], rel=1e-8
            )


@pytest.mark.parametrize("vce", ["robust", "cluster cl"])
@pytest.mark.parametrize("stat", ["ate", "atet"])
@pytest.mark.parametrize(
    "spec, y, model",
    [
        ("y x1 x2 x3", "y", "linear"),
        ("yb x1 x2 x3, logit", "yb", "logit"),
        ("yc x1 x2 x3, poisson", "yc", "poisson"),
    ],
)
def test_regression_adjustment_clustered(df, vce, stat, spec, y, model):
    b, se, pom0, se0 = REF["ra", vce, stat, spec]
    res = sp.g_computation(
        df,
        y,
        "d",
        X,
        estimand={"ate": "ATE", "atet": "ATT"}[stat],
        by_arm=True,
        se_method="analytic",
        outcome_model=model,
        cluster="cl" if "cluster" in vce else None,
    )
    assert [res.estimate, res.se] == pytest.approx([b, se], rel=1e-9)
    info = res.model_info
    assert [info["pomean0"], info["pomean0_se"]] == pytest.approx([pom0, se0], rel=1e-9)


@pytest.mark.parametrize("vce", ["robust", "cluster cl"])
@pytest.mark.parametrize("stat", ["ate", "atet"])
def test_ipwra_clustered(df, vce, stat):
    b, se, _, se0 = REF["ipwra", vce, stat, "y"]
    res = sp.g_computation(
        df,
        "y",
        "d",
        X,
        estimand={"ate": "ATE", "atet": "ATT"}[stat],
        by_arm=True,
        ps_covariates=["x1", "x2"],
        se_method="analytic",
        cluster="cl" if "cluster" in vce else None,
    )
    assert [res.estimate, res.se, res.model_info["pomean0_se"]] == pytest.approx(
        [b, se, se0], rel=1e-8
    )


def test_matched_set_balance_matches_imbalance(df):
    matched = sp.matched_set_balance(df[df.mset.notna()], "d", X, strata="mset")
    # the ado stores its means in single precision (observed 3e-7)
    for x in X:
        assert matched.table.loc[x, ["dx", "dxm"]].tolist() == pytest.approx(
            REF["imbalance", "matched", x], rel=1e-6, abs=1e-12
        )


def test_imbalance_ado_counts_the_unmatched_rows_as_a_set(df):
    """The documented difference: a missing identifier is one more set there."""
    every = sp.matched_set_balance(df.fillna({"mset": -1}), "d", X, strata="mset")
    ours = sp.matched_set_balance(df, "d", X, strata="mset")
    for x in X:
        dx, dxm = REF["imbalance", "all", x]
        assert every.table.loc[x, ["dx", "dxm"]].tolist() == pytest.approx(
            [dx, dxm], rel=1e-5
        )
        assert ours.table.loc[x, "dx"] == pytest.approx(dx, rel=2e-6)
    # the sets are exact on x3, so no set has a difference in it
    assert ours.table.loc["x3", "dxm"] == pytest.approx(0.0, abs=1e-12)
