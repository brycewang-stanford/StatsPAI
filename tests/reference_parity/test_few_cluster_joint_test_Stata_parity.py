"""``sp.test`` against Stata's ``test`` with fewer clusters than restrictions.

The covariance of the restrictions then has a lower rank than their number.
``sp.test`` used to invert it anyway and could report F = 9e18 with p = 3e-10.
Stata tests as many restrictions as the rank allows and says which it dropped.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
PANEL = pd.read_csv(FIX / "few_cluster_test_panel.csv")
STATA = pd.read_csv(FIX / "few_cluster_test_Stata.csv", na_values=["."])
ROWS = [tuple(r) for r in STATA.itertuples(index=False)]


def _fit(model, clusters):
    if model == "regress":
        return sp.regress("y ~ x0 + x1 + x2 + x3", PANEL, cluster=f"cl{clusters}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.panel(
            PANEL,
            "y ~ x0 + x1 + x2 + x3",
            entity="id",
            time="t",
            method="re",
            cluster=f"cl{clusters}",
        )


@pytest.mark.parametrize("model,clusters,hyp,stat,df,df_r,p,dropped", ROWS)
def test_joint_test_matches_stata(model, clusters, hyp, stat, df, df_r, p, dropped):
    want = [] if pd.isna(dropped) else [int(i) for i in str(dropped).split()]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = sp.test(_fit(model, clusters), hyp)
    assert out.get("constraints_dropped", []) == want
    assert out["df1"] == df
    assert any("has rank" in str(w.message) for w in seen) == bool(want)
    np.testing.assert_allclose(out["statistic"], stat, rtol=1e-7)
    if model == "regress":
        assert out["df2"] == df_r
    np.testing.assert_allclose(out["pvalue"], p, rtol=1e-6, atol=1e-300)


@pytest.mark.parametrize("clusters", [2, 3, 4])
def test_panel_leaves_out_a_model_test_that_does_not_exist(clusters):
    """``xtreg, re`` prints a missing Wald chi2 there; it was about 1e18."""
    with pytest.warns(RuntimeWarning, match="model test of all slopes"):
        fit = sp.panel(
            PANEL,
            "y ~ x0 + x1 + x2 + x3",
            entity="id",
            time="t",
            method="re",
            cluster=f"cl{clusters}",
        )
    assert "Wald chi2" not in fit.diagnostics
    assert "Prob > chi2" not in fit.diagnostics


def test_powers_of_a_year_are_all_tested():
    """Near collinearity is not a missing rank: with enough clusters the
    restrictions on year, year^2 and year^3 are kept."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {
            "yr": np.tile(np.arange(1990, 2020), 40).astype(float),
            "g": np.repeat(np.arange(40), 30),
        }
    )
    d["y"] = rng.normal(size=len(d)) + rng.normal(size=40)[d["g"]]
    fit = sp.regress("y ~ yr + I(yr**2) + I(yr**3)", d, cluster="g")
    names = [n for n in fit.params.index if "yr" in str(n)]
    out = sp.test(fit, [f"{n} = 0" for n in names])
    assert out["df1"] == 3 and "constraints_dropped" not in out
