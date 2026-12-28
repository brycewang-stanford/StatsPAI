"""Rows of weight zero against R fixest / stats and Stata 18.

Every program gets the same files, in which a few rows (whole units on the
panel) have weight zero, and decides itself what to do with them. fixest,
``lm`` and Stata leave them out: they are not in ``N``, in the residual degrees
of freedom, in a small-sample factor or in the number of clusters. Until
2026-12 several functions of StatsPAI counted them, so that the coefficients
agreed and the standard errors, degrees of freedom or intervals did not.
Fixtures: ``_fixtures/_generate_zero_weights_R.R`` and ``..._Stata.do``. The
rule itself is held by ``tests/test_weights_contract.py``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "zero_weights_R.json").read_text(encoding="utf-8"))
STATA = {
    line.split()[0]: float(line.split()[1])
    for line in (FX / "zero_weights_Stata.txt").read_text(encoding="utf-8").splitlines()
}
pytestmark = pytest.mark.filterwarnings("ignore")


def read(name):
    d = pd.read_csv(FX / f"zero_weights_{name}.csv")
    assert (d.w == 0).sum() == d.bad.sum() > 0
    return d


def close(got, want, rtol=1e-6):
    np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float), rtol)


@pytest.mark.parametrize(
    "call, key",
    [
        (lambda d: sp.fast.feols("y ~ x + x1 | g", d, weights="w"), "feols_iid"),
        (
            lambda d: sp.fast.feols(
                "y ~ x + x1 | g", d, weights="w", vcov="cr1", cluster="s"
            ),
            "feols_cluster",
        ),
        (lambda d: sp.fast.fepois("count ~ x + x1 | g", d, weights="w"), "fepois"),
    ],
)
def test_fast_fixed_effects_estimators(call, key):
    fit, ref = call(read("rows")), R[key]
    assert fit.n_obs == ref["n"] == 235
    names = ["x", "x1"]
    close(fit.coef()[names], [ref["coef"][v] for v in names])
    close(fit.se()[names], [ref["se"][v] for v in names])


def by_time(fit, ref, prefix, times):
    es = fit.model_info["event_study"].set_index("relative_time").loc[times]
    close(es["att"], [ref["coef"][f"{prefix}::{k}"] for k in times])
    close(es["se"], [ref["se"][f"{prefix}::{k}"] for k in times])
    return es


def test_event_study():
    """Standard errors and t(G - 1) limits; 46 of the 48 units have a weight."""
    fit = sp.event_study(
        read("panel"),
        "y",
        treat_time="first",
        time="t",
        unit="id",
        window=(-2, 2),
        weights="w",
    )
    es = by_time(fit, R["event"], "rel", [-2, 0, 1, 2])
    assert fit.n_obs == R["event"]["n"] == 276
    crit = stats.t.ppf(0.975, R["event"]["df"])
    close(es["ci_upper"], es["att"] + crit * es["se"], 1e-9)


def test_sun_abraham():
    """Refused such data with a singular matrix before."""
    fit = sp.sun_abraham(
        read("panel"), "y", g="first", t="t", i="id", weights="w", parity="r"
    )
    by_time(fit, R["sunab"], "t", [-3, -2, 0, 1, 2])


def test_anova():
    d = read("rows")
    ref = R["anova"]
    seq = sp.anova("y ~ x + C(s)", d, typ=1, weights="w")
    # lm sums w times the squares; Stata and sp scale w to a mean of one
    close(seq["sum_sq"] * d.w[d.w > 0].mean(), ref["ss"])
    close(seq["df"], ref["df"])
    close(seq["F"].iloc[:2], ref["F"])
    close(seq["pvalue"].iloc[:2], ref["p"])
    partial = sp.anova("y ~ x + C(s)", d, weights="w")
    close(partial["sum_sq"].iloc[:2], [STATA["anova_ss_x"], STATA["anova_ss_s"]])
    close(partial["F"].iloc[:2], [STATA["anova_F_x"], STATA["anova_F_s"]])
    assert partial["df"].iloc[2] == STATA["anova_df_r"] == 231


def test_shift_share_instrument():
    """``ivregress 2sls y (x = b) [pw=w], small`` with the same instrument."""
    d = read("regions")
    shares = d[[f"s{i}" for i in range(6)]]
    shocks = pd.Series([1, -2, 0.5, 3, -1, 2], index=shares.columns)
    fit = sp.bartik(d, "y", "x", shares, shocks, weights="w")
    close(fit.params["x"], STATA["iv_b"])
    close(fit.std_errors["x"], STATA["iv_se"])
    assert fit.data_info["nobs"] == STATA["iv_n"] == 115
    assert fit.data_info["df_resid"] == STATA["iv_df"] == 113


def test_twowayfeweights():
    fit = sp.twowayfeweights(read("panel"), "y", "id", "t", "d", weights="w")
    info = fit.model_info
    close(fit.estimate, STATA["twfe_beta"])
    close(info["sigma_fe"], STATA["twfe_lb_se_te"])
    assert info["n_positive"] == STATA["twfe_n_positive"]
    twfe = R["twfe"]
    close(fit.estimate, twfe["coef"]["d"])
    close(fit.se, twfe["se"]["d"])


def test_inverse_probability_weighting_and_inequality():
    d = read("rows")
    fit = sp.ipw(d, "y", "d", ["x", "x1"], weights="w", n_bootstrap=20, seed=1)
    close(fit.estimate, STATA["ipw_b"])
    assert fit.n_obs == STATA["ipw_n"] == 235
    y, w = d.ypos.to_numpy(), d.w.to_numpy()
    close(
        sp.inequality_index(y, weights=w, index="gini", gini="population"),
        STATA["gini"],
    )
    close(sp.inequality_index(y, weights=w, index="ge1"), STATA["ge1"])


def test_raking_and_calibration():
    """``survey`` keeps the row and gives it a calibrated weight of zero."""
    d = read("rows")
    raked = sp.rake(
        d,
        {"d": {0: 0.45, 1: 0.55}, "s": {0: 0.3, 1: 0.3, 2: 0.4}},
        weight="w",
        tol=1e-12,
    )
    close(raked.calibrated_weights, R["rake"])
    linear = sp.linear_calibration(d, {"x": 5.0, "x1": 3.0}, weight="w")
    close(linear.calibrated_weights, R["calibrate"])
    for w in (raked.calibrated_weights, linear.calibrated_weights):
        np.testing.assert_array_equal(w == 0, d.bad == 1)
