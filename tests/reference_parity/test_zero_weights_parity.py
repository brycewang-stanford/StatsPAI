"""Rows of weight zero against R fixest / stats and Stata 18.

Every program gets the same files, in which a few rows (whole units on the
panel) have weight zero, and decides itself what to do with them. fixest,
``lm`` and Stata leave them out: they are not in ``N``, in the residual degrees
of freedom, in a small-sample factor or in the number of clusters. Until
2026-12 several functions of StatsPAI counted them, so that the coefficients
agreed and the standard errors, degrees of freedom or intervals did not.

Other programs count the row, and the functions that follow them do too (the
second half of this file): R ``interflex`` takes its cut points from all rows,
``didFF`` its bins and the number of units, ``DasGuptR`` keeps the rate of a
cell without population, and ``tmle`` / ``ltmle`` divide by all rows in
``sd(IC) / sqrt(n)``.
Fixtures: ``_fixtures/_generate_zero_weights_R.R`` and ``..._Stata.do``. The
rule itself is held by ``tests/test_weights_contract.py``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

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


# ------------------------------------------------ the reference counts the row


@pytest.mark.parametrize("vce", ["homoscedastic", "robust"])
def test_interflex_takes_its_cut_points_from_all_rows(vce):
    """And the residual degrees of freedom from the rows with a weight."""
    d, ref = read("rows"), R[f"interflex_binning_{vce}"]
    fit = sp.interflex(d, y="y", d="d", x="x", weights="w", vce=vce)
    close(fit.detail["x"], ref["x"])
    close(fit.detail["me"], ref["me"])
    n, m, k = 240, 235, 12
    # R sandwich divides one of its sums by all rows and the other by the rows
    # with a weight, so its errors shrink by m / n; the next test shows it
    slip = m / n * np.sqrt((n / (n - k)) / (m / (m - k)))
    close(fit.detail["se"] * (slip if vce == "robust" else 1), ref["se"])
    tests = fit.model_info["tests"]
    if vce == "homoscedastic":
        assert round(tests["p_wald"], 3) == ref["p_wald"]  # R prints three digits
    assert np.isfinite(tests["p_lr"])


def test_interflex_robust_errors_are_those_of_fixest():
    d, ref = read("rows"), R["linear_hc1"]
    fit = sp.interflex(d, y="y", d="d", x="x", weights="w", estimator="linear")
    se = np.sqrt(np.diag(fit.model_info["vcov"])[2:4])
    close(se, ref["fixest"])
    n, m, k = 240, 235, 4
    slip = m / n * np.sqrt((n / (n - k)) / (m / (m - k)))
    close(se * slip, ref["sandwich"])
    # the regression itself is that of the rows with a weight
    kept = d[d.w > 0]
    fit = sp.interflex(kept, y="y", d="d", x="x", weights="w", estimator="linear")
    close(se, np.sqrt(np.diag(fit.model_info["vcov"])[2:4]), 1e-10)


def test_interflex_kernel_with_rows_of_weight_zero():
    fit = sp.interflex(
        read("rows"), y="y", d="d", x="x", weights="w", estimator="kernel", bw=1.0
    )
    close(fit.detail["x"], R["interflex_kernel"]["x"])
    close(fit.detail["me"], R["interflex_kernel"]["me"])


def test_didff_bins_cover_the_units_without_weight():
    """One such unit has the highest outcomes and one the lowest."""
    p = read("panel")
    lowest = p.loc[p.bad == 1, "id"].min()
    p["y2"] = p.y + np.where(p.bad == 1, np.where(p.id == lowest, -4, 4), 0)
    kw = dict(g="first", t="t", i="id", n_bins=5, weights="w")
    fit = sp.functional_form_test(p, "y2", n_sims=200, **kw)
    close(fit.table["implied_density"], R["didff"]["density"])
    fit = sp.distributional_did(p, "y2", variance_convention="didff", **kw)
    close(fit.table["estimate"], R["distdd"]["estimate"])
    close(fit.table["se"], R["distdd"]["se"])


def test_a_cell_without_population_keeps_its_rate():
    cells = pd.DataFrame(
        {
            "group": [0] * 4 + [1] * 4,
            "cell": [1, 2, 3, 4] * 2,
            "rate": [0.1, 0.25, 0.4, 0.7, 0.15, 0.2, 0.55, 0.6],
            "size": [100, 200, 0, 50, 120, 90, 60, 40],
        }
    )
    fit = sp.kitagawa_decompose(cells, "rate", "group", "cell", weights="size")
    close(fit.composition_effect, R["kitagawa"]["size"])
    close(fit.rate_effect, R["kitagawa"]["rate"])


@pytest.mark.parametrize("y", ["yb", "y"])
def test_targeted_estimators_count_the_row(y):
    d = read("rows").assign(yb=lambda d: (d.y > 1) * 1, d2=lambda d: (d.z > 0) * 1)
    ref = R[f"tmle_{y}"]
    fit = sp.tmle(
        d,
        y,
        "d",
        ["x", "x1"],
        Q=np.column_stack([expit(0.3 * d.x), expit(0.3 * d.x + 0.5)]),
        g1W=expit(0.4 * d.x).to_numpy(),
        weights="w",
        propensity_bounds=(0.01, 0.99),
        fluctuation="per_arm",
        q_bound=5e-4,
    )
    close([fit.estimate, fit.se], [ref["psi"], ref["se"]])
    ref = R[f"ltmle_{y}"]
    fit = sp.ltmle(d, y, ["d", "d2"], [["x"], ["x1"]], weights="w")
    close(
        [fit.psi_treated, fit.psi_control, fit.ate, fit.se],
        [ref["psi1"], ref["psi0"], ref["ate"], ref["se"]],
    )
    assert fit.n_obs == len(d) == 240
    # what the row changes is n / (n - 1), and nothing else
    without = sp.ltmle(d[d.w > 0], y, ["d", "d2"], [["x"], ["x1"]], weights="w")
    close(fit.se / without.se, np.sqrt((240 / 239) / (235 / 234)), 1e-9)


@pytest.mark.parametrize("projection", [None, "empirical"])
def test_ltmle_working_model_counts_the_row(projection):
    d = read("rows").assign(yb=lambda d: (d.y > 1) * 1, d2=lambda d: (d.z > 0) * 1)
    ref = R[f"ltmle_msm_{projection or 'null'}"]
    fit = sp.ltmle_msm(
        d,
        "yb",
        ["d", "d2"],
        [["x"], ["x1"]],
        [[0, 0], [1, 0], [0, 1], [1, 1]],
        {"cumA": [0, 1, 1, 2]},
        msm_weights=projection,
        weights="w",
    )
    close(fit.coefficients["estimate"], ref["coef"])
    close(fit.coefficients["se"], ref["se"])


def test_noisy_covariates_are_cleaned_with_all_rows():
    """The principal components of the authors' method are unweighted."""
    d = read("rows")
    fit = sp.noisy_covariates(
        d,
        "y",
        "d",
        ["x", "x1", "e", "z"],
        rank=2,
        folds=np.arange(len(d)) % 3,
        weights="w",
    )
    close([fit.estimate, fit.se], [R["noisy"]["estimate"], R["noisy"]["se"]], 1e-9)
