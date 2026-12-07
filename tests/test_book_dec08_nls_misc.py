"""Book-problem fixes of 2026-12-08 (nls, hettest, HAC, pcorr / corr2data,
hetregress noconstant, weighted CR2 dfadjust, lm_lin weights, xtivreg
Davidson-MacKinnon test).

Every data set is simulated here with a fixed seed. The Stata 18 numbers
come from the same rows written to CSV (``%.17g``) and read with ``import
delimited ..., asdouble``; the command is given next to each number.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

import statspai as sp
from statspai.exceptions import (
    ConvergenceWarning,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIWarning,
)

# ---------------------------------------------------------------------------
# sp.nls
# ---------------------------------------------------------------------------


def _count_data() -> pd.DataFrame:
    # every value is exactly representable in float32 (integers, k / 64)
    rng = np.random.default_rng(20261208)
    n = 400
    age = rng.integers(20, 81, n).astype(float)
    female = rng.integers(0, 2, n).astype(float)
    income = np.round(rng.gamma(2.0, 40.0, n) * 64) / 64
    eta = -3.0 + 0.04 * age - 0.0002 * age**2 + 0.3 * female + 0.004 * income
    y = rng.poisson(np.exp(eta)).astype(float)
    return pd.DataFrame(
        {"y": y, "age": age, "agesq": age**2, "female": female, "income": income}
    )


# Stata 18: nl (y = exp({b0} + {b1}*age + {b2}*agesq + {b3}*female
#               + {b4}*income)), vce(robust) eps(1e-12)   (starts at 0)
_STATA_NL_B = [
    -1.50439131491672207,
    -0.025168442327747613,
    0.000435295146854612,
    0.229779329468307036,
    0.004234221978031043,
]
_STATA_NL_SE = [
    0.948004017365434382,
    0.038353149739102241,
    0.000359626446451035,
    0.19633717043889784,
    0.001230805324938066,
]
_NL_FORMULA = "y ~ exp({b0} + {b1}*age + {b2}*agesq + {b3}*female + {b4}*income)"
_X = ["age", "agesq", "female", "income"]


def _exp_mean(p, d):
    return np.exp(p["b0"] + sum(p[f"b{j + 1}"] * d[v] for j, v in enumerate(_X)))


def test_nls_float32_columns_are_computed_in_double():
    """cameron-trivedi-count-data A1: a float32 frame gave AGE 3.6144
    against Stata's 3.6260; the callable path now upcasts."""
    d32 = _count_data().astype("float32")
    fit = sp.nls(
        _exp_mean, d32, y="y", start={f"b{j}": 0.0 for j in range(5)}, vce="robust"
    )
    # Stata's nl stops on its own parameter criterion: the two sums of
    # squares agree to 1e-15 relative, the estimates to 3e-7
    np.testing.assert_allclose(fit.params, _STATA_NL_B, rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors, _STATA_NL_SE, rtol=2e-6)
    assert fit.model_info["converged"] is True
    # Stata 18 e(rss) = 160.501949487754644
    assert fit.diagnostics["Residual SS"] == pytest.approx(160.501949487754644, 1e-12)


def test_nls_scalar_start_is_statas_default_and_overflow_is_named():
    """jones-applied-health-economics B1: start 1 overflows exp(); the error
    blamed identification. start=0 is Stata nl's default start."""
    d = _count_data()
    with pytest.raises(NumericalInstability, match="overflows at the starting"):
        sp.nls(_NL_FORMULA, d, vce="robust")
    fit = sp.nls(_NL_FORMULA, d, start=0, vce="robust")
    np.testing.assert_allclose(fit.params, _STATA_NL_B, rtol=1e-6)
    # a starting value in the braces still wins over the scalar start
    fit2 = sp.nls(_NL_FORMULA.replace("{b0}", "{b0=-1}"), d, start=0)
    assert fit2.model_info["start"]["b0"] == -1.0
    assert fit2.model_info["start"]["b1"] == 0.0


def test_nls_infinite_function_at_start_warns_about_dropped_rows():
    d = pd.DataFrame({"x": np.r_[np.linspace(0, 1, 30), 800.0]})
    d["y"] = 2.0 * np.exp(0.5 * np.minimum(d["x"], 1.0))
    with pytest.warns(StatsPAIWarning, match="infinite at the starting values on 1"):
        fit = sp.nls(
            lambda p, f: p["a"] * np.exp(p["b"] * f["x"]),
            d,
            y="y",
            start={"a": 1.0, "b": 1.0},
        )
    assert fit.data_info["nobs"] == 30
    # the 30 kept rows follow the model exactly
    np.testing.assert_allclose(fit.params, [2.0, 0.5], rtol=1e-8)


def _ces_ridge_data() -> pd.DataFrame:
    # Leontief truth y = min(k, 1.3 h): CES approaches it as rho -> infinity,
    # so the infimum of the CES sum of squares is not attained
    rng = np.random.default_rng(11)
    n = 200
    k = np.exp(rng.normal(0, 0.5, n))
    h = np.exp(0.6 * np.log(k) + rng.normal(0, 0.4, n))
    y = np.minimum(k, 1.3 * h) * np.exp(rng.normal(0, 0.3, n))
    return pd.DataFrame({"y": np.round(y, 4), "k": np.round(k, 4), "h": np.round(h, 4)})


def test_nls_flat_ridge_is_not_reported_as_converged():
    """henderson-parmeter-nonparametric A1: the CES fit stopped on a ridge
    and said converged=True."""
    d = _ces_ridge_data()
    ces = "y ~ {g}*({dl}*k^(-{r})+(1-{dl})*h^(-{r}))^(-{nu}/{r})"
    with pytest.warns(ConvergenceWarning, match="relative offset"):
        fit = sp.nls(ces, d, start={"g": 1, "dl": 0.5, "r": 0.25, "nu": 1})
    assert fit.model_info["converged"] is False
    assert fit.model_info["relative_offset"] > 1e-5
    # The reported point is not a minimum: the Leontief limit of the CES
    # family, g * min(k, c h)^nu, fits better at c = 1.465.
    m = np.minimum(d["k"], 1.465 * d["h"]).to_numpy()
    lim = optimize.least_squares(
        lambda t: d["y"].to_numpy() - t[0] * m ** t[1], [1.0, 1.0], xtol=1e-14
    )
    assert 2 * lim.cost < fit.diagnostics["Residual SS"] - 0.05


def test_nls_well_posed_fit_still_converges_quietly():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 5, size=300)
    df = pd.DataFrame({"x": x, "y": 2 + 3 * x**0.5 + rng.normal(size=300)})
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fit = sp.nls("y ~ {a} + {b} * x^{c}", df, start={"c": 1})
    assert fit.model_info["converged"] is True
    assert fit.model_info["relative_offset"] < 1e-5


# ---------------------------------------------------------------------------
# estat hettest, rhs
# ---------------------------------------------------------------------------


def _het_data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 150
    x1 = np.round(rng.uniform(1, 3, n), 3)
    x2 = np.round(rng.normal(size=n), 3)
    z = np.round(rng.uniform(0, 2, n), 3)
    y = np.round(
        0.8 * x1 - 0.5 * x2 + np.exp(0.5 * (-1 + 1.2 * z)) * rng.normal(size=n), 3
    )
    yb = (0.6 * x1 - 1.2 + x2 + np.exp(0.6 * z) * rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame({"y": y, "yb": yb, "x1": x1, "x2": x2, "z": z})


def test_hettest_rhs_is_statas_rhs_option():
    """greene-econometric-analysis B3: rhs=True was silently ignored."""
    fit = sp.regress("y ~ x1 + x2", data=_het_data())
    # Stata 18: quietly regress y x1 x2; estat hettest, rhs -> 5.19776293159003444
    out = sp.estat(fit, "hettest", rhs=True, version="normal", print_results=False)
    assert out["statistic"] == pytest.approx(5.19776293159003444, rel=1e-10)
    # estat hettest, rhs iid -> 3.89255838665916176
    out = sp.estat(fit, "hettest", rhs=True, print_results=False)
    assert out["statistic"] == pytest.approx(3.89255838665916176, rel=1e-10)
    # estat hettest (fitted values, normal) -> 1.81247465570245936
    out = sp.estat(
        fit, "hettest", variables="fitted", version="normal", print_results=False
    )
    assert out["statistic"] == pytest.approx(1.81247465570245936, rel=1e-10)


def test_hettest_rhs_conflicts_and_other_tests_refuse_it():
    fit = sp.regress("y ~ x1 + x2", data=_het_data())
    with pytest.raises(MethodIncompatibility, match="both choose"):
        sp.estat(fit, "hettest", rhs=True, variables="fitted", print_results=False)
    with pytest.raises(MethodIncompatibility, match="rhs=True is not an option"):
        sp.estat(fit, "white", rhs=True, print_results=False)


# ---------------------------------------------------------------------------
# regress HAC: truncated (Hansen-Hodrick) kernel
# ---------------------------------------------------------------------------


def _ts_data() -> pd.DataFrame:
    rng = np.random.default_rng(6)
    n = 80
    e = rng.normal(size=n + 4)
    u = e[4:] + 0.6 * e[3:-1] + 0.4 * e[2:-2] + 0.3 * e[1:-3] + 0.2 * e[:-4]
    x = np.round(rng.normal(size=n).cumsum() * 0.3, 3)
    y = np.round(0.5 + 1.2 * x + u, 3)
    return pd.DataFrame({"y": y, "x": x})


def test_hac_truncated_kernel_matches_r_sandwich_and_hayashi_formula():
    """hayashi-econometrics C4."""
    d = _ts_data()
    fit = sp.regress("y ~ x", data=d, robust="hac", hac_lags=4, hac_kernel="truncated")
    # R: sqrt(diag(sandwich::kernHAC(lm(y ~ x, d), kernel = "Truncated",
    #     bw = 4, prewhite = FALSE, adjust = FALSE)))
    np.testing.assert_allclose(
        fit.std_errors, [0.519615690845364, 0.212108294256431], rtol=1e-10
    )
    # ... adjust = TRUE is hac_small=True
    small = sp.regress(
        "y ~ x",
        data=d,
        robust="hac",
        hac_lags=4,
        hac_kernel="truncated",
        hac_small=True,
    )
    np.testing.assert_allclose(
        small.std_errors, [0.526235265873476, 0.214810419678454], rtol=1e-10
    )
    # Hayashi (6.6): S = G0 + sum_{j<=4} (Gj + Gj'), V = (X'X)^-1 S (X'X)^-1
    X = np.column_stack([np.ones(len(d)), d["x"]])
    e = d["y"] - X @ np.linalg.lstsq(X, d["y"], rcond=None)[0]
    g = X * e.to_numpy()[:, None]
    S = g.T @ g
    for j in range(1, 5):
        G = g[j:].T @ g[:-j]
        S += G + G.T
    B = np.linalg.inv(X.T @ X)
    np.testing.assert_allclose(fit.std_errors, np.sqrt(np.diag(B @ S @ B)), rtol=1e-10)
    assert fit.model_info["hac_lags"] == 4


def test_hac_truncated_kernel_warns_when_not_psd():
    from statspai.regression._hac import kernel_hac_meat

    X = np.random.default_rng(3).normal(size=(12, 2))
    with pytest.warns(StatsPAIWarning, match="not positive semi-definite"):
        meat, bw = kernel_hac_meat(
            X,
            np.ones(12),
            kernel="truncated",
            bandwidth=3.0,
            integer_lag=False,
            prewhite=0,
            const_col=None,
        )
    # the warning is true: G0 + sum_{j<=3} (Gj + Gj') has a negative eigenvalue
    S = X.T @ X
    for j in range(1, 4):
        G = X[j:].T @ X[:-j]
        S += G + G.T
    np.testing.assert_allclose(meat, S, rtol=1e-12)
    assert np.linalg.eigvalsh(S).min() < 0 and bw == 3.0


def test_hac_truncated_kernel_negative_variance_raises():
    # alternating residuals: G0 + 2 G1 < 0 for the mean
    y = np.where(np.arange(40) % 2 == 0, 1.0, -1.0) + np.linspace(0, 0.1, 40)
    with pytest.raises(MethodIncompatibility, match="negative long-run variance"):
        sp.regress(
            "y ~ 1",
            data=pd.DataFrame({"y": y}),
            robust="hac",
            hac_lags=1,
            hac_kernel="truncated",
        )


# ---------------------------------------------------------------------------
# hetregress / hetprobit without a constant
# ---------------------------------------------------------------------------


def test_hetregress_honours_a_formula_without_intercept():
    """bauwens-bayesian-dynamic C4: '0 +' got a constant anyway."""
    d = _het_data()
    fit = sp.hetregress("y ~ 0 + x1 + x2", data=d, het=["z"])
    # Stata 18: hetregress y x1 x2, noconstant het(z)
    np.testing.assert_allclose(
        fit.params,
        [
            0.855018816257225534,
            -0.513179272874335068,
            1.18251202158995272,
            -1.04849218243660536,
        ],
        rtol=1e-7,  # ML optimum; Stata stops on its own gradient tolerance
    )
    np.testing.assert_allclose(
        fit.std_errors,
        [
            0.036794521772048464,
            0.087185889610541287,
            0.238627606030660078,
            0.252564806756409688,
        ],
        rtol=1e-6,
    )
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        -217.687441527846204, rel=1e-10
    )
    # e(chi2) = 559.253020803373261 (both slopes), e(chi2_c) = 24.4200546266716
    assert fit.model_info["wald"]["chi2"] == pytest.approx(559.253020803373, rel=1e-6)
    assert fit.model_info["het_test"]["chi2"] == pytest.approx(24.4200546266716, 1e-8)
    assert "Intercept" not in fit.params.index[:2]
    same = sp.hetregress(data=d, y="y", x=["x1", "x2"], het=["z"], noconstant=True)
    np.testing.assert_allclose(same.params, fit.params, rtol=1e-12)


def test_hetregress_twostep_and_hetprobit_noconstant_match_stata():
    d = _het_data()
    two = sp.hetregress(
        "y ~ x1 + x2", data=d, het=["z"], noconstant=True, method="twostep"
    )
    # Stata 18: hetregress y x1 x2, noconstant het(z) twostep
    np.testing.assert_allclose(
        two.params,
        [
            0.854225837724584824,
            -0.541792405331184668,
            0.894391807368899228,
            -0.806557064678106617,
        ],
        rtol=1e-10,  # closed form
    )
    pr = sp.hetprobit("yb ~ x1 + x2 - 1", data=d, het="z")
    # Stata 18: hetprobit yb x1 x2, noconstant het(z)
    np.testing.assert_allclose(
        pr.params,
        [0.024572332939019084, 0.569067256497265639, 0.108438303433204764],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        pr.std_errors,
        [0.061253286340657881, 0.309427351840908693, 0.516943846002999918],
        rtol=1e-6,
    )
    assert pr.diagnostics["log_likelihood"] == pytest.approx(-94.329907854642, 1e-10)
    assert list(pr.predict(d.head(2), what="xb").shape) == [2]


# ---------------------------------------------------------------------------
# weighted CR2 with Bell-McCaffrey df; lm_lin weights
# ---------------------------------------------------------------------------


def _cluster_data() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    G = 12
    cl = np.repeat(np.arange(G), rng.integers(3, 9, G))
    n = len(cl)
    x = np.round(rng.normal(size=n) + 0.3 * rng.normal(size=G)[cl], 3)
    z = rng.binomial(1, 0.5, G)[cl].astype(float)
    w = np.round(rng.uniform(0.5, 3.0, n), 2)
    y = np.round(
        0.2 * z
        + 0.5 * x
        + 0.3 * z * x
        + rng.normal(size=n)
        + 0.5 * rng.normal(size=G)[cl],
        3,
    )
    return pd.DataFrame({"y": y, "z": z, "x": x, "w": w, "cl": cl})


@pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")
def test_cr2_dfadjust_takes_weights():
    """blair-coppock-humphreys-research-design C1."""
    d = _cluster_data()
    fit = sp.regress(
        "y ~ z + x", data=d, weights="w", cluster="cl", vce="CR2", dfadjust=True
    )
    # Stata 18: regress y z x [aw=w], vce(hc2 cl, dfadjust); r(table)
    np.testing.assert_allclose(
        fit.std_errors[["z", "x", "Intercept"]],
        [0.262466357159109209, 0.225517252516393346, 0.237119519329596185],
        rtol=1e-10,
    )
    dof = fit.diagnostics["satterthwaite_dof"]
    np.testing.assert_allclose(
        [dof["z"], dof["x"], dof["Intercept"]],
        [7.07219677812201386, 6.49240558985611305, 6.56965819001931539],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        fit.pvalues[["z", "x", "Intercept"]],
        [0.005643208337193904, 0.083618661333329417, 0.219689641749163944],
        rtol=1e-8,
    )
    # without clusters Stata's weighted HC2 df follow another convention
    with pytest.raises(MethodIncompatibility, match="weights="):
        sp.regress("y ~ z + x", data=d, weights="w", robust="hc2", dfadjust=True)


@pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")
def test_lm_lin_weights():
    """blair-coppock-humphreys-research-design C2."""
    d = _cluster_data()
    fit = sp.lm_lin(d, "y", "z", ["x"], weights="w")
    # Stata 18: summarize x [aw=w]; gen xc = x - r(mean); gen zxc = z*xc;
    #   regress y z xc zxc [aw=w], vce(hc2)   (= R estimatr::lm_lin(weights=))
    assert fit.estimate == pytest.approx(1.00939171451759813, rel=1e-12)
    assert fit.se == pytest.approx(0.227025542775982747, rel=1e-10)
    assert fit.pvalue == pytest.approx(0.000040952796078067, rel=1e-8)
    cl = sp.lm_lin(d, "y", "z", ["x"], weights="w", cluster="cl")
    # ... regress y z xc zxc [aw=w], vce(hc2 cl, dfadjust)
    assert cl.se == pytest.approx(0.275458052225256489, rel=1e-10)
    assert cl.model_info["df"] == pytest.approx(6.99393596982716836, rel=1e-10)
    assert cl.pvalue == pytest.approx(0.008035519412648708, rel=1e-8)
    # unit weights are the unweighted estimator
    ones = sp.lm_lin(d.assign(one=1.0), "y", "z", ["x"], weights="one")
    plain = sp.lm_lin(d, "y", "z", ["x"])
    assert ones.estimate == pytest.approx(plain.estimate, rel=1e-12)
    assert ones.se == pytest.approx(plain.se, rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="superpopulation"):
        sp.lm_lin(d, "y", "z", ["x"], weights="w", superpopulation=True)


# ---------------------------------------------------------------------------
# xtivreg fe: Davidson-MacKinnon test (SSC dmexogxt)
# ---------------------------------------------------------------------------


def _panel_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    g, t = 30, 5
    ids = np.repeat(np.arange(g), t)
    keep = rng.uniform(size=g * t) > 0.1  # unbalanced
    ids = ids[keep]
    n = len(ids)
    a = rng.normal(size=g)[ids]
    z1 = np.round(rng.normal(size=n) + 0.5 * a, 3)
    z2 = np.round(rng.normal(size=n), 3)
    x1 = np.round(rng.normal(size=n) + a, 3)
    u = rng.normal(size=n)
    e1 = np.round(z1 + 0.5 * z2 + 0.6 * u + rng.normal(size=n) + a, 3)
    e2 = np.round(z2 - 0.4 * z1 + 0.2 * u + rng.normal(size=n), 3)
    y = np.round(1 + 0.5 * e1 - 0.3 * e2 + x1 + 2 * a + u, 3)
    return pd.DataFrame(
        {
            "id": ids,
            "y": y,
            "x1": x1,
            "e1": e1,
            "e2": e2,
            "z1": z1,
            "z2": z2,
            "z3": np.round(rng.normal(size=n), 3),
        }
    )


def test_estat_endogenous_after_xtivreg_fe_is_dmexogxt():
    """khandker-impact-evaluation-handbook C3."""
    d = _panel_data()
    fit = sp.xtivreg(
        d,
        "y",
        "x1",
        endog=["e1", "e2"],
        instruments=["z1", "z2", "z3"],
        id="id",
        method="fe",
    )
    out = sp.estat(fit, "endogenous", print_results=False)
    # Stata 18: xtivreg y x1 (e1 e2 = z1 z2 z3), fe i(id); dmexogxt
    #   r(dmexog) = 4.536934924644772, r(df) = 2, r(df_r) = 101,
    #   r(p) = .01297703572395
    assert out["statistic"] == pytest.approx(4.536934924644772, rel=1e-10)
    assert out["df"] == (2, 101)
    assert out["pvalue"] == pytest.approx(0.01297703572395, rel=1e-9)
    one = sp.xtivreg(
        d, "y", "x1", endog=["e1"], instruments=["z1"], id="id", method="fe"
    )
    # xtivreg y x1 (e1 = z1), fe i(id); dmexogxt -> .0022212974686236, F(1,103)
    o1 = sp.estat(one, "endogenous", print_results=False)
    assert o1["statistic"] == pytest.approx(0.0022212974686236, rel=1e-8)
    assert o1["df"] == (1, 103)


def test_estat_endogenous_after_xtivreg_re_raises():
    d = _panel_data()
    fit = sp.xtivreg(
        d, "y", "x1", endog=["e1"], instruments=["z1"], id="id", method="re"
    )
    with pytest.raises(MethodIncompatibility, match="method='fe'"):
        sp.estat(fit, "endogenous", print_results=False)


# ---------------------------------------------------------------------------
# sp.pcorr / sp.corr2data edge cases (Stata parity in reference_parity/)
# ---------------------------------------------------------------------------


def test_pcorr_semipartial_square_is_r2_drop_and_bad_input_raises():
    rng = np.random.default_rng(5)
    d = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "y"])
    d["y"] += d["a"] - d["b"]
    out = sp.pcorr(d, "y", ["a", "b"])
    r2_full = sp.regress("y ~ a + b", data=d).diagnostics["R-squared"]
    r2_no_a = sp.regress("y ~ b", data=d).diagnostics["R-squared"]
    # identity: squared semipartial = drop in R-squared when a is left out
    assert out.loc["a", "semipartial_corr_sq"] == pytest.approx(r2_full - r2_no_a)
    with pytest.raises(MethodIncompatibility, match="both y and"):
        sp.pcorr(d, "y", ["y", "a"])
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.pcorr(d.assign(c=2 * d["a"]), "y", ["a", "c"])


def test_corr2data_edge_cases():
    with pytest.raises(MethodIncompatibility, match="positive semi-definite"):
        sp.corr2data(50, [[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]], seed=0)
    with pytest.raises(sp.exceptions.DataInsufficient):
        sp.corr2data(2, np.eye(2), seed=0)
    # a singular correlation matrix: the variables are exactly collinear
    df = sp.corr2data(20, [[1, 1], [1, 1]], names=["u", "v"], seed=0)
    np.testing.assert_allclose(df["u"], df["v"], atol=1e-12)
    cov = pd.DataFrame([[4.0, 1.0], [1.0, 1.0]], columns=["p", "q"])
    out = sp.corr2data(25, cov=cov, means=5.0, seed=2)
    np.testing.assert_allclose(out.cov().to_numpy(), cov.to_numpy(), atol=1e-12)
    assert list(out.columns) == ["p", "q"]
