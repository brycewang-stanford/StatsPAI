"""Book-report fixes of 2026-12-08: state space, Markov switching, DLM, factor.

Reference numbers come from Stata 18 on the same simulated data (the data
are regenerated here from fixed seeds and rounded to six decimals, which
is what was written to the CSV that Stata read). The Stata command that
produced each number is in the comment next to it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries import _mswitch_core as mcore
from statspai.timeseries._mswitch_pinned import pinned_row_se

# ---------------------------------------------------------------- data


def _local_level(scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(5)
    T = 160
    level = 3 + np.cumsum(np.sqrt(0.3) * rng.normal(size=T))
    return np.round(level + np.sqrt(2.0) * rng.normal(size=T), 6) * scale


def _two_state() -> np.ndarray:
    rng = np.random.default_rng(11)
    n = 200
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = 0.9 if s[t - 1] == 0 else 0.85
        s[t] = s[t - 1] if rng.uniform() < stay else 1 - s[t - 1]
    return np.round(np.where(s == 0, -1.0, 1.5) + rng.normal(size=n), 6)


def _three_state(P: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = 400
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(3, p=P[s[t - 1]])
    return np.array([-2.0, 0.0, 2.0])[s] + rng.normal(size=n) * 0.5


# ------------------------------------------- hamilton A1: tiny parameters


@pytest.fixture(scope="module")
def tiny_fit():
    y = _local_level(1e-3)

    def build(th):
        return {"F": 1.0, "G": 1.0, "Q": th[0], "R": th[1]}

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no false non-convergence warning
        return sp.statespace(
            y, build, [1e-7, 1e-6], init="diffuse", burn=1, param_names=["q", "r"]
        )


def test_statespace_tiny_variances_have_stata_standard_errors(tiny_fit):
    fit = tiny_fit
    # Stata 18: ucm y, model(llevel) on y = local-level series * 1e-3
    #   var(level) 3.54230189004e-07 (1.23119845800e-07)
    #   var(y)     2.05732650761e-06 (2.86851338147e-07)
    assert fit.converged
    # estimates: two optimisers stop at their own tolerances
    np.testing.assert_allclose(
        fit.params.to_numpy(), [3.54230189004e-07, 2.05732650761e-06], rtol=1e-5
    )
    # standard errors: two numerical Hessians and Stata's exact diffuse
    # start against kappa = 1e7 agree to a few parts in 1e6
    np.testing.assert_allclose(
        fit.se.to_numpy(), [1.23119845800e-07, 2.86851338147e-07], rtol=1e-4
    )


def test_statespace_tiny_scale_is_the_unit_scale_rescaled(tiny_fit):
    # the information is scale-equivariant: se(c^2 v) = c^2 se(v)
    def build(th):
        return {"F": 1.0, "G": 1.0, "Q": th[0], "R": th[1]}

    big = sp.statespace(_local_level(), build, [0.1, 1.0], init="diffuse", burn=1)
    tiny = tiny_fit
    np.testing.assert_allclose(tiny.se.to_numpy(), 1e-6 * big.se.to_numpy(), rtol=1e-4)


def test_hessian_steps_unchanged_for_unit_scale_parameters():
    from statspai.timeseries._statespace_core import hessian_steps

    def f(x):
        return float(0.5 * (x[0] ** 2 + 4.0 * x[1] ** 2))

    x = np.array([0.3, -2.5])
    # rel * max(|x|, 1): the step every existing fit used
    np.testing.assert_array_equal(hessian_steps(f, x), [1e-4, 2.5e-4])


def test_hessian_steps_shrink_inside_a_boundary():
    from statspai.timeseries._statespace_core import hessian_steps, num_hessian

    # a "variance" of 1e-6 whose log likelihood is n/2 (-log v - s/v)
    def f(x):
        v = x[0]
        if v <= 0:
            return 1e12
        return float(50.0 * (np.log(v) + 1e-6 / v))

    x = np.array([1e-6])
    h = hessian_steps(f, x)
    assert h[0] < 1e-7
    # closed form: d2/dv2 at v = s is n/2 / s^2 = 50 / 1e-12
    H = num_hessian(f, x, steps=h)
    np.testing.assert_allclose(H[0, 0], 50.0 / 1e-12, rtol=1e-4)


# --------------------------------------- shumway-stoffer D2: std_errors


def test_statespace_std_errors_is_se(tiny_fit):
    fit = tiny_fit
    pd.testing.assert_series_equal(fit.std_errors, fit.se)
    pd.testing.assert_series_equal(fit.pvalues, fit.table["pvalue"])
    tidy = fit.tidy()
    np.testing.assert_allclose(tidy["std_error"].to_numpy(), fit.se.to_numpy())


# ------------------------------------- shumway-stoffer D1: threshold vce


def _threshold_data():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"q": rng.uniform(0, 1, 300), "x": rng.normal(size=300)})
    df["y"] = 1 + 0.5 * df.x + (df.q > 0.4) * (1 + df.x) + rng.normal(size=300)
    return df


@pytest.mark.parametrize("alias", ["iid", "homoskedastic", "IID", "classical"])
def test_threshold_iid_is_ols(alias):
    df = _threshold_data()
    ols = sp.threshold("y ~ x", df, "q", vce="ols")
    alt = sp.threshold("y ~ x", df, "q", vce=alias)
    pd.testing.assert_series_equal(alt.std_errors, ols.std_errors)
    assert alt.model_info["robust"] == "nonrobust"


def test_threshold_white_is_hc0_and_ssr_is_reported():
    df = _threshold_data()
    hc0 = sp.threshold("y ~ x", df, "q", vce="hc0")
    white = sp.threshold("y ~ x", df, "q", vce="white")
    pd.testing.assert_series_equal(white.std_errors, hc0.std_errors)
    resid = hc0.data_info["residuals"]
    np.testing.assert_allclose(hc0.diagnostics["Residual SS"], float(resid @ resid))


def test_threshold_unknown_vce_still_refused():
    with pytest.raises(MethodIncompatibility):
        sp.threshold("y ~ x", _threshold_data(), "q", vce="bogus")


# ------------------------------------------ tsay A1: factor order='stata'


def _factor_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    L = np.zeros((15, 3))
    L[:3, 0], L[3:7, 1], L[7:, 2] = 0.88, 0.7, 0.5
    f = rng.normal(size=(n, 3))
    x = f @ L.T + rng.normal(size=(n, 15)) * np.sqrt(1 - (L**2).sum(1))
    return pd.DataFrame(np.round(x, 6), columns=[f"x{j}" for j in range(15)])


def test_factor_ml_stata_order():
    fa = sp.factor(_factor_data(), method="ml", n_factors=3, order="stata")
    # Stata 18: factor x0-x14, ml factors(3) tolerance(1e-10) ltolerance(1e-12)
    #   e(L) rows x0, x3, x7 and e(Ev)
    stata_L = np.array(
        [
            [0.8485607278484179, -0.0453241652012755, 0.0053130541599177],
            [0.0205916265157964, 0.6578051245010099, 0.0522075991127931],
            [-0.0265215501754748, -0.0062728526555109, 0.4994240275498104],
        ]
    )
    stata_ev = [2.290270568858392, 1.84934075197668, 2.213382511933318]
    # both programs stop the uniqueness search at their own tolerance
    np.testing.assert_allclose(
        fa.loadings.loc[["x0", "x3", "x7"]].to_numpy(), stata_L, atol=1e-7
    )
    np.testing.assert_allclose(fa.eigenvalues["eigenvalue"], stata_ev, rtol=1e-7)
    # Stata e(ll) = -36.2375595532365296
    assert fa.loglik == pytest.approx(-36.2375595532365296, rel=1e-9)


def test_factor_ml_default_order_unchanged_and_same_columns():
    df = _factor_data()
    r_order = sp.factor(df, method="ml", n_factors=3)
    st_order = sp.factor(df, method="ml", n_factors=3, order="stata")
    ss = r_order.eigenvalues["eigenvalue"].to_numpy()
    assert np.all(np.diff(ss) <= 0)  # factanal: decreasing sums of squares
    # the same three columns, permuted (Stata's 2 and 3 swap here)
    np.testing.assert_allclose(
        r_order.loadings.to_numpy()[:, [0, 2, 1]], st_order.loadings.to_numpy()
    )
    with pytest.raises(MethodIncompatibility):
        sp.factor(df, method="ml", n_factors=3, order="spss")


# ---------------------------------------- chan-koop B1: mswitch interface


@pytest.fixture(scope="module")
def ms2():
    return sp.mswitch(_two_state(), states=2, seed=0)


def test_mswitch_std_errors_match_stata_e_V(ms2):
    # Stata 18: mswitch dr y, states(2); sqrt(diag(e(V)))
    stata = [
        0.088952628938759243,
        0.106513805480661528,
        0.06481947505383738,
        0.312547384740628376,
        0.314956356855668029,
    ]
    assert list(ms2.std_errors.index) == list(ms2.theta.index)
    # Newton stops at each program's tolerance
    np.testing.assert_allclose(ms2.std_errors.to_numpy(), stata, rtol=1e-5)


def test_mswitch_tidy_matches_stata_table(ms2):
    tidy = ms2.tidy().set_index("term")
    assert list(tidy.index) == [
        "state1:const",
        "state2:const",
        "sigma",
        "p11",
        "p12",
        "p21",
        "p22",
    ]
    # Stata 18: mswitch dr y, states(2) (r(table) _diparm rows) and
    # estat transition
    stata = {
        "sigma": (0.8549157122266573, 0.0554151876818094, 0.7529200488102102),
        "p11": (0.8670165442296626, 0.036036355988185, 0.779413484158698),
        "p21": (0.1823794811833358, 0.0469654119546444, 0.1073967901141541),
        "state1:const": (-0.9918413505867398, 0.0889526289387592, -1.166185299636863),
    }
    for term, (b, se, lo) in stata.items():
        row = tidy.loc[term]
        assert row["estimate"] == pytest.approx(b, rel=1e-6), term
        assert row["std_error"] == pytest.approx(se, rel=1e-5), term
        assert row["conf_low"] == pytest.approx(lo, rel=1e-5), term
    # p12 = 1 - p11 shares its standard error (estat transition)
    assert tidy.loc["p12", "std_error"] == pytest.approx(0.036036355988185, rel=1e-5)


def test_mswitch_tidy_conf_level(ms2):
    wide = ms2.tidy(conf_level=0.99).set_index("term")
    base = ms2.tidy().set_index("term")
    # Wald row: half-width scales with the normal quantile
    ratio = (
        wide.loc["state1:const", "conf_high"] - wide.loc["state1:const", "estimate"]
    ) / (base.loc["state1:const", "conf_high"] - base.loc["state1:const", "estimate"])
    assert ratio == pytest.approx(2.5758293035489 / 1.959963984540054, rel=1e-10)
    with pytest.raises(MethodIncompatibility):
        ms2.tidy(conf_level=1.5)
    pd.testing.assert_frame_equal(ms2.coef_table, ms2.params)


# ------------------------------------ tsay-chen B1: zero reference entry


def test_pinned_row_rewrite_equals_estimation_scale_on_interior_rows():
    # invariance: writing a row against its largest entry instead of the
    # last one gives the same delta-method standard errors
    P = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.1, 0.85]])
    y = _three_state(P, 3)
    fit = sp.mswitch(y, states=3, seed=0, starts=2)
    st = fit._state
    theta = fit.theta.to_numpy()
    out = pinned_row_se(st["spec"], st["data"], theta, "oim", rows=[0, 1, 2])
    ref = fit.transition_table["se"].to_numpy().reshape(3, 3)
    np.testing.assert_allclose(np.vstack([out[i] for i in range(3)]), ref, rtol=1e-7)


def test_zero_reference_row_has_positive_shared_se():
    P = np.array([[0.9, 0.0, 0.1], [0.05, 0.95, 0.0], [0.0, 0.1, 0.9]])
    y = _three_state(P, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.mswitch(y, states=3, seed=0, starts=1)
    q = fit.theta.to_numpy()[-6:].reshape(3, 2)
    assert np.all(np.abs(q[1]) >= mcore._Q_EDGE)  # p23 = 0 pins all of row 2
    tt = fit.transition_table.set_index(["from", "to"])
    se21 = tt.loc[("state2", "state1"), "se"]
    se22 = tt.loc[("state2", "state2"), "se"]
    # p21 + p22 = 1 - p23 with p23 held at 0: one free direction, one SE
    assert se21 > 0 and np.isfinite(se21)
    assert se21 == pytest.approx(se22, rel=1e-8)
    lo, hi = tt.loc[("state2", "state1"), ["ci_lower", "ci_upper"]]
    assert lo < tt.loc[("state2", "state1"), "estimate"] < hi
    assert np.isnan(tt.loc[("state2", "state3"), "se"])  # at 0: no SE


# --------------------------------------------- chan-koop B2: dlm OIM SEs


def test_dlm_variance_standard_errors_match_stata_ucm():
    fit = sp.dlm("y ~ 1", pd.DataFrame({"y": _local_level()}))
    # Stata 18: ucm y, model(llevel)
    #   var(level) .354230189003911 (.1231198457980436)
    #              CI [.1129197254576204, .5955406525502015]
    #   var(y)     2.057326507608815 (.2868513381378774)
    #              CI [1.495108215941454, 2.619544799276175]
    v = fit.variances
    np.testing.assert_allclose(
        v["estimate"].to_numpy(), [2.057326507608815, 0.354230189003911], rtol=1e-5
    )
    # numerical Hessians in both programs; R dlm's diffuse first date
    np.testing.assert_allclose(
        v["se"].to_numpy(), [0.2868513381378774, 0.1231198457980436], rtol=1e-4
    )
    np.testing.assert_allclose(
        v["lower"].to_numpy(), [1.495108215941454, 0.1129197254576204], rtol=1e-4
    )
    tidy = fit.tidy()
    assert list(tidy["term"]) == ["obs", "state:Intercept"]
    # Stata's one-sided p of var(level): .0020066344546407
    assert tidy["p_value"].iloc[1] == pytest.approx(0.0020066344546407, rel=1e-3)
    pd.testing.assert_series_equal(fit.last_coefficients, fit.params)


def test_dlm_fixed_variance_has_no_standard_error():
    df = pd.DataFrame({"y": _local_level()})
    fit = sp.dlm("y ~ 1", df, obs_var=2.0)
    assert np.isnan(fit.variances.loc["obs", "se"])
    assert np.isfinite(fit.variances.loc["state:Intercept", "se"])


def test_dlm_gibbs_tidy_uses_posterior_sd():
    df = pd.DataFrame({"y": _local_level()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # short chain: slow-mixing warning
        fit = sp.dlm("y ~ 1", df, method="gibbs", draws=300, burnin=100, seed=1)
    tidy = fit.tidy()
    np.testing.assert_allclose(tidy["std_error"], fit.variances["sd"])
    np.testing.assert_allclose(tidy["conf_low"], fit.variances["lower"])


# -------------------------- mcnulty D3: tidy() from a coefficient table


def test_path_analysis_tidy_reads_its_parameter_table():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    m = 0.5 * x + rng.normal(size=300)
    y = 0.3 * m + 0.2 * x + rng.normal(size=300)
    df = pd.DataFrame({"x": x, "m": m, "y": y})
    fit = sp.path_analysis("m ~ a*x\ny ~ b*m + x\nind := a*b", df)
    tidy = fit.tidy()
    assert list(tidy["term"][:3]) == ["m ~ x", "y ~ m", "y ~ x"]
    assert tidy["term"].iloc[-1] == "ind := a*b"
    np.testing.assert_allclose(tidy["estimate"], fit.params["est"])
    np.testing.assert_allclose(tidy["std_error"], fit.params["se"])
    np.testing.assert_allclose(tidy["conf_low"], fit.params["ci_lower"])
    # with a level: the Wald interval est -/+ z se
    t90 = fit.tidy(conf_level=0.9)
    np.testing.assert_allclose(
        t90["conf_high"], fit.params["est"] + 1.6448536269514722 * fit.params["se"]
    )
