"""Book problem reports of 2026-12-05 on the VAR / VECM suite.

Reference numbers come from Stata 18 and R ``vars`` run on the same data
(the data are generated below with fixed seeds and were written to CSV with
full precision, then read with ``import delimited, asdouble`` / ``read.csv``).
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _b1_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.standard_normal((50, 3)), columns=["y1", "y2", "z"])


def _granger_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    T = 60
    e = rng.normal(size=(T, 2))
    a = np.zeros((T, 2))
    for t in range(1, T):
        a[t, 0] = 0.5 * a[t - 1, 0] + e[t, 0]
        a[t, 1] = 0.3 * a[t - 1, 1] + 0.4 * a[t - 1, 0] + e[t, 1]
    return pd.DataFrame(a, columns=["x", "y"])


def _vec_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 120
    c = np.cumsum(rng.normal(size=n))
    w = np.cumsum(rng.normal(size=n))
    return pd.DataFrame(
        {
            "y": c + rng.normal(scale=0.5, size=n) + 0.3 * w,
            "x": 0.5 * c + rng.normal(scale=0.5, size=n),
            "w": w + rng.standard_t(4, size=n) * 0.3,
        }
    )


# --------------------------------------------- becketti B1: exog sample
def test_missing_exog_in_a_lag_row_keeps_the_observation():
    # Stata 18: var y1 y2, lags(1 2) exog(z) with z[1] missing -> e(N) = 48
    d = _b1_data()
    d.loc[0, "z"] = np.nan
    fit = sp.var(d, ["y1", "y2"], lags=2, exog=["z"])
    assert fit.n_obs == 48
    # e(b) of the same Stata call; 1e-9 = CSV round trip at 17 digits
    assert fit.params["y1:z"] == pytest.approx(0.230361456577, abs=1e-9)
    assert fit.params["y1:_cons"] == pytest.approx(-0.308174015695, abs=1e-9)
    assert fit.params["y2:L2.y2"] == pytest.approx(-0.165562345889, abs=1e-9)


def test_missing_exog_in_first_estimation_row_supplies_the_lag():
    # Stata 18: z[1] = 0.5, z[2] = . ; var y1 y2, lags(1) exog(z)
    # -> e(N) = 48, e(tmin) = 3 (row 2 is the lag of row 3)
    d = _b1_data()
    d.loc[0, "z"] = 0.5
    d.loc[1, "z"] = np.nan
    fit = sp.var(d, ["y1", "y2"], lags=1, exog=["z"])
    assert fit.n_obs == 48
    assert fit.params["y1:L1.y1"] == pytest.approx(-0.112876540783, abs=1e-9)
    assert fit.params["y2:z"] == pytest.approx(-0.066256500050, abs=1e-9)


def test_interior_missing_exog_is_refused():
    d = _b1_data()
    d.loc[20, "z"] = np.nan
    with pytest.raises(MethodIncompatibility, match="N_gaps"):
        sp.var(d, ["y1", "y2"], lags=1, exog=["z"])


# ----------------------------------- shumway C1 / bekes C1: forecast exog
def test_forecast_with_future_exog_matches_stata_fcast():
    # Stata 18: z[51..53] = 0.1, 0.2, -0.3; var y1 y2, lags(1 2) exog(z);
    # fcast compute f_, step(3) nose
    d = _b1_data()
    d.loc[0, "z"] = np.nan
    fit = sp.var(d, ["y1", "y2"], lags=2, exog=["z"])
    fc = fit.forecast(3, exog=np.array([[0.1], [0.2], [-0.3]]))
    np.testing.assert_allclose(
        fc["y1"], [-0.266908170259, -0.048657515478, -0.411011534961], atol=1e-9
    )
    np.testing.assert_allclose(
        fc["y2"], [0.408631108293, 0.256081329174, 0.130220253485], atol=1e-9
    )


def test_forecast_with_future_exog_matches_vars_predict_dumvar():
    # R vars 1.6: VAR(d[2:50, y], p=2, type='const', exogen=z);
    # predict(n.ahead=3, dumvar=c(0.1, 0.2, -0.3))
    d = _b1_data().iloc[1:]
    fit = sp.var(d, ["y1", "y2"], lags=2, exog=["z"], se_df="r")
    fc = fit.forecast(3, exog=pd.DataFrame({"z": [0.1, 0.2, -0.3]}))
    np.testing.assert_allclose(
        fc["y1"],
        [-0.3898433990499679, -0.0967238358503185, -0.4483923278784652],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        fc["y1_upper"],
        [1.83033979231666, 2.14734117626188, 1.83129340569608],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        fc["y2_upper"],
        [2.04602818122015, 1.92738451096307, 1.83973103737444],
        atol=1e-9,
    )


def test_forecast_exog_is_required_and_checked():
    d = _b1_data().iloc[1:]
    fit = sp.var(d, ["y1", "y2"], lags=1, exog=["z"])
    with pytest.raises(MethodIncompatibility, match="exogenous"):
        fit.forecast(2)
    with pytest.raises(MethodIncompatibility, match="shape"):
        fit.forecast(2, exog=[0.1, 0.2, 0.3])
    with pytest.raises(MethodIncompatibility, match="lacks"):
        fit.forecast(2, exog=pd.DataFrame({"q": [0.1, 0.2]}))
    with pytest.raises(MethodIncompatibility, match="param_uncertainty"):
        fit.forecast(2, exog=[0.1, 0.2], param_uncertainty=True)
    plain = sp.var(d, ["y1", "y2"], lags=1)
    with pytest.raises(MethodIncompatibility, match="no exogenous"):
        plain.forecast(2, exog=[0.1, 0.2])


# ------------------------------------------- shumway B1: trend origin
def test_trend_origin_shifts_only_the_constant_vs_vars():
    # R vars: VAR(y + 1, p = 2, type = 'both') -> y1: const 1.36418008901963539,
    # trend -0.00897697632567689; identity _cons(sp) = _cons(vars) + p * trend
    d = _b1_data()[["y1", "y2"]] + 1.0
    fit = sp.var(d, ["y1", "y2"], lags=2, trend="ct")
    trend = -0.00897697632567689
    assert fit.params["y1:_trend"] == pytest.approx(trend, abs=1e-12)
    assert fit.params["y1:_cons"] == pytest.approx(
        1.36418008901963539 + 2 * trend, abs=1e-12
    )
    assert fit.params["y1:L1.y2"] == pytest.approx(0.06820954374357376, abs=1e-12)


# --------------------------------- shumway C7 / dogan 15: portmanteau
def test_portmanteau_matches_vars_serial_test():
    # R vars: VAR(d[2:50], p=2, type='const', exogen=z);
    # serial.test(lags.pt=6, type='PT.asymptotic' / 'PT.adjusted')
    d = _b1_data().iloc[1:]
    fit = sp.var(d, ["y1", "y2"], lags=2, exog=["z"])
    plain = fit.portmanteau(6)
    adj = fit.portmanteau(6, adjusted=True)
    assert plain["chi2"].iloc[0] == pytest.approx(19.55502133284, abs=1e-9)
    assert adj["chi2"].iloc[0] == pytest.approx(21.38628567548, abs=1e-9)
    assert int(plain["df"].iloc[0]) == 16
    assert plain["p"].iloc[0] == pytest.approx(0.240934004385, abs=1e-9)
    assert adj["p"].iloc[0] == pytest.approx(0.164135542756, abs=1e-9)


def test_portmanteau_uses_uncentred_residuals_like_vars():
    # R vars: VAR(y + 1, p = 1, type = 'none'); serial.test(lags.pt = 5)
    d = _b1_data()[["y1", "y2"]] + 1.0
    fit = sp.var(d, ["y1", "y2"], lags=1, trend="n")
    assert fit.portmanteau(5)["chi2"].iloc[0] == pytest.approx(
        25.5653085784827, abs=1e-9
    )
    assert fit.portmanteau(5, adjusted=True)["chi2"].iloc[0] == pytest.approx(
        27.4482457997243, abs=1e-9
    )


def test_portmanteau_needs_lags_above_the_order():
    fit = sp.var(_b1_data(), ["y1", "y2"], lags=2)
    with pytest.raises(MethodIncompatibility, match="exceed"):
        fit.portmanteau(2)


# ------------------------------------ turrell B7: granger se_df
def test_granger_se_df_matches_stata_small_dfk_and_statsmodels():
    g = _granger_data()
    # Stata 18: var y x, lags(1/2); vargranger -> chi2 13.6516219391
    default = sp.granger_causality(data=g, caused="y", causing="x", lags=2)
    assert default["chi2"] == pytest.approx(13.6516219391, abs=1e-8)
    # Stata 18: var y x, lags(1/2) small dfk; vargranger -> F 6.2373789894,
    # df_r 53, p 0.0036927691; statsmodels grangercausalitytests ssr_ftest
    # gives (6.2373789894003355, 0.0036927690519866965, 53, 2)
    small = sp.granger_causality(data=g, caused="y", causing="x", lags=2, se_df="r")
    assert small["F_stat"] == pytest.approx(6.2373789894003355, abs=1e-10)
    assert small["p_value"] == pytest.approx(0.0036927690519866965, abs=1e-12)
    assert small["df2"] == 53


def test_granger_se_df_conflicting_with_fit_is_refused():
    g = _granger_data()
    fit = sp.var(g, ["y", "x"], lags=2)
    with pytest.raises(MethodIncompatibility, match="se_df"):
        sp.granger_causality(fit, caused="y", causing="x", se_df="r")
    same = sp.granger_causality(fit, caused="y", causing="x", se_df="ml")
    assert same["chi2"] == pytest.approx(13.6516219391, abs=1e-8)


# --------------------------------------- brooks 5: varsoc noconstant
def test_varsoc_without_constant_rows_match_stata_from_lag_one():
    # Stata 18: varsoc y x, maxlag(3) noconstant (lags 1-3 only)
    t = sp.varsoc(_granger_data(), ["y", "x"], maxlag=3, trend="n")
    np.testing.assert_allclose(
        t.loc[1:, "LL"],
        [-157.4470466333, -154.8740672554, -148.6329410691],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        t.loc[2:, "LR"], [5.1459587557, 12.4822523726], atol=1e-8
    )
    np.testing.assert_allclose(
        t.loc[1:, "SBIC"], [5.8081806726, 6.0016235904, 6.0663596027], atol=1e-8
    )
    # lag 0: the zero-parameter model, LL of Y around zero with Y'Y / T
    Y = _granger_data()[["y", "x"]].to_numpy()[3:]
    T = len(Y)
    ll0 = -0.5 * T * 2 * (1 + np.log(2 * np.pi)) - 0.5 * T * np.log(
        np.linalg.det(Y.T @ Y / T)
    )
    assert t.loc[0, "LL"] == pytest.approx(ll0, rel=1e-12)


# ------------------------------------ normality: centred vs Stata's
def test_var_normality_center_option():
    g = _granger_data()
    g["y"] = g["y"] + 1.0
    fit = sp.var(g, ["y", "x"], lags=2, trend="n")
    # R vars: normality.test(VAR(..., type='none'))$jb.mul$JB -> 2.75425214421
    centred = fit.normality_test()
    assert centred.loc[centred.equation.eq("ALL"), "chi2"].iloc[0] == (
        pytest.approx(2.75425214421, abs=1e-9)
    )
    # Stata 18: var y x, lags(1/2) noconstant; varnorm -> r(jb)
    raw = fit.normality_test(center=False)
    jb = raw[raw.test == "jarque-bera"]
    np.testing.assert_allclose(
        jb["chi2"], [8.00616524, 0.76817941, 8.77434465], atol=1e-7
    )
    sk = raw[raw.test == "skewness"]
    assert sk["value"].iloc[0] == pytest.approx(0.77906743, abs=1e-7)


# --------------------------------------- becketti C3: VECM inference
def test_vec_normality_matches_stata_vecnorm():
    df = _vec_data()
    # Stata 18: vec y x w, lags(2) rank(1); vecnorm -> r(jb), r(kurtosis)
    t = sp.vec(df, ["y", "x", "w"], lags=1, rank=1).normality_test()
    jb = t[t.test == "jarque-bera"]
    np.testing.assert_allclose(
        jb["chi2"], [1.5580841, 2.0789208, 4.7112557, 8.3482606], atol=1e-6
    )
    assert list(jb["equation"]) == ["D_y", "D_x", "D_w", "ALL"]
    ku = t[t.test == "kurtosis"]
    assert ku["value"].iloc[0] == pytest.approx(2.7743645, abs=1e-6)
    # trend(rconstant): the residuals have non-zero means and Stata leaves
    # them uncentred -> r(jb) 2.71747401 1.22429519 0.87359922 4.81536842
    rc = sp.vec(df, ["y", "x", "w"], lags=1, rank=1, trend="rc").normality_test()
    np.testing.assert_allclose(
        rc[rc.test == "jarque-bera"]["chi2"],
        [2.71747401, 1.22429519, 0.87359922, 4.81536842],
        atol=1e-7,
    )


def test_vec_vcov_matches_stata_e_V_and_e_V_beta():
    df = _vec_data()
    fit = sp.vec(df, ["y", "x", "w"], lags=1, rank=1)
    V = fit.vcov
    # Stata 18: vec y x w, lags(2) rank(1); e(V)[1,1], [1,2], [6,11]
    assert V.iloc[0, 0] == pytest.approx(1.6662637402436e-02, rel=1e-9)
    assert V.iloc[0, 1] == pytest.approx(-7.8996824821643e-03, rel=1e-9)
    assert V.iloc[5, 10] == pytest.approx(1.6154611004192e-03, rel=1e-9)
    assert list(V.index[:2]) == ["D_y:L._ce1", "D_y:LD.y"]
    # identity: the diagonal is the squared standard errors
    np.testing.assert_allclose(np.diag(V), fit.std_errors**2, rtol=1e-12)
    np.testing.assert_allclose(
        fit.alpha_se["_ce1"],
        fit.std_errors[[f"D_{v}:L._ce1" for v in "yxw"]],
        rtol=1e-12,
    )
    Vb = fit.beta_vcov
    # e(V_beta)[2,2], [2,3], [3,3]; the normalised row and _cons are zero
    assert Vb.loc["_ce1:x", "_ce1:x"] == pytest.approx(2.0399471784544e-03, rel=1e-8)
    assert Vb.loc["_ce1:x", "_ce1:w"] == pytest.approx(-9.1452052137311e-04, rel=1e-8)
    assert Vb.loc["_ce1:w", "_ce1:w"] == pytest.approx(8.2222987494315e-04, rel=1e-8)
    assert Vb.loc["_ce1:y"].abs().max() == 0.0
    assert Vb.loc["_ce1:_cons"].abs().max() == 0.0


def test_vec_beta_vcov_rank_two_layout():
    # Stata 18: vec y x w, lags(2) rank(2); e(V_beta) entries for w
    fit = sp.vec(_vec_data(), ["y", "x", "w"], lags=1, rank=2)
    Vb = fit.beta_vcov
    assert Vb.loc["_ce1:w", "_ce1:w"] == pytest.approx(0.57491987, abs=1e-7)
    assert Vb.loc["_ce1:w", "_ce2:w"] == pytest.approx(0.29266298, abs=1e-7)
    assert Vb.loc["_ce2:w", "_ce2:w"] == pytest.approx(0.14908789, abs=1e-7)
    assert np.isfinite(fit.pvalues).all()
