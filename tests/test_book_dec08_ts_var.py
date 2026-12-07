"""Fixes from the December 2026 textbook reports (Pfaff, Tsay, Greene,
Hayashi, Chan-Koop, Bauwens): VEC small-sample divisor, exogenous and
seasonal terms in the Johansen procedure, VAR / VEC diagnostics, the ADF
sequential-t rule and rho statistic, the ERS P-test, the BVAR prior mean.

Reference numbers come from Stata 18 and R (urca 1.3, vars 1.6); the
command is quoted next to each.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

_FIX = Path(__file__).parent / "reference_parity" / "_fixtures"
COINT = pd.read_csv(_FIX / "ts_coint.csv")
COINT["d1"] = (np.arange(1, 251) == 100).astype(float)
COINT["d2"] = (np.arange(1, 251) == 180).astype(float)
DENMARK = pd.read_csv(_FIX / "probe_ts_denmark.csv")
CANADA = pd.read_csv(_FIX / "probe_ts_canada.csv")
VARS = ["y1", "y2", "y3", "w"]


# ----------------------------------------------------------------- B1
# Stata 18: import delimited ts_coint.csv, asdouble; gen t = _n; tsset t
#           vec y1 y2 y3 w, lags(3) rank(2) trend(<trend>)
# _se[D_y1:L._ce1], _se[D_y2:L2D.w] and e(df_m) = floor(parms / K)
_STATA_VEC = {
    "c": (12, 0.073271522379163026, 0.090104579836986817),
    "n": (11, 0.07426063317109978, 0.091264903846272449),
    "ct": (13, 0.073867749917065725, 0.090440912943534207),
    "rc": (11, 0.073176847646151552, 0.089982184197415965),
    "rt": (12, 0.073677542293894005, 0.090252862732390457),
}


@pytest.mark.parametrize("trend", list(_STATA_VEC))
def test_vec_se_divisor_is_stata_floor_rule(trend):
    df_m, se_ce, se_ld = _STATA_VEC[trend]
    fit = sp.vec(COINT, VARS, lags=2, rank=2, trend=trend)
    assert fit.n_params // len(VARS) == df_m
    # same data and estimator; 1e-10 covers the eigen-solver rounding
    np.testing.assert_allclose(fit.std_errors["D_y1:L._ce1"], se_ce, rtol=1e-10)
    np.testing.assert_allclose(fit.std_errors["D_y2:L2D.w"], se_ld, rtol=1e-10)
    # vcov stays consistent with the standard errors
    np.testing.assert_allclose(
        np.sqrt(np.diag(fit.vcov.to_numpy())), fit.std_errors.to_numpy(), rtol=1e-12
    )


# --------------------------------------------------------- C1 / Bauwens C3
def test_vec_exog_matches_stata_sindicators():
    # vec y1 y2 y3 w, lags(3) rank(2) trend(constant) sindicators(d1 d2)
    fit = sp.vec(COINT, VARS, lags=2, rank=2, trend="c", exog=["d1", "d2"])
    assert fit.exog_names == ["d1", "d2"]
    assert fit.n_params // 4 == 14  # e(df_m)
    np.testing.assert_allclose(fit.log_likelihood, -1535.21982354507873, rtol=1e-11)
    np.testing.assert_allclose(
        fit.params["D_y1:L._ce2"], 0.323141568652367428, rtol=1e-9
    )
    np.testing.assert_allclose(fit.params["D_y3:d1"], 0.633921685834488935, rtol=1e-9)
    np.testing.assert_allclose(
        fit.std_errors["D_y3:d1"], 1.14279675909336076, rtol=1e-9
    )
    np.testing.assert_allclose(
        fit.std_errors["D_y1:L._ce1"], 0.074746187760463517, rtol=1e-9
    )
    with pytest.raises(MethodIncompatibility, match="exogenous"):
        fit.forecast(2)


def test_johansen_exog_matches_stata_vecrank():
    # vecrank y1 y2 y3 w, lags(3) trend(constant) sindicators(d1 d2): e(trace),
    # e(k_rank)
    res = sp.johansen(COINT, VARS, lags=2, trend="c", exog=["d1", "d2"])
    np.testing.assert_allclose(
        res.test_stats,
        [
            121.777438246995331,
            58.4103737314015703,
            15.5733500324690581,
            2.5046228009570819,
        ],
        rtol=1e-10,
    )
    assert res.ic_table["params"].tolist() == [44, 51, 56, 59, 60]
    assert res.exog_names == ["d1", "d2"]


def test_johansen_season_matches_urca():
    # urca: ca.jo(denmark[, c("LRM","LRY","IBO","IDE")], type = "eigen",
    #             ecdet = "const", K = 2, spec = "longrun", season = 4)
    res = sp.johansen(DENMARK, ["LRM", "LRY", "IBO", "IDE"], lags=1, trend="rc",
                      test="maxeig", season=4)  # fmt: skip
    np.testing.assert_allclose(
        res.test_stats,
        [30.08745143783199, 10.36195001013310, 6.34273044926605, 2.35223328684899],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        res.eigenvectors[:, 0],
        [
            1.0,
            -1.03294882563405,
            5.20691866216009,
            -4.21587939004324,
            -6.05993169973078,
        ],
        rtol=1e-8,
    )
    fit = sp.vec(DENMARK, ["LRM", "LRY", "IBO", "IDE"], lags=1, rank=1,
                 trend="rc", season=4)  # fmt: skip
    np.testing.assert_allclose(
        fit.beta["_ce1"].to_numpy(), res.eigenvectors[:, 0], rtol=1e-8
    )


def test_centred_seasonals_equal_indicator_dummies_with_constant():
    # identity: with an unrestricted constant, centred dummies and 0/1
    # indicators span the same space
    d = DENMARK.copy()
    q = np.arange(len(d)) % 4
    for j in (1, 2, 3):
        d[f"q{j + 1}"] = (q == j).astype(float)
    a = sp.vec(d, ["LRM", "LRY", "IBO", "IDE"], lags=1, rank=1, season=4)
    b = sp.vec(d, ["LRM", "LRY", "IBO", "IDE"], lags=1, rank=1,
               exog=["q2", "q3", "q4"])  # fmt: skip
    np.testing.assert_allclose(a.log_likelihood, b.log_likelihood, rtol=1e-12)
    np.testing.assert_allclose(a.alpha.to_numpy(), b.alpha.to_numpy(), rtol=1e-9)
    se = "D_LRM:LD.LRY"
    np.testing.assert_allclose(a.std_errors[se], b.std_errors[se], rtol=1e-9)
    # the seasonal model forecasts (its dummies are known)
    assert a.forecast(3).shape == (3, 16)


def test_exog_input_errors():
    with pytest.raises(MethodIncompatibility, match="exog"):
        sp.vec(COINT, VARS, rank=1, exog=["nope"])
    with pytest.raises(MethodIncompatibility, match="exog"):
        sp.johansen(COINT, VARS, exog=["y1"])
    with pytest.raises(MethodIncompatibility, match="season"):
        sp.johansen(COINT, VARS, season=1)
    c = COINT.assign(one=1.0)
    with pytest.raises(MethodIncompatibility, match="linearly dependent"):
        sp.vec(c, VARS, rank=1, exog=["one"])


# ------------------------------------------------------------------ C3
def test_vec_arch_test_matches_vars_vec2var():
    # arch.test(vec2var(ca.jo(denmark[, 1:4 sans LPY], K = 2, ecdet = "none",
    #           type = "trace", spec = "transitory"), r = 1), lags.multi = 2)
    a = sp.vec(DENMARK, lags=1, rank=1, trend="c").arch_test(2)
    np.testing.assert_allclose(a.loc[0, "chi2"], 194.95893670317011, rtol=1e-9)
    assert int(a.loc[0, "df"]) == 200


def test_var_test_input_errors():
    v = sp.var(CANADA, lags=2)
    with pytest.raises(MethodIncompatibility, match="cause"):
        v.instant_causality("nope")
    with pytest.raises(MethodIncompatibility, match="cause"):
        v.instant_causality(["e", "prod", "rw", "U"])
    with pytest.raises(MethodIncompatibility, match="lags"):
        v.arch_test(0)


def test_var_autocov_identity_with_sample_fit():
    # Gamma_0 = sum_i A_i Gamma_0 ... : check the Yule-Walker identity
    # Gamma_1 = A_1 Gamma_0 + A_2 Gamma_1' for the fitted VAR(2)
    v = sp.var(CANADA.diff().dropna(), lags=2)
    g = v.autocov(lags=2)
    k = 4
    B = v._B
    A1, A2 = B[:k].T, B[k : 2 * k].T
    G0, G1, G2 = (g[i].to_numpy() for i in range(3))
    np.testing.assert_allclose(G1, A1 @ G0 + A2 @ G1.T, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(G2, A1 @ G1 + A2 @ G0, rtol=1e-9, atol=1e-12)
    # 'unbiased' scales Sigma, so every Gamma, by T / (T - m)
    gu = v.autocov(lags=0, sigma_df="unbiased")[0].to_numpy()
    m = B.shape[0]
    np.testing.assert_allclose(gu, G0 * v.n_obs / (v.n_obs - m), rtol=1e-10)


# ------------------------------------------------------------- Greene D5
def test_cointegration_result_statistic_alias():
    eg = sp.engle_granger(COINT, ["y1", "y2", "y3"], lags=2)
    assert eg.statistic == eg.test_stats
    jo = sp.johansen(COINT, VARS, lags=1)
    np.testing.assert_array_equal(jo.statistic, jo.test_stats)


# ------------------------------------------------------------ Hayashi C7
def _seqt_series():
    rng = np.random.default_rng(0)
    n = 120
    e = rng.normal(size=n)
    d = np.zeros(n)
    for t in range(2, n):
        d[t] = 0.5 * d[t - 1] - 0.3 * d[t - 2] + e[t]
    return np.cumsum(d)


def test_adf_sequential_t_and_rho_match_stata():
    # Stata 18 on the same series (tsset t):
    #   forvalues p = 12(-1)1 { regress D.y L.y L(1/`p')D.y if _n > 13
    #       keep the first p with |t| of L`p'D.y >= 1.645 }   -> p = 11
    #   regress D.y L.y L(1/11)D.y: e(N) * _b[L.y] / (1 - sum of LjD.y)
    r = sp.unitroot(_seqt_series(), lags="seqt")
    assert r.lags == 11
    assert r.lag_selection.startswith("sequential t")
    np.testing.assert_allclose(r.z_rho, -1.65069835047501723, rtol=1e-10)
    np.testing.assert_allclose(r.statistic, -0.740106603554094633, rtol=1e-10)
    assert abs(r.ic_table.loc[11, "last_lag_t"]) >= 1.645
    assert abs(r.ic_table.loc[12, "last_lag_t"]) < 1.645


def test_adf_rho_without_lags_is_n_times_rho():
    y = _seqt_series()
    r = sp.unitroot(y, lags=0)
    np.testing.assert_allclose(r.z_rho, r.n_obs * r.rho, rtol=1e-12)


def test_dfgls_still_refuses_unknown_and_adf_refuses_maic():
    with pytest.raises(MethodIncompatibility, match="dfgls"):
        sp.unitroot(_seqt_series(), lags="maic")


# ----------------------------------------------------------- Pfaff C4
@pytest.mark.parametrize(
    "series,trend,lags,max_lags,stat,lag",
    [
        # urca::ur.ers(Canada$prod, type = "P-test", model = "trend", lag.max = 4)
        ("prod", "ct", "bic", 4, 16.903081140688538, 1),
        # ur.ers(Canada$prod, type = "P-test", model = "constant", lag.max = 2)
        ("prod", "c", "bic", 2, 21.172006992019682, 1),
        # ur.ers(Canada$U, type = "P-test", model = "trend", lag.max = 1)
        ("U", "ct", 1, None, 10.234677190916692, 1),
    ],
)
def test_ers_ptest_matches_urca(series, trend, lags, max_lags, stat, lag):
    r = sp.unitroot(CANADA[series].to_numpy(), test="ers", trend=trend, lags=lags,
                    max_lags=max_lags)  # fmt: skip
    # the fixture carries 15 significant digits
    np.testing.assert_allclose(r.statistic, stat, rtol=1e-9)
    assert r.lags == lag
    assert r.test == "ERS P" and r.pvalue is None


def test_ers_ptest_without_lags_and_critical_values():
    # ur.ers(denmark$LRM, type = "P-test", model = "constant", lag.max = 0)
    r = sp.unitroot(DENMARK["LRM"].to_numpy(), test="ers", trend="c", lags=0)
    np.testing.assert_allclose(r.statistic, 33.620618255675261, rtol=1e-9)
    # T = 55: urca's second row (50 <= T < 100), ERS (1996) Table I
    assert r.critical_values == {"1%": 1.95, "5%": 3.11, "10%": 4.17}
    assert r.reject is False
    with pytest.raises(MethodIncompatibility, match="ERS"):
        sp.unitroot(DENMARK["LRM"].to_numpy(), test="ers", trend="n")


# -------------------------------------------------------- Chan-Koop C3
# Stata 18: bayes, minnfixedcovprior(mean(0, 0.5, 0.9)) rseed(20261208)
#           mcmcsize(100000) burnin(1000): var gdp infl rate, lags(1/2)
# posterior means and MCSE of the own first lags and the constants
_STATA_BVAR = {
    (0, 0): (0.33715192, 0.00017322),  # gdp:L.gdp
    (6, 0): (0.34092170, 0.00024652),  # gdp:_cons
    (1, 1): (0.45985531, 0.00017813),  # infl:L.infl
    (6, 1): (-0.08317709, 0.00021395),  # infl:_cons
    (2, 2): (0.58971056, 0.00017742),  # rate:L.rate
    (6, 2): (0.13872662, 0.00015462),  # rate:_cons
}


def test_bvar_prior_mean_matches_stata_within_mcse():
    d = pd.read_csv(_FIX / "ts_var.csv")[["gdp", "infl", "rate"]]
    r = sp.bvar(d, lags=2, prior_mean=[0.0, 0.5, 0.9])
    for (row, col), (mean, mcse) in _STATA_BVAR.items():
        # Stata samples the exactly normal posterior; ours is its closed form
        assert abs(r.coef[row, col] - mean) <= 4 * mcse, (row, col)


def test_bvar_prior_mean_forms_and_dogmatic_limit():
    d = pd.read_csv(_FIX / "ts_var.csv")[["gdp", "infl", "rate"]]
    tight = sp.bvar(d, lags=2, lambda1=1e-8, prior_mean={"infl": 0.4})
    prior = np.zeros((7, 3))
    prior[[0, 1, 2], [0, 1, 2]] = [1.0, 0.4, 1.0]
    np.testing.assert_allclose(tight.coef, prior, atol=1e-8)
    a = sp.bvar(d, lags=2, prior_mean=0.0)
    b = sp.bvar(d, lags=2, prior_mean=[0.0, 0.0, 0.0])
    np.testing.assert_array_equal(a.coef, b.coef)
    # the default is the random walk: unchanged output
    np.testing.assert_array_equal(
        sp.bvar(d, lags=2).coef, sp.bvar(d, lags=2, prior_mean=1.0).coef
    )
    with pytest.raises(MethodIncompatibility, match="prior_mean"):
        sp.bvar(d, lags=2, prior_mean=[0.0, 1.0])
    with pytest.raises(MethodIncompatibility, match="prior_mean"):
        sp.bvar(d, lags=2, prior_mean={"nope": 0.0})


def test_johansen_lrtest_season_matches_urca():
    # urca: m <- ca.jo(denmark[, c("LRM","LRY","IBO","IDE")], ecdet = "const",
    #   type = "eigen", K = 2, spec = "longrun", season = 4)
    #   blrtest(m, H = <LRM - LRY, IBO, IDE, const>, r = 1)@teststat
    #   alrtest(m, A = diag(4)[, 1:3], r = 1)@teststat
    d = DENMARK[["LRM", "LRY", "IBO", "IDE"]]
    H = np.array(
        [[1, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        float,
    )
    t = sp.johansen_lrtest(d, rank=1, lags=1, trend="rc", beta=H, season=4)
    assert t.statistic == pytest.approx(0.043170926895, rel=1e-7)
    assert t.pvalue == pytest.approx(0.835403758786, rel=1e-7)
    a = sp.johansen_lrtest(
        d, rank=1, lags=1, trend="rc", loading=np.eye(4)[:, :3], season=4
    )
    assert a.statistic == pytest.approx(2.397278655138, rel=1e-7)
