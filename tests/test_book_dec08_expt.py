"""Book problem reports of 2026-12-08: experiments, power, bounds, survey,
summary statistics (Gerber-Green, Gertler et al., McNulty, Imbens-Rubin,
Kohler-Kreuter, Murnane-Willett).

Every reference number carries the command that produced it.
"""

import itertools
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# ---------------------------------------------------------------------------
# sp.ri_test: y == treat, alternative=, perms=, prob=, null_effect=, 'ipw', 'ht'
# ---------------------------------------------------------------------------

# 22 units in 8 clusters of unequal size; blocks of clusters 1-4 and 5-8 with
# 1 and 2 treated clusters (unit probabilities 1/4 and 1/2).
RI = pd.DataFrame(
    {
        "y": [0.7, -0.98, 2.07, 1.85, 1.29, 1.61, -0.27, 1.54, 0.82, 0.51, -0.98,
              1.19, 2.31, 2.69, 1.31, 1.88, 1.18, 2.07, 3.11, 2.44, 0.96, 0.61],
        "z": [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        "x": [0.68, -1.22, 0.5, -0.36, -0.34, -1.01, 0.58, -0.03, 0.15, 0.01,
              -1.4, 0.17, 0.86, 2.05, -1.55, -0.15, -1.46, 0.08, 0.79, 1.2,
              -0.85, 0.43],
        "g": [1, 1, 2, 2, 2, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6, 6, 7, 7, 7, 8, 8],
        "blk": [1] * 10 + [2] * 12,
    }
)  # fmt: skip


def _ri_perms():
    """All 24 blocked cluster assignments, columns in the order of the R run."""
    g = RI["g"].to_numpy() - 1
    cols = []
    for a in itertools.combinations(range(4), 1):
        for b in itertools.combinations(range(4, 8), 2):
            c = np.zeros(8)
            c[list(a) + list(b)] = 1
            cols.append(c[g])
    return np.array(cols).T.astype(int)


P = _ri_perms()

# R ri2 0.5.0, permutation_matrix = P (probabilities = rowMeans(P)):
#   conduct_ri(y ~ z, ..., IPW=TRUE, sharp_hypothesis=0.3)          -> R_IPW_TAU
#   conduct_ri(y ~ z + x, ..., IPW=TRUE)                             -> R_IPW_X
#   conduct_ri(test_function=ht, ..., sharp_hypothesis=0.4)          -> R_HT_TAU
#   with ht <- function(dat) (sum(dat$y*dat$z/p) - sum(dat$y*(1-dat$z)/(1-p)))/nrow(dat)
# ($sims_df$est_sim, printed with 12 decimals)
R_IPW_TAU = [
    -0.368299120235,
    -0.218168168168,
    -1.067750000000,
    0.669880952381,
    -0.113049853372,
    0.043213213213,
    0.455994694960,
    0.679922077922,
    -0.018684210526,
    1.450164835165,
    0.701299734748,
    0.920129870130,
    0.400101010101,
    0.683846153846,
    -0.224523809524,
    1.461000000000,
    0.674848484848,
    0.982747252747,
    -0.153555555556,
    0.033076923077,
    -0.647500000000,
    0.844375000000,
    0.088222222222,
    0.261328671329,
]  # noqa: E501
R_IPW_X = [
    -0.441607729232,
    -0.627065279681,
    -1.347755767638,
    0.320918510290,
    -0.280045258317,
    -0.479373202566,
    0.487095308406,
    0.409047356618,
    -0.142806845300,
    1.277503211578,
    0.633778040349,
    0.572709334427,
    0.472204216859,
    0.417809141988,
    -0.364903225850,
    1.265095187143,
    0.641379613580,
    0.614900251016,
    -0.489824709599,
    -0.594774452644,
    -1.160210337937,
    0.355533601025,
    -0.325468241714,
    -0.450740097443,
]  # noqa: E501
R_HT_TAU = [
    -0.186363636364,
    -0.431818181818,
    -1.350000000000,
    0.979090909091,
    0.060909090909,
    -0.184545454545,
    0.926363636364,
    0.680909090909,
    -0.237272727273,
    2.091818181818,
    1.173636363636,
    0.928181818182,
    0.199090909091,
    -0.046363636364,
    -0.964545454545,
    1.364545454545,
    0.446363636364,
    0.200909090909,
    0.657272727273,
    0.411818181818,
    -0.506363636364,
    1.822727272727,
    0.904545454545,
    0.659090909091,
]  # noqa: E501
DIST_TOL = 1e-11  # R printed 12 decimals


def test_ri_test_y_equal_to_treat_runs():
    # A balance test whose statistic reads only the assignment used to crash
    # (data[[y, treat]] selected the column twice). Identity: same result as
    # with the assignment copied into a separate outcome column.
    def share(y_, d_):
        return float(d_.mean() + 0.0 * y_.sum())

    a = sp.ri_test(RI, "z", "z", stat=share, cluster="g", perms=P)
    b = sp.ri_test(RI.assign(zz=RI.z), "zz", "z", stat=share, cluster="g", perms=P)
    assert a.observed == b.observed
    np.testing.assert_array_equal(a.perm_distribution, b.perm_distribution)


def test_ri_test_ipw_matches_ri2_with_sharp_null():
    r = sp.ri_test(RI, "y", "z", stat="ipw", cluster="g", perms=P, null_effect=0.3)
    # Stata 18: gen w = z/p + (1-z)/(1-p); regress y z [aw=w] -> _b[z]
    assert r.observed == pytest.approx(1.450164835164835, abs=1e-12)
    np.testing.assert_allclose(r.perm_distribution, R_IPW_TAU, atol=DIST_TOL)
    # ri2 summary(p = "two-tailed" / "lower" / "upper"): 3/24, 23/24, 2/24
    assert (r.p_two_sided, r.p_less, r.p_greater) == pytest.approx(
        (3 / 24, 23 / 24, 2 / 24), abs=1e-15
    )
    # design probabilities are the row shares of P (ri::genprobexact)
    np.testing.assert_allclose(np.unique(r.prob), [0.25, 0.5], atol=1e-15)


def test_ri_test_ipw_with_covariates_matches_ri2():
    r = sp.ri_test(RI, "y", "z", stat="ipw", covariates=["x"], cluster="g", perms=P)
    # Stata 18: regress y z x [aw=w] -> _b[z]
    assert r.observed == pytest.approx(1.277503211577660, abs=1e-12)
    np.testing.assert_allclose(r.perm_distribution, R_IPW_X, atol=DIST_TOL)
    # ri2: two-tailed 2/24, lower 24/24, upper 1/24
    assert (r.p_two_sided, r.p_less, r.p_greater) == pytest.approx(
        (2 / 24, 1.0, 1 / 24), abs=1e-15
    )


def test_ri_test_horvitz_thompson_matches_stata_and_ri2():
    r = sp.ri_test(RI, "y", "z", stat="ht", cluster="g", perms=P, null_effect=0.4)
    # Stata 18: gen yt = y*z/p; gen yc = y*(1-z)/(1-p); total yt yc;
    #           display (_b[yt] - _b[yc]) / _N
    assert r.observed == pytest.approx(2.091818181818182, abs=1e-12)
    np.testing.assert_allclose(r.perm_distribution, R_HT_TAU, atol=DIST_TOL)
    # ri2 (sharp_hypothesis = 0.4): two-tailed 2/24, lower 1, upper 1/24
    assert (r.p_two_sided, r.p_less, r.p_greater) == pytest.approx(
        (2 / 24, 1.0, 1 / 24), abs=1e-15
    )
    # explicit probabilities give the same estimate
    p = np.where(RI.blk == 1, 0.25, 0.5)
    r2 = sp.ri_test(RI, "y", "z", stat="ht", cluster="g", perms=P, prob=p)
    assert r2.observed == pytest.approx(r.observed, abs=1e-14)


def test_ri_test_design_probabilities_without_perms():
    # complete randomization of clusters within blocks: 1/4 and 2/4 treated
    r = sp.ri_test(RI, "y", "z", stat="ht", cluster="g", strata="blk", n_perms=100)
    assert r.exact is True and r.n_perms == 24
    np.testing.assert_allclose(r.prob, np.where(RI.blk == 1, 0.25, 0.5), atol=1e-15)
    # the enumerated distribution is the one over the same 24 assignments
    u = sp.ri_test(RI, "y", "z", stat="ht", cluster="g", perms=P)
    np.testing.assert_allclose(
        np.sort(r.perm_distribution), np.sort(u.perm_distribution), atol=1e-12
    )


def test_ri_test_alternative_and_less_pvalue():
    rng = np.random.default_rng(5)
    d = rng.integers(0, 2, 40)
    df = pd.DataFrame({"y": -0.4 * d + rng.normal(size=40), "d": d})
    r = sp.ri_test(df, "y", "d", n_perms=500, seed=2)
    perm, obs = r.perm_distribution, r.observed
    assert r.p_less == pytest.approx(np.mean(perm <= obs + 1e-12 * max(1, abs(obs))))
    assert r.p_value == r.p_two_sided
    lo = sp.ri_test(df, "y", "d", n_perms=500, seed=2, alternative="less")
    assert lo.p_value == r.p_less and lo.p_one_sided == r.p_one_sided
    gr = sp.ri_test(df, "y", "d", n_perms=500, seed=2, alternative="greater")
    assert gr.p_value == r.p_one_sided
    # pickling keeps the attributes
    back = pickle.loads(pickle.dumps(lo))
    assert (back.p_less, back.alternative) == (lo.p_less, "less")
    assert "less" in lo.summary()


def test_ri_test_null_effect_equals_adjusted_outcome_test():
    # For the difference in means the sharp null tau is the zero-effect test
    # of y - tau * d (Rosenbaum); ri2's centring at tau gives the same p.
    tau = 0.25
    a = sp.ri_test(RI, "y", "z", cluster="g", perms=P, null_effect=tau)
    b = sp.ri_test(RI.assign(ya=RI.y - tau * RI.z), "ya", "z", cluster="g", perms=P)
    assert a.observed == pytest.approx(b.observed + tau, abs=1e-14)
    np.testing.assert_allclose(
        a.perm_distribution, b.perm_distribution + tau, atol=1e-14
    )
    assert a.p_two_sided == b.p_two_sided and a.p_less == b.p_less


def test_ri_test_option_errors():
    with pytest.raises(MethodIncompatibility, match="prob= is used by"):
        sp.ri_test(RI, "y", "z", prob=np.full(22, 0.5), perms=P)
    with pytest.raises(MethodIncompatibility, match="transpose"):
        sp.ri_test(RI, "y", "z", perms=P.T)
    bad = P.copy()
    bad[0, 0] = 1 - bad[0, 0]
    with pytest.raises(MethodIncompatibility, match="within a cluster"):
        sp.ri_test(RI, "y", "z", cluster="g", perms=bad)
    with pytest.raises(MethodIncompatibility, match="strictly between 0"):
        sp.ri_test(RI, "y", "z", stat="ht", prob=np.where(RI.blk == 1, 0.0, 0.5))
    with pytest.raises(ValueError, match="alternative"):
        sp.ri_test(RI, "y", "z", alternative="lower")
    with pytest.raises(MethodIncompatibility, match="null_effect"):
        sp.ri_test(RI, "z", "z", null_effect=1.0, stat=lambda y, d: d.mean())


# ---------------------------------------------------------------------------
# Manski bounds and attrition bounds
# ---------------------------------------------------------------------------


def _first_round():
    """Cell counts of Gerber-Green table 7.6 (ch07, setting 9, seed 123):
    4951 treated all observed (2741 ones); 5049 controls, 2506 observed
    (1352 ones)."""
    y_t = np.r_[np.ones(2741), np.zeros(4951 - 2741)]
    y_c = np.r_[np.ones(1352), np.zeros(2506 - 1352), np.full(5049 - 2506, np.nan)]
    return pd.DataFrame(
        {"y": np.r_[y_t, y_c], "Tr": np.r_[np.ones(4951), np.zeros(5049)]}
    )


def test_attrition_manski_bounds_match_book():
    df = _first_round()
    r = sp.attrition_bounds(df, y="y", treatment="Tr", method="manski",
                            y_lower=0, y_upper=1)  # fmt: skip
    # closed form: fill the 2543 missing controls with 1 / 0
    lo = 2741 / 4951 - (1352 + 2543) / 5049
    hi = 2741 / 4951 - 1352 / 5049
    assert (r["lower_bound"], r["upper_bound"]) == pytest.approx((lo, hi), abs=1e-14)
    # book manski2() / Stata `summarize` by cell: [-0.21781, 0.28585]
    assert r["lower_bound"] == pytest.approx(-0.21781, abs=5e-6)
    assert r["upper_bound"] == pytest.approx(0.28585, abs=5e-6)


def test_attrition_manski_support_limits():
    df = pd.DataFrame({"y": [0.2, 0.9, np.nan, 0.5, np.nan, 0.4],
                       "d": [1, 1, 1, 0, 0, 0]})  # fmt: skip
    r = sp.attrition_bounds(df, y="y", treatment="d", method="manski",
                            y_lower=0.0, y_upper=1.0)  # fmt: skip
    assert r["lower_bound"] == pytest.approx((1.1 + 0.0) / 3 - (0.9 + 1.0) / 3)
    assert r["upper_bound"] == pytest.approx((1.1 + 1.0) / 3 - (0.9 + 0.0) / 3)
    with pytest.raises(MethodIncompatibility, match="observed range"):
        sp.attrition_bounds(df, y="y", treatment="d", method="manski", y_lower=0.3)
    with pytest.raises(MethodIncompatibility, match="method='manski' only"):
        sp.attrition_bounds(df, y="y", treatment="d", y_lower=0.0)


def test_manski_bounds_warns_about_missing_outcomes():
    df = _first_round()
    with pytest.warns(UserWarning, match="attrition_bounds"):
        r = sp.manski_bounds(df, y="y", treat="Tr", y_lower=0, y_upper=1,
                             n_bootstrap=20)  # fmt: skip
    assert r.model_info["n_dropped"] == 5049 - 2506
    # still the no-assumption bounds on the observed rows: width = 1
    assert r.model_info["bound_width"] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Power: exact OLS power, per-arm rounding, cluster-size solver, correlation
# ---------------------------------------------------------------------------


def test_power_ols_exact_noncentral_f():
    # Stata 18: power rsquared 0 `=0.05/1.05', n(100 200 300) ncontrol(1)
    #           ntested(1) -> r(pss_table) (display %18.12f for n = 100)
    res = sp.power_ols(n=[100, 200, 300], effect_size=0.05**0.5, n_covariates=1)
    # tolerances: n = 100 printed to 12 digits, the others are the 8-digit table
    assert res.power[0] == pytest.approx(0.600238902390, abs=1e-11)
    assert res.power[1] == pytest.approx(0.88235884, abs=5e-9)
    assert res.power[2] == pytest.approx(0.971314, abs=5e-7)
    # With covariates: R2_R = .4 s2 / (es2 + s2), R2_F = (es2 + .4 s2) / (es2 + s2),
    # es = .3, s = 1.2; power rsquared R2_R R2_F, n(120) ncontrol(3) ntested(1)
    r = sp.power_ols(n=120, effect_size=0.3, sigma=1.2, r2_other=0.4, n_covariates=3)
    assert r.power == pytest.approx(0.938934783671, abs=1e-11)
    r = sp.power_ols(n=40, effect_size=0.3, sigma=1.2, r2_other=0.4,
                     n_covariates=3, alpha=0.01)  # fmt: skip
    assert r.power == pytest.approx(0.264198790507, abs=1e-11)
    # zero effect: power = alpha
    assert sp.power_ols(n=50, effect_size=0.0).power == pytest.approx(0.05, abs=1e-12)


def test_power_ols_solves_n_like_stata():
    # power rsquared 0 `=0.1/1.1', power(0.8) ncontrol(3) ntested(1) -> N = 81
    r = sp.power("ols", n=None, effect_size=0.1**0.5, n_covariates=3, power=0.8)
    assert r.n == 81
    with pytest.raises(MethodIncompatibility, match="n must exceed"):
        sp.power_ols(n=4, effect_size=0.3, n_covariates=3)


def test_power_rct_reports_per_arm_size():
    # Stata 18: power twomeans 7.84 6.84, sd(7.9941) power(0.8) knownsds
    #   -> N1 = N2 = 1004; with nfractional N per group 1003.1728267673
    r = sp.power("rct", n=None, effect_size=1, sigma=7.9941, power=0.8)
    assert r.params["n_per_arm"] == 1004
    assert r.params["n_total_per_arm_rounded"] == 2008
    assert r.params["n_exact"] / 2 == pytest.approx(1003.1728267673, abs=1e-8)


def test_power_cluster_rct_solvers():
    # power twomeans 7.84 6.84, sd(7.9941) power(0.8) cluster k1(50) k2(50)
    #   rho(.0406) -> M1 = 104 (nfractional 103.8102673399)
    r = sp.power("cluster_rct", n=100, cluster_size=None, effect_size=1,
                 icc=0.0406, sigma=7.9941, power=0.8)  # fmt: skip
    assert r.params["cluster_size"] == 104
    assert r.params["cluster_size_exact"] == pytest.approx(103.8102673399, abs=1e-8)
    assert r.power >= 0.8
    # ... cluster m1(105) m2(105) rho(.0406) -> K1 = K2 = 50 (49.8949501953)
    r = sp.power("cluster_rct", n=None, cluster_size=105, effect_size=1,
                 icc=0.0406, sigma=7.9941, power=0.8)  # fmt: skip
    assert r.params["n_clusters_per_arm"] == 50
    assert r.params["n_exact"] / 2 == pytest.approx(49.8949501953, abs=1e-8)
    # unattainable: the between-cluster variance caps the power
    with pytest.raises(sp.exceptions.ConvergenceFailure):
        sp.power("cluster_rct", n=4, cluster_size=None, effect_size=0.2,
                 icc=0.3, power=0.8)  # fmt: skip
    with pytest.raises(MethodIncompatibility, match="does not solve"):
        sp.power_cluster_rct(n_clusters=10, cluster_size=None, effect_size=1, icc=0.1)


def test_power_onecorrelation_dispatch():
    # power onecorrelation 0 0.3, n(50) -> 0.564367638964
    r = sp.power("onecorrelation", n=50, effect_size=0.3)
    assert r.power == pytest.approx(0.564367638964, abs=1e-11)
    # alias and the null value: power(r = 0) = alpha
    assert sp.power("correlation", n=30, effect_size=0.2, r0=0.2).power == (
        pytest.approx(0.05, abs=1e-12)
    )


# ---------------------------------------------------------------------------
# rddensity binomial windows (R rddensity 2.6 / Stata rddensity 3.0)
# ---------------------------------------------------------------------------


def test_rddensity_binomial_windows_spread_to_the_bandwidth():
    lee = sp.datasets.lee_2008_senate()
    # R rddensity 2.6: rddensity(x, h = c(5, 8))$bino (first window
    # max(XL[20], XR[20]) = 1.080003380775450; 10 * 1.08 > h, so the windows
    # are spread evenly up to h on each side)
    ref = [
        (1.08000338077545, 1.08000338077545, 20, 31, 0.160779601811988),
        (1.51555856068929, 1.84889189402262, 35, 49, 0.155656463713997),
        (2.38666892051697, 3.38666892051697, 61, 85, 0.0566032699703337),
        (5.0, 8.0, 132, 181, 0.00657268384371918),
    ]
    tab = sp.rddensity(lee, "x", h=(5, 8)).model_info["binomial_tests"]
    for (wl, wr, nl, nr, pv), k in zip(ref, (0, 1, 3, 9)):
        row = tab.iloc[k]
        assert row["half_width"] == pytest.approx(wl, rel=1e-12)
        assert row["half_width_right"] == pytest.approx(wr, rel=1e-12)
        assert (row["n_left"], row["n_right"]) == (nl, nr)
        assert row["pvalue"] == pytest.approx(pv, rel=1e-10)
    # first window beyond the bandwidth: one window (R: binoNW <- 1)
    one = sp.rddensity(lee, "x", h=1.0).model_info["binomial_tests"]
    assert len(one) == 1 and (one.loc[0, "n_left"], one.loc[0, "n_right"]) == (20, 31)


# ---------------------------------------------------------------------------
# principal_strat: compliance shares without the bootstrap
# ---------------------------------------------------------------------------


def test_principal_strat_shares_with_n_boot_zero():
    rng = np.random.default_rng(0)
    n = 2000
    z = rng.integers(0, 2, n)
    typ = rng.choice(["c", "a", "n"], n, p=[0.5, 0.2, 0.3])
    w = np.where(typ == "a", 1, np.where(typ == "n", 0, z))
    df = pd.DataFrame({"y": rng.binomial(1, 0.3 + 0.1 * w), "z": z, "w": w})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # n_boot=0 asks for no bootstrap
        r = sp.principal_strat(df, y="y", treat="z", strata="w", n_boot=0)
    sh = r.strata_proportions
    p0, p1 = df.w[df.z == 0].mean(), df.w[df.z == 1].mean()
    assert sh["always-taker / always-survivor"] == pytest.approx(p0, abs=1e-14)
    assert sh["complier"] == pytest.approx(p1 - p0, abs=1e-14)
    assert sh["never-taker / never-survivor"] == pytest.approx(1 - p1, abs=1e-14)


# ---------------------------------------------------------------------------
# Survey designs with missing values (Stata svy: complete cases)
# ---------------------------------------------------------------------------

SVY = pd.DataFrame(
    {
        "strata": [
            1,
            2,
            1,
            1,
            3,
            4,
            2,
            3,
            1,
            2,
            2,
            3,
            1,
            2,
            4,
            1,
            3,
            2,
            4,
            1,
            1,
            4,
            1,
            3,
            1,
            2,
            1,
            4,
            3,
            2,
            3,
            3,
            2,
            4,
            3,
            1,
            2,
            2,
            4,
            1,
            2,
            2,
            1,
            2,
            1,
            1,
            4,
            4,
            4,
            4,
            4,
            1,
            4,
            4,
            3,
            1,
            4,
            4,
            1,
            1,
        ],  # noqa: E501
        "psu": [
            13,
            23,
            13,
            11,
            32,
            43,
            21,
            31,
            11,
            21,
            23,
            31,
            13,
            23,
            42,
            11,
            32,
            21,
            43,
            11,
            13,
            41,
            11,
            33,
            13,
            23,
            12,
            43,
            33,
            23,
            33,
            31,
            21,
            41,
            31,
            11,
            22,
            23,
            43,
            11,
            22,
            21,
            12,
            21,
            12,
            11,
            41,
            43,
            42,
            43,
            43,
            11,
            41,
            43,
            33,
            13,
            41,
            43,
            12,
            12,
        ],  # noqa: E501
        "w": [
            2.62,
            1.78,
            3.82,
            np.nan,
            2.83,
            2.01,
            1.77,
            1.16,
            1.61,
            2.09,
            2.98,
            1.06,
            3.47,
            2.34,
            3.98,
            2.57,
            1.9,
            np.nan,
            1.05,
            1.25,
            1.31,
            1.05,
            3.59,
            1.75,
            3.14,
            1.05,
            1.62,
            2.62,
            2.97,
            1.31,
            1.45,
            2.09,
            2.8,
            2.14,
            1.09,
            3.0,
            3.17,
            1.95,
            3.33,
            1.88,
            np.nan,
            1.9,
            1.17,
            2.41,
            3.3,
            1.31,
            2.75,
            3.91,
            1.59,
            1.92,
            1.83,
            3.18,
            3.4,
            2.31,
            1.67,
            2.21,
            1.46,
            2.66,
            1.61,
            2.36,
        ],  # noqa: E501
        "y": [
            11.83,
            7.38,
            8.94,
            12.56,
            11.34,
            np.nan,
            10.38,
            11.94,
            8.03,
            np.nan,
            13.91,
            6.9,
            11.06,
            8.6,
            12.11,
            11.42,
            8.86,
            13.42,
            6.58,
            13.33,
            6.82,
            7.15,
            np.nan,
            np.nan,
            7.9,
            8.45,
            9.64,
            9.65,
            12.18,
            10.63,
            10.61,
            12.67,
            14.76,
            10.55,
            10.05,
            8.71,
            13.87,
            16.17,
            14.25,
            14.15,
            10.53,
            12.88,
            12.91,
            14.47,
            12.42,
            3.53,
            8.67,
            10.61,
            8.23,
            15.05,
            np.nan,
            np.nan,
            np.nan,
            11.34,
            3.29,
            9.99,
            9.88,
            9.2,
            10.63,
            11.03,
        ],  # noqa: E501
    }
)


def test_svydesign_missing_weights_and_svymean_complete_cases():
    with pytest.raises(MethodIncompatibility, match="missing='drop'"):
        sp.svydesign(SVY, weights="w", strata="strata", cluster="psu")
    with pytest.warns(UserWarning, match="dropped 3 of 60"):
        des = sp.svydesign(SVY, weights="w", strata="strata", cluster="psu",
                           missing="drop")  # fmt: skip
    assert (des.n, des.n_dropped) == (57, 3)
    with pytest.raises(MethodIncompatibility, match="missing='drop'"):
        sp.svymean("y", des)
    # Stata 18: svyset psu [pw=w], strata(strata); svy: mean y
    #   _b[y] 10.832130634774611, _se[y] 0.308752247901255, e(N) 50, df 8
    m = sp.svymean("y", des, missing="drop")
    assert m.estimate["y"] == pytest.approx(10.832130634774611, rel=1e-12)
    assert m.std_error["y"] == pytest.approx(0.308752247901255, rel=1e-10)
    assert (m.nobs, m.dof) == (50, 8)
    # svy: total y -> 1177.4526, se 164.270329198976157
    t = sp.svytotal("y", des, missing="drop")
    assert t.estimate["y"] == pytest.approx(1177.4526, rel=1e-12)
    assert t.std_error["y"] == pytest.approx(164.270329198976157, rel=1e-10)
    assert t.nobs == 50


def test_survey_results_report_nobs():
    des = sp.svydesign(SVY.dropna(), weights="w", strata="strata", cluster="psu")
    assert sp.svymean("y", des).nobs == len(SVY.dropna())
    assert sp.svyglm("y ~ strata", des).nobs == len(SVY.dropna())


# ---------------------------------------------------------------------------
# sumstats frequency weights (Stata summarize [fweight=])
# ---------------------------------------------------------------------------

FW = pd.DataFrame({"x": [3, 1, 4, 1.5, 5, 9, 2, 6, 5.5, 3.5, np.nan, 7],
                   "f": [2, 1, 3, 1, 4, 1, 2, 1, 2, 3, 2, 0]})  # fmt: skip
ST = ["n", "mean", "sd", "variance", "skewness", "kurtosis", "sum", "min",
      "max", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]  # fmt: skip


def test_sumstats_frequency_weights_match_stata():
    # Stata 18: summarize x [fw=f], detail (r() displayed with %20.15g)
    ref = [20, 4.05, 1.82742268898318, 3.33947368421053, 0.64797252618546,
           3.9433499693547, 81, 1, 9, 1, 1.25, 1.75, 3, 4, 5, 5.75, 7.5, 9]  # fmt: skip
    out = sp.sumstats(
        FW,
        vars=["x"],
        weights="f",
        weights_as="frequency",
        stats=ST,
        output="numeric",
        percentile_method="stata",
    )
    np.testing.assert_allclose(out.loc["x"].to_numpy(dtype=float), ref, rtol=1e-13)
    assert out.loc["x", "N"] == 20
    # _pctile x [fw=f], p(37.5) -> 3.5
    p = sp.sumstats(
        FW,
        vars=["x"],
        weights="f",
        weights_as="frequency",
        stats=["p37.5"],
        output="numeric",
        percentile_method="stata",
    )
    assert p.iloc[0, 0] == 3.5


def test_sumstats_frequency_weights_equal_expanded_data():
    keep = FW.dropna()
    expanded = keep.loc[keep.index.repeat(keep.f.astype(int))]
    stats = ST + ["semean", "cv", "iqr", "p2.5"]
    a = sp.sumstats(FW, vars=["x"], weights="f", weights_as="frequency",
                    stats=stats, output="numeric")  # fmt: skip
    b = sp.sumstats(expanded, vars=["x"], stats=stats, output="numeric")
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-13)
    with pytest.raises(MethodIncompatibility, match="whole numbers"):
        sp.sumstats(FW.assign(f=FW.f + 0.5), vars=["x"], weights="f",
                    weights_as="frequency", output="numeric")  # fmt: skip
    with pytest.raises(MethodIncompatibility, match="no weights"):
        sp.sumstats(FW, vars=["x"], weights_as="frequency", output="numeric")


def test_sumstats_analytic_weights_fractional_percentile():
    # 'p2.5' with analytic weights used to fall through to the CV; it is the
    # weighted percentile (Stata _pctile x [aw=f], p(2.5) -> 1)
    out = sp.sumstats(FW, vars=["x"], weights="f", stats=["p2.5"], output="numeric")
    assert out.iloc[0, 0] == 1.0


# ---------------------------------------------------------------------------
# TTestResult: the common result interface
# ---------------------------------------------------------------------------


def test_ttest_result_params_std_errors_nobs():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": np.repeat([0, 1], 30), "y": rng.normal(size=60)})
    r = sp.ttest(df, "y", by="g")
    assert r.params.iloc[0] == r.estimate and r.std_errors.iloc[0] == r.se
    assert list(r.params.index) == ["difference in means"]
    assert r.nobs == 60
    one = sp.ttest(df, "y")
    assert list(one.params.index) == ["mean"] and one.nobs == 60
