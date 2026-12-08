"""Round-2 book items: value at risk, return distributions, extreme values.

Brooks (Econometrics for Finance, ch. 25), Ruppert & Matteson (SDAFE,
ch. 5, 6, 19) and Tsay (Financial Data with R, ch. 7) compute VaR / ES,
t / skewed-t / GED fits, the Hill estimator, GEV and GPD fits and the
extremal index by hand. The references below are R 4.x (MASS, fGarch
4033.92, evir 1.7-4, evd 2.3, numDeriv) and Stata 18 run on the series
``_returns()``: 500 Student-t(4) draws from the legacy ``RandomState``
stream (stable across numpy versions), rounded to 1e-6 and written to CSV
for R / Stata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _returns() -> np.ndarray:
    rs = np.random.RandomState(20261205)
    return np.round(0.01 * rs.standard_t(4, size=500) + 0.0005, 6)


X = _returns()
LOSS = -X


# ---------------------------------------------------------------------------
# sample quantiles and nonparametric VaR / ES (SDAFE C4, Tsay 7.4)
# ---------------------------------------------------------------------------


def test_sample_quantile_matches_r_all_nine_types():
    # R: sapply(1:9, function(t) quantile(x, 0.05, type=t))
    ref = [
        -0.018348,
        -0.018143,
        -0.018348,
        -0.018348,
        -0.018143,
        -0.0183275,
        -0.0179585,
        -0.0182045,
        -0.018189125,
    ]
    got = [float(sp.sample_quantile(X, 0.05, type=t)) for t in range(1, 10)]
    # data have 6 decimals; interpolation is exact to rounding
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_sample_quantile_stata_definitions():
    # Stata 18: _pctile x, p(5 95) -> -.018143 .020331
    #           _pctile x, p(5) altdef -> -.0183275
    np.testing.assert_allclose(
        sp.sample_quantile(X, [0.05, 0.95], type=2), [-0.018143, 0.020331], atol=1e-12
    )
    assert float(sp.sample_quantile(X, 0.05, type=6)) == pytest.approx(
        -0.0183275, abs=1e-12
    )


def test_sample_quantile_rejects_bad_type():
    with pytest.raises(MethodIncompatibility, match="quantile types 1-9"):
        sp.sample_quantile(X, 0.05, type=10)


def test_historical_var_es_ruppert_rule():
    # R: q <- quantile(x, .05); mean(x[x < q]) -> -0.02738924, 25 obs
    res = sp.value_at_risk(X, alpha=0.05)
    assert res.var == pytest.approx(-0.0179585, abs=1e-12)
    assert res.es == pytest.approx(-0.02738924, abs=1e-12)
    assert res.n_tail == 25 and res.tail == "lower"


def test_historical_upper_tail_tsay_rule():
    # R: q <- quantile(L, .99); mean(L[L > q]) -> 0.03300523, 0.0413904
    res = sp.value_at_risk(LOSS, alpha=0.99)
    assert res.var == pytest.approx(0.03300523, abs=1e-12)
    assert res.es == pytest.approx(0.0413904, abs=1e-12)


def test_historical_es_needs_observations_beyond():
    with pytest.raises(DataInsufficient, match="strictly beyond"):
        sp.value_at_risk(X, alpha=0.0001, type=1)


def test_normal_var_matches_r_and_stata():
    # Stata: summarize x; r(mean)+r(sd)*invnormal(.05) = -.0199954377145515
    # R: mean(x) - sd(x)*dnorm(qnorm(.05))/.05 = -0.0253944615453137
    res = sp.value_at_risk(X, alpha=0.05, method="normal")
    assert res.var == pytest.approx(-0.0199954377145515, rel=1e-12)
    assert res.es == pytest.approx(-0.0253944615453137, rel=1e-12)


def test_value_at_risk_bad_inputs():
    with pytest.raises(MethodIncompatibility, match="alpha=0.5 names no tail"):
        sp.value_at_risk(X, alpha=0.5)
    with pytest.raises(MethodIncompatibility, match="method='bogus'"):
        sp.value_at_risk(X, method="bogus")
    with pytest.raises(DataInsufficient, match="missing or infinite"):
        sp.value_at_risk(np.r_[X, np.nan])
    with pytest.raises(MethodIncompatibility, match="needs threshold"):
        sp.value_at_risk(X, method="gpd")


# ---------------------------------------------------------------------------
# distribution fits (SDAFE C1)
# ---------------------------------------------------------------------------


def test_fgarch_densities_and_quantiles():
    from statspai.risk import _dists

    z = np.array([-2.5, -0.7, 0.0, 0.4, 1.9])
    # R fGarch: dsstd(z, .1, 1.3, nu=5, xi=1.4, log=TRUE)
    #           dsged(z, .1, 1.3, 1.5, .8, log=TRUE)
    np.testing.assert_allclose(
        np.real(_dists.logpdf("sstd", z, [0.1, 1.3, 5.0, 1.4])),
        [
            -4.118556340740990,
            -0.992446480400033,
            -1.021671841818091,
            -1.213396178772987,
            -2.527874510052579,
        ],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.real(_dists.logpdf("sged", z, [0.1, 1.3, 1.5, 0.8])),
        [
            -3.14461010917090,
            -1.54741558269191,
            -1.14762898395275,
            -1.00891381377619,
            -2.26652303680006,
        ],
        rtol=1e-12,
    )
    # qsstd / qsged at (.01, .05, .5, .95)
    np.testing.assert_allclose(
        _dists.ppf("sstd", [0.01, 0.05, 0.5, 0.95], np.array([0.1, 1.3, 5.0, 1.4])),
        [
            -2.4604280749282514,
            -1.6093955622850460,
            -0.0729400200708321,
            2.3653530257456583,
        ],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        _dists.ppf("sged", [0.01, 0.05, 0.5, 0.95], np.array([0.1, 1.3, 1.5, 0.8])),
        [-3.518904323464896, -2.223879000000863, 0.227995352417904, 2.039196136170027],
        rtol=1e-10,
    )


def test_fit_t_matches_tight_r_optimum():
    # R: optim(c(mean(x), sd(x), 5), -sum(dt((x-m)/s, df, log=TRUE) - log(s)),
    #   "L-BFGS-B", factr=1, pgtol=0) -> .0011635374778 .0096889789723 4.6211789195771
    # numDeriv::hessian at that point -> se .0005051075535 .0005176760690 .9266973981720
    # (MASS::fitdistr(x, "t") stops early at df 4.6683, loglik 1495.77154 < 1495.77283)
    fit = sp.fit_distribution(X, dist="t")
    np.testing.assert_allclose(
        fit.params, [0.0011635374778, 0.0096889789723, 4.6211789195771], rtol=2e-6
    )  # R's optimiser stops ~1e-7 from the maximum
    np.testing.assert_allclose(
        fit.se, [0.0005051075535, 0.0005176760690, 0.9266973981720], rtol=1e-6
    )  # Richardson-extrapolated Hessians on both sides
    assert fit.loglik == pytest.approx(1495.77282576, abs=1e-7)


def test_fit_std_sstd_match_fgarch_likelihood():
    # R: nlminb then optim polishing of -sum(dstd(...)) / -sum(dsstd(...)),
    # rel.tol 1e-15
    std = sp.fit_distribution(X, dist="std")
    np.testing.assert_allclose(
        std.params, [0.0011635372932, 0.0128648905491, 4.6211781553693], rtol=2e-6
    )  # flat likelihood: R stops ~1e-7 short
    assert std.loglik == pytest.approx(1495.77282576, abs=1e-7)
    # numDeriv se of std: .0005051075572 .0007472099945 .9266973309064
    np.testing.assert_allclose(
        std.se, [0.0005051075572, 0.0007472099945, 0.9266973309064], rtol=1e-6
    )
    sstd = sp.fit_distribution(X, dist="sstd")
    np.testing.assert_allclose(
        sstd.params,
        [0.00121530667033, 0.01286574338903, 4.62014999864011, 1.01333525128590],
        rtol=2e-6,
    )
    assert sstd.loglik == pytest.approx(1495.79496309, abs=1e-7)
    # numDeriv se .0005618546915 .0007476993462 .9266146681532 .0639013056799; the
    # sstd density has a kink in its second derivative at the mode, so
    # finite-difference Hessians agree only to ~2e-4
    np.testing.assert_allclose(
        sstd.se,
        [0.0005618546915, 0.0007476993462, 0.9266146681532, 0.0639013056799],
        rtol=5e-4,
    )
    # qsstd(.05, ...) and integrate(qsstd, 0, .05)/.05 at the R estimates
    assert sstd.value_at_risk(0.05) == pytest.approx(-0.0185470121377, rel=1e-6)
    assert sstd.expected_shortfall(0.05) == pytest.approx(-0.0274660400503, rel=1e-6)


def test_fit_ged_sged_match_fgarch():
    ged = sp.fit_distribution(X, dist="ged")
    np.testing.assert_allclose(
        ged.params, [0.00122115648203, 0.01271314586377, 1.19656369700997], rtol=2e-6
    )
    assert ged.loglik == pytest.approx(1491.0217852, abs=1e-6)
    # R: qged(.05, ...) and integrate(qged, 0, .05)/.05
    assert ged.value_at_risk(0.05) == pytest.approx(-0.0197058752883, rel=1e-6)
    assert ged.expected_shortfall(0.05) == pytest.approx(-0.027564276281, rel=1e-6)
    sged = sp.fit_distribution(X, dist="sged")
    want = [0.00128499936297, 0.01271014954688, 1.19838447128572, 1.01192530025588]
    got = np.asarray(sged.params, dtype=float)
    np.testing.assert_allclose(got[1:], want[1:], rtol=2e-6)
    # The SGED log density has a cusp at its mode (nu < 2), so the
    # likelihood is not smooth in mu and the optimiser's stopping point in
    # mu moves with the platform (6e-9 on Linux, 4.8e-6 relative to a mu
    # of 0.0013). Measured on the scale of the data it is 5e-7 sd; the
    # log-likelihood below is unaffected.
    assert abs(got[0] - want[0]) <= 2e-6 * want[1]
    assert sged.loglik == pytest.approx(1491.04715532, abs=1e-6)
    assert sged.value_at_risk(0.05) == pytest.approx(-0.0195144683577, rel=1e-6)
    assert sged.expected_shortfall(0.05) == pytest.approx(-0.0272726426296, rel=1e-6)
    assert sged.expected_shortfall(0.99) == pytest.approx(0.0426450917648, rel=1e-6)


def test_ged_location_information_is_the_analytic_second_derivative():
    # For nu < 2 the GED log density has |z|^nu at the mode; the observed
    # information of the mean is sum 0.5 nu (nu-1) |z/lam|^(nu-2) / (lam sd)^2,
    # 3217180 at the R estimates (computed in R)
    from statspai.regression._optim_helpers import ml_scores_hessian
    from statspai.risk import _dists

    theta = np.array([0.00122115648203, 0.01271314586377, 1.19656369700997])
    _s, H = ml_scores_hessian(lambda t: _dists.logpdf("ged", X, t), theta)
    assert -H[0, 0] == pytest.approx(3217180.0, rel=1e-6)


def test_t_and_std_are_one_distribution():
    # the same likelihood in two parameterisations: s = sd * sqrt((nu-2)/nu)
    t = sp.fit_distribution(X, dist="t")
    std = sp.fit_distribution(X, dist="std")
    nu = std.params["nu"]
    assert t.params["s"] == pytest.approx(
        std.params["sd"] * np.sqrt((nu - 2) / nu), rel=1e-7
    )
    assert t.value_at_risk(0.01) == pytest.approx(std.value_at_risk(0.01), rel=1e-7)
    assert t.expected_shortfall(0.01) == pytest.approx(
        std.expected_shortfall(0.01), rel=1e-7
    )


def test_parametric_var_dispatch_equals_fit():
    res = sp.value_at_risk(X, alpha=0.05, method="sstd")
    fit = sp.fit_distribution(X, dist="sstd")
    assert res.var == pytest.approx(fit.value_at_risk(0.05), rel=1e-10)
    assert res.es == pytest.approx(fit.expected_shortfall(0.05), rel=1e-10)


def test_fit_distribution_edge_cases():
    with pytest.raises(MethodIncompatibility, match="dist='cauchy'"):
        sp.fit_distribution(X, dist="cauchy")
    with pytest.raises(DataInsufficient, match="constant"):
        sp.fit_distribution(np.ones(50), dist="t")
    with pytest.raises(DataInsufficient, match="cannot identify"):
        sp.fit_distribution(X[:4], dist="sstd")


# ---------------------------------------------------------------------------
# extreme value theory (Brooks 8, Tsay C4)
# ---------------------------------------------------------------------------


def test_hill_tsay_and_evir_conventions():
    # Tsay Hill.R: Hill(L, 40) -> 0.4076219 ; evir::hill(L, "xi") at k = 15, 40, 60
    assert sp.hill(LOSS, k=40).xi == pytest.approx(0.4076218860960994, abs=5e-8)
    res = sp.hill(LOSS, k=[15, 40, 60], convention="evir")
    np.testing.assert_allclose(
        res.table["xi"], [0.2900066, 0.4008445, 0.4693068], atol=5e-8
    )
    # evir option "alpha" at k = 40: 2.49473287207
    assert res.table["alpha"].iloc[1] == pytest.approx(2.49473287207, rel=1e-10)
    # lower tail of the returns is the upper tail of the losses
    assert sp.hill(X, k=40, tail="lower").xi == sp.hill(LOSS, k=40).xi


def test_hill_quantile_at_its_own_order_statistic():
    # Weissman's quantile equals the reference order statistic when 1 - p = k / n
    res = sp.hill(LOSS, k=50, p=1 - 50 / 500)
    assert res.quantile == pytest.approx(res.threshold, rel=1e-12)


def test_hill_rejects_bad_k():
    with pytest.raises(DataInsufficient, match="k must lie"):
        sp.hill(LOSS, k=500)


def test_gpd_matches_stata_mlexp_and_evir_riskmeasures():
    fit = sp.gpd_fit(LOSS, threshold=0.01)
    # Stata 18: mlexp (-ln({beta}) - (1+1/{xi})*ln(1+{xi}*y/{beta})),
    #   y = L - .01 if L > .01,
    #   technique(nr) nrtolerance(1e-12): xi .0943871038033244 beta .00720900908528811
    #   ll 287.852763054173, se .144920128016425 .00133350015163314
    # (the score at Stata's point is 2e-5; this fit's is 1e-13, same ll to 1e-12)
    assert fit.n_exceed == 75
    assert fit.xi == pytest.approx(0.0943871038033244, rel=5e-6)
    assert fit.beta == pytest.approx(0.00720900908528811, rel=5e-7)
    assert fit.loglik == pytest.approx(287.852763054173, abs=1e-9)
    np.testing.assert_allclose(
        fit.se, [0.144920128016425, 0.00133350015163314], rtol=1e-5
    )
    # evir riskmeasures formulas at the R tight optimum (.094386921430, .007209009207)
    rm = fit.risk_measures([0.95, 0.99])
    np.testing.assert_allclose(
        rm["quantile"], [0.0183451009149, 0.0322442474135], rtol=1e-6
    )
    np.testing.assert_allclose(
        rm["sfall"], [0.0271752269148, 0.0425230027227], rtol=1e-6
    )


def test_gpd_nextremes_and_lower_tail():
    # evir::gpd(L, nextremes=50)$threshold -> 0.012793 (the 51st largest)
    fit = sp.gpd_fit(LOSS, nextremes=50)
    assert fit.threshold == pytest.approx(0.012793) and fit.n_exceed == 50
    low = sp.gpd_fit(X, threshold=-0.01, tail="lower")
    up = sp.gpd_fit(LOSS, threshold=0.01)
    assert low.xi == pytest.approx(up.xi, rel=1e-12)
    assert low.value_at_risk(0.99) == pytest.approx(-up.value_at_risk(0.99), rel=1e-12)
    res = sp.value_at_risk(X, alpha=0.01, method="gpd", threshold=-0.01)
    assert res.var == pytest.approx(-up.value_at_risk(0.99), rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="not beyond the threshold"):
        up.value_at_risk(0.5)
    with pytest.raises(MethodIncompatibility, match="exactly one"):
        sp.gpd_fit(LOSS)


def test_gev_matches_r_and_profile_interval():
    fit = sp.gev_fit(LOSS, block=21)
    # 500 / 21 -> 24 blocks, the short last block kept (evir::gev(L, block=21)$data)
    assert fit.n_blocks == 24 and fit.maxima[-1] == pytest.approx(0.025343)
    # R: Nelder-Mead + BFGS (reltol 1e-16) on -sum(evd::dgev(...)):
    #   .248126398662 .006639567793 .018757377838, ll 79.0647784789
    #   numDeriv se .2378480407 .0013707118 .0016489611
    np.testing.assert_allclose(
        [fit.xi, fit.sigma, fit.mu],
        [0.248126398662, 0.006639567793, 0.018757377838],
        rtol=1e-6,
    )
    assert fit.loglik == pytest.approx(79.0647784789, abs=1e-8)
    np.testing.assert_allclose(
        fit.se, [0.2378480407, 0.0013707118, 0.0016489611], rtol=1e-5
    )
    rl = fit.return_level(12)
    # level: mu + sigma/xi*((-log(1-1/12))^-xi - 1) at the R estimates = .0410425801296
    # bounds: uniroot of 2*(llmax - profile(rl)) = qchisq(.95, 1) in R:
    #   .03179642318, .07860819062
    # (evir::rlevel.gev reports .0318867 / .0734363, which do not meet that criterion)
    assert rl["level"] == pytest.approx(0.0410425801296, rel=1e-6)
    assert rl["lower"] == pytest.approx(0.03179642318, rel=1e-6)
    assert rl["upper"] == pytest.approx(0.07860819062, rel=1e-6)


def test_gev_value_at_risk_is_tsay_evtvar():
    # Tsay ch. 7: v1 = 1.966 - (1.029/.251)*(1 - (-21*.72*log(.99))^(-.251))
    #   = 4.44489765472
    fit = sp.gev_fit(LOSS, block=21)
    fit.update(xi=0.251, sigma=1.029, mu=1.966)
    assert fit.value_at_risk(0.99, block_size=21, theta=0.72) == pytest.approx(
        4.44489765472, rel=1e-10
    )


def test_extremal_index_matches_evd_and_evir():
    # evd::exi(L, u, r) runs estimator
    ref = {
        (0.01, 1): 62 / 75,
        (0.01, 2): 0.72,
        (0.01, 3): 44 / 75,
        (0.015, 2): 0.8648649,
        (0.02, 2): 0.8947368,
    }
    for (u, r), val in ref.items():
        got = sp.extremal_index(LOSS, u, method="runs", run_length=r).theta
        assert got == pytest.approx(val, abs=5e-8)
    # evd::exi(L, u=0.005, r=0) intervals estimator -> 0.9633109
    assert sp.extremal_index(LOSS, 0.005).theta == pytest.approx(0.9633109, abs=5e-8)
    # evir::exindex(L, 10) row N=5, K=5, un=.032985 -> theta 1.0483283
    res = sp.extremal_index(LOSS, 0.032985, method="blocks", block=10)
    assert (res.n_exceed, res.n_blocks_exceed) == (5, 5)
    assert res.theta == pytest.approx(1.0483283, abs=5e-8)


def test_extremal_index_edge_cases():
    with pytest.raises(DataInsufficient, match="at least"):
        sp.extremal_index(LOSS, 1.0)
    with pytest.raises(MethodIncompatibility, match="needs block"):
        sp.extremal_index(LOSS, 0.01, method="blocks")


def test_results_are_structured():
    res = sp.value_at_risk(X, 0.05, method="t")
    assert isinstance(res, dict) and "var" in res.summary()
    assert isinstance(sp.gev_fit(LOSS, block=21).vcov, pd.DataFrame)
