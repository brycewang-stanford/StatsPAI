"""Book problem reports of 2026-12 (time-series group, agent ``tsmisc``).

Reference numbers come from Stata 18 (``import delimited ..., asdouble``)
and R 4.x run on the simulated series built below; the command is next to
each number. Series are rounded to 4 or 6 decimals so the CSV files Stata
and R read hold exactly these values.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _ts1() -> pd.DataFrame:
    """80 observations: ``y`` an AR(1) with drift, ``s`` a trending
    quarterly-seasonal series (the file ``ts1.csv`` given to Stata / R)."""
    rng = np.random.default_rng(20261205)
    n = 80
    e = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.3 + 0.85 * y[t - 1] + e[t]
    seas = np.tile([2.0, -1.0, 0.5, -1.5], n // 4)
    lvl = 10 + 0.2 * np.arange(n) + np.cumsum(rng.normal(scale=0.3, size=n))
    s = lvl + seas + rng.normal(scale=0.4, size=n)
    return pd.DataFrame(
        {"t": np.arange(1, n + 1), "y": np.round(y, 4), "s": np.round(s, 4)}
    )


def _walk() -> np.ndarray:
    rng = np.random.default_rng(7)
    return np.round(np.cumsum(rng.normal(size=150)), 4)


def test_series_fixture_is_the_file_given_to_stata():
    d = _ts1()
    assert d.y.iloc[:5].tolist() == [0.0, 0.5138, 1.3985, 1.2759, -0.0865]
    assert d.s.iloc[:5].tolist() == [12.2699, 10.4062, 12.1063, 9.392, 13.5181]


# --------------------------------------------------------------------------
# sp.unitroot: test regression (heiss C3 / C6), drift (becketti C6),
# trend='n' with PP (becketti B3), dfgls criteria (becketti C6),
# KPSS automatic bandwidth (turrell B4)
# --------------------------------------------------------------------------


def test_adf_regression_table_matches_dfuller_regress():
    # Stata: dfuller y, lags(2) trend regress  (regress D.y L.y DL(1/2).y tt,
    # tt = t - 1 is dfuller's _trend), e(b) and sqrt(vecdiag(e(V)))
    res = sp.unitroot(_ts1(), "y", lags=2, trend="ct")
    reg = res.regression
    assert list(reg.index) == ["L.y", "LD.y", "L2D.y", "trend", "const"]
    coef = [
        -0.258623341879023028,
        0.090785820073731038,
        0.133242235071432763,
        0.004480354217267201,
        0.166238478619848251,
    ]
    var = [
        0.006761804355721615,
        0.014622748394665852,
        0.014329165228113724,
        0.000028237186040386,
        0.064120241042983861,
    ]
    # both sides are double-precision OLS on the same 77 rows
    np.testing.assert_allclose(reg["coef"], coef, rtol=1e-9)
    np.testing.assert_allclose(reg["se"] ** 2, var, rtol=1e-9)
    # the t of L.y is the test statistic (Stata r(Zt) = -3.14511419584223217)
    assert reg.loc["L.y", "t"] == pytest.approx(-3.14511419584223217, rel=1e-10)
    assert res.statistic == pytest.approx(reg.loc["L.y", "t"], rel=1e-12)
    assert "Test regression" in res.summary()


def test_adf_regression_table_without_deterministics():
    # Stata: reg D.y L.y DL(1/2).y, noconstant (= dfuller, noconstant regress)
    reg = sp.unitroot(_ts1(), "y", lags=2, trend="n").regression
    assert list(reg.index) == ["L.y", "LD.y", "L2D.y"]
    np.testing.assert_allclose(
        reg["coef"],
        [-0.131527311343972164, 0.030777233076171379, 0.080790782175479761],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        reg["se"] ** 2,
        [0.003863365125350725, 0.014520032806644347, 0.014386102000176581],
        rtol=1e-9,
    )


def test_pp_regression_table_matches_pperron_regress():
    # Stata: pperron y, trend regress  (reg y L.y tt)
    res = sp.unitroot(_ts1(), "y", test="pp", trend="ct")
    reg = res.regression
    assert list(reg.index) == ["L.y", "trend", "const"]
    np.testing.assert_allclose(
        reg["coef"],
        [0.786505347596332172, 0.003221842150525336, 0.185110027009318223],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        reg["se"] ** 2,
        [0.005039966374795841, 0.00002576454197487, 0.055172991961241105],
        rtol=1e-9,
    )
    # pperron r(Zt) = -3.09879009932667904
    assert res.statistic == pytest.approx(-3.09879009932667904, rel=1e-10)


def test_kpss_has_no_regression_table():
    assert sp.unitroot(_ts1(), "y", test="kpss").regression is None


def test_drift_matches_dfuller_drift():
    # Stata: dfuller y, lags(2) drift -> r(Zt) = -3.05342513546112304,
    # r(p) = .0015779948239407; displayed critical values -2.379 -1.666 -1.293
    res = sp.unitroot(_ts1(), "y", lags=2, trend="drift")
    assert res.statistic == pytest.approx(-3.05342513546112304, rel=1e-10)
    assert res.pvalue == pytest.approx(0.0015779948239407, rel=1e-8)
    cv = res.critical_values
    assert (round(cv["1%"], 3), round(cv["5%"], 3), round(cv["10%"], 3)) == (
        -2.379,
        -1.666,
        -1.293,
    )
    # same regression and statistic as trend='c'
    plain = sp.unitroot(_ts1(), "y", lags=2, trend="c")
    assert res.statistic == pytest.approx(plain.statistic, rel=1e-12)
    assert res.trend == "drift"
    assert "t(73)" in res.summary()


@pytest.mark.parametrize("test", ["pp", "kpss", "dfgls"])
def test_drift_is_adf_only(test):
    with pytest.raises(MethodIncompatibility, match="drift"):
        sp.unitroot(_ts1(), "y", test=test, trend="drift")


def test_pp_without_constant_matches_pperron_noconstant():
    # Stata: pperron y, noconstant -> r(Zrho) = -8.97113968086897984,
    # r(Zt) = -2.05815168781403379 (the docstring now lists PP for trend='n')
    res = sp.unitroot(_ts1(), "y", test="pp", trend="n")
    assert res.statistic == pytest.approx(-2.05815168781403379, rel=1e-10)
    assert res.z_rho == pytest.approx(-8.97113968086897984, rel=1e-10)
    assert "Phillips-Perron" in sp.unitroot.__doc__.split("trend :")[1][:400]


@pytest.mark.parametrize(
    "trend, ref",
    [
        # Stata: dfgls y, maxlag(4) notrend -> r(results): k MAIC SIC RMSE DFGLS
        (
            "c",
            {
                4: (
                    0.24642192908239427,
                    0.272614967134841235,
                    0.9924200866578472,
                    -1.77062763542790158,
                ),
                3: (
                    0.232065612957490369,
                    0.215575557463452333,
                    0.992681672700773121,
                    -1.97193870157739526,
                ),
                2: (
                    0.322933512179231774,
                    0.182823159107636912,
                    1.00507464992321949,
                    -2.68795865936256817,
                ),
                1: (
                    0.240201125977313579,
                    0.141419466661111271,
                    1.01322997698339767,
                    -2.46079605760089315,
                ),
            },
        ),
        # Stata: dfgls y, maxlag(4)
        (
            "ct",
            {
                4: (
                    0.296902756577998639,
                    0.243607188862043911,
                    0.978130017044316125,
                    -2.24627094915781145,
                ),
                3: (
                    0.280744058037754651,
                    0.18638829830227388,
                    0.978300039434219726,
                    -2.43151985021838213,
                ),
                2: (
                    0.372294587521606935,
                    0.151360485134172135,
                    0.989387197726576684,
                    -3.10670220879623082,
                ),
                1: (
                    0.27825723826033999,
                    0.112607885192754609,
                    0.998738231116489406,
                    -2.87361650489495579,
                ),
            },
        ),
    ],
)
def test_dfgls_lag_table_matches_stata(trend, ref):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.unitroot(
            _ts1(),
            "y",
            test="dfgls",
            trend=trend,
            lags=4,
            max_lags=4,
            common_sample=True,
        )
    tab = res.lag_table
    for k, (maic, sic, rmse, stat) in ref.items():
        np.testing.assert_allclose(
            tab.loc[k, ["maic", "sic", "rmse", "statistic"]].to_numpy(dtype=float),
            [maic, sic, rmse, stat],
            rtol=1e-9,
        )
    assert np.isnan(tab.loc[0, "last_lag_pvalue"])  # no lagged difference
    # Stata r(siclag) and r(maiclag): 1 and 3 (notrend), 1 and 1 (trend)
    assert tab.loc[1:, "sic"].idxmin() == 1
    assert tab.loc[1:, "maic"].idxmin() == (3 if trend == "c" else 1)
    # Stata r(optlag) = -1: no lag has p < 0.10 on its last difference
    assert not (tab.loc[1:, "last_lag_pvalue"] < 0.10).any()


@pytest.mark.parametrize(
    "trend, stat",
    # statsmodels.tsa.stattools.kpss(w, regression=..., nlags="auto"):
    # 8 lags, 1.3235954264538323 (c) and 0.18132191563271097 (ct)
    [("c", 1.3235954264538323), ("ct", 0.18132191563271097)],
)
def test_kpss_hobijn_bandwidth_matches_statsmodels(trend, stat):
    res = sp.unitroot(_walk(), test="kpss", trend=trend, lags="hobijn")
    assert res.lags == 8
    assert res.statistic == pytest.approx(stat, rel=1e-10)
    assert "Hobijn" in res.lag_selection


def test_kpss_statistic_at_the_chosen_lag_matches_stata_kpss():
    # Stata (SSC kpss 1.2.3, set type double): kpss w, maxlag(8) ->
    # r(kpss8) = .181321915632710912; with notrend 1.32359542645382899.
    # Its own auto rule picks 9 lags here, not 8 (see the unitroot Notes).
    res = sp.unitroot(_walk(), test="kpss", trend="ct", lags=8)
    assert res.statistic == pytest.approx(0.181321915632710912, rel=1e-10)
    res_c = sp.unitroot(_walk(), test="kpss", trend="c", lags=8)
    assert res_c.statistic == pytest.approx(1.32359542645382899, rel=1e-10)


def test_kpss_default_lag_rule_unchanged():
    # floor(4 (150/100)^(1/4)) = 4
    assert sp.unitroot(_walk(), test="kpss").lags == 4


def test_hobijn_is_kpss_only():
    with pytest.raises(MethodIncompatibility):
        sp.unitroot(_walk(), test="pp", lags="hobijn")


# --------------------------------------------------------------------------
# sp.periodogram(frequency=) (shumway-stoffer B2)
# --------------------------------------------------------------------------


def test_periodogram_frequency_matches_spec_pgram():
    # R: x <- ts(d$s, frequency = 12)
    #    spec.pgram(x, taper = 0.1)          $freq[1:3], $spec[1:3], $bandwidth
    #    spec.pgram(x, spans = c(3, 5))      $spec[c(1, 10)], $bandwidth, $df
    #    spec.ar(x, order = 2, n.freq = 50)  $spec[c(1, 2, 50)]
    d = _ts1()
    raw = sp.periodogram(d, "s", frequency=12)
    np.testing.assert_allclose(raw.table["freq"][:3], [0.15, 0.30, 0.45], rtol=1e-12)
    np.testing.assert_allclose(
        raw.table["spectrum"][:3],
        [0.14874655288235331, 0.04084119663134269, 0.26113445196832136],
        rtol=1e-10,
    )
    assert raw.bandwidth == pytest.approx(0.043301270189221933, rel=1e-10)
    sm = sp.periodogram(d, "s", method="smoothed", spans=(3, 5), frequency=12)
    np.testing.assert_allclose(
        sm.table["spectrum"].iloc[[0, 9]],
        [0.13480760906058881, 0.022975279704633134],
        rtol=1e-10,
    )
    assert sm.bandwidth == pytest.approx(0.21650635094610965, rel=1e-10)
    assert sm.df == pytest.approx(9.3601462522851904, rel=1e-10)
    ar = sp.periodogram(d, "s", method="ar", order=2, n_freq=50, frequency=12)
    np.testing.assert_allclose(
        ar.table["spectrum"].iloc[[0, 1, 49]],
        [51.874041274884334, 14.294364467513851, 1.3925686209379564],
        rtol=1e-10,
    )
    assert ar.table["freq"].iloc[-1] == pytest.approx(6.0)


def test_periodogram_frequency_is_a_rescaling():
    d = _ts1()
    base = sp.periodogram(d, "s")
    monthly = sp.periodogram(d, "s", frequency=12)
    np.testing.assert_allclose(monthly.table["spectrum"] * 12, base.table["spectrum"])
    np.testing.assert_allclose(
        monthly.table["cycle_length"] * 12, base.table["cycle_length"]
    )
    # default unchanged: frequency=1 is the per-observation estimate
    assert base.settings["frequency"] == 1.0
    with pytest.raises(MethodIncompatibility):
        sp.periodogram(d, "s", frequency=0)


# --------------------------------------------------------------------------
# sp.structural_break sup-F options (dogan 14)
# --------------------------------------------------------------------------


def _sb() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 120
    x = rng.normal(size=n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + rng.normal()
    y = 1 + 0.5 * x + np.where(np.arange(n) >= 70, 0.8, 0) + e
    return pd.DataFrame({"y": np.round(y, 6), "x": np.round(x, 6)})


def test_supf_hac_matches_strucchange():
    # R: nw <- function(x, ...) NeweyWest(x, lag = 3, prewhite = FALSE, adjust = FALSE)
    #    f1 <- Fstats(y ~ x, data = d, from = 0.15, vcov. = nw)
    #    max(f1$Fstats) = 13.316894406538655, f1$breakpoint = 62,
    #    f1$Fstats[1:3] = 1.4679775985281236 1.481349350910681 1.4809783166046335
    res = sp.structural_break(
        _sb(), y="y", x=["x"], method="sup-f", vce="hac", hac_lags=3
    )
    assert res.sup_wald == pytest.approx(13.316894406538655, rel=1e-9)
    assert res.sup_break == 62
    np.testing.assert_allclose(
        2 * res.f_path[:3],
        [1.4679775985281236, 1.481349350910681, 1.4809783166046335],
        rtol=1e-9,
    )
    assert res.hac_lags == 3


def test_supf_candidates_match_strucchange_range():
    # R: f2 <- Fstats(y ~ x, data = d, from = 40, to = 80)
    #    max = 19.881603313992503, breakpoint 62, Fstats[1:2] = 2.7071053597094679
    #    3.5820345176622803; with vcov. = nw: max 13.316894406538655
    d = _sb()
    res = sp.structural_break(
        d, y="y", x=["x"], method="sup-f", candidates=range(40, 81)
    )
    assert res.candidate_breaks[0] == 40 and res.candidate_breaks[-1] == 80
    assert res.sup_wald == pytest.approx(19.881603313992503, rel=1e-9)
    np.testing.assert_allclose(
        2 * res.f_path[:2], [2.7071053597094679, 3.5820345176622803], rtol=1e-9
    )
    hac = sp.structural_break(
        d,
        y="y",
        x=["x"],
        method="sup-f",
        candidates=range(40, 81),
        vce="hac",
        hac_lags=3,
    )
    assert hac.sup_wald == pytest.approx(13.316894406538655, rel=1e-9)


def test_supf_default_unchanged_and_options_validated():
    d = _sb()
    # R: Fstats(y ~ x, data = d, from = 0.15): max 19.881603313992503
    res = sp.structural_break(d, y="y", x=["x"], method="sup-f")
    assert res.sup_wald == pytest.approx(19.881603313992503, rel=1e-9)
    with pytest.raises(MethodIncompatibility):
        sp.structural_break(d, y="y", x=["x"], method="sup-f", hac_lags=3)
    with pytest.raises(MethodIncompatibility):
        sp.structural_break(d, y="y", x=["x"], method="sup-f", candidates=[1, 2])
    with pytest.raises(MethodIncompatibility):
        sp.structural_break(d, y="y", x=["x"], method="bai-perron", vce="hac")


# --------------------------------------------------------------------------
# sp.dm_test(loss_diff=) (paccagnini C6)
# --------------------------------------------------------------------------


def _cw() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 60
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    y = 0.2 * x + u
    e1 = np.round(y, 6)
    e2 = np.round(y - (0.25 * x + 0.1 * rng.normal(size=n)), 6)
    return pd.DataFrame({"e1": e1, "e2": e2})


def test_dm_loss_diff_matches_forecast_dm_test():
    # R: forecast::dm.test(d$e1, d$e2, h = 3, power = 2, varestimator = "bartlett")
    #    statistic 2.2445450576320334, p-value 0.028560974781718255
    d = _cw()
    res = sp.dm_test(loss_diff=d.e1**2 - d.e2**2, h=3, varestimator="bartlett")
    assert res["statistic"] == pytest.approx(2.2445450576320334, rel=1e-10)
    assert res["pvalue"] == pytest.approx(0.028560974781718255, rel=1e-8)
    assert res["loss1"] is None and res["power"] is None
    # identical to passing the errors
    errs = sp.dm_test(d.e1, d.e2, h=3, varestimator="bartlett")
    assert errs["statistic"] == pytest.approx(res["statistic"], rel=1e-12)


def test_dm_loss_diff_refuses_both_inputs():
    d = _cw()
    with pytest.raises(MethodIncompatibility):
        sp.dm_test(d.e1, d.e2, loss_diff=d.e1 - d.e2)
    with pytest.raises(MethodIncompatibility):
        sp.dm_test(d.e1)
