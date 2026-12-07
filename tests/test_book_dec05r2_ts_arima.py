"""Round 2 of the December 2026 book reports, time-series items:
CSS / conditional ARIMA, in-sample dynamic and restarted predictions,
exact Durbin-Watson p-values (estat dwatson), Yule-Walker AR, Daniell
kernels, cross-spectra, ARFIMA, GPH and UCM argument handling.

Data are rebuilt by tests/_book_dec05r2_ts_arima_data (the CSVs given to
R and Stata). Reference commands are quoted next to the numbers; the
cross-language parity of the new functions is in tests/reference_parity/.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries.arfima import arfima_acvf

from ._book_dec05r2_ts_arima_data import ar2_and_arma11, dw_frames, fd_frame, xy_frame


@pytest.fixture(scope="module")
def arma():
    # arma11b.csv: columns x (ARMA(1,1) around 2), lvl = cumsum(x), t
    return ar2_and_arma11()["arma11"]


def _fit(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.arima(*args, **kw)


# ---------------------------------------------------------------------------
# CSS: R arima(method = "CSS")
# ---------------------------------------------------------------------------
# R's optim() stops at reltol 1e-8: coefficients agree to ~1e-6, the
# log-likelihood and sigma2 (functions of the minimised SSE) to ~1e-10.


def test_css_arma11_matches_r(arma):
    # arima(d$x, order = c(1, 0, 1), method = "CSS")
    r = _fit(arma["x"], order=(1, 0, 1), method="css", vce="oim")
    np.testing.assert_allclose(
        r.params[["ar.L1", "ma.L1", "const"]],
        [0.407375871658, 0.452445249631, 1.94647778415],
        atol=2e-6,
    )
    np.testing.assert_allclose(
        r.se[["ar.L1", "ma.L1", "const"]],
        [0.110926790344, 0.114561455131, 0.201746220683],
        rtol=2e-5,
    )
    assert r.params["sigma2"] == pytest.approx(1.02180608364, rel=1e-9)
    assert r.log_likelihood == pytest.approx(-214.458659861, rel=1e-10)
    fc = r.forecast(3)
    # predict(f, n.ahead = 3)$pred and $se
    np.testing.assert_allclose(
        fc["forecast"], [0.69027552994, 1.43473129586, 1.73800461242], atol=2e-6
    )
    se = (fc["upper"] - fc["lower"]) / (2 * 1.959963984540054)
    np.testing.assert_allclose(
        se, [1.01084424302, 1.33312396847, 1.37934195452], rtol=1e-6
    )


def test_css_integrated_and_ar2_match_r(arma):
    # arima(d$lvl, order = c(0, 1, 1), method = "CSS")
    r = _fit(arma["lvl"], order=(0, 1, 1), method="css")
    assert r.params["ma.L1"] == pytest.approx(0.830632720527, abs=2e-6)
    assert r.params["sigma2"] == pytest.approx(2.30123700464, rel=1e-9)
    assert r.log_likelihood == pytest.approx(-273.513628529, rel=1e-10)
    np.testing.assert_allclose(r.forecast(3)["forecast"], 295.340879717, atol=1e-5)
    # arima(d$x, order = c(2, 0, 0), method = "CSS")
    r = _fit(arma["x"], order=(2, 0, 0), method="css")
    np.testing.assert_allclose(
        r.params[["ar.L1", "ar.L2", "const"]],
        [0.821556304428, -0.261009821705, 1.96761163141],
        atol=2e-6,
    )
    assert r.log_likelihood == pytest.approx(-215.721285658, rel=1e-10)


def test_css_seasonal_and_regressor_match_r(arma):
    # arima(d$x, order = c(1,0,0), seasonal = list(order = c(0,0,1), period = 4),
    #       method = "CSS")
    r = _fit(arma["x"], order=(1, 0, 0), seasonal_order=(0, 0, 1, 4), method="css")
    np.testing.assert_allclose(
        r.params[["ar.L1", "ma.S.L4", "const"]],
        [0.6708231833, -0.1637046287, 1.955283462],
        atol=2e-5,
    )
    assert r.log_likelihood == pytest.approx(-219.000301722, rel=1e-10)
    # arima(d$lvl, order = c(1,1,0), seasonal = list(order = c(1,0,0), period = 4),
    #       method = "CSS")
    r = _fit(arma["lvl"], order=(1, 1, 0), seasonal_order=(1, 0, 0, 4), method="css")
    np.testing.assert_allclose(
        r.params[["ar.L1", "ar.S.L4"]], [0.9085976306, -0.1297229318], atol=2e-6
    )
    assert r.log_likelihood == pytest.approx(-225.3112786, rel=1e-9)
    # arima(d$x, order = c(1, 0, 1), method = "CSS", xreg = d$t)
    # With the badly scaled trend, optim() stops ~1e-5 from the minimum:
    # the SSE here is lower (sigma2 1.0217860734 vs R's 1.02178607343).
    r = _fit("x", order=(1, 0, 1), exog=["t"], data=arma, method="css")
    np.testing.assert_allclose(
        r.params[["ar.L1", "ma.L1", "const", "t"]],
        [0.407687977289, 0.452051534374, 1.96588366109, -0.000253366938726],
        atol=3e-5,
    )
    assert r.log_likelihood >= -214.457191109
    assert r.log_likelihood == pytest.approx(-214.457191109, rel=1e-10)


# ---------------------------------------------------------------------------
# Stata 18: arima x, arima(1,0,1) condition
# ---------------------------------------------------------------------------
# Stata run with tolerance(1e-12) ltolerance(1e-14): coefficients agree to
# ~1e-7; standard errors from numerical derivatives to ~1e-5.


def test_condition_matches_stata(arma):
    r = _fit(arma["x"], order=(1, 0, 1), method="condition")
    np.testing.assert_allclose(
        r.params[["const", "ar.L1", "ma.L1"]],
        [1.96946798723, 0.407427679837, 0.452278270794],
        atol=5e-7,
    )
    assert r.params["sigma2"] == pytest.approx(1.01507361049084, rel=1e-6)
    assert r.log_likelihood == pytest.approx(-213.962933723654, rel=1e-10)
    # default vce(opg)
    np.testing.assert_allclose(
        r.se[["const", "ar.L1", "ma.L1"]],
        [0.210297696, 0.1131913, 0.1114851],
        rtol=5e-5,
    )
    # vce(oim)
    r = _fit(arma["x"], order=(1, 0, 1), method="condition", vce="oim")
    np.testing.assert_allclose(
        r.se[["const", "ar.L1", "ma.L1"]],
        [0.198739316, 0.110915052, 0.114593144],
        rtol=5e-5,
    )
    # arima x, ar(2) condition
    r = _fit(arma["x"], order=(2, 0, 0), method="condition")
    np.testing.assert_allclose(
        r.params[["const", "ar.L1", "ar.L2", "sigma2"]],
        [1.96402902084667, 0.821538578674806, -0.260968581129836, 1.02768853835468],
        atol=5e-6,
    )
    assert r.log_likelihood == pytest.approx(-214.889227301483, rel=1e-9)


def test_condition_forecast_matches_stata(arma):
    r = _fit(arma["x"], order=(1, 0, 1), method="condition")
    fc = r.forecast(3)
    # tsappend, add(3); predict f1, y; predict m1, mse  (obs 151-153)
    np.testing.assert_allclose(
        fc["forecast"], [0.699626402, 1.452097686, 1.758675748], atol=5e-6
    )
    mse = ((fc["upper"] - fc["lower"]) / (2 * 1.959963984540054)) ** 2
    np.testing.assert_allclose(mse, [1.01507, 1.76530883, 1.88984621], rtol=5e-6)


# ---------------------------------------------------------------------------
# ARIMAResult.predict: Stata predict, dynamic() / t0() / structural
# ---------------------------------------------------------------------------
# Stata observation 101 is position 100 here. Both sides fit by ML to their
# optimiser tolerance; predictions agree to ~1e-7, hence atol 1e-6.


def _rows(frame, col, start, stop):
    return frame[col].to_numpy()[start:stop]


def test_predict_ar1_matches_stata(arma):
    r = _fit(arma["x"], order=(1, 0, 0))
    # predict dy1, dynamic(101); predict dym1, mse dynamic(101); obs 100-103
    p = r.predict(dynamic=100)
    np.testing.assert_allclose(
        _rows(p, "prediction", 99, 103),
        [1.26509045041, 2.45655231891, 2.27684247546, 2.15993424403],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _rows(p, "mse", 99, 103),
        [1.10115454902, 1.10115454902, 1.56716400238, 1.76437956201],
        atol=1e-6,
    )
    # predict t01, t0(101); predict t0m1, mse t0(101); obs 101-103
    p = r.predict(t0=100)
    np.testing.assert_allclose(
        _rows(p, "prediction", 100, 103),
        [1.94230392951, 3.00918505562, 2.50853037149],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _rows(p, "mse", 100, 102), [1.90907770385, 1.10115454902], atol=1e-6
    )
    assert p["prediction"].iloc[:100].isna().all()


def test_predict_ma2_matches_stata(arma):
    r = _fit(arma["x"], order=(0, 0, 2))
    p = r.predict(dynamic=100)
    np.testing.assert_allclose(
        _rows(p, "prediction", 99, 103),
        [1.7425151671, 2.74576663531, 2.16944086584, 1.96592644355],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _rows(p, "mse", 99, 103),
        [1.03705606812, 1.03705606812, 1.73217299242, 1.77597281637],
        atol=1e-6,
    )
    p = r.predict(t0=100)
    np.testing.assert_allclose(
        _rows(p, "prediction", 100, 103),
        [1.96592644355, 2.89747747005, 2.09552108979],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _rows(p, "mse", 100, 103),
        [1.77597281637, 1.18608946664, 1.06641402561],
        atol=1e-6,
    )


def test_predict_integrated_levels_match_stata(arma):
    # arima lvl, arima(1,1,0); predict dy3, y dynamic(101); predict t03, y t0(101)
    r = _fit(arma["lvl"], order=(1, 1, 0), trend="c")
    p = r.predict(dynamic=100)
    np.testing.assert_allclose(
        _rows(p, "prediction", 99, 103),
        [197.86306134, 201.788867924, 204.062200413, 206.217479357],
        atol=1e-6,
    )
    # mse here is of the level; Stata's (1.10745, 1.10745, 1.57735, 1.77672)
    # is of the differenced series. Level h-step MSE = sigma2 sum (cum psi)^2.
    s2, phi = r.params["sigma2"], r.params["ar.L1"]
    cum = np.cumsum(phi ** np.arange(3))
    np.testing.assert_allclose(
        _rows(p, "mse", 100, 103), s2 * np.cumsum(cum**2), rtol=1e-10
    )
    p = r.predict(t0=100)
    np.testing.assert_allclose(
        _rows(p, "prediction", 100, 103),
        [201.268999292, 205.924517142, 208.235913365],
        atol=1e-6,
    )
    assert p["mse"].iloc[100] == pytest.approx(1.92366078381, abs=1e-6)


def test_predict_structural_and_regressor_match_stata(arma):
    # arima x t, ar(1); predict dy4, dynamic(101); predict st4, structural
    r = _fit("x", order=(1, 0, 0), exog=["t"], data=arma)
    np.testing.assert_allclose(
        _rows(r.predict(dynamic=100), "prediction", 99, 103),
        [1.25433524352, 2.44580110596, 2.25863511894, 2.13643627711],
        atol=1e-6,
    )
    st = r.predict(structural=True)
    np.testing.assert_allclose(
        _rows(st, "prediction", 99, 103),
        [1.91429217779, 1.91314991794, 1.91200765809, 1.91086539823],
        atol=1e-6,
    )
    # identity: structural = const + b * t
    np.testing.assert_allclose(
        st["prediction"],
        r.params["const"] + r.params["t"] * arma["t"].to_numpy(),
        rtol=1e-12,
    )


def test_predict_after_condition_matches_stata(arma):
    # arima x, arima(1,0,1) condition; predict dy5, dynamic(101)
    r = _fit(arma["x"], order=(1, 0, 1), method="condition")
    p = r.predict(dynamic=100)
    np.testing.assert_allclose(
        _rows(p, "prediction", 99, 103),
        [1.59826511884, 2.79359605234, 2.30524057268, 2.10627103267],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _rows(p, "mse", 99, 103),
        [1.01507460038, 1.01507460038, 1.76531047348, 1.8898476135],
        atol=2e-6,
    )


def test_predict_identities(arma):
    r = _fit(arma["x"], order=(1, 0, 0))
    one_step = r.predict()
    np.testing.assert_allclose(
        one_step["prediction"], np.asarray(r.fitted_values), rtol=1e-12
    )
    # dynamic from t0: the first dynamic prediction is the one-step one
    dyn = r.predict(dynamic=100)
    np.testing.assert_allclose(
        dyn["prediction"].iloc[:101], one_step["prediction"].iloc[:101], rtol=1e-12
    )
    # AR(1) dynamic path decays geometrically to the mean
    mu, phi = r.params["const"], r.params["ar.L1"]
    path = dyn["prediction"].to_numpy()[100:110] - mu
    np.testing.assert_allclose(path[1:], phi * path[:-1], rtol=1e-10)


def test_predict_refusals(arma):
    r = _fit(arma["x"], order=(1, 0, 1), method="css")
    with pytest.raises(MethodIncompatibility, match="t0"):
        r.predict(t0=50)
    r = _fit(arma["lvl"], order=(1, 1, 0))
    with pytest.raises(MethodIncompatibility, match="structural"):
        r.predict(structural=True)
    with pytest.raises(MethodIncompatibility, match="outside the sample"):
        r.predict(dynamic=10_000)


def test_css_refusals(arma):
    with pytest.raises(MethodIncompatibility):
        _fit(arma["x"], auto=True, method="css")
    with pytest.raises(ValueError, match="css"):
        _fit(arma["x"], order=(1, 0, 0), method="not-a-method")


# ---------------------------------------------------------------------------
# estat dwatson p-value
# ---------------------------------------------------------------------------


def test_estat_dwatson_reports_exact_pvalue():
    fit = sp.regress("y ~ x1 + x2", data=dw_frames()[40])
    out = sp.estat(fit, "dwatson", print_results=False)
    # unchanged statistic; p-value = lmtest::dwtest(exact = TRUE), Pan vs Imhof
    assert out["statistic"] == pytest.approx(1.8968914779204, rel=1e-12)
    assert out["pvalue"] == pytest.approx(0.362816426829731, abs=1e-9)
    assert out["pvalue_method"] == "exact"
    assert out["alternative"] == "greater"


def test_dwtest_identities_and_errors():
    fit = sp.regress("y ~ x1 + x2", data=dw_frames()[40])
    g = sp.dwtest(fit, alternative="greater")
    l_ = sp.dwtest(fit, alternative="less")
    t = sp.dwtest(fit, alternative="two_sided")
    assert g["pvalue"] + l_["pvalue"] == pytest.approx(1.0, abs=1e-12)
    assert t["pvalue"] == pytest.approx(2 * min(g["pvalue"], l_["pvalue"]), rel=1e-12)
    with pytest.raises(ValueError, match="dwtest"):
        sp.dwtest(fit, alternative="sideways")


# ---------------------------------------------------------------------------
# ar_yw, periodogram kernel, cross_spectrum, gph: argument handling
# ---------------------------------------------------------------------------


def test_ar_yw_white_noise_order_zero_and_errors():
    x = ar2_and_arma11()["ar2"]["x"].to_numpy()
    with pytest.raises(ValueError, match="ar_yw"):
        sp.ar_yw(x, order_max=-1)
    with pytest.raises(ValueError, match="ar_yw"):
        sp.ar_yw(x[:3], order_max=5, aic=False)
    # order 0 (R refuses order.max < 1): white noise, var.pred = var(x)
    a0 = sp.ar_yw(x, order_max=0, aic=False)
    assert a0.order == 0
    assert a0.var_pred == pytest.approx(np.var(x, ddof=1), rel=1e-12)
    a = sp.ar_yw(x, order_max=1, aic=False)
    # AR(1) Yule-Walker coefficient is the lag-1 autocorrelation
    xc = x - x.mean()
    r1 = (xc[1:] @ xc[:-1]) / (xc @ xc)
    assert a.params.iloc[0] == pytest.approx(r1, rel=1e-12)


def test_periodogram_default_kernel_unchanged():
    x = xy_frame()["x"]
    a = sp.periodogram(x, method="smoothed", spans=9)
    b = sp.periodogram(x, method="smoothed", spans=9, kernel="modified.daniell")
    np.testing.assert_array_equal(a.table["spectrum"], b.table["spectrum"])
    with pytest.raises(ValueError, match="periodogram"):
        sp.periodogram(x, method="smoothed", spans=9, kernel="parzen")


def test_cross_spectrum_identities_and_errors():
    d = xy_frame()
    res = sp.cross_spectrum(d, "x", "y", spans=9, kernel="daniell")
    tab = res.table
    assert (tab["coherence"].between(0, 1)).all()
    # |f_xy|^2 = co^2 + quad^2 = coh * f_x * f_y
    np.testing.assert_allclose(
        tab["cospectrum"] ** 2 + tab["quadrature"] ** 2,
        tab["coherence"] * tab["spec_x"] * tab["spec_y"],
        rtol=1e-10,
    )
    # a series with itself: coherence 1, phase 0
    same = sp.cross_spectrum(d["x"], d["x"], spans=9)
    np.testing.assert_allclose(same.table["coherence"], 1.0, rtol=1e-12)
    np.testing.assert_allclose(same.table["phase"], 0.0, atol=1e-12)
    # F threshold: F / (df/2 - 1 + F), F = qf(1 - alpha, 2, df - 2)
    from scipy.stats import f as fdist

    F = fdist.ppf(0.999, 2, res.df - 2)
    assert res.coherence_threshold(0.001) == pytest.approx(
        F / (res.df / 2 - 1 + F), rel=1e-12
    )
    with pytest.raises(ValueError, match="cross_spectrum"):
        sp.cross_spectrum(d["x"], d["y"].iloc[:-1], spans=9)
    with pytest.raises(ValueError, match="cross_spectrum"):
        sp.cross_spectrum(d["x"], d["y"], spans=1)


def test_gph_errors():
    with pytest.raises(ValueError, match="gph"):
        sp.gph(fd_frame()["y"], bandwidth=1.5)


# ---------------------------------------------------------------------------
# arfima / ucm
# ---------------------------------------------------------------------------


def test_arfima_acvf_identities():
    # ARFIMA(0, d, 1): gamma(0) = (1 + th^2) g_d(0) + 2 th g_d(1), sigma2 = 1
    from scipy.special import gammaln

    dd, th = 0.3, 0.4
    h = np.arange(3)
    gd = np.exp(
        gammaln(1 - 2 * dd)
        + gammaln(h + dd)
        - gammaln(dd)
        - gammaln(1 - dd)
        - gammaln(h + 1 - dd)
    )
    g = arfima_acvf(np.empty(0), np.array([th]), dd, 3)
    assert g[0] == pytest.approx((1 + th**2) * gd[0] + 2 * th * gd[1], rel=1e-12)
    # d = 0, AR(1): gamma(h) = phi^h / (1 - phi^2)
    g = arfima_acvf(np.array([0.5]), np.empty(0), 0.0, 5)
    np.testing.assert_allclose(g, 0.5 ** np.arange(5) / 0.75, rtol=1e-12)


def test_arfima_errors_and_forecast():
    d = fd_frame()
    with pytest.raises(ValueError, match="arfima"):
        sp.arfima(d["y"], method="mpl")
    with pytest.raises(MethodIncompatibility, match="arfima"):
        sp.arfima("y", exog=["t"], data=d, method="whittle")
    res = sp.arfima(d["z"], trend="n")
    fc = res.forecast(50)
    # stationary long-memory forecasts shrink towards zero (no constant)
    assert abs(fc["forecast"].iloc[-1]) < abs(fc["forecast"].iloc[0])
    assert (np.diff(fc["se"]) >= -1e-12).all()


def test_ucm_errors():
    y = pd.Series(np.arange(40, dtype=float))
    with pytest.raises(ValueError, match="ucm"):
        sp.ucm(y, model="cycle")
    with pytest.raises(ValueError, match="ucm"):
        sp.ucm(y, model="llevel", vce="robust")
