"""sp.arma_spectrum / sp.eacf / sp.boxcox_ar against R.

Reference values from R 4.x with astsa 2.x and TSA 1.3.1, printed with
``format(v, digits = 17)``; the command is next to each block. The series
are simulated here with numpy and were written to CSV (``%.17g``) for R.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"


def _arma11() -> np.ndarray:
    rng = np.random.default_rng(1)
    e = rng.normal(size=200)
    x = np.zeros(200)
    for t in range(1, 200):
        x[t] = 0.6 * x[t - 1] + e[t] + 0.5 * e[t - 1]
    return x


def _positive() -> np.ndarray:
    rng = np.random.default_rng(11)
    z = np.zeros(150)
    for t in range(1, 150):
        z[t] = 0.6 * z[t - 1] + 0.1 * rng.normal()
    return np.exp(3.0 + z)


# --------------------------------------------------------------- arma_spectrum


def test_arma_spectrum_matches_astsa_arma_spec():
    # astsa::arma.spec(ar=c(1,-.9), ma=.5, var.noise=2, n.freq=5, plot=FALSE)$spec
    r = [
        5.555555555555555358,
        31.824367004201448594,
        2.475247524752475670,
        0.197523248719718131,
        0.059453032104637336,
    ]
    tab = sp.arma_spectrum(ar=[1, -0.9], ma=[0.5], sigma2=2, n_freq=5)
    np.testing.assert_allclose(tab["freq"], [0, 0.125, 0.25, 0.375, 0.5])
    # closed form evaluated in two orders of summation: rounding only
    np.testing.assert_allclose(tab["spectrum"], r, rtol=1e-12)


def test_arma_spectrum_seasonal_model_matches_tsa_armaspec():
    # TSA::ARMAspec(list(ar=0.5, ma=-0.3, seasonal=list(sar=0.4, period=4),
    #   sigma2=1.5), freq=seq(0, 0.5, 0.1), plot=FALSE)$spec
    r = [
        8.16666666666666607,
        1.13794360407185069,
        1.57976324114044742,
        1.34437717892788400,
        0.63506107599606287,
        3.12962962962963021,
    ]
    # (1 - 0.5 B)(1 - 0.4 B^4) = 1 - 0.5 B - 0.4 B^4 + 0.2 B^5
    tab = sp.arma_spectrum(ar=[0.5, 0, 0, 0.4, -0.2], ma=[-0.3], sigma2=1.5, n_freq=6)
    np.testing.assert_allclose(tab["spectrum"], r, rtol=1e-12)


def test_arma_spectrum_integrates_to_the_variance():
    # int_{-1/2}^{1/2} f = gamma(0); gamma(0) of an AR(1) is sigma2 / (1 - phi^2)
    tab = sp.arma_spectrum(ar=[0.7], sigma2=2.0, n_freq=20001)
    f = tab["spectrum"].to_numpy()
    step = float(tab["freq"].iloc[1])
    integral = 2.0 * step * (f.sum() - 0.5 * (f[0] + f[-1]))  # trapezoid rule
    # trapezoid rule on a smooth periodic integrand: error far below 1e-8
    assert integral == pytest.approx(2.0 / (1 - 0.49), rel=1e-8)
    rad = sp.arma_spectrum(ar=[0.7], sigma2=2.0, n_freq=5, scale="radians")
    cyc = sp.arma_spectrum(ar=[0.7], sigma2=2.0, n_freq=5)
    np.testing.assert_allclose(rad["spectrum"] * 2 * np.pi, cyc["spectrum"])


def test_arma_spectrum_refuses_a_unit_root():
    with pytest.raises(MethodIncompatibility, match="unit circle"):
        sp.arma_spectrum(ar=[1.0])
    with pytest.raises(MethodIncompatibility, match="sigma2"):
        sp.arma_spectrum(ar=[0.5], sigma2=0.0)


# ------------------------------------------------------------------------ eacf


def test_eacf_matches_tsa():
    # e <- TSA::eacf(x, 3, 4); e$eacf[1, ], e$eacf[2, ], e$eacf[4, ]
    r0 = [
        0.634625294161502373,
        0.190513647695586541,
        0.073729578147488178,
        0.057051961320576466,
        -0.018351042701552592,
    ]
    r1 = [
        0.471763849881954855,
        -0.084751648190639045,
        -0.122871388831152284,
        0.053616484015151421,
        -0.013099967708646652,
    ]
    r3 = [
        0.419383046336959608,
        0.191120109219434786,
        0.154178898700210454,
        0.155310430478930700,
        -0.010375612712820175,
    ]
    res = sp.eacf(_arma11(), ar_max=3, ma_max=4)
    # iterated least squares; R and numpy agree to rounding
    np.testing.assert_allclose(res.table.loc[0], r0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.table.loc[1], r1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.table.loc[3], r3, rtol=0, atol=1e-12)
    # e$symbol
    expected = [
        ["x", "x", "o", "o", "o"],
        ["x", "o", "o", "o", "o"],
        ["x", "x", "o", "x", "o"],
        ["x", "x", "x", "x", "o"],
    ]
    assert res.symbol.to_numpy().tolist() == expected


def test_eacf_rejects_bad_orders_and_short_series():
    with pytest.raises(MethodIncompatibility):
        sp.eacf(_arma11(), ar_max=0)
    with pytest.raises(sp.exceptions.DataInsufficient):
        sp.eacf(_arma11()[:30], ar_max=7, ma_max=13)


# ------------------------------------------------------------------ boxcox_ar


def test_boxcox_ar_yule_walker_matches_tsa():
    # pdf(NULL); r <- TSA::BoxCox.ar(y, method = "yule-walker")
    # r$mle; r$ci; r$loglike[c(1, 11, 21, 31, 41)]
    res = sp.boxcox_ar(_positive(), method="yule-walker")
    assert res.mle == pytest.approx(-0.3)
    assert res.ci == pytest.approx((-1.3, 0.7))
    r = [
        398.04359330753863,
        402.26586003827964,
        403.05698310444984,
        400.39547729233027,
        394.33175656484815,
    ]
    # Yule-Walker is closed form: R and numpy agree to rounding
    np.testing.assert_allclose(res.loglik.iloc[[0, 10, 20, 30, 40]], r, rtol=1e-11)


def test_boxcox_ar_mle_matches_tsa():
    # pdf(NULL); r <- TSA::BoxCox.ar(y); r$mle; r$ci;
    # r$loglike[c(1, 11, 21, 31, 41)]; ar(log(y / (max(y) + 1)), method="mle")$order
    res = sp.boxcox_ar(_positive())
    assert res.order_max == 1
    assert res.mle == pytest.approx(-0.3)
    assert res.ci == pytest.approx((-1.3, 0.7))
    r = [
        400.51175017947230,
        404.48742690399899,
        405.03077474941659,
        402.13959158360325,
        395.87822525272122,
    ]
    # R's arima0 stops short of the maximum (its "possible convergence
    # problem"); our fits reach a higher likelihood, so R is lower by < 1e-5
    got = res.loglik.iloc[[0, 10, 20, 30, 40]].to_numpy()
    np.testing.assert_allclose(got, r, rtol=4e-6)
    assert np.all(got >= np.asarray(r) - 1e-9)
    # the same fits by stats::arima, run to the end
    tight = pd.read_csv(FIX / "boxcox_ar_tight_R.csv")
    np.testing.assert_allclose(res.loglik.index[[0, 10, 20, 30, 40]], tight["lambda"])
    np.testing.assert_allclose(got, tight["loglik"], rtol=1e-9)


def test_boxcox_ar_exact_likelihood_equals_r_arima_ml():
    # y <- y / (max(abs(y)) + 1)
    # f <- arima(log(y), order = c(2, 0, 0), method = "ML",
    #            optim.control = list(reltol = 1e-14)); f$coef; f$loglik; f$sigma2
    from statspai.timeseries._boxcox_ar_core import ar_profile

    y = _positive()
    z = np.log(y / (np.max(np.abs(y)) + 1.0))
    phi = np.array([0.6047578968014164502, -0.0611919404738353878])
    # partial autocorrelations of the AR(2) (Durbin-Levinson step-down)
    a2 = phi[1]
    a1 = (phi[0] + a2 * phi[0]) / (1 - a2**2)
    ll, sigma2 = ar_profile(z, np.array([a1, a2]))
    # the mean is profiled out here, estimated by R: same optimum to 1e-8
    assert ll == pytest.approx(143.0568530795784170095, abs=1e-8)
    assert sigma2 == pytest.approx(0.0086692777040228413, rel=1e-7)


def test_boxcox_ar_refuses_non_positive_series():
    y = _positive()
    y[3] = 0.0
    with pytest.raises(MethodIncompatibility, match="positive"):
        sp.boxcox_ar(y, method="yw")
    with pytest.raises(MethodIncompatibility, match="method"):
        sp.boxcox_ar(_positive(), method="burg")
