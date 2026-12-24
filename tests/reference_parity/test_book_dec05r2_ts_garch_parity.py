"""Reference parity of sp.acd, sp.keenan_test, sp.tsay_test and
sp.phillips_ouliaris (round-2 textbook items, December 2026).

The series are simulated here with fixed seeds; the reference runs read
the same draws written with ``%.17g``. References, run as black boxes:

* ``acd``: Ruey Tsay's ``acd.r`` (the program of *An Introduction to
  Analysis of Financial Data with R*, ch. 6) and R ACDm 1.1
  ``acdFit(model="ACD")``;
* ``keenan_test`` / ``tsay_test``: R TSA 1.3 ``Keenan.test`` /
  ``Tsay.test`` (``Tsay.test`` prints four significant digits);
* ``phillips_ouliaris``: R urca 1.3 ``ca.po`` and tseries 0.10
  ``po.test``.
"""

from __future__ import annotations

from math import gamma

import numpy as np
import pandas as pd
import pytest
from scipy.special import loggamma

import statspai as sp

from ._exact_derivs import gradient, hessian, maximise


def _durations() -> np.ndarray:
    rng = np.random.default_rng(99)
    T = 1500
    k = 0.8
    c = gamma(1 + 1 / k)
    eps = rng.weibull(k, size=T + 200) / c  # mean one
    x = np.zeros(T + 200)
    psi = np.ones(T + 200)
    for t in range(1, T + 200):
        psi[t] = 0.1 + 0.15 * x[t - 1] + 0.75 * psi[t - 1]
        x[t] = psi[t] * eps[t]
    return x[200:]


def _bilinear() -> np.ndarray:
    rng = np.random.default_rng(55)
    T = 300
    e = rng.standard_normal(T + 50)
    x = np.zeros(T + 50)
    for t in range(2, T + 50):
        x[t] = 0.4 * x[t - 1] - 0.2 * x[t - 2] + 0.35 * x[t - 1] * e[t - 1] + e[t]
    return x[50:]


def _cointegrated() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    T = 250
    x1 = np.cumsum(rng.standard_normal(T))
    x2 = np.cumsum(rng.standard_normal(T))
    u = np.zeros(T)
    e = rng.standard_normal(T)
    for t in range(1, T):
        u[t] = 0.6 * u[t - 1] + e[t]
    return pd.DataFrame({"y": 1 + 0.8 * x1 - 0.5 * x2 + u, "x1": x1, "x2": x2})


@pytest.fixture(scope="module")
def dur():
    return _durations()


# ------------------------------------------------------------------ ACD


def _acd_loglik(x, dist, order=(1, 1)):
    """Conditional ACD log likelihood for real or complex parameters, with
    Tsay's presample (``psi`` starts at the mean, and the starting periods
    leave the sum)."""
    r, s = order
    t0 = max(r, s)

    def f(p):
        psi = np.full(x.size, x.mean(), dtype=complex)
        for t in range(t0, x.size):
            psi[t] = p[0] + sum(p[1 + i] * x[t - 1 - i] for i in range(r))
            psi[t] += sum(p[1 + r + j] * psi[t - 1 - j] for j in range(s))
        psi = psi[t0:]
        e = x[t0:] / psi
        if dist == "exponential":
            return (-e - np.log(psi)).sum()
        k = p[1 + r + s]
        m = p[2 + r + s] if dist == "gengamma" else 1.0
        lam = np.exp(loggamma(m) - loggamma(m + 1 / k))
        out = np.log(k) - loggamma(m) + (m * k - 1) * np.log(e)
        return (out - m * k * np.log(lam) - (e / lam) ** k - np.log(psi)).sum()

    return f


def _check_acd_gap(fit, f, coef, ll, short):
    """The reference's own likelihood value at its estimates, ours at a higher
    point with a zero score, and exact Newton steps from one to the other."""
    ours, coef = fit.params.to_numpy(float), np.asarray(coef)
    assert f(coef).real == pytest.approx(ll, rel=1e-12)
    assert f(ours).real == pytest.approx(fit.log_likelihood, rel=1e-12)
    assert fit.log_likelihood > ll
    info = -hessian(f, ours)
    g0, g1 = gradient(f, ours), gradient(f, coef)
    assert np.sqrt(g0 @ np.linalg.solve(info, g0)) < 1e-8  # standard errors
    assert np.sqrt(g1 @ np.linalg.solve(info, g1)) > short
    np.testing.assert_allclose(maximise(f, coef), ours, rtol=1e-7)
    exact = np.sqrt(np.diag(np.linalg.inv(info)))
    # ours come from numerical derivatives: 1.2e-6 away with the BLAS of one
    # platform, 1e-7 with that of another
    np.testing.assert_allclose(fit.std_errors.to_numpy(), exact, rtol=5e-6)


@pytest.mark.parametrize(
    "dist, coef, se, ll",
    [
        # acd(x, order=c(1,1), cond.dist="exp")
        (
            "exponential",
            [0.1145684929185358, 0.1395359945266840, 0.7611577767759912],
            [0.03717518240325200, 0.02524128108383560, 0.05239896992438287],
            -1614.64271709784,
        ),
        # acd(x, order=c(1,1), cond.dist="weibull")
        (
            "weibull",
            [0.1187053884110323, 0.1402750897135712, 0.7570098640186924,
             0.8167761457379307],
            [0.04681091421831832, 0.03137599174850107, 0.06567865778370502,
             0.01656915670461337],
            -1559.464704734085,
        ),
        # acd(x, order=c(1,1), cond.dist="gamma")
        (
            "gengamma",
            [0.1170463436943088, 0.1398171359631165, 0.7586153150139338,
             0.8809070198906001, 0.8851534731664961],
            [0.04564007203154909, 0.03071174790794551, 0.06417816095954865,
             0.07583420387166606, 0.11894761969894474],
            -1559.069383656228,
        ),
    ],
)  # fmt: skip
def test_acd_matches_tsay(dur, dist, coef, se, ll):
    fit = sp.acd(dur, dist=dist)
    # our optimum is at least Tsay's (nlminb stops slightly earlier)
    assert fit.log_likelihood >= ll - 1e-9
    assert abs(fit.log_likelihood - ll) < 1e-6
    # nlminb stops short; _check_acd_gap leads from its estimates to ours, and
    # test_ts1_dynamic_parity.py has the standard errors at the maximum
    assert np.all(np.abs(fit.params.to_numpy() - coef) <= 1e-3 * np.asarray(se))
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=5e-5)
    _check_acd_gap(fit, _acd_loglik(dur, dist), coef, ll, 1e-6)


def test_acd_order_1_2_matches_tsay(dur):
    # acd(x, order=c(1,2), cond.dist="exp"): -loglik 1613.261557405025
    fit = sp.acd(dur, order=(1, 2))
    assert abs(fit.log_likelihood - (-1613.261557405025)) < 1e-6
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [
            0.1226085527984590,
            0.1622483981976813,
            0.4803113366386951,
            0.2514404316434694,
        ],
        atol=2e-6,
    )
    coef = [0.1226085527984590, 0.1622483981976813]
    coef += [0.4803113366386951, 0.2514404316434694]
    f = _acd_loglik(dur, "exponential", (1, 2))
    _check_acd_gap(fit, f, coef, -1613.261557405025, 1e-6)


@pytest.mark.parametrize(
    "dist, coef, ll",
    [
        # ACDm: acdFit(x, model="ACD", dist="exponential", order=c(1,1))
        ("exponential", [0.1146877919431314, 0.1395990929252329, 0.7609937469646180],
         -1615.571108303032),
        # ACDm: acdFit(x, model="ACD", dist="weibull", order=c(1,1))
        ("weibull", [0.1185583661441045, 0.1401860117123056, 0.7572025715325421,
                     0.8171477744190311], -1560.575426285508),
    ],
)  # fmt: skip
def test_acd_acdm_presample(dur, dist, coef, ll):
    fit = sp.acd(dur, dist=dist, presample="acdm")
    assert fit.n_used == fit.n
    # ACDm stops about 1e-5 short of the maximum
    assert fit.log_likelihood >= ll - 1e-9
    assert abs(fit.log_likelihood - ll) < 2e-5
    np.testing.assert_allclose(fit.params.to_numpy(), coef, atol=2e-4)
    # polished to the maximum of its own likelihood ACDm gives our estimates
    # and standard errors: test_ts1_dynamic_parity.py::test_acd_matches_acdm


# ----------------------------------------------------- Keenan and Tsay


def test_keenan_matches_tsa():
    x = _bilinear()
    # TSA: Keenan.test(x) -> order 2 (ar() AIC), 70.85221922769288,
    #      p 1.710995645837530e-15; Keenan.test(x, order=3) ->
    #      69.54108375179476, p 2.990312857804525e-15. TSA fits without an
    #      intercept: constant=False.
    k2 = sp.keenan_test(x, constant=False)
    assert k2.order == 2 and k2.order_selected
    assert abs(k2.statistic - 70.85221922769288) < 1e-9
    assert abs(k2.pvalue / 1.710995645837530e-15 - 1) < 1e-8
    k3 = sp.keenan_test(x, order=3, constant=False)
    assert abs(k3.statistic - 69.54108375179476) < 1e-9
    assert abs(k3.pvalue / 2.990312857804525e-15 - 1) < 1e-8


def test_tsay_matches_tsa():
    x = _bilinear()
    # TSA: Tsay.test(x) -> 22.25, p 5.269e-13, order 2;
    #      Tsay.test(x, order=3) -> 11.76, p 8.708e-12 (signif(., 4))
    t2 = sp.tsay_test(x)
    assert t2.order == 2 and t2.df == (3, 292)
    assert round(t2.statistic, 2) == 22.25
    assert abs(t2.pvalue / 5.269e-13 - 1) < 1e-4
    t3 = sp.tsay_test(x, order=3)
    assert round(t3.statistic, 2) == 11.76
    assert abs(t3.pvalue / 8.708e-12 - 1) < 1e-4


# -------------------------------------------------- Phillips-Ouliaris


@pytest.mark.parametrize(
    "trend, lags, test, value",
    [
        # urca: ca.po(z, demean=, lag=, type=)
        ("n", "short", "Pu", 119.4747000119103),
        ("n", "short", "Pz", 134.6696095157174),
        ("n", "long", "Pu", 107.459841992361),
        ("n", "long", "Pz", 137.2857841138043),
        ("c", "short", "Pu", 147.9999004753654),
        ("c", "long", "Pu", 79.95036550748128),
        ("ct", "short", "Pu", 152.223612374319),
        ("ct", "long", "Pu", 79.61815827510782),
        # tseries: po.test(z, demean=, lshort=)
        ("c", "short", "Zalpha", -104.9421241269352),
        ("c", "long", "Zalpha", -78.82585985170492),
        ("n", "short", "Zalpha", -78.13086677175367),
        ("n", "long", "Zalpha", -66.68671879683188),
    ],
)
def test_phillips_ouliaris_matches_urca_tseries(trend, lags, test, value):
    res = sp.phillips_ouliaris(_cointegrated(), trend=trend, lags=lags, test=test)
    assert abs(res.statistic / value - 1) < 1e-10


def test_phillips_ouliaris_pz_demeaned_and_critical_values():
    df = _cointegrated()
    # urca: ca.po(scale(z, scale=FALSE), demean="constant", type="Pz")
    # -> 167.3466308595392 (urca forms M_zz from the series as given, so
    # it equals ours, which detrends M_zz, on demeaned input)
    res = sp.phillips_ouliaris(df - df.mean(), trend="c", test="Pz")
    assert abs(res.statistic / 167.3466308595392 - 1) < 1e-10
    # and the statistic does not depend on the levels of the series
    shifted = sp.phillips_ouliaris(df + 100.0, trend="c", test="Pz")
    assert abs(shifted.statistic / res.statistic - 1) < 1e-9
    # ca.po(z, demean="constant", type="Pz")@cval for three series
    assert res.critical_values == {0.10: 80.2034, 0.05: 89.7619, 0.01: 109.4525}
    assert res.cointegrated is True
    # po.test(z[, 1:2]) -> -10.85434973735864 (p-value above 0.15)
    two = sp.phillips_ouliaris(df[["y", "x1"]], test="Zalpha")
    assert abs(two.statistic / -10.85434973735864 - 1) < 1e-10
