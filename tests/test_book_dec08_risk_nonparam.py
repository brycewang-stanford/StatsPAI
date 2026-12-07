"""2026-12-08 book items: VaR backtesting tools and nonparametric bandwidths.

* Danielsson, Financial Risk Forecasting (C4): ``value_at_risk(es_rule=,
  zero_mean=, portfolio_weights=)``, ``sp.rolling_var``, ``sp.var_backtest``.
  The R / rugarch reference numbers are in
  ``tests/reference_parity/test_book_dec08_risk_nonparam_parity.py``; the
  tests here are identities and edge cases.
* Henderson-Parmeter (C3, C4) and Tsay-Chen (C3): ``kernel='triweight'``,
  ``kdensity(bw_method='lscv' | 'lcv')``, ``lpoly(bandwidth='cv' | 'aicc')``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.nonparametric._bw_cv import (
    density_cv_objective,
    kernel_convolution,
    lpoly_cv_objective,
)
from statspai.nonparametric.kdensity import _kernel_fn as kd_kernel
from statspai.nonparametric.lpoly import _kernel_fn as lp_kernel
from statspai.nonparametric.lpoly import _local_poly_fit


def _returns(n=600, seed=11):
    rs = np.random.RandomState(seed)
    return np.round(0.01 * rs.standard_t(5, size=n), 6)


R = _returns()


# ---------------------------------------------------------------------------
# value_at_risk: es_rule, zero_mean, portfolio_weights
# ---------------------------------------------------------------------------


def test_es_order_rule_is_mean_of_ceil_np_smallest():
    # Danielsson Listing 5.7: ES = mean(ys[1:ceiling(n p)]); VaR = ys[op]
    res = sp.value_at_risk(R, 0.01, type=1, es_rule="order")
    ys = np.sort(R)
    k = int(np.ceil(R.size * 0.01))
    assert res.var == ys[k - 1]
    assert res.es == pytest.approx(ys[:k].mean(), rel=1e-15)
    assert res.n_tail == k and res.es_rule == "order"


def test_es_order_rule_upper_tail_mirrors_lower():
    lo = sp.value_at_risk(R, 0.05, type=1, es_rule="order")
    hi = sp.value_at_risk(-R, 0.95, es_rule="order")
    # the upper-tail mean of -R over the same ceil(n p) observations
    assert hi.es == pytest.approx(-lo.es, rel=1e-15)


def test_es_order_rule_does_not_count_a_rounding_extra():
    # 100 * 0.07 = 7.000000000000001 in floating point: still 7 observations
    x = np.arange(1.0, 101.0)
    res = sp.value_at_risk(x, 0.07, type=1, es_rule="order")
    assert res.n_tail == 7 and res.es == pytest.approx(4.0)


def test_default_es_rule_unchanged():
    res = sp.value_at_risk(R, 0.05)
    q = np.quantile(R, 0.05)
    assert res.es == pytest.approx(R[R < q].mean(), rel=1e-15)
    assert res.es_rule == "strict"


def test_zero_mean_normal_closed_form():
    # Danielsson Listings 5.9 / 5.15: VaR = sd qnorm(p), ES = -sd dnorm(z)/p
    res = sp.value_at_risk(R, 0.01, method="normal", zero_mean=True)
    sd = np.std(R, ddof=1)
    z = stats.norm.ppf(0.01)
    assert res.var == pytest.approx(sd * z, rel=1e-14)
    assert res.es == pytest.approx(-sd * stats.norm.pdf(z) / 0.01, rel=1e-14)
    assert res.mean == 0.0


def test_portfolio_weights_normal_is_quadratic_form():
    rs = np.random.RandomState(3)
    Y = pd.DataFrame(0.01 * rs.standard_normal((400, 3)), columns=list("ABC"))
    w = np.array([0.3, 0.2, 0.5])
    res = sp.value_at_risk(Y, 0.01, "normal", zero_mean=True, portfolio_weights=w)
    sigma = np.sqrt(w @ np.cov(Y.to_numpy(), rowvar=False) @ w)
    assert res.var == pytest.approx(sigma * stats.norm.ppf(0.01), rel=1e-12)
    hs = sp.value_at_risk(Y, 0.01, type=1, portfolio_weights=w)
    assert hs.var == np.sort(Y.to_numpy() @ w)[3]  # ceil(400 * 0.01) = 4th


def test_value_at_risk_option_misuse_raises():
    with pytest.raises(MethodIncompatibility):
        sp.value_at_risk(R, 0.05, method="normal", es_rule="order")
    with pytest.raises(MethodIncompatibility):
        sp.value_at_risk(R, 0.05, zero_mean=True)
    with pytest.raises(MethodIncompatibility):
        sp.value_at_risk(R, 0.05, es_rule="book")
    with pytest.raises(MethodIncompatibility):
        sp.value_at_risk(np.ones((10, 2)), 0.05, portfolio_weights=[1.0])


# ---------------------------------------------------------------------------
# rolling_var
# ---------------------------------------------------------------------------


def test_rolling_ewma_is_the_riskmetrics_recursion():
    lam, w = 0.94, 100
    s2 = np.var(R[:w], ddof=1)  # init="window"
    path = [s2]
    for t in range(1, R.size + 1):
        s2 = lam * s2 + (1 - lam) * R[t - 1] ** 2
        path.append(s2)
    res = sp.rolling_var(R, window=w, alpha=0.01, method="ewma")
    np.testing.assert_allclose(res.forecasts["sigma"], np.sqrt(path[w:-1]), rtol=1e-13)
    assert res.sigma == pytest.approx(np.sqrt(path[-1]), rel=1e-13)
    z = stats.norm.ppf(0.01)
    np.testing.assert_allclose(res.forecasts["var"], res.forecasts["sigma"] * z)


def test_rolling_historical_rows_are_value_at_risk_of_each_window():
    s = pd.Series(R, index=pd.date_range("2020-01-01", periods=R.size))
    res = sp.rolling_var(s, window=200, alpha=0.05, type=6)
    fc = res.forecasts
    assert fc.index[0] == s.index[200] and len(fc) == R.size - 200
    for j in (0, 137, len(fc) - 1):
        ref = sp.value_at_risk(R[j : j + 200], 0.05, type=6)
        assert fc["var"].iloc[j] == pytest.approx(ref.var, rel=1e-14)
        assert fc["es"].iloc[j] == pytest.approx(ref.es, rel=1e-14)
        assert fc["return"].iloc[j] == R[j + 200]
    nxt = sp.value_at_risk(R[-200:], 0.05, type=6)
    assert res.var == pytest.approx(nxt.var) and res.es == pytest.approx(nxt.es)


def test_rolling_portfolio_ewma_equals_covariance_recursion():
    rs = np.random.RandomState(5)
    Y = 0.01 * rs.standard_normal((300, 3))
    w = np.array([0.3, 0.2, 0.5])
    S = np.cov(Y, rowvar=False)  # Danielsson Listing 5.23: s = cov(y)
    for t in range(1, Y.shape[0]):
        S = 0.94 * S + 0.06 * np.outer(Y[t - 1], Y[t - 1])
    res = sp.rolling_var(
        Y, window=1, alpha=0.01, method="ewma", init="full", portfolio_weights=w
    )
    sigma_last = res.forecasts["sigma"].iloc[-1]
    assert sigma_last == pytest.approx(np.sqrt(w @ S @ w), rel=1e-12)


def test_rolling_var_bad_inputs_raise():
    with pytest.raises(DataInsufficient):
        sp.rolling_var(R, window=R.size)
    with pytest.raises(MethodIncompatibility):
        sp.rolling_var(R, window=10.5)
    with pytest.raises(MethodIncompatibility):
        sp.rolling_var(R, window=100, method="garch")
    with pytest.raises(MethodIncompatibility):
        sp.rolling_var(R, window=100, method="ewma", lam=1.0)
    with pytest.raises(MethodIncompatibility):
        sp.rolling_var(R, window=100, method="ewma", init=-1.0)
    with pytest.raises(MethodIncompatibility):
        sp.rolling_var(R, window=100, method="ewma", zero_mean=True)


def test_rolling_historical_strict_es_needs_a_tail_point():
    # window of 20 at alpha = 0.01: the type-1 quantile is the minimum,
    # nothing lies strictly below it
    with pytest.raises(DataInsufficient):
        sp.rolling_var(R, window=20, alpha=0.01, type=1)
    ok = sp.rolling_var(R, window=20, alpha=0.01, type=1, es_rule="order")
    np.testing.assert_array_equal(ok.forecasts["es"], ok.forecasts["var"])


# ---------------------------------------------------------------------------
# var_backtest
# ---------------------------------------------------------------------------


def test_backtest_without_violations_is_finite():
    x = np.zeros(200)
    bt = sp.var_backtest(x, -1.0, alpha=0.01)
    assert bt.n_violations == 0
    # -2 log (1 - p)^n against a fitted rate of zero
    assert bt.lr_uc == pytest.approx(-2 * 200 * np.log(0.99), rel=1e-14)
    assert bt.lr_ind == 0.0 and bt.lr_cc == bt.lr_uc


def test_backtest_isolated_violations_have_no_n11():
    x = np.zeros(100)
    x[[10, 50, 90]] = -5.0
    bt = sp.var_backtest(x, -1.0, alpha=0.05)
    assert (bt.n00, bt.n01, bt.n10, bt.n11) == (93, 3, 3, 0)
    pi, p01 = 3 / 99, 3 / 96
    l0 = 96 * np.log(1 - pi) + 3 * np.log(pi)
    l1 = 93 * np.log(1 - p01) + 3 * np.log(p01)  # p11 = 0 contributes 0
    assert bt.lr_ind == pytest.approx(-2 * (l0 - l1), rel=1e-12)
    assert bt.violation_ratio == pytest.approx(3 / 5)


def test_backtest_loss_scale_and_upper_tail_agree():
    v = np.full(R.size, -0.02)
    a = sp.var_backtest(R, v, alpha=0.01)
    b = sp.var_backtest(R, 0.02, alpha=0.01, var_scale="loss")
    c = sp.var_backtest(-R, 0.02, alpha=0.99)
    for key in ("n_violations", "lr_uc", "lr_ind", "lr_cc"):
        assert a[key] == b[key] == c[key]


def test_backtest_bad_inputs_raise():
    with pytest.raises(MethodIncompatibility):
        sp.var_backtest(R, np.zeros(5), alpha=0.01)
    with pytest.raises(DataInsufficient):
        sp.var_backtest(R, np.r_[np.nan, np.zeros(R.size - 1)], alpha=0.01)
    with pytest.raises(DataInsufficient):
        sp.var_backtest(np.zeros(50), -1.0, alpha=0.01, es=-2.0)
    with pytest.raises(MethodIncompatibility):
        sp.var_backtest(R, 0.02, alpha=0.99, var_scale="loss")


# ---------------------------------------------------------------------------
# triweight kernel
# ---------------------------------------------------------------------------


def test_triweight_kdensity_closed_form():
    x = np.array([-1.0, -0.2, 0.3, 0.9, 2.0])
    h, x0 = 0.8, 0.1
    res = sp.kdensity(
        pd.DataFrame({"x": x}), x="x", bandwidth=h, kernel="triweight", grid=[x0]
    )
    u = (x0 - x) / h
    ref = np.sum(np.where(np.abs(u) <= 1, 35 / 32 * (1 - u**2) ** 3, 0)) / (5 * h)
    # statsmodels KDEUnivariate(kernel="triw", fft=False) gives the same
    # density to 1e-16 on a 50-point grid
    assert res.density[0] == pytest.approx(ref, rel=1e-14)
    u = np.linspace(-1, 1, 200001)
    k = kd_kernel(u, "triweight")
    # trapezoid rule on a polynomial with zero end values: error < 1e-9
    assert np.trapezoid(k, u) == pytest.approx(1.0, abs=1e-9)
    assert np.trapezoid(u * u * k, u) == pytest.approx(1 / 9, abs=1e-9)


def test_triweight_lpoly_degree0_is_weighted_mean():
    rs = np.random.RandomState(2)
    df = pd.DataFrame({"x": rs.uniform(0, 1, 80), "y": rs.normal(size=80)})
    res = sp.lpoly(
        df, y="y", x="x", degree=0, kernel="triweight", bandwidth=0.3, grid=[0.5]
    )
    u = (df.x.to_numpy() - 0.5) / 0.3
    w = np.where(np.abs(u) <= 1, (1 - u**2) ** 3, 0)
    assert res.fitted[0] == pytest.approx(np.sum(w * df.y) / np.sum(w), rel=1e-12)


# ---------------------------------------------------------------------------
# cross-validated bandwidths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kernel,roughness",
    [
        ("gaussian", 1 / (2 * np.sqrt(np.pi))),
        ("epanechnikov", 3 / 5),
        ("biweight", 5 / 7),
        ("triweight", 350 / 429),
        ("cosine", np.pi**2 / 16),
        ("uniform", 1 / 2),
        ("triangular", 2 / 3),
    ],
)
def test_kernel_self_convolution_at_zero_is_roughness(kernel, roughness):
    # (K*K)(0) = int K^2, the kernel roughness R(K)
    assert kernel_convolution(kernel, np.zeros(1))[0] == pytest.approx(
        roughness, rel=1e-13
    )


def test_epanechnikov_self_convolution_closed_form():
    t = np.linspace(0, 2.5, 26)
    ref = np.where(t < 2, 3 / 160 * (2 - t) ** 3 * (t * t + 6 * t + 4), 0.0)
    np.testing.assert_allclose(
        kernel_convolution("epanechnikov", t), ref, rtol=0, atol=1e-14
    )


def test_lscv_criterion_equals_direct_integration():
    x = np.round(np.random.RandomState(4).normal(size=40), 3)
    h = 0.5
    for kernel in ("triweight", "gaussian"):
        g = np.linspace(x.min() - 6 * h, x.max() + 6 * h, 200001)
        f = kd_kernel((g[:, None] - x[None, :]) / h, kernel).sum(axis=1) / (40 * h)
        loo = (kd_kernel((x[:, None] - x[None, :]) / h, kernel).sum(axis=1)) - (
            kd_kernel(np.zeros(1), kernel)[0]
        )
        direct = np.trapezoid(f * f, g) - 2 * np.mean(loo / (39 * h))
        got = density_cv_objective(x, h, kernel, "lscv", kd_kernel)
        # trapezoid rule on a 2e5-point grid
        assert got == pytest.approx(direct, abs=1e-8)


def test_lpoly_cv_criterion_is_the_leave_one_out_error():
    rs = np.random.RandomState(9)
    x = rs.uniform(0, 4, 60)
    y = np.cos(x) + 0.3 * rs.normal(size=60)
    for degree, kernel in ((1, "epanechnikov"), (2, "gaussian")):
        h = 0.9
        loo = [
            y[i]
            - _local_poly_fit(
                x[i], np.delete(x, i), np.delete(y, i), h, degree, kernel
            )[0]
            for i in range(60)
        ]
        got = lpoly_cv_objective(x, y, h, degree, kernel, "cv", lp_kernel)
        assert got == pytest.approx(np.mean(np.square(loo)), rel=1e-10)


def test_kdensity_cv_rejects_weights_and_unknown_method():
    df = pd.DataFrame({"x": R, "w": 1.0})
    with pytest.raises(MethodIncompatibility):
        sp.kdensity(df, x="x", weights="w", bw_method="lscv")
    with pytest.raises(MethodIncompatibility):
        sp.kdensity(df, x="x", bw_method="ucv")


def test_lpoly_cv_on_a_line_warns_at_the_upper_end():
    # y linear in x plus noise: local linear CV keeps falling as h grows
    # towards the global OLS line, so the minimum is the end of the range
    x = np.linspace(0, 1, 40)
    noise = np.random.RandomState(1).normal(size=40)
    df = pd.DataFrame({"x": x, "y": 2 * x + noise})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sp.lpoly(df, y="y", x="x", bandwidth="cv", kernel="gaussian")
    assert any("upper end" in str(w.message) for w in rec)
