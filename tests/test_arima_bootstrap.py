"""``sp.arima_bootstrap``: invariances, conditioning, refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _arma(n=100, phi=0.6, theta=0.0, seed=0):
    e = np.random.default_rng(seed).normal(size=n + 1)
    y = np.zeros(n + 1)
    for t in range(1, n + 1):
        y[t] = phi * y[t - 1] + e[t] + theta * e[t - 1]
    return y[1:]


def test_seeded_and_equivariant_to_units():
    y = _arma()
    a = sp.arima_bootstrap(sp.arima(y, order=(1, 0, 0)), 30, seed=3)
    b = sp.arima_bootstrap(sp.arima(y, order=(1, 0, 0)), 30, seed=3)
    pd.testing.assert_frame_equal(a.draws, b.draws)
    c = sp.arima_bootstrap(sp.arima(1e4 * y, order=(1, 0, 0)), 30, seed=3)
    np.testing.assert_allclose(c.draws["ar.L1"], a.draws["ar.L1"], atol=1e-4)
    np.testing.assert_allclose(c.std_errors["const"], 1e4 * a.std_errors["const"], 1e-4)
    np.testing.assert_allclose(
        c.std_errors["sigma2"], 1e8 * a.std_errors["sigma2"], 1e-4
    )


def test_a_differenced_model_is_the_model_of_the_differences():
    w = _arma(80, 0.5, 0.4, seed=5) + 0.3
    inner = sp.arima_bootstrap(sp.arima(w, order=(1, 0, 1)), 25, seed=1)
    y = 100 + np.r_[0.0, np.cumsum(w)]
    outer = sp.arima_bootstrap(sp.arima(y, order=(1, 1, 1), trend="c"), 25, seed=1)
    assert list(outer.draws.columns) == ["drift", "ar.L1", "ma.L1", "sigma2"]
    np.testing.assert_allclose(outer.draws["drift"], inner.draws["const"], atol=1e-3)
    np.testing.assert_allclose(outer.draws["ar.L1"], inner.draws["ar.L1"], atol=1e-3)
    # the sp.arimax fit of the same model gives the same distribution
    other = sp.arima_bootstrap(sp.arimax(y, (1, 1, 1), trend="c"), 25, seed=1)
    np.testing.assert_allclose(other.draws["ar.L1"], outer.draws["ar.L1"], atol=1e-3)


def test_percentile_basic_and_normal_limits():
    res = sp.arima_bootstrap(sp.arima(_arma(), order=(1, 0, 0)), 60, seed=2)
    pct, bas = res.conf_int(0.1), res.conf_int(0.1, "basic")
    np.testing.assert_allclose(pct["lower"] + bas["upper"], 2 * res.params)
    assert pct.loc["ar.L1", "lower"] == pytest.approx(
        np.quantile(res.draws["ar.L1"], 0.05)
    )
    nor = res.conf_int(0.1, "normal")
    np.testing.assert_allclose(
        nor["upper"] - nor["lower"], 3.28971 * res.std_errors, 1e-5
    )
    np.testing.assert_allclose(res.bias, res.draws.mean() - res.params)
    assert "percentile" not in res.summary() and "60 series" in res.summary()


def test_conditioning_keeps_the_first_values():
    # an AR(2) whose first two values are far out: with everything else pure
    # noise of tiny variance, conditional series pin the coefficients down
    n = 60
    y = np.zeros(n)
    y[:2] = 50.0, 45.0
    e = 1e-2 * np.random.default_rng(0).normal(size=n)
    for t in range(2, n):
        y[t] = 1.2 * y[t - 1] - 0.4 * y[t - 2] + e[t]
    fit = sp.arimax(y, (2, 0, 0), trend="n")
    cond = sp.arima_bootstrap(fit, 25, start="conditional", seed=1)
    stat = sp.arima_bootstrap(fit, 25, seed=1)
    assert cond.std_errors["ar.L1"] < 0.4 * stat.std_errors["ar.L1"]


def test_seasonal_and_failures_are_reported():
    e = np.random.default_rng(4).normal(size=81)
    w = e[1:] - 0.5 * e[:-1]
    y = np.zeros(84)
    y[4:] = w
    for t in range(4, 84):
        y[t] += y[t - 4]
    res = sp.arima_bootstrap(
        sp.arima(y, order=(0, 0, 1), seasonal_order=(0, 1, 1, 4)), 20, seed=0
    )
    assert len(res.draws) + res.n_failed == 20
    assert (res.draws[["ma.L1", "ma.S.L4"]].abs() <= 1 + 1e-9).all().all()


def test_refusals():
    y = _arma()
    x = np.arange(100.0) % 7
    fit = sp.arima(y, order=(1, 0, 0))
    for bad in (
        lambda: sp.arima_bootstrap(y),
        lambda: sp.arima_bootstrap(fit, 1),
        lambda: sp.arima_bootstrap(fit, errors="t"),
        lambda: sp.arima_bootstrap(fit, start="fixed"),
        lambda: sp.arima_bootstrap(sp.arima(y, order=([1, 3], 0, 0)), 5),
        lambda: sp.arima_bootstrap(sp.arima(y, order=(1, 0, 0), exog=x), 5),
        lambda: sp.arima_bootstrap(sp.arimax(y, (1, 0, 0), exog=x), 5),
        lambda: sp.arima_bootstrap(sp.arima(y, order=(1, 0, 0), method="css"), 5),
    ):
        with pytest.raises(MethodIncompatibility):
            bad()
