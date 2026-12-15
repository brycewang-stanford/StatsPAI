"""``sp.schmidt_phillips_test``: formulae, invariance, size and power."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.timeseries.schmidt_phillips import _bartlett, _null_draws, _statistics


def test_linear_trend_statistics_from_their_definition():
    y = np.cumsum(np.random.default_rng(0).normal(size=60) + 0.3)
    n = y.size
    res = sp.schmidt_phillips_test(y, lags=0, n_sim=300)
    xi = (y[-1] - y[0]) / (n - 1)
    S = y - y[0] - xi * np.arange(n)
    X = np.column_stack([np.ones(n - 1), S[:-1]])
    dy = np.diff(y)
    b, rss = np.linalg.lstsq(X, dy, rcond=None)[:2]
    se = np.sqrt(rss[0] / (n - 3) * np.linalg.inv(X.T @ X)[1, 1])
    assert res.rho == pytest.approx(n * b[1], rel=1e-9)
    assert res.tau == pytest.approx(b[1] / se, rel=1e-9)
    assert res.omega2 == 1.0 and res.statistic == pytest.approx(res.tau)


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_invariant_to_the_trend_and_to_units(degree):
    n = 120
    rng = np.random.default_rng(degree)
    y = np.cumsum(rng.normal(size=n))
    t = np.arange(n) / n
    moved = 1e5 * (y + 40 + sum(30 * (-1) ** j * t**j for j in range(1, degree + 1)))
    a = sp.schmidt_phillips_test(y, degree, n_sim=300)
    b = sp.schmidt_phillips_test(moved, degree, n_sim=300)
    np.testing.assert_allclose(a.table["statistic"], b.table["statistic"], rtol=1e-7)
    assert a.lags == b.lags == 4


def test_size_under_serial_correlation_and_power():
    # innovations e_t + 0.5 e_{t-1}: without the correction the test hardly
    # ever rejects a true unit root; with it the level comes back towards 5%,
    # slowly (0.016 for 200 observations, 0.032 for 1000)
    n, reps = 1000, 2000
    rng = np.random.default_rng(5)
    e = rng.normal(size=(reps, n + 1))
    y = np.cumsum(e[:, 1:] + 0.5 * e[:, :-1], axis=1)
    rate = {}
    for lags in (0, 8):
        tau, _, omega2 = _statistics(y, 1, _bartlett(lags))
        bound = np.quantile(_null_draws(n, 1, lags, 4000, 0)[:, 0], 0.05)
        rate[lags] = np.mean(tau / np.sqrt(omega2) < bound)
    assert rate[0] < 0.01
    assert 0.02 < rate[8] < 0.06
    z = 0.1 * np.arange(200) + rng.normal(size=200)
    assert sp.schmidt_phillips_test(z, n_sim=4000).pvalue < 0.001


def test_reading_and_refusals():
    y = pd.Series(np.cumsum(np.random.default_rng(1).normal(size=80)))
    res = sp.schmidt_phillips_test("g", data=pd.DataFrame({"g": y}), n_sim=400)
    assert "tau: the unit root is" in res.summary()
    assert res.pvalue == res.table.loc["tau", "pvalue"]
    assert (res.table["1%"] < res.table["10%"]).all()
    with pytest.raises(DataInsufficient):
        sp.schmidt_phillips_test(3 + 0.5 * np.arange(50.0))
    with pytest.raises(DataInsufficient):
        sp.schmidt_phillips_test(y[:9])
    for kw in ({"degree": 5}, {"degree": 0}, {"lags": "aic"}, {"alpha": 0}):
        with pytest.raises(MethodIncompatibility):
            sp.schmidt_phillips_test(y, **kw)
