"""``sp.rescaled_range_test``, ``sp.smoothed_gph``, ``sp.arfima_simulate``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import cholesky, toeplitz

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.timeseries.arfima import arfima_acvf
from statspai.timeseries.long_memory import (
    circulant_draw,
    circulant_eigenvalues,
    range_cdf,
    range_quantile,
)


def test_distribution_of_the_range():
    # Lo (1991), Table II
    prob = [0.005, 0.025, 0.05, 0.1, 0.5, 0.9, 0.95, 0.975, 0.995]
    table = [0.721, 0.809, 0.861, 0.927, 1.223, 1.620, 1.747, 1.862, 2.098]
    np.testing.assert_allclose([range_quantile(p) for p in prob], table, atol=6e-4)
    # the mean of the range is sqrt(pi / 2)
    grid = np.linspace(0, 6, 4001)
    mean = np.trapezoid([1 - range_cdf(v) for v in grid], grid)
    assert mean == pytest.approx(np.sqrt(np.pi / 2), abs=1e-7)


@pytest.mark.parametrize(
    "d, ar, ma", [(0.4, [], []), (-0.4, [], []), (0.2, [0.6], [0.5])]
)
def test_circulant_draws_have_the_exact_covariance(d, ar, ma):
    """The draw is linear in the normals: ``A A' = Gamma`` for its matrix."""
    n = 16
    gamma = arfima_acvf(np.array(ar), np.array(ma), d, 33)
    eig = circulant_eigenvalues(gamma)
    assert eig.min() > 0 and eig.size == 64
    unit = np.eye(128)
    one, two = circulant_draw(eig, unit[:, :64], unit[:, 64:], n)
    cov = toeplitz(gamma[:n])
    np.testing.assert_allclose(one.T @ one, cov, atol=1e-12)
    np.testing.assert_allclose(two.T @ two, cov, atol=1e-12)
    np.testing.assert_allclose(one.T @ two, 0, atol=1e-12)


def test_innovations_go_through_the_cholesky_factor():
    e = np.random.default_rng(0).standard_t(5, size=(60, 2))
    got = sp.arfima_simulate(
        60, 0.3, ar=[0.5, -0.2], ma=0.4, innovations=e, n_series=2, mean=3, sigma=2
    )
    gamma = arfima_acvf(np.array([0.5, -0.2]), np.array([0.4]), 0.3, 60)
    want = 3 + 2 * cholesky(toeplitz(gamma), lower=True) @ e
    np.testing.assert_allclose(got, want, atol=1e-11)


def test_simulated_series_give_back_the_parameters():
    x = sp.arfima_simulate(800, 0.3, mean=10, sigma=2, seed=2)
    res = sp.arfima(x)
    assert abs(res.d - 0.3) < 3 * res.std_errors["d"]
    again = sp.arfima_simulate(800, 0.3, mean=10, sigma=2, seed=2)
    np.testing.assert_array_equal(x, again)
    # averages over 2000 series: mean, variance and autocovariances
    many = sp.arfima_simulate(
        40, 0.2, ar=0.5, ma=0.3, mean=10, sigma=2, n_series=2000, seed=3
    )
    gamma = 4 * arfima_acvf(np.array([0.5]), np.array([0.3]), 0.2, 40)
    assert many.mean() == pytest.approx(10, abs=0.15)
    cov = np.cov(many)
    for lag in (0, 1, 5, 20):
        # each average has a simulation error of at most gamma_0 / sqrt(2000) * 1.5
        got = np.diagonal(cov, lag).mean()
        assert abs(got - gamma[lag]) < 4 * 1.5 * gamma[0] / np.sqrt(2000)
    assert sp.arfima_simulate(50, n_series=3, seed=0).shape == (50, 3)


def test_rescaled_range_size_and_power():
    white = sp.arfima_simulate(500, n_series=200, seed=3).T
    short = sp.arfima_simulate(500, ar=0.5, n_series=200, seed=4).T
    long = sp.arfima_simulate(500, 0.4, n_series=100, seed=5).T
    anti = sp.arfima_simulate(500, -0.4, n_series=100, seed=6).T
    reject = {
        "white": np.mean([sp.rescaled_range_test(v).reject for v in white]),
        "short": np.mean([sp.rescaled_range_test(v).reject for v in short]),
        "naive": np.mean([sp.rescaled_range_test(v, 0).reject for v in short]),
        "long": np.mean([sp.rescaled_range_test(v, 2).reject for v in long]),
        "anti": np.mean([sp.rescaled_range_test(v, 2).reject for v in anti]),
    }
    # 200 replications: 5% has a simulation error of 1.5 points
    assert reject["white"] < 0.09 and reject["short"] < 0.10
    assert reject["naive"] > 0.25  # Lo's point against the classical statistic
    assert reject["long"] > 0.6 and reject["anti"] > 0.6


def test_rescaled_range_bookkeeping():
    x = np.random.default_rng(8).normal(size=250)
    res = sp.rescaled_range_test("x", data=pd.DataFrame({"x": x}), alpha=0.1)
    np.testing.assert_allclose(res.critical_values, (0.861, 1.747), atol=6e-4)
    assert res.pvalue_persistent + res.pvalue_antipersistent == pytest.approx(1)
    other = sp.rescaled_range_test(5 - 1e6 * x, alpha=0.1)
    assert other.statistic == pytest.approx(res.statistic, rel=1e-9)
    z = x - x.mean()
    r = z[1:] @ z[:-1] / (z @ z)
    rule = (1.5 * 250) ** (1 / 3) * (2 * abs(r) / (1 - r * r)) ** (2 / 3)
    assert res.lags == int(rule)
    assert "Modified" in sp.rescaled_range_test(x, 4).summary()
    assert "Classical" in sp.rescaled_range_test(x, 0).summary()


def test_smoothed_gph_is_less_variable_and_shrinks():
    paths = sp.arfima_simulate(600, 0.35, n_series=100, seed=9).T
    smooth = np.array([sp.smoothed_gph(v).d for v in paths])
    raw = np.array([sp.gph(v).d for v in paths])
    flat = np.array([sp.smoothed_gph(v, beta=0.5).d for v in paths])
    assert smooth.std() < 0.85 * raw.std()
    assert abs(smooth.mean() - 0.35) < 0.08
    assert flat.mean() < smooth.mean()
    res = sp.smoothed_gph(paths[0], m=24, lag=300)
    same = sp.smoothed_gph(1e5 * paths[0] + 3, m=24, lag=300)
    assert res.d == pytest.approx(same.d, abs=1e-9)
    assert (res.m, res.lag) == (24, 300) and np.isnan(res.beta)
    assert "Parzen lag window      300" in res.summary()


def test_refusals():
    x = np.random.default_rng(0).normal(size=60)
    for call in (
        lambda: sp.rescaled_range_test(x, "andrews"),
        lambda: sp.rescaled_range_test(x, 60),
        lambda: sp.rescaled_range_test(x, alpha=1.5),
        lambda: sp.rescaled_range_test(np.r_[x[:30], np.nan, x[30:]]),
        lambda: sp.smoothed_gph(x, bandwidth=1.2),
        lambda: sp.smoothed_gph(x, m=40),
        lambda: sp.smoothed_gph(x, lag=60),
        lambda: sp.arfima_simulate(50, 0.5),
        lambda: sp.arfima_simulate(50, ar=1.0),
        lambda: sp.arfima_simulate(50, sigma=0),
        lambda: sp.arfima_simulate(50, innovations=x),
    ):
        with pytest.raises(MethodIncompatibility):
            call()
    for call in (
        lambda: sp.rescaled_range_test(x[:8]),
        lambda: sp.smoothed_gph(np.ones(60)),
    ):
        with pytest.raises(DataInsufficient):
            call()
