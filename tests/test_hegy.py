"""``sp.hegy_test``: algebra, invariances, size and power, refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.timeseries.hegy import _filters, _frequencies


@pytest.mark.parametrize("s", [2, 4, 7, 12])
def test_each_filter_keeps_one_frequency(s):
    # the regressor of frequency w passes exp(i w t) and kills the other roots
    # of 1 - B^s
    W = _filters(s)
    assert W.shape == (s, s)
    j = np.arange(1, s + 1)
    owner = np.concatenate([[k] * f[2] for k, f in enumerate(_frequencies(s))])
    for k, (_, cycles, _) in enumerate(_frequencies(s)):
        gain = np.abs(W @ np.exp(-2j * np.pi * cycles / s * j))
        assert gain[owner == k].min() > 0.9
        assert gain[owner != k].max(initial=0.0) < 1e-12


def test_quarterly_regressors_are_those_of_the_article():
    W = _filters(4)
    np.testing.assert_array_equal(
        W, [[1, 1, 1, 1], [-1, 1, -1, 1], [0, -1, 0, 1], [-1, 0, 1, 0]]
    )


def test_invariant_to_scale_and_to_the_deterministic_terms():
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=120))
    base = sp.hegy_test(y, 4, trend="cts", lags=1, n_sim=300).table
    extra = 7 + 0.3 * np.arange(120) + np.tile([5.0, -2.0, 1.0, 0.0], 30)
    moved = sp.hegy_test(1e3 * (y + extra), 4, trend="cts", lags=1, n_sim=300).table
    np.testing.assert_allclose(moved["statistic"], base["statistic"], rtol=1e-7)
    np.testing.assert_allclose(moved["pvalue"], base["pvalue"])


def test_finds_which_unit_roots_a_series_has():
    rng = np.random.default_rng(1)
    counts = np.zeros((3, 3))
    for r in range(40):
        e = rng.normal(size=200)
        walk = np.cumsum(e)  # root at frequency 0 only
        half = np.zeros(200)  # root at two cycles a year only
        both = np.zeros(200)  # all four
        for t in range(4, 200):
            half[t] = -half[t - 1] + e[t]
            both[t] = both[t - 4] + e[t]
        for i, x in enumerate((walk, half, both)):
            tab = sp.hegy_test(x, 4, lags=0, n_sim=2000).table
            counts[i] += tab.loc[["t_1", "t_2", "F_3:4"], "reject"]
    rate = counts / 40
    # rejection near 5% where the root is there, near 1 where it is not
    assert rate[0, 0] < 0.2 and rate[0, 1:].min() > 0.9
    assert rate[1, 1] < 0.2 and rate[1, [0, 2]].min() > 0.9
    assert rate[2].max() < 0.2


def test_period_from_the_index_and_reading_of_the_result():
    rng = np.random.default_rng(3)
    idx = pd.period_range("1980Q1", periods=90, freq="Q")
    y = pd.Series(np.cumsum(rng.normal(size=90)), index=idx)
    a = sp.hegy_test(y, n_sim=400)
    assert a.period == 4
    b = sp.hegy_test("g", data=pd.DataFrame({"g": y.to_timestamp()}), n_sim=400)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert "0 is the ordinary unit root" in a.summary()
    assert a.params.index[:4].tolist() == ["pi1", "pi2", "pi3", "pi4"]
    t1 = a.params["pi1"] / a.std_errors["pi1"]
    assert t1 == pytest.approx(a.table.loc["t_1", "statistic"])
    # p-values and critical values come from the same draws
    tab = a.table
    assert ((tab["pvalue"] <= 0.05) == tab["reject"]).all()


def test_refusals():
    y = np.random.default_rng(0).normal(size=40)
    with pytest.raises(DataInsufficient):
        sp.hegy_test(y, 12)
    with pytest.raises(DataInsufficient):
        sp.hegy_test(np.tile([1.0, 2.0, 3.0, 4.0], 20), 4)
    for kw in (
        {},
        {"period": 1},
        {"period": 4, "trend": "x"},
        {"period": 4, "lags": "hq"},
        {"period": 4, "lags": -1},
        {"period": 4, "alpha": 1.2},
        {"period": 4, "n_sim": 10},
    ):
        with pytest.raises(MethodIncompatibility):
            sp.hegy_test(y, **kw)
