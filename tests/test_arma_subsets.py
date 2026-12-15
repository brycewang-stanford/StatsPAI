"""``sp.arma_subsets``: exhaustive check of the search, recovery, edge cases."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.timeseries._subset_search import best_subsets


@pytest.mark.parametrize("seed", range(6))
def test_branch_and_bound_equals_enumeration(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 8)) @ (np.eye(8) + 0.6 * rng.normal(size=(8, 8)))
    y = X[:, 2] - X[:, 4] + 0.3 * X[:, 7] + 3 * rng.normal(size=40)
    found, tss, rss_all = best_subsets(X, y, 8, 3)
    assert tss == pytest.approx(((y - y.mean()) ** 2).sum())
    for k in range(1, 9):
        every = []
        for cols in itertools.combinations(range(8), k):
            Z = np.column_stack([np.ones(40), X[:, cols]])
            e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
            every.append((e @ e, list(cols)))
        every.sort()
        assert [c for _, c in found[k]] == [c for _, c in every[:3]]
        np.testing.assert_allclose(
            [r for r, _ in found[k]], [r for r, _ in every[:3]], rtol=1e-11
        )
    assert found[8][0][0] == pytest.approx(rss_all)


def test_recovers_a_seasonal_model_and_hands_it_to_arima():
    hits = 0
    for seed in range(6):
        e = np.random.default_rng(seed).normal(size=1500)
        y = e.copy()
        for t in range(12, 1500):
            y[t] = 0.7 * y[t - 12] + e[t] + 0.6 * e[t - 1]
        res = sp.arma_subsets(y, 13, 3)
        pair = res.table[res.table["size"] == 2].iloc[0]
        assert (pair["ar"], pair["ma"]) == ((12,), (1,))
        hits += res.best() == ((12,), (1,))
    assert hits >= 4  # the others add a lag: BIC errs on the large side here
    fit = res.fit()
    again = sp.arima(y, order=([12], 0, [1]))
    assert fit.log_likelihood == pytest.approx(again.log_likelihood, abs=1e-9)
    assert fit.params["ar.L12"] == pytest.approx(0.7, abs=0.08)


def test_candidate_lists_criteria_and_scale():
    rng = np.random.default_rng(3)
    y = pd.Series(np.cumsum(rng.normal(size=200)) * 0.2 + rng.normal(size=200))
    frame = pd.DataFrame({"y": y})
    a = sp.arma_subsets("y", [1, 2, 12], [1], data=frame, n_best=2, criterion="aic")
    assert a.table["aic"].is_monotonic_increasing
    assert set(a.table["size"]) == {1, 2, 3, 4} and len(a.table) == 7
    b = sp.arma_subsets(1e6 * y + 5e6, [1, 2, 12], [1], n_best=2, criterion="adj_r2")
    assert b.table["adj_r2"].is_monotonic_decreasing
    best = a.table.sort_values(["size", "rss"])
    other = b.table.sort_values(["size", "rss"])
    np.testing.assert_allclose(best["bic"], other["bic"], atol=1e-6)
    assert list(best["ar"]) == list(other["ar"])
    # no moving-average candidates: ordinary autoregressions, no long one
    c = sp.arma_subsets(y, 3, 0)
    Z = np.column_stack([np.ones(197)] + [y[3 - j : 200 - j] for j in (1, 2, 3)])
    b_ols = np.linalg.lstsq(Z, y[3:], rcond=None)[0]
    full = c.coefficients[int(np.flatnonzero(c.table["size"] == 3)[0])]
    np.testing.assert_allclose(full, b_ols, rtol=1e-9)
    assert c.ar_order == 0 and "Best ARMA subsets" in c.summary()


def test_the_long_autoregression_covers_the_candidate_lags():
    # white noise: the AIC may choose a short order; residual lags would then
    # repeat the lags of the series
    y = np.random.default_rng(1).normal(size=150)
    res = sp.arma_subsets(y, 20, 2)
    assert res.ar_order >= 20
    with pytest.raises(MethodIncompatibility):
        sp.arma_subsets(y, 20, 2, ar_order=5)


def test_refusals():
    y = np.random.default_rng(1).normal(size=60)
    with pytest.raises(DataInsufficient):
        sp.arma_subsets(y[:50], 14, 14)
    with pytest.raises(DataInsufficient):
        sp.arma_subsets(np.ones(60), 2, 0)
    for kw in (
        {"ar_lags": 0, "ma_lags": 0},
        {"ar_lags": "a"},
        {"ar_lags": [0, 1]},
        {"criterion": "r2"},
        {"max_size": 0},
    ):
        with pytest.raises(MethodIncompatibility):
            sp.arma_subsets(y, **kw)
    with pytest.raises(MethodIncompatibility):
        sp.arma_subsets(y, 2, 1).best(99)


def test_plot_marks_the_lags_in_use():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = sp.arma_subsets(np.random.default_rng(2).normal(size=120), 3, 2)
    ax = res.plot(rows=4)
    shown = np.isfinite(np.ma.filled(ax.images[0].get_array(), np.nan))
    assert shown.sum(axis=1).tolist() == res.table["size"].head(4).tolist()
    assert [t.get_text() for t in ax.get_xticklabels()][0] == "ar.L1"
    plt.close("all")


def test_a_lone_seasonal_lag_is_not_a_near_unit_root():
    # 1 - 0.7 B^12 has roots of modulus 0.7^(-1/12) = 1.03 in B, 1.43 in B^12,
    # the unit in which sp.arima measures (0, 0, 0)(1, 0, 0, 12)
    e = np.random.default_rng(0).normal(size=600)
    y = e.copy()
    for t in range(12, 600):
        y[t] += 0.7 * y[t - 12]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gap = sp.arima(y, order=([12], 0, 0))
        seasonal = sp.arima(y, order=(0, 0, 0), seasonal_order=(1, 0, 0, 12))
    a = gap.model_info["root_moduli"]["ar"]
    assert a == pytest.approx(1 / gap.params["ar.L12"])
    assert a == pytest.approx(
        seasonal.model_info["root_moduli"]["seasonal_ar"], rel=1e-5
    )
