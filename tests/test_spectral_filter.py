"""``sp.lagged_regression`` and ``sp.extract_signal``: known filters, algebra,
refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

import statspai as sp
from statspai.exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility


def _system(n=4000, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    x = lfilter([1.0], [1.0, -0.6], rng.normal(size=n))
    b = {1: 1.5, 2: -1.0, 5: 0.5, -2: 0.8}
    y = noise * lfilter([1.0], [1.0, -0.4], rng.normal(size=n))
    t = np.arange(10, n - 10)
    y[t] += sum(w * x[t - s] for s, w in b.items())
    return x[t], y[t] + 3.0, b


def test_recovers_lags_and_leads():
    x, y, b = _system()
    res = sp.lagged_regression(
        y, x, n_terms=32, spans=(9, 9), lags="both", threshold=0.15
    )
    assert res.used == sorted(b)
    truth = pd.Series(0.0, index=res.coefficients.index)
    truth.update(pd.Series(b))
    # sampling error of a coefficient: at most 0.03 here; smoothing the
    # spectra over 17 ordinates adds less
    assert (res.coefficients - truth).abs().max() < 0.06
    # close to least squares on the same lags, the efficient benchmark
    lo, hi = 5, len(y) - 2
    Z = np.column_stack([np.ones(hi - lo)] + [x[lo - s : hi - s] for s in sorted(b)])
    ols = np.linalg.lstsq(Z, y[lo:hi], rcond=None)[0]
    np.testing.assert_allclose(res.coefficients[sorted(b)], ols[1:], atol=0.04)
    assert res.r2 > 0.9
    assert res.fitted.isna().sum() == 7


def test_omitting_frequency_zero_biases_the_coefficients():
    x, y, b = _system()
    kw = dict(n_terms=32, spans=(9, 9), lags="both")
    good = sp.lagged_regression(y, x, **kw).coefficients
    cut = sp.lagged_regression(y, x, ends="astsa", **kw).coefficients
    assert (good - cut).mean() == pytest.approx(sum(b.values()) / 32, abs=0.005)


def test_the_response_is_the_transform_of_the_coefficients():
    x, y, _ = _system(n=600)
    res = sp.lagged_regression(y, x, n_terms=16)
    gain = res.model_info["gain"]
    s = res.coefficients.index.to_numpy()
    # the lag M/2 is missing from the coefficients, so equality holds for
    # differences of frequencies two steps apart, where its wave repeats
    back = [(res.coefficients * np.exp(-2j * np.pi * f * s)).sum() for f in gain.index]
    d = np.array(back) - gain.to_numpy()
    np.testing.assert_allclose(d[2:], d[:-2], atol=1e-12)


def test_columns_names_and_directions():
    x, y, _ = _system(n=500)
    df = pd.DataFrame(
        {"out": y, "inp": x}, index=pd.period_range("1980-01", periods=480, freq="M")
    )
    a = sp.lagged_regression("out", "inp", data=df, lags="future")
    assert max(a.used) == 0 and a.names == ("out", "inp")
    assert a.fitted.index.equals(df.index)
    assert "MSE" in a.summary()
    b = sp.lagged_regression(y, x)
    assert min(b.used) == 0 and len(b.used) == 20
    e = b.residuals.dropna()
    assert b.mse == pytest.approx((e**2).mean())


def test_low_pass_filter_keeps_slow_and_kills_fast_waves():
    t = np.arange(300)
    slow, fast = 5 + np.cos(2 * np.pi * t / 100), np.cos(2 * np.pi * t / 5)
    res = sp.extract_signal(slow + fast, (0, 0.08), n_terms=80)
    ok = res.signal.notna().to_numpy()
    assert (~ok).sum() == 2 * 39
    np.testing.assert_allclose(res.signal[ok], slow[ok], atol=0.06)
    assert res.weights.sum() == pytest.approx(1.0, abs=0.01)
    # what it does to a wave is the attained response at its frequency
    out = sp.extract_signal(fast, (0, 0.25), n_terms=24)
    gain = out.response["attained"].loc[0.2]
    ok = out.signal.notna().to_numpy()
    np.testing.assert_allclose(out.signal[ok], gain * fast[ok], atol=1e-10)


def test_band_in_units_and_callable_response():
    y = np.random.default_rng(0).normal(size=240)
    a = sp.extract_signal(y, (1, 2), frequency=12, n_terms=48)
    b = sp.extract_signal(y, (1 / 12, 2 / 12), n_terms=48)
    c = sp.extract_signal(y, lambda f: (f > 0.08) & (f < 0.17), n_terms=48)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-14)
    np.testing.assert_allclose(a.weights, c.weights, atol=1e-14)
    # a constant response is the identity filter, tapered or not
    one = sp.extract_signal(y, lambda f: np.ones_like(f), n_terms=10, taper=False)
    ok = one.signal.notna().to_numpy()
    # up to the missing weight at lag M/2
    assert one.weights[0] == pytest.approx(1.0)
    np.testing.assert_allclose(one.signal[ok], y[ok], atol=1e-12)


def test_refusals():
    x, y, _ = _system(n=200)
    with pytest.raises(DataInsufficient):
        sp.lagged_regression(y[:60], x[:60], n_terms=40)
    with pytest.raises(DataInsufficient):
        sp.lagged_regression(y, np.ones(180), n_terms=10)
    with pytest.raises(ColumnNotFound):
        sp.lagged_regression("y", "z", data=pd.DataFrame({"y": y}))
    for kw in (
        {"n_terms": 21},
        {"spans": 1},
        {"lags": "all"},
        {"ends": "omit"},
        {"detrend": "quad"},
        {"taper": 0.7},
        {"threshold": 100.0},
    ):
        with pytest.raises(MethodIncompatibility):
            sp.lagged_regression(y, x, **kw)
    with pytest.raises(MethodIncompatibility):
        sp.lagged_regression(y, x[1:])
    with pytest.raises(DataInsufficient):
        sp.extract_signal(y[:30])
    for band, kw in (
        ((0.2, 0.1), {}),
        ((0, 0.7), {}),
        (0.1, {}),
        ((0.001, 0.002), {}),
        (lambda f: np.full_like(f, np.nan), {}),
        ((0, 0.1), {"n_terms": 7}),
        ((0, 0.1), {"frequency": 0}),
    ):
        with pytest.raises(MethodIncompatibility):
            sp.extract_signal(y, band, **kw)
