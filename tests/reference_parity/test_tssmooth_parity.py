"""Reference parity of ``sp.tssmooth`` against Stata 18 ``tssmooth``.

The series is the 80-observation ``ts1`` of
``tests/test_book_dec05_tsmisc.py`` (``y``: an AR(1) with drift, ``s``: a
trending quarterly-seasonal series), read by Stata with ``import
delimited ..., asdouble`` and ``set type double``. ``tssmooth`` still
stores its new variable as ``float``, so whole series are compared at
float precision (``rtol=1e-6``) and Stata's ``r(rss)``, which it computes
from that float variable, at ``rtol=1e-6``; the scalars Stata keeps in
double (``r(s1_0)``, ``r(s2_0)``, ``r(constant)``, ``r(linear)``) at
``rtol=1e-10``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _ts1() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 80
    e = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.3 + 0.85 * y[t - 1] + e[t]
    seas = np.tile([2.0, -1.0, 0.5, -1.5], n // 4)
    lvl = 10 + 0.2 * np.arange(n) + np.cumsum(rng.normal(scale=0.3, size=n))
    s = lvl + seas + rng.normal(scale=0.4, size=n)
    return pd.DataFrame({"y": np.round(y, 4), "s": np.round(s, 4)})


def test_exponential_fixed_alpha():
    # Stata: tssmooth exponential e1 = y, parms(0.3) forecast(3)
    #   r(s1_0) = 1.23986750000000012 (mean of the first 40), rss 119.55
    res = sp.tssmooth(_ts1(), "y", "exponential", alpha=0.3, forecast=3)
    assert res.initial["s1_0"] == pytest.approx(1.23986750000000012, rel=1e-12)
    assert len(res.smoothed) == 83
    # Stata: tssmooth exponential e5 = y, parms(0.2) samp0(10)
    #   r(rss) = 135.696680295374279, r(s1_0) = .478399999999999992
    r5 = sp.tssmooth(_ts1(), "y", "exponential", alpha=0.2, samp0=10)
    assert r5.initial["s1_0"] == pytest.approx(0.4784, rel=1e-12)
    assert r5.rss == pytest.approx(135.696680295374279, rel=1e-6)
    # Stata: tssmooth exponential e6 = y, parms(0.2) s0(1) -> r(rss) 136.006698412026424
    r6 = sp.tssmooth(_ts1(), "y", "exponential", alpha=0.2, s0=1)
    assert r6.rss == pytest.approx(136.006698412026424, rel=1e-6)


def test_exponential_least_squares_never_worse_than_stata():
    # Stata: tssmooth exponential e2 = y -> alpha .941501037597656243,
    # rss 87.8196790395386415. Stata's search stops on a flat criterion;
    # ours minimises the same sum of squares and must not exceed it at
    # Stata's alpha (evaluated in double).
    d = _ts1()
    res = sp.tssmooth(d, "y", "exponential")
    at_stata = sp.tssmooth(d, "y", "exponential", alpha=0.941501037597656243)
    assert res.estimated
    assert res.rss <= at_stata.rss + 1e-12
    assert res.params["alpha"] == pytest.approx(0.9415, abs=1e-3)


def test_dexponential_switches_like_stata():
    d = _ts1()
    # Stata: tssmooth dexponential d6 = y, parms(0.3) forecast(3)
    #   r(rss) 118.111833275606998, r(constant) 3.90955704403116577,
    #   r(linear) .031100727620408976 -- the variable holds the forecasts
    res = sp.tssmooth(d, "y", "dexponential", alpha=0.3, forecast=3)
    assert res.rss == pytest.approx(118.111833275606998, rel=1e-6)
    assert res.final["level"] == pytest.approx(3.90955704403116577, rel=1e-10)
    assert res.final["slope"] == pytest.approx(0.031100727620408976, rel=1e-10)
    assert res.rss == pytest.approx(res.detail["sse_one_step"], rel=1e-12)
    # Stata: tssmooth dexponential d5 = y, parms(0.4)  (no forecast: S2 stored)
    #   r(rss) 93.1989553034461125, r(s1_0) 1.4424043292682931,
    #   r(s2_0) 1.45621365853658502, d5[80] = 4.05523300170898438 (float)
    r5 = sp.tssmooth(d, "y", "dexponential", alpha=0.4)
    assert r5.rss == pytest.approx(93.1989553034461125, rel=1e-6)
    assert r5.initial["s1_0"] == pytest.approx(1.4424043292682931, rel=1e-10)
    assert r5.initial["s2_0"] == pytest.approx(1.45621365853658502, rel=1e-10)
    assert r5.smoothed.iloc[79] == pytest.approx(4.05523300170898438, rel=1e-6)


def test_hwinters_fixed_and_starting_values():
    d = _ts1()
    # Stata: tssmooth hwinters h7 = s, parms(0.4 0.2) forecast(3)
    #   r(rss) 273.303278392260552, r(constant) 22.1830278689036611,
    #   r(linear) .112271751986026555, r(s1_0) 10.6142476923076909,
    #   r(s2_0) .11426072232645404
    res = sp.tssmooth(d, "s", "hwinters", alpha=0.4, beta=0.2, forecast=3)
    assert res.rss == pytest.approx(273.303278392260552, rel=1e-6)
    assert res.final["level"] == pytest.approx(22.1830278689036611, rel=1e-10)
    assert res.final["slope"] == pytest.approx(0.112271751986026555, rel=1e-10)
    assert res.initial["s1_0"] == pytest.approx(10.6142476923076909, rel=1e-10)
    assert res.initial["s2_0"] == pytest.approx(0.11426072232645404, rel=1e-10)
    # Stata: ..., parms(0.3 0.1) s0(10 0.2) -> rss 240.296791649973216,
    #   r(constant) 22.2776499280552685, r(linear) .166572457855949818
    r5 = sp.tssmooth(d, "s", "hwinters", alpha=0.3, beta=0.1, s0=(10, 0.2))
    assert r5.rss == pytest.approx(240.296791649973216, rel=1e-6)
    assert r5.final["level"] == pytest.approx(22.2776499280552685, rel=1e-10)
    # Stata: ..., parms(0.3 0.1) samp0(20) -> r(s1_0) 10.7631126315789487,
    #   r(s2_0) .099998796992481195, r(constant) 22.2776520642706934
    r6 = sp.tssmooth(d, "s", "hwinters", alpha=0.3, beta=0.1, samp0=20)
    assert r6.initial["s1_0"] == pytest.approx(10.7631126315789487, rel=1e-10)
    assert r6.initial["s2_0"] == pytest.approx(0.099998796992481195, rel=1e-10)
    assert r6.final["level"] == pytest.approx(22.2776520642706934, rel=1e-10)


def test_hwinters_least_squares_never_worse_than_stata():
    # Stata: tssmooth hwinters h2 = h (h = 10 + 0.2 t + y) -> alpha
    # .941234238469809359, beta 6.1449e-06, rss 88.3531988288007995
    d = _ts1()
    d["h"] = 10 + 0.2 * np.arange(1, 81) + d["y"]
    res = sp.tssmooth(d, "h", "hwinters")
    assert res.rss <= 88.3531988288007995 * (1 + 1e-6)
    assert res.params["alpha"] == pytest.approx(0.9412, abs=1e-3)
    assert res.params["beta"] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize(
    "seasonal, ref",
    [
        # Stata: tssmooth shwinters m1 = s, parms(0.4 0.2 0.3) period(4) forecast(3)
        (
            "multiplicative",
            (
                10.79237638888889,
                0.1256118055555556,
                22.87400461876739,
                0.249381782411168,
                35.44912849615503,
                10,
            ),
        ),
        # Stata: ..., additive
        (
            "additive",
            (
                12.44159526515151,
                0.1227281439393939,
                24.67344362942897,
                0.2258959659656122,
                29.16303070710273,
                10,
            ),
        ),
    ],
)
def test_shwinters_fixed_parameters(seasonal, ref):
    s1_0, s2_0, const, linear, rss, n_pre = ref
    res = sp.tssmooth(
        _ts1(),
        "s",
        "shwinters",
        alpha=0.4,
        beta=0.2,
        gamma=0.3,
        period=4,
        seasonal=seasonal,
        forecast=3,
    )
    assert res.initial["s1_0"] == pytest.approx(s1_0, rel=1e-10)
    assert res.initial["s2_0"] == pytest.approx(s2_0, rel=1e-10)
    assert res.final["level"] == pytest.approx(const, rel=1e-10)
    assert res.final["slope"] == pytest.approx(linear, rel=1e-10)
    assert res.rss == pytest.approx(rss, rel=1e-6)
    assert res.n_pre == n_pre


def test_shwinters_series_and_forecasts():
    # Stata m1 (multiplicative, as above): first values and the forecasts
    res = sp.tssmooth(
        _ts1(),
        "s",
        "shwinters",
        alpha=0.4,
        beta=0.2,
        gamma=0.3,
        period=4,
        forecast=3,
    )
    np.testing.assert_allclose(
        res.smoothed.iloc[:4], [12.645158, 10.023552, 11.654747, 10.138212], rtol=1e-6
    )
    np.testing.assert_allclose(
        res.smoothed.iloc[80:], [25.578358, 22.148779, 24.208286], rtol=1e-6
    )


def test_shwinters_starting_years_follow_stata():
    d = _ts1()
    # Stata: ..., period(4) samp0(8) -> r(s1_0) 10.8406232142857117,
    #   r(s2_0) .101488392857142937, r(constant) 22.8529807237800497
    r8 = sp.tssmooth(
        d, "s", "shwinters", alpha=0.4, beta=0.2, gamma=0.3, period=4, samp0=8
    )
    assert r8.initial["s1_0"] == pytest.approx(10.8406232142857117, rel=1e-10)
    assert r8.initial["s2_0"] == pytest.approx(0.101488392857142937, rel=1e-10)
    assert r8.final["level"] == pytest.approx(22.8529807237800497, rel=1e-10)
    # default years: Stata r(N_pre) = 9 at n = 74, 8 at n = 68, 10 at n = 78
    for n, years in ((74, 9), (68, 8), (78, 10)):
        r = sp.tssmooth(
            d.iloc[:n], "s", "shwinters", alpha=0.4, beta=0.2, gamma=0.3, period=4
        )
        assert r.n_pre == years
    # Stata (n = 74): r(s1_0) 10.8137156249999968, r(s2_0) .11494218750000007
    r74 = sp.tssmooth(
        d.iloc[:74], "s", "shwinters", alpha=0.4, beta=0.2, gamma=0.3, period=4
    )
    assert r74.initial["s1_0"] == pytest.approx(10.8137156249999968, rel=1e-10)
    # Stata, rows 3..80, additive: r(s1_0) 11.0488392424242399,
    #   r(constant) 23.1969174959133397
    r78 = sp.tssmooth(
        d.iloc[2:],
        "s",
        "shwinters",
        alpha=0.4,
        beta=0.2,
        gamma=0.3,
        period=4,
        seasonal="additive",
    )
    assert r78.initial["s1_0"] == pytest.approx(11.0488392424242399, rel=1e-10)
    assert r78.final["level"] == pytest.approx(23.1969174959133397, rel=1e-10)


@pytest.mark.parametrize(
    "seasonal, stata_rss",
    # Stata: tssmooth shwinters m2 = s, period(4) -> rss 30.6825595259761883
    #        ..., additive                     -> rss 22.6745508181961384
    [("multiplicative", 30.6825595259761883), ("additive", 22.6745508181961384)],
)
def test_shwinters_least_squares_never_worse_than_stata(seasonal, stata_rss):
    res = sp.tssmooth(_ts1(), "s", "shwinters", period=4, seasonal=seasonal)
    assert res.estimated
    assert res.rss <= stata_rss * (1 + 1e-6)


def test_hwinters_recursion_matches_r_holtwinters():
    # R: h <- HoltWinters(d$s, alpha = 0.4, beta = 0.2, gamma = FALSE,
    #                     l.start = 11, b.start = 0.2)
    #    h$SSE 269.78650002619167; head(h$fitted[, "xhat"], 3) 11.2
    #    11.835024 10.93487648; h$coefficients 22.183027869515495
    #    0.11227175201628474. R's start values are the state at obs. 2.
    s = _ts1()["s"].iloc[2:].reset_index(drop=True)
    res = sp.tssmooth(s, method="hwinters", alpha=0.4, beta=0.2, s0=(11, 0.2))
    assert res.rss == pytest.approx(269.78650002619167, rel=1e-12)
    np.testing.assert_allclose(
        res.smoothed.iloc[:3], [11.2, 11.835024, 10.93487648], rtol=1e-12
    )
    assert res.final["level"] == pytest.approx(22.183027869515495, rel=1e-12)
    assert res.final["slope"] == pytest.approx(0.11227175201628474, rel=1e-10)


def test_moving_average_matches_tssmooth_ma():
    d = _ts1()
    y = d["y"].to_numpy()
    # Stata: tssmooth ma ma1 = y, window(2 1 2): first rows 0.637433 0.797050
    ma1 = sp.tssmooth(d, "y", "ma", window=(2, 1, 2)).smoothed
    np.testing.assert_allclose(ma1.iloc[:3], [0.637433, 0.797050, 0.620340], rtol=1e-6)
    assert ma1.iloc[2] == pytest.approx(y[:5].mean(), rel=1e-12)
    # Stata: tssmooth ma ma2 = y, weights(1 2 <3> 2 1)
    ma2 = sp.tssmooth(d, "y", "ma", weights=[1, 2, 3, 2, 1], center=2).smoothed
    np.testing.assert_allclose(ma2.iloc[:3], [0.404350, 0.701787, 0.854267], rtol=1e-6)
    # Stata: tssmooth ma ma3 = y, window(3): lags only, first row missing
    ma3 = sp.tssmooth(d, "y", "ma", window=3).smoothed
    assert np.isnan(ma3.iloc[0])
    np.testing.assert_allclose(
        ma3.iloc[1:4], [0.0, 0.2569, 0.637433], rtol=1e-6, atol=1e-12
    )


def test_nonlinear_smoothers_match_tssmooth_nl():
    # Stata: tssmooth nl n = y, smoother(...): rows 1..3 of each
    d = _ts1()
    y = d["y"].to_numpy()
    three = sp.tssmooth(d, "y", "nl", smoother="3").smoothed.to_numpy()
    assert three[0] == y[0]  # end points copied
    assert three[1] == pytest.approx(np.median(y[:3]))
    rh = sp.tssmooth(d, "y", "nl", smoother="3rh").smoothed.to_numpy()
    r = sp.tssmooth(d, "y", "nl", smoother="3r").smoothed.to_numpy()
    np.testing.assert_allclose(rh[1:-1], (r[:-2] + 2 * r[1:-1] + r[2:]) / 4)
    # a repeated median is a fixed point of the median
    again = sp.tssmooth(pd.Series(r), method="nl", smoother="3").smoothed.to_numpy()
    np.testing.assert_array_equal(again, r)


def test_tssmooth_refuses_foreign_and_bad_options():
    d = _ts1()
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(d, "y", "exponential", beta=0.2)
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(d, "s", "hwinters", alpha=0.3)  # beta missing
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(d, "s", "shwinters")  # no period
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(d, "y", "nl", smoother="4253h")  # even spans
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(d, "y", "shwinters", period=4)  # y is not positive
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(d, "y", "exponential", alpha=1.5)
    with pytest.raises(DataInsufficient):
        sp.tssmooth(
            d.iloc[:6], "s", "shwinters", period=4, alpha=0.4, beta=0.2, gamma=0.3
        )
