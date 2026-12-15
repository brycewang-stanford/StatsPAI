"""``sp.tssmooth``: grammar of compound smoothers, Holt-Winters starts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _nl(x, smoother):
    return sp.tssmooth(
        pd.Series(x, dtype=float), method="nl", smoother=smoother
    ).smoothed.to_numpy()


def test_smoothers_by_hand():
    # 4 then 2: medians at the half-points (ends copied), then the mean of
    # neighbouring half-points; the ends of the half-point series are kept
    got = _nl([0, 4, 3, 9, 8, 7], "42")
    half = [0, 2.0, 3.5, 6.0, 7.5, 7.5, 7]
    want = [0, *(0.5 * (half[i] + half[i + 1]) for i in range(1, 5)), 7]
    np.testing.assert_allclose(got, want, atol=0)
    # splitting turns the two-point peak 5, 5 into its neighbours' levels
    np.testing.assert_array_equal(
        _nl([1, 1, 1, 5, 5, 1, 1, 1], "3s"), [1, 1, 1, 1, 1, 1, 1, 1]
    )


def test_twicing_adds_the_smoothed_rough():
    x = np.random.default_rng(1).normal(size=50)
    once = _nl(x, "4253eh")
    rough = _nl(x - once, "4253eh")
    np.testing.assert_array_equal(_nl(x, "4253EH, twice"), once + rough)
    # a straight line is reproduced by every smoother, so its rough is zero
    line = np.arange(12.0)
    np.testing.assert_allclose(_nl(line, "3rssh,twice"), line, atol=0)


@pytest.mark.parametrize(
    "smoother", ["43", "5s", "s", "2r2", "hr", "3rr", "3,thrice", "3,", "0", "", None]
)
def test_invalid_smoothers_are_refused(smoother):
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(pd.Series(np.arange(9.0)), method="nl", smoother=smoother)


def test_seasonal_starts_are_checked():
    y = pd.Series(50 + np.arange(24.0) + np.tile([3.0, -1, 0, -2], 6))
    base = dict(method="shwinters", period=4, alpha=0.2, beta=0.1, gamma=0.1)
    bad = [
        dict(s0=(50, 1), samp0=3),
        dict(altstarts=True, s0=(50, 1)),
        dict(altstarts=True, seasonal0=[1, 1, 1, 1]),
        dict(seasonal0=[1, 1, 1]),
        dict(seasonal0=[1, -1, 1, 1]),
        dict(s0=3.0),
    ]
    for extra in bad:
        with pytest.raises(MethodIncompatibility):
            sp.tssmooth(y, **base, **extra)
    with pytest.raises(MethodIncompatibility):
        sp.tssmooth(y, method="hwinters", seasonal0=[1, 1, 1, 1])


def test_exact_trend_and_season_are_continued_from_the_given_start():
    season = np.array([3.0, -1.0, 0.0, -2.0])
    t = np.arange(1, 7.0)  # one and a half years: the starts need no data
    y = 10 + 2 * t + season[(t.astype(int) - 1) % 4]
    res = sp.tssmooth(
        pd.Series(y),
        method="shwinters",
        period=4,
        seasonal="additive",
        s0=(10, 2),
        seasonal0=season,
        alpha=0.3,
        beta=0.2,
        gamma=0.4,
        forecast=4,
    )
    tt = np.arange(1, 11.0)
    truth = 10 + 2 * tt + season[(tt.astype(int) - 1) % 4]
    np.testing.assert_allclose(res.smoothed.to_numpy(), truth, rtol=1e-13)
