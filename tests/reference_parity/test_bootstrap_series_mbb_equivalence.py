"""``sp.bootstrap_series`` and ``sp.bagged_forecast`` against R ``forecast``
9.0.2 (``bld.mbb.bootstrap``, ``baggedModel``).

Part 1, exact: the construction
-------------------------------
A bootstrapped series is the smooth part (STL trend and periodic seasonal of
the Box-Cox transformed series) plus consecutive blocks of the remainder.
Given the smooth part and the remainder that R computes with ``BoxCox.lambda``
and ``stl``, every series that ``bld.mbb.bootstrap`` returns, and every
series that ``sp.bootstrap_series`` returns at R's lambda, decodes into runs
of exactly ``2 m`` consecutive remainders with one common offset, at 1e-9 of
the remainder's standard deviation. Transform, decomposition, block length,
block starts and back-transform are therefore the same on both sides. Only
which blocks are drawn is random.

The automatic lambda differs by 7e-5, the stopping tolerance of R's
one-dimensional optimiser. For a series without a season the trend is a
loess line; R evaluates it by interpolation, StatsPAI at every point, which
moves the remainder by at most 2% of its standard deviation on the series
used here (70 points). Those two are inside the distributions compared next.

Part 2, seed replication (grade T3)
-----------------------------------
**Plan, written before either side was run.**

* ``bootstrap_series``: three series (quarterly with a multiplicative
  season, monthly with an additive one, a non-seasonal trend), 40 seeds of
  1,000 draws per side. Per seed and time point: the mean, the log standard
  deviation, and the log standard deviation of the first difference (which
  carries the serial dependence the blocks are there to keep). Margins: 0.1
  bootstrap standard deviations for means, log(1.05) for the two log
  standard deviations.
* ``bagged_forecast``: 60 seeds of 100 members per side, eight steps ahead.
  Trend series with the model chosen automatically for every member;
  quarterly series with ETS(M,A,M) on both sides. Margins: 0.1 of the
  member standard deviation for the bagged forecast, log(1.05) for its
  spread across members (mean log over seeds).
* Two one-sided Welch tests at 5%; every cell has to pass. Seeds
  ``1000 + 100000 k``.

**Outcome.** ``bootstrap_series`` passed. ``bagged_forecast`` with ETS
members did **not**: on the quarterly series the forecast differs by 0.26 to
0.40 member standard deviations, and the members spread 6% to 12% less here
(3% to 6% on the trend series, whose forecasts agree). The bags are the same;
the member fits are not. R's ``ets`` stops its Nelder-Mead search early, and
each member stops at another distance from its maximum. On the 40 quarterly
series that R itself drew, R's own likelihood code gives our value at our
estimates and a lower value at R's, for every series (median gap 1.5 log
points), and the forecasts on those identical series differ by as much as in
the study. Bagged ETS is therefore not equivalent to R's, for a reason on
R's side.

Part 3, bagging with members both programs fit to the same numbers (T3)
------------------------------------------------------------------------
**Plan, written after Part 2 and before this study was run.** It asks
whether the bagging (bootstrap, member fits, average) is equivalent when the
member model is not in question: ARIMA(1,1,0) by maximum likelihood and the
random walk with drift on the trend series, the seasonal naive method on the
quarterly series. 200 seeds ``1000 + 100000 k`` of 100 members per side,
eight steps, the margins and the test of Part 2.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
FILES = {
    "py": "mbb_seed_study_py.json",
    "R": "mbb_seed_study_R.json",
    "data": "forecasting_series.csv",
    "members_py": "bagging_members_py.json",
    "members_R": "bagging_members_R.json",
}
PY = json.loads((_FIX / FILES["py"]).read_text(encoding="utf-8"))
REF = json.loads((_FIX / FILES["R"]).read_text(encoding="utf-8"))
MEMBERS_PY = json.loads((_FIX / FILES["members_py"]).read_text(encoding="utf-8"))
MEMBERS_R = json.loads((_FIX / FILES["members_R"]).read_text(encoding="utf-8"))
DATA = pd.read_csv(_FIX / FILES["data"])
K = 40
MARGIN_MEAN, MARGIN_LOG_SD = 0.1, np.log(1.05)


def _series(name):
    d = DATA[DATA["series"] == name]
    return d["y"].to_numpy(), int(d["period"].iloc[0])


def _boxcox(x, lam):
    return np.log(x) if lam == 0 else (x**lam - 1.0) / lam


def _upper(gap, va, vb, na, nb):
    """Upper end of the 90% Welch interval for |difference of means|."""
    df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
    return np.abs(gap) + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


def test_both_sides_ran_the_plan():
    plan = {"seeds": K, "draws": 1000, "bags": 60, "horizon": 8}
    assert PY["design"] == REF["design"] == plan


# --------------------------------------------------------------------------- #
#  Part 1: the construction
# --------------------------------------------------------------------------- #


def _decode(draw, ref, block):
    """(worst distance to a remainder of R, block starts, offset)."""
    e = _boxcox(np.asarray(draw), ref["lambda"]) - np.asarray(ref["smooth"])
    rem = np.asarray(ref["remainder"])
    dist = np.abs(e[:, None] - rem[None, :])
    idx = dist.argmin(axis=1)
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    assert breaks.size, "one block cannot cover the series"
    offset = int(breaks[0] % block)
    assert np.all(breaks % block == offset)
    return dist.min(axis=1).max(), idx[breaks], breaks


@pytest.mark.parametrize("side", ["R", "sp"])
@pytest.mark.parametrize("name", ["quarterly", "monthly"])
def test_every_draw_is_made_of_blocks_of_rs_remainder(name, side):
    ref = REF[name]
    y, m = _series(name)
    if side == "R":
        draws = np.asarray(ref["draws"])
    else:
        boot = sp.bootstrap_series(y, 41, period=m, boxcox=ref["lambda"], seed=7)
        np.testing.assert_array_equal(boot["boot_0"], y)
        draws = boot.iloc[:, 1:].to_numpy().T
    assert draws.shape == (40, y.size)
    tol = 1e-9 * np.std(ref["remainder"])
    for draw in draws:
        worst, starts, _ = _decode(draw, ref, 2 * m)
        assert worst < tol
        # a block starts where a whole block still fits
        assert starts.min() >= 0 and starts.max() <= y.size - 2 * m


@pytest.mark.parametrize("name", ["quarterly", "monthly", "trend"])
def test_the_automatic_lambda_is_rs(name):
    # 1e-4: R stops its one-dimensional search at .Machine$double.eps^0.25
    y, m = _series(name)
    assert sp.boxcox_lambda(y, m, lower=0.0, upper=1.0) == pytest.approx(
        REF[name]["lambda"], abs=1e-4
    )


# --------------------------------------------------------------------------- #
#  Part 2: seed replication
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["quarterly", "monthly", "trend"])
def test_bootstrap_distribution_is_equivalent_at_every_time_point(name):
    n = _series(name)[0].size
    (a, sa), (b, sb) = (
        (np.asarray(side[name]["mean"]), np.asarray(side[name]["sd"]))
        for side in (PY, REF)
    )
    assert a.size == b.size == 3 * n - 1
    upper = _upper(a - b, sa**2 / K, sb**2 / K, K, K)
    mean, log_sd = upper[:n] / np.exp(b[n : 2 * n]), upper[n:]
    assert mean.max() < MARGIN_MEAN, mean.max()
    assert log_sd.max() < MARGIN_LOG_SD, log_sd.max()


def _bag_bounds(ours, ref):
    """Upper ends for the forecast (in member SD) and the log member SD."""
    out = []
    for what in ("forecast", "member_sd"):
        a, b = np.asarray(ours[what]), np.asarray(ref[what])
        assert a.shape == b.shape and a.shape[1] == 8
        if what == "member_sd":
            a, b = np.log(a), np.log(b)
        n = len(a)
        va, vb = a.var(axis=0, ddof=1) / n, b.var(axis=0, ddof=1) / n
        out.append(_upper(a.mean(axis=0) - b.mean(axis=0), va, vb, n, n))
    return out[0] / np.mean(ref["member_sd"], axis=0), out[1]


def test_bagged_ets_on_the_trend_series_agrees_in_the_forecast_only():
    """Recorded outcome of Part 2: forecast equivalent, spread not."""
    forecast, log_sd = _bag_bounds(PY["bag_trend"], REF["bag_trend"])
    assert forecast.max() < MARGIN_MEAN
    assert MARGIN_LOG_SD < log_sd.max() < 0.11


def test_the_bagged_ets_difference_comes_from_rs_optimiser():
    """Recorded outcome of Part 2 on the quarterly series, and its cause."""
    ours, ref = MEMBERS_PY["ets"], MEMBERS_R["ets"]
    loglik, at_ours, theirs = (
        np.asarray(v)
        for v in (ours["loglik"], ref["loglik_at_sp_params"], ref["loglik"])
    )
    assert loglik.size == 40
    # one likelihood function, and R stops below its maximum every time
    np.testing.assert_allclose(at_ours, loglik, rtol=1e-9)
    assert np.all(loglik > theirs)
    # the forecasts on identical series differ by what the study found
    on_identical = np.asarray(ours["forecast"]) - np.asarray(ref["forecast"])
    study = [
        np.asarray(side["bag_quarterly"]["forecast"]).mean(axis=0) for side in (PY, REF)
    ]
    sd = np.mean(REF["bag_quarterly"]["member_sd"], axis=0)
    assert np.all(np.abs(study[0] - study[1]) > 0.2 * sd)
    se = on_identical.std(axis=0, ddof=1) / np.sqrt(40)
    gap = on_identical.mean(axis=0) - (study[0] - study[1])
    # 60 bags of 100 members add a tenth of a member SD over sqrt(30)
    assert np.all(np.abs(gap) < 4.5 * np.hypot(se, 0.1 * sd / np.sqrt(30)))


@pytest.mark.parametrize("key", ["trend_arima", "trend_drift", "quarterly_snaive"])
def test_bagging_is_equivalent_when_the_member_fits_agree(key):
    ours, ref = MEMBERS_PY[key], MEMBERS_R[key]
    assert len(ours["forecast"]) == len(ref["forecast"]) == 200
    forecast, log_sd = _bag_bounds(ours, ref)
    assert forecast.max() < MARGIN_MEAN, np.round(forecast, 3)
    assert log_sd.max() < MARGIN_LOG_SD, np.round(log_sd, 3)


def test_one_live_call_belongs_to_the_seed_distribution():
    """One bag of 30 members run here: its forecast is an average of 30
    members, so it lies within 4.5 member SD / sqrt(30) of R's seed mean."""
    y, m = _series("trend")
    bag = sp.bagged_forecast(y, "ets", horizon=8, n_boot=30, period=m, seed=99)
    centre = np.mean(REF["bag_trend"]["forecast"], axis=0)
    spread = np.mean(REF["bag_trend"]["member_sd"], axis=0)
    gap = np.abs(bag.forecast["forecast"].to_numpy() - centre)
    assert np.all(gap < 4.5 * spread / np.sqrt(30))
