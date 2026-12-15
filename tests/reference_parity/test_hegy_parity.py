"""``sp.hegy_test`` against ``uroot::hegy.test`` (R) on UKgas and AirPassengers.

Fixture: ``_fixtures/_generate_hegy.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "hegy_uroot.json").read_text("utf-8")
)
PERIOD = {"ukgas": 4, "air": 12}


@pytest.mark.parametrize("key", sorted(REF["fits"]))
def test_statistics_equal_uroot(key):
    name, trend, lags = key.split("_")
    ref = REF["fits"][key]
    res = sp.hegy_test(
        np.array(REF["data"][name]),
        PERIOD[name],
        trend=trend,
        lags=int(lags),
        n_sim=200,
    )
    assert list(res.table.index) == ref["labels"]
    assert res.nobs == ref["nobs"]
    # the same least-squares regression: rounding error only
    np.testing.assert_allclose(res.table["statistic"], ref["statistic"], rtol=1e-8)
    np.testing.assert_allclose(res.params.iloc[: PERIOD[name]], ref["pi"], atol=1e-10)


def test_aic_lag_orders_equal_uroot():
    y = np.array(REF["data"]["ukgas"])
    for trend, order in REF["aic_order"].items():
        res = sp.hegy_test(y, 4, trend=trend, lags="aic", max_lags=8, n_sim=200)
        assert res.lags == order


@pytest.mark.parametrize("trend", ["cs", "ct"])
def test_null_distribution_equals_brute_force_in_r(trend):
    # 4000 seasonal random walks of length 108 put through hegy.test in R, and
    # 4000 here: compare the shares below R's quantiles, simulation error only
    from statspai.timeseries.hegy import _null_draws

    null = REF["null"]
    draws = _null_draws(null["n"], 4, trend, 0, null["B"], 5)
    probs = np.array(null["probs"])
    share = np.array(
        [(draws < np.array(q)).mean(axis=0) for q in null["quantiles"][trend]]
    )
    se = np.sqrt(probs * (1 - probs) * 2 / null["B"])
    z = (share - probs[:, None]) / se[:, None]
    assert z.shape == (6, 5)
    assert np.abs(z).max() < 4


def test_pvalues_are_close_to_the_response_surfaces():
    # uroot's p-values come from fitted response surfaces. In the tail, where
    # decisions are made, they agree with the simulation to 0.015; elsewhere
    # they are off by up to 0.14 (F_1:4 with a trend), where the brute-force
    # test above sides with the simulation
    tail, middle = [], []
    for key, ref in REF["fits"].items():
        name, trend, lags = key.split("_")
        if lags == "3":
            continue
        y = np.array(REF["data"][name])
        p = sp.hegy_test(y, PERIOD[name], trend=trend, lags=0).table["pvalue"]
        for a, b in zip(p, ref["rs_pvalue"]):
            (tail if b < 0.15 else middle).append(abs(a - b))
    assert len(tail) >= 10 and max(tail) < 0.015
    assert max(middle) < 0.15
