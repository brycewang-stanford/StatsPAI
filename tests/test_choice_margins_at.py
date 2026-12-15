"""Margins after choice models: hand-computed values, options, refusals.

The comparison with Stata is in
``reference_parity/test_choice_margins_at_parity.py``.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

MODES = ["bus", "car", "train"]


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    n = 300
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), 3),
            "mode": np.tile(MODES, n),
            "cost": rng.uniform(1, 4, 3 * n),
            "inc": np.repeat(rng.normal(size=n), 3),
        }
    )
    shared = np.repeat(rng.gumbel(size=n), 3) * (d["mode"] != "car")
    u = -0.9 * d.cost + 0.4 * d.inc * (d["mode"] == "car") + shared
    u += rng.gumbel(size=3 * n)
    d["pick"] = (u == u.groupby(d.id).transform("max")).astype(int)
    d.index = np.arange(3 * n)[::-1] + 7
    return d


@pytest.fixture(scope="module")
def clogit(d):
    return sp.clogit(
        "pick ~ cost", data=d, group="id", alt="mode", case_vars=["inc"], base="bus"
    )


@pytest.fixture(scope="module")
def nlogit(d):
    return sp.nlogit(
        d,
        y="pick",
        x=["cost"],
        chid="id",
        alt="mode",
        nests={"public": ["bus", "train"], "private": ["car"]},
    )


def _probs(fit, frame):
    """Conditional logit probabilities from the coefficients."""
    b = fit.params
    v = b["cost"] * frame.cost
    for m in ("car", "train"):
        here = frame["mode"] == m
        v = v + here * (b[f"{m}:Intercept"] + b[f"{m}:inc"] * frame.inc)
    e = np.exp(v)
    return e / e.groupby(frame.id).transform("sum")


def test_at_moves_one_alternative_at_a_time(d, clogit) -> None:
    table = sp.margins_at(clogit, d, at={"cost": 2})
    assert len(table) == 9
    for moved in MODES:
        frame = d.assign(cost=d.cost.where(d["mode"] != moved, 2.0))
        mean = _probs(clogit, frame).groupby(d["mode"]).mean()
        got = table[table.alternative == moved].set_index("outcome")["margin"]
        np.testing.assert_allclose(got[MODES], mean[MODES], rtol=1e-12)


def test_the_other_settings_of_alternative(d, clogit) -> None:
    every = sp.margins_at(clogit, d, at={"cost": 2}, alternative="simultaneous")
    mean = _probs(clogit, d.assign(cost=2.0)).groupby(d["mode"]).mean()
    np.testing.assert_allclose(
        every.set_index("outcome")["margin"][MODES], mean[MODES], rtol=1e-12
    )
    each = sp.margins_at(clogit, d, at={"cost": 2})
    one = sp.margins_at(clogit, d, at={"cost": 2}, alternative="car")
    np.testing.assert_allclose(
        one["margin"], each[each.alternative == "car"]["margin"], rtol=1e-13
    )
    # a dict names the alternatives itself
    pair = sp.margins_at(clogit, d, at={"cost": {"car": 3, "bus": 1}})
    frame = d.assign(cost=d["mode"].map({"car": 3.0, "bus": 1.0}).fillna(d.cost))
    mean = _probs(clogit, frame).groupby(d["mode"]).mean()
    np.testing.assert_allclose(
        pair.set_index("outcome")["margin"][MODES], mean[MODES], rtol=1e-12
    )


def test_contrast_is_the_difference_with_its_covariance(d, clogit) -> None:
    grid = {"cost": [1, 2, 3]}
    level = sp.margins_at(clogit, d, at=grid, alternative="car")
    diff = sp.margins_at(clogit, d, at=grid, alternative="car", contrast="first")
    wide = level.pivot(index="cost", columns="outcome", values="margin")
    got = diff.pivot(index="cost", columns="outcome", values="contrast")
    np.testing.assert_allclose(got.loc[3], wide.loc[3] - wide.loc[1], atol=1e-13)
    # probabilities sum to one, so their contrasts sum to zero
    np.testing.assert_allclose(got.sum(axis=1), 0.0, atol=1e-13)
    step = sp.margins_at(clogit, d, at=grid, alternative="car", contrast="adjacent")
    last = step[step.cost == 3].set_index("outcome")["contrast"]
    np.testing.assert_allclose(last[MODES], (wide.loc[3] - wide.loc[2])[MODES])


def test_nested_logit_slopes_are_derivatives_of_predict(d, nlogit) -> None:
    """The analytic slope of the average probability against a central
    difference of ``result.predict`` in the data."""
    h = 1e-5
    table = sp.margins(nlogit, d, variables=["cost"])
    order = d.sort_values(["id", "mode"])
    for moved in MODES:
        on = (order["mode"] == moved).to_numpy() * h
        up = nlogit.predict(order.assign(cost=order.cost + on))
        down = nlogit.predict(order.assign(cost=order.cost - on))
        slope = pd.Series((up - down) / (2 * h)).groupby(order["mode"].values).mean()
        got = table[table.alternative == moved].set_index("outcome")["dy/dx"]
        np.testing.assert_allclose(got[MODES], slope[MODES], atol=1e-9)


def test_nested_logit_margins_average_to_the_nest_shares(d, nlogit) -> None:
    """Summed over a nest, the scores of its constants are
    ``sum_i (chosen_ik - P_ik)``, so the fit reproduces the nest shares."""
    table = sp.margins_at(nlogit, d, at={}).set_index("outcome")["margin"]
    share = d.groupby("mode")["pick"].mean()
    assert table["car"] == pytest.approx(share["car"], abs=1e-7)
    assert table.sum() == pytest.approx(1.0, abs=1e-12)


def test_nested_logit_predict_survives_pickling(d, nlogit) -> None:
    again = pickle.loads(pickle.dumps(nlogit))
    np.testing.assert_array_equal(again.predict(), nlogit.predict())
    p = nlogit.predict(d)
    total = pd.Series(p, index=d.index).groupby(d.id).sum()
    np.testing.assert_allclose(total, 1.0, rtol=1e-13)


def test_subset_keeps_whole_cases(d, clogit) -> None:
    rich = sp.margins(clogit, d, variables=["cost"], subset="inc > 0")
    ref = sp.margins(clogit, d[d.inc > 0], variables=["cost"])
    np.testing.assert_allclose(rich["dy/dx"], ref["dy/dx"], rtol=1e-13)
    with pytest.raises(MethodIncompatibility, match="case"):
        sp.margins(clogit, d, variables=["cost"], subset=d["mode"] != "bus")


def test_refusals_are_typed(d, clogit, nlogit) -> None:
    for fit in (clogit, nlogit):
        for kwargs in (
            {"at": {"nope": 1}},
            {"at": {"cost": {"plane": 1}}},
            {"at": {"cost": 1}, "alternative": "plane"},
        ):
            with pytest.raises(MethodIncompatibility) as err:
                sp.margins_at(fit, d, **kwargs)
            assert err.value.recovery_hint
    with pytest.raises(MethodIncompatibility, match="case variable"):
        sp.margins_at(clogit, d, at={"inc": {"car": 1}})
    with pytest.raises(MethodIncompatibility, match="two grid points"):
        sp.margins_at(clogit, d, at={"cost": 1}, contrast="first")


def test_alternative_is_refused_after_other_models(d) -> None:
    fit = sp.logit("pick ~ cost", data=d)
    for call in (
        lambda: sp.margins(fit, d, alternative="car"),
        lambda: sp.margins_at(fit, d, at={"cost": 1}, alternative="car"),
    ):
        with pytest.raises(MethodIncompatibility, match="alternative"):
            call()
