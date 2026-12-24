"""Tied values: ``sp.genmatch(ties=)`` against R ``Matching::Match``, and
``sp.kdensity`` / ``sp.swilk`` against Stata.

References: ``_fixtures/_generate_parts_c1_genmatch.R`` and
``_generate_parts_c1_ties.do``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
COV = ["ageband", "educband", "married", "black"]
STATA_KERNELS = {
    "epanechnikov": "epan",
    "epan2": "epanechnikov",
    "biweight": "biweight",
    "cosine": "raised_cosine",
    "gaussian": "gaussian",
    "parzen": "parzen",
    "rectangle": "uniform",
    "triangle": "triangular",
}


@pytest.fixture(scope="module")
def lalonde():
    d = pd.read_csv(FIX / "matching_lalonde.csv")
    return d.assign(ageband=d.age // 5, educband=d.educ // 3)


@pytest.fixture(scope="module")
def tied():
    y = pd.read_csv(FIX / "parts_m1_anova.csv")["y"]
    return pd.DataFrame({"yr": np.round(y / 0.5) * 0.5})


@pytest.fixture(scope="module")
def stata():
    t = pd.read_csv(FIX / "parts_c1_ties_Stata.csv", skipinitialspace=True)
    return {k: g["value"].to_numpy() for k, g in t.groupby("key")}


@pytest.mark.filterwarnings("ignore:sp.genmatch")
@pytest.mark.parametrize("which", [0, 1])
def test_genmatch_pools_tied_controls_as_matching_does(lalonde, which):
    text = (FIX / "parts_c1_genmatch_R.json").read_text(encoding="utf-8")
    ref = json.loads(text)[which]
    kw = dict(k=ref["M"], weight_vector=ref["w"])
    fit = sp.genmatch(lalonde, "re78", "treat", COV, **kw)
    assert fit.att == pytest.approx(ref["est"], rel=1e-10)
    np.testing.assert_array_equal(fit.weights, ref["w"])

    treated = np.flatnonzero(lalonde.treat == 1)
    control = np.flatnonzero(lalonde.treat == 0)
    pairs = fit.detail["pairs"]
    ours = pd.Series(
        pairs["weight"].to_numpy(),
        index=[treated[pairs["treated"]], control[pairs["control"]]],
    ).sort_index()
    theirs = pd.Series(
        ref["weight"],
        index=[np.array(ref["treated"]) - 1, np.array(ref["control"]) - 1],
    ).sort_index()
    assert len(ours) == ref["pairs"] > 5 * len(treated)
    assert ours.index.equals(theirs.index)
    np.testing.assert_allclose(ours, theirs, rtol=1e-14)
    # Match's se.standard is a one-liner over the pairs
    y = lalonde["re78"].to_numpy()
    gap = y[treated[pairs["treated"]]] - y[control[pairs["control"]]] - fit.att
    se = np.sqrt(pairs["weight"] @ gap**2) / len(treated)
    assert se == pytest.approx(ref["se_standard"], rel=1e-10)
    # Taking one of the tied controls is another estimate here. Which one is
    # first depends on the last digit of the distances, so on the platform.
    first = sp.genmatch(lalonde, "re78", "treat", COV, ties="first", **kw)
    assert abs(first.att / fit.att - 1) > 0.01


@pytest.mark.filterwarnings("ignore:sp.genmatch")
def test_genmatch_tie_rules_agree_without_ties(lalonde):
    g = np.random.default_rng(0)
    d = lalonde.assign(u=g.normal(size=len(lalonde)), v=g.normal(size=len(lalonde)))
    kw = dict(k=2, population_size=6, generations=2, random_state=1)
    a = sp.genmatch(d, "re78", "treat", ["u", "v"], ties="first", **kw)
    b = sp.genmatch(d, "re78", "treat", ["u", "v"], k=2, weight_vector=a.weights)
    extra = len(b.detail["pairs"]) - 2 * a.n_treated
    assert extra <= 2  # squared distances closer than 1e-5 by chance
    if extra == 0:
        assert b.att == pytest.approx(a.att, rel=1e-12)
        for col in ("smd_post", "ks_p_post"):
            np.testing.assert_allclose(b.balance[col], a.balance[col], rtol=0.05)


@pytest.mark.parametrize(
    "bad",
    [
        dict(ties="random"),
        dict(weight_vector=[1.0]),
        dict(weight_vector=[1, 1, -1, 1]),
        dict(weight_vector=[0, 0, 0, 0]),
    ],
)
def test_genmatch_refusals(lalonde, bad):
    with pytest.raises(sp.MethodIncompatibility):
        sp.genmatch(lalonde, "re78", "treat", COV, **bad)


@pytest.mark.parametrize("kernel", list(STATA_KERNELS))
def test_kdensity_kernels_of_stata_on_rounded_data(tied, stata, kernel):
    at = -2 + np.arange(1, 58) / 9
    name = STATA_KERNELS[kernel]
    fit = sp.kdensity(tied, "yr", bandwidth=0.75, kernel=name, grid=at)
    np.testing.assert_allclose(fit.density, stata[kernel], rtol=1e-12, atol=1e-15)
    auto = sp.kdensity(tied, "yr", kernel=name, bw_method="stata")
    assert auto.bandwidth == pytest.approx(stata["bw_" + kernel][0], rel=1e-13)


def test_the_new_kernels_integrate_to_one_and_refuse_cross_validation(tied):
    for name in ("parzen", "raised_cosine"):
        fit = sp.kdensity(tied, "yr", bandwidth=0.9, kernel=name, n_grid=4001)
        step = fit.grid[1] - fit.grid[0]
        assert fit.density.sum() * step == pytest.approx(1.0, abs=1e-6)
        with pytest.raises(sp.MethodIncompatibility):
            sp.kdensity(tied, "yr", kernel=name, bw_method="lscv")


def test_swilk_tie_rules_are_statas(tied, stata):
    for ties, key in (("average", "swilk"), ("order", "swilknoties")):
        row = sp.swilk(tied, "yr", ties=ties).loc["yr"]
        np.testing.assert_allclose([row["W"], row["pvalue"]], stata[key], rtol=1e-6)
    assert abs(stata["swilk"][0] / stata["swilknoties"][0] - 1) > 1e-2
