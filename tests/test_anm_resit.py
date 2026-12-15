"""Known-truth tests of ``sp.anm`` and ``sp.resit``."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _pair(rng, n=250, kind="cubic"):
    x = rng.uniform(-1.5, 1.5, size=n)
    e = rng.uniform(-1, 1, size=n)
    y = {"cubic": x**3 + 0.5 * x + 0.4 * e, "sine": np.sin(2 * x) + 0.3 * e}[kind]
    return pd.DataFrame({"x": x, "y": y})


@pytest.mark.parametrize("kind", ["cubic", "sine"])
def test_direction_is_recovered(kind):
    """In 40 samples the true direction is rejected at about its level (at
    most 6 of 40 at 5%: P = 0.003 if the level held) and the wrong one is
    always rejected."""
    rng = np.random.default_rng(0)
    res = [
        sp.anm(_pair(rng, kind=kind), "x", "y", regressor="spline") for _ in range(40)
    ]
    assert sum(r.pvalue_backward <= 0.05 for r in res) == 40
    assert sum(r.pvalue_forward <= 0.05 for r in res) <= 6


def test_swapping_the_arguments_swaps_the_answer():
    d = _pair(np.random.default_rng(1))
    a = sp.anm(d, "x", "y", regressor="spline")
    b = sp.anm(d, "y", "x", regressor="spline")
    assert a.direction == b.direction == "x -> y"
    assert a.pvalue_forward == b.pvalue_backward
    assert a.statistic_backward == b.statistic_forward


def test_linear_gaussian_is_not_identified():
    """Hoyer et al. (2008): the linear Gaussian model has a backward model
    with the same form, so each direction is rejected at the level only."""
    rng = np.random.default_rng(2)
    p = []
    for _ in range(100):
        x = rng.normal(size=100)
        d = pd.DataFrame({"x": x, "y": x + rng.normal(size=100)})
        r = sp.anm(d, "x", "y", regressor="linear")
        p.append((r.pvalue_forward, r.pvalue_backward))
    assert (np.array(p) <= 0.05).mean(axis=0).max() <= 0.05 + 4 * 0.0218


def test_linear_nongaussian_is_identified_like_lingam():
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, size=500)
    d = pd.DataFrame({"y": x + rng.uniform(-1, 1, size=500), "x": x})
    r = sp.anm(d, "y", "x", regressor="linear")
    assert r.direction == "x -> y"
    lg = sp.lingam(d)
    assert [lg.names[i] for i in lg.order] == ["x", "y"]


def test_split_sample_and_confounding():
    rng = np.random.default_rng(4)
    d = _pair(rng, n=400)
    r = sp.anm(d, "x", "y", regressor="spline", split=True, seed=3)
    assert r.direction == "x -> y"
    assert (
        r.pvalue_forward
        == sp.anm(d, "x", "y", regressor="spline", split=True, seed=3).pvalue_forward
    )
    # a hidden common cause entering both nonlinearly fits neither direction
    z = rng.uniform(-2, 2, size=600)
    c = pd.DataFrame({"a": z**2 + 0.3 * rng.normal(size=600), "b": np.cos(2 * z) * z})
    assert sp.anm(c, "a", "b", regressor="spline").direction == "neither"


def _chain(rng, n=300):
    a = rng.uniform(-2, 2, size=n)
    b = np.sin(2 * a) + 0.3 * rng.uniform(-1, 1, size=n)
    c = b**2 + 0.3 * rng.uniform(-1, 1, size=n)
    return pd.DataFrame({"c": c, "b": b, "a": a})


def test_resit_recovers_chain_order_and_no_shortcut():
    """Ten chains a -> b -> c: every order right, both true edges always
    kept, and the absent a -> c kept at most 3 times."""
    rng = np.random.default_rng(5)
    extra = 0
    for _ in range(10):
        res = sp.resit(_chain(rng), regressor="spline")
        assert res.order == ["a", "b", "c"]
        assert {("a", "b"), ("b", "c")} <= set(res.edges)
        extra += ("a", "c") in res.edges
    assert extra <= 3


def test_resit_result_shapes_agree():
    d = _chain(np.random.default_rng(6))
    res = sp.resit(d, regressor="spline")
    A = res.adjacency
    assert sorted(res.edges) == sorted((i, j) for i in A for j in A if A.loc[i, j])
    assert len(res.tests) == 3 and list(res.residual_tests["child"]) == ["b", "c"]
    assert res.tests["kept"].sum() == len(res.edges)
    # rows with a missing value are dropped, the index is ignored
    e = d.copy()
    e.index = np.zeros(len(d), dtype=int)
    e = pd.concat([e, pd.DataFrame({"a": [0.0], "b": [np.nan], "c": [0.0]})])
    assert sp.resit(e, regressor="spline").edges == res.edges
    assert "a < b < c" in res.summary()


def test_refusals():
    d = _pair(np.random.default_rng(0), n=60)
    with pytest.raises(MethodIncompatibility, match="regressor"):
        sp.anm(d, "x", "y", regressor="tree")
    with pytest.raises(MethodIncompatibility, match="both"):
        sp.anm(d, "x", "x")
    with pytest.raises(DataInsufficient, match="constant"):
        sp.anm(d.assign(y=1.0), "x", "y")
    with pytest.raises(DataInsufficient, match="collinear"):
        sp.anm(d.assign(y=2 * d["x"]), "x", "y")
    with pytest.raises(DataInsufficient, match="complete rows"):
        sp.anm(d.head(10), "x", "y")
    with pytest.raises(MethodIncompatibility, match="numeric"):
        sp.resit(d.assign(s="t"), ["x", "s"])
    with pytest.raises(MethodIncompatibility, match="two distinct"):
        sp.resit(d, ["x"])
    with pytest.raises(MethodIncompatibility, match="test="):
        sp.resit(d, test="pearson")
