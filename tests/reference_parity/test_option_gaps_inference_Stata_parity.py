"""Wild-bootstrap weights and Driscoll-Kraay lags against Stata.

``_fixtures/_generate_option_gaps_inference_Stata.do`` (Stata 18) runs
``boottest`` with 99,999 draws for each weight type and ``xtscc`` for lags 0-4.

* Rademacher weights with 12 clusters are enumerated by both programs, so the
  p-values are equal.
* Mammen and Webb weights are drawn. The p-value of a drawn bootstrap is a
  binomial proportion, and the bound is four of its standard errors.
* With Mammen weights the exact p-value is also computed here, by enumerating
  the ``2**12`` weight vectors with their probabilities. A draw that gives all
  clusters the same weight has ``|t*| = |t|`` identically. boottest documents a
  strict inequality, but leaves these draws to round-off: its p-value for
  ``w = 0`` excludes them and the one for ``w = 0.3`` includes them. StatsPAI
  excludes them always.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
B = 99_999

_S5 = 5**0.5
_LO, _HI = -(_S5 - 1) / 2, (_S5 + 1) / 2
_P_LO = (_S5 + 1) / (2 * _S5)


@pytest.fixture(scope="module")
def stata():
    t = pd.read_csv(FX / "option_gaps_inference_Stata.csv")
    return dict(zip(t["key"], t["value"].astype(float)))


@pytest.fixture(scope="module")
def cross_section():
    return pd.read_csv(FX / "regcmd_wild.csv")


@pytest.fixture(scope="module")
def panel():
    d = pd.read_csv(FX / "hdfe_wild_panel.csv")
    d["post"] = (d["year"] >= 2005).astype(int)
    d["treat"] = (d["cl"].rank(method="dense") <= 6).astype(int)
    d["did"] = d["post"] * d["treat"]
    return d


def _mc(p: float, draws: float = B) -> float:
    """Four standard errors of the difference of two drawn proportions."""
    p = min(max(p, 5.0 / B), 1 - 5.0 / B)
    return 4.0 * np.sqrt(2.0 * p * (1 - p) / draws)


def _mammen_exact(d: pd.DataFrame, var: str, null: float):
    """Exact p-value without the equal-weight draws, and their probability."""
    names = ["d1", "w"]
    X = np.column_stack([np.ones(len(d)), d[names]])
    j = 1 + names.index(var)
    g = pd.factorize(d["cl"])[0]
    G = g.max() + 1
    W = np.array(list(itertools.product((_LO, _HI), repeat=G)))
    prob = np.where(W == _LO, _P_LO, 1 - _P_LO).prod(axis=1)
    bread = np.linalg.inv(X.T @ X)
    Z = np.delete(X, j, axis=1)
    y0 = d["y"].to_numpy() - null * X[:, j]
    e = y0 - Z @ np.linalg.lstsq(Z, y0, rcond=None)[0]

    def t(E):
        b = bread @ (X.T @ E)
        scores = (X @ bread[:, j])[:, None] * (E - X @ b)
        s = np.zeros((G, E.shape[1]))
        np.add.at(s, g, scores)
        return np.abs(b[j]) / np.sqrt((s**2).sum(axis=0))

    t_obs = t(e[:, None])[0]
    t_star = np.concatenate(
        [t(e[:, None] * part.T[g]) for part in np.array_split(W, 16)]
    )
    same = (W == W[:, :1]).all(axis=1)
    return float(prob[(t_star > t_obs) & ~same].sum()), float(prob[same].sum())


def _boot(d, var, null, weight):
    fit = sp.regress("y ~ d1 + w", d, cluster="cl")
    return sp.wild_cluster_boot(
        fit, d, "cl", variable=var, n_boot=B, weight_type=weight, seed=3, h0=null
    )["p_boot"]


@pytest.mark.parametrize("var", ["d1", "w"])
@pytest.mark.parametrize("null", [0.0, 0.3])
def test_rademacher_enumerated_equals_boottest(stata, cross_section, var, null):
    key = f"p_{var}_rademacher_{'0' if null == 0 else '.3'}_0"
    ours = _boot(cross_section, var, null, "rademacher")
    assert ours == pytest.approx(stata[key], abs=1e-12)


@pytest.mark.parametrize("var", ["d1", "w"])
@pytest.mark.parametrize("null", [0.0, 0.3])
def test_webb_agrees_with_boottest(stata, cross_section, var, null):
    key = f"p_{var}_webb_{'0' if null == 0 else '.3'}_0"
    ours = _boot(cross_section, var, null, "webb")
    assert abs(ours - stata[key]) <= _mc(stata[key])


@pytest.mark.parametrize("var", ["d1", "w"])
@pytest.mark.parametrize("null", [0.0, 0.3])
def test_mammen_is_the_exact_test(stata, cross_section, var, null):
    exact, same = _mammen_exact(cross_section, var, null)
    assert same == pytest.approx(_P_LO**12 + (1 - _P_LO) ** 12, rel=1e-10)
    ours = _boot(cross_section, var, null, "mammen")
    assert abs(ours - exact) <= _mc(exact)
    # boottest is the same test, with or without the equal-weight draws
    theirs = stata[f"p_{var}_mammen_{'0' if null == 0 else '.3'}_0"]
    assert min(abs(theirs - exact), abs(theirs - exact - same)) <= _mc(theirs)


@pytest.mark.parametrize("weight", ["rademacher", "mammen", "webb"])
def test_wild_weights_of_did_2x2_and_feols(stata, panel, weight):
    kw = dict(cluster="cl", wild_reps=B, wild_weight_type=weight, seed=3)
    a = sp.did_2x2(panel, y="y", treat="treat", time="post", vce="wild", **kw)
    b = sp.feols("y ~ treat + post + did", panel, vcov="wild", **kw)
    assert a.estimate == pytest.approx(stata["did_b"], rel=1e-10)
    ref = stata[f"did_p_{weight}"]
    bound = 1e-12 if weight == "rademacher" else _mc(ref)
    assert abs(a.pvalue - ref) <= bound
    assert abs(b.pvalues["did"] - ref) <= bound


@pytest.mark.parametrize("lag", [0, 1, 2, 3, 4])
def test_driscoll_kraay_lags_equal_xtscc(stata, panel, lag):
    kw = dict(
        entity="unit", time="year", robust="driscoll-kraay", dk_lags=lag, ssc="stata"
    )
    fe = sp.panel(panel, "y ~ d + x2", method="fe", **kw)
    assert fe.std_errors["d"] == pytest.approx(stata[f"dk_d_{lag}"], rel=1e-8)
    assert fe.std_errors["x2"] == pytest.approx(stata[f"dk_x2_{lag}"], rel=1e-8)
    pooled = sp.panel(panel, "y ~ d + x2", method="pooled", **kw)
    assert pooled.std_errors["d"] == pytest.approx(stata[f"dkpool_d_{lag}"], rel=1e-8)
