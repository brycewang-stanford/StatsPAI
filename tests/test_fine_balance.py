"""Known-truth tests of fine balance in optimal pair matching."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning, MethodIncompatibility


def _problem(seed, n1=4, n0=8, levels="ab"):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "z": np.r_[np.ones(n1, int), np.zeros(n0, int)],
            "y": rng.normal(size=n1 + n0),
            "g": rng.choice(list(levels), size=n1 + n0),
        },
        index=rng.permutation(n1 + n0) + 50,
    )
    return d, rng.uniform(0, 10, size=(n1, n0))


def _brute(d, cost):
    """Least imbalance, and the least distance among the matches with it."""
    g1, g0 = d.g[d.z == 1].to_numpy(), d.g[d.z == 0].to_numpy()
    best = (np.inf, np.inf)
    for c in itertools.permutations(range(cost.shape[1]), cost.shape[0]):
        c = list(c)
        off = sum(max(0, (g1 == v).sum() - (g0[c] == v).sum()) for v in set(g1))
        best = min(best, (off, cost[range(len(c)), c].sum()))
    return best


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")
def test_balance_first_then_distance_by_enumeration(seed):
    d, cost = _problem(seed, levels="abb" if seed % 2 else "aab")
    if seed == 5:  # two treated of a level that has one control
        d["g"] = list("cca") + ["b"] + list("cabababb")
    res = sp.optimal_match(d, "z", "y", distance=cost, fine="g")
    off, total = _brute(d, cost)
    assert res.fine_balance["difference"].clip(lower=0).sum() == off
    assert res.distances.sum() == pytest.approx(total, rel=1e-12)
    assert res.pairs["control_idx"].is_unique


def test_infeasible_balance_warns_or_raises():
    d, cost = _problem(1)
    d["g"] = list("cca") + ["b"] + list("cabababb")
    with pytest.warns(AssumptionWarning, match="infeasible"):
        sp.optimal_match(d, "z", "y", distance=cost, fine="g")
    with pytest.raises(MethodIncompatibility, match="infeasible"):
        sp.fine_balance_distance(cost, d, "z", "g")
    wide = sp.fine_balance_distance(cost, d, "z", "g", near=True)
    assert wide.shape == (9, 9)
    assert np.isinf(wide["idle_1"].to_numpy()[:4]).all()
    assert (wide["idle_1"].to_numpy()[4:] == 0).all()


def test_joint_levels_labels_and_missing_rows():
    d, cost = _problem(3, 6, 20)
    rng = np.random.default_rng(0)
    d["h"] = rng.integers(0, 2, len(d))
    D = pd.DataFrame(cost, index=d.index[d.z == 1], columns=d.index[d.z == 0])
    with_both = sp.optimal_match(d, "z", "y", distance=D, fine=["g", "h"])
    joint = sp.optimal_match(
        d.assign(gh=d.g + d.h.astype(str)), "z", "y", distance=D, fine="gh"
    )
    assert with_both.distances.sum() == pytest.approx(joint.distances.sum(), rel=1e-12)
    assert list(with_both.fine_balance.columns[:2]) == ["g", "h"]
    mixed = d.sample(frac=1, random_state=1)
    again = sp.optimal_match(mixed, "z", "y", distance=D, fine=["g", "h"])
    assert again.distances.sum() == pytest.approx(with_both.distances.sum(), rel=1e-12)
    d.iloc[-1, d.columns.get_loc("g")] = None
    fewer = sp.optimal_match(d, "z", "y", distance=D, fine="g")
    assert (fewer.pairs["control_idx"] < len(d) - 1).all()


def test_forbidden_pairs_come_before_balance():
    d, cost = _problem(4)
    d["g"] = list("aabb") + list("aabbabab")
    cost[:, [0, 1, 4, 6]] = np.inf  # no control of level a is allowed
    res = sp.optimal_match(d, "z", "y", distance=cost, fine="g")
    assert res.n_matched == 4 and np.isfinite(res.distances).all()
    assert res.fine_balance["difference"].tolist() == [2, -2]


def test_balance_removes_the_bias_of_the_nominal_covariate():
    """The outcome depends on the level only; with fine balance the estimate
    is the effect exactly, whatever the pairing."""
    rng = np.random.default_rng(2)
    z = np.r_[np.ones(30, int), np.zeros(120, int)]
    g = np.r_[rng.binomial(1, 0.7, 30), rng.binomial(1, 0.4, 120)]
    d = pd.DataFrame({"z": z, "g": g, "x": rng.normal(size=150), "y": 2 * z + 5 * g})
    res = sp.optimal_match(d, "z", "y", covariates=["x"], fine="g")
    assert res.ate == pytest.approx(2.0, abs=1e-12)


def test_errors():
    d, cost = _problem(0)
    with pytest.raises(MethodIncompatibility, match="spare controls"):
        sp.optimal_match(d.iloc[:8], "z", "y", distance=cost[:, :4], fine="g")
    with pytest.raises(MethodIncompatibility, match="spare controls"):
        sp.fine_balance_distance(cost[:, :4], d.iloc[:8], "z", "g")
    with pytest.raises(MethodIncompatibility, match="mult"):
        sp.fine_balance_distance(cost, d, "z", "g", mult=0)
    with pytest.raises(MethodIncompatibility, match="missing values"):
        sp.fine_balance_distance(cost, d.assign(g=None), "z", "g")
    with pytest.raises(MethodIncompatibility, match="to balance"):
        sp.fine_balance_distance(cost, d, "z", "nope")
