"""sp.association_rules: brute force, input shapes, refusals."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility


def _wide(n=200, p=8, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 1))
    X = (z + rng.normal(size=(n, p))) > rng.uniform(-0.5, 1.0, p)
    return pd.DataFrame(X, columns=list("abcdefgh")[:p])


def test_every_rule_and_no_other():
    d = _wide()
    X = d.to_numpy()
    fit = sp.association_rules(d, min_support=0.15, min_confidence=0.6)
    want = {}
    for size in range(1, 9):
        for s in combinations(range(8), size):
            both = X[:, s].all(axis=1).mean()
            if both < 0.15:
                continue
            for r in s:
                rest = [i for i in s if i != r]
                cover = X[:, rest].all(axis=1).mean()
                if both / cover >= 0.6:
                    key = (tuple("abcdefgh"[i] for i in rest), "abcdefgh"[r])
                    want[key] = (both, both / cover, both / cover / X[:, r].mean())
    got = {
        (a, b): v
        for a, b, *v in fit.rules[
            ["lhs", "rhs", "support", "confidence", "lift"]
        ].itertuples(index=False)
    }
    assert len(want) > 50 and got.keys() == want.keys()
    for key, v in want.items():
        np.testing.assert_allclose(got[key], v, rtol=1e-12)


def test_the_three_shapes_agree():
    d = _wide(80, 5)
    d = d[d.any(axis=1)].reset_index(drop=True)
    baskets = [[c for c in d.columns if row[c]] for _, row in d.iterrows()]
    long = pd.DataFrame(
        [(i, c) for i, b in enumerate(baskets) for c in b + b[:1]],  # a duplicate
        columns=["id", "item"],
    )
    kw = dict(min_support=0.1, min_confidence=0.5)
    a = sp.association_rules(d, **kw).rules
    b = sp.association_rules(baskets, **kw).rules
    c = sp.association_rules(
        long.sample(frac=1, random_state=0), id="id", item="item", **kw
    ).rules
    e = sp.association_rules(d.astype(int), **kw).rules
    for other in (b, c, e):
        pd.testing.assert_frame_equal(a, other)


def test_text_columns_give_one_item_per_level():
    d = pd.DataFrame({"sex": ["f", "f", "m", "m"], "buys": [1, 1, 0, 1]})
    fit = sp.association_rules(d, min_support=0.5, min_length=2)
    rule = fit.rules.iloc[0]
    assert (rule.lhs, rule.rhs, rule.confidence) == (("sex=f",), "buys", 1.0)
    assert rule.lift == pytest.approx(4 / 3)
    assert np.isinf(rule.conviction)


def test_sides_can_be_restricted():
    d = _wide()
    kw = dict(min_support=0.1, min_confidence=0.3, min_length=2)
    every = sp.association_rules(d, **kw).rules
    some = sp.association_rules(d, lhs=["a", "b", "c"], rhs="h", **kw).rules
    keep = (every.rhs == "h") & every.lhs.map(lambda v: set(v) <= set("abc"))
    pd.testing.assert_frame_equal(some, every[keep].reset_index(drop=True))
    assert len(some) > 2


def test_recommend():
    fit = sp.association_rules(_wide(), min_support=0.1, min_confidence=0.4)
    got = fit.recommend(["a", "b"], n=100)
    assert all(set(v) <= {"a", "b"} for v in got.lhs)
    assert not set(got.rhs) & {"a", "b"}
    assert got.confidence.is_monotonic_decreasing
    assert "Highest lift" in fit.summary()
    assert fit.tidy().lhs.str.startswith("{").all()


def test_no_rule_passes():
    fit = sp.association_rules(_wide(), min_support=0.99)
    assert len(fit.rules) == 0 and len(fit.itemsets) == 0
    assert "Rules             : 0" in fit.summary()


@pytest.mark.parametrize(
    "data, kwargs, error, message",
    [
        (_wide(), {"min_support": 1.5}, MethodIncompatibility, "min_support"),
        (_wide(), {"min_length": 3, "max_length": 2}, MethodIncompatibility, "length"),
        (_wide(), {"rhs": "zzz"}, ColumnNotFound, "zzz"),
        (_wide(), {"id": "a"}, MethodIncompatibility, "go together"),
        (_wide() * 2, {}, MethodIncompatibility, "other than 0 and 1"),
        (["ab", "cd"], {}, MethodIncompatibility, "every basket"),
        (_wide(), {"max_itemsets": 5}, MethodIncompatibility, "more than 5"),
    ],
)
def test_refusals(data, kwargs, error, message):
    with pytest.raises(error, match=message):
        sp.association_rules(data, **{"min_support": 0.05, **kwargs})
