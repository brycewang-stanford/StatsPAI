"""sp.association_rules against arules::apriori on the same bytes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "rules_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "rules_R_data.csv")


def _keyed(rules):
    key = [(" ".join(sorted(a)), b) for a, b in zip(rules["lhs"], rules["rhs"])]
    out = rules.assign(key=key).set_index("key").sort_index()
    assert out.index.is_unique
    return out


@pytest.mark.parametrize(
    "case, kwargs",
    [
        ("default", {}),
        (
            "short",
            dict(min_support=0.2, min_confidence=0.5, min_length=2, max_length=3),
        ),
    ],
)
def test_rules(case, kwargs):
    ref = pd.DataFrame(R[case])
    ref["lhs"] = [tuple(v.split()) for v in ref["lhs"]]
    ref = _keyed(ref)
    fit = sp.association_rules(DATA, id="id", item="item", **kwargs)
    got = _keyed(fit.rules)
    assert fit.n_obs == R["n"]
    assert got.index.tolist() == ref.index.tolist()
    for c in ("support", "confidence", "coverage", "lift", "leverage"):
        np.testing.assert_allclose(got[c], ref[c], rtol=1e-12, atol=1e-15)
    assert got["count"].tolist() == ref["count"].tolist()
    np.testing.assert_allclose(got["pvalue"], ref["fishersExactTest"], rtol=1e-8)
    # jsonlite writes an infinite conviction (confidence 1) as a string
    want = pd.to_numeric(ref["conviction"].replace("Inf", np.inf))
    np.testing.assert_allclose(got["conviction"], want.astype(float), rtol=1e-12)
    short = sp.association_rules(
        DATA, id="id", item="item", drop_redundant=True, **kwargs
    )
    assert set(_keyed(short.rules).index) == set(ref.index[~ref["redundant"]])


def test_frequent_item_sets():
    ref = {tuple(k.split()): v for k, v in zip(*_sets())}
    fit = sp.association_rules(DATA, id="id", item="item", min_support=0.15)
    got = dict(zip(fit.itemsets["items"], fit.itemsets["count"]))
    assert got == ref


def _sets():
    return R["itemsets"]["items"], R["itemsets"]["count"]
