"""Choice among equally close controls: R ``MatchIt`` and ``arm::matching``."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "match_ties_data.csv")
REF = json.loads((FIX / "match_ties_R.json").read_text(encoding="utf-8"))


def _matches(res):
    """1-based data rows matched to every treated unit, in data order."""
    frame = res.matched_data
    cols = [c for c in frame.columns if c.startswith("_n") and c[2:].isdigit()]
    own = frame.loc[frame["z"] == 1, cols].to_numpy(dtype=float)
    return [sorted(int(v) for v in row[~np.isnan(row)]) for row in own]


def _as_list(v):
    return [v] if isinstance(v, int) else list(v)


@pytest.mark.parametrize("case", REF["matchit"])
def test_matchit_choice(case):
    k = case["ratio"]
    res = sp.match(
        DATA,
        y="y",
        treat="z",
        covariates=["s"],
        pscore="s",
        replace=case["replace"],
        m_order=case["order"],
        n_matches=k,
        ratio_order="unit" if case["replace"] else "rounds",
        caliper=case["caliper"],
        ties="matchit",
    )
    want = [_as_list(m) for m in case["matches"]]
    y = DATA["y"].to_numpy()
    treated = np.flatnonzero(DATA["z"] == 1)
    assert _matches(res) == want
    # each treated unit against the mean of its matches
    kept = [(i, m) for i, m in zip(treated, want) if m]
    att = np.mean([y[i] - y[np.array(m) - 1].mean() for i, m in kept])
    assert res.estimate == pytest.approx(att, rel=1e-12)


@pytest.mark.parametrize("score, key", [("s", "ties"), ("s2", "plain")])
def test_arm_matching_without_replacement(score, key):
    # arm::matching: treated units choose in data order, first free control
    # in data order among equally close ones
    res = sp.match(
        DATA,
        y="y",
        treat="z",
        covariates=[score],
        pscore=score,
        replace=False,
        m_order="data",
    )
    assert [m[0] for m in _matches(res)] == REF["arm"][key]


def test_arm_matching_with_replacement():
    res = sp.match(DATA, y="y", treat="z", covariates=["s2"], pscore="s2")
    assert [m[0] for m in _matches(res)] == REF["arm"]["replace"]
    weight = res.matched_data["_weight"].fillna(0).to_numpy()
    np.testing.assert_allclose(weight, REF["arm"]["counts"], atol=1e-12)
    # the regression Gelman, Hill and Vehtari run on the counts
    assert res.estimate == pytest.approx(REF["arm"]["att_replace"], rel=1e-10)


def test_the_choice_matters_here():
    kw = dict(y="y", treat="z", covariates=["s"], pscore="s", replace=False)
    first = sp.match(DATA, **kw, m_order="largest", ties="first")
    same = sp.match(DATA, **kw, m_order="largest", ties="matchit")
    assert _matches(first) != _matches(same)


@pytest.mark.parametrize(
    "change",
    [
        dict(estimand="ATE"),
        dict(distance="mahalanobis"),
        dict(exact="s"),
        dict(replace=False, m_order="closest"),
        dict(replace=False, n_matches=2, m_order="largest"),
    ],
)
def test_refused_outside_its_scope(change):
    with pytest.raises(MethodIncompatibility, match="ties='matchit'"):
        sp.match(
            DATA, y="y", treat="z", covariates=["s", "s2"], ties="matchit", **change
        )
