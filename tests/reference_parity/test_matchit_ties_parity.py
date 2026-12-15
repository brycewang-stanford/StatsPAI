"""``sp.match(ties='matchit')`` against R MatchIt on a tie-heavy sample.

Reference: ``MatchIt::matchit(method = "nearest")`` 4.7.2, run by
``_fixtures/_generate_matchit_ties_R.R`` on the synthetic
``_fixtures/matchit_ties.csv`` (800 units in 24 covariate cells, 303
treated), so nearly every treated unit has several equally close
controls. R is not executed in CI.

MatchIt does not break ties by (distance, row order); which of several
equally close controls it takes depends on where they sit, among all
units sorted by score, relative to the treated unit
(``statspai/matching/_matchit_ties.py``). This fixture is independent of
the one the rule was derived on (``test_match_ties_parity.py``) and adds
a score estimated from covariates, calipers, the three ``m.order`` values
and ``ratio = 2``.

The matching runs on MatchIt's own scores (``pscore=``, written at 17
significant digits): R's ``glm`` can give two units with identical
covariates scores one ulp apart (it does on LaLonde, see
``tests/orig_parity/04_lalonde_original.R``), and these tests pin the
matching rule, not the score estimate. Every configuration must
reproduce MatchIt's match sets row by row and its ATT to 1e-10
(summation order only).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"

CONFIGS = {
    "replace": dict(replace=True),
    "largest": dict(replace=False, m_order="largest"),
    "smallest": dict(replace=False, m_order="smallest"),
    "data": dict(replace=False, m_order="data"),
    "caliper": dict(replace=False, m_order="largest", caliper=0.05),
    "caliper_replace": dict(replace=True, caliper=0.05),
    "ratio2": dict(replace=False, m_order="largest", n_matches=2, ratio_order="rounds"),
    "ratio2_replace": dict(replace=True, n_matches=2),
}


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "matchit_ties_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data(ref):
    df = pd.read_csv(FIX / "matchit_ties.csv")
    df["ps_matchit"] = np.array([float(v) for v in ref["distance"]])
    return df


def _fit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.match(df, y="y", treat="d", covariates=["a", "b", "c"], **kw)


def _match_sets(result) -> dict:
    """treated row -> sorted control rows, 1-based like R row names."""
    md = result.matched_data
    row_of_id = dict(zip(md["_id"].to_numpy(), md.index.to_numpy() + 1))
    cols = [c for c in md.columns if c.startswith("_n") and c[2:].isdigit()]
    out = {}
    for i, row in md.loc[md["_treated"] == 1, cols].iterrows():
        ids = [v for v in row.to_numpy(dtype=float) if np.isfinite(v)]
        if ids:
            out[int(i) + 1] = sorted(int(row_of_id[v]) for v in ids)
    return out


def _as_list(v):
    return [v] if isinstance(v, int) else list(v)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_matchit_tie_rule_reproduces_matchit(data, ref, name):
    res = _fit(data, ties="matchit", pscore="ps_matchit", **CONFIGS[name])
    r = ref[name]
    expected = {
        int(t): sorted(_as_list(c))
        for t, c in zip(r["treated_row"], r["control_rows"])
        if _as_list(c)
    }
    assert _match_sets(res) == expected
    assert res.model_info["n_matched_treated"] == r["n_matched"]
    assert abs(res.estimate - r["att"]) < 1e-10


def test_the_other_tie_rules_are_not_matchits(data, ref):
    """The default rules differ from MatchIt's here, so the fixture really
    exercises the tie rule (else the parity above proves nothing)."""
    for ties in ("first", "all"):
        res = _fit(data, ties=ties, pscore="ps_matchit", replace=True)
        assert abs(res.estimate - ref["replace"]["att"]) > 1e-3


def test_without_ties_the_three_rules_agree():
    """Continuous covariates leave no exact ties: every rule takes the
    unique nearest control, so the estimates are identical."""
    rng = np.random.default_rng(7)
    n = 400
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.5 * x1 - 0.4 * x2)))).astype(int)
    df = pd.DataFrame({"y": x1 + d + rng.normal(size=n), "d": d, "x1": x1, "x2": x2})
    est = {}
    for ties in ("all", "first", "matchit"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est[ties] = sp.match(
                df, y="y", treat="d", covariates=["x1", "x2"], ties=ties
            ).estimate
    assert est["matchit"] == est["first"] == est["all"]


@pytest.mark.parametrize(
    "kw",
    [dict(estimand="ATE"), dict(distance="mahalanobis"), dict(exact=["c"])],
)
def test_matchit_ties_refused_outside_matchits_search(data, kw):
    with pytest.raises(sp.MethodIncompatibility, match="ties='matchit'"):
        sp.match(data, y="y", treat="d", covariates=["a", "b"], ties="matchit", **kw)
