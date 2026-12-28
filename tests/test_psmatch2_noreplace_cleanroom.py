"""``sp.psmatch2(replace=False)``: Stata's ``noreplacement`` rule.

Reference numbers come from ``psmatch2`` 4.0.12 under Stata 18 run as a
black box (do-files in the comments). The property test checks the fast
search in ``_psmatch2_noreplace`` against a direct reading of the rule.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.matching._psmatch2_noreplace import _sweep, psmatch2_noreplace


def _fit(df: pd.DataFrame, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.psmatch2(df, treat="d", pscore="p", outcome="y", replace=False, **kw)


def _cursor_design() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "d": [0, 0, 0, 1, 1, 1],
            "p": [0.125, 0.3125, 0.6875, 0.25, 0.34375, 0.71875],
            "y": [1.0, 2.0, 4.0, 3.0, 7.0, 6.0],
        }
    )


def test_cursor_skips_a_closer_control_behind_it():
    # psmatch2 d, pscore(p) outcome(y) noreplacement
    # The unit at .34375 takes .6875 although .125 is free and closer:
    # it searches only from the control matched last (.3125) onwards.
    r = _fit(_cursor_design())
    n1 = r.matched_data["_n1"].to_numpy()
    assert n1[3:].tolist() == [2.0, 3.0, 1.0]
    assert r.att == pytest.approx(2.9999999999999996, rel=1e-12)
    assert r.result.se == pytest.approx(1.4907119849998598, rel=1e-12)


def test_descending_sweep_pairs():
    # psmatch2 d, pscore(p) outcome(y) noreplacement descending
    r = _fit(_cursor_design(), descending=True)
    assert r.matched_data["_n1"].to_numpy()[3:].tolist() == [1.0, 2.0, 3.0]
    assert r.result.se == pytest.approx(1.4907119849998598, rel=1e-12)


def test_caliper_equal_to_the_distance_is_no_match():
    # psmatch2 d, pscore(p) outcome(y) noreplacement caliper(0.25)
    p = np.array([0.5, 0.875, 0.25, 0.625])
    out = psmatch2_noreplace(
        p,
        np.array([0, 0, 1, 1]),
        np.array([1.0, 2.0, 5.0, 7.0]),
        support=np.ones(4, bool),
        caliper=0.25,
    )
    assert out["support"].tolist() == [True, True, False, True]
    assert out["n1"][3] == 1.0
    assert out["att"] == 6.0
    # caliper(0.2500001): both pairs at distance .25
    wide = psmatch2_noreplace(
        p,
        np.array([0, 0, 1, 1]),
        np.array([1.0, 2.0, 5.0, 7.0]),
        support=np.ones(4, bool),
        caliper=0.2500001,
    )
    assert wide["n1"][2:].tolist() == [1.0, 2.0]


def _rule(ps: np.ndarray, n0: int, caliper: float) -> np.ndarray:
    """The documented rule, one linear scan per treated unit."""
    c, t = ps[:n0], ps[n0:]
    taken = np.zeros(n0, bool)
    out = np.full(t.size, -1, dtype=np.int64)
    cursor = 0
    for i, p in enumerate(t):
        ahead = [j for j in range(cursor, n0) if not taken[j]]
        line = (
            ahead if ahead else [j for j in range(cursor - 1, -1, -1) if not taken[j]]
        )
        best, dist = -1, np.inf
        for j in line:
            d = abs(c[j] - p)
            if d < dist:
                best, dist = j, d
        if best >= 0 and dist < caliper:
            taken[best] = True
            out[i] = best
            cursor = best
    return out


@pytest.mark.parametrize("seed", range(4))
def test_fast_search_follows_the_rule(seed):
    rng = np.random.default_rng(seed)
    for it in range(300):
        n0, n1 = (int(v) for v in rng.integers(0, 25, size=2))
        ps = rng.uniform(size=n0 + n1)
        if it % 3:
            ps = np.round(ps, it % 3)  # many tied scores
        if it % 5 == 0 and n0:
            ps[rng.integers(0, n0)] = np.nan  # a missing control score
        desc = bool(it % 2)
        c, t = ps[:n0], ps[n0:]
        c = c[np.argsort(-c if desc else c, kind="stable")]
        t = t[np.argsort(-t if desc else t, kind="stable")]
        lined = np.r_[c, t]
        cal = [np.inf, 0.1, 0.25][it % 3]
        np.testing.assert_array_equal(_sweep(lined, n0, cal), _rule(lined, n0, cal))
