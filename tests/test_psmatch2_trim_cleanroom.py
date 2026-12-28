"""``sp.psmatch2(trim=...)``: Stata's common support by the control density.

Reference numbers come from ``psmatch2`` under Stata 18 run as a black box.
The Stata command is in the comment above each case; the data are the ones
built in ``_design`` (``p`` held as a double), changed as the test shows.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _design(**scores: float) -> pd.DataFrame:
    """Units 1-5 are controls, 6-10 treated; ``u7=.5`` sets unit 7's score."""
    ids = np.arange(1, 11)
    df = pd.DataFrame(
        {
            "d": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            "p": [0.2, 0.35, 0.4, 0.55, 0.7, 0.3, 0.6, 0.6, 0.8, 0.85],
            "y": [1.25, 4.5, 2.75, 3.0, 5.25, 2.5, 1.75, 3.0, 6.25, 4.5],
        },
        index=ids,
    )
    for unit, value in scores.items():
        df.loc[int(unit[1:]), "p"] = value
    return df


def _fit(df: pd.DataFrame, trim: float, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.psmatch2(df, treat="d", pscore="p", outcome="y", trim=trim, **kw)


def _off(result) -> list:
    """Row labels that are off support (or outside the sample)."""
    flag = result.matched_data["_support"]
    return flag.index[flag != 1].tolist()


@pytest.mark.parametrize(
    "trim, off, att, se",
    [
        (0, [], -0.6000000000000001, 1.055343545960272),
        (20, [10], -0.5625, 1.215138880951474),
        # P = 5 * .4 = 2 is whole: the cutoff averages the 2nd and 3rd
        (40, [9, 10], -1.083333333333333, 0.8700255424092125),
        # the cutoff is the density of units 7 and 8, and "below" is strict
        (50, [9, 10], -1.083333333333333, 0.8700255424092125),
    ],
)
def test_flags_att_and_se_match_stata(trim, off, att, se):
    # psmatch2 d, pscore(p) outcome(y) trim(#)
    r = _fit(_design(), trim)
    assert _off(r) == off
    assert r.att == pytest.approx(att, rel=1e-12)
    assert r.result.se == pytest.approx(se, rel=1e-12)


def test_trim_without_replacement_matches_stata():
    # psmatch2 d, pscore(p) outcome(y) trim(50) noreplacement
    r = _fit(_design(), 50, replace=False)
    assert _off(r) == [9, 10]
    assert r.att == pytest.approx(-1.833333333333333, rel=1e-12)
    assert r.result.se == pytest.approx(0.754615428178118, rel=1e-12)


@pytest.mark.parametrize(
    "trim, off, att, se",
    [
        (0, [9, 10], -1.833333333333333, 0.754615428178118),
        # Left out of the percentile, the zeros would make 50 drop unit 8.
        (50, [9, 10], -1.833333333333333, 0.754615428178118),
        (60, [8, 9, 10], -1.625, 0.8385254915624212),
    ],
)
def test_zero_densities_are_off_support_and_count_in_the_percentile(trim, off, att, se):
    # replace p=.65 in 8; replace p=2 in 9; replace p=3 in 10
    # psmatch2 d, pscore(p) outcome(y) trim(#)
    r = _fit(_design(u8=0.65, u9=2.0, u10=3.0), trim)
    assert _off(r) == off
    assert r.att == pytest.approx(att, rel=1e-12)
    assert r.result.se == pytest.approx(se, rel=1e-12)


def test_densities_are_compared_in_double_precision():
    # replace p=.6+1e-9 in 7
    # psmatch2 d, pscore(p) outcome(y) trim(70)
    # Unit 7 is further from the controls than unit 8 by 1e-9 only.
    r = _fit(_design(u7=0.6 + 1e-9), 70)
    assert _off(r) == [7, 9, 10]
    assert r.att == pytest.approx(-1.0, rel=1e-8)


def test_missing_score_is_outside_the_percentile():
    # replace p=. in 6
    # psmatch2 d, pscore(p) outcome(y) trim(50)      (_support is . for 6)
    r = _fit(_design(u6=np.nan), 50)
    assert _off(r) == [6, 9, 10]
    assert r.att == pytest.approx(-0.625, rel=1e-12)


def test_constant_controls_have_no_density():
    # replace p=.4 if d==0; replace p=.4 in 6
    # psmatch2 d, pscore(p) outcome(y) trim(20)
    # Stata: _support = 0 for every treated unit, r(att) missing.
    df = _design(u6=0.4)
    df.loc[df["d"] == 0, "p"] = 0.4
    with pytest.raises(sp.DataInsufficient, match="no unit found a match"):
        _fit(df, 20)


def test_single_control_is_refused():
    # keep if d==1 | _n==1
    # psmatch2 d, pscore(p) outcome(y) trim(20)      -> r(2001)
    df = _design()
    df = df[(df["d"] == 1) | (df.index == 1)]
    with pytest.raises(sp.DataInsufficient, match="single unit"):
        _fit(df, 20)


def test_mirror_image_scores_are_treated_alike():
    # Controls symmetric about .5, treated in mirror pairs: the two units of
    # a pair have the same density, so they are both kept or both dropped.
    # (Stata compares the rounded values and can split a pair.)
    rng = np.random.default_rng(3)
    for _ in range(20):
        c, t = np.round(rng.uniform(0.05, 0.5, 6), 2), rng.permutation(46)[:5] / 100
        df = pd.DataFrame({"p": np.r_[c, 1 - c, t, 1 - t]})
        df["d"] = np.r_[np.zeros(12), np.ones(10)]
        df["y"] = np.arange(22.0)
        flag = _fit(df, 40).matched_data["_support"].to_numpy()[12:]
        np.testing.assert_array_equal(flag[:5], flag[5:])
        assert 0 < flag.sum() < 10
