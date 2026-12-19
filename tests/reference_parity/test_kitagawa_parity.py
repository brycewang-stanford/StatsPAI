"""``sp.kitagawa_test``: the statistic against R ``ivcheck::iv_kitagawa``.

Data: ``_fixtures/kitagawa_data.csv`` (three samples of 900 with an outcome
on the integers 1..40, written by ``_generate_kitagawa_data.py``).
Reference: ``_fixtures/kitagawa_R.json`` from ``_generate_kitagawa_R.R``
(ivcheck 0.1.3, CRAN, MIT).

What is compared. The statistic is a deterministic function of the sample
and the grid: the largest violation, over the two treatment arms and the
intervals with end points on the grid, of the nesting inequalities, divided
by its standard-error estimate (bounded below by ``xi``) and scaled by
``sqrt(n1 n0 / n)``. ivcheck takes every distinct outcome as its grid when
there are at most 50, and ``n_grid=40`` gives the same 40 integers here, so
the two programs evaluate the same maximum: 1e-12 relative (observed 1e-16;
the quantities are ratios of counts).

``weighting="unweighted"`` reports the violation itself, a difference of
two probabilities. ivcheck multiplies it by ``sqrt(n1 n0 / n)`` and again by
``sqrt(n)``; its number is rebuilt from ours with those two factors.

What is not compared: the p-value. ivcheck draws a multiplier bootstrap
around each arm's own distribution, ``sp.kitagawa_test`` resamples from the
pooled sample; the two are different random procedures (on these samples
they give 0.010 / 0.020 and 0.089 / 0.118 with 999 and 499 draws).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
SAMPLES = ["valid", "exclusion", "interior"]


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "kitagawa_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "kitagawa_data.csv")


def _run(df, **kw):
    kw = {"n_boot": 19, "n_grid": 40, "seed": 1, **kw}
    return sp.kitagawa_test(df, y="y", treatment="d", instrument="z", **kw)


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("xi", [0.05, 0.10, 0.15, 0.30])
def test_variance_weighted_statistic_matches_ivcheck(ref, data, sample, xi):
    df = data[data["sample"] == sample]
    want = ref[sample][f"variance_xi{int(round(100 * xi)):03d}"]["statistic"]
    got = _run(df, weighting="variance", xi=xi)
    assert got.weighting == "variance"
    assert got.statistic == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("sample", SAMPLES)
def test_unweighted_statistic_is_ivchecks_up_to_its_scaling(ref, data, sample):
    df = data[data["sample"] == sample]
    r = ref[sample]
    n, n1 = r["n"], r["n_z1"]
    got = _run(df)
    assert got.statistic == max(got.max_violation_treated, got.max_violation_untreated)
    rebuilt = got.statistic * np.sqrt(n1 * (n - n1) / n) * np.sqrt(n)
    assert rebuilt == pytest.approx(r["unweighted"]["statistic"], rel=1e-12)


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("weighting", ["unweighted", "variance"])
def test_recoding_the_instrument_changes_nothing(ref, data, sample, weighting):
    """An instrument that lowers take-up is as valid as one that raises it."""
    df = data[data["sample"] == sample]
    flipped = df.assign(z=1 - df["z"])
    a = _run(df, weighting=weighting, n_boot=99)
    b = _run(flipped, weighting=weighting, n_boot=99)
    assert b.first_stage == pytest.approx(-a.first_stage, rel=1e-12)
    assert b.statistic == a.statistic
    assert b.p_value == a.p_value
    assert (
        ref[sample]["flipped_variance_xi010"]["statistic"]
        == ref[sample]["variance_xi010"]["statistic"]
    )


def test_violation_inside_the_support_is_found(ref, data):
    """In ``interior`` no half-line (-inf, y] shows a violation; the
    intervals do, where ivcheck finds it."""
    df = data[data["sample"] == "interior"]
    y, d, z = (df[c].to_numpy() for c in ("y", "d", "z"))
    half_lines = [
        np.mean((y[z == 0] <= g) & (d[z == 0] == 1))
        - np.mean((y[z == 1] <= g) & (d[z == 1] == 1))
        for g in range(1, 41)
    ]
    assert max(half_lines) <= 0
    r = ref["interior"]["variance_xi010"]
    assert r["direction"] == "d = 1"
    inside = (y > r["y_lower"]) & (y <= r["y_upper"]) & (d == 1)
    violation = inside[z == 0].mean() - inside[z == 1].mean()
    got = _run(df, n_boot=499)
    assert got.max_violation_untreated == 0
    assert got.max_violation_treated == pytest.approx(violation, rel=1e-12)
    assert got.p_value >= 1 / 500  # the +1 correction: never zero


def test_options_fail_loudly(data):
    df = data[data["sample"] == "valid"]
    with pytest.raises(MethodIncompatibility, match="weighting"):
        _run(df, weighting="sd")
    with pytest.raises(MethodIncompatibility, match="xi"):
        _run(df, weighting="variance", xi=0.0)
