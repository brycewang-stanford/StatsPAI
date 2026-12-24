"""Comparison units with a propensity score near zero, against R DRDID.

``sp.drdid`` and ``sp.callaway_santanna`` used to raise every score to at
least 1e-6. Far-away comparison units then got a weight they should not have:
on the LaLonde / CPS data the ATT moved by up to 1.2e-4 (relative) against R
and Stata ``drdid``. Scores are now capped from above only, as DRDID does.

Fixture: ``_fixtures/_generate_drdid_far_controls_R.R``.
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).resolve().parent / "_fixtures"
R = json.loads((FIX / "drdid_far_controls_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def panel():
    wide = pd.read_csv(FIX / "drdid_far_controls.csv")
    long = wide.melt(["id", "d", "x1", "x2"], ["y0", "y1"], "t", "y")
    long["t"] = 1 + (long["t"] == "y1").astype(int)
    long["g"] = 2 * long["d"]
    return long


def test_most_comparison_units_are_far_away():
    assert R["share_below"] > 0.5


@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("dr", dict(method="trad")),
        ("dr_imp", dict(method="imp")),
        ("ipw", dict(est_method="ipw")),
        ("ipw_abadie", dict(est_method="ipw", normalized=False)),
    ],
)
def test_drdid(panel, key, kwargs):
    r = sp.drdid(panel, "y", "d", "t", id="id", covariates=["x1", "x2"], **kwargs)
    assert r.estimate == pytest.approx(R[key]["att"], rel=1e-7)
    assert r.se == pytest.approx(R[key]["se"], rel=1e-6)


@pytest.mark.parametrize("key, estimator", [("dr", "dr"), ("ipw", "ipw")])
def test_callaway_santanna(panel, key, estimator):
    r = sp.callaway_santanna(
        panel, y="y", g="g", t="t", i="id", x=["x1", "x2"], estimator=estimator
    )
    row = r.detail.iloc[0]
    assert row["att"] == pytest.approx(R[key]["att"], rel=1e-7)
    assert row["se"] == pytest.approx(R[key]["se"], rel=1e-6)
