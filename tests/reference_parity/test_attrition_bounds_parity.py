"""``sp.attrition_bounds`` against R experiment::ATEbounds and attrition."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "attrition_bounds_R.json").read_text(encoding="utf-8"))
LIMITS = dict(y_lower=0, y_upper=1.2)


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "attrition_bounds_data.csv")


@pytest.mark.parametrize(
    "key, kw",
    [("ate", LIMITS), ("ate_10", {**LIMITS, "alpha": 0.1}), ("ate_default", {})],
)
def test_bonferroni_intervals_are_atebounds(df, key, kw):
    res = sp.attrition_bounds(
        df, "y1", "z", method="manski", ci_method="bonferroni", **kw
    )
    ref = REF[key]
    ours = [res["lower_bound"], res["upper_bound"], res["ci_lower"], res["ci_upper"]]
    assert ours == pytest.approx(ref["bounds"] + ref["ci"], rel=1e-9)


@pytest.mark.parametrize(
    "key, kw", [("ds", {}), ("ds_10", {"alpha": 0.1}), ("ds_strata", {"strata": "s"})]
)
def test_double_sampling_is_estimator_ds(df, key, kw):
    res = sp.attrition_bounds(
        df,
        "y",
        "z",
        observed="r1",
        attempted="at",
        followup="r2",
        method="double_sampling",
        **LIMITS,
        **kw,
    )
    names = ["lower_bound", "upper_bound", "se_lower", "se_upper"]
    assert [res[k] for k in names] == pytest.approx(REF[key][:4], rel=1e-10)
    # the Imbens-Manski critical value is a root on both sides
    assert [res["ci_lower"], res["ci_upper"]] == pytest.approx(REF[key][4:], rel=1e-9)


def test_extreme_value_bounds_are_estimator_ev(df):
    """estimator_ev builds the variance from the respondents' variance with
    ``n1 - 1``: ``se_method="mixture"``. The default takes the variance of the
    filled outcomes with ``n - 1``, 0.3 percent away here."""
    kw = dict(method="manski", **LIMITS)
    ref = REF["ev"]
    res = sp.attrition_bounds(df, "y1", "z", se_method="mixture", **kw)
    ours = ["lower_bound", "upper_bound", "se_lower", "se_upper"]
    assert [res[k] for k in ours] == pytest.approx(ref[:4], rel=1e-10)
    # the Imbens-Manski critical value is a root on both sides
    assert [res["ci_lower"], res["ci_upper"]] == pytest.approx(ref[4:], rel=1e-9)
    other = sp.attrition_bounds(df, "y1", "z", **kw)
    assert other["se_lower"] > res["se_lower"]


def test_mixture_errors_are_for_the_extreme_value_bounds_only(df):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="se_method"):
        sp.attrition_bounds(df, "y1", "z", se_method="mixture")
