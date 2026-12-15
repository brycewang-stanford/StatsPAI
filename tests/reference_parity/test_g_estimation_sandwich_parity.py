"""``sp.g_estimation(se_method='sandwich')`` against R geex and drgee."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "g_estimation_sandwich_R.json").read_text(encoding="utf-8"))
STAGES = dict(
    treatments=["a1", "a2"],
    covariates_by_stage=[["x1"], ["x1", "a1", "x2"]],
    se_method="sandwich",
)


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "g_estimation_sandwich_data.csv")


def test_two_stages_with_effect_modifiers(df):
    res = sp.g_estimation(df, "y", effect_modifiers=[["x1"], ["x2"]], **STAGES)
    ref = REF["modified"]
    coef = [v for s in res.model_info["blip_coefficients"] for v in s.values()]
    se = [v for s in res.model_info["blip_se"] for v in s.values()]
    assert coef == pytest.approx(ref["coef"], rel=1e-9)
    # geex differentiates numerically (observed 2e-9)
    assert se == pytest.approx(ref["se"], rel=1e-7)


def test_two_stages_constant_blips(df):
    res = sp.g_estimation(df, "y", **STAGES)
    ref = REF["constant"]
    assert res.detail["blip_estimate"].tolist() == pytest.approx(ref["coef"], rel=1e-9)
    assert res.detail["se"].tolist() == pytest.approx(ref["se"], rel=1e-7)
    assert res.se == pytest.approx(ref["se_total"], rel=1e-7)


def test_one_stage_is_drgee(df):
    res = sp.g_estimation(df, "y", ["a2"], [["x1", "a1", "x2"]], se_method="sandwich")
    n = len(df)
    assert res.estimate == pytest.approx(REF["drgee"]["coef"], rel=1e-9)
    assert res.se * np.sqrt(n / (n - 1)) == pytest.approx(REF["drgee"]["se"], rel=1e-7)
