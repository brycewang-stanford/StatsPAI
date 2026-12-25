"""``variance_divisor='frequency'`` against ``tebalance summarize`` after matching.

Reference: ``_fixtures/_generate_tebalance_match_Stata.do`` (Stata 18 MP), one to
four neighbours, ATE and ATET, on the propensity score and on the covariates.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = ["x1", "x2", "x3", "b"]
CASES = ["psm_atet3", "psm_ate2", "nn_atet1", "nn_ate4"]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "matching_balance_data.csv")


@pytest.fixture(scope="module")
def reference():
    out = {}
    raw = pd.read_csv(FIX / "tebalance_match_Stata.csv", dtype={"col": str})
    for case, rows in raw.groupby("case"):
        table = rows[rows["col"] != "w"].pivot(
            index="row", columns="col", values="value"
        )
        out[case] = table.to_numpy(), rows[rows["col"] == "w"]["value"].to_numpy()
    return out


@pytest.mark.parametrize("case", CASES)
def test_balance_diagnostics(data, reference, case):
    stata, w = reference[case]
    ours = sp.balance_diagnostics(
        data, "t", X, weights=w, variance_divisor="frequency"
    ).table
    ours = ours[["smd_raw", "smd_weighted", "variance_ratio_weighted"]]
    np.testing.assert_allclose(ours, stata[:, [0, 1, 3]], rtol=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_ps_balance(data, reference, case):
    stata, w = reference[case]
    ours = sp.ps_balance(data, "t", X, weights=w, variance_divisor="frequency").table
    ours = ours[["smd_raw", "smd_weighted", "variance_ratio_raw", "variance_ratio"]]
    np.testing.assert_allclose(ours, stata, rtol=1e-6)


@pytest.mark.parametrize("fn", [sp.balance_diagnostics, sp.ps_balance])
def test_the_scale_of_the_weights_matters(data, reference, fn):
    w = reference["psm_ate2"][1]
    one = fn(data, "t", X, weights=w, variance_divisor="frequency").table
    two = fn(data, "t", X, weights=2 * w, variance_divisor="frequency").table
    assert not np.allclose(one["smd_weighted"], two["smd_weighted"], rtol=1e-6)
    # a weight of one for every unit is the unweighted sample
    flat = fn(
        data, "t", X, weights=np.ones(len(data)), variance_divisor="frequency"
    ).table
    np.testing.assert_allclose(flat["smd_weighted"], flat["smd_raw"], rtol=1e-12)
