"""``sp.blp_instruments`` against R ``hdm:::constructIV``.

Every column is a sum over products of the same market, so the two programs can
differ only by the order of the additions: 1e-12 relative, with an absolute floor
of the same size on the scale of the column for sums that cancel to zero.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = ["hp", "size", "air"]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "blp_instruments.csv")


@pytest.fixture(scope="module")
def ref():
    text = (FIX / "blp_instruments_R.json").read_text(encoding="utf-8")
    return json.loads(text)


def _same(got, want):
    want = np.asarray(want, dtype=float)
    atol = 1e-12 * max(1.0, np.abs(want).max())
    np.testing.assert_allclose(got.to_numpy(float), want, rtol=1e-12, atol=atol)


@pytest.mark.parametrize("name", ["count", *X])
def test_own_and_rival_sums_equal_hdm(data, ref, name):
    z = sp.blp_instruments(data, X, market_id="cdid", firm_id="firm")
    _same(z[f"own_{name}"], ref["firm"][f"sum.other.{name}"])
    _same(z[f"rival_{name}"], ref["firm"][f"sum.rival.{name}"])


@pytest.mark.parametrize("name", ["count", *X])
def test_nest_sums_equal_hdm_with_the_nest_as_the_firm(data, ref, name):
    z = sp.blp_instruments(data, X, market_id="cdid", firm_id="firm", nest="nest")
    _same(z[f"nest_{name}"], ref["nest"][f"sum.other.{name}"])


@pytest.mark.parametrize("name", ["count", *X])
def test_market_sums_equal_hdm_with_one_firm(data, ref, name):
    z = sp.blp_instruments(data, X, market_id="cdid")
    col = [c for c in z.columns if c.endswith(f"_{name}")]
    assert len(col) == 1
    _same(z[col[0]], ref["market"][f"sum.other.{name}"])
