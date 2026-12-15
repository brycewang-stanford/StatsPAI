"""``hurdle(count_model="nb1")`` and the margins hook of the count models."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

DATA = Path(__file__).parent / "reference_parity" / "_fixtures" / "b7_count_data.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def fits(df):
    d = df.assign(pos=(df["y"] > 0).astype(int))
    hurdle = sp.hurdle("y ~ x1 + x2", data=df, count_model="nb1", robust="nonrobust")
    logit = sp.logit("pos ~ x1 + x2", data=d)
    trunc = sp.tnbreg("y ~ x1 + x2", data=d[d["y"] > 0], dispersion="constant")
    return hurdle, logit, trunc


def test_hurdle_nb1_separates_into_logit_and_truncated_nb1(fits):
    """The hurdle likelihood factors, so both parts equal their own fit."""
    hurdle, logit, trunc = fits
    b, se = np.asarray(hurdle.params), np.asarray(hurdle.std_errors)
    part_b = np.r_[np.asarray(logit.params), np.asarray(trunc.params)]
    part_se = np.r_[np.asarray(logit.std_errors), np.asarray(trunc.std_errors)]
    # Two optimisers stop at the same maximum; 1e-7 leaves room for both.
    np.testing.assert_allclose(b, part_b, rtol=1e-7)
    np.testing.assert_allclose(se, part_se, rtol=1e-6)


def test_hurdle_nb1_probabilities_form_a_distribution(fits, df):
    hurdle, _, _ = fits
    k = np.arange(0, 400)
    pr = np.column_stack(
        [np.asarray(hurdle.predict(df.head(5), what=f"pr({j})")) for j in k]
    )
    mean = np.asarray(hurdle.predict(df.head(5)))
    np.testing.assert_allclose(pr.sum(axis=1), 1.0, rtol=1e-10)
    np.testing.assert_allclose(pr @ k, mean, rtol=1e-8)


@pytest.mark.parametrize("dist", ["nb1", "gpoisson"])
def test_margins_after_count_reg(df, dist):
    """dy/dx of exp(xb) is the mean of b * exp(xb)."""
    res = sp.count_reg("y ~ x1 + x2", data=df, dist=dist)
    table = sp.margins(res, data=df, variables=["x1"])
    b = res.params
    mu = np.exp(b["Intercept"] + b["x1"] * df["x1"] + b["x2"] * df["x2"])
    want = float((b["x1"] * mu).mean())
    assert float(table["dy/dx"].iloc[0]) == pytest.approx(want, rel=1e-8)
