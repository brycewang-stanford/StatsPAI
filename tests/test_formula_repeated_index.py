"""A formula on a frame whose index labels repeat (two files stacked).

The rows a formula keeps were looked up by label, so a repeated label returned
every row that shares it and the estimator stopped on a length mismatch.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core.utils import formula_to_columns


def _frame():
    rng = np.random.default_rng(4)
    n = 120
    x = rng.normal(size=n)
    g = np.tile(list("abc"), n // 3)
    t = np.exp(0.5 * x + 0.3 * (g == "b") + rng.gumbel(size=n))
    df = pd.DataFrame({"t": t, "x": x, "g": g, "d": 1})
    df.loc[[5, 77], "x"] = np.nan
    return df


def _stacked(df):
    out = df.copy()
    out.index = list(range(60)) * 2
    return out


def test_formula_to_columns_keeps_the_rows_by_position():
    df = _frame()
    want, _, names = formula_to_columns("t ~ x + C(g)", df)
    got, _, names2 = formula_to_columns("t ~ x + C(g)", _stacked(df))
    assert names == names2
    assert len(got) == 118
    np.testing.assert_array_equal(got[names].to_numpy(), want[names].to_numpy())
    np.testing.assert_array_equal(got["t"].to_numpy(), want["t"].to_numpy())


@pytest.mark.parametrize(
    "fit",
    [
        lambda d: sp.survreg("t ~ x + C(g)", data=d, event="d", dist="weibull"),
        lambda d: sp.tobit(d, formula="t ~ x + C(g)", ll=0.2),
        lambda d: sp.qreg(d, formula="t ~ x + C(g)", quantile=0.5),
    ],
    ids=["survreg", "tobit", "qreg"],
)
def test_estimators_do_not_depend_on_the_index(fit):
    df = _frame()
    a, b = fit(df), fit(_stacked(df))
    np.testing.assert_allclose(
        np.asarray(b.params, float), np.asarray(a.params, float), rtol=1e-12
    )
