"""``sp.anova`` type III with empty cells against Stata ``anova``.

Data and reference: ``_fixtures/_generate_parts_m1_anova_data.py`` and
``_generate_parts_m1_anova.do``. In the 3 x 2 x 3 layout no row has
``a = 3, b = 1`` or ``a = 1, b = 2, c = 3``. R's ``car::Anova(type = 3)``
stops with "there are aliased coefficients in the model".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
CASES = {
    "two": ("y ~ C(a) * C(b)", None),
    "three": ("y ~ C(a) * C(b) * C(c)", None),
    "ancova": ("y ~ C(a) * C(b) * C(c) + x", None),
    "slopes": ("y ~ C(a) * C(b) + x + C(b):x", None),
    "weighted": ("y ~ C(a) * C(b)", "w"),
    "onemargin": ("y ~ C(a):C(b) + C(b)", None),
    "other": ("y ~ C(a) * C(c) + C(b)", None),
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "parts_m1_anova.csv")


@pytest.fixture(scope="module")
def stata():
    t = pd.read_csv(FIX / "parts_m1_anova_Stata.csv", na_values=".")
    return dict(zip(t["key"].str.strip(), t["value"]))


@pytest.mark.parametrize("key", list(CASES))
def test_empty_cells_match_stata(data, stata, key):
    formula, weights = CASES[key]
    table = sp.anova(formula, data=data, weights=weights)
    terms = table.index[:-1]
    assert f"{key}.ss_{len(terms) + 1}" not in stata
    for k, term in enumerate(terms, start=1):
        assert table.loc[term, "df"] == stata[f"{key}.df_{k}"] > 0
        assert table.loc[term, "sum_sq"] == pytest.approx(
            stata[f"{key}.ss_{k}"], rel=1e-9
        )
        assert table.loc[term, "F"] == pytest.approx(stata[f"{key}.F_{k}"], rel=1e-9)
    assert table.loc["Residual", "sum_sq"] == pytest.approx(
        stata[f"{key}.rss"], rel=1e-9
    )
    assert table.loc["Residual", "df"] == stata[f"{key}.df_r"]


def test_direct_hypotheses_equal_the_sum_coded_drop_with_every_cell_observed():
    """With all cells filled the two constructions are the same test."""
    from patsy import EvalEnvironment, ModelDesc

    from statspai.regression._anova_type3 import full_dummy_blocks, type3_sums

    g = np.random.default_rng(1)
    n = 200
    d = pd.DataFrame({"a": g.integers(0, 3, n), "b": g.integers(0, 4, n)})
    d["x"] = 1e4 * g.normal(size=n)
    d["y"] = d.a - d.b * (d.a == 1) + 1e-4 * d.x + g.normal(size=n)
    formula = "y ~ C(a) * C(b) + x + C(a):x"
    table = sp.anova(formula, data=d)
    terms = ModelDesc.from_formula(formula).rhs_termlist
    blocks, cats, nums = full_dummy_blocks(terms, d, EvalEnvironment([{}]))
    direct = type3_sums(blocks, cats, nums, d["y"].to_numpy())
    for term, (ss, df) in zip(terms, direct):
        if term.factors:
            assert df == table.loc[term.name(), "df"]
            assert ss == pytest.approx(table.loc[term.name(), "sum_sq"], rel=1e-8)


def test_row_labels_and_missing_rows_do_not_matter(data, stata):
    d = data.copy()
    d.loc[d.index[0], "y"] = np.nan
    want = sp.anova("y ~ C(a) * C(b)", data=d.iloc[1:].reset_index(drop=True))
    d.index = np.zeros(len(d), dtype=int)
    got = sp.anova("y ~ C(a) * C(b)", data=d)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=1e-12)
