"""Which regressor ``sp.absorb_ols(collinear_tol=)`` omits, against ``reghdfe``.

Reference: SSC reghdfe 6.13.1, ``tolerance()`` from 1e-4 to 1e-10
(``_fixtures/_generate_opt27_panel_absorb.do``). A regressor goes when its sum of
squares within the fixed effects is at most ``min(1e-6, tol / 10)`` of its total.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FX / "opt27_panel_absorb_Stata.csv", skipinitialspace=True)


@pytest.fixture(scope="module")
def d():
    d = pd.read_csv(FX / "opt27_panel_absorb.csv")
    d = d[d.y.notna() & d.x1.notna() & ~d.firm.isin([998, 999])].copy()
    # reghdfe measures the total around zero, we around the mean: the same
    # number for a regressor with mean zero, as here
    d["g0"] -= d.g0.mean()
    d["e"] -= d.e.mean()
    return d


@pytest.mark.parametrize("row", range(len(REF)))
def test_collinearity_screen(d, row):
    ref = REF.iloc[row]
    fit = sp.absorb_ols(
        d.y.to_numpy(),
        np.column_stack([d.x1, d.g0 + ref["scale"] * d.e]),
        d[["firm", "year"]],
        tol=1e-12,
        collinear_tol=ref["tol"],
    )
    assert fit["omitted"] == ([1] if ref["b_q"] == 0 else [])
    # reghdfe's sweep at 1e-4 leaves the coefficient 1e-13 away
    np.testing.assert_allclose(fit["coef"][0], ref["b_x1"], rtol=1e-9)
    if ref["b_q"] != 0:
        # a regressor that is 1 - 1e-7 firm effect amplifies its rounding 1e3 times
        np.testing.assert_allclose(fit["coef"][1], ref["b_q"], rtol=1e-9)
