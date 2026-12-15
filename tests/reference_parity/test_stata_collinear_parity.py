"""``sp.regress(collinear="stata")`` omits the columns Stata ``regress`` omits.

Reference: Stata 18 MP, ``_generate_stata_collinear.do`` on
``stata_collinear_data.csv``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._collinear import stata_omissions

FIX = Path(__file__).resolve().parent / "_fixtures"
DATA = pd.read_csv(FIX / "stata_collinear_data.csv")
REF = pd.read_csv(FIX / "stata_collinear.csv", sep=";", keep_default_na=False)
DUMMIES = {"g0", "g1", "g2", "g3"}

pytestmark = pytest.mark.filterwarnings("ignore:regress. note")


def _fit(row, collinear):
    kw = {}
    if "aw=w" in row.options:
        kw["weights"] = "w"
    if "cluster" in row.options:
        kw["cluster"] = "c"
    const = "0 + " if "noconstant" in row.options else ""
    formula = f"y ~ {const}d + " + " + ".join(row.design.split())
    return sp.regress(formula, DATA, collinear=collinear, **kw)


@pytest.mark.parametrize("i", range(len(REF)))
def test_same_columns_coefficient_and_se(i):
    row = REF.iloc[i]
    fit = _fit(row, "stata")
    ours = {o["variable"] for o in fit.model_info.get("omitted", [])}
    stata = set(row.omitted.split())
    if DUMMIES & set(row.design.split()):
        # one dummy goes; two dummies end with the same amount left, a tie
        # that Stata settles by rounding
        assert len(ours & DUMMIES) == len(stata & DUMMIES) == 1
        ours, stata = ours - DUMMIES, stata - DUMMIES
    assert ours == stata
    # 1e-9: the same least-squares problem after the same omissions; with
    # near_in kept (4e-9 of the variation left) both programs lose digits
    tol = 1e-6 if "near_in" in row.design else 1e-9
    np.testing.assert_allclose(fit.params["d"], row.b, rtol=tol)
    np.testing.assert_allclose(fit.std_errors["d"], row.se, rtol=tol)


def test_the_default_drops_the_later_member_and_keeps_the_fit():
    row = REF.iloc[0]
    default, stata = _fit(row, "omit"), _fit(row, "stata")
    assert [o["variable"] for o in default.model_info["omitted"]] == ["s1"]
    assert "s1" in stata.params.index  # the largest column is taken first
    # exact dependence: the same column space, hence the same fit
    np.testing.assert_allclose(
        default.fitted_values(), stata.fitted_values(), atol=1e-11
    )
    np.testing.assert_allclose(default.params["d"], stata.params["d"], rtol=1e-11)


def test_a_constant_and_a_zero_column_go():
    X = np.column_stack([np.ones(5), np.full(5, 3.0), np.zeros(5), np.arange(5.0)])
    gone = stata_omissions(X, ["Intercept", "three", "zero", "t"])
    assert [j for j, _ in gone] == [1, 2]


def test_a_full_rank_design_is_left_alone():
    a = sp.regress("y ~ d + x1 + x2", DATA)
    b = sp.regress("y ~ d + x1 + x2", DATA, collinear="stata")
    pd.testing.assert_series_equal(a.params, b.params)
    assert not b.model_info.get("omitted")


def test_unknown_value_is_refused():
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="stata"):
        sp.regress("y ~ d", DATA, collinear="first")
