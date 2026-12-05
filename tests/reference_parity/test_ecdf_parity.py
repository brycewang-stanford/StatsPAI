"""sp.ecdf against R ``stats::ecdf`` and Stata ``cumul, equal``.

T1/T2 evidence: R ``e <- ecdf(c(3, 1, 2, 2, 5)); e(c(1, 2, 3, 5))`` gives
``0.2 0.6 0.8 1.0``; Stata 18 ``cumul v, generate(F) equal`` on the same
values, sorted by v, gives F = .2 .6 .6 .8 1.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def test_values_match_r_and_stata():
    out = sp.ecdf([3, 1, 2, 2, 5])
    assert out["value"].tolist() == [1.0, 2.0, 3.0, 5.0]
    assert out["freq"].tolist() == [1, 2, 1, 1]
    assert out["ecdf"].tolist() == pytest.approx([0.2, 0.6, 0.8, 1.0], rel=1e-15)


def test_missing_values_are_dropped():
    df = pd.DataFrame({"v": [3, 1, np.nan, 2, 2, 5]})
    out = sp.ecdf(df, "v")
    assert out.attrs["n"] == 5 and out.attrs["n_missing"] == 1
    assert out["ecdf"].iloc[-1] == 1.0


def test_dataframe_without_column_refused():
    with pytest.raises(MethodIncompatibility):
        sp.ecdf(pd.DataFrame({"v": [1.0, 2.0]}))
