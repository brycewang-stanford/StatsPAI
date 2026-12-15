"""Davidson-MacKinnon test of some endogenous regressors after sp.xtivreg.

Reference: SSC ``dmexogxt`` (Stata 18), run as a black box by
``_fixtures/_generate_dmexogxt_stata.do``.
"""

import pathlib

import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = pathlib.Path(__file__).parent / "_fixtures"


def _fit(sample):
    d = pd.read_csv(FIX / "panel_ec_data.csv")
    d["lx3"] = d.groupby("id")["x3"].shift()
    if sample == "keep":
        d = d[d["keep"] == 1]
    return sp.xtivreg(
        d,
        "y1",
        ["x1", "x2"],
        endog=["y2", "y"],
        instruments=["x3", "x4", "w", "lx3"],
        id="id",
        method="fe",
    )


@pytest.mark.parametrize("sample", ["all", "keep"])
def test_subset_and_joint_tests(sample):
    fit = _fit(sample)
    text = (FIX / "dmexogxt_stata.txt").read_text(encoding="utf-8")
    rows = [line.split() for line in text.splitlines() if line.startswith(sample)]
    assert len(rows) == 3
    for _, names, stat, df, df_r, p in rows:
        tested = names.split("+")
        out = sp.estat(fit, "endogenous", variables=tested, print_results=False)
        assert out["tested"] == tested
        assert out["statistic"] == pytest.approx(float(stat), rel=1e-9)
        assert out["pvalue"] == pytest.approx(float(p), rel=1e-7)
        assert out["df"] == (int(df) if df_r == "." else (int(df), int(df_r)))


def test_unknown_variable_is_refused():
    with pytest.raises(MethodIncompatibility, match="not among the endogenous"):
        sp.estat(_fit("all"), "endogenous", variables=["x1"], print_results=False)
