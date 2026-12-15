"""Weights that add up to ``n_matches``: the default rule and SSC ``nnmatch``."""

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "nnmatch_weight_rounding_data.csv")
REF = pd.read_csv(FIX / "nnmatch_weight_rounding_Stata.csv")
KW = dict(
    y="y",
    treat="d",
    covariates=["x1", "x2"],
    method="nnmatch",
    estimand="ATT",
    metric="ivariance",
    weights="w",
    se_type="sample",
)


@pytest.mark.parametrize("row", REF.to_dict("records"))
def test_dtol_zero_is_nnmatch_ado(row):
    h = int(row["robust"])
    vce = dict(vce="robust", vce_nn=h) if h else dict(vce="iid")
    res = sp.match(DATA, n_matches=int(row["m"]), dtol=0, **vce, **KW)
    # 1e-7: the ado stores the weights in single precision
    assert res.estimate == pytest.approx(row["estimate"], rel=1e-7)
    assert res.se == pytest.approx(row["se"], rel=1e-7)


@pytest.mark.parametrize("m", [1, 2])
def test_default_adds_decimals_correctly(m):
    # ten times the weights are whole numbers, which add up without rounding
    tenfold = DATA.assign(w=(10 * DATA["w"]).round())
    res = sp.match(DATA, n_matches=m, vce="iid", **KW)
    exact = sp.match(tenfold, n_matches=10 * m, vce="iid", **KW)
    assert res.estimate == pytest.approx(exact.estimate, rel=1e-12)
    ado = REF.loc[(REF["m"] == m) & (REF["robust"] == 0), "estimate"].iloc[0]
    assert abs(res.estimate - ado) > 1e-4
