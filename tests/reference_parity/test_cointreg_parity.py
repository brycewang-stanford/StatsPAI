"""sp.cointreg against Stata (st0272 ``cointreg``, official ``newey``) and R
cointReg on the same CSV bytes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "cointreg_data.csv")
STATA = pd.read_csv(FIX / "cointreg_stata.csv", sep=";", na_values=".")
R = json.loads((FIX / "model_tools_R.json").read_text(encoding="utf-8"))["cointreg"]
TERM = {"x1": "x1", "x2": "x2", "_cons": "Intercept", "linear": "trend"}
B5 = " kernel(bartlett) bwidth(5)"
CASES = {
    "est(fmols)" + B5: dict(bandwidth=5),
    "est(fmols)"
    + B5
    + " eqtrend(1) nodivn": dict(bandwidth=5, trend="ct", df_adjust=False),
    "est(fmols)" + B5 + " nodivn": dict(bandwidth=5, df_adjust=False),
    "est(fmols)"
    + B5
    + " eqtrend(0) xtrend(1) nodivn": dict(bandwidth=5, x_trend="ct", df_adjust=False),
    "est(fmols) kernel(qs) bmeth(andrews) nodivn": dict(
        kernel="qs", bandwidth="andrews", df_adjust=False
    ),
    "est(fmols) bmeth(nwfixed) nodivn": dict(bandwidth="nwfixed", df_adjust=False),
    "est(fmols)" + B5 + " nocons nodivn": dict(bandwidth=5, trend="n", df_adjust=False),
    "est(ccr)" + B5 + " nodivn": dict(method="ccr", bandwidth=5, df_adjust=False),
    "est(ccr)" + B5: dict(method="ccr", bandwidth=5),
    "est(ccr)"
    + B5
    + " eqtrend(1) nodivn": dict(
        method="ccr", bandwidth=5, trend="ct", df_adjust=False
    ),
    # the command's dlead() counts the lags and dlag() the leads
    "est(dols) dlead(2) dlag(1)"
    + B5: dict(method="dols", leads=1, lags=2, bandwidth=5, df_adjust=True),
}


@pytest.mark.parametrize("case", list(CASES))
def test_cointreg_equals_stata(case):
    ref = STATA[STATA.case == case]
    m = sp.cointreg(DATA, "y", ["x1", "x2"], **CASES[case])
    names = [TERM[t] for t in ref.term]
    assert set(names) == set(m.params.index)
    # the ado file keeps its results in single precision: 1e-7, not less
    np.testing.assert_allclose(m.params[names], ref.b, rtol=2e-7)
    np.testing.assert_allclose(m.std_errors[names], ref.se, rtol=2e-7)


def test_dols_without_df_adjustment():
    """With nodivn the Stata command forgets to divide the long-run variance
    of dynamic OLS by the number of rows: its standard errors are sqrt(156)
    = 12.5 times too large. R gives ours (next test but one)."""
    ref = STATA[STATA.case == "est(dols) dlead(2) dlag(1)" + B5 + " nodivn"]
    m = sp.cointreg(
        DATA,
        "y",
        ["x1", "x2"],
        method="dols",
        leads=1,
        lags=2,
        bandwidth=5,
        df_adjust=False,
    )
    names = [TERM[t] for t in ref.term]
    assert m.data_info["n_obs"] == 156
    np.testing.assert_allclose(
        m.std_errors[names] * np.sqrt(156), ref.se.to_numpy(), rtol=2e-7
    )


def test_dols_hac_equals_stata_newey():
    ref = STATA[STATA.case == "newey"]
    m = sp.cointreg(
        DATA, "y", ["x1", "x2"], method="dols", leads=1, lags=2, vce="hac", bandwidth=5
    )
    names = [TERM[t] for t in ref.term]
    np.testing.assert_allclose(m.params[names], ref.b, rtol=1e-10)
    np.testing.assert_allclose(m.std_errors[names], ref.se, rtol=1e-10)


def test_dols_equals_r_cointreg():
    m = sp.cointreg(
        DATA,
        "y",
        ["x1", "x2"],
        method="dols",
        leads=2,
        lags=1,
        bandwidth=5,
        df_adjust=False,
    )
    names = ["Intercept", "x1", "x2"]
    np.testing.assert_allclose(m.params[names], R["dols"]["theta"], rtol=1e-9)
    np.testing.assert_allclose(m.std_errors[names], R["dols"]["se"], rtol=1e-9)


@pytest.mark.parametrize(
    "case, kw",
    [
        ("fm", dict(bandwidth=5)),
        ("fm_trend", dict(bandwidth=5, trend="ct", x_trend="c")),
        ("fm_qs_andrews", dict(kernel="qs", bandwidth="andrews")),
    ],
)
def test_fmols_against_r_cointreg(case, kw):
    """Standard errors, long-run variance and bandwidth are the same. The
    coefficients differ by the sample size in the bias term alone: R
    multiplies the one-sided covariance by T where the sums run over T - 1
    rows. Putting T in reproduces R's coefficients."""
    ref = R[case]
    m = sp.cointreg(DATA, "y", ["x1", "x2"], first_step_sample="all", **kw)
    names = [c for c in ("Intercept", "trend", "x1", "x2") if c in m.params.index]
    np.testing.assert_allclose(m.std_errors[names], ref["se"], rtol=1e-8)
    assert m.long_run["lrse"] == pytest.approx(np.ravel(ref["lrse"])[0], rel=1e-9)
    assert m.long_run["bandwidth"] == pytest.approx(ref["bw"], rel=1e-9)
    T = len(DATA)
    d = [np.ones(T - 1)] + ([np.arange(2.0, T + 1)] if "trend" in names else [])
    W = np.column_stack(d + [DATA[["x1", "x2"]].to_numpy()[1:]])
    om, one = (np.asarray(m.long_run[k]) for k in ("omega", "one_sided"))
    lam = one[1:, 0] - one[1:, 1:] @ np.linalg.solve(om[1:, 1:], om[1:, 0])
    shift = np.linalg.solve(W.T @ W, np.r_[np.zeros(len(d)), lam])
    np.testing.assert_allclose(m.params[names] - shift, ref["theta"], rtol=1e-8)
