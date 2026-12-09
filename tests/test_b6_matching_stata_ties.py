"""Degenerate windows and collinear bias adjustment, against Stata 18.

Two Stata conventions that only show up in degenerate data:

* ``lpoly`` (and so ``psmatch2, llr``): a window holding one point repeated
  several times (a bootstrap resample) gives the local mean, not missing;
  a window with a single observation is missing at every degree.
* ``teffects nnmatch, biasadj()``: when the matched units make the
  bias-adjustment regression rank deficient, the covariate omitted is the
  one a pivoted sweep leaves over (an average of other covariates goes),
  not the later one in the list.

Every reference number below was produced by Stata 18 MP on the data the
test builds (exported with ``%.17g``, so Stata read identical doubles).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.matching._nnmatch_pivot import stata_pivot_order
from statspai.matching._stata_lpoly import lpoly_predict

RTOL = 1e-9


# ---------------------------------------------------------------------------
# lpoly degenerate windows
# ---------------------------------------------------------------------------

# Stata: input x y; lpoly y x, degree(d) bwidth(0.01) at(at) generate(s)
#        nograph; list printed with %20.15g (15 significant digits).
_X1 = [0.5, 0.5, 0.5, 0.3, 0.6, 0.605, 0.8, 0.8, 0.805, 0.807, 1.0]
_Y1 = [1, 2, 6, 5, 1, 3, 4, 4.5, 9, 1, 2]
_AT1 = [0.5, 0.51, 0.3, 0.6, 0.31, 0.8, 0.603, 0.49]
_NA = np.nan
_STATA1 = {
    0: [3, 3, _NA, 1.97435897435897, _NA, 4.66043613707165, 2.00506585612969, 3],
    1: [3, 3, _NA, 1, _NA, 4.85889253507661, 2.2, 3],
    2: [3, 3, _NA, 1, _NA, 4.25000000000001, 2.2, 3],
    3: [3, 3, _NA, 1, _NA, 4.25000000000001, 2.2, 3],
}
_X2 = [0.5, 0.5, 0.3, 0.31, 0.7, 0.7, 0.70001]
_Y2 = [1, 2, 5, 7, 2, 4, 10]
_AT2 = [0.5, 0.52, 0.3, 0.7]
_STATA2 = {
    0: [1.5, 1.5, 5.88888888888889, 5.3333330222222],
    1: [1.5, 1.5, 5, 3],
    2: [1.5, 1.5, 5, 3],
}


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_lpoly_tied_windows_match_stata(degree):
    got = lpoly_predict(np.array(_X1), np.array(_Y1), np.array(_AT1), 0.01, degree)
    np.testing.assert_allclose(got, _STATA1[degree], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_lpoly_two_tied_rows_match_stata(degree):
    got = lpoly_predict(np.array(_X2), np.array(_Y2), np.array(_AT2), 0.01, degree)
    np.testing.assert_allclose(got, _STATA2[degree], rtol=1e-13, atol=1e-13)


def test_lpoly_single_observation_window_is_missing_at_degree_zero():
    # Stata reports missing where one observation is in the window, even for
    # the local mean (degree 0).
    got = lpoly_predict(
        np.array([0.3, 0.9]), np.array([5.0, 1.0]), np.array([0.3]), 0.01, degree=0
    )
    assert np.isnan(got[0])


def _llr_frame() -> pd.DataFrame:
    i = np.arange(50)
    j = np.arange(20)
    ctrl = pd.DataFrame({"p": 0.3 + 0.012 * i, "y": 10 + 5 * np.sin(i), "d": 0})
    trt = pd.DataFrame({"p": 0.31 + 0.028 * j, "y": 12 + 3 * np.cos(j), "d": 1})
    # a control repeated three times alone in the left tail (as in a
    # bootstrap resample), a treated unit next to it, and an isolated
    # single control / treated pair in the right tail
    tail = pd.DataFrame(
        {
            "p": [0.02, 0.02, 0.02, 0.03, 0.995, 0.985],
            "y": [20.0, 20.0, 20.0, 25.0, 7.0, 9.0],
            "d": [0, 0, 0, 1, 0, 1],
        }
    )
    return pd.concat([ctrl, trt, tail], ignore_index=True)


# Stata: psmatch2 d, outcome(y) pscore(p) llr bw(h); di r(att), r(seatt)
@pytest.mark.parametrize(
    "bw, att, seatt",
    [
        # window of the tail control holds its three copies only
        (0.06, 2.197774641564223, 1.1697238114000355),
        # also the right-tail control is alone: no counterfactual there
        (0.03, 1.9862897165600852, 1.1697238114000355),
    ],
)
def test_psmatch2_llr_repeated_control_matches_stata(bw, att, seatt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.psmatch2(
            _llr_frame(),
            treat="d",
            outcome="y",
            pscore="p",
            method="llr",
            bwidth=bw,
            llr_stata_compat=True,
        )
    assert r.att == pytest.approx(att, rel=RTOL)
    assert r.se == pytest.approx(seatt, rel=RTOL)


# ---------------------------------------------------------------------------
# teffects nnmatch, biasadj(): which collinear covariate is omitted
# ---------------------------------------------------------------------------


def _pivot_frame() -> pd.DataFrame:
    # 15 treated and 40 nearby controls share z; 30 far controls (z + 100)
    # are never matched. Among the nearby controls x3 = (4 x1 + 5 x2) / 9,
    # true only up to rounding, so the matched controls are rank deficient
    # while each arm as a whole is not.
    k = np.arange(85)
    t = (k < 15).astype(int)
    near = k < 55
    x1 = ((k * 7) % 20 + 1) / 4.0
    x2 = ((k * 11) % 25 + 1) / 5.0
    x3 = np.where(near & (t == 0), (4 * x1 + 5 * x2) / 9, np.cos(k) * 2.0)
    z = np.sin(1.3 * k) + np.where(near, 0.0, 100.0)
    y = 1 + 0.3 * x1 - 0.2 * x2 + 0.5 * x3 + z + np.cos(2.1 * k) + t
    return pd.DataFrame({"y": y, "t": t, "z": z, "x1": x1, "x2": x2, "x3": x3})


# Stata: teffects nnmatch (y z) (t), atet nneighbor(1) biasadj(<order>)
# gives the same number for every order: the average x3 is omitted.
_ATET = (-0.18831800099616172, 0.41561107306049144)


@pytest.mark.parametrize(
    "order", [["x3", "x2", "x1"], ["x1", "x2", "x3"], ["x2", "x3", "x1"]]
)
def test_nnmatch_biasadj_omits_like_stata(order):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sp.match(
            _pivot_frame(),
            y="y",
            treat="t",
            covariates=["z"],
            method="nnmatch",
            estimand="ATT",
            n_matches=1,
            bias_adjust=order,
        )
    assert float(r.params.iloc[0]) == pytest.approx(_ATET[0], rel=RTOL)
    assert float(r.std_errors.iloc[0]) == pytest.approx(_ATET[1], rel=RTOL)
    assert r.model_info["bias_adjust_omitted"] == {"controls": ["x3"]}
    assert any("x3 omitted because of collinearity" in str(w.message) for w in caught)


def test_nnmatch_biasadj_ate_matches_stata():
    # Stata: teffects nnmatch (y z) (t), ate nneighbor(2) biasadj(x3 x2 x1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.match(
            _pivot_frame(),
            y="y",
            treat="t",
            covariates=["z"],
            method="nnmatch",
            estimand="ATE",
            n_matches=2,
            bias_adjust=["x3", "x2", "x1"],
        )
    assert float(r.params.iloc[0]) == pytest.approx(-33.940989738205317, rel=RTOL)
    assert float(r.std_errors.iloc[0]) == pytest.approx(5.1743548336017726, rel=RTOL)


def test_pivot_order_puts_the_average_last():
    f = _pivot_frame()
    rows = (f.t == 0) & (f.z < 50)
    X = f.loc[rows, ["x3", "x1", "x2"]].to_numpy()
    order = stata_pivot_order(X, np.ones(len(X)))
    assert order[-1] == 0  # x3, the average of x1 and x2


def test_pivot_order_full_rank_keeps_every_column():
    f = _pivot_frame()
    X = f[["x1", "x2", "z"]].to_numpy()
    assert sorted(stata_pivot_order(X, np.ones(len(X)))) == [0, 1, 2]


def test_pivot_order_tie_keeps_the_first_listed():
    # a full set of indicators: once one is swept the other two leave the
    # same residual, so the earlier listed one is kept and the last goes
    cat = np.arange(30) % 3
    X = np.column_stack([cat == 0, cat == 1, cat == 2]).astype(float)
    assert stata_pivot_order(X, np.ones(30))[-1] == 2
