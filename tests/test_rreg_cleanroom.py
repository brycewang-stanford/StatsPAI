"""``sp.rreg`` against Stata 18 ``rreg``, plus an identity and edge cases.

The Stata numbers come from running the command as a black box on the data
below (Stata 18 MP, 2026-12-29)::

    clear
    set obs 24
    gen i = _n
    gen x1 = mod(7*i, 11)
    gen x2 = mod(i*i, 13)
    gen y = 20 + 3*x1 - 2*x2 + mod(37*i, 17) - 8
    replace y = 400 if i==5
    replace y = -90 if i==12
    replace x1 = 60 if i==20
    replace y = -900 if i==20     // or y = 25, see _data()

Everything is an integer, so both programs read the same numbers. The
iterations are a fixed sequence of least-squares fits, so the answers agree to
rounding: 1e-10 relative leaves room for other BLAS libraries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility

RTOL = 1e-10


def _data(y20: float = -900.0) -> pd.DataFrame:
    i = np.arange(1, 25)
    df = pd.DataFrame({"x1": (7 * i) % 11, "x2": (i * i) % 13}, index=i, dtype=float)
    df["y"] = 20 + 3 * df.x1 - 2 * df.x2 + (37 * i) % 17 - 8
    df.loc[5, "y"] = 400.0
    df.loc[12, "y"] = -90.0
    df.loc[20, ["x1", "y"]] = [60.0, y20]
    df["d"] = (i == 3).astype(float)
    return df


# options, b, se (x1, x2, _cons), e(F), e(rmse), sum of the weights
STATA = {
    # rreg y x1 x2, genwt(w)
    "default": (
        {},
        [2.2958345180470667, -2.1725455956194293, 24.151040458209081],
        [0.35462878564859052, 0.26589227759333872, 2.8639438648204405],
        (69.312120757925015, 5.1151063866365085, 20.478894459844781),
    ),
    # rreg y x1 x2, genwt(w) tune(5)
    "tune5": (
        {"biweight_c": 4.685 * 5 / 7},
        [2.2949602092565362, -2.1807106739661268, 24.199521109431412],
        [0.37917889654956172, 0.28429937021186263, 3.0622079154019679],
        (60.87984237111241, 5.469213086780778, 19.952482244862058),
    ),
    # rreg y x1 x2, genwt(w) tolerance(1e-7)
    "tol": (
        {"tol": 1e-7},
        [2.2958371315431991, -2.1726387055202627, 24.151589532983508],
        [0.35474660209439279, 0.26598061357840269, 2.8648953377430719],
        (69.269681101933827, 5.1168057513772238, 20.476027120363035),
    ),
}


@pytest.mark.parametrize("key", list(STATA))
def test_rreg_matches_stata(key: str) -> None:
    kwargs, b, se, (f, rmse, sum_w) = STATA[key]
    fit = sp.rreg(_data(), y="y", x=["x1", "x2"], **kwargs)
    np.testing.assert_allclose(fit.params.to_numpy(), b, rtol=RTOL)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), se, rtol=RTOL)
    assert fit.model_info["F"] == pytest.approx(f, rel=RTOL)
    assert fit.diagnostics["rmse"] == pytest.approx(rmse, rel=RTOL)
    w = fit.data_info["weights"]
    assert w.sum() == pytest.approx(sum_w, rel=RTOL)
    # Cook's distance of row 20 is 24.1 in Stata: out of the sample, e(N) = 23
    assert fit.data_info["n_obs"] == 23
    assert w.index[w.isna()].tolist() == [20]
    assert w.index[w == 0].tolist() == [5, 12]


def test_rreg_stopped_early_matches_stata() -> None:
    # rreg y x1 x2, genwt(w) iterate(2): two Huber steps, then one biweight
    # step in any case. Far from convergence the variance depends on which
    # residuals and which scale enter it, so this pins those choices.
    with pytest.warns(ConvergenceWarning, match="did not converge in 2 iterations"):
        fit = sp.rreg(_data(), y="y", x=["x1", "x2"], maxiter=2)
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [2.2735047480316344, -2.142344377070728, 24.060325866793345],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [0.35529011919439368, 0.26638812984746657, 2.8692847232835765],
        rtol=RTOL,
    )
    assert (fit.model_info["n_huber"], fit.model_info["n_biweight"]) == (2, 1)
    assert not fit.model_info["converged"]


def test_rreg_mean_only_matches_stata() -> None:
    # rreg y, genwt(w)
    fit = sp.rreg("y ~ 1", data=_data())
    assert fit.params["Intercept"] == pytest.approx(21.716348218380961, rel=RTOL)
    assert fit.std_errors["Intercept"] == pytest.approx(2.9281969738518101, rel=RTOL)
    assert np.isnan(fit.model_info["F"])


def test_rreg_dummy_for_one_row_matches_stata() -> None:
    # rreg y x1 x2 d, genwt(w)   with y = 25 in row 20
    # Row 3 is the only one with d = 1: leverage 1, residual 0, Cook's
    # distance 0/0. It stays with weight 1.
    fit = sp.rreg(_data(y20=25.0), y="y", x=["x1", "x2", "d"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.34483493372954682, -2.5699386959926622, 17.561458253400929]
        + [35.119640673237541],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [0.1448057394548104, 0.4070527761963359, 8.2904091840282597]
        + [3.1530991860457545],
        rtol=RTOL,
    )
    assert fit.data_info["weights"].loc[3] == pytest.approx(1.0, abs=1e-12)


def test_rreg_one_row_dummy_never_depends_on_rounding() -> None:
    # The dummy absorbs row k whatever the scale of the regressor, so the fit
    # exists and the slope only changes units.
    df = _data(y20=25.0)
    for k in (1, 3, 9, 17):
        df["d"] = (df.index == k).astype(float)
        base = sp.rreg(df, y="y", x=["x1", "x2", "d"])
        for unit in (1e-3, 7.0, 1e4):
            fit = sp.rreg(df.assign(x1=df.x1 * unit), y="y", x=["x1", "x2", "d"])
            assert fit.params["x1"] * unit == pytest.approx(base.params["x1"], rel=1e-9)
            assert fit.params["d"] == pytest.approx(base.params["d"], rel=1e-9)


def test_rreg_equivariance() -> None:
    # y -> a + s y + g x1 moves the intercept by a, scales every coefficient
    # and standard error by |s| and leaves the weights alone.
    df = _data()
    base = sp.rreg(df, y="y", x=["x1", "x2"])
    moved = sp.rreg(
        df.assign(y=1000.0 - 0.25 * df.y + 3.0 * df.x1), y="y", x=["x1", "x2"]
    )
    expected = -0.25 * base.params.to_numpy() + np.array([3.0, 0.0, 1000.0])
    np.testing.assert_allclose(moved.params.to_numpy(), expected, rtol=1e-10)
    np.testing.assert_allclose(
        moved.std_errors.to_numpy(), 0.25 * base.std_errors.to_numpy(), rtol=1e-10
    )
    np.testing.assert_allclose(
        moved.data_info["weights"], base.data_info["weights"], atol=1e-10
    )


def test_rreg_refuses_a_dummy_whose_rows_the_screen_drops() -> None:
    # Rows 5 and 12 (y = 400 and -90) share a dummy and both have Cook's
    # distance above 1 (6.87 in Stata). Without them the dummy is 0 everywhere.
    # Stata omits it; here the collinear regressor is refused, and said to be.
    df = _data(y20=25.0)
    df["pair"] = df.index.isin([5, 12]).astype(float)
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.rreg(df, y="y", x=["x1", "x2", "pair"])
