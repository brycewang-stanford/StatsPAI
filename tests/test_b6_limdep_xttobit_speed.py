"""``sp.xttobit`` / ``sp.xtintreg`` analytic scores (MUS ch. 22, batch 6 H7).

The fit took 7-14 minutes on MUS ``rhie`` (20,186 rows, 5,908 panels), in
dollars or in thousands alike: the outcome is already standardised
internally, and the time went into complex-step scores (one complex pass
of the quadrature per parameter, 2k of them per Hessian column). The scores
are now analytic. These tests pin that they are the complex-step values,
that the Hessian is unchanged, and that the fit is equivariant to the units
of the outcome (estimates and SEs scale, the log-likelihood moves by
``n_uncensored * log(scale)``). Parity with Stata is
``tests/test_xttobit_stata.py``.
"""

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.regression._optim_helpers import complex_step_scores, ml_scores_hessian

_xt = importlib.import_module("statspai.panel.xtintreg")
_FIX = Path(__file__).parent / "fixtures" / "xttobit"
_spec = importlib.util.spec_from_file_location("_xttobit_data_b6", _FIX / "_data.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


@pytest.fixture(scope="module")
def df():
    return _mod.make_panel()


def _quadrature(df: pd.DataFrame, lo_col: str, hi_col: str):
    lo = df[lo_col].to_numpy(dtype=float)
    hi = df[hi_col].to_numpy(dtype=float)
    codes, _ = pd.factorize(df["id"], sort=True)
    X = np.column_stack([df["x1"], df["x2"], np.ones(len(df))])
    panel = _xt._Panel(lo, hi, X, codes)
    quad = _xt._Quadrature(panel, 3, 12)
    theta = np.array([0.9, -0.5, 0.6, np.log(0.7), np.log(1.1)])
    quad.refresh(theta)
    return quad, theta


def _censored_bounds(df: pd.DataFrame) -> pd.DataFrame:
    # the xttobit coding of y censored at 0 and 4
    y = df["y"].to_numpy(dtype=float)
    lo = np.where(y <= 0, np.nan, y)
    hi = np.where(y >= 4, np.nan, y)
    return df.assign(t_lo=lo, t_hi=hi)


@pytest.mark.parametrize("kind", ["tobit", "interval"])
def test_analytic_scores_equal_complex_step(df, kind):
    # all four row kinds: exact, left-, right-censored and interval
    if kind == "tobit":
        quad, theta = _quadrature(_censored_bounds(df), "t_lo", "t_hi")
    else:
        quad, theta = _quadrature(df, "lo", "hi2")
    analytic = quad.scores(theta)
    numeric = complex_step_scores(quad.loglik, theta)
    scale = np.max(np.abs(numeric), axis=0)
    assert np.all(np.abs(analytic - numeric) <= 1e-12 * scale)
    _, H_new = _xt._score_hessian(quad.scores, theta, extrapolate=True)
    _, H_old = ml_scores_hessian(quad.loglik, theta)
    np.testing.assert_allclose(
        H_new, H_old, rtol=1e-8, atol=1e-10 * np.abs(H_old).max()
    )


def test_xttobit_is_equivariant_to_the_units_of_y(df):
    a = sp.xttobit(df, "y", ["x1", "x2"], id="id", ll=0, ul=4)
    big = df.assign(y=df["y"] * 1000.0)
    b = sp.xttobit(big, "y", ["x1", "x2"], id="id", ll=0, ul=4000)
    names = ["x1", "x2", "Intercept", "sigma_u", "sigma_e"]
    np.testing.assert_allclose(b.params[names], 1000.0 * a.params[names], rtol=1e-7)
    np.testing.assert_allclose(
        b.std_errors[names], 1000.0 * a.std_errors[names], rtol=1e-6
    )
    n_exact = a.model_info["n_uncensored"]
    np.testing.assert_allclose(
        b.model_info["log_likelihood"],
        a.model_info["log_likelihood"] - n_exact * np.log(1000.0),
        rtol=1e-11,
    )
    np.testing.assert_allclose(b.model_info["rho"], a.model_info["rho"], rtol=1e-7)
