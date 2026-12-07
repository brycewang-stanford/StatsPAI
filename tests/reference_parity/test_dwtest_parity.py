"""sp.dwtest against R lmtest::dwtest and CompQuadForm::imhof.

R 4.x, lmtest:
    d <- read.csv("dw40.csv"); dwtest(y ~ x1 + x2, data = d, alternative = alt,
                                      exact = TRUE / FALSE)
The data are rebuilt by tests/_book_dec05r2_ts_arima_data.dw_frames.
"""

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ts_arima_data import dw_frames

D_40 = 1.8968914779204
# lmtest::dwtest(exact = TRUE): Pan's algorithm, 15 iterations
EXACT_40 = {
    "greater": 0.362816426829731,
    "less": 0.637183573170269,
    "two-sided": 0.725632853659462,
}
# lmtest::dwtest(exact = FALSE): normal approximation
NORMAL_40 = {
    "greater": 0.36101065442899,
    "less": 0.63898934557101,
    "two-sided": 0.72202130885798,
}


@pytest.fixture(scope="module")
def fits():
    frames = dw_frames()
    return {n: sp.regress("y ~ x1 + x2", data=frames[n]) for n in frames}


@pytest.mark.parametrize("alt", ["greater", "less", "two-sided"])
def test_exact_matches_lmtest(fits, alt):
    out = sp.dwtest(fits[40], alternative=alt, exact=True)
    assert out["statistic"] == pytest.approx(D_40, rel=1e-12)
    # Pan (R) and Imhof (here) agree to their integration error
    assert out["pvalue"] == pytest.approx(EXACT_40[alt], abs=1e-9)


@pytest.mark.parametrize("alt", ["greater", "less", "two-sided"])
def test_normal_matches_lmtest(fits, alt):
    out = sp.dwtest(fits[40], alternative=alt, exact=False)
    # closed-form mean and variance of d: agreement to rounding
    assert out["pvalue"] == pytest.approx(NORMAL_40[alt], rel=1e-10)


def test_default_rule_follows_r(fits):
    # n = 150 >= 100: normal approximation by default, as R
    out = sp.dwtest(fits[150])
    assert out["method"] == "normal"
    # lmtest::dwtest(y ~ x1 + x2, data = dw150): 0.00021698166719632
    assert out["pvalue"] == pytest.approx(0.00021698166719632, rel=1e-10)


def test_exact_long_series_matches_imhof(fits):
    # CompQuadForm::imhof(0, eigenvalues(M A M)[1:(n-k)] - d,
    #   epsabs = 1e-12, epsrel = 1e-12, limit = 1e5): 1 - Qq = 0.000174197470547921.
    # lmtest's Pan algorithm with 15 iterations returns 0.273 here (with
    # iterations = 500 it gives 0.0001742).
    out = sp.dwtest(fits[150], exact=True)
    assert out["pvalue"] == pytest.approx(0.000174197470547921, rel=1e-8)


def test_intercept_only(fits):
    frames = dw_frames()
    out = sp.dwtest(sp.regress("y ~ 1", data=frames[40]))
    # dwtest(y ~ 1, data = dw40): 0.393032901219179
    assert out["pvalue"] == pytest.approx(0.393032901219179, abs=1e-9)
    assert np.isfinite(out["mean"]) and out["variance"] > 0
