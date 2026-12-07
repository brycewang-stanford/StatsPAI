"""sp.cross_spectrum and sp.periodogram(kernel='daniell') against R
stats::spec.pgram.

R 4.x:
    d <- read.csv("xy.csv"); X <- cbind(x = d$x, y = d$y)
    A: spec.pgram(X, kernel = kernel("daniell", 4), plot = FALSE)
    B: spec.pgram(X, kernel = kernel("daniell", c(2, 3)), taper = 0,
                  detrend = FALSE, demean = TRUE, fast = FALSE, plot = FALSE)
    C: spec.pgram(X, spans = c(5, 5), plot = FALSE)
    U: spec.pgram(d$x, kernel = kernel("daniell", 4), plot = FALSE)
Rows are R's 1-based frequency indices. Data rebuilt by
tests/_book_dec05r2_ts_arima_data.xy_frame.
"""

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ts_arima_data import xy_frame

# index: (freq, spec_x, spec_y, coherence, phase)
A = {
    1: (
        0.00416666666666667,
        9.5156788838768,
        5.51231221741475,
        0.938375640485012,
        0.203027934253068,
    ),
    10: (
        0.0416666666666667,
        7.15197054733714,
        5.3154067791155,
        0.894029773983001,
        0.769090961666766,
    ),
    57: (
        0.2375,
        1.17417868399893,
        0.789173792346896,
        0.75199695176513,
        -1.94238398040302,
    ),
    115: (
        0.479166666666667,
        0.592228964937178,
        0.795076211335903,
        0.597345336434449,
        2.8341620691444,
    ),
}
B = {
    1: (
        0.00434782608695652,
        13.7179687004659,
        8.38239862828643,
        0.940501851064626,
        0.0733159857198579,
    ),
    57: (
        0.247826086956522,
        1.05812591849634,
        0.668559379947833,
        0.828969713646908,
        -1.66053256860036,
    ),
    115: (
        0.5,
        0.781259610365475,
        0.379224480235436,
        0.676165706181062,
        3.14159265358979,
    ),
}
COLS = ["freq", "spec_x", "spec_y", "coherence", "phase"]


@pytest.fixture(scope="module")
def d():
    return xy_frame()


def _check(res, table):
    for i, ref in table.items():
        row = res.table.iloc[i - 1][COLS].to_numpy(dtype=float)
        np.testing.assert_allclose(row, ref, rtol=1e-11, atol=1e-13)


def test_daniell_kernel_r_defaults(d):
    res = sp.cross_spectrum(d, "x", "y", spans=9, kernel="daniell", fast=True)
    assert res.df == pytest.approx(15.4524680073126, rel=1e-12)
    assert res.bandwidth == pytest.approx(0.0108253175473055, rel=1e-12)
    assert len(res.table) == 120
    _check(res, A)


def test_convolved_daniell_no_taper(d):
    res = sp.cross_spectrum(
        d["x"], d["y"], spans=[5, 7], kernel="daniell", taper=0, detrend="mean"
    )
    assert res.df == pytest.approx(18.1481481481482, rel=1e-12)
    assert res.bandwidth == pytest.approx(0.0107236583963397, rel=1e-12)
    _check(res, B)


def test_modified_daniell_spans(d):
    res = sp.cross_spectrum(d[["x", "y"]].to_numpy(), spans=[5, 5], fast=True)
    assert res.df == pytest.approx(10.8863620498714, rel=1e-12)
    row = res.table.iloc[56][["spec_x", "coherence", "phase"]].to_numpy(dtype=float)
    np.testing.assert_allclose(
        row, [0.952477031619995, 0.736263330872468, -2.03288039671176], rtol=1e-11
    )


def test_univariate_daniell(d):
    res = sp.periodogram(
        d["x"], method="smoothed", spans=9, kernel="daniell", fast=True
    )
    assert res.df == pytest.approx(15.4524680073126, rel=1e-12)
    assert res.bandwidth == pytest.approx(0.0108253175473055, rel=1e-12)
    np.testing.assert_allclose(
        res.table["spectrum"].to_numpy()[[0, 56]],
        [9.5156788838768, 1.17417868399893],
        rtol=1e-12,
    )
