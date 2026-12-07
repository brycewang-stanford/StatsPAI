"""sp.gph against R fracdiff::fdGPH.

R 4.x, fracdiff:
    d <- read.csv("fd.csv")
    fdGPH(d$y, bandw.exp = 0.5); fdGPH(d$y, bandw.exp = 0.8); fdGPH(d$z)
Data rebuilt by tests/_book_dec05r2_ts_arima_data.fd_frame.
"""

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ts_arima_data import fd_frame


@pytest.fixture(scope="module")
def d():
    return fd_frame()


@pytest.mark.parametrize(
    "col, bw, ref_d, ref_sdas, ref_sdreg",
    [
        ("y", 0.5, 0.102640623677251, 0.170379554566815, 0.147749755446679),
        ("y", 0.8, 0.445857534813405, 0.0588452726974879, 0.0612276961015993),
        ("z", 0.5, 0.279104977719489, 0.170379554566815, 0.162560838776273),
    ],
)
def test_fdgph(d, col, bw, ref_d, ref_sdas, ref_sdreg):
    res = sp.gph(d[col], bandwidth=bw)
    assert res.d == pytest.approx(ref_d, rel=1e-11)
    assert res.se_asymptotic == pytest.approx(ref_sdas, rel=1e-11)
    # fdGPH divides the residual sum of squares by m - 1; the least-squares
    # standard error here (as lm) divides by m - 2
    m = res.m
    assert res.se_regression * np.sqrt((m - 2) / (m - 1)) == pytest.approx(
        ref_sdreg, rel=1e-10
    )
