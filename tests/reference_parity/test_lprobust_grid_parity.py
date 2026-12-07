"""``sp.lprobust`` (grid, bandwidth selection, ``covgrid``) against Stata
``nprobust`` ``lprobust``.

The point estimator is pinned in ``test_lprobust_parity.py``; this file
pins what the grid wrapper adds: the default grid, the default selector
(``mse-dpi`` for one point, ``imse-dpi`` for several), ``b = h / rho``,
and the covariance across evaluation points (``covgrid``).

Data: :func:`_frame` written with ``to_csv`` and read by Stata 18 MP with
``import delimited ..., asdouble``; ``c`` holds the evaluation points
3, 4, 7.5 in rows 1-3. Commands (``nprobust`` from the authors' repo):

    lprobust y x, eval(c) covgrid                     // imse-dpi
    lprobust y x, eval(c) covgrid h(1.5)
    lprobust y x, eval(c) covgrid bwselect(mse-dpi)
    lprobust y x, neval(4)

numbers listed from ``e(Result)``, ``e(cov_us)`` and ``e(cov_rb)`` with
``format %20.15g``. The agreement is 1e-12 or better; 1e-9 relative
allows for the bandwidth selectors' iterative steps on other BLAS
builds.

On the call in ch. 8 of Clarke, *Applied Microeconometrics*,
``lprobust spadies_any sisben_score if sisben_area==3 & sisben_score <
40.75, eval(c0)`` (Londono-Velez et al. data, not redistributed) Stata
gives h 11.1904465317564, tau_us
.100553858845736, tau_bc .0978668991585456, se_us .00457849916429086,
se_rb .00724312870054542; ``sp.lprobust`` agrees to about 1e-11.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_RTOL = 1e-9


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 500
    x = np.round(rng.uniform(0, 10, n), 4)
    y = np.round(np.sin(x / 2) + 0.1 * x + rng.normal(0, 0.4, n), 6)
    return pd.DataFrame({"x": x, "y": y})


_EVAL = [3.0, 4.0, 7.5]


def test_default_selector_imse_dpi_and_covgrid() -> None:
    res = sp.lprobust(_frame(), "y", "x", _EVAL, covgrid=True)
    assert res.bwselect == "imse-dpi"
    np.testing.assert_allclose(res.table.h, 1.46739329085019, rtol=_RTOL)
    assert res.table.tau_us[0] == pytest.approx(1.26268213889245, rel=_RTOL)
    assert res.cov_rb.iloc[1, 0] == pytest.approx(0.000089675994007134, rel=_RTOL)
    assert res.cov_us.iloc[1, 0] == pytest.approx(0.000766617738866578, rel=_RTOL)
    np.testing.assert_allclose(
        np.diag(res.cov_rb),
        [0.00249626429206025, 0.00335289496774254, 0.00264336534537684],
        rtol=_RTOL,
    )
    # windows 3 +/- h and 7.5 +/- h do not overlap
    assert res.cov_rb.iloc[2, 0] == 0.0


def test_supplied_bandwidth_covgrid() -> None:
    res = sp.lprobust(_frame(), "y", "x", _EVAL, h=1.5, covgrid=True)
    assert res.cov_rb.iloc[1, 0] == pytest.approx(0.000120646147339345, rel=_RTOL)
    assert res.cov_us.iloc[1, 0] == pytest.approx(0.000776189307911883, rel=_RTOL)
    assert res.table.se_us[0] == pytest.approx(0.0363632133865742, rel=_RTOL)


def test_mse_dpi_per_point() -> None:
    res = sp.lprobust(_frame(), "y", "x", _EVAL, bwselect="mse-dpi", covgrid=True)
    np.testing.assert_allclose(
        res.table.h, [1.03542864858558, 1.14231956043133, 1.67056912355014], rtol=_RTOL
    )
    assert res.cov_rb.iloc[1, 0] == pytest.approx(-0.000214812655369904, rel=_RTOL)


def test_default_grid() -> None:
    res = sp.lprobust(_frame(), "y", "x", neval=4)
    np.testing.assert_allclose(
        res.table["eval"],
        [0.0543, 3.36653333333333, 6.67876666666667, 9.991],
        rtol=1e-13,
    )
    assert res.table.tau_bc[0] == pytest.approx(0.131786767104999, rel=_RTOL)
    assert res.table.tau_bc[1] == pytest.approx(1.3549218823422, rel=_RTOL)
