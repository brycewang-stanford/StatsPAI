"""``sp.tpoisson`` against Stata 18 ``tpoisson``.

Data: ``tests/_book_dec05r2_ldv_data.make()``. Commands:

    tpoisson cnt x1 x2 if cnt > 0, ll(0)
    tpoisson cnt x1 x2 if cnt > 0 & cnt < 6, ll(0) ul(6)

Tolerance 1e-6 relative (Stata's ML convergence rule).
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_tpoisson_ll0_matches_stata() -> None:
    d = make()
    fit = sp.tpoisson(d[d["cnt"] > 0], y="cnt", x=["x1", "x2"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.32100913600013, 0.53712915922242, -0.098347883704241],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [0.12587893896021, 0.070382737723573, 0.11252428039804],
        rtol=1e-6,
    )
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        -288.63699451486, rel=1e-10
    )


def test_tpoisson_ul_matches_stata() -> None:
    d = make()
    fit = sp.tpoisson(d.query("cnt > 0 and cnt < 6"), y="cnt", x=["x1", "x2"], ul=6)
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.21737612722364, 0.39372823864275, -0.058787894050933],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [0.14958055283927, 0.086840832340573, 0.13920803863683],
        rtol=1e-6,
    )
