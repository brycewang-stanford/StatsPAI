"""``sp.hetprobit`` against Stata 18 ``hetprobit``.

Data: ``tests/_book_dec05r2_ldv_data.make()``. Command:

    hetprobit yb x1 x2, het(z)

Tolerance 1e-6 relative (Stata's ML convergence rule).
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_hetprobit_matches_stata() -> None:
    fit = sp.hetprobit(make(), y="yb", x=["x1", "x2"], het=["z"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.61290255666876, -0.51488786406236, 0.27719944170507, 0.16446609398229],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [0.15041644757211, 0.15426244041836, 0.15146191594934, 0.38245531857429],
        rtol=1e-6,
    )
    # e(chi2_c), the LR test of lnsigma = 0
    assert fit.model_info["het_test"]["chi2"] == pytest.approx(
        0.18481307357627, rel=1e-6
    )
