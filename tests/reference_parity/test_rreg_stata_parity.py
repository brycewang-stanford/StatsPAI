"""``sp.rreg`` against Stata 18 ``rreg``.

Data: ``tests/_book_dec05r2_ldv_data.make()``. Command:

    rreg y x1 x2, genwt(w)

Coefficients and weights: 1e-9 relative (same iteration rules, same stopping
tolerance 0.01). Standard errors: 2e-3 relative. Stata documents its
pseudo-value variance only in outline; ours follows Street, Carroll and
Ruppert and the gap is stated in the docstring.
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_rreg_matches_stata() -> None:
    fit = sp.rreg(make(), y="y", x=["x1", "x2"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.42988778807629, -0.43236595986034, 0.73254932495918],
        rtol=1e-9,
    )
    w = fit.data_info["weights"]
    assert float(w.sum()) == pytest.approx(365.60739475127, rel=1e-9)
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [0.10697613231064, 0.18766550840919, 0.21562399756419],
        rtol=2e-3,
    )
