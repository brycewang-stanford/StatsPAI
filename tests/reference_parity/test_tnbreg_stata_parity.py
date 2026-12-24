"""``sp.tnbreg`` against Stata 18 ``tnbreg``.

Data: ``tests/_book_dec05r2_ldv_data.make()``. Command:

    tnbreg cnt x1 x2 if cnt > 0, ll(0)

with ``nrtolerance(1e-13) tolerance(1e-12) ltolerance(1e-15)``; at its default
criteria Stata stops 5e-8 from the maximum. Agreement 1e-9 relative.
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_tnbreg_matches_stata() -> None:
    d = make()
    fit = sp.tnbreg(d[d["cnt"] > 0], y="cnt", x=["x1", "x2"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [
            0.03058320742817217,
            0.5876058547370425,
            -0.064577762614397,
            -0.7335939517580837,
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        np.asarray(fit.std_errors),
        [
            0.2088874610555612,
            0.09703364192264208,
            0.1494377614749095,
            0.5062850446076178,
        ],
        rtol=1e-8,
    )
    # LR test of alpha = 0: chibar2(01) = 16.28
    assert fit.model_info["lr_alpha"]["chibar2"] == pytest.approx(
        16.277612282333, rel=1e-8
    )
